//! Native WebGPU `LongCatVideoAvatarTransformer3DModel` (48-layer DiT, `hidden_size=4096`,
//! `num_heads=32`, `head_dim=128`, 3D RoPE `[22, 21, 21]`, `AudioProjModel`, Universal
//! Meituan/ComfyUI GGUF `Q4_K_M` + INT8 + BF16 + Dual-LoRA DMD/OPSD).
//!
//! VRAM & Live-Streaming Optimizations:
//! 1. **Native `Q4_K` / `Q6_K` GGUF Direct Tensor-Core Storage**: uploads raw GGML blocks directly
//!    onto WebGPU (`~8.4 GB` weight VRAM for all 48 layers, zero dequantization to F16/Q8_0!).
//! 2. **Precomputed AdaLN & Audio AdaLN Modulations**: precomputes `t=0` + 4/6/8-step distillation
//!    modulations once at load time (~75 MB GPU cache) and **drops the 3.63 GB modulation weights**!
//! 3. **Compact `Q8_0` Universal LoRA**: ~0.62 GB VRAM, mapping both Meituan `LoRAUPParallel`
//!    (`dmd_lora.safetensors` / `loraA` / `loraB`) and Comfy-Org split LoRAs onto both fused and
//!    split QKV checkpoints.
//! 4. **Clean-Latent KV Cache (`compute_cond_kv`)**: caches conditioning/reference frames once per
//!    chunk (`t=0`, `skip_crs_attn=true`), cutting denoising tokens by 33%â€“50%!
//! 5. **Precomputed Text KV Cache + Per-Chunk Audio KV Cache**: eliminates 100% of text KV matmuls
//!    and 87.5% of audio KV matmuls during denoising.
//! 6. **Fused `norm_mod_x16_rows` + `forward_x16` + Batched 8-Layer Command Buffers + Preallocated
//!    `LongCatWorkspace` + On-GPU `FinalLayer_FP32`**: zero per-layer allocations, 40x fewer GPU
//!    submits, and 100x smaller GPU->CPU readback!
//! 7. **Optional Low-VRAM Offload (`low_vram` / `OAIY_LONGCAT_LOW_VRAM=1`)**: keeps offloaded blocks
//!    in compact raw `Q4_K`/`Q6_K` host memory and streams them on demand (< 4.5 GB VRAM!).

use oaiy_media::common::webgpu_weights::{ggml, on_cores_at, q8_0};
use crate::longcat_avatar::gguf_io::{decode_ggml_to_f32, GgufSource};
use crate::longcat_avatar::scheduler::{FlowMatchSchedule, DEFAULT_SHIFT};
use crate::vidu_s3::weights::{pack_f32_to_q4_0, read_f32, ViduMat};
use candle_core::Result;
use oaiy_engine::safetensors::{Dtype, StIndex};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[cfg(feature = "webgpu")]
use ggml_rs::{Backend, ChainRecorder, DeviceChain, DeviceVec, QuantizedTensor, RowNorm};

pub const DIT_IN_CHANNELS: usize = 16;
pub const DIT_OUT_CHANNELS: usize = 16;
pub const DIT_HIDDEN: usize = 4096;
pub const DIT_DEPTH: usize = 48;
pub const DIT_HEADS: usize = 32;
pub const DIT_HEAD_DIM: usize = 128;
pub const DIT_FFN_DIM: usize = 11008; // round_up_256(2 * 4 * 4096 / 3)
pub const DIT_ADALN_DIM: usize = 512;
pub const DIT_FREQ_DIM: usize = 256;
pub const DIT_AUDIO_WINDOW: usize = 5;
pub const DIT_AUDIO_BLOCKS: usize = 5;
pub const DIT_AUDIO_CHANNEL: usize = 1280;
pub const DIT_AUDIO_INTER: usize = 512;
pub const DIT_AUDIO_OUT: usize = 768;
pub const DIT_AUDIO_TOKENS: usize = 32;
pub const DIT_VAE_SCALE: usize = 4;
pub const DIT_EPS: f32 = 1e-6;
pub const ROPE_PAIRS: [usize; 3] = [22, 21, 21]; // dim_t=44, dim_h=42, dim_w=42 -> 128

const LAYERS_PER_SUBMIT: usize = 8;

fn err(msg: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::Msg(format!("LongCat DiT: {msg}"))
}

/// Repack LongCat `base_model_int8` per-channel symmetric INT8 (`weight_int8`: `I8 [n, k]`,
/// `weight_scale`: `F32 [n]`) bit-for-bit into GGML `Q8_0` blocks (`34` bytes / 32 weights:
/// `f16` scale + 32 signed `i8` codes).
pub fn pack_int8_per_channel_to_q8_0(
    weights_i8: &[u8],
    scales_f32_bytes: &[u8],
    n: usize,
    k: usize,
) -> Result<Vec<u8>> {
    if k == 0 || k % 32 != 0 {
        candle_core::bail!("LongCat INT8: k={k} must be a non-zero multiple of 32");
    }
    if weights_i8.len() != n * k {
        candle_core::bail!("LongCat INT8: weight bytes {} != {}", weights_i8.len(), n * k);
    }
    if scales_f32_bytes.len() != n * 4 {
        candle_core::bail!("LongCat INT8: scale bytes {} != {}", scales_f32_bytes.len(), n * 4);
    }
    let blocks_per_row = k / 32;
    let row_out_bytes = blocks_per_row * 34;
    let mut out = vec![0u8; n * row_out_bytes];
    on_cores_at(weights_i8, k, &mut out, row_out_bytes, |byte_off, src_rows, dst_rows| {
        let row0 = byte_off / k;
        for (r, (src_row, dst_row)) in src_rows
            .chunks_exact(k)
            .zip(dst_rows.chunks_exact_mut(row_out_bytes))
            .enumerate()
        {
            let off = (row0 + r) * 4;
            let s = f32::from_le_bytes([
                scales_f32_bytes[off],
                scales_f32_bytes[off + 1],
                scales_f32_bytes[off + 2],
                scales_f32_bytes[off + 3],
            ]);
            let d = half::f16::from_f32(s).to_le_bytes();
            for b in 0..blocks_per_row {
                let dst = &mut dst_row[b * 34..(b + 1) * 34];
                dst[0] = d[0];
                dst[1] = d[1];
                dst[2..34].copy_from_slice(&src_row[b * 32..(b + 1) * 32]);
            }
        }
    });
    Ok(out)
}

/// Convert a LongCat LoRA key prefix (either Meituan `lora___lorahyphen___...` or ComfyUI
/// `diffusion_model.blocks.0...`) back to its normalized transformer module path (`blocks.0...`).
pub fn decode_lora_module_name(lora_name: &str) -> String {
    let s = lora_name
        .replace("lora___lorahyphen___", "")
        .replace("___lorahyphen___", ".");
    s.strip_prefix("diffusion_model.")
        .or_else(|| s.strip_prefix("transformer."))
        .unwrap_or(&s)
        .to_string()
}

/// Build the exact 3D RoPE `(cos, sin)` lookup table expected by `ChainRecorder::rope_3d_rows`
/// (`pairs = [22, 21, 21]`, base `10000.0`).
pub fn build_longcat_rope_3d_table(t_coords: &[f32], nh: usize, nw: usize) -> Vec<f32> {
    let base = 10_000.0f32;
    let axis_freqs = |pairs: usize| -> Vec<f32> {
        let dim = (pairs * 2) as f32;
        (0..pairs)
            .map(|j| 1.0 / base.powf((2 * j) as f32 / dim))
            .collect()
    };
    let ft = axis_freqs(ROPE_PAIRS[0]);
    let fh = axis_freqs(ROPE_PAIRS[1]);
    let fw = axis_freqs(ROPE_PAIRS[2]);

    let mut table = Vec::with_capacity(
        (t_coords.len() * ROPE_PAIRS[0] + nh * ROPE_PAIRS[1] + nw * ROPE_PAIRS[2]) * 2,
    );
    for &t in t_coords {
        for &f in &ft {
            let a = t * f;
            table.push(a.cos());
            table.push(a.sin());
        }
    }
    for y in 0..nh {
        let yf = y as f32;
        for &f in &fh {
            let a = yf * f;
            table.push(a.cos());
            table.push(a.sin());
        }
    }
    for x in 0..nw {
        let xf = x as f32;
        for &f in &fw {
            let a = xf * f;
            table.push(a.cos());
            table.push(a.sin());
        }
    }
    table
}

/// Exact sinusoidal timestep embedding (`mod_blocks.py:182-198`, cos followed by sin, `dim = 256`).
pub fn timestep_sinusoidal_embedding(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let max_period = 10_000.0f32;
    let mut out = vec![0.0f32; dim];
    for i in 0..half {
        let freq = (-max_period.ln() * (i as f32) / (half as f32)).exp();
        let arg = t * freq;
        out[i] = arg.cos();
        out[half + i] = arg.sin();
    }
    out
}

/// Slice windowed Whisper embeddings `[num_frames, 5, 5, 1280]` (`num_frames = 1 + 4*(t_lat - 1)`)
/// into `AudioProjModel`'s exact inputs (`longcat_video_dit_avatar.py:506-520`).
pub fn prepare_audio_proj_inputs(audio_windowed: &[f32], num_frames: usize) -> (Vec<f32>, Vec<f32>, usize) {
    let bc = DIT_AUDIO_BLOCKS * DIT_AUDIO_CHANNEL; // 6400
    let w = DIT_AUDIO_WINDOW; // 5
    let frame_stride = w * bc; // 32000
    let first = if audio_windowed.len() >= frame_stride {
        audio_windowed[..frame_stride].to_vec()
    } else {
        vec![0.0f32; frame_stride]
    };
    let n_latter = num_frames.saturating_sub(1) / DIT_VAE_SCALE;
    let seq_len_vf = w + DIT_VAE_SCALE - 1; // 8
    let mut latter = vec![0.0f32; n_latter * seq_len_vf * bc];
    let mid = w / 2; // 2

    for g in 0..n_latter {
        let dst_group = &mut latter[g * seq_len_vf * bc..(g + 1) * seq_len_vf * bc];
        let mut cursor = 0usize;
        let f0 = 1 + g * DIT_VAE_SCALE;
        for wi in 0..=mid {
            let src_off = f0 * frame_stride + wi * bc;
            if src_off + bc <= audio_windowed.len() {
                dst_group[cursor..cursor + bc].copy_from_slice(&audio_windowed[src_off..src_off + bc]);
            }
            cursor += bc;
        }
        for sub in 1..(DIT_VAE_SCALE - 1) {
            let src_off = (f0 + sub) * frame_stride + mid * bc;
            if src_off + bc <= audio_windowed.len() {
                dst_group[cursor..cursor + bc].copy_from_slice(&audio_windowed[src_off..src_off + bc]);
            }
            cursor += bc;
        }
        let f_last = f0 + DIT_VAE_SCALE - 1;
        for wi in mid..w {
            let src_off = f_last * frame_stride + wi * bc;
            if src_off + bc <= audio_windowed.len() {
                dst_group[cursor..cursor + bc].copy_from_slice(&audio_windowed[src_off..src_off + bc]);
            }
            cursor += bc;
        }
    }
    (first, latter, n_latter)
}

// ---------- Unified Safetensors / GGUF Weight Backend ----------

enum DitSource {
    Safe(StIndex),
    Gguf(GgufSource),
}

impl DitSource {
    fn open(path: &Path) -> Result<Self> {
        let is_gguf = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
        if is_gguf {
            Ok(Self::Gguf(GgufSource::open(path)?))
        } else if path.is_dir() {
            Ok(Self::Safe(StIndex::open(path).map_err(|e| err(format!("open {}: {e}", path.display())))?))
        } else {
            Ok(Self::Safe(StIndex::open_file(path).map_err(|e| err(format!("open {}: {e}", path.display())))?))
        }
    }

    fn has(&self, key: &str) -> bool {
        match self {
            Self::Safe(s) => s.get(key).is_some(),
            Self::Gguf(g) => g.has(key),
        }
    }

    fn read_f32(&mut self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        match self {
            Self::Safe(s) => read_f32(s, key),
            Self::Gguf(g) => g.read_f32(key),
        }
    }

    fn eval_host_linear_batch(&mut self, prefix: &str, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let w_key = format!("{prefix}.weight");
        let b_key = format!("{prefix}.bias");
        match self {
            Self::Gguf(g) => g.eval_host_linear_batch(&w_key, Some(&b_key), xs),
            Self::Safe(s) => {
                let lin = HostLinear::load_safe(s, prefix)?;
                let m = xs.len();
                let mut flat_out = vec![0.0f32; lin.n * m];
                on_cores_at(&lin.w, lin.k, &mut flat_out, m, |elem_off, w_rows, dst_rows| {
                    let row0 = elem_off / lin.k;
                    for (r, (wrow, dm)) in w_rows
                        .chunks_exact(lin.k)
                        .zip(dst_rows.chunks_exact_mut(m))
                        .enumerate()
                    {
                        let bv = lin.b.as_ref().map_or(0.0, |b| b[row0 + r]);
                        for (ti, x) in xs.iter().enumerate() {
                            let mut acc = bv;
                            for (&wv, &xv) in wrow.iter().zip(x.iter()) {
                                acc += wv * xv;
                            }
                            dm[ti] = acc;
                        }
                    }
                });
                let mut outs = vec![vec![0.0f32; lin.n]; m];
                for r in 0..lin.n {
                    for ti in 0..m {
                        outs[ti][r] = flat_out[r * m + ti];
                    }
                }
                Ok(outs)
            }
        }
    }

    #[cfg(feature = "webgpu")]
    fn load_host_mat(&mut self, prefix: &str) -> Result<HostMatRaw> {
        let w_key = format!("{prefix}.weight");
        let b_key = format!("{prefix}.bias");
        match self {
            Self::Gguf(g) => {
                let bias = if g.has(&b_key) { Some(g.read_f32(&b_key)?.0) } else { None };
                let (dt, raw, dims) = g.read_raw(&w_key)?;
                let &[n, k] = dims.as_slice() else {
                    candle_core::bail!("LongCat GGUF {w_key}: expected 2D, got {dims:?}");
                };
                if let Some(gt) = ggml(dt) {
                    let is_quant = !matches!(
                        gt,
                        ggml_quants::GgmlType::F32
                            | ggml_quants::GgmlType::F16
                            | ggml_quants::GgmlType::BF16
                    );
                    if is_quant && k % gt.block_size() == 0 && ggml_rs_wgpu::WgpuBackend::supports(gt) {
                        return Ok(HostMatRaw {
                            quant: Some((gt, raw)),
                            f32_fallback: None,
                            bias,
                            n,
                            k,
                        });
                    }
                }
                let vals = decode_ggml_to_f32(dt, &raw, n * k)?;
                if k % 32 == 0 && ggml_rs_wgpu::WgpuBackend::supports(ggml_quants::GgmlType::Q8_0) {
                    let q8 = q8_0(&vals);
                    return Ok(HostMatRaw {
                        quant: Some((ggml_quants::GgmlType::Q8_0, q8)),
                        f32_fallback: None,
                        bias,
                        n,
                        k,
                    });
                }
                Ok(HostMatRaw { quant: None, f32_fallback: Some(vals), bias, n, k })
            }
            Self::Safe(s) => {
                let i8_key = format!("{prefix}.weight_int8");
                let sc_key = format!("{prefix}.weight_scale");
                let bias = if s.get(&b_key).is_some() { Some(read_f32(s, &b_key)?.0) } else { None };
                if let (Some(wi), Some(_)) = (s.get(&i8_key), s.get(&sc_key)) {
                    if wi.dtype == Dtype::I8 {
                        let &[n, k] = wi.shape.as_slice() else {
                            candle_core::bail!("{i8_key}: expected 2D");
                        };
                        let raw = s.read_par(&i8_key).map_err(candle_core::Error::wrap)?;
                        let scales = s.read_par(&sc_key).map_err(candle_core::Error::wrap)?;
                        let q8 = pack_int8_per_channel_to_q8_0(&raw, &scales, n, k)?;
                        return Ok(HostMatRaw {
                            quant: Some((ggml_quants::GgmlType::Q8_0, q8)),
                            f32_fallback: None,
                            bias,
                            n,
                            k,
                        });
                    }
                }
                let (vals, sh) = read_f32(s, &w_key)?;
                let &[n, k] = sh.as_slice() else {
                    candle_core::bail!("{w_key}: expected 2D");
                };
                if k % 32 == 0 && ggml_rs_wgpu::WgpuBackend::supports(ggml_quants::GgmlType::Q8_0) {
                    let q8 = q8_0(&vals);
                    return Ok(HostMatRaw {
                        quant: Some((ggml_quants::GgmlType::Q8_0, q8)),
                        f32_fallback: None,
                        bias,
                        n,
                        k,
                    });
                }
                Ok(HostMatRaw { quant: None, f32_fallback: Some(vals), bias, n, k })
            }
        }
    }

    #[cfg(feature = "webgpu")]
    fn load_mat(
        &mut self,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        prefix: &str,
        force_f32: bool,
    ) -> Result<ViduMat> {
        match self {
            Self::Gguf(g) => g.load_vidu_mat(
                gpu,
                &format!("{prefix}.weight"),
                Some(&format!("{prefix}.bias")),
                true,
                force_f32,
            ),
            Self::Safe(s) => load_longcat_mat_safe(s, gpu, prefix, force_f32),
        }
    }
}

/// Host linear layer `y = W x + b` used for tiny 1-row embedders (`t_mlp`, `AudioProjModel`).
struct HostLinear {
    w: Vec<f32>,
    b: Option<Vec<f32>>,
    n: usize,
    k: usize,
}

impl HostLinear {
    fn load_safe(index: &StIndex, prefix: &str) -> Result<Self> {
        let i8_key = format!("{prefix}.weight_int8");
        let sc_key = format!("{prefix}.weight_scale");
        let b_key = format!("{prefix}.bias");
        let b = if index.get(&b_key).is_some() {
            Some(read_f32(index, &b_key)?.0)
        } else {
            None
        };
        if let (Some(wi), Some(_)) = (index.get(&i8_key), index.get(&sc_key)) {
            let &[n, k] = wi.shape.as_slice() else {
                candle_core::bail!("{i8_key}: expected 2D");
            };
            let raw = index.read_par(&i8_key).map_err(candle_core::Error::wrap)?;
            let scales = index.read_par(&sc_key).map_err(candle_core::Error::wrap)?;
            let mut w = vec![0.0f32; n * k];
            for r in 0..n {
                let off = r * 4;
                let sc = f32::from_le_bytes([scales[off], scales[off + 1], scales[off + 2], scales[off + 3]]);
                for c in 0..k {
                    w[r * k + c] = (raw[r * k + c] as i8) as f32 * sc;
                }
            }
            return Ok(Self { w, b, n, k });
        }
        let (w, sh) = read_f32(index, &format!("{prefix}.weight"))?;
        let &[n, k] = sh.as_slice() else {
            candle_core::bail!("{prefix}.weight: expected 2D, got {sh:?}");
        };
        Ok(Self { w, b, n, k })
    }

    fn load_src(src: &mut DitSource, prefix: &str) -> Result<Self> {
        match src {
            DitSource::Safe(s) => Self::load_safe(s, prefix),
            DitSource::Gguf(g) => {
                let b_key = format!("{prefix}.bias");
                let b = if g.has(&b_key) { Some(g.read_f32(&b_key)?.0) } else { None };
                let (w, sh) = g.read_f32(&format!("{prefix}.weight"))?;
                let &[n, k] = sh.as_slice() else {
                    candle_core::bail!("{prefix}.weight: expected 2D, got {sh:?}");
                };
                Ok(Self { w, b, n, k })
            }
        }
    }

    fn forward_row(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.n];
        for r in 0..self.n {
            let mut acc = self.b.as_ref().map_or(0.0, |bv| bv[r]);
            let row = &self.w[r * self.k..(r + 1) * self.k];
            for (&wv, &xv) in row.iter().zip(x.iter()) {
                acc += wv * xv;
            }
            out[r] = acc;
        }
        out
    }
}

#[cfg(feature = "webgpu")]
fn load_longcat_mat_safe(
    index: &StIndex,
    gpu: &ggml_rs_wgpu::WgpuBackend,
    prefix: &str,
    force_f32: bool,
) -> Result<ViduMat> {
    let i8_key = format!("{prefix}.weight_int8");
    let sc_key = format!("{prefix}.weight_scale");
    let b_key = format!("{prefix}.bias");
    if let (Some(winfo), Some(sinfo)) = (index.get(&i8_key), index.get(&sc_key)) {
        if winfo.dtype == Dtype::I8 && sinfo.dtype == Dtype::F32 {
            let &[n, k] = winfo.shape.as_slice() else {
                candle_core::bail!("{i8_key}: expected 2D I8 weight, got {:?}", winfo.shape);
            };
            let bias = if index.get(&b_key).is_some() {
                let (b, _) = read_f32(index, &b_key)?;
                let dv = gpu.vec(b.len());
                gpu.upload(&dv, &b);
                Some(dv)
            } else {
                None
            };
            let raw = index.read_par(&i8_key).map_err(candle_core::Error::wrap)?;
            let scales = index.read_par(&sc_key).map_err(candle_core::Error::wrap)?;
            if !force_f32 && k % 32 == 0 && ggml_rs_wgpu::WgpuBackend::supports(ggml_quants::GgmlType::Q8_0) {
                let q8 = pack_int8_per_channel_to_q8_0(&raw, &scales, n, k)?;
                let quant_bytes = q8.len() as u64;
                let qt = QuantizedTensor::from_bytes_cpu(q8, vec![n, k], ggml_quants::GgmlType::Q8_0);
                let dev = gpu.to_device_quant(qt);
                if gpu.holds(&dev) {
                    return Ok(ViduMat::from_quant_parts(dev, bias, n, k, quant_bytes));
                }
            }
            let mut vals = vec![0.0f32; n * k];
            for r in 0..n {
                let off = r * 4;
                let sc = f32::from_le_bytes([scales[off], scales[off + 1], scales[off + 2], scales[off + 3]]);
                for c in 0..k {
                    vals[r * k + c] = (raw[r * k + c] as i8) as f32 * sc;
                }
            }
            return ViduMat::from_f32_parts(gpu, &vals, bias, n, k, !force_f32, force_f32);
        }
    }
    ViduMat::load(index, gpu, prefix, !force_f32, force_f32)
}

// ---------- RAM-Cached Pre-Packed Block Structures (Zero Disk I/O in 8 GB Low-VRAM Mode!) ----------

#[cfg(feature = "webgpu")]
struct HostMatRaw {
    quant: Option<(ggml_quants::GgmlType, Vec<u8>)>,
    f32_fallback: Option<Vec<f32>>,
    bias: Option<Vec<f32>>,
    n: usize,
    k: usize,
}

#[cfg(feature = "webgpu")]
impl HostMatRaw {
    fn from_f32_packed(vals: &[f32], n: usize, k: usize, prefer_q4: bool) -> Result<Self> {
        if prefer_q4 && k % 32 == 0 && ggml_rs_wgpu::WgpuBackend::supports(ggml_quants::GgmlType::Q4_0) {
            let q4 = pack_f32_to_q4_0(vals, n, k)?;
            return Ok(Self {
                quant: Some((ggml_quants::GgmlType::Q4_0, q4)),
                f32_fallback: None,
                bias: None,
                n,
                k,
            });
        }
        if k % 32 == 0 && ggml_rs_wgpu::WgpuBackend::supports(ggml_quants::GgmlType::Q8_0) {
            let q8 = q8_0(vals);
            return Ok(Self {
                quant: Some((ggml_quants::GgmlType::Q8_0, q8)),
                f32_fallback: None,
                bias: None,
                n,
                k,
            });
        }
        Ok(Self {
            quant: None,
            f32_fallback: Some(vals.to_vec()),
            bias: None,
            n,
            k,
        })
    }

    fn upload(&self, gpu: &ggml_rs_wgpu::WgpuBackend) -> Result<ViduMat> {
        let bias = self.bias.as_ref().map(|bv| {
            let dv = gpu.vec(bv.len());
            gpu.upload(&dv, bv);
            dv
        });
        if let Some((gt, ref raw)) = self.quant {
            let qbytes = raw.len() as u64;
            let qt = QuantizedTensor::from_bytes_cpu(raw.clone(), vec![self.n, self.k], gt);
            let dev = gpu.to_device_quant(qt);
            if gpu.holds(&dev) {
                return Ok(ViduMat::from_quant_parts(dev, bias, self.n, self.k, qbytes));
            }
        }
        if let Some(ref vals) = self.f32_fallback {
            return ViduMat::from_f32_parts(gpu, vals, bias, self.n, self.k, true, false);
        }
        candle_core::bail!("HostMatRaw: failed to upload [{}, {}]", self.n, self.k)
    }
}

#[cfg(feature = "webgpu")]
struct HostLoraRaw {
    down: HostMatRaw,
    up_blocks: Vec<HostMatRaw>,
    rank: usize,
}

#[cfg(feature = "webgpu")]
impl HostLoraRaw {
    fn load_full(index: &StIndex, lora_name: &str, prefer_q4: bool) -> Result<Self> {
        let (down_v, dsh) = read_f32(index, &format!("{lora_name}.lora_down.weight"))?;
        let &[dn, dk] = dsh.as_slice() else {
            candle_core::bail!("LongCat LoRA {lora_name}: expected 2D lora_down, got {dsh:?}");
        };
        let mut up_raws: Vec<(Vec<f32>, usize, usize)> = Vec::new();
        let single_up = format!("{lora_name}.lora_up.weight");
        if index.get(&single_up).is_some() {
            let (v, sh) = read_f32(index, &single_up)?;
            up_raws.push((v, sh[0], sh[1]));
        } else {
            let mut b = 0usize;
            while index.get(&format!("{lora_name}.lora_up.blocks.{b}.weight")).is_some() {
                let (v, sh) = read_f32(index, &format!("{lora_name}.lora_up.blocks.{b}.weight"))?;
                up_raws.push((v, sh[0], sh[1]));
                b += 1;
            }
        }
        if up_raws.is_empty() {
            candle_core::bail!("LongCat LoRA {lora_name}: missing lora_up weights");
        }
        let rank = dn / up_raws.len();
        // Bake `alpha_scale` directly into `lora_up` weights once at load time -> saves 480 GPU dispatches/step!
        let alpha_scale = GpuLoraAdapter::read_alpha_scale(index, lora_name, rank);
        let down = HostMatRaw::from_f32_packed(&down_v, dn, dk, prefer_q4)?;
        let mut up_blocks = Vec::with_capacity(up_raws.len());
        for (mut uv, un, uk) in up_raws {
            if (alpha_scale - 1.0).abs() > 1e-6 {
                for v in &mut uv {
                    *v *= alpha_scale;
                }
            }
            up_blocks.push(HostMatRaw::from_f32_packed(&uv, un, uk, prefer_q4)?);
        }
        Ok(Self { down, up_blocks, rank })
    }

    fn load_parallel_slice(
        index: &StIndex,
        lora_name: &str,
        slice_idx: usize,
        n_slices: usize,
        prefer_q4: bool,
    ) -> Result<Self> {
        let (down_all, dsh) = read_f32(index, &format!("{lora_name}.lora_down.weight"))?;
        let &[dn, dk] = dsh.as_slice() else {
            candle_core::bail!("LongCat LoRA {lora_name}: expected 2D lora_down, got {dsh:?}");
        };
        if dn % n_slices != 0 {
            candle_core::bail!("LongCat LoRA {lora_name}: down rows {dn} not divisible by {n_slices}");
        }
        let rank = dn / n_slices;
        let row_start = slice_idx * rank * dk;
        let down = HostMatRaw::from_f32_packed(&down_all[row_start..row_start + rank * dk], rank, dk, prefer_q4)?;
        let (mut uv, ush) = read_f32(index, &format!("{lora_name}.lora_up.blocks.{slice_idx}.weight"))?;
        let alpha_scale = GpuLoraAdapter::read_alpha_scale(index, lora_name, rank);
        if (alpha_scale - 1.0).abs() > 1e-6 {
            for v in &mut uv {
                *v *= alpha_scale;
            }
        }
        let up = HostMatRaw::from_f32_packed(&uv, ush[0], ush[1], prefer_q4)?;
        Ok(Self { down, up_blocks: vec![up], rank })
    }

    fn upload(&self, gpu: &ggml_rs_wgpu::WgpuBackend) -> Result<GpuLoraAdapter> {
        let down = self.down.upload(gpu)?;
        let mut up_blocks = Vec::with_capacity(self.up_blocks.len());
        for u in &self.up_blocks {
            up_blocks.push(u.upload(gpu)?);
        }
        let approx_bytes = down.approx_bytes + up_blocks.iter().map(|u| u.approx_bytes).sum::<u64>();
        Ok(GpuLoraAdapter {
            down,
            up_blocks,
            rank: self.rank,
            alpha_scale: 1.0, // already baked into `up_blocks`!
            approx_bytes,
        })
    }
}

#[cfg(feature = "webgpu")]
fn resolve_host_lora(
    lora_map: &HashMap<String, String>,
    lora_idx: Option<&StIndex>,
    lookup: LoraLookup<'_>,
    prefer_q4: bool,
) -> Result<Option<HostLoraRaw>> {
    let Some(idx) = lora_idx else {
        return Ok(None);
    };
    match lookup {
        LoraLookup::Direct(name) => {
            if let Some(lname) = lora_map.get(name) {
                return Ok(Some(HostLoraRaw::load_full(idx, lname, prefer_q4)?));
            }
        }
        LoraLookup::DirectOrAlias(a, b) => {
            if let Some(lname) = lora_map.get(a).or_else(|| lora_map.get(b)) {
                return Ok(Some(HostLoraRaw::load_full(idx, lname, prefer_q4)?));
            }
        }
        LoraLookup::DirectOrParallelSlice(direct, fused, slice_idx, n_slices) => {
            if let Some(lname) = lora_map.get(direct) {
                return Ok(Some(HostLoraRaw::load_full(idx, lname, prefer_q4)?));
            }
            if let Some(lname) = lora_map.get(fused) {
                return Ok(Some(HostLoraRaw::load_parallel_slice(idx, lname, slice_idx, n_slices, prefer_q4)?));
            }
        }
    }
    Ok(None)
}

#[cfg(feature = "webgpu")]
struct HostLinearRaw {
    base: HostMatRaw,
    lora_a: Option<HostLoraRaw>,
    lora_b: Option<HostLoraRaw>,
}

#[cfg(feature = "webgpu")]
impl HostLinearRaw {
    #[allow(clippy::too_many_arguments)]
    fn load(
        src: &mut DitSource,
        weight_prefix: &str,
        lora_lookup: LoraLookup<'_>,
        lora_a_map: &HashMap<String, String>,
        lora_a_idx: Option<&StIndex>,
        lora_b_map: &HashMap<String, String>,
        lora_b_idx: Option<&StIndex>,
        prefer_q4_lora: bool,
    ) -> Result<Self> {
        let base = src.load_host_mat(weight_prefix)?;
        let lora_a = match lora_lookup {
            LoraLookup::Direct(a) => resolve_host_lora(lora_a_map, lora_a_idx, LoraLookup::Direct(a), prefer_q4_lora)?,
            LoraLookup::DirectOrAlias(a, b) => resolve_host_lora(lora_a_map, lora_a_idx, LoraLookup::DirectOrAlias(a, b), prefer_q4_lora)?,
            LoraLookup::DirectOrParallelSlice(d, f, i, n) => resolve_host_lora(lora_a_map, lora_a_idx, LoraLookup::DirectOrParallelSlice(d, f, i, n), prefer_q4_lora)?,
        };
        let lora_b = resolve_host_lora(lora_b_map, lora_b_idx, lora_lookup, prefer_q4_lora)?;
        Ok(Self { base, lora_a, lora_b })
    }

    fn upload(&self, gpu: &ggml_rs_wgpu::WgpuBackend) -> Result<LongCatLinear> {
        Ok(LongCatLinear {
            base: self.base.upload(gpu)?,
            lora_a: self.lora_a.as_ref().map(|l| l.upload(gpu)).transpose()?,
            lora_b: self.lora_b.as_ref().map(|l| l.upload(gpu)).transpose()?,
        })
    }
}

#[cfg(feature = "webgpu")]
enum HostBlockQkv {
    Fused(HostLinearRaw),
    Split { q: HostLinearRaw, k: HostLinearRaw, v: HostLinearRaw },
}

#[cfg(feature = "webgpu")]
enum HostBlockKv {
    Fused(HostLinearRaw),
    Split { k: HostLinearRaw, v: HostLinearRaw },
}

/// Complete pre-packed DiT block cached in host RAM (~165 MB) for ultra-fast zero-disk-I/O
/// PCIe streaming in 8 GB GPU (`low_vram`) mode!
#[cfg(feature = "webgpu")]
struct HostBlockRaw {
    qkv: HostBlockQkv,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    proj: HostLinearRaw,
    pre_crs_ln: Vec<f32>,
    crs_q: HostLinearRaw,
    crs_kv: HostBlockKv,
    crs_q_norm: Vec<f32>,
    crs_k_norm: Vec<f32>,
    crs_proj: HostLinearRaw,
    pre_vid_ln: Vec<f32>,
    aud_q: HostLinearRaw,
    aud_kv: HostLinearRaw,
    aud_q_norm: Vec<f32>,
    aud_k_norm: Vec<f32>,
    aud_proj: HostLinearRaw,
    w1: HostLinearRaw,
    w2: HostLinearRaw,
    w3: HostLinearRaw,
}

#[cfg(feature = "webgpu")]
fn pack_ln_mod_host(w: &[f32], b: &[f32]) -> Vec<f32> {
    let mut m = Vec::with_capacity(w.len() + b.len());
    for &v in w {
        m.push(v - 1.0);
    }
    m.extend_from_slice(b);
    m
}

#[cfg(feature = "webgpu")]
impl HostBlockRaw {
    fn upload(self, gpu: &ggml_rs_wgpu::WgpuBackend) -> Result<LongCatBlockGpu> {
        let up = |v: &[f32]| -> DeviceVec {
            let dv = gpu.vec(v.len());
            gpu.upload(&dv, v);
            dv
        };
        let qkv = match self.qkv {
            HostBlockQkv::Fused(l) => BlockQkv::Fused(l.upload(gpu)?),
            HostBlockQkv::Split { q, k, v } => BlockQkv::Split {
                q: q.upload(gpu)?,
                k: k.upload(gpu)?,
                v: v.upload(gpu)?,
            },
        };
        let crs_kv = match self.crs_kv {
            HostBlockKv::Fused(l) => BlockKv::Fused(l.upload(gpu)?),
            HostBlockKv::Split { k, v } => BlockKv::Split {
                k: k.upload(gpu)?,
                v: v.upload(gpu)?,
            },
        };
        Ok(LongCatBlockGpu {
            qkv,
            q_norm: up(&self.q_norm),
            k_norm: up(&self.k_norm),
            proj: self.proj.upload(gpu)?,
            pre_crs_ln: up(&self.pre_crs_ln),
            crs_q: self.crs_q.upload(gpu)?,
            crs_kv,
            crs_q_norm: up(&self.crs_q_norm),
            crs_k_norm: up(&self.crs_k_norm),
            crs_proj: self.crs_proj.upload(gpu)?,
            pre_vid_ln: up(&self.pre_vid_ln),
            aud_q: self.aud_q.upload(gpu)?,
            aud_kv: self.aud_kv.upload(gpu)?,
            aud_q_norm: up(&self.aud_q_norm),
            aud_k_norm: up(&self.aud_k_norm),
            aud_proj: self.aud_proj.upload(gpu)?,
            w1: self.w1.upload(gpu)?,
            w2: self.w2.upload(gpu)?,
            w3: self.w3.upload(gpu)?,
        })
    }
}

// ---------- Universal Q8_0 / Q4_0 LoRA Loader (Meituan + ComfyUI, Fused & Split) ----------

#[cfg(feature = "webgpu")]
struct GpuLoraAdapter {
    down: ViduMat,           // [n_sep * rank, in_dim] (Q8_0 -> 50% VRAM!)
    up_blocks: Vec<ViduMat>, // n_sep blocks of [out_dim / n_sep, rank] (Q8_0)
    rank: usize,
    alpha_scale: f32,
    approx_bytes: u64,
}

#[cfg(feature = "webgpu")]
impl GpuLoraAdapter {
    fn read_alpha_scale(index: &StIndex, lora_name: &str, rank: usize) -> f32 {
        if let Ok((a, _)) = read_f32(index, &format!("{lora_name}.alpha_scale")) {
            if let Some(&v) = a.first() {
                return v;
            }
        }
        if let Ok((a, _)) = read_f32(index, &format!("{lora_name}.alpha")) {
            if let Some(&v) = a.first() {
                return v / (rank.max(1) as f32);
            }
        }
        64.0 / (rank.max(1) as f32)
    }

    /// Apply `y += (multiplier * alpha_scale) * up(down(x))` using preallocated workspace buffers
    /// (and prepacked `x16` when available for `down`!).
    #[allow(clippy::too_many_arguments)]
    fn apply_add(
        &self,
        rec: &mut dyn ChainRecorder,
        x_f32: Option<&DeviceVec>,
        x16: Option<&DeviceVec>,
        y: &DeviceVec,
        rows: usize,
        multiplier: f32,
        mid_buf: &DeviceVec,
        delta_buf: &DeviceVec,
        sub_in_buf: Option<&DeviceVec>,
        sub_y_buf: Option<&DeviceVec>,
    ) {
        let scale = multiplier * self.alpha_scale;
        if scale.abs() < 1e-7 || rows == 0 {
            return;
        }
        let used_x16 = x16
            .filter(|_| self.down.supports_x16())
            .is_some_and(|x16v| self.down.forward_x16_f32(rec, x16v, mid_buf, rows));
        if !used_x16 {
            let x = x_f32.expect("LoRA fallback requires FP32 x");
            self.down.forward(rec, x, mid_buf, rows, true);
        }

        let n_sep = self.up_blocks.len();
        if n_sep == 1 {
            let out_dim = self.up_blocks[0].n;
            self.up_blocks[0].forward(rec, mid_buf, delta_buf, rows, true);
            if (scale - 1.0).abs() > 1e-6 {
                rec.scale_in_place(delta_buf, rows * out_dim, scale);
            }
            rec.add(y, delta_buf);
        } else {
            let sub_out = self.up_blocks[0].n;
            let total_out = sub_out * n_sep;
            let sub_in = sub_in_buf.expect("parallel LoRA requires sub_in_buf");
            let sub_y = sub_y_buf.expect("parallel LoRA requires sub_y_buf");
            for (bi, up) in self.up_blocks.iter().enumerate() {
                rec.copy_cols(mid_buf, sub_in, rows, self.rank, self.down.n, bi * self.rank);
                up.forward(rec, sub_in, sub_y, rows, true);
                rec.store_rows(sub_y, delta_buf, rows, sub_out, 0, total_out, bi * sub_out);
            }
            if (scale - 1.0).abs() > 1e-6 {
                rec.scale_in_place(delta_buf, rows * total_out, scale);
            }
            rec.add(y, delta_buf);
        }
    }
}

#[cfg(feature = "webgpu")]
fn index_lora_modules(index: &StIndex) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for key in index.names() {
        if let Some(lora_name) = key.strip_suffix(".lora_down.weight") {
            let mod_name = decode_lora_module_name(lora_name);
            map.insert(mod_name, lora_name.to_string());
        }
    }
    map
}

#[cfg(feature = "webgpu")]
enum LoraLookup<'a> {
    Direct(&'a str),
    DirectOrAlias(&'a str, &'a str),
    DirectOrParallelSlice(&'a str, &'a str, usize, usize),
}

#[cfg(feature = "webgpu")]
struct LongCatLinear {
    base: ViduMat,
    lora_a: Option<GpuLoraAdapter>,
    lora_b: Option<GpuLoraAdapter>,
}

#[cfg(feature = "webgpu")]
impl LongCatLinear {
    fn approx_bytes(&self) -> u64 {
        self.base.approx_bytes
            + self.lora_a.as_ref().map_or(0, |l| l.approx_bytes)
            + self.lora_b.as_ref().map_or(0, |l| l.approx_bytes)
    }

    fn supports_x16(&self) -> bool {
        self.base.supports_x16()
            && self.lora_a.as_ref().map_or(true, |l| l.down.supports_x16())
            && self.lora_b.as_ref().map_or(true, |l| l.down.supports_x16())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_ws(
        &self,
        rec: &mut dyn ChainRecorder,
        x_f32: Option<&DeviceVec>,
        x16: Option<&DeviceVec>,
        y: &DeviceVec,
        rows: usize,
        mul_a: f32,
        mul_b: f32,
        ws_mid: &DeviceVec,
        ws_delta: &DeviceVec,
        ws_sub_in: Option<&DeviceVec>,
        ws_sub_y: Option<&DeviceVec>,
    ) {
        let used_x16 = x16
            .filter(|_| self.base.supports_x16())
            .is_some_and(|x16v| self.base.forward_x16_f32(rec, x16v, y, rows));
        if !used_x16 {
            let x = x_f32.expect("LongCatLinear requires FP32 x when x16 is unavailable");
            self.base.forward(rec, x, y, rows, true);
        }
        if let Some(ref la) = self.lora_a {
            la.apply_add(rec, x_f32, x16, y, rows, mul_a, ws_mid, ws_delta, ws_sub_in, ws_sub_y);
        }
        if let Some(ref lb) = self.lora_b {
            lb.apply_add(rec, x_f32, x16, y, rows, mul_b, ws_mid, ws_delta, ws_sub_in, ws_sub_y);
        }
    }
}

#[cfg(feature = "webgpu")]
enum BlockQkv {
    Fused(LongCatLinear),
    Split {
        q: LongCatLinear,
        k: LongCatLinear,
        v: LongCatLinear,
    },
}

#[cfg(feature = "webgpu")]
impl BlockQkv {
    fn approx_bytes(&self) -> u64 {
        match self {
            Self::Fused(l) => l.approx_bytes(),
            Self::Split { q, k, v } => q.approx_bytes() + k.approx_bytes() + v.approx_bytes(),
        }
    }
    fn supports_x16(&self) -> bool {
        match self {
            Self::Fused(l) => l.supports_x16(),
            Self::Split { q, k, v } => q.supports_x16() && k.supports_x16() && v.supports_x16(),
        }
    }
}

#[cfg(feature = "webgpu")]
enum BlockKv {
    Fused(LongCatLinear),
    Split {
        k: LongCatLinear,
        v: LongCatLinear,
    },
}

#[cfg(feature = "webgpu")]
impl BlockKv {
    fn approx_bytes(&self) -> u64 {
        match self {
            Self::Fused(l) => l.approx_bytes(),
            Self::Split { k, v } => k.approx_bytes() + v.approx_bytes(),
        }
    }
}

#[cfg(feature = "webgpu")]
struct LongCatBlockGpu {
    // Self-Attention
    qkv: BlockQkv,
    q_norm: DeviceVec,
    k_norm: DeviceVec,
    proj: LongCatLinear,
    // Text Cross-Attention
    pre_crs_ln: DeviceVec,
    crs_q: LongCatLinear,
    crs_kv: BlockKv,
    crs_q_norm: DeviceVec,
    crs_k_norm: DeviceVec,
    crs_proj: LongCatLinear,
    // Audio Cross-Attention
    pre_vid_ln: DeviceVec,
    aud_q: LongCatLinear,
    aud_kv: LongCatLinear,
    aud_q_norm: DeviceVec,
    aud_k_norm: DeviceVec,
    aud_proj: LongCatLinear,
    // FFN SwiGLU
    w1: LongCatLinear,
    w2: LongCatLinear,
    w3: LongCatLinear,
}

#[cfg(feature = "webgpu")]
impl LongCatBlockGpu {
    fn approx_bytes(&self) -> u64 {
        self.qkv.approx_bytes()
            + self.proj.approx_bytes()
            + self.crs_q.approx_bytes()
            + self.crs_kv.approx_bytes()
            + self.crs_proj.approx_bytes()
            + self.aud_q.approx_bytes()
            + self.aud_kv.approx_bytes()
            + self.aud_proj.approx_bytes()
            + self.w1.approx_bytes()
            + self.w2.approx_bytes()
            + self.w3.approx_bytes()
    }
}

/// Precomputed per-timestep AdaLN modulations on GPU for all 48 layers + final layer.
/// Replaces 3.63 GB of `[24576, 512]` & `[12288, 512]` modulation matrices with ~6 MB / timestep!
#[cfg(feature = "webgpu")]
struct PrecomputedTimestepMods {
    block_adaln: Vec<DeviceVec>,       // 48 x [6 * 4096]
    block_audio_adaln: Vec<DeviceVec>, // 48 x [3 * 4096]
    final_adaln: DeviceVec,            // [2 * 4096]
}

/// Precomputed Text Cross-Attention `[K_norm, V]` cache per block (computed once per prompt!).
#[cfg(feature = "webgpu")]
pub struct TextKvCache {
    pub caption_tokens: usize,
    pub halved: bool,
    /// Per LoRA regime `(mul_a, mul_b)` -> 48 packed `[caption_tokens, 2 * 4096]` GPU buffers
    /// (packed as FP16 halves padded to 128 rows when `halved == true` -> 50% VRAM, 0 copy!).
    regimes: Vec<((f32, f32), Vec<DeviceVec>)>,
}

/// Precomputed Clean-Latent Self-Attention `[K_rope, V]` cache per block (computed once per chunk!).
#[cfg(feature = "webgpu")]
pub struct CondKvCache {
    pub cond_tokens: usize,
    pub halved: bool,
    pub kv_per_block: Vec<DeviceVec>, // 48 x [cond_tokens, 2 * 4096] (or halved FP16 words)
}

/// Precomputed Per-Chunk Audio Cross-Attention `[K_norm, V]` cache per block (computed once per chunk!).
#[cfg(feature = "webgpu")]
pub struct AudioKvCache {
    pub noisy_frames: usize,
    pub halved: bool,
    /// 48 blocks x `[noisy_frames][DIT_AUDIO_TOKENS * 2 * 4096]` (or halved FP16 words).
    pub kv_per_block: Vec<Vec<DeviceVec>>,
}

#[cfg(feature = "webgpu")]
#[inline]
fn run_full_attn(
    rec: &mut dyn ChainRecorder,
    q: &DeviceVec,
    kv: &DeviceVec,
    halved: bool,
    out: &DeviceVec,
    rows: usize,
    kv_len: usize,
    scale: f32,
) {
    if halved {
        let ok = rec.attention_rows_full_halved(
            q,
            kv,
            out,
            rows,
            DIT_HEADS,
            DIT_HEADS,
            DIT_HEAD_DIM,
            kv_len,
            scale,
        );
        assert!(ok, "LongCat DiT: attention_rows_full_halved unexpectedly returned false");
    } else {
        rec.attention_rows_full(
            q,
            kv,
            out,
            rows,
            DIT_HEADS,
            DIT_HEADS,
            DIT_HEAD_DIM,
            kv_len,
            scale,
        );
    }
}

/// Reusable preallocated GPU workspace for zero-allocation 48-layer denoising loops!
#[cfg(feature = "webgpu")]
pub struct LongCatWorkspace {
    noisy_tokens: usize,
    cond_tokens: usize,
    spatial: usize,
    caption_tokens: usize,
    halved_kv: bool,
    x_buf: DeviceVec,
    xm_buf: DeviceVec,
    x16_4096: Option<DeviceVec>,
    zero_mod_4096: DeviceVec,
    qkv_buf: Option<DeviceVec>,
    q_buf: DeviceVec,
    qn_buf: DeviceVec,
    k_buf: DeviceVec,
    kn_buf: DeviceVec,
    v_buf: DeviceVec,
    kv_full: DeviceVec,
    attn_buf: DeviceVec,
    proj_buf: DeviceVec,
    crs_attn_buf: DeviceVec,
    aud_q_all: DeviceVec,
    aud_q_frame: DeviceVec,
    aud_attn_frame: DeviceVec,
    aud_attn_all: DeviceVec,
    aud_norm_all: DeviceVec,
    ffn_g: DeviceVec,
    ffn_u: DeviceVec,
    ffn_act: DeviceVec,
    final_out: DeviceVec,
    lora_mid: DeviceVec,
    lora_delta: DeviceVec,
    lora_sub_in: DeviceVec,
    lora_sub_y: DeviceVec,
}

#[cfg(feature = "webgpu")]
impl LongCatWorkspace {
    fn new(
        gpu: &ggml_rs_wgpu::WgpuBackend,
        noisy_tokens: usize,
        cond_tokens: usize,
        spatial: usize,
        caption_tokens: usize,
        need_fused_qkv: bool,
        halved_kv: bool,
    ) -> Self {
        let total_kv = cond_tokens + noisy_tokens;
        let x16_words = gpu.x16_tiled_words(noisy_tokens, DIT_HIDDEN);
        let x16_4096 = (x16_words > 0).then(|| gpu.vec(x16_words));
        let zero_mod_4096 = gpu.vec(DIT_HIDDEN);
        gpu.zero(&zero_mod_4096);

        let kv_full = if halved_kv {
            let dv = gpu.vec(total_kv.div_ceil(128) * 128 * DIT_HIDDEN);
            gpu.zero(&dv);
            dv
        } else {
            gpu.vec(total_kv * DIT_HIDDEN * 2)
        };
        let attn_len = gpu
            .attention_rows_full_out_len(noisy_tokens, DIT_HEADS, DIT_HEAD_DIM, total_kv)
            .max(noisy_tokens * DIT_HIDDEN);
        let crs_len = gpu
            .attention_rows_full_out_len(noisy_tokens, DIT_HEADS, DIT_HEAD_DIM, caption_tokens.max(1))
            .max(noisy_tokens * DIT_HIDDEN);
        let aud_len = gpu
            .attention_rows_full_out_len(spatial, DIT_HEADS, DIT_HEAD_DIM, DIT_AUDIO_TOKENS)
            .max(spatial * DIT_HIDDEN);
        let max_lora_out = if need_fused_qkv {
            DIT_HIDDEN * 3
        } else {
            DIT_FFN_DIM
        };
        Self {
            noisy_tokens,
            cond_tokens,
            spatial,
            caption_tokens,
            halved_kv,
            x_buf: gpu.vec(noisy_tokens * DIT_HIDDEN),
            xm_buf: gpu.vec(noisy_tokens * DIT_HIDDEN),
            x16_4096,
            zero_mod_4096,
            qkv_buf: need_fused_qkv.then(|| gpu.vec(noisy_tokens * DIT_HIDDEN * 3)),
            q_buf: gpu.vec(noisy_tokens * DIT_HIDDEN),
            qn_buf: gpu.vec(noisy_tokens * DIT_HIDDEN),
            k_buf: gpu.vec(noisy_tokens * DIT_HIDDEN),
            kn_buf: gpu.vec(noisy_tokens * DIT_HIDDEN),
            v_buf: gpu.vec(noisy_tokens * DIT_HIDDEN),
            kv_full,
            attn_buf: gpu.vec(attn_len),
            proj_buf: gpu.vec(noisy_tokens * DIT_HIDDEN),
            crs_attn_buf: gpu.vec(crs_len),
            aud_q_all: gpu.vec(noisy_tokens * DIT_HIDDEN),
            aud_q_frame: gpu.vec(spatial * DIT_HIDDEN),
            aud_attn_frame: gpu.vec(aud_len),
            aud_attn_all: gpu.vec(noisy_tokens * DIT_HIDDEN),
            aud_norm_all: gpu.vec(noisy_tokens * DIT_HIDDEN),
            ffn_g: gpu.vec(noisy_tokens * DIT_FFN_DIM),
            ffn_u: gpu.vec(noisy_tokens * DIT_FFN_DIM),
            ffn_act: gpu.vec(noisy_tokens * DIT_FFN_DIM),
            final_out: gpu.vec(noisy_tokens * 64),
            // Rank up to 384 (3 * 128 for fused QKV LoRA)
            lora_mid: gpu.vec(noisy_tokens * 384),
            lora_delta: gpu.vec(noisy_tokens * max_lora_out),
            lora_sub_in: gpu.vec(noisy_tokens * 128),
            lora_sub_y: gpu.vec(noisy_tokens * DIT_HIDDEN),
        }
    }

    fn matches(
        &self,
        noisy_tokens: usize,
        cond_tokens: usize,
        spatial: usize,
        caption_tokens: usize,
        halved_kv: bool,
    ) -> bool {
        self.noisy_tokens == noisy_tokens
            && self.cond_tokens == cond_tokens
            && self.spatial == spatial
            && self.caption_tokens == caption_tokens
            && self.halved_kv == halved_kv
    }
}

/// Complete native WebGPU `LongCatVideoAvatarTransformer3DModel` (48 layers: GGUF `Q4_K_M`,
/// official `base_model_int8`, or BF16 + Universal DMD/OPSD LoRA + Halved FP16 KV Caching +
/// Precomputed AdaLN + Fast RAM-Cached Block Streaming for 8 GB GPUs).
#[cfg(feature = "webgpu")]
pub struct LongCatAvatarDit {
    gpu: ggml_rs_wgpu::WgpuBackend,
    dit_path: PathBuf,
    is_comfy_layout: bool,
    pub low_vram: bool,
    pub use_halved_kv: bool,
    pub quant_label: String,
    pub approx_bytes: u64,
    pub resident_blocks: usize,
    // Input embedders
    x_proj_w: Vec<f32>, // [4096, 64]
    x_proj_b: Vec<f32>, // [4096]
    t_mlp0: HostLinear, // 256 -> 512
    t_mlp2: HostLinear, // 512 -> 512
    y_proj0: ViduMat,   // 4096 -> 4096
    y_proj2: ViduMat,   // 4096 -> 4096
    // AudioProjModel
    aud_proj1: HostLinear,    // 32000 -> 512
    aud_proj1_vf: HostLinear, // 51200 -> 512
    aud_proj2: HostLinear,    // 512 -> 512
    aud_proj3: HostLinear,    // 512 -> 32*768
    aud_norm_w: Vec<f32>,
    aud_norm_b: Vec<f32>,
    // All 48 DiT blocks (weights within `gpu.budget` live in GPU VRAM; overflow weights live in
    // Vulkan pinned Host RAM `oaiy-host-weight` and stream in-pass through 2-slot `stream_slots`!).
    blocks: Vec<LongCatBlockGpu>,
    // Precomputed AdaLN modulation cache keyed by `t.to_bits()` (0 MB weight VRAM!).
    precomputed_mods: HashMap<u32, PrecomputedTimestepMods>,
    // On-GPU FinalLayer_FP32 projection (`4096 -> 64` F32 -> 1 MB VRAM, eliminates 36 MB readback!)
    final_linear_gpu: ViduMat,
    // Dual-LoRA mix schedule
    pub has_lora_a: bool,
    pub has_lora_b: bool,
    pub mix_alpha: f32,
    pub mix_steps: usize,
}

#[cfg(feature = "webgpu")]
impl LongCatAvatarDit {
    #[allow(clippy::too_many_arguments)]
    fn load_host_block(
        src: &mut DitSource,
        i: usize,
        is_comfy: bool,
        lora_a_map: &HashMap<String, String>,
        lora_a_idx: Option<&StIndex>,
        lora_b_map: &HashMap<String, String>,
        lora_b_idx: Option<&StIndex>,
        prefer_q4_lora: bool,
    ) -> Result<HostBlockRaw> {
        let bp = format!("blocks.{i}");

        let (qkv, q_norm, k_norm, proj, pre_crs_ln, crs_q, crs_kv, crs_q_norm, crs_k_norm, crs_proj, pre_vid_ln) =
            if is_comfy {
                let q = HostLinearRaw::load(
                    src, &format!("{bp}.self_attn.q"),
                    LoraLookup::DirectOrParallelSlice(&format!("{bp}.self_attn.q"), &format!("{bp}.attn.qkv"), 0, 3),
                    lora_a_map, lora_a_idx, lora_b_map, lora_b_idx, prefer_q4_lora,
                )?;
                let k = HostLinearRaw::load(
                    src, &format!("{bp}.self_attn.k"),
                    LoraLookup::DirectOrParallelSlice(&format!("{bp}.self_attn.k"), &format!("{bp}.attn.qkv"), 1, 3),
                    lora_a_map, lora_a_idx, lora_b_map, lora_b_idx, prefer_q4_lora,
                )?;
                let v = HostLinearRaw::load(
                    src, &format!("{bp}.self_attn.v"),
                    LoraLookup::DirectOrParallelSlice(&format!("{bp}.self_attn.v"), &format!("{bp}.attn.qkv"), 2, 3),
                    lora_a_map, lora_a_idx, lora_b_map, lora_b_idx, prefer_q4_lora,
                )?;
                let proj = HostLinearRaw::load(
                    src, &format!("{bp}.self_attn.o"),
                    LoraLookup::DirectOrAlias(&format!("{bp}.self_attn.o"), &format!("{bp}.attn.proj")),
                    lora_a_map, lora_a_idx, lora_b_map, lora_b_idx, prefer_q4_lora,
                )?;
                let crs_q = HostLinearRaw::load(
                    src, &format!("{bp}.cross_attn.q"),
                    LoraLookup::DirectOrAlias(&format!("{bp}.cross_attn.q"), &format!("{bp}.cross_attn.q_linear")),
                    lora_a_map, lora_a_idx, lora_b_map, lora_b_idx, prefer_q4_lora,
                )?;
                let crs_k = HostLinearRaw::load(
                    src, &format!("{bp}.cross_attn.k"),
                    LoraLookup::DirectOrParallelSlice(&format!("{bp}.cross_attn.k"), &format!("{bp}.cross_attn.kv_linear"), 0, 2),
                    lora_a_map, lora_a_idx, lora_b_map, lora_b_idx, prefer_q4_lora,
                )?;
                let crs_v = HostLinearRaw::load(
                    src, &format!("{bp}.cross_attn.v"),
                    LoraLookup::DirectOrParallelSlice(&format!("{bp}.cross_attn.v"), &format!("{bp}.cross_attn.kv_linear"), 1, 2),
                    lora_a_map, lora_a_idx, lora_b_map, lora_b_idx, prefer_q4_lora,
                )?;
                let crs_proj = HostLinearRaw::load(
                    src, &format!("{bp}.cross_attn.o"),
                    LoraLookup::DirectOrAlias(&format!("{bp}.cross_attn.o"), &format!("{bp}.cross_attn.proj")),
                    lora_a_map, lora_a_idx, lora_b_map, lora_b_idx, prefer_q4_lora,
                )?;

                let (qn, _) = src.read_f32(&format!("{bp}.self_attn.norm_q.weight"))?;
                let (kn, _) = src.read_f32(&format!("{bp}.self_attn.norm_k.weight"))?;
                let (pcl_w, _) = src.read_f32(&format!("{bp}.norm3.weight"))?;
                let (pcl_b, _) = src.read_f32(&format!("{bp}.norm3.bias"))?;
                let (cqn, _) = src.read_f32(&format!("{bp}.cross_attn.norm_q.weight"))?;
                let (ckn, _) = src.read_f32(&format!("{bp}.cross_attn.norm_k.weight"))?;
                let (pvl_w, _) = src.read_f32(&format!("{bp}.norm_x.weight"))?;
                let (pvl_b, _) = src.read_f32(&format!("{bp}.norm_x.bias"))?;

                (
                    HostBlockQkv::Split { q, k, v },
                    qn,
                    kn,
                    proj,
                    pack_ln_mod_host(&pcl_w, &pcl_b),
                    crs_q,
                    HostBlockKv::Split { k: crs_k, v: crs_v },
                    cqn,
                    ckn,
                    crs_proj,
                    pack_ln_mod_host(&pvl_w, &pvl_b),
                )
            } else {
                let qkv = HostLinearRaw::load(
                    src, &format!("{bp}.attn.qkv"),
                    LoraLookup::Direct(&format!("{bp}.attn.qkv")),
                    lora_a_map, lora_a_idx, lora_b_map, lora_b_idx, prefer_q4_lora,
                )?;
                let proj = HostLinearRaw::load(
                    src, &format!("{bp}.attn.proj"),
                    LoraLookup::DirectOrAlias(&format!("{bp}.attn.proj"), &format!("{bp}.self_attn.o")),
                    lora_a_map, lora_a_idx, lora_b_map, lora_b_idx, prefer_q4_lora,
                )?;
                let crs_q = HostLinearRaw::load(
                    src, &format!("{bp}.cross_attn.q_linear"),
                    LoraLookup::DirectOrAlias(&format!("{bp}.cross_attn.q_linear"), &format!("{bp}.cross_attn.q")),
                    lora_a_map, lora_a_idx, lora_b_map, lora_b_idx, prefer_q4_lora,
                )?;
                let crs_kv = HostLinearRaw::load(
                    src, &format!("{bp}.cross_attn.kv_linear"),
                    LoraLookup::Direct(&format!("{bp}.cross_attn.kv_linear")),
                    lora_a_map, lora_a_idx, lora_b_map, lora_b_idx, prefer_q4_lora,
                )?;
                let crs_proj = HostLinearRaw::load(
                    src, &format!("{bp}.cross_attn.proj"),
                    LoraLookup::DirectOrAlias(&format!("{bp}.cross_attn.proj"), &format!("{bp}.cross_attn.o")),
                    lora_a_map, lora_a_idx, lora_b_map, lora_b_idx, prefer_q4_lora,
                )?;

                let (qn, _) = src.read_f32(&format!("{bp}.attn.q_norm.weight"))?;
                let (kn, _) = src.read_f32(&format!("{bp}.attn.k_norm.weight"))?;
                let (pcl_w, _) = src.read_f32(&format!("{bp}.pre_crs_attn_norm.weight"))?;
                let (pcl_b, _) = src.read_f32(&format!("{bp}.pre_crs_attn_norm.bias"))?;
                let (cqn, _) = src.read_f32(&format!("{bp}.cross_attn.q_norm.weight"))?;
                let (ckn, _) = src.read_f32(&format!("{bp}.cross_attn.k_norm.weight"))?;
                let (pvl_w, _) = src.read_f32(&format!("{bp}.pre_video_crs_attn_norm.weight"))?;
                let (pvl_b, _) = src.read_f32(&format!("{bp}.pre_video_crs_attn_norm.bias"))?;

                (
                    HostBlockQkv::Fused(qkv),
                    qn,
                    kn,
                    proj,
                    pack_ln_mod_host(&pcl_w, &pcl_b),
                    crs_q,
                    HostBlockKv::Fused(crs_kv),
                    cqn,
                    ckn,
                    crs_proj,
                    pack_ln_mod_host(&pvl_w, &pvl_b),
                )
            };

        let aud_q = HostLinearRaw::load(
            src, &format!("{bp}.audio_cross_attn.q_linear"),
            LoraLookup::Direct(&format!("{bp}.audio_cross_attn.q_linear")),
            lora_a_map, lora_a_idx, lora_b_map, lora_b_idx, prefer_q4_lora,
        )?;
        let aud_kv = HostLinearRaw::load(
            src, &format!("{bp}.audio_cross_attn.kv_linear"),
            LoraLookup::Direct(&format!("{bp}.audio_cross_attn.kv_linear")),
            lora_a_map, lora_a_idx, lora_b_map, lora_b_idx, prefer_q4_lora,
        )?;
        let aud_proj = HostLinearRaw::load(
            src, &format!("{bp}.audio_cross_attn.proj"),
            LoraLookup::Direct(&format!("{bp}.audio_cross_attn.proj")),
            lora_a_map, lora_a_idx, lora_b_map, lora_b_idx, prefer_q4_lora,
        )?;
        let (aqn, _) = src.read_f32(&format!("{bp}.audio_cross_attn.q_norm.weight"))?;
        let (akn, _) = src.read_f32(&format!("{bp}.audio_cross_attn.k_norm.weight"))?;

        let w1 = HostLinearRaw::load(
            src, &format!("{bp}.ffn.w1"),
            LoraLookup::Direct(&format!("{bp}.ffn.w1")),
            lora_a_map, lora_a_idx, lora_b_map, lora_b_idx, prefer_q4_lora,
        )?;
        let w2 = HostLinearRaw::load(
            src, &format!("{bp}.ffn.w2"),
            LoraLookup::Direct(&format!("{bp}.ffn.w2")),
            lora_a_map, lora_a_idx, lora_b_map, lora_b_idx, prefer_q4_lora,
        )?;
        let w3 = HostLinearRaw::load(
            src, &format!("{bp}.ffn.w3"),
            LoraLookup::Direct(&format!("{bp}.ffn.w3")),
            lora_a_map, lora_a_idx, lora_b_map, lora_b_idx, prefer_q4_lora,
        )?;

        Ok(HostBlockRaw {
            qkv,
            q_norm,
            k_norm,
            proj,
            pre_crs_ln,
            crs_q,
            crs_kv,
            crs_q_norm,
            crs_k_norm,
            crs_proj,
            pre_vid_ln,
            aud_q,
            aud_kv,
            aud_q_norm: aqn,
            aud_k_norm: akn,
            aud_proj,
            w1,
            w2,
            w3,
        })
    }

    fn compute_t_emb_silu(t_mlp0: &HostLinear, t_mlp2: &HostLinear, ts: f32) -> Vec<f32> {
        let freq = timestep_sinusoidal_embedding(ts, DIT_FREQ_DIM);
        let mut h = t_mlp0.forward_row(&freq);
        for v in &mut h {
            *v = *v / (1.0 + (-*v).exp());
        }
        let mut out = t_mlp2.forward_row(&h);
        for v in &mut out {
            *v = *v / (1.0 + (-*v).exp());
        }
        out
    }

    fn precompute_modulations_for_timesteps(
        src: &mut DitSource,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        is_comfy: bool,
        t_mlp0: &HostLinear,
        t_mlp2: &HostLinear,
        timesteps: &[f32],
    ) -> Result<HashMap<u32, PrecomputedTimestepMods>> {
        let mut unique_ts: Vec<f32> = Vec::new();
        for &t in timesteps {
            if !unique_ts.iter().any(|&u| u.to_bits() == t.to_bits()) {
                unique_ts.push(t);
            }
        }
        let t_silus: Vec<Vec<f32>> = unique_ts
            .iter()
            .map(|&t| Self::compute_t_emb_silu(t_mlp0, t_mlp2, t))
            .collect();

        let final_key = if is_comfy { "head.modulation.1" } else { "final_layer.adaLN_modulation.1" };
        let final_batch = src.eval_host_linear_batch(final_key, &t_silus)?;

        let mut per_t_block: Vec<Vec<DeviceVec>> = (0..unique_ts.len())
            .map(|_| Vec::with_capacity(DIT_DEPTH))
            .collect();
        let mut per_t_audio: Vec<Vec<DeviceVec>> = (0..unique_ts.len())
            .map(|_| Vec::with_capacity(DIT_DEPTH))
            .collect();

        for i in 0..DIT_DEPTH {
            let adaln_key = if is_comfy {
                format!("blocks.{i}.modulation.1")
            } else {
                format!("blocks.{i}.adaLN_modulation.1")
            };
            let aud_key = if is_comfy {
                format!("blocks.{i}.audio_modulation.1")
            } else {
                format!("blocks.{i}.audio_adaLN_modulation.1")
            };
            let b_outs = src.eval_host_linear_batch(&adaln_key, &t_silus)?;
            let a_outs = src.eval_host_linear_batch(&aud_key, &t_silus)?;
            for ti in 0..unique_ts.len() {
                let bv = gpu.vec(b_outs[ti].len());
                gpu.upload(&bv, &b_outs[ti]);
                per_t_block[ti].push(bv);
                let av = gpu.vec(a_outs[ti].len());
                gpu.upload(&av, &a_outs[ti]);
                per_t_audio[ti].push(av);
            }
        }

        let mut map = HashMap::with_capacity(unique_ts.len());
        for (ti, &t) in unique_ts.iter().enumerate() {
            let fv = gpu.vec(final_batch[ti].len());
            gpu.upload(&fv, &final_batch[ti]);
            map.insert(
                t.to_bits(),
                PrecomputedTimestepMods {
                    block_adaln: std::mem::take(&mut per_t_block[ti]),
                    block_audio_adaln: std::mem::take(&mut per_t_audio[ti]),
                    final_adaln: fv,
                },
            );
        }
        Ok(map)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load(
        dit_path: &Path,
        lora_a_path: Option<&Path>,
        lora_b_path: Option<&Path>,
        mix_alpha: f32,
        mix_steps: usize,
        low_vram: bool,
        default_steps: usize,
        gpu: ggml_rs_wgpu::WgpuBackend,
        report: &mut dyn FnMut(&str),
    ) -> Result<Self> {
        let mut src = DitSource::open(dit_path)?;
        let is_comfy_layout = src.has("patch_embedding.weight") || src.has("blocks.0.self_attn.q.weight");
        let quant_label = match &src {
            DitSource::Gguf(g) => {
                let dt = g
                    .dtype("blocks.0.self_attn.q.weight")
                    .or_else(|| g.dtype("blocks.0.attn.qkv.weight"))
                    .map(|d| format!("{d:?}"))
                    .unwrap_or_else(|| "GGUF".into());
                format!("GGUF-{dt}")
            }
            DitSource::Safe(s) => {
                if s.get("blocks.0.attn.qkv.weight_int8").is_some() {
                    "INT8->Q8_0".into()
                } else {
                    "BF16->Q8_0".into()
                }
            }
        };

        let lora_a_idx = match lora_a_path.filter(|p| p.exists()) {
            Some(p) => Some(StIndex::open_file(p).map_err(|e| err(format!("open loraA {}: {e}", p.display())))?),
            None => None,
        };
        let lora_b_idx = match lora_b_path.filter(|p| p.exists()) {
            Some(p) => Some(StIndex::open_file(p).map_err(|e| err(format!("open loraB {}: {e}", p.display())))?),
            None => None,
        };
        let lora_a_map = lora_a_idx.as_ref().map(index_lora_modules).unwrap_or_default();
        let lora_b_map = lora_b_idx.as_ref().map(index_lora_modules).unwrap_or_default();

        let env_low_vram = std::env::var("OAIY_LONGCAT_LOW_VRAM")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let low_vram_eff = low_vram || env_low_vram;
        let prefer_q4_lora = low_vram_eff;
        let use_halved_kv = gpu.f16_tensor_cores();

        report(&format!(
            "Loading LongCat-Video-Avatar DiT (48 layers, {quant_label}, low_vram={low_vram_eff}, fp16_kv={use_halved_kv}, loraA={}, loraB={})",
            lora_a_idx.is_some(),
            lora_b_idx.is_some(),
        ));

        let (x_proj_w, _) = src.read_f32(if is_comfy_layout { "patch_embedding.weight" } else { "x_embedder.proj.weight" })?;
        let (x_proj_b, _) = src.read_f32(if is_comfy_layout { "patch_embedding.bias" } else { "x_embedder.proj.bias" })?;
        let t_mlp0 = HostLinear::load_src(&mut src, if is_comfy_layout { "time_embedding.mlp.0" } else { "t_embedder.mlp.0" })?;
        let t_mlp2 = HostLinear::load_src(&mut src, if is_comfy_layout { "time_embedding.mlp.2" } else { "t_embedder.mlp.2" })?;
        let y_proj0 = src.load_mat(&gpu, if is_comfy_layout { "text_embedding.0" } else { "y_embedder.y_proj.0" }, false)?;
        let y_proj2 = src.load_mat(&gpu, if is_comfy_layout { "text_embedding.2" } else { "y_embedder.y_proj.2" }, false)?;

        let aud_pfx = if is_comfy_layout { "multitalk_audio_proj" } else { "audio_proj" };
        let aud_proj1 = HostLinear::load_src(&mut src, &format!("{aud_pfx}.proj1"))?;
        let aud_proj1_vf = HostLinear::load_src(&mut src, &format!("{aud_pfx}.proj1_vf"))?;
        let aud_proj2 = HostLinear::load_src(&mut src, &format!("{aud_pfx}.proj2"))?;
        let aud_proj3 = HostLinear::load_src(&mut src, &format!("{aud_pfx}.proj3"))?;
        let (aud_norm_w, _) = src.read_f32(&format!("{aud_pfx}.norm.weight"))?;
        let (aud_norm_b, _) = src.read_f32(&format!("{aud_pfx}.norm.bias"))?;

        // Precompute AdaLN modulations (drops 3.63 GB of modulation weights!).
        // In `low_vram` mode cache only `t=0` + the active `default_steps` schedule (~35 MB vs ~115 MB).
        report("Precomputing LongCat AdaLN modulations (saving ~3.6 GB VRAM/RAM)...");
        let mut pre_ts = vec![0.0f32];
        if low_vram_eff {
            let sched = FlowMatchSchedule::build(default_steps.max(1), true, DEFAULT_SHIFT);
            pre_ts.extend_from_slice(&sched.timesteps);
        } else {
            for st in [4usize, 6, 8] {
                let sched = FlowMatchSchedule::build(st, true, DEFAULT_SHIFT);
                pre_ts.extend_from_slice(&sched.timesteps);
            }
        }
        let precomputed_mods = Self::precompute_modulations_for_timesteps(
            &mut src,
            &gpu,
            is_comfy_layout,
            &t_mlp0,
            &t_mlp2,
            &pre_ts,
        )?;
        let mods_bytes = (precomputed_mods.len() * DIT_DEPTH * (6 + 3) * DIT_HIDDEN * 4) as u64;

        let final_linear_gpu = src.load_mat(
            &gpu,
            if is_comfy_layout { "head.head" } else { "final_layer.linear" },
            true, // keep 64x4096 final projection in crisp F32 (1 MB!)
        )?;

        let mut total_model_bytes = y_proj0.approx_bytes + y_proj2.approx_bytes + final_linear_gpu.approx_bytes + mods_bytes;
        let mut blocks: Vec<LongCatBlockGpu> = Vec::with_capacity(DIT_DEPTH);
        let sync_1f = gpu.vec(1);
        for i in 0..DIT_DEPTH {
            if i % 8 == 0 {
                report(&format!(
                    "Loading LongCat DiT blocks {}/{} ({quant_label}, gpu={} MB, host_pinned={} MB)...",
                    i + 1,
                    DIT_DEPTH,
                    gpu.used_weight_bytes() / (1024 * 1024),
                    (gpu.streamed() + gpu.filed()) / (1024 * 1024),
                ));
            }
            let hblk = Self::load_host_block(
                &mut src,
                i,
                is_comfy_layout,
                &lora_a_map,
                lora_a_idx.as_ref(),
                &lora_b_map,
                lora_b_idx.as_ref(),
                prefer_q4_lora,
            )?;
            let blk = hblk.upload(&gpu)?;
            total_model_bytes += blk.approx_bytes();
            blocks.push(blk);
            // Flush wgpu's queue.write_buffer BAR/VRAM staging belt every 2 blocks so staging
            // never accumulates multi-GB spikes during model load on 8 GB GPUs!
            if i % 2 == 1 || i + 1 == DIT_DEPTH {
                let mut r = gpu.begin();
                r.keep_groups(false);
                r.read(&sync_1f);
                let _ = r.finish();
            }
        }
        drop(sync_1f);
        gpu.release_cached();

        let overflow_bytes = gpu.streamed() + gpu.filed();
        let gpu_q_bytes = gpu.used_weight_bytes();
        let total_q = gpu_q_bytes + overflow_bytes;
        let resident_blocks = if overflow_bytes == 0 || total_q == 0 {
            DIT_DEPTH
        } else {
            ((gpu_q_bytes as f64 / total_q as f64) * DIT_DEPTH as f64)
                .round()
                .clamp(0.0, DIT_DEPTH as f64) as usize
        };
        let approx_bytes = total_model_bytes.saturating_sub(overflow_bytes);

        Ok(Self {
            gpu,
            dit_path: dit_path.to_path_buf(),
            is_comfy_layout,
            low_vram: low_vram_eff,
            use_halved_kv,
            quant_label,
            approx_bytes,
            resident_blocks,
            x_proj_w,
            x_proj_b,
            t_mlp0,
            t_mlp2,
            y_proj0,
            y_proj2,
            aud_proj1,
            aud_proj1_vf,
            aud_proj2,
            aud_proj3,
            aud_norm_w,
            aud_norm_b,
            blocks,
            precomputed_mods,
            final_linear_gpu,
            has_lora_a: lora_a_idx.is_some(),
            has_lora_b: lora_b_idx.is_some(),
            mix_alpha,
            mix_steps,
        })
    }

    /// Dual-LoRA `(dmd_mul, opsd_mul)` for denoising step `step_idx`.
    pub fn lora_multipliers(&self, step_idx: usize) -> (f32, f32) {
        if self.has_lora_a && self.has_lora_b {
            if step_idx < self.mix_steps {
                (self.mix_alpha, 1.0 - self.mix_alpha)
            } else {
                (0.0, 1.0)
            }
        } else if self.has_lora_a {
            (1.0, 0.0)
        } else if self.has_lora_b {
            (0.0, 1.0)
        } else {
            (0.0, 0.0)
        }
    }

    /// Ensure AdaLN modulations for `timesteps` are cached on GPU (instant hit for 0.0 + 4/6/8-step distill!).
    pub fn ensure_timestep_mods(&mut self, timesteps: &[f32]) -> Result<()> {
        let missing: Vec<f32> = timesteps
            .iter()
            .copied()
            .filter(|t| !self.precomputed_mods.contains_key(&t.to_bits()))
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        let mut src = DitSource::open(&self.dit_path)?;
        let extra = Self::precompute_modulations_for_timesteps(
            &mut src,
            &self.gpu,
            self.is_comfy_layout,
            &self.t_mlp0,
            &self.t_mlp2,
            &missing,
        )?;
        self.precomputed_mods.extend(extra);
        Ok(())
    }

    /// Project UMT5 caption embeddings `[seq, 4096]` through `y_embedder`.
    pub fn project_caption(&self, caption_umt5: &[f32], seq: usize) -> DeviceVec {
        let x = self.gpu.vec(seq * DIT_HIDDEN);
        let mid = self.gpu.vec(seq * DIT_HIDDEN);
        let act = self.gpu.vec(seq * DIT_HIDDEN);
        let out = self.gpu.vec(seq * DIT_HIDDEN);
        self.gpu.upload(&x, caption_umt5);
        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        self.y_proj0.forward(&mut *rec, &x, &mid, seq, true);
        rec.gelu(&mid, &act, seq * DIT_HIDDEN);
        self.y_proj2.forward(&mut *rec, &act, &out, seq, true);
        rec.send();
        out
    }

    /// Precompute Text Cross-Attention `[K_norm, V]` across all 48 layers ONCE per prompt!
    /// In `low_vram` mode, uploads ONLY `crs_kv` + `crs_k_norm` (~20 MB/block) from RAM!
    pub fn precompute_text_kv(&self, caption_dev: &DeviceVec, caption_tokens: usize) -> Result<TextKvCache> {
        let mut regimes_list: Vec<(f32, f32)> = vec![self.lora_multipliers(0)];
        let late = self.lora_multipliers(self.mix_steps);
        if (late.0 - regimes_list[0].0).abs() > 1e-5 || (late.1 - regimes_list[0].1).abs() > 1e-5 {
            regimes_list.push(late);
        }
        let halved = self.use_halved_kv;
        let kv_f32_tmp = (!self.is_comfy_layout).then(|| self.gpu.vec(caption_tokens * DIT_HIDDEN * 2));
        let k_tmp = self.gpu.vec(caption_tokens * DIT_HIDDEN);
        let kn_tmp = self.gpu.vec(caption_tokens * DIT_HIDDEN);
        let v_tmp = self.gpu.vec(caption_tokens * DIT_HIDDEN);
        let lora_mid = self.gpu.vec(caption_tokens * 256);
        let lora_delta = self.gpu.vec(caption_tokens * DIT_HIDDEN * 2);
        let lora_sub_in = self.gpu.vec(caption_tokens * 128);
        let lora_sub_y = self.gpu.vec(caption_tokens * DIT_HIDDEN);

        let mut regimes = Vec::with_capacity(regimes_list.len());
        for &(mul_a, mul_b) in &regimes_list {
            let mut per_blk = Vec::with_capacity(DIT_DEPTH);
            let mut rec = self.gpu.begin();
            rec.keep_groups(false);
            for (i, blk) in self.blocks.iter().enumerate() {
                let kv_out = if halved {
                    let dv = self.gpu.vec(caption_tokens.div_ceil(128) * 128 * DIT_HIDDEN);
                    self.gpu.zero(&dv);
                    dv
                } else {
                    self.gpu.vec(caption_tokens * DIT_HIDDEN * 2)
                };

                match &blk.crs_kv {
                    BlockKv::Fused(lin) => {
                        let tmp = kv_f32_tmp.as_ref().unwrap();
                        lin.forward_ws(
                            &mut *rec, Some(caption_dev), None, tmp, caption_tokens,
                            mul_a, mul_b, &lora_mid, &lora_delta, Some(&lora_sub_in), Some(&lora_sub_y),
                        );
                        rec.copy_cols(tmp, &k_tmp, caption_tokens, DIT_HIDDEN, DIT_HIDDEN * 2, 0);
                        rec.copy_cols(tmp, &v_tmp, caption_tokens, DIT_HIDDEN, DIT_HIDDEN * 2, DIT_HIDDEN);
                    }
                    BlockKv::Split { k, v } => {
                        k.forward_ws(
                            &mut *rec, Some(caption_dev), None, &k_tmp, caption_tokens,
                            mul_a, mul_b, &lora_mid, &lora_delta, None, None,
                        );
                        v.forward_ws(
                            &mut *rec, Some(caption_dev), None, &v_tmp, caption_tokens,
                            mul_a, mul_b, &lora_mid, &lora_delta, None, None,
                        );
                    }
                }
                rec.rmsnorm_rows(&k_tmp, &blk.crs_k_norm, &kn_tmp, caption_tokens * DIT_HEADS, DIT_EPS);
                if halved {
                    rec.store_rows_halved(&kn_tmp, &kv_out, caption_tokens, DIT_HIDDEN, 0, DIT_HIDDEN * 2, 0);
                    rec.store_rows_halved(&v_tmp, &kv_out, caption_tokens, DIT_HIDDEN, 0, DIT_HIDDEN * 2, DIT_HIDDEN);
                } else {
                    rec.store_rows(&kn_tmp, &kv_out, caption_tokens, DIT_HIDDEN, 0, DIT_HIDDEN * 2, 0);
                    rec.store_rows(&v_tmp, &kv_out, caption_tokens, DIT_HIDDEN, 0, DIT_HIDDEN * 2, DIT_HIDDEN);
                }
                per_blk.push(kv_out);

                if (i + 1) % 16 == 0 && i + 1 < DIT_DEPTH {
                    rec.send();
                    rec = self.gpu.begin();
                    rec.keep_groups(false);
                }
            }
            rec.send();
            regimes.push(((mul_a, mul_b), per_blk));
        }
        Ok(TextKvCache {
            caption_tokens,
            halved,
            regimes,
        })
    }

    /// Run `AudioProjModel` on windowed Whisper embeddings `[num_frames, 5, 5, 1280]`
    /// -> `[t_lat_out, 32, 768]`.
    pub fn run_audio_proj(&self, audio_windowed: &[f32], num_frames: usize, has_ref: bool, n_t: usize) -> Vec<f32> {
        let (first, latter, n_latter) = prepare_audio_proj_inputs(audio_windowed, num_frames);
        let mut frames_inter: Vec<Vec<f32>> = Vec::with_capacity(1 + n_latter);

        let mut f0 = self.aud_proj1.forward_row(&first);
        for v in &mut f0 {
            *v = v.max(0.0);
        }
        frames_inter.push(f0);

        let vf_in = (DIT_AUDIO_WINDOW + DIT_VAE_SCALE - 1) * DIT_AUDIO_BLOCKS * DIT_AUDIO_CHANNEL;
        for g in 0..n_latter {
            let mut fg = self.aud_proj1_vf.forward_row(&latter[g * vf_in..(g + 1) * vf_in]);
            for v in &mut fg {
                *v = v.max(0.0);
            }
            frames_inter.push(fg);
        }

        let mut tokens_all: Vec<Vec<f32>> = Vec::with_capacity(frames_inter.len() + usize::from(has_ref));
        for fi in &frames_inter {
            let mut h2 = self.aud_proj2.forward_row(fi);
            for v in &mut h2 {
                *v = v.max(0.0);
            }
            let mut tok = self.aud_proj3.forward_row(&h2);
            for chunk in tok.chunks_exact_mut(DIT_AUDIO_OUT) {
                let mean = chunk.iter().sum::<f32>() / (DIT_AUDIO_OUT as f32);
                let var = chunk.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (DIT_AUDIO_OUT as f32);
                let inv = 1.0 / (var + 1e-5).sqrt();
                for c in 0..DIT_AUDIO_OUT {
                    chunk[c] = (chunk[c] - mean) * inv * self.aud_norm_w[c] + self.aud_norm_b[c];
                }
            }
            tokens_all.push(tok);
        }
        if has_ref && !tokens_all.is_empty() {
            let pad0 = tokens_all[0].clone();
            tokens_all.insert(0, pad0);
        }
        let start = tokens_all.len().saturating_sub(n_t);
        let mut flat = Vec::with_capacity(n_t * DIT_AUDIO_TOKENS * DIT_AUDIO_OUT);
        for tok in &tokens_all[start..] {
            flat.extend_from_slice(tok);
        }
        flat.resize(n_t * DIT_AUDIO_TOKENS * DIT_AUDIO_OUT, 0.0);
        flat
    }

    /// Precompute per-chunk Audio Cross-Attention `[K_norm, V]` ONCE for all `noisy_frames`
    /// (audio_cross_attn has no LoRA -> 100% constant across all 4â€“8 denoising steps!).
    /// In `low_vram` mode, uploads ONLY `aud_kv` + `aud_k_norm` (~3.5 MB/block, 50x faster!).
    pub fn compute_audio_kv(
        &self,
        audio_hidden: &[f32],
        num_cond_latents: usize,
        noisy_frames: usize,
    ) -> Result<AudioKvCache> {
        let halved = self.use_halved_kv;
        let total_aud_rows = noisy_frames * DIT_AUDIO_TOKENS;
        let aud_start = num_cond_latents * DIT_AUDIO_TOKENS * DIT_AUDIO_OUT;
        let aud_slice = &audio_hidden[aud_start..aud_start + total_aud_rows * DIT_AUDIO_OUT];
        let aud_in = self.gpu.vec(total_aud_rows * DIT_AUDIO_OUT);
        self.gpu.upload(&aud_in, aud_slice);

        let kv_all_tmp = self.gpu.vec(total_aud_rows * DIT_HIDDEN * 2);
        let kv_packed_tmp = halved.then(|| self.gpu.vec(total_aud_rows * DIT_HIDDEN));
        let k_tmp = self.gpu.vec(total_aud_rows * DIT_HIDDEN);
        let kn_tmp = self.gpu.vec(total_aud_rows * DIT_HIDDEN);
        let v_tmp = self.gpu.vec(total_aud_rows * DIT_HIDDEN);
        let lora_mid = self.gpu.vec(total_aud_rows * 256);
        let lora_delta = self.gpu.vec(total_aud_rows * DIT_HIDDEN * 2);
        let lora_sub_in = self.gpu.vec(total_aud_rows * 128);
        let lora_sub_y = self.gpu.vec(total_aud_rows * DIT_HIDDEN);
        let fstride = if halved {
            DIT_AUDIO_TOKENS * DIT_HIDDEN
        } else {
            DIT_AUDIO_TOKENS * DIT_HIDDEN * 2
        };

        let mut kv_per_block = Vec::with_capacity(DIT_DEPTH);
        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        for (i, blk) in self.blocks.iter().enumerate() {
            let mut frames_kv: Vec<DeviceVec> = (0..noisy_frames)
                .map(|_| self.gpu.vec(fstride))
                .collect();
            blk.aud_kv.forward_ws(
                &mut *rec, Some(&aud_in), None, &kv_all_tmp, total_aud_rows,
                0.0, 0.0, &lora_mid, &lora_delta, Some(&lora_sub_in), Some(&lora_sub_y),
            );
            rec.copy_cols(&kv_all_tmp, &k_tmp, total_aud_rows, DIT_HIDDEN, DIT_HIDDEN * 2, 0);
            rec.copy_cols(&kv_all_tmp, &v_tmp, total_aud_rows, DIT_HIDDEN, DIT_HIDDEN * 2, DIT_HIDDEN);
            rec.rmsnorm_rows(&k_tmp, &blk.aud_k_norm, &kn_tmp, total_aud_rows * DIT_HEADS, DIT_EPS);
            if let Some(ref pk) = kv_packed_tmp {
                rec.store_rows_halved(&kn_tmp, pk, total_aud_rows, DIT_HIDDEN, 0, DIT_HIDDEN * 2, 0);
                rec.store_rows_halved(&v_tmp, pk, total_aud_rows, DIT_HIDDEN, 0, DIT_HIDDEN * 2, DIT_HIDDEN);
                for (nf, dst) in frames_kv.iter_mut().enumerate() {
                    rec.copy(pk, nf * fstride, dst, 0, fstride);
                }
            } else {
                rec.store_rows(&kn_tmp, &kv_all_tmp, total_aud_rows, DIT_HIDDEN, 0, DIT_HIDDEN * 2, 0);
                rec.store_rows(&v_tmp, &kv_all_tmp, total_aud_rows, DIT_HIDDEN, 0, DIT_HIDDEN * 2, DIT_HIDDEN);
                for (nf, dst) in frames_kv.iter_mut().enumerate() {
                    rec.copy(&kv_all_tmp, nf * fstride, dst, 0, fstride);
                }
            }
            kv_per_block.push(frames_kv);

            if (i + 1) % 16 == 0 && i + 1 < DIT_DEPTH {
                rec.send();
                rec = self.gpu.begin();
                rec.keep_groups(false);
            }
        }
        rec.send();
        Ok(AudioKvCache {
            noisy_frames,
            halved,
            kv_per_block,
        })
    }

    /// Official LongCat `_cache_clean_latents`: runs ONLY the `num_cond` clean conditioning latent
    /// frames at `t = 0.0` with `skip_crs_attn = true` (skipping text + audio cross-attention!),
    /// returning `[K_rope, V]` (halved FP16 when supported!) for all 48 layers!
    #[allow(clippy::too_many_arguments)]
    pub fn compute_cond_kv(
        &self,
        cond_latents_thwc: &[f32],
        num_cond: usize,
        lh: usize,
        lw: usize,
        num_ref: usize,
        ref_img_index: Option<f32>,
    ) -> Result<CondKvCache> {
        let halved = self.use_halved_kv;
        let (nh, nw) = (lh / 2, lw / 2);
        let spatial = nh * nw;
        let cond_tokens = num_cond * spatial;
        let (mul_a, mul_b) = self.lora_multipliers(0);

        let mods0 = self
            .precomputed_mods
            .get(&0.0f32.to_bits())
            .ok_or_else(|| err("missing precomputed t=0.0 modulations"))?;

        let t_coords: Vec<f32> = if let (Some(ridx), true) = (ref_img_index, num_ref > 0) {
            let mut v = Vec::with_capacity(num_cond);
            v.push(ridx);
            for i in 0..num_cond.saturating_sub(num_ref) {
                v.push(i as f32);
            }
            v
        } else {
            (0..num_cond).map(|i| i as f32).collect()
        };
        let rope_host = build_longcat_rope_3d_table(&t_coords, nh, nw);
        let rope_dev = self.gpu.vec(rope_host.len());
        self.gpu.upload(&rope_dev, &rope_host);

        let x_init = self.patchify_embed(cond_latents_thwc, num_cond, lh, lw);
        let x_buf = self.gpu.vec(cond_tokens * DIT_HIDDEN);
        self.gpu.upload(&x_buf, &x_init);
        let xm_buf = self.gpu.vec(cond_tokens * DIT_HIDDEN);
        let x16_words = self.gpu.x16_tiled_words(cond_tokens, DIT_HIDDEN);
        let x16_buf = (x16_words > 0).then(|| self.gpu.vec(x16_words));
        let zero_mod_4096 = self.gpu.vec(DIT_HIDDEN);
        self.gpu.zero(&zero_mod_4096);

        let qkv_buf = (!self.is_comfy_layout).then(|| self.gpu.vec(cond_tokens * DIT_HIDDEN * 3));
        let q_buf = self.gpu.vec(cond_tokens * DIT_HIDDEN);
        let qn_buf = self.gpu.vec(cond_tokens * DIT_HIDDEN);
        let k_buf = self.gpu.vec(cond_tokens * DIT_HIDDEN);
        let kn_buf = self.gpu.vec(cond_tokens * DIT_HIDDEN);
        let v_buf = self.gpu.vec(cond_tokens * DIT_HIDDEN);
        let attn_len = self
            .gpu
            .attention_rows_full_out_len(cond_tokens, DIT_HEADS, DIT_HEAD_DIM, cond_tokens)
            .max(cond_tokens * DIT_HIDDEN);
        let attn_buf = self.gpu.vec(attn_len);
        let proj_buf = self.gpu.vec(cond_tokens * DIT_HIDDEN);
        let ffn_g = self.gpu.vec(cond_tokens * DIT_FFN_DIM);
        let ffn_u = self.gpu.vec(cond_tokens * DIT_FFN_DIM);
        let ffn_act = self.gpu.vec(cond_tokens * DIT_FFN_DIM);
        let lora_mid = self.gpu.vec(cond_tokens * 384);
        let lora_delta = self.gpu.vec(cond_tokens * if self.is_comfy_layout { DIT_FFN_DIM } else { DIT_HIDDEN * 3 });
        let lora_sub_in = self.gpu.vec(cond_tokens * 128);
        let lora_sub_y = self.gpu.vec(cond_tokens * DIT_HIDDEN);

        let scale = 1.0f32 / (DIT_HEAD_DIM as f32).sqrt();
        let kv_out_len = if halved {
            cond_tokens * DIT_HIDDEN
        } else {
            cond_tokens * DIT_HIDDEN * 2
        };
        let mut kv_per_block = Vec::with_capacity(DIT_DEPTH);
        let mut rec = self.gpu.begin();
        rec.keep_groups(false);

        for (i, blk) in self.blocks.iter().enumerate() {
            let kv_out = self.gpu.vec(kv_out_len);
            let m6 = &mods0.block_adaln[i];

            // Self-Attn on clean conditioning frames (`t = 0.0`).
            let used_x16 = x16_buf.as_ref().filter(|_| blk.qkv.supports_x16()).is_some_and(|x16| {
                rec.norm_mod_x16_rows(&x_buf, x16, cond_tokens, DIT_HIDDEN, m6, DIT_HIDDEN, Some(0), RowNorm::Layer, DIT_EPS)
            });
            if !used_x16 {
                rec.layernorm_mod_rows(&x_buf, &xm_buf, cond_tokens, DIT_HIDDEN, m6, DIT_HIDDEN, Some(0), DIT_EPS);
            }
            let x_f32_opt = (!used_x16).then_some(&xm_buf);
            let x16_opt = used_x16.then(|| x16_buf.as_ref().unwrap());
            match &blk.qkv {
                BlockQkv::Fused(lin) => {
                    let qkv_b = qkv_buf.as_ref().unwrap();
                    lin.forward_ws(&mut *rec, x_f32_opt, x16_opt, qkv_b, cond_tokens, mul_a, mul_b, &lora_mid, &lora_delta, Some(&lora_sub_in), Some(&lora_sub_y));
                    rec.copy_cols(qkv_b, &q_buf, cond_tokens, DIT_HIDDEN, DIT_HIDDEN * 3, 0);
                    rec.copy_cols(qkv_b, &k_buf, cond_tokens, DIT_HIDDEN, DIT_HIDDEN * 3, DIT_HIDDEN);
                    rec.copy_cols(qkv_b, &v_buf, cond_tokens, DIT_HIDDEN, DIT_HIDDEN * 3, DIT_HIDDEN * 2);
                }
                BlockQkv::Split { q, k, v } => {
                    q.forward_ws(&mut *rec, x_f32_opt, x16_opt, &q_buf, cond_tokens, mul_a, mul_b, &lora_mid, &lora_delta, None, None);
                    k.forward_ws(&mut *rec, x_f32_opt, x16_opt, &k_buf, cond_tokens, mul_a, mul_b, &lora_mid, &lora_delta, None, None);
                    v.forward_ws(&mut *rec, x_f32_opt, x16_opt, &v_buf, cond_tokens, mul_a, mul_b, &lora_mid, &lora_delta, None, None);
                }
            }
            rec.rmsnorm_rows(&q_buf, &blk.q_norm, &qn_buf, cond_tokens * DIT_HEADS, DIT_EPS);
            rec.rmsnorm_rows(&k_buf, &blk.k_norm, &kn_buf, cond_tokens * DIT_HEADS, DIT_EPS);
            rec.rope_3d_rows(&qn_buf, &rope_dev, num_cond, nh, nw, DIT_HEADS, ROPE_PAIRS);
            rec.rope_3d_rows(&kn_buf, &rope_dev, num_cond, nh, nw, DIT_HEADS, ROPE_PAIRS);
            if halved {
                rec.store_rows_halved(&kn_buf, &kv_out, cond_tokens, DIT_HIDDEN, 0, DIT_HIDDEN * 2, 0);
                rec.store_rows_halved(&v_buf, &kv_out, cond_tokens, DIT_HIDDEN, 0, DIT_HIDDEN * 2, DIT_HIDDEN);
            } else {
                rec.store_rows(&kn_buf, &kv_out, cond_tokens, DIT_HIDDEN, 0, DIT_HIDDEN * 2, 0);
                rec.store_rows(&v_buf, &kv_out, cond_tokens, DIT_HIDDEN, 0, DIT_HIDDEN * 2, DIT_HIDDEN);
            }

            if i + 1 < DIT_DEPTH {
                run_full_attn(&mut *rec, &qn_buf, &kv_out, halved, &attn_buf, cond_tokens, cond_tokens, scale);
                let proj_x16 = x16_buf.as_ref().filter(|_| blk.proj.supports_x16()).is_some_and(|x16| {
                    rec.norm_mod_x16_rows(&attn_buf, x16, cond_tokens, DIT_HIDDEN, &zero_mod_4096, 0, None, RowNorm::None, 0.0)
                });
                blk.proj.forward_ws(
                    &mut *rec,
                    (!proj_x16).then_some(&attn_buf),
                    proj_x16.then(|| x16_buf.as_ref().unwrap()),
                    &proj_buf,
                    cond_tokens,
                    mul_a, mul_b,
                    &lora_mid, &lora_delta, None, None,
                );
                rec.add_gated_rows(&x_buf, &proj_buf, cond_tokens, DIT_HIDDEN, m6, 2 * DIT_HIDDEN, false);

                // `skip_crs_attn = true` -> straight to FFN!
                let ffn_x16 = x16_buf.as_ref().filter(|_| blk.w1.supports_x16() && blk.w3.supports_x16()).is_some_and(|x16| {
                    rec.norm_mod_x16_rows(&x_buf, x16, cond_tokens, DIT_HIDDEN, m6, 4 * DIT_HIDDEN, Some(3 * DIT_HIDDEN), RowNorm::Layer, DIT_EPS)
                });
                if !ffn_x16 {
                    rec.layernorm_mod_rows(&x_buf, &xm_buf, cond_tokens, DIT_HIDDEN, m6, 4 * DIT_HIDDEN, Some(3 * DIT_HIDDEN), DIT_EPS);
                }
                let fx_f32 = (!ffn_x16).then_some(&xm_buf);
                let fx16 = ffn_x16.then(|| x16_buf.as_ref().unwrap());
                blk.w1.forward_ws(&mut *rec, fx_f32, fx16, &ffn_g, cond_tokens, mul_a, mul_b, &lora_mid, &lora_delta, None, None);
                blk.w3.forward_ws(&mut *rec, fx_f32, fx16, &ffn_u, cond_tokens, mul_a, mul_b, &lora_mid, &lora_delta, None, None);
                rec.silu_mul(&ffn_g, &ffn_u, &ffn_act, cond_tokens * DIT_FFN_DIM);
                blk.w2.forward_ws(
                    &mut *rec,
                    Some(&ffn_act),
                    None,
                    &proj_buf,
                    cond_tokens,
                    mul_a, mul_b,
                    &lora_mid, &lora_delta, None, None,
                );
                rec.add_gated_rows(&x_buf, &proj_buf, cond_tokens, DIT_HIDDEN, m6, 5 * DIT_HIDDEN, false);
            }
            kv_per_block.push(kv_out);

            if (i + 1) % LAYERS_PER_SUBMIT == 0 && i + 1 < DIT_DEPTH {
                rec.send();
                rec = self.gpu.begin();
                rec.keep_groups(false);
            }
        }
        rec.send();
        Ok(CondKvCache {
            cond_tokens,
            halved,
            kv_per_block,
        })
    }

    /// Patchify latent `[T, H, W, 16]` (channel-last) via Conv3d `(1, 2, 2)` -> `[T * nh * nw, 4096]`.
    fn patchify_embed(&self, latents_thwc: &[f32], t: usize, h: usize, w: usize) -> Vec<f32> {
        let (nh, nw) = (h / 2, w / 2);
        let n_tok = t * nh * nw;
        let mut out = vec![0.0f32; n_tok * DIT_HIDDEN];
        let mut patches = vec![0.0f32; n_tok * 64];
        for ti in 0..t {
            for py in 0..nh {
                for px in 0..nw {
                    let tok_i = (ti * nh + py) * nw + px;
                    let patch = &mut patches[tok_i * 64..(tok_i + 1) * 64];
                    for c in 0..DIT_IN_CHANNELS {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                let y = py * 2 + dy;
                                let x = px * 2 + dx;
                                let idx = ((ti * h + y) * w + x) * DIT_IN_CHANNELS + c;
                                patch[c * 4 + dy * 2 + dx] = latents_thwc[idx];
                            }
                        }
                    }
                }
            }
        }
        on_cores_at(&patches, 64, &mut out, DIT_HIDDEN, |_, src_p, dst_h| {
            for (patch, dst) in src_p.chunks_exact(64).zip(dst_h.chunks_exact_mut(DIT_HIDDEN)) {
                for oc in 0..DIT_HIDDEN {
                    let wrow = &self.x_proj_w[oc * 64..(oc + 1) * 64];
                    let mut acc = self.x_proj_b[oc];
                    for j in 0..64 {
                        acc += wrow[j] * patch[j];
                    }
                    dst[oc] = acc;
                }
            }
        });
        out
    }

    /// Unpatchify `FinalLayer_FP32` output `[T * nh * nw, 64]` -> `[T, H, W, 16]` (channel-last, negated).
    fn unpatchify_negated(patches: &[f32], t: usize, nh: usize, nw: usize) -> Vec<f32> {
        let (h, w) = (nh * 2, nw * 2);
        let mut out = vec![0.0f32; t * h * w * DIT_OUT_CHANNELS];
        for ti in 0..t {
            for py in 0..nh {
                for px in 0..nw {
                    let tok_i = (ti * nh + py) * nw + px;
                    let src = &patches[tok_i * 64..(tok_i + 1) * 64];
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let base = (dy * 2 + dx) * DIT_OUT_CHANNELS;
                            let dst_off = ((ti * h + py * 2 + dy) * w + px * 2 + dx) * DIT_OUT_CHANNELS;
                            for c in 0..DIT_OUT_CHANNELS {
                                out[dst_off + c] = -src[base + c];
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Run one fast KV-cached denoising step on ONLY `noisy_latents` (`[t_noisy, lh, lw, 16]`),
    /// returning negated velocity `[t_noisy, lh, lw, 16]` ready for `FlowMatchSchedule::step_in_place`!
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_step_cached(
        &self,
        noisy_latents_thwc: &[f32],
        t_noisy: usize,
        lh: usize,
        lw: usize,
        timestep: f32,
        t_noise_start: f32,
        cond_kv: &CondKvCache,
        text_kv: &TextKvCache,
        audio_kv: &AudioKvCache,
        step_idx: usize,
        workspace: &mut Option<LongCatWorkspace>,
    ) -> Result<Vec<f32>> {
        let out = self.denoise_step_cached_inner(
            noisy_latents_thwc, t_noisy, lh, lw, timestep, t_noise_start,
            cond_kv, text_kv, audio_kv, step_idx, workspace, false,
        )?;
        if std::env::var("OAIY_LONGCAT_DEBUG").ok().as_deref() == Some("3")
            && out.iter().any(|v| !v.is_finite())
        {
            eprintln!("[NAN_TRACE] non-finite output detected at step_idx={step_idx} timestep={timestep:.2}; re-running with per-op trace...");
            let _ = self.denoise_step_cached_inner(
                noisy_latents_thwc, t_noisy, lh, lw, timestep, t_noise_start,
                cond_kv, text_kv, audio_kv, step_idx, workspace, true,
            );
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn denoise_step_cached_inner(
        &self,
        noisy_latents_thwc: &[f32],
        t_noisy: usize,
        lh: usize,
        lw: usize,
        timestep: f32,
        t_noise_start: f32,
        cond_kv: &CondKvCache,
        text_kv: &TextKvCache,
        audio_kv: &AudioKvCache,
        step_idx: usize,
        workspace: &mut Option<LongCatWorkspace>,
        trace_nan: bool,
    ) -> Result<Vec<f32>> {
        let halved = self.use_halved_kv && cond_kv.halved && text_kv.halved && audio_kv.halved;
        let (nh, nw) = (lh / 2, lw / 2);
        let spatial = nh * nw;
        let noisy_tokens = t_noisy * spatial;
        let cond_tokens = cond_kv.cond_tokens;
        let total_kv = cond_tokens + noisy_tokens;
        let (mul_a, mul_b) = self.lora_multipliers(step_idx);

        let mods = self
            .precomputed_mods
            .get(&timestep.to_bits())
            .ok_or_else(|| err(format!("missing precomputed modulations for timestep {timestep}")))?;

        let text_blocks = text_kv
            .regimes
            .iter()
            .find(|((a, b), _)| (a - mul_a).abs() < 1e-4 && (b - mul_b).abs() < 1e-4)
            .or_else(|| text_kv.regimes.first())
            .map(|(_, blks)| blks.as_slice())
            .ok_or_else(|| err("empty TextKvCache"))?;

        let ws = match workspace {
            Some(w) if w.matches(noisy_tokens, cond_tokens, spatial, text_kv.caption_tokens, halved) => w,
            slot => {
                *slot = Some(LongCatWorkspace::new(
                    &self.gpu,
                    noisy_tokens,
                    cond_tokens,
                    spatial,
                    text_kv.caption_tokens,
                    !self.is_comfy_layout,
                    halved,
                ));
                slot.as_mut().unwrap()
            }
        };

        let t_coords: Vec<f32> = (0..t_noisy).map(|i| t_noise_start + i as f32).collect();
        let rope_host = build_longcat_rope_3d_table(&t_coords, nh, nw);
        let rope_dev = self.gpu.vec(rope_host.len());
        self.gpu.upload(&rope_dev, &rope_host);

        let x_init = self.patchify_embed(noisy_latents_thwc, t_noisy, lh, lw);
        let dbg = step_idx == 0 && std::env::var("OAIY_LONGCAT_DEBUG").ok().as_deref() == Some("2");
        let dump_dev = |label: &str, dv: &DeviceVec| -> usize {
            let mut r = self.gpu.begin();
            r.keep_groups(false);
            r.read(dv);
            if let Some(v) = r.finish().into_iter().next() {
                let mut mn = f32::INFINITY;
                let mut mx = f32::NEG_INFINITY;
                let mut nans = 0usize;
                for &val in &v {
                    if !val.is_finite() { nans += 1; } else {
                        if val < mn { mn = val; }
                        if val > mx { mx = val; }
                    }
                }
                eprintln!("[DIT_DBG] {label}: len={} min={mn:.4} max={mx:.4} nonfinite={nans}", v.len());
                nans
            } else {
                0
            }
        };
        if dbg {
            let mut mn = f32::INFINITY; let mut mx = f32::NEG_INFINITY; let mut nans = 0usize;
            for &v in &x_init { if !v.is_finite() { nans += 1; } else { mn = mn.min(v); mx = mx.max(v); } }
            eprintln!("[DIT_DBG] x_init: len={} min={mn:.4} max={mx:.4} nonfinite={nans}", x_init.len());
            dump_dev("mods.b0", &mods.block_adaln[0]);
            dump_dev("mods.a0", &mods.block_audio_adaln[0]);
        }
        self.gpu.upload(&ws.x_buf, &x_init);

        let scale = 1.0f32 / (DIT_HEAD_DIM as f32).sqrt();
        let cond_kv_copy_len = if halved {
            cond_tokens * DIT_HIDDEN
        } else {
            cond_tokens * DIT_HIDDEN * 2
        };
        let mut rec = self.gpu.begin();
        rec.keep_groups(false);

        for (i, blk) in self.blocks.iter().enumerate() {
            let m6 = &mods.block_adaln[i];
            let m3 = &mods.block_audio_adaln[i];
            let c_kv = &cond_kv.kv_per_block[i];
            let t_kv = &text_blocks[i];
            let a_kvs = &audio_kv.kv_per_block[i];

            // 1) Self-Attention (noisy queries attending to `[cond_kv, noise_kv]`!)
            let qkv_x16 = ws.x16_4096.as_ref().filter(|_| blk.qkv.supports_x16()).is_some_and(|x16| {
                rec.norm_mod_x16_rows(&ws.x_buf, x16, noisy_tokens, DIT_HIDDEN, m6, DIT_HIDDEN, Some(0), RowNorm::Layer, DIT_EPS)
            });
            if !qkv_x16 {
                rec.layernorm_mod_rows(&ws.x_buf, &ws.xm_buf, noisy_tokens, DIT_HIDDEN, m6, DIT_HIDDEN, Some(0), DIT_EPS);
            }
            let qx_f32 = (!qkv_x16).then_some(&ws.xm_buf);
            let qx16 = qkv_x16.then(|| ws.x16_4096.as_ref().unwrap());
            match &blk.qkv {
                BlockQkv::Fused(lin) => {
                    let qkv_b = ws.qkv_buf.as_ref().unwrap();
                    lin.forward_ws(&mut *rec, qx_f32, qx16, qkv_b, noisy_tokens, mul_a, mul_b, &ws.lora_mid, &ws.lora_delta, Some(&ws.lora_sub_in), Some(&ws.lora_sub_y));
                    rec.copy_cols(qkv_b, &ws.q_buf, noisy_tokens, DIT_HIDDEN, DIT_HIDDEN * 3, 0);
                    rec.copy_cols(qkv_b, &ws.k_buf, noisy_tokens, DIT_HIDDEN, DIT_HIDDEN * 3, DIT_HIDDEN);
                    rec.copy_cols(qkv_b, &ws.v_buf, noisy_tokens, DIT_HIDDEN, DIT_HIDDEN * 3, DIT_HIDDEN * 2);
                }
                BlockQkv::Split { q, k, v } => {
                    q.forward_ws(&mut *rec, qx_f32, qx16, &ws.q_buf, noisy_tokens, mul_a, mul_b, &ws.lora_mid, &ws.lora_delta, None, None);
                    k.forward_ws(&mut *rec, qx_f32, qx16, &ws.k_buf, noisy_tokens, mul_a, mul_b, &ws.lora_mid, &ws.lora_delta, None, None);
                    v.forward_ws(&mut *rec, qx_f32, qx16, &ws.v_buf, noisy_tokens, mul_a, mul_b, &ws.lora_mid, &ws.lora_delta, None, None);
                }
            }
            rec.rmsnorm_rows(&ws.q_buf, &blk.q_norm, &ws.qn_buf, noisy_tokens * DIT_HEADS, DIT_EPS);
            rec.rmsnorm_rows(&ws.k_buf, &blk.k_norm, &ws.kn_buf, noisy_tokens * DIT_HEADS, DIT_EPS);
            rec.rope_3d_rows(&ws.qn_buf, &rope_dev, t_noisy, nh, nw, DIT_HEADS, ROPE_PAIRS);
            rec.rope_3d_rows(&ws.kn_buf, &rope_dev, t_noisy, nh, nw, DIT_HEADS, ROPE_PAIRS);

            // Assemble `kv_full = [cond_kv, noise_kv]` (in halved FP16 when supported!).
            if cond_tokens > 0 {
                rec.copy(c_kv, 0, &ws.kv_full, 0, cond_kv_copy_len);
            }
            if halved {
                rec.store_rows_halved(&ws.kn_buf, &ws.kv_full, noisy_tokens, DIT_HIDDEN, cond_tokens, DIT_HIDDEN * 2, 0);
                rec.store_rows_halved(&ws.v_buf, &ws.kv_full, noisy_tokens, DIT_HIDDEN, cond_tokens, DIT_HIDDEN * 2, DIT_HIDDEN);
            } else {
                rec.store_rows(&ws.kn_buf, &ws.kv_full, noisy_tokens, DIT_HIDDEN, cond_tokens, DIT_HIDDEN * 2, 0);
                rec.store_rows(&ws.v_buf, &ws.kv_full, noisy_tokens, DIT_HIDDEN, cond_tokens, DIT_HIDDEN * 2, DIT_HIDDEN);
            }
            run_full_attn(&mut *rec, &ws.qn_buf, &ws.kv_full, halved, &ws.attn_buf, noisy_tokens, total_kv, scale);
            let proj_x16 = ws.x16_4096.as_ref().filter(|_| blk.proj.supports_x16()).is_some_and(|x16| {
                rec.norm_mod_x16_rows(&ws.attn_buf, x16, noisy_tokens, DIT_HIDDEN, &ws.zero_mod_4096, 0, None, RowNorm::None, 0.0)
            });
            blk.proj.forward_ws(
                &mut *rec,
                (!proj_x16).then_some(&ws.attn_buf),
                proj_x16.then(|| ws.x16_4096.as_ref().unwrap()),
                &ws.proj_buf,
                noisy_tokens,
                mul_a, mul_b,
                &ws.lora_mid, &ws.lora_delta, None, None,
            );
            rec.add_gated_rows(&ws.x_buf, &ws.proj_buf, noisy_tokens, DIT_HIDDEN, m6, 2 * DIT_HIDDEN, false);
            if trace_nan {
                rec.send();
                let n0 = dump_dev(&format!("b{i}.self.x_buf"), &ws.x_buf);
                if n0 > 0 {
                    dump_dev(&format!("b{i}.self.q_buf"), &ws.q_buf);
                    dump_dev(&format!("b{i}.self.k_buf"), &ws.k_buf);
                    dump_dev(&format!("b{i}.self.v_buf"), &ws.v_buf);
                    dump_dev(&format!("b{i}.self.attn_buf"), &ws.attn_buf);
                    dump_dev(&format!("b{i}.self.proj_buf"), &ws.proj_buf);
                    dump_dev(&format!("b{i}.self.m6"), m6);
                    return Ok(Vec::new());
                }
                rec = self.gpu.begin();
                rec.keep_groups(false);
            } else if dbg && i == 0 {
                rec.send();
                dump_dev("b0.after_self", &ws.x_buf);
                rec = self.gpu.begin();
                rec.keep_groups(false);
            }

            // 2) Text Cross-Attention (uses precomputed halved `text_kv`, shared `x16` for Q & Proj!)
            if text_kv.caption_tokens > 0 {
                let crs_x16 = ws.x16_4096.as_ref().filter(|_| blk.crs_q.supports_x16()).is_some_and(|x16| {
                    rec.norm_mod_x16_rows(&ws.x_buf, x16, noisy_tokens, DIT_HIDDEN, &blk.pre_crs_ln, 0, Some(DIT_HIDDEN), RowNorm::Layer, DIT_EPS)
                });
                if !crs_x16 {
                    rec.layernorm_mod_rows(&ws.x_buf, &ws.xm_buf, noisy_tokens, DIT_HIDDEN, &blk.pre_crs_ln, 0, Some(DIT_HIDDEN), DIT_EPS);
                }
                blk.crs_q.forward_ws(
                    &mut *rec,
                    (!crs_x16).then_some(&ws.xm_buf),
                    crs_x16.then(|| ws.x16_4096.as_ref().unwrap()),
                    &ws.q_buf,
                    noisy_tokens,
                    mul_a, mul_b,
                    &ws.lora_mid, &ws.lora_delta, None, None,
                );
                rec.rmsnorm_rows(&ws.q_buf, &blk.crs_q_norm, &ws.qn_buf, noisy_tokens * DIT_HEADS, DIT_EPS);
                run_full_attn(&mut *rec, &ws.qn_buf, t_kv, halved, &ws.crs_attn_buf, noisy_tokens, text_kv.caption_tokens, scale);
                let crs_proj_x16 = ws.x16_4096.as_ref().filter(|_| blk.crs_proj.supports_x16()).is_some_and(|x16| {
                    rec.norm_mod_x16_rows(&ws.crs_attn_buf, x16, noisy_tokens, DIT_HIDDEN, &ws.zero_mod_4096, 0, None, RowNorm::None, 0.0)
                });
                blk.crs_proj.forward_ws(
                    &mut *rec,
                    (!crs_proj_x16).then_some(&ws.crs_attn_buf),
                    crs_proj_x16.then(|| ws.x16_4096.as_ref().unwrap()),
                    &ws.proj_buf,
                    noisy_tokens,
                    mul_a, mul_b,
                    &ws.lora_mid, &ws.lora_delta, None, None,
                );
                rec.add(&ws.x_buf, &ws.proj_buf);
                if trace_nan {
                    rec.send();
                    if dump_dev(&format!("b{i}.crs.x_buf"), &ws.x_buf) > 0 {
                        dump_dev(&format!("b{i}.crs.q_buf"), &ws.q_buf);
                        dump_dev(&format!("b{i}.crs.attn_buf"), &ws.crs_attn_buf);
                        dump_dev(&format!("b{i}.crs.proj_buf"), &ws.proj_buf);
                        return Ok(Vec::new());
                    }
                    rec = self.gpu.begin();
                    rec.keep_groups(false);
                } else if dbg && i == 0 {
                    rec.send();
                    dump_dev("b0.after_crs", &ws.x_buf);
                    rec = self.gpu.begin();
                    rec.keep_groups(false);
                }
            }

            // 3) Batched Audio Cross-Attention (uses precomputed halved `audio_kv`, 1 batched Q & 1 batched Proj!)
            let aud_x16 = ws.x16_4096.as_ref().filter(|_| blk.aud_q.supports_x16()).is_some_and(|x16| {
                rec.norm_mod_x16_rows(&ws.x_buf, x16, noisy_tokens, DIT_HIDDEN, &blk.pre_vid_ln, 0, Some(DIT_HIDDEN), RowNorm::Layer, DIT_EPS)
            });
            if !aud_x16 {
                rec.layernorm_mod_rows(&ws.x_buf, &ws.xm_buf, noisy_tokens, DIT_HIDDEN, &blk.pre_vid_ln, 0, Some(DIT_HIDDEN), DIT_EPS);
            }
            blk.aud_q.forward_ws(
                &mut *rec,
                (!aud_x16).then_some(&ws.xm_buf),
                aud_x16.then(|| ws.x16_4096.as_ref().unwrap()),
                &ws.aud_q_all,
                noisy_tokens,
                0.0, 0.0,
                &ws.lora_mid, &ws.lora_delta, None, None,
            );
            rec.rmsnorm_rows(&ws.aud_q_all, &blk.aud_q_norm, &ws.qn_buf, noisy_tokens * DIT_HEADS, DIT_EPS);
            let frame_elems = spatial * DIT_HIDDEN;
            for nf in 0..t_noisy {
                rec.copy(&ws.qn_buf, nf * frame_elems, &ws.aud_q_frame, 0, frame_elems);
                run_full_attn(&mut *rec, &ws.aud_q_frame, &a_kvs[nf], halved, &ws.aud_attn_frame, spatial, DIT_AUDIO_TOKENS, scale);
                rec.copy(&ws.aud_attn_frame, 0, &ws.aud_attn_all, nf * frame_elems, frame_elems);
            }
            let aud_proj_x16 = ws.x16_4096.as_ref().filter(|_| blk.aud_proj.supports_x16()).is_some_and(|x16| {
                rec.norm_mod_x16_rows(&ws.aud_attn_all, x16, noisy_tokens, DIT_HIDDEN, &ws.zero_mod_4096, 0, None, RowNorm::None, 0.0)
            });
            blk.aud_proj.forward_ws(
                &mut *rec,
                (!aud_proj_x16).then_some(&ws.aud_attn_all),
                aud_proj_x16.then(|| ws.x16_4096.as_ref().unwrap()),
                &ws.proj_buf,
                noisy_tokens,
                0.0, 0.0,
                &ws.lora_mid, &ws.lora_delta, None, None,
            );
            rec.layernorm_mod_rows(&ws.proj_buf, &ws.aud_norm_all, noisy_tokens, DIT_HIDDEN, m3, DIT_HIDDEN, Some(0), DIT_EPS);
            rec.add_gated_rows(&ws.x_buf, &ws.aud_norm_all, noisy_tokens, DIT_HIDDEN, m3, 2 * DIT_HIDDEN, false);
            if trace_nan {
                rec.send();
                if dump_dev(&format!("b{i}.aud.x_buf"), &ws.x_buf) > 0 {
                    dump_dev(&format!("b{i}.aud.q_all"), &ws.aud_q_all);
                    dump_dev(&format!("b{i}.aud.attn_all"), &ws.aud_attn_all);
                    dump_dev(&format!("b{i}.aud.proj_buf"), &ws.proj_buf);
                    dump_dev(&format!("b{i}.aud.norm_all"), &ws.aud_norm_all);
                    return Ok(Vec::new());
                }
                rec = self.gpu.begin();
                rec.keep_groups(false);
            } else if dbg && i == 0 {
                rec.send();
                dump_dev("b0.after_aud", &ws.x_buf);
                rec = self.gpu.begin();
                rec.keep_groups(false);
            }

            // 4) FFN SwiGLU (`w1` & `w3` share prepacked `x16_4096` with f32 accumulation; `w2` uses
            //    dynamic power-of-two `matmul_rows_ranged` so unbounded quadratic SwiGLU intermediates
            //    never overflow FP16 packing or accumulation!)
            let ffn_x16 = ws.x16_4096.as_ref().filter(|_| blk.w1.supports_x16() && blk.w3.supports_x16()).is_some_and(|x16| {
                rec.norm_mod_x16_rows(&ws.x_buf, x16, noisy_tokens, DIT_HIDDEN, m6, 4 * DIT_HIDDEN, Some(3 * DIT_HIDDEN), RowNorm::Layer, DIT_EPS)
            });
            if !ffn_x16 {
                rec.layernorm_mod_rows(&ws.x_buf, &ws.xm_buf, noisy_tokens, DIT_HIDDEN, m6, 4 * DIT_HIDDEN, Some(3 * DIT_HIDDEN), DIT_EPS);
            }
            let fx_f32 = (!ffn_x16).then_some(&ws.xm_buf);
            let fx16 = ffn_x16.then(|| ws.x16_4096.as_ref().unwrap());
            blk.w1.forward_ws(&mut *rec, fx_f32, fx16, &ws.ffn_g, noisy_tokens, mul_a, mul_b, &ws.lora_mid, &ws.lora_delta, None, None);
            blk.w3.forward_ws(&mut *rec, fx_f32, fx16, &ws.ffn_u, noisy_tokens, mul_a, mul_b, &ws.lora_mid, &ws.lora_delta, None, None);
            rec.silu_mul(&ws.ffn_g, &ws.ffn_u, &ws.ffn_act, noisy_tokens * DIT_FFN_DIM);
            blk.w2.forward_ws(
                &mut *rec,
                Some(&ws.ffn_act),
                None,
                &ws.proj_buf,
                noisy_tokens,
                mul_a, mul_b,
                &ws.lora_mid, &ws.lora_delta, None, None,
            );
            rec.add_gated_rows(&ws.x_buf, &ws.proj_buf, noisy_tokens, DIT_HIDDEN, m6, 5 * DIT_HIDDEN, false);
            if trace_nan {
                rec.send();
                if dump_dev(&format!("b{i}.ffn.x_buf"), &ws.x_buf) > 0 {
                    dump_dev(&format!("b{i}.ffn.g"), &ws.ffn_g);
                    dump_dev(&format!("b{i}.ffn.u"), &ws.ffn_u);
                    dump_dev(&format!("b{i}.ffn.act"), &ws.ffn_act);
                    dump_dev(&format!("b{i}.ffn.w2_out"), &ws.proj_buf);
                    dump_dev(&format!("b{i}.ffn.m6"), m6);
                    return Ok(Vec::new());
                }
                rec = self.gpu.begin();
                rec.keep_groups(false);
            } else if dbg && (i < 4 || i % 8 == 7) {
                rec.send();
                dump_dev(&format!("b{i}.after_ffn"), &ws.x_buf);
                rec = self.gpu.begin();
                rec.keep_groups(false);
            }

            if (i + 1) % LAYERS_PER_SUBMIT == 0 && i + 1 < DIT_DEPTH {
                rec.send();
                rec = self.gpu.begin();
                rec.keep_groups(false);
            }
        }

        // On-GPU `FinalLayer_FP32`: modulate + linear(4096 -> 64) -> readback ONLY `[noisy_tokens, 64]` (~0.3 MB)!
        rec.layernorm_mod_rows(&ws.x_buf, &ws.xm_buf, noisy_tokens, DIT_HIDDEN, &mods.final_adaln, DIT_HIDDEN, Some(0), DIT_EPS);
        self.final_linear_gpu.forward(&mut *rec, &ws.xm_buf, &ws.final_out, noisy_tokens, true);
        rec.read(&ws.final_out);
        let patches = rec
            .finish()
            .into_iter()
            .next()
            .ok_or_else(|| err("GPU readback failed on FinalLayer"))?;

        Ok(Self::unpatchify_negated(&patches, t_noisy, nh, nw))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_channel_int8_packs_bit_exact_to_q8_0() {
        let (n, k) = (4usize, 64usize);
        let mut weights = vec![0u8; n * k];
        let mut scales = Vec::with_capacity(n * 4);
        for r in 0..n {
            let sc = 0.015625f32 * (r + 1) as f32;
            scales.extend_from_slice(&sc.to_le_bytes());
            for c in 0..k {
                let q = (((r * 17 + c * 5) % 251) as i32 - 125) as i8;
                weights[r * k + c] = q as u8;
            }
        }
        let q8 = pack_int8_per_channel_to_q8_0(&weights, &scales, n, k).unwrap();
        assert_eq!(q8.len(), n * (k / 32) * 34);
        let mut decoded = vec![0.0f32; n * k];
        ggml_quants::dequantize(ggml_quants::GgmlType::Q8_0, &q8, &mut decoded).unwrap();
        for r in 0..n {
            let sc = 0.015625f32 * (r + 1) as f32;
            for c in 0..k {
                let want = (weights[r * k + c] as i8) as f32 * sc;
                assert!((decoded[r * k + c] - want).abs() < 1e-4, "mismatch at ({r},{c})");
            }
        }
    }

    #[test]
    fn audio_proj_window_slicing_produces_exact_first_and_latter_shapes() {
        let num_frames = 13usize;
        let stride = DIT_AUDIO_WINDOW * DIT_AUDIO_BLOCKS * DIT_AUDIO_CHANNEL;
        let mut win = vec![0.0f32; num_frames * stride];
        for f in 0..num_frames {
            win[f * stride] = (f + 1) as f32;
        }
        let (first, latter, n_latter) = prepare_audio_proj_inputs(&win, num_frames);
        assert_eq!(first.len(), stride);
        assert_eq!(first[0], 1.0);
        assert_eq!(n_latter, 3);
        assert_eq!(latter.len(), 3 * 8 * DIT_AUDIO_BLOCKS * DIT_AUDIO_CHANNEL);
    }

    #[test]
    fn lora_name_decode_and_rope_3d_table_shapes() {
        assert_eq!(
            decode_lora_module_name("lora___lorahyphen___blocks___lorahyphen___0___lorahyphen___attn___lorahyphen___qkv"),
            "blocks.0.attn.qkv"
        );
        assert_eq!(
            decode_lora_module_name("diffusion_model.blocks.0.self_attn.q"),
            "blocks.0.self_attn.q"
        );
        let tbl = build_longcat_rope_3d_table(&[10.0, 0.0, 1.0, 2.0], 16, 28);
        assert_eq!(tbl.len(), (4 * 22 + 16 * 21 + 28 * 21) * 2);
        assert!(tbl.iter().all(|v| v.is_finite()));
    }
}
