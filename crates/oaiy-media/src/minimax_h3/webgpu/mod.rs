//! WebGPU backend for MiniMax-H3 (video + audio) and MiniMax-H3-Image.
//!
//! Includes the universal `H3Mat` matrix loader supporting all GGUF quantizations (`Q2_K`..`Q8_0`,
//! `UD-*` mixed-precision, `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`, `IQ4_NL`/`IQ4_XS`, `IQ*`, `F16`/`BF16`/`F32`)
//! and safetensors dtypes (`F32`/`F16`/`BF16`/`FP8`/`INT8`/`W4A8`), with automatic chunking for
//! matrices exceeding the 65,535-row WebGPU dispatch ceiling (e.g. `adaln_proj` `[96768, D]`).

pub mod audio_vae;
pub mod lora;
pub mod pipeline;
pub mod text;
pub mod transformer;
pub mod vae;

use crate::common::webgpu_weights::{
    f16_words, f16_words_f32, f16_words_ggml, f16_words_halves, ggml, q8_0, q8_0_bf16,
};
use crate::common::weights::{Raw, Weights};
use candle_core::{quantized::GgmlDType, DType, Device, Result};
use ggml_rs::{Backend, ChainRecorder, DeviceChain, DeviceVec, QuantizedTensor};
use image::DynamicImage;
use oaiy_engine::json::Json;
use std::path::Path;

const MAX_REF_FILE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_REF_SIDE: u32 = 16_384;
const MAX_REF_ALLOC_BYTES: u64 = 512 * 1024 * 1024;
/// Maximum output rows per single GPU matmul chunk (WebGPU f16 tiled kernel requires `n <= 65535`).
const MAX_ROWS_CHUNK: usize = 32_768;

pub(crate) fn err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::Msg(format!("MiniMax-H3: {e}"))
}

pub(crate) fn event(stage: &str, step: usize, total: usize) -> Json {
    Json::obj([
        ("event", Json::str("progress")),
        ("stage", Json::str(stage)),
        ("step", Json::Int(step as i64)),
        ("total", Json::Int(total as i64)),
    ])
}

pub(crate) fn first(v: &DeviceVec, len: usize) -> DeviceVec {
    debug_assert!(len <= v.len);
    DeviceVec { len, inner: v.inner.clone() }
}

/// Restores `pieces_in_flight_at_most(0)` on drop so an error during sampling never leaves
/// the GPU queue capped for subsequent jobs (avoids RTX 5090 power-limit throttle stalls).
pub(crate) struct PiecesInFlightGuard<'a> {
    gpu: &'a ggml_rs_wgpu::WgpuBackend,
}

impl<'a> PiecesInFlightGuard<'a> {
    pub(crate) fn new(gpu: &'a ggml_rs_wgpu::WgpuBackend, pieces: usize) -> Self {
        gpu.pieces_in_flight_at_most(pieces);
        Self { gpu }
    }
}

impl Drop for PiecesInFlightGuard<'_> {
    fn drop(&mut self) {
        self.gpu.pieces_in_flight_at_most(0);
    }
}

/// Load a reference/keyframe image with strict size/dimension/memory limits and EXIF orientation applied.
pub(crate) fn load_bounded_image(path: &Path) -> Result<DynamicImage> {
    let meta = std::fs::metadata(path).map_err(|e| err(format!("failed to stat {}: {e}", path.display())))?;
    if !meta.is_file() || meta.len() > MAX_REF_FILE_BYTES {
        candle_core::bail!("reference image must be a regular file of at most 64 MiB: {}", path.display());
    }
    let mut reader = image::ImageReader::open(path)
        .map_err(|e| err(format!("failed to open {}: {e}", path.display())))?
        .with_guessed_format()
        .map_err(|e| err(format!("failed to sniff format of {}: {e}", path.display())))?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_REF_SIDE);
    limits.max_image_height = Some(MAX_REF_SIDE);
    limits.max_alloc = Some(MAX_REF_ALLOC_BYTES);
    reader.limits(limits);
    let mut decoder = reader.into_decoder().map_err(|e| err(format!("failed to decode {}: {e}", path.display())))?;
    let orientation = image::ImageDecoder::orientation(&mut decoder).ok();
    let mut img = DynamicImage::from_decoder(decoder).map_err(|e| err(format!("failed to decode {}: {e}", path.display())))?;
    if let Some(o) = orientation {
        img.apply_orientation(o);
    }
    if img.width() == 0 || img.height() == 0 {
        candle_core::bail!("reference image has zero dimension: {}", path.display());
    }
    Ok(img)
}

/// Convert `DynamicImage` resized cleanly to `(w, h)` into planar RGB `[3, h, w]` in `[0.0, 1.0]`.
pub(crate) fn image_to_rgb01(img: &DynamicImage, w: usize, h: usize) -> Vec<f32> {
    let rgb = if img.width() as usize == w && img.height() as usize == h {
        img.to_rgb8()
    } else {
        img.resize_exact(w as u32, h as u32, image::imageops::FilterType::Triangle).to_rgb8()
    };
    let plane = w * h;
    let mut out = vec![0.0f32; 3 * plane];
    let raw = rgb.as_raw();
    for i in 0..plane {
        out[i] = (raw[i * 3] as f32) * (1.0 / 255.0);
        out[plane + i] = (raw[i * 3 + 1] as f32) * (1.0 / 255.0);
        out[2 * plane + i] = (raw[i * 3 + 2] as f32) * (1.0 / 255.0);
    }
    out
}

/// Fit an image to a target canvas with aspect-preserving center crop ("cover"), matching `fit_canvas`.
pub(crate) fn fit_canvas_image(img: &DynamicImage, target_w: usize, target_h: usize) -> DynamicImage {
    let (sw, sh) = (img.width() as f64, img.height() as f64);
    let (tw, th) = (target_w as f64, target_h as f64);
    if img.width() as usize == target_w && img.height() as usize == target_h {
        return img.clone();
    }
    let scale = (tw / sw).max(th / sh);
    let rw = (sw * scale).round().max(tw) as u32;
    let rh = (sh * scale).round().max(th) as u32;
    let resized = img.resize_exact(rw, rh, image::imageops::FilterType::Triangle);
    let x0 = (rw - target_w as u32) / 2;
    let y0 = (rh - target_h as u32) / 2;
    resized.crop_imm(x0, y0, target_w as u32, target_h as u32)
}

/// Resize a reference image to fit within `max_area` while rounding to multiples of 32 (`generation_h3.cpp:59-60`).
pub(crate) fn ref_image_canvas_dims(src_w: usize, src_h: usize, target_w: usize, target_h: usize) -> (usize, usize) {
    let scale = 1.0f64.min(((target_w as f64 * target_h as f64) / (src_w.max(1) as f64 * src_h.max(1) as f64)).sqrt());
    let w = (((src_w as f64 * scale) / 32.0).round() as usize * 32).max(32);
    let h = (((src_h as f64 * scale) / 32.0).round() as usize * 32).max(32);
    (w, h)
}

/// GGUF types supported natively by `ggml-rs-wgpu`'s `matmul_rows` / tensor-core kernels.
fn native_quant_type(t: GgmlDType) -> Option<ggml_quants::GgmlType> {
    use ggml_quants::GgmlType as G;
    let g = match t {
        GgmlDType::Q3K => G::Q3_K,
        GgmlDType::Q4K => G::Q4_K,
        GgmlDType::Q5K => G::Q5_K,
        GgmlDType::Q6K => G::Q6_K,
        GgmlDType::Q8_0 => G::Q8_0,
        GgmlDType::Q4_0 => G::Q4_0,
        GgmlDType::Q5_0 => G::Q5_0,
        _ => return None,
    };
    ggml_rs_wgpu::WgpuBackend::supports(g).then_some(g)
}

/// Minimum fallback rows per runtime LoRA side-branch tile on tight VRAM (e.g. 124f+ clips).
const LORA_ROW_TILE_MIN: usize = 512;
/// Maximum output rows merged at once when folding a LoRA into an on-device F16 weight.
const LORA_MERGE_ROW_TILE: usize = 4096;

/// One uploaded low-rank runtime LoRA factor (`y += B @ (A @ x)`, scale already folded into `B`).
pub(crate) struct LoraFactor {
    a: MatChunk,
    b: Vec<MatChunk>,
    rank: usize,
}

/// Reusable GPU scratch buffers for runtime LoRA branches inside one DiT forward pass.
pub(crate) struct LoraScratch {
    pub(crate) tile: usize,
    pub(crate) x: DeviceVec,
    pub(crate) r: DeviceVec,
    pub(crate) out: DeviceVec,
    pub(crate) y: DeviceVec,
}

impl LoraScratch {
    pub(crate) fn new(
        gpu: &ggml_rs_wgpu::WgpuBackend,
        tokens: usize,
        max_rank: usize,
        max_out: usize,
        max_in: usize,
        extra_reserve: u64,
    ) -> Self {
        let tokens = tokens.max(1);
        let max_rank = max_rank.max(1);
        let max_out = max_out.max(1);
        let max_in = max_in.max(1);
        let max_bind = gpu.max_binding_bytes();
        // `gpu.has_room` already reserves 1 GiB internally.
        let headroom = (256u64 << 20).saturating_add(extra_reserve);
        let mut tile = tokens.min(LORA_ROW_TILE_MIN);
        for &target in &[16_384usize, 12_288, 9_216, 8_192, 6_144, 4_608, 4_096, 2048, 1024, LORA_ROW_TILE_MIN] {
            let cand = target.min(tokens);
            let tiled = tokens > cand;
            let out_bytes = (cand as u64).saturating_mul(max_out as u64).saturating_mul(4);
            if out_bytes > max_bind {
                continue;
            }
            let r_bytes = (cand as u64).saturating_mul(max_rank as u64).saturating_mul(4);
            let extra = if tiled {
                out_bytes.saturating_add((cand as u64).saturating_mul(max_in as u64).saturating_mul(4))
            } else {
                0
            };
            let need = out_bytes.saturating_add(r_bytes).saturating_add(extra).saturating_add(headroom);
            if if gpu.room_known() { gpu.has_room(need) } else { cand <= 4096 } {
                tile = cand;
                break;
            }
        }
        let tiled = tokens > tile;
        Self {
            tile,
            x: gpu.vec(if tiled { tile * max_in } else { 1 }),
            r: gpu.vec(tile * max_rank),
            out: gpu.vec(tile * max_out),
            y: gpu.vec(if tiled { tile * max_out } else { 1 }),
        }
    }
}

/// Host-prefetched linear layer bytes ready to upload onto WebGPU without touching disk on the GPU thread.
pub(crate) struct PreMat {
    n: usize,
    k: usize,
    bias: Option<Vec<f32>>,
    data: PreMatData,
}

enum PreMatData {
    GgmlNative(ggml_quants::GgmlType, Vec<u8>),
    F16Bytes(Vec<u8>),
    F16Words(Vec<f32>),
    F32(Vec<f32>),
}

impl PreMat {
    /// Read and validate `name.weight` (plus optional `name.bias`) on a background CPU thread.
    pub(crate) fn read_host(w: &mut Weights, name: &str, force_f32: bool) -> Result<Self> {
        let key = format!("{name}.weight");
        let shape = w.shape(&key)?;
        let (n, k) = match shape.as_slice() {
            &[n, k] => (n, k),
            &[n, k, 1, 1] | &[n, k, 1, 1, 1] => (n, k),
            _ => candle_core::bail!("{key}: expected 2D matrix (or 1x1 conv), got shape {shape:?}"),
        };
        let bias_key = format!("{name}.bias");
        let bias = if w.has(&bias_key) {
            let b = w.tensor(&bias_key, &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            if b.len() != n {
                candle_core::bail!("{bias_key}: expected length {n}, got {}", b.len());
            }
            Some(b)
        } else {
            None
        };
        if force_f32 {
            let vals = w.tensor(&key, &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            return Ok(Self { n, k, bias, data: PreMatData::F32(vals) });
        }
        match w.raw(&key)? {
            Some(Raw::Ggml(dt, bytes)) => {
                if let Some(g) = native_quant_type(dt) {
                    if k % g.block_size() == 0 && (n <= 65_535 || k % 256 == 0) {
                        return Ok(Self { n, k, bias, data: PreMatData::GgmlNative(g, bytes) });
                    }
                }
                if dt == GgmlDType::F16 && k % 2 == 0 && bytes.len() == n * k * 2 && f16_bytes_finite(&bytes) {
                    return Ok(Self { n, k, bias, data: PreMatData::F16Bytes(bytes) });
                }
                if dt == GgmlDType::BF16 && k % 2 == 0 {
                    if let Some(words) = f16_words(&bytes) {
                        return Ok(Self { n, k, bias, data: PreMatData::F16Words(words) });
                    }
                }
                if let Some(words) = f16_words_ggml(dt, &bytes, n, k) {
                    return Ok(Self { n, k, bias, data: PreMatData::F16Words(words) });
                }
                let vals = w.tensor(&key, &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                Ok(Self { n, k, bias, data: PreMatData::F32(vals) })
            }
            Some(Raw::Bf16(bytes)) => {
                if let Some(words) = f16_words(&bytes) {
                    return Ok(Self { n, k, bias, data: PreMatData::F16Words(words) });
                }
                let vals = w.tensor(&key, &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                Ok(Self { n, k, bias, data: PreMatData::F32(vals) })
            }
            None => {
                if let Some((bytes, _)) = w.raw_f16(&key)? {
                    if k % 2 == 0 && bytes.len() == n * k * 2 && f16_bytes_finite(&bytes) {
                        return Ok(Self { n, k, bias, data: PreMatData::F16Bytes(bytes) });
                    }
                }
                if let Some(q) = w.int8_tensorwise(&key)? {
                    if k % 2 == 0 && (q.rotation == 0 || k % q.rotation == 0) {
                        let group = q.rotation.max(2);
                        if let Some(words) = crate::common::webgpu_weights::f16_words_codes(&q.codes, group, |at, c, x| q.fill_group(at, c, x)) {
                            return Ok(Self { n, k, bias, data: PreMatData::F16Words(words) });
                        }
                    }
                }
                let vals = w.tensor(&key, &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                Ok(Self { n, k, bias, data: PreMatData::F32(vals) })
            }
        }
    }

    /// Construct directly from pre-validated little-endian F16 bytes (e.g. de-interleaved VAE QKV).
    pub(crate) fn from_f16_bytes_checked(bytes: Vec<u8>, bias: Option<Vec<f32>>, n: usize, k: usize) -> Option<Self> {
        if k % 2 == 0 && bytes.len() == n * k * 2 && f16_bytes_finite(&bytes) {
            Some(Self { n, k, bias, data: PreMatData::F16Bytes(bytes) })
        } else {
            None
        }
    }

    /// Construct from host F32 weights.
    pub(crate) fn from_f32_host(vals: Vec<f32>, bias: Option<Vec<f32>>, n: usize, k: usize) -> Self {
        Self { n, k, bias, data: PreMatData::F32(vals) }
    }

    /// Upload a prefetched matrix straight onto `gpu`.
    pub(crate) fn upload(self, gpu: &ggml_rs_wgpu::WgpuBackend, force_f32: bool) -> Result<H3Mat> {
        let bias_bytes = if self.bias.is_some() { (self.n * 4) as u64 } else { 0 };
        let bias = self.bias.map(|b| {
            let dv = gpu.vec(self.n);
            gpu.upload(&dv, &b);
            dv
        });
        let (chunks, approx_bytes) = match self.data {
            PreMatData::GgmlNative(g, bytes) => {
                let approx = bytes.len() as u64;
                let qt = QuantizedTensor::from_bytes_cpu(bytes, vec![self.n, self.k], g);
                let dev = gpu.to_device_quant(qt);
                if gpu.holds(&dev) {
                    (vec![MatChunk::Quant { q: dev, rows: self.n }], approx)
                } else {
                    let raw = dev.bytes();
                    let mut out = vec![0.0f32; self.n * self.k];
                    let row_b = self.k / g.block_size() * g.type_size();
                    crate::common::webgpu_weights::on_cores(raw, row_b, &mut out, self.k, |src, dst| {
                        for (r, d) in src.chunks_exact(row_b).zip(dst.chunks_exact_mut(self.k)) {
                            let _ = ggml_quants::dequantize(g, r, d);
                        }
                    });
                    upload_f32_or_f16_chunks(gpu, &out, self.n, self.k, force_f32)
                }
            }
            PreMatData::F16Bytes(bytes) => upload_f16_byte_chunks(gpu, &bytes, self.n, self.k),
            PreMatData::F16Words(words) => upload_f16_word_chunks(gpu, &words, self.n, self.k),
            PreMatData::F32(vals) => upload_f32_or_f16_chunks(gpu, &vals, self.n, self.k, force_f32),
        };
        Ok(H3Mat {
            chunks,
            bias,
            loras: Vec::new(),
            n: self.n,
            k: self.k,
            approx_bytes: approx_bytes + bias_bytes,
        })
    }
}

/// Storage for a single linear matrix chunk `[rows, k]` on GPU.
pub(crate) enum MatChunk {
    Quant { q: QuantizedTensor, rows: usize },
    F16 { v: DeviceVec, rows: usize },
    F32 { v: DeviceVec, rows: usize },
}

/// Universal linear layer (`[n, k]` + optional bias `[n]`) on WebGPU.
///
/// Automatically preserves native GGUF quants (keeping Q3_K/Q4_K/Q5_K/Q6_K/Q8_0/Q4_0/Q5_0 compact
/// on GPU and running cooperative tensor-core kernels), re-quantizes unsupported compact GGUF quants
/// (like `Q2_K`, `Q4_1`, `Q5_1`, `IQ2_*`, `IQ3_*`) to `Q8_0` when `k % 256 == 0` (or `F16` otherwise),
/// optionally quantizes huge BF16/F16/FP8/INT8/W4A8 safetensors matrices to `Q8_0` when `prefer_q8` is set,
/// splits matrices with `n > 65535` into row chunks so `adaln_proj` (`96768` rows) never hits
/// WebGPU's 16-bit dispatch ceiling, and supports stacked LoRA adapters (merged into F32 weights for
/// small/AdaLN layers and run as exact F16 low-rank side branches on quantized/large layers).
pub(crate) struct H3Mat {
    pub(crate) chunks: Vec<MatChunk>,
    pub(crate) bias: Option<DeviceVec>,
    pub(crate) loras: Vec<LoraFactor>,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) approx_bytes: u64,
}

impl H3Mat {
    /// Load `name.weight` (and optional `name.bias`).
    pub(crate) fn load(
        w: &mut Weights,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        name: &str,
        prefer_q8: bool,
        force_f32: bool,
    ) -> Result<Self> {
        Self::load_with_lora(w, gpu, name, prefer_q8, force_f32, None)
    }

    /// Load `name.weight` (and optional `name.bias`), applying any matching LoRA deltas from `bank`.
    pub(crate) fn load_with_lora(
        w: &mut Weights,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        name: &str,
        prefer_q8: bool,
        force_f32: bool,
        bank: Option<&mut lora::LoraBank>,
    ) -> Result<Self> {
        let key = format!("{name}.weight");
        let shape = w.shape(&key)?;
        let (n, k) = match shape.as_slice() {
            &[n, k] => (n, k),
            &[n, k, 1, 1] | &[n, k, 1, 1, 1] => (n, k),
            _ => candle_core::bail!("{key}: expected 2D matrix (or 1x1 conv), got shape {shape:?}"),
        };
        let ml = match bank {
            Some(b) if !b.is_empty() => b.for_module(name, n, k)?,
            _ => lora::ModuleLoras::default(),
        };
        let bias_key = format!("{name}.bias");
        let mut bias_host = if w.has(&bias_key) {
            let b = w.tensor(&bias_key, &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            if b.len() != n {
                candle_core::bail!("{bias_key}: expected length {n}, got {}", b.len());
            }
            Some(b)
        } else {
            None
        };
        if let Some(db) = ml.bias_delta {
            match &mut bias_host {
                Some(b) => {
                    for (dst, &d) in b.iter_mut().zip(db.iter()) {
                        *dst += d;
                    }
                }
                None => bias_host = Some(db),
            }
        }
        let bias = bias_host.map(|b| {
            let dv = gpu.vec(n);
            gpu.upload(&dv, &b);
            dv
        });
        let (chunks, approx_bytes, loras, lora_bytes) = if force_f32 && !ml.deltas.is_empty() {
            let mut vals = w.tensor(&key, &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            lora::merge_into_f32(&mut vals, n, k, &ml.deltas);
            let (ch, ab) = upload_f32_or_f16_chunks(gpu, &vals, n, k, true);
            (ch, ab, Vec::new(), 0u64)
        } else {
            let mut deltas = ml.deltas;
            let (ch, ab) = load_matrix_chunks_with_lora(w, gpu, &key, n, k, prefer_q8, force_f32, &mut deltas)?;
            let mut factors = Vec::with_capacity(deltas.len());
            let mut lb = 0u64;
            for d in deltas {
                let (a_chunks, a_bytes, b_chunks, b_bytes, r_even) = if d.rank % 2 == 0 {
                    let (ac, ab) = upload_f32_or_f16_chunks(gpu, &d.a, d.rank, k, false);
                    let (bc, bb) = upload_f32_or_f16_chunks(gpu, &d.b, n, d.rank, false);
                    (ac, ab, bc, bb, d.rank)
                } else {
                    let (a_pad, b_pad, r_even) =
                        crate::common::webgpu_weights::pad_lora_even_rank(&d.a, &d.b, n, k, d.rank);
                    let (ac, ab) = upload_f32_or_f16_chunks(gpu, &a_pad, r_even, k, false);
                    let (bc, bb) = upload_f32_or_f16_chunks(gpu, &b_pad, n, r_even, false);
                    (ac, ab, bc, bb, r_even)
                };
                let mut a_chunks = a_chunks;
                let a = a_chunks.pop().expect("LoRA A single chunk");
                lb = lb.saturating_add(a_bytes).saturating_add(b_bytes);
                factors.push(LoraFactor { a, b: b_chunks, rank: r_even });
            }
            (ch, ab, factors, lb)
        };
        let bias_bytes = if bias.is_some() { (n * 4) as u64 } else { 0 };
        Ok(Self {
            chunks,
            bias,
            loras,
            n,
            k,
            approx_bytes: approx_bytes + bias_bytes + lora_bytes,
        })
    }

    pub(crate) fn max_lora_dims(&self) -> (usize, usize, usize) {
        let r = self.loras.iter().map(|f| f.rank).max().unwrap_or(0);
        if r == 0 { (0, 0, 0) } else { (r, self.n, self.k) }
    }

    /// Construct from host f32 weights `[n, k]` and optional bias `[n]`.
    pub(crate) fn from_f32(
        gpu: &ggml_rs_wgpu::WgpuBackend,
        weight: &[f32],
        bias: Option<&[f32]>,
        n: usize,
        k: usize,
        force_f32: bool,
    ) -> Result<Self> {
        if weight.len() != n * k {
            candle_core::bail!("from_f32: expected {} floats for [{n}, {k}], got {}", n * k, weight.len());
        }
        let bias_dv = bias.map(|b| {
            let dv = gpu.vec(n);
            gpu.upload(&dv, b);
            dv
        });
        let (chunks, approx_bytes) = upload_f32_or_f16_chunks(gpu, weight, n, k, force_f32);
        Ok(Self {
            chunks,
            bias: bias_dv,
            loras: Vec::new(),
            n,
            k,
            approx_bytes: approx_bytes + if bias.is_some() { (n * 4) as u64 } else { 0 },
        })
    }

    /// Record `y[r] = W x[r] (+ bias)` for `rows` rows (`x`: `[rows, k]`, `y`: `[rows, n]`).
    /// When `ranged` is true, uses power-of-two scaled tensor-core kernels (`matmul_rows_ranged` /
    /// `matmul_f16_rows_ranged`) to prevent FP16 overflow on high-magnitude SwiGLU / LLM activations.
    /// `exact_f32_in` reads `x` as unrounded f32 for f16 weights (for small or sensitive projections).
    pub(crate) fn forward(
        &self,
        rec: &mut dyn ChainRecorder,
        x: &DeviceVec,
        y: &DeviceVec,
        rows: usize,
        ranged: bool,
        exact_f32_in: bool,
        chunk_tmp: Option<&DeviceVec>,
    ) {
        self.forward_lora(rec, x, y, rows, ranged, exact_f32_in, chunk_tmp, None);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_lora(
        &self,
        rec: &mut dyn ChainRecorder,
        x: &DeviceVec,
        y: &DeviceVec,
        rows: usize,
        ranged: bool,
        exact_f32_in: bool,
        chunk_tmp: Option<&DeviceVec>,
        lora_scratch: Option<&LoraScratch>,
    ) {
        if rows == 0 {
            return;
        }
        if self.chunks.len() == 1 {
            Self::dispatch_chunk(rec, &self.chunks[0], self.k, x, y, rows, ranged, exact_f32_in);
        } else {
            let tmp = chunk_tmp.expect("chunked H3Mat (n > 65535) requires scratch buffer");
            let mut col0 = 0usize;
            for ch in &self.chunks {
                let cn = ch.rows();
                Self::dispatch_chunk(rec, ch, self.k, x, tmp, rows, ranged, exact_f32_in);
                rec.store_rows(tmp, y, rows, cn, 0, self.n, col0);
                col0 += cn;
            }
        }
        if !self.loras.is_empty() {
            let ls = lora_scratch.expect("H3Mat with attached LoRA requires LoraScratch");
            if rows <= ls.tile {
                for f in &self.loras {
                    Self::dispatch_chunk(rec, &f.a, self.k, x, &ls.r, rows, ranged, exact_f32_in);
                    if f.b.len() == 1 {
                        Self::dispatch_chunk(rec, &f.b[0], f.rank, &ls.r, &ls.out, rows, ranged, exact_f32_in);
                    } else {
                        let ctmp = chunk_tmp.expect("chunked LoRA B (n > 65535) requires scratch buffer");
                        let mut col0 = 0usize;
                        for ch in &f.b {
                            let cn = ch.rows();
                            Self::dispatch_chunk(rec, ch, f.rank, &ls.r, ctmp, rows, ranged, exact_f32_in);
                            rec.store_rows(ctmp, &ls.out, rows, cn, 0, self.n, col0);
                            col0 += cn;
                        }
                    }
                    rec.add(&first(y, rows * self.n), &first(&ls.out, rows * self.n));
                }
            } else {
                let mut off = 0usize;
                while off < rows {
                    let take = (rows - off).min(ls.tile);
                    rec.copy(x, off * self.k, &ls.x, 0, take * self.k);
                    rec.copy(y, off * self.n, &ls.y, 0, take * self.n);
                    for f in &self.loras {
                        Self::dispatch_chunk(rec, &f.a, self.k, &ls.x, &ls.r, take, ranged, exact_f32_in);
                        if f.b.len() == 1 {
                            Self::dispatch_chunk(rec, &f.b[0], f.rank, &ls.r, &ls.out, take, ranged, exact_f32_in);
                        } else {
                            let ctmp = chunk_tmp.expect("chunked LoRA B (n > 65535) requires scratch buffer");
                            let mut col0 = 0usize;
                            for ch in &f.b {
                                let cn = ch.rows();
                                Self::dispatch_chunk(rec, ch, f.rank, &ls.r, ctmp, take, ranged, exact_f32_in);
                                rec.store_rows(ctmp, &ls.out, take, cn, 0, self.n, col0);
                                col0 += cn;
                            }
                        }
                        rec.add(&first(&ls.y, take * self.n), &first(&ls.out, take * self.n));
                    }
                    rec.copy(&ls.y, 0, y, off * self.n, take * self.n);
                    off += take;
                }
            }
        }
        if let Some(b) = &self.bias {
            rec.add_bias_rows(y, b, rows, self.n);
        }
    }

    fn dispatch_chunk(
        rec: &mut dyn ChainRecorder,
        chunk: &MatChunk,
        k: usize,
        x: &DeviceVec,
        y: &DeviceVec,
        rows: usize,
        ranged: bool,
        exact_f32_in: bool,
    ) {
        match chunk {
            MatChunk::Quant { q, .. } => {
                if ranged {
                    rec.matmul_rows_ranged(q, x, y, rows);
                } else {
                    rec.matmul_rows(q, x, y, rows);
                }
            }
            MatChunk::F16 { v, rows: cn } => {
                if exact_f32_in {
                    rec.matmul_f16_rows_f32(v, *cn, k, x, y, rows);
                } else if ranged {
                    rec.matmul_f16_rows_ranged(v, *cn, k, x, y, rows);
                } else {
                    rec.matmul_f16_rows(v, *cn, k, x, y, rows);
                }
            }
            MatChunk::F32 { v, rows: cn } => {
                rec.matmul_f32_rows(v, *cn, k, x, y, rows);
            }
        }
    }
}

impl MatChunk {
    fn rows(&self) -> usize {
        match self {
            Self::Quant { rows, .. } | Self::F16 { rows, .. } | Self::F32 { rows, .. } => *rows,
        }
    }
}

/// Optional low-rank or dense linear projection (`down` + `up` when checkpoint uses low-rank SVD blocks).
pub(crate) enum MaybeLowRank {
    Dense(H3Mat),
    LowRank { down: H3Mat, up: H3Mat, rank: usize },
}

impl MaybeLowRank {
    pub(crate) fn load_with_lora(
        w: &mut Weights,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        name: &str,
        prefer_q8: bool,
        bank: Option<&mut lora::LoraBank>,
    ) -> Result<Self> {
        let down_key = format!("{name}.down");
        if w.has(&format!("{down_key}.weight")) {
            let down = H3Mat::load(w, gpu, &down_key, prefer_q8, false)?;
            let up = H3Mat::load(w, gpu, &format!("{name}.up"), prefer_q8, false)?;
            let rank = down.n;
            Ok(Self::LowRank { down, up, rank })
        } else {
            Ok(Self::Dense(H3Mat::load_with_lora(w, gpu, name, prefer_q8, false, bank)?))
        }
    }

    pub(crate) fn max_rank(&self) -> usize {
        match self {
            Self::Dense(_) => 0,
            Self::LowRank { rank, .. } => *rank,
        }
    }

    pub(crate) fn max_lora_dims(&self) -> (usize, usize, usize) {
        match self {
            Self::Dense(m) => m.max_lora_dims(),
            Self::LowRank { .. } => (0, 0, 0),
        }
    }

    pub(crate) fn approx_bytes(&self) -> u64 {
        match self {
            Self::Dense(m) => m.approx_bytes,
            Self::LowRank { down, up, .. } => down.approx_bytes + up.approx_bytes,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &self,
        rec: &mut dyn ChainRecorder,
        x: &DeviceVec,
        y: &DeviceVec,
        rows: usize,
        ranged: bool,
        rank_tmp: Option<&DeviceVec>,
        lora_scratch: Option<&LoraScratch>,
    ) {
        match self {
            Self::Dense(m) => m.forward_lora(rec, x, y, rows, ranged, false, None, lora_scratch),
            Self::LowRank { down, up, .. } => {
                let tmp = rank_tmp.expect("low-rank projection requires rank scratch buffer");
                down.forward(rec, x, tmp, rows, ranged, false, None);
                up.forward(rec, tmp, y, rows, ranged, false, None);
            }
        }
    }
}

fn upload_quant(
    gpu: &ggml_rs_wgpu::WgpuBackend,
    g: ggml_quants::GgmlType,
    bytes: Vec<u8>,
    n: usize,
    k: usize,
) -> Result<(Vec<MatChunk>, u64)> {
    let approx = bytes.len() as u64;
    let qt = QuantizedTensor::from_bytes_cpu(bytes, vec![n, k], g);
    let dev = gpu.to_device_quant(qt);
    if !gpu.holds(&dev) {
        candle_core::bail!("device could not hold {g:?} matrix [{n}, {k}]");
    }
    Ok((vec![MatChunk::Quant { q: dev, rows: n }], approx))
}

/// Check that every little-endian IEEE 754 binary16 value in `bytes` is finite (not Inf/NaN),
/// scanning across CPU cores without allocating a copy.
fn f16_bytes_finite(bytes: &[u8]) -> bool {
    use std::sync::atomic::{AtomicBool, Ordering};
    if bytes.len() % 2 != 0 {
        return false;
    }
    let check = |slice: &[u8]| -> bool {
        slice.chunks_exact(2).all(|p| (u16::from_le_bytes([p[0], p[1]]) & 0x7c00) != 0x7c00)
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
    if bytes.len() < (4 << 20) || threads <= 1 {
        return check(bytes);
    }
    let chunk_bytes = (bytes.len().div_ceil(threads) + 1) & !1;
    let ok = AtomicBool::new(true);
    std::thread::scope(|s| {
        for part in bytes.chunks(chunk_bytes) {
            let ok = &ok;
            s.spawn(move || {
                if !ok.load(Ordering::Relaxed) {
                    return;
                }
                if !check(part) {
                    ok.store(false, Ordering::Relaxed);
                }
            });
        }
    });
    ok.into_inner()
}

/// Upload validated little-endian F16 bytes directly to GPU without repacking into host `Vec<f32>`.
fn upload_f16_byte_chunks(
    gpu: &ggml_rs_wgpu::WgpuBackend,
    bytes: &[u8],
    n: usize,
    k: usize,
) -> (Vec<MatChunk>, u64) {
    let row_bytes = k * 2;
    let step = if n <= 65_535 { n } else { MAX_ROWS_CHUNK };
    let mut chunks = Vec::with_capacity(n.div_ceil(step));
    let mut r0 = 0usize;
    while r0 < n {
        let take = (n - r0).min(step);
        let slice = &bytes[r0 * row_bytes..(r0 + take) * row_bytes];
        let dv = gpu.vec_of_bytes(slice);
        chunks.push(MatChunk::F16 { v: dv, rows: take });
        r0 += take;
    }
    (chunks, bytes.len() as u64)
}

fn upload_f16_word_chunks(
    gpu: &ggml_rs_wgpu::WgpuBackend,
    words: &[f32],
    n: usize,
    k: usize,
) -> (Vec<MatChunk>, u64) {
    let row_words = k / 2;
    let step = if n <= 65_535 { n } else { MAX_ROWS_CHUNK };
    let mut chunks = Vec::with_capacity(n.div_ceil(step));
    let mut r0 = 0usize;
    while r0 < n {
        let take = (n - r0).min(step);
        let slice = &words[r0 * row_words..(r0 + take) * row_words];
        let dv = gpu.vec(slice.len());
        gpu.upload(&dv, slice);
        chunks.push(MatChunk::F16 { v: dv, rows: take });
        r0 += take;
    }
    (chunks, (words.len() * 4) as u64)
}

fn upload_f32_or_f16_chunks(
    gpu: &ggml_rs_wgpu::WgpuBackend,
    values: &[f32],
    n: usize,
    k: usize,
    force_f32: bool,
) -> (Vec<MatChunk>, u64) {
    if !force_f32 && k % 2 == 0 {
        if let Some(words) = f16_words_f32(values) {
            return upload_f16_word_chunks(gpu, &words, n, k);
        }
    }
    let step = if n <= 65_535 { n } else { MAX_ROWS_CHUNK };
    let mut chunks = Vec::with_capacity(n.div_ceil(step));
    let mut r0 = 0usize;
    while r0 < n {
        let take = (n - r0).min(step);
        let slice = &values[r0 * k..(r0 + take) * k];
        let dv = gpu.vec(slice.len());
        gpu.upload(&dv, slice);
        chunks.push(MatChunk::F32 { v: dv, rows: take });
        r0 += take;
    }
    (chunks, (values.len() * 4) as u64)
}

/// Upload raw little-endian bytes directly to GPU (padding only the tail up to 4 bytes if needed).
fn upload_raw_bytes(gpu: &ggml_rs_wgpu::WgpuBackend, bytes: &[u8]) -> DeviceVec {
    if bytes.is_empty() {
        return gpu.vec(1);
    }
    if bytes.len() % 4 == 0 {
        return gpu.vec_of_bytes(bytes);
    }
    let mut padded = Vec::with_capacity(bytes.len().div_ceil(4) * 4);
    padded.extend_from_slice(bytes);
    padded.resize(bytes.len().div_ceil(4) * 4, 0);
    gpu.vec_of_bytes(&padded)
}

/// Merge all `deltas` (`B @ A`) straight into an on-device packed F16 matrix `v` (`[n, k]`) using
/// row-chunked tensor-core matmuls so runtime denoising pays zero LoRA overhead. Returns `true`
/// if all deltas were merged on GPU (and clears `deltas`).
fn merge_loras_into_f16_gpu(
    gpu: &ggml_rs_wgpu::WgpuBackend,
    v: &DeviceVec,
    n: usize,
    k: usize,
    deltas: &mut Vec<lora::LoraDelta>,
) -> bool {
    if deltas.is_empty() {
        return true;
    }
    if k % 2 != 0 || k > 65_535 || n == 0 {
        return false;
    }
    let mut prepared = Vec::with_capacity(deltas.len());
    for d in deltas.iter() {
        let r = d.rank;
        let r_even = if r % 2 == 0 { r } else { r + 1 };
        // Transpose A [r, k] -> A^T [k, r_even] so `matmul_f16_rows(A^T, B)` produces `B @ A` [n, k].
        let mut at = vec![0.0f32; k * r_even];
        for ri in 0..r {
            let row = &d.a[ri * k..(ri + 1) * k];
            for ci in 0..k {
                at[ci * r_even + ri] = row[ci];
            }
        }
        let Some(at_words) = f16_words_f32(&at) else {
            return false;
        };
        let b_pad = if r_even == r {
            d.b.clone()
        } else {
            crate::common::webgpu_weights::pad_rows_even_cols(&d.b, n, r).0
        };
        prepared.push((at_words, b_pad, r_even));
    }
    let tile = n.min(LORA_MERGE_ROW_TILE);
    let max_r = prepared.iter().map(|(_, _, r)| *r).max().unwrap_or(2);
    let b_tile = if n > tile { Some(gpu.vec(tile * max_r)) } else { None };
    let delta_buf = gpu.vec(tile * k);
    for (at_words, b_pad, r_even) in prepared {
        let ad = gpu.vec(at_words.len());
        gpu.upload(&ad, &at_words);
        let bd = gpu.vec(b_pad.len());
        gpu.upload(&bd, &b_pad);
        let mut rec = gpu.begin();
        rec.keep_groups(false);
        if n <= tile {
            rec.matmul_f16_rows(&ad, k, r_even, &bd, &delta_buf, n);
            rec.add_f16_at(v, 0, &delta_buf, n * k);
        } else {
            let bt = b_tile.as_ref().expect("tile buffer");
            let mut r0 = 0usize;
            while r0 < n {
                let take = (n - r0).min(tile);
                rec.copy(&bd, r0 * r_even, bt, 0, take * r_even);
                rec.matmul_f16_rows(&ad, k, r_even, &first(bt, take * r_even), &first(&delta_buf, take * k), take);
                rec.add_f16_at(v, r0 * (k / 2), &delta_buf, take * k);
                r0 += take;
            }
        }
        rec.send();
    }
    deltas.clear();
    true
}

/// Finish an on-device packed F16 matrix `v` (`[n, k]`): when `prefer_q8 && k % 256 == 0`, quantize
/// the *clean* base weight straight to GPU-resident `Q8_0` without PCIe readback and keep `deltas`
/// intact as exact F16 runtime branches (`y += B @ (A @ x)`). Folding small turbo/distilled LoRA
/// updates (`dw_rms ~ 1e-4..4e-4`) prior to `Q8_0` quantization (`step ~ 2.5e-3..3e-3`) zeroes
/// 30-65% of the delta (`cos ~ 0.24-0.43`) and causes mid-clip anatomy defects. Only merge on GPU
/// when the matrix remains `F16` (`cos ~ 0.99+`).
fn finalize_f16_matrix_gpu(
    gpu: &ggml_rs_wgpu::WgpuBackend,
    v: DeviceVec,
    n: usize,
    k: usize,
    prefer_q8: bool,
    deltas: &mut Vec<lora::LoraDelta>,
) -> (Vec<MatChunk>, u64) {
    if prefer_q8 && k % 256 == 0 {
        if let Some(dev) = gpu.quantize_f16_to_q8_0(&v, n, k) {
            let approx = (n * (k / 32) * 34) as u64;
            return (vec![MatChunk::Quant { q: dev, rows: n }], approx);
        }
        let mut rec = gpu.begin();
        rec.keep_groups(false);
        rec.read(&v);
        let f16_out = rec.finish().into_iter().next().unwrap_or_default();
        drop(v);
        let q8 = crate::common::webgpu_weights::q8_0_f16_words(&f16_out);
        if let Ok(res) = upload_quant(gpu, ggml_quants::GgmlType::Q8_0, q8, n, k) {
            return res;
        }
        return upload_f16_word_chunks(gpu, &f16_out, n, k);
    }
    let _ = merge_loras_into_f16_gpu(gpu, &v, n, k, deltas);
    (vec![MatChunk::F16 { v, rows: n }], (n * k * 2) as u64)
}

fn load_matrix_chunks_with_lora(
    w: &mut Weights,
    gpu: &ggml_rs_wgpu::WgpuBackend,
    key: &str,
    n: usize,
    k: usize,
    prefer_q8: bool,
    force_f32: bool,
    deltas: &mut Vec<lora::LoraDelta>,
) -> Result<(Vec<MatChunk>, u64)> {
    // Small/sensitive projections (e.g. patch proj, final video_out, adaln_proj k=8).
    if force_f32 {
        let vals = w.tensor(key, &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        return Ok(upload_f32_or_f16_chunks(gpu, &vals, n, k, true));
    }

    // 1. ComfyUI W4A8 decoded straight on GPU -> optional GPU LoRA merge -> optional GPU Q8_0 pack (zero readback!).
    if let Some(q) = w.w4a8(key)? {
        if n <= 65_535 {
            let cd = upload_raw_bytes(gpu, &q.codes);
            let rd = upload_raw_bytes(gpu, &q.rel);
            let ch = gpu.vec(q.rows);
            let bk = gpu.vec(16);
            let v = gpu.vec(q.rows * q.cols / 2);
            gpu.upload(&ch, &q.channel);
            gpu.upload(&bk, &q.book);
            let mut rec = gpu.begin();
            rec.keep_groups(false);
            rec.w4a8_f16(&cd, &rd, &ch, &bk, q.rows, q.cols, q.rotation, &v);
            rec.send();
            drop((cd, rd, ch, bk));
            return Ok(finalize_f16_matrix_gpu(gpu, v, n, k, prefer_q8, deltas));
        }
    }

    // 1b. ComfyUI INT8 (`int8_tensorwise`, optional per-row scale + ConvRot Hadamard) streamed directly
    // from parallel-read I8 bytes into Q8_0 blocks or packed F16 words in L1-sized groups (zero Vec<f32> churn).
    if let Some(q) = w.int8_tensorwise(key)? {
        if prefer_q8 && k % 256 == 0 && (q.rotation == 0 || k % q.rotation == 0) {
            let group = q.rotation.max(32);
            let q8 = crate::common::webgpu_weights::q8_0_codes(&q.codes, group, |at, c, x| q.fill_group(at, c, x));
            if let Ok(res) = upload_quant(gpu, ggml_quants::GgmlType::Q8_0, q8, n, k) {
                return Ok(res);
            }
        }
        if k % 2 == 0 && (q.rotation == 0 || k % q.rotation == 0) {
            let group = q.rotation.max(2);
            if let Some(words) = crate::common::webgpu_weights::f16_words_codes(&q.codes, group, |at, c, x| q.fill_group(at, c, x)) {
                if !deltas.is_empty() && n <= 65_535 {
                    let v = gpu.vec(words.len());
                    gpu.upload(&v, &words);
                    return Ok(finalize_f16_matrix_gpu(gpu, v, n, k, false, deltas));
                }
                return Ok(upload_f16_word_chunks(gpu, &words, n, k));
            }
        }
    }

    // 2. Native raw bytes path (GGUF blocks or BF16 safetensors).
    match w.raw(key)? {
        Some(Raw::Ggml(dt, mut bytes)) => {
            // Keep native GPU quantized blocks whenever supported (works for Q3_K, Q4_K, Q5_K, Q6_K,
            // Q8_0, Q4_0, Q5_0 — including mixed-precision UD-* GGUFs!) without cloning `bytes` on success.
            if let Some(g) = native_quant_type(dt) {
                if k % g.block_size() == 0 && (n <= 65_535 || k % 256 == 0) {
                    let approx = bytes.len() as u64;
                    let qt = QuantizedTensor::from_bytes_cpu(bytes, vec![n, k], g);
                    let dev = gpu.to_device_quant(qt);
                    if gpu.holds(&dev) {
                        return Ok((vec![MatChunk::Quant { q: dev, rows: n }], approx));
                    }
                    bytes = dev.bytes().to_vec();
                }
            }
            // Non-native compact GGUF quants (Q2_K, Q4_1, Q5_1, IQ*): decode to f32 and either
            // re-quantize to Q8_0 (halving VRAM vs F16 when k % 256 == 0) or pack to F16.
            if !matches!(dt, GgmlDType::F16 | GgmlDType::BF16 | GgmlDType::F32) && k % 256 == 0 && prefer_q8 {
                let vals = if let Some(g) = ggml(dt).filter(|g| ggml_quants::is_supported(*g) && k % g.block_size() == 0) {
                    let mut out = vec![0.0f32; n * k];
                    let row_b = k / g.block_size() * g.type_size();
                    crate::common::webgpu_weights::on_cores(&bytes, row_b, &mut out, k, |src, dst| {
                        for (r, d) in src.chunks_exact(row_b).zip(dst.chunks_exact_mut(k)) {
                            let _ = ggml_quants::dequantize(g, r, d);
                        }
                    });
                    out
                } else {
                    w.tensor(key, &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?
                };
                if let Ok(res) = upload_quant(gpu, ggml_quants::GgmlType::Q8_0, q8_0(&vals), n, k) {
                    return Ok(res);
                }
                return Ok(upload_f32_or_f16_chunks(gpu, &vals, n, k, false));
            }
            if dt == GgmlDType::F16 && k % 2 == 0 {
                if let Some(words) = f16_words_halves(&bytes) {
                    return Ok(upload_f16_word_chunks(gpu, &words, n, k));
                }
            }
            if dt == GgmlDType::BF16 && k % 2 == 0 {
                if prefer_q8 && k % 256 == 0 {
                    if let Ok(res) = upload_quant(gpu, ggml_quants::GgmlType::Q8_0, q8_0_bf16(&bytes), n, k) {
                        return Ok(res);
                    }
                }
                if let Some(words) = f16_words(&bytes) {
                    return Ok(upload_f16_word_chunks(gpu, &words, n, k));
                }
            }
            if let Some(words) = f16_words_ggml(dt, &bytes, n, k) {
                return Ok(upload_f16_word_chunks(gpu, &words, n, k));
            }
            let vals = w.tensor(key, &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            Ok(upload_f32_or_f16_chunks(gpu, &vals, n, k, false))
        }
        Some(Raw::Bf16(bytes)) => {
            if prefer_q8 && k % 256 == 0 {
                if let Ok(res) = upload_quant(gpu, ggml_quants::GgmlType::Q8_0, q8_0_bf16(&bytes), n, k) {
                    return Ok(res);
                }
            }
            if !deltas.is_empty() && n <= 65_535 {
                if let Some(words) = f16_words(&bytes) {
                    let v = gpu.vec(words.len());
                    gpu.upload(&v, &words);
                    return Ok(finalize_f16_matrix_gpu(gpu, v, n, k, false, deltas));
                }
            }
            if let Some(words) = f16_words(&bytes) {
                return Ok(upload_f16_word_chunks(gpu, &words, n, k));
            }
            let vals = w.tensor(key, &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            Ok(upload_f32_or_f16_chunks(gpu, &vals, n, k, true))
        }
        None => {
            if let Some((bytes, _)) = w.raw_f16(key)? {
                if k % 2 == 0 && bytes.len() == n * k * 2 && f16_bytes_finite(&bytes) {
                    if n <= 65_535 && (!deltas.is_empty() || (prefer_q8 && k % 256 == 0)) {
                        let v = gpu.vec_of_bytes(&bytes);
                        return Ok(finalize_f16_matrix_gpu(gpu, v, n, k, prefer_q8, deltas));
                    }
                    return Ok(upload_f16_byte_chunks(gpu, &bytes, n, k));
                }
            }
            // Covers F32 safetensors, FP8 / INT8 comfy_quant safetensors, and fallback GGUFs.
            let vals = w.tensor(key, &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            if prefer_q8 && k % 256 == 0 {
                if let Ok(res) = upload_quant(gpu, ggml_quants::GgmlType::Q8_0, q8_0(&vals), n, k) {
                    return Ok(res);
                }
            }
            Ok(upload_f32_or_f16_chunks(gpu, &vals, n, k, false))
        }
    }
}

/// Upload a 1D f32 tensor from `w` onto `gpu`.
pub(crate) fn upload_vec(w: &mut Weights, gpu: &ggml_rs_wgpu::WgpuBackend, key: &str, expected: usize) -> Result<DeviceVec> {
    let vals = w.tensor(key, &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    if vals.len() != expected {
        candle_core::bail!("{key}: expected {expected} floats, got {}", vals.len());
    }
    let dv = gpu.vec(expected);
    gpu.upload(&dv, &vals);
    Ok(dv)
}
