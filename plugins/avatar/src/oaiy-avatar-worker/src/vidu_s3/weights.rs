//! Quantized and BF16 weight loading for Vidu-S3 Avatar (Mini backbone, optional refiner,
//! and T5Gemma-9B text encoder) onto OAIY's WebGPU backend (`ggml-rs-wgpu`).
//!
//! Supported safetensors linear formats (read in place, no offline converter):
//! - **W4A16 groupwise INT4 (`locraftapp/vidu-s3-avatar-mini-int4`)**:
//!   `weight` (`U8`, `[n, k/2]`, signed two's-complement 4-bit nibbles, even col in low nibble)
//!   + `weight_scale` (`F16`, `[n, k/128]`). Repacked bit-for-bit into GGML `Q4_0` blocks
//!   (`32` weights/block, `18` bytes/block) so WebGPU's native `Q4_0` DP4A/coop kernels run directly.
//! - **W8A8 groupwise INT8 (official `GensPI/Vidu-S3` quantized)**:
//!   `weight` (`I8`, `[n, k]`) + `weight_scale` (`F32`, `[n, k/G]`, `G = 64` or `128`).
//!   Repacked directly into GGML `Q8_0` blocks (`32` weights/block, `34` bytes/block) for WebGPU.
//! - **Comfy Kitchen ConvRot INT8 (`DeepBeepMeep/Vidu-S3`)**:
//!   decoded via `common::comfy_quant` into `Q8_0` or packed `F16`.
//! - **Plain `BF16` / `F16` / `F32`**: uploaded as `F16`, `Q8_0` (when `prefer_q8`), or `F32`.

use oaiy_media::common::comfy_quant;
use oaiy_media::common::webgpu_weights::{bf16, f16_words, f16_words_f32, f16_words_halves, on_cores_at, q8_0, q8_0_bf16, q8_0_f16_words};
use candle_core::{DType, Device, Result};
use oaiy_engine::safetensors::{Dtype, StIndex};

#[cfg(feature = "webgpu")]
use ggml_rs::{Backend, ChainRecorder, DeviceChain, DeviceVec, QuantizedTensor};

pub(crate) fn err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::Msg(format!("Vidu-S3: {e}"))
}

/// Read any floating-point safetensors tensor (`F32`, `BF16`, `F16`) into host `Vec<f32>`.
pub fn read_f32(index: &StIndex, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let info = index.info(key).map_err(candle_core::Error::wrap)?;
    let shape = info.shape.clone();
    let raw = index.read_par(key).map_err(candle_core::Error::wrap)?;
    let vals = match info.dtype {
        Dtype::F32 => raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        Dtype::BF16 => raw.chunks_exact(2).map(bf16).collect(),
        Dtype::F16 => raw
            .chunks_exact(2)
            .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect(),
        other => candle_core::bail!("Vidu-S3: {key}: unsupported float dtype {other:?}"),
    };
    Ok((vals, shape))
}

/// Evaluate a host linear layer `y = W x + b` in F32 (used once at load time to precompute
/// AdaLN modulation vectors before dropping the 9.7 GB `adamod` matrices).
pub fn host_linear_f32(index: &StIndex, prefix: &str, x: &[f32]) -> Result<Vec<f32>> {
    let wkey = format!("{prefix}.weight");
    let bkey = format!("{prefix}.bias");
    let info = index.info(&wkey).map_err(candle_core::Error::wrap)?;
    let &[n, k] = info.shape.as_slice() else {
        candle_core::bail!("Vidu-S3: {wkey}: expected 2D weight, got {:?}", info.shape);
    };
    if x.len() != k {
        candle_core::bail!("Vidu-S3: {wkey}: input len {} != {k}", x.len());
    }
    let bias = if index.get(&bkey).is_some() {
        let (b, _) = read_f32(index, &bkey)?;
        if b.len() != n {
            candle_core::bail!("Vidu-S3: {bkey}: bias len {} != {n}", b.len());
        }
        Some(b)
    } else {
        None
    };
    let raw = index.read_par(&wkey).map_err(candle_core::Error::wrap)?;
    let mut out = vec![0.0f32; n];
    match info.dtype {
        Dtype::BF16 => {
            on_cores_at(&raw, k * 2, &mut out, 1, |byte_off, rows_bytes, dst| {
                let row0 = byte_off / (k * 2);
                for (r, (row_b, y)) in rows_bytes.chunks_exact(k * 2).zip(dst.iter_mut()).enumerate() {
                    let mut sum = bias.as_ref().map_or(0.0f32, |b| b[row0 + r]);
                    for (pair, &xv) in row_b.chunks_exact(2).zip(x.iter()) {
                        sum += bf16(pair) * xv;
                    }
                    *y = sum;
                }
            });
        }
        Dtype::F16 => {
            on_cores_at(&raw, k * 2, &mut out, 1, |byte_off, rows_bytes, dst| {
                let row0 = byte_off / (k * 2);
                for (r, (row_b, y)) in rows_bytes.chunks_exact(k * 2).zip(dst.iter_mut()).enumerate() {
                    let mut sum = bias.as_ref().map_or(0.0f32, |b| b[row0 + r]);
                    for (pair, &xv) in row_b.chunks_exact(2).zip(x.iter()) {
                        sum += half::f16::from_le_bytes([pair[0], pair[1]]).to_f32() * xv;
                    }
                    *y = sum;
                }
            });
        }
        Dtype::F32 => {
            on_cores_at(&raw, k * 4, &mut out, 1, |byte_off, rows_bytes, dst| {
                let row0 = byte_off / (k * 4);
                for (r, (row_b, y)) in rows_bytes.chunks_exact(k * 4).zip(dst.iter_mut()).enumerate() {
                    let mut sum = bias.as_ref().map_or(0.0f32, |b| b[row0 + r]);
                    for (quad, &xv) in row_b.chunks_exact(4).zip(x.iter()) {
                        sum += f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]) * xv;
                    }
                    *y = sum;
                }
            });
        }
        other => candle_core::bail!("Vidu-S3: {wkey}: unsupported dtype {other:?} for host linear"),
    }
    Ok(out)
}

/// Bit-exact repack of `locraftapp` W4A16 groupwise INT4 (`U8` `[n, k/2]`, signed two's-complement
/// even-column-low-nibble + `F16` `[n, k/G]` scales, `G` a multiple of 32) into GGML `Q4_0` blocks
/// (`18` bytes per 32 elements: `2`-byte `f16` scale + `16` bytes where low nibble is `i` and high
/// nibble is `i + 16`, biased by `+8`).
pub fn pack_int4_groupwise_to_q4_0(
    packed: &[u8],
    scales_f16_bytes: &[u8],
    n: usize,
    k: usize,
    group_size: usize,
) -> Result<Vec<u8>> {
    if k == 0 || k % 32 != 0 || group_size == 0 || group_size % 32 != 0 || k % group_size != 0 {
        candle_core::bail!("Vidu-S3: invalid INT4 dimensions n={n}, k={k}, group_size={group_size}");
    }
    let half_k = k / 2;
    let groups = k / group_size;
    if packed.len() != n * half_k {
        candle_core::bail!("Vidu-S3: INT4 weight bytes {} != {}", packed.len(), n * half_k);
    }
    if scales_f16_bytes.len() != n * groups * 2 {
        candle_core::bail!(
            "Vidu-S3: INT4 scale bytes {} != {}",
            scales_f16_bytes.len(),
            n * groups * 2
        );
    }
    let blocks_per_row = k / 32;
    let blocks_per_group = group_size / 32;
    let row_out_bytes = blocks_per_row * 18;
    let mut out = vec![0u8; n * row_out_bytes];
    on_cores_at(packed, half_k, &mut out, row_out_bytes, |byte_off, src_rows, dst_rows| {
        let row0 = byte_off / half_k;
        for (r, (src_row, dst_row)) in src_rows
            .chunks_exact(half_k)
            .zip(dst_rows.chunks_exact_mut(row_out_bytes))
            .enumerate()
        {
            let row_idx = row0 + r;
            let scale_row = &scales_f16_bytes[row_idx * groups * 2..(row_idx + 1) * groups * 2];
            for b in 0..blocks_per_row {
                let g = b / blocks_per_group;
                let dst = &mut dst_row[b * 18..(b + 1) * 18];
                dst[0] = scale_row[g * 2];
                dst[1] = scale_row[g * 2 + 1];
                // 32 elements = 16 consecutive packed bytes in src_row[b*16 .. b*16+16].
                // Convert two's-complement 4-bit [-8..7] to biased [0..15] via `^ 0x08`.
                let sb = &src_row[b * 16..(b + 1) * 16];
                let mut elems = [0u8; 32];
                for j in 0..16 {
                    let byte = sb[j];
                    elems[2 * j] = (byte & 0x0F) ^ 0x08;
                    elems[2 * j + 1] = ((byte >> 4) & 0x0F) ^ 0x08;
                }
                for i in 0..16 {
                    dst[2 + i] = elems[i] | (elems[i + 16] << 4);
                }
            }
        }
    });
    Ok(out)
}

/// Pack an FP32 weight matrix `[n, k]` (`k % 32 == 0`) into GGML `Q4_0` blocks (`18` bytes / 32 weights)
/// across all CPU cores â€” cuts VRAM by ~50% vs `Q8_0` and runs natively on WebGPU Tensor Cores.
pub fn pack_f32_to_q4_0(vals: &[f32], n: usize, k: usize) -> Result<Vec<u8>> {
    if k == 0 || k % 32 != 0 || vals.len() != n * k {
        candle_core::bail!("pack_f32_to_q4_0: invalid dims n={n} k={k} len={}", vals.len());
    }
    let blocks_per_row = k / 32;
    let row_out_bytes = blocks_per_row * 18;
    let mut out = vec![0u8; n * row_out_bytes];
    on_cores_at(vals, k, &mut out, row_out_bytes, |_, src_rows, dst_rows| {
        for (src_row, dst_row) in src_rows
            .chunks_exact(k)
            .zip(dst_rows.chunks_exact_mut(row_out_bytes))
        {
            for b in 0..blocks_per_row {
                let blk = &src_row[b * 32..(b + 1) * 32];
                let dst = &mut dst_row[b * 18..(b + 1) * 18];
                let mut amax = 0.0f32;
                let mut v_max = 0.0f32;
                for &v in blk {
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                        v_max = v;
                    }
                }
                let d = v_max / -8.0f32;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                let dh = half::f16::from_f32(d).to_le_bytes();
                dst[0] = dh[0];
                dst[1] = dh[1];
                for i in 0..16 {
                    let q0 = ((blk[i] * id + 8.5).floor() as i32).clamp(0, 15) as u8;
                    let q1 = ((blk[i + 16] * id + 8.5).floor() as i32).clamp(0, 15) as u8;
                    dst[2 + i] = q0 | (q1 << 4);
                }
            }
        }
    });
    Ok(out)
}

/// Direct repack of official `GensPI/Vidu-S3` W8A8 groupwise INT8 (`I8` `[n, k]` + `F32` `[n, k/G]`
/// scales, `G` a multiple of 32) into GGML `Q8_0` blocks (`34` bytes per 32 elements: `2`-byte
/// `f16` scale + `32` signed `i8` codes).
pub fn pack_int8_groupwise_to_q8_0(
    weights_i8: &[u8],
    scales_f32_bytes: &[u8],
    n: usize,
    k: usize,
    group_size: usize,
) -> Result<Vec<u8>> {
    if k == 0 || k % 32 != 0 || group_size == 0 || group_size % 32 != 0 || k % group_size != 0 {
        candle_core::bail!("Vidu-S3: invalid INT8 dimensions n={n}, k={k}, group_size={group_size}");
    }
    let groups = k / group_size;
    if weights_i8.len() != n * k {
        candle_core::bail!("Vidu-S3: INT8 weight bytes {} != {}", weights_i8.len(), n * k);
    }
    if scales_f32_bytes.len() != n * groups * 4 {
        candle_core::bail!(
            "Vidu-S3: INT8 scale bytes {} != {}",
            scales_f32_bytes.len(),
            n * groups * 4
        );
    }
    let blocks_per_row = k / 32;
    let blocks_per_group = group_size / 32;
    let row_out_bytes = blocks_per_row * 34;
    let mut out = vec![0u8; n * row_out_bytes];
    on_cores_at(weights_i8, k, &mut out, row_out_bytes, |byte_off, src_rows, dst_rows| {
        let row0 = byte_off / k;
        for (r, (src_row, dst_row)) in src_rows
            .chunks_exact(k)
            .zip(dst_rows.chunks_exact_mut(row_out_bytes))
            .enumerate()
        {
            let row_idx = row0 + r;
            let scale_row = &scales_f32_bytes[row_idx * groups * 4..(row_idx + 1) * groups * 4];
            for b in 0..blocks_per_row {
                let g = b / blocks_per_group;
                let s = f32::from_le_bytes([
                    scale_row[g * 4],
                    scale_row[g * 4 + 1],
                    scale_row[g * 4 + 2],
                    scale_row[g * 4 + 3],
                ]);
                let d = half::f16::from_f32(s).to_le_bytes();
                let dst = &mut dst_row[b * 34..(b + 1) * 34];
                dst[0] = d[0];
                dst[1] = d[1];
                dst[2..34].copy_from_slice(&src_row[b * 32..(b + 1) * 32]);
            }
        }
    });
    Ok(out)
}

/// Dequantize a `locraftapp` W4A16 or `GensPI` W8A8 weight into F32 on the host (fallback path
/// when `k` is not aligned to WebGPU's native quant block requirements or for unit verification).
pub fn dequant_groupwise_to_f32(
    index: &StIndex,
    prefix: &str,
) -> Result<Option<(Vec<f32>, usize, usize)>> {
    let wkey = format!("{prefix}.weight");
    let skey = format!("{prefix}.weight_scale");
    let Some(winfo) = index.get(&wkey) else {
        return Ok(None);
    };
    let Some(sinfo) = index.get(&skey) else {
        return Ok(None);
    };
    if comfy_quant::has_config(index, &wkey) {
        return Ok(None);
    }
    match (winfo.dtype, sinfo.dtype) {
        (Dtype::U8, Dtype::F16) => {
            let &[n, half_k] = winfo.shape.as_slice() else {
                candle_core::bail!("{wkey}: expected 2D U8 INT4 weight");
            };
            let &[sn, groups] = sinfo.shape.as_slice() else {
                candle_core::bail!("{skey}: expected 2D F16 INT4 scale");
            };
            let k = half_k * 2;
            if sn != n || groups == 0 || k % groups != 0 {
                candle_core::bail!("{wkey}: scale shape {:?} does not match [{n}, {k}]", sinfo.shape);
            }
            let gs = k / groups;
            let raw = index.read_par(&wkey).map_err(candle_core::Error::wrap)?;
            let sraw = index.read_par(&skey).map_err(candle_core::Error::wrap)?;
            let mut out = vec![0.0f32; n * k];
            for r in 0..n {
                for g in 0..groups {
                    let sb = &sraw[(r * groups + g) * 2..(r * groups + g + 1) * 2];
                    let sc = half::f16::from_le_bytes([sb[0], sb[1]]).to_f32();
                    let col0 = g * gs;
                    for j in 0..(gs / 2) {
                        let byte = raw[r * half_k + col0 / 2 + j];
                        let lo = (((byte & 0x0F) as i8) << 4) >> 4;
                        let hi = (((byte >> 4) as i8) << 4) >> 4;
                        out[r * k + col0 + 2 * j] = lo as f32 * sc;
                        out[r * k + col0 + 2 * j + 1] = hi as f32 * sc;
                    }
                }
            }
            Ok(Some((out, n, k)))
        }
        (Dtype::I8, Dtype::F32) => {
            let &[n, k] = winfo.shape.as_slice() else {
                candle_core::bail!("{wkey}: expected 2D I8 INT8 weight");
            };
            let &[sn, groups] = sinfo.shape.as_slice() else {
                candle_core::bail!("{skey}: expected 2D F32 INT8 scale");
            };
            if sn != n || groups == 0 || k % groups != 0 {
                candle_core::bail!("{wkey}: scale shape {:?} does not match [{n}, {k}]", sinfo.shape);
            }
            let gs = k / groups;
            let raw = index.read_par(&wkey).map_err(candle_core::Error::wrap)?;
            let sraw = index.read_par(&skey).map_err(candle_core::Error::wrap)?;
            let mut out = vec![0.0f32; n * k];
            for r in 0..n {
                for g in 0..groups {
                    let off = (r * groups + g) * 4;
                    let sc = f32::from_le_bytes([sraw[off], sraw[off + 1], sraw[off + 2], sraw[off + 3]]);
                    let col0 = g * gs;
                    for j in 0..gs {
                        out[r * k + col0 + j] = (raw[r * k + col0 + j] as i8) as f32 * sc;
                    }
                }
            }
            Ok(Some((out, n, k)))
        }
        _ => Ok(None),
    }
}

/// Detected quantization flavor of a Vidu-S3 backbone / refiner / text encoder checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointQuant {
    Int4G128,
    Int8G64,
    ConvRotInt8,
    Bf16,
}

impl CheckpointQuant {
    pub fn label(self) -> &'static str {
        match self {
            CheckpointQuant::Int4G128 => "int4-g128 (Q4_0)",
            CheckpointQuant::Int8G64 => "int8-g64 (Q8_0)",
            CheckpointQuant::ConvRotInt8 => "int8-convrot (Q8_0)",
            CheckpointQuant::Bf16 => "bf16 (F16)",
        }
    }
}

/// Inspect a safetensors index header to identify its quantization flavor.
pub fn detect_quant(index: &StIndex) -> CheckpointQuant {
    for candidate in [
        "vidu_blocks.0.self_attention.x_qkv.weight",
        "vidu_blocks.0.self_attention.q_proj.weight",
        "vidu_blocks.0.x_mlp.linear_fc1.weight",
        "layers.0.self_attn.q_proj.weight",
        "encoder.layers.0.self_attn.q_proj.weight",
    ] {
        if let Some(info) = index.get(candidate) {
            if comfy_quant::has_config(index, candidate) {
                return CheckpointQuant::ConvRotInt8;
            }
            return match info.dtype {
                Dtype::U8 => CheckpointQuant::Int4G128,
                Dtype::I8 => CheckpointQuant::Int8G64,
                _ => CheckpointQuant::Bf16,
            };
        }
    }
    CheckpointQuant::Bf16
}

/// Linear matrix resident on WebGPU (Q4_0, Q8_0, packed F16, or F32) with optional bias.
#[cfg(feature = "webgpu")]
pub struct ViduMat {
    storage: MatStorage,
    pub bias: Option<DeviceVec>,
    pub n: usize,
    pub k: usize,
    pub approx_bytes: u64,
}

#[cfg(feature = "webgpu")]
enum MatStorage {
    Quant(QuantizedTensor),
    F16(DeviceVec),
    F32(DeviceVec),
}

#[cfg(feature = "webgpu")]
impl ViduMat {
    /// Load `prefix.weight` (and optional `prefix.bias`) from `index` onto `gpu`.
    /// Automatically handles `locraftapp` W4A16 INT4 (`-> Q4_0`), official `GensPI` W8A8 INT8
    /// (`-> Q8_0`), Comfy ConvRot INT8 (`-> Q8_0`), and plain `BF16`/`F16`/`F32`.
    pub fn load(
        index: &StIndex,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        prefix: &str,
        prefer_q8: bool,
        force_f32: bool,
    ) -> Result<Self> {
        let wkey = format!("{prefix}.weight");
        let skey = format!("{prefix}.weight_scale");
        let bkey = format!("{prefix}.bias");
        let winfo = index.info(&wkey).map_err(candle_core::Error::wrap)?;

        let bias = if index.get(&bkey).is_some() {
            let (b, _) = read_f32(index, &bkey)?;
            let dv = gpu.vec(b.len());
            gpu.upload(&dv, &b);
            Some(dv)
        } else {
            None
        };

        // 1. Comfy Kitchen ConvRot INT8 (DeepBeepMeep)
        if !force_f32 && comfy_quant::has_config(index, &wkey) {
            if let Some(q) = comfy_quant::int8_tensorwise(index, &wkey)? {
                let (n, k) = (q.rows, q.cols);
                if prefer_q8 && k % 32 == 0 && (q.rotation == 0 || k % q.rotation == 0) {
                    let group = q.rotation.max(32);
                    let q8 = oaiy_media::common::webgpu_weights::q8_0_codes(&q.codes, group, |at, c, x| {
                        q.fill_group(at, c, x)
                    });
                    if let Some(m) = try_upload_quant(gpu, ggml_quants::GgmlType::Q8_0, q8, n, k, bias.clone()) {
                        return Ok(m);
                    }
                }
                let t = comfy_quant::load(index, &wkey, &Device::Cpu, DType::F32)?
                    .ok_or_else(|| err(format!("{wkey}: comfy_quant load returned None")))?;
                let vals = t.flatten_all()?.to_vec1::<f32>()?;
                return Self::from_f32_parts(gpu, &vals, bias, n, k, prefer_q8, force_f32);
            }
        }

        // 2. Groupwise W4A16 INT4 (`locraftapp`: U8 [n, k/2] + F16 [n, k/G])
        if let Some(sinfo) = index.get(&skey) {
            if winfo.dtype == Dtype::U8 && sinfo.dtype == Dtype::F16 {
                let &[n, half_k] = winfo.shape.as_slice() else {
                    candle_core::bail!("{wkey}: expected 2D U8 INT4 weight, got {:?}", winfo.shape);
                };
                let &[sn, groups] = sinfo.shape.as_slice() else {
                    candle_core::bail!("{skey}: expected 2D F16 scale, got {:?}", sinfo.shape);
                };
                let k = half_k * 2;
                if sn != n || groups == 0 || k % groups != 0 {
                    candle_core::bail!("{wkey}: invalid INT4 scale shape {:?} for [{n}, {k}]", sinfo.shape);
                }
                let gs = k / groups;
                if !force_f32 && k % 32 == 0 && gs % 32 == 0 {
                    let packed = index.read_par(&wkey).map_err(candle_core::Error::wrap)?;
                    let scales = index.read_par(&skey).map_err(candle_core::Error::wrap)?;
                    let q4 = pack_int4_groupwise_to_q4_0(&packed, &scales, n, k, gs)?;
                    if let Some(m) = try_upload_quant(gpu, ggml_quants::GgmlType::Q4_0, q4, n, k, bias.clone()) {
                        return Ok(m);
                    }
                }
                let (vals, n, k) = dequant_groupwise_to_f32(index, prefix)?
                    .ok_or_else(|| err(format!("{wkey}: INT4 dequant failed")))?;
                return Self::from_f32_parts(gpu, &vals, bias, n, k, prefer_q8, force_f32);
            }

            // 3. Official GensPI W8A8 groupwise INT8 (I8 [n, k] + F32 [n, k/G])
            if winfo.dtype == Dtype::I8 && sinfo.dtype == Dtype::F32 {
                let &[n, k] = winfo.shape.as_slice() else {
                    candle_core::bail!("{wkey}: expected 2D I8 INT8 weight, got {:?}", winfo.shape);
                };
                let &[sn, groups] = sinfo.shape.as_slice() else {
                    candle_core::bail!("{skey}: expected 2D F32 scale, got {:?}", sinfo.shape);
                };
                if sn != n || groups == 0 || k % groups != 0 {
                    candle_core::bail!("{wkey}: invalid INT8 scale shape {:?} for [{n}, {k}]", sinfo.shape);
                }
                let gs = k / groups;
                if !force_f32 && k % 32 == 0 && gs % 32 == 0 {
                    let raw = index.read_par(&wkey).map_err(candle_core::Error::wrap)?;
                    let scales = index.read_par(&skey).map_err(candle_core::Error::wrap)?;
                    let q8 = pack_int8_groupwise_to_q8_0(&raw, &scales, n, k, gs)?;
                    if let Some(m) = try_upload_quant(gpu, ggml_quants::GgmlType::Q8_0, q8, n, k, bias.clone()) {
                        return Ok(m);
                    }
                }
                let (vals, n, k) = dequant_groupwise_to_f32(index, prefix)?
                    .ok_or_else(|| err(format!("{wkey}: INT8 dequant failed")))?;
                return Self::from_f32_parts(gpu, &vals, bias, n, k, prefer_q8, force_f32);
            }
        }

        // 4. Plain BF16 / F16 / F32
        let &[n, k] = winfo.shape.as_slice() else {
            candle_core::bail!("{wkey}: expected 2D matrix, got {:?}", winfo.shape);
        };
        if !force_f32 {
            match winfo.dtype {
                Dtype::BF16 => {
                    let raw = index.read_par(&wkey).map_err(candle_core::Error::wrap)?;
                    if prefer_q8 && k % 32 == 0 {
                        let q8 = q8_0_bf16(&raw);
                        if let Some(m) = try_upload_quant(gpu, ggml_quants::GgmlType::Q8_0, q8, n, k, bias.clone()) {
                            return Ok(m);
                        }
                    }
                    if k % 2 == 0 {
                        if let Some(words) = f16_words(&raw) {
                            let v = gpu.vec(words.len());
                            gpu.upload(&v, &words);
                            let bias_bytes = bias.as_ref().map_or(0, |b| (b.len * 4) as u64);
                            return Ok(Self {
                                storage: MatStorage::F16(v),
                                bias,
                                n,
                                k,
                                approx_bytes: (words.len() * 4) as u64 + bias_bytes,
                            });
                        }
                    }
                }
                Dtype::F16 if k % 2 == 0 => {
                    let raw = index.read_par(&wkey).map_err(candle_core::Error::wrap)?;
                    if let Some(words) = f16_words_halves(&raw) {
                        if prefer_q8 && k % 32 == 0 {
                            let q8 = q8_0_f16_words(&words);
                            if let Some(m) = try_upload_quant(gpu, ggml_quants::GgmlType::Q8_0, q8, n, k, bias.clone()) {
                                return Ok(m);
                            }
                        }
                        let v = gpu.vec(words.len());
                        gpu.upload(&v, &words);
                        let bias_bytes = bias.as_ref().map_or(0, |b| (b.len * 4) as u64);
                        return Ok(Self {
                            storage: MatStorage::F16(v),
                            bias,
                            n,
                            k,
                            approx_bytes: (words.len() * 4) as u64 + bias_bytes,
                        });
                    }
                }
                _ => {}
            }
        }
        let (vals, _) = read_f32(index, &wkey)?;
        Self::from_f32_parts(gpu, &vals, bias, n, k, prefer_q8, force_f32)
    }

    /// Load a gated SwiGLU `fc1` projection (`[2 * half_n, k]`, gate followed by up) padded to
    /// `[2 * half_n_pad, k]` by inserting zero rows at the end of each half. Pairs with
    /// [`Self::load_padded_k`] so `ffn_hidden_size = 10880` aligns to `11008` (`% 256 == 0`) and
    /// hits WebGPU cooperative-matrix tensor cores with bit-identical results.
    pub fn load_padded_split_n(
        index: &StIndex,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        prefix: &str,
        half_n_pad: usize,
        prefer_q8: bool,
    ) -> Result<Self> {
        let wkey = format!("{prefix}.weight");
        let skey = format!("{prefix}.weight_scale");
        let winfo = index.info(&wkey).map_err(candle_core::Error::wrap)?;
        let n = winfo.shape[0];
        if n == 2 * half_n_pad || n % 2 != 0 || half_n_pad < n / 2 {
            return Self::load(index, gpu, prefix, prefer_q8, false);
        }
        let half_n = n / 2;
        let pad_rows = half_n_pad - half_n;

        let make_zero_q4_row = |blocks: usize| -> Vec<u8> {
            let mut row = vec![0u8; blocks * 18];
            for b in 0..blocks {
                row[b * 18 + 2..(b + 1) * 18].fill(0x88);
            }
            row
        };

        if !comfy_quant::has_config(index, &wkey) {
            if let Some(sinfo) = index.get(&skey) {
                if winfo.dtype == Dtype::U8 && sinfo.dtype == Dtype::F16 {
                    let k = winfo.shape[1] * 2;
                    let groups = sinfo.shape[1];
                    let gs = k / groups;
                    if k % 32 == 0 && gs % 32 == 0 {
                        let packed = index.read_par(&wkey).map_err(candle_core::Error::wrap)?;
                        let scales = index.read_par(&skey).map_err(candle_core::Error::wrap)?;
                        let q4 = pack_int4_groupwise_to_q4_0(&packed, &scales, n, k, gs)?;
                        let row_bytes = (k / 32) * 18;
                        let zrow = make_zero_q4_row(k / 32);
                        let mut out = Vec::with_capacity(2 * half_n_pad * row_bytes);
                        out.extend_from_slice(&q4[..half_n * row_bytes]);
                        for _ in 0..pad_rows {
                            out.extend_from_slice(&zrow);
                        }
                        out.extend_from_slice(&q4[half_n * row_bytes..]);
                        for _ in 0..pad_rows {
                            out.extend_from_slice(&zrow);
                        }
                        if let Some(m) = try_upload_quant(gpu, ggml_quants::GgmlType::Q4_0, out, 2 * half_n_pad, k, None) {
                            return Ok(m);
                        }
                    }
                } else if winfo.dtype == Dtype::I8 && sinfo.dtype == Dtype::F32 {
                    let k = winfo.shape[1];
                    let groups = sinfo.shape[1];
                    let gs = k / groups;
                    if k % 32 == 0 && gs % 32 == 0 {
                        let raw = index.read_par(&wkey).map_err(candle_core::Error::wrap)?;
                        let scales = index.read_par(&skey).map_err(candle_core::Error::wrap)?;
                        let q8 = pack_int8_groupwise_to_q8_0(&raw, &scales, n, k, gs)?;
                        let row_bytes = (k / 32) * 34;
                        let mut out = vec![0u8; 2 * half_n_pad * row_bytes];
                        out[..half_n * row_bytes].copy_from_slice(&q8[..half_n * row_bytes]);
                        out[half_n_pad * row_bytes..(half_n_pad + half_n) * row_bytes]
                            .copy_from_slice(&q8[half_n * row_bytes..]);
                        if let Some(m) = try_upload_quant(gpu, ggml_quants::GgmlType::Q8_0, out, 2 * half_n_pad, k, None) {
                            return Ok(m);
                        }
                    }
                }
            }
        }

        // General fallback (BF16 / F16 / F32 / ConvRot): pad in F32 then pack.
        let (vals, _, k) = if let Some(dq) = dequant_groupwise_to_f32(index, prefix)? {
            dq
        } else if comfy_quant::has_config(index, &wkey) {
            let t = comfy_quant::load(index, &wkey, &Device::Cpu, DType::F32)?
                .ok_or_else(|| err(format!("{wkey}: comfy_quant load failed")))?;
            let (rn, rk) = t.dims2()?;
            (t.flatten_all()?.to_vec1::<f32>()?, rn, rk)
        } else {
            let (v, sh) = read_f32(index, &wkey)?;
            (v, sh[0], sh[1])
        };
        let mut padded = vec![0.0f32; 2 * half_n_pad * k];
        padded[..half_n * k].copy_from_slice(&vals[..half_n * k]);
        padded[half_n_pad * k..(half_n_pad + half_n) * k].copy_from_slice(&vals[half_n * k..]);
        Self::from_f32_parts(gpu, &padded, None, 2 * half_n_pad, k, prefer_q8, false)
    }

    /// Load a linear weight `[n, k]` zero-padded along columns to `[n, k_pad]` (`k_pad >= k`,
    /// multiple of 256) so `matmul_rows` / `matmul_rows_ranged` execute on tensor cores.
    pub fn load_padded_k(
        index: &StIndex,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        prefix: &str,
        k_pad: usize,
        prefer_q8: bool,
    ) -> Result<Self> {
        let wkey = format!("{prefix}.weight");
        let skey = format!("{prefix}.weight_scale");
        let bkey = format!("{prefix}.bias");
        let winfo = index.info(&wkey).map_err(candle_core::Error::wrap)?;
        let n = winfo.shape[0];
        let k_orig = if winfo.dtype == Dtype::U8 && index.get(&skey).is_some_and(|s| s.dtype == Dtype::F16) {
            winfo.shape[1] * 2
        } else {
            winfo.shape[1]
        };
        if k_pad <= k_orig {
            return Self::load(index, gpu, prefix, prefer_q8, false);
        }

        let bias = if index.get(&bkey).is_some() {
            let (b, _) = read_f32(index, &bkey)?;
            let dv = gpu.vec(b.len());
            gpu.upload(&dv, &b);
            Some(dv)
        } else {
            None
        };

        if !comfy_quant::has_config(index, &wkey) && k_orig % 32 == 0 && k_pad % 32 == 0 {
            if let Some(sinfo) = index.get(&skey) {
                if winfo.dtype == Dtype::U8 && sinfo.dtype == Dtype::F16 {
                    let groups = sinfo.shape[1];
                    let gs = k_orig / groups;
                    if gs % 32 == 0 {
                        let packed = index.read_par(&wkey).map_err(candle_core::Error::wrap)?;
                        let scales = index.read_par(&skey).map_err(candle_core::Error::wrap)?;
                        let q4 = pack_int4_groupwise_to_q4_0(&packed, &scales, n, k_orig, gs)?;
                        let src_row = (k_orig / 32) * 18;
                        let pad_blocks = (k_pad - k_orig) / 32;
                        let dst_row = (k_pad / 32) * 18;
                        let mut zpad = vec![0u8; pad_blocks * 18];
                        for b in 0..pad_blocks {
                            zpad[b * 18 + 2..(b + 1) * 18].fill(0x88);
                        }
                        let mut out = Vec::with_capacity(n * dst_row);
                        for r in 0..n {
                            out.extend_from_slice(&q4[r * src_row..(r + 1) * src_row]);
                            out.extend_from_slice(&zpad);
                        }
                        if let Some(m) = try_upload_quant(gpu, ggml_quants::GgmlType::Q4_0, out, n, k_pad, bias.clone()) {
                            return Ok(m);
                        }
                    }
                } else if winfo.dtype == Dtype::I8 && sinfo.dtype == Dtype::F32 {
                    let groups = sinfo.shape[1];
                    let gs = k_orig / groups;
                    if gs % 32 == 0 {
                        let raw = index.read_par(&wkey).map_err(candle_core::Error::wrap)?;
                        let scales = index.read_par(&skey).map_err(candle_core::Error::wrap)?;
                        let q8 = pack_int8_groupwise_to_q8_0(&raw, &scales, n, k_orig, gs)?;
                        let src_row = (k_orig / 32) * 34;
                        let dst_row = (k_pad / 32) * 34;
                        let mut out = vec![0u8; n * dst_row];
                        for r in 0..n {
                            out[r * dst_row..r * dst_row + src_row]
                                .copy_from_slice(&q8[r * src_row..(r + 1) * src_row]);
                        }
                        if let Some(m) = try_upload_quant(gpu, ggml_quants::GgmlType::Q8_0, out, n, k_pad, bias.clone()) {
                            return Ok(m);
                        }
                    }
                }
            }
        }

        // General fallback (BF16 / F16 / F32 / ConvRot): zero-pad columns in F32 then pack.
        let (vals, _, k) = if let Some(dq) = dequant_groupwise_to_f32(index, prefix)? {
            dq
        } else if comfy_quant::has_config(index, &wkey) {
            let t = comfy_quant::load(index, &wkey, &Device::Cpu, DType::F32)?
                .ok_or_else(|| err(format!("{wkey}: comfy_quant load failed")))?;
            let (rn, rk) = t.dims2()?;
            (t.flatten_all()?.to_vec1::<f32>()?, rn, rk)
        } else {
            let (v, sh) = read_f32(index, &wkey)?;
            (v, sh[0], sh[1])
        };
        let mut padded = vec![0.0f32; n * k_pad];
        for r in 0..n {
            padded[r * k_pad..r * k_pad + k].copy_from_slice(&vals[r * k..(r + 1) * k]);
        }
        Self::from_f32_parts(gpu, &padded, bias, n, k_pad, prefer_q8, false)
    }

    /// Load a safetensors linear layer and quantize to compact GGML `Q4_0` (`0.56 B/weight`) when
    /// `prefer_q4 && k % 32 == 0`, falling back to `ViduMat::load(..., true, false)`.
    pub fn load_compact(
        index: &StIndex,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        prefix: &str,
        prefer_q4: bool,
    ) -> Result<Self> {
        if !prefer_q4 {
            return Self::load(index, gpu, prefix, true, false);
        }
        let wkey = format!("{prefix}.weight");
        let bkey = format!("{prefix}.bias");
        let bias = if index.get(&bkey).is_some() {
            let (bv, _) = read_f32(index, &bkey)?;
            let dv = gpu.vec(bv.len());
            gpu.upload(&dv, &bv);
            Some(dv)
        } else {
            None
        };
        let (vals, sh) = read_f32(index, &wkey)?;
        let &[n, k] = sh.as_slice() else {
            candle_core::bail!("{wkey}: expected 2D matrix, got {sh:?}");
        };
        if k % 32 == 0 && ggml_rs_wgpu::WgpuBackend::supports(ggml_quants::GgmlType::Q4_0) {
            let q4 = pack_f32_to_q4_0(&vals, n, k)?;
            if let Some(m) = try_upload_quant(gpu, ggml_quants::GgmlType::Q4_0, q4, n, k, bias.clone()) {
                return Ok(m);
            }
        }
        Self::from_f32_parts(gpu, &vals, bias, n, k, true, false)
    }

    /// Wrap an already-uploaded GGML quantized tensor with optional bias.
    pub fn from_quant_parts(
        dev: QuantizedTensor,
        bias: Option<DeviceVec>,
        n: usize,
        k: usize,
        quant_bytes: u64,
    ) -> Self {
        let approx = quant_bytes + bias.as_ref().map_or(0, |b| (b.len * 4) as u64);
        Self {
            storage: MatStorage::Quant(dev),
            bias,
            n,
            k,
            approx_bytes: approx,
        }
    }

    /// Construct from already-stacked F32 matrix `[n, k]` (e.g. fused QKV from split weights).
    pub fn from_f32_parts(
        gpu: &ggml_rs_wgpu::WgpuBackend,
        vals: &[f32],
        bias: Option<DeviceVec>,
        n: usize,
        k: usize,
        prefer_q8: bool,
        force_f32: bool,
    ) -> Result<Self> {
        if vals.len() != n * k {
            candle_core::bail!("ViduMat: expected {} floats for [{n}, {k}], got {}", n * k, vals.len());
        }
        let bias_bytes = bias.as_ref().map_or(0, |b| (b.len * 4) as u64);
        if !force_f32 {
            if prefer_q8 && k % 32 == 0 {
                let q8 = q8_0(vals);
                if let Some(m) = try_upload_quant(gpu, ggml_quants::GgmlType::Q8_0, q8, n, k, bias.clone()) {
                    return Ok(m);
                }
            }
            if k % 2 == 0 {
                if let Some(words) = f16_words_f32(vals) {
                    let v = gpu.vec(words.len());
                    gpu.upload(&v, &words);
                    return Ok(Self {
                        storage: MatStorage::F16(v),
                        bias,
                        n,
                        k,
                        approx_bytes: (words.len() * 4) as u64 + bias_bytes,
                    });
                }
            }
        }
        let v = gpu.vec(vals.len());
        gpu.upload(&v, vals);
        Ok(Self {
            storage: MatStorage::F32(v),
            bias,
            n,
            k,
            approx_bytes: (vals.len() * 4) as u64 + bias_bytes,
        })
    }

    /// Load a fused matrix by concatenating rows of `prefixes` (e.g. `q_proj` + `k_proj` + `v_proj`
    /// or `gate_proj` + `up_proj`).
    pub fn load_concat_rows(
        index: &StIndex,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        prefixes: &[&str],
        prefer_q8: bool,
        force_f32: bool,
    ) -> Result<Self> {
        if prefixes.len() == 1 {
            return Self::load(index, gpu, prefixes[0], prefer_q8, force_f32);
        }
        let mut all_q4: Option<(Vec<u8>, usize, usize)> = Some((Vec::new(), 0, 0));
        let mut all_q8: Option<(Vec<u8>, usize, usize)> = Some((Vec::new(), 0, 0));
        let mut any_bias = false;
        for &p in prefixes {
            if index.get(&format!("{p}.bias")).is_some() {
                any_bias = true;
            }
        }
        let mut bias_vec = Vec::new();
        // Fast path: all parts share W4A16 INT4 or W8A8 INT8 -> concatenate packed GGML blocks directly.
        if !force_f32 {
            for &p in prefixes {
                let wkey = format!("{p}.weight");
                let skey = format!("{p}.weight_scale");
                let winfo = index.info(&wkey).map_err(candle_core::Error::wrap)?;
                let sinfo = index.get(&skey);
                let is_comfy = comfy_quant::has_config(index, &wkey);
                if let (false, Some(si)) = (is_comfy, sinfo) {
                    if winfo.dtype == Dtype::U8 && si.dtype == Dtype::F16 {
                        all_q8 = None;
                        if let Some((buf, total_n, ref mut k_out)) = all_q4.as_mut() {
                            let &[n, half_k] = winfo.shape.as_slice() else {
                                all_q4 = None;
                                continue;
                            };
                            let k = half_k * 2;
                            let groups = si.shape[1];
                            let gs = k / groups;
                            if (*k_out == 0 || *k_out == k) && k % 32 == 0 && gs % 32 == 0 {
                                *k_out = k;
                                *total_n += n;
                                let packed = index.read_par(&wkey).map_err(candle_core::Error::wrap)?;
                                let scales = index.read_par(&skey).map_err(candle_core::Error::wrap)?;
                                buf.extend_from_slice(&pack_int4_groupwise_to_q4_0(&packed, &scales, n, k, gs)?);
                                if any_bias {
                                    append_bias(index, p, n, &mut bias_vec)?;
                                }
                                continue;
                            }
                        }
                    } else if winfo.dtype == Dtype::I8 && si.dtype == Dtype::F32 {
                        all_q4 = None;
                        if let Some((buf, total_n, ref mut k_out)) = all_q8.as_mut() {
                            let &[n, k] = winfo.shape.as_slice() else {
                                all_q8 = None;
                                continue;
                            };
                            let groups = si.shape[1];
                            let gs = k / groups;
                            if (*k_out == 0 || *k_out == k) && k % 32 == 0 && gs % 32 == 0 {
                                *k_out = k;
                                *total_n += n;
                                let raw = index.read_par(&wkey).map_err(candle_core::Error::wrap)?;
                                let scales = index.read_par(&skey).map_err(candle_core::Error::wrap)?;
                                buf.extend_from_slice(&pack_int8_groupwise_to_q8_0(&raw, &scales, n, k, gs)?);
                                if any_bias {
                                    append_bias(index, p, n, &mut bias_vec)?;
                                }
                                continue;
                            }
                        }
                    }
                }
                all_q4 = None;
                all_q8 = None;
                break;
            }
            let bias = if any_bias && !bias_vec.is_empty() {
                let dv = gpu.vec(bias_vec.len());
                gpu.upload(&dv, &bias_vec);
                Some(dv)
            } else {
                None
            };
            if let Some((buf, n, k)) = all_q4 {
                if n > 0 && k > 0 {
                    if let Some(m) = try_upload_quant(gpu, ggml_quants::GgmlType::Q4_0, buf, n, k, bias.clone()) {
                        return Ok(m);
                    }
                }
            }
            if let Some((buf, n, k)) = all_q8 {
                if n > 0 && k > 0 {
                    if let Some(m) = try_upload_quant(gpu, ggml_quants::GgmlType::Q8_0, buf, n, k, bias.clone()) {
                        return Ok(m);
                    }
                }
            }
        }

        // General fallback: dequant/read each sub-matrix in F32 and stack.
        let mut vals = Vec::new();
        let mut total_n = 0usize;
        let mut k_out = 0usize;
        bias_vec.clear();
        for &p in prefixes {
            let (part, n, k) = if let Some(dq) = dequant_groupwise_to_f32(index, p)? {
                dq
            } else if comfy_quant::has_config(index, &format!("{p}.weight")) {
                let t = comfy_quant::load(index, &format!("{p}.weight"), &Device::Cpu, DType::F32)?
                    .ok_or_else(|| err(format!("{p}.weight: comfy_quant load failed")))?;
                let (n, k) = t.dims2()?;
                (t.flatten_all()?.to_vec1::<f32>()?, n, k)
            } else {
                let (v, sh) = read_f32(index, &format!("{p}.weight"))?;
                let &[n, k] = sh.as_slice() else {
                    candle_core::bail!("{p}.weight: expected 2D shape, got {sh:?}");
                };
                (v, n, k)
            };
            if k_out == 0 {
                k_out = k;
            } else if k_out != k {
                candle_core::bail!("{p}.weight: k={k} mismatches {k_out}");
            }
            total_n += n;
            vals.extend_from_slice(&part);
            if any_bias {
                append_bias(index, p, n, &mut bias_vec)?;
            }
        }
        let bias = if any_bias {
            let dv = gpu.vec(bias_vec.len());
            gpu.upload(&dv, &bias_vec);
            Some(dv)
        } else {
            None
        };
        Self::from_f32_parts(gpu, &vals, bias, total_n, k_out, prefer_q8, force_f32)
    }

    /// Record `y[r] = W x[r] (+ bias)` for `rows` rows (`x`: `[rows, k]`, `y`: `[rows, n]`).
    pub fn forward(&self, rec: &mut dyn ChainRecorder, x: &DeviceVec, y: &DeviceVec, rows: usize, ranged: bool) {
        if rows == 0 {
            return;
        }
        match &self.storage {
            MatStorage::Quant(q) => {
                if ranged {
                    rec.matmul_rows_ranged(q, x, y, rows);
                } else {
                    rec.matmul_rows(q, x, y, rows);
                }
            }
            MatStorage::F16(v) => {
                if ranged {
                    rec.matmul_f16_rows_ranged(v, self.n, self.k, x, y, rows);
                } else {
                    rec.matmul_f16_rows(v, self.n, self.k, x, y, rows);
                }
            }
            MatStorage::F32(v) => {
                rec.matmul_f32_rows(v, self.n, self.k, x, y, rows);
            }
        }
        if let Some(b) = &self.bias {
            rec.add_bias_rows(y, b, rows, self.n);
        }
    }

    /// Whether this matrix can consume a pre-packed `X_F16_TILED` activation buffer directly via [`Self::forward_x16`].
    pub fn supports_x16(&self) -> bool {
        matches!(self.storage, MatStorage::Quant(_)) && self.k % 256 == 0
    }

    /// Record `y[r] = W x[r] (+ bias)` directly from a pre-packed `X_F16_TILED` activation buffer `x16`,
    /// skipping `chain-x-f16-tiled`. Returns `false` if unsupported (caller falls back to FP32 `forward`).
    pub fn forward_x16(&self, rec: &mut dyn ChainRecorder, x16: &DeviceVec, y: &DeviceVec, rows: usize) -> bool {
        if rows == 0 {
            return true;
        }
        let MatStorage::Quant(q) = &self.storage else {
            return false;
        };
        if !rec.matmul_rows_x16(q, x16, y, rows) {
            return false;
        }
        if let Some(b) = &self.bias {
            rec.add_bias_rows(y, b, rows, self.n);
        }
        true
    }

    /// Like [`Self::forward_x16`], but always accumulates tensor-core sums in `f32` (`matmul_rows_x16_f32`)
    /// so BF16-trained models whose partial dot products exceed `65,504` never overflow to `Inf`/`NaN`.
    pub fn forward_x16_f32(&self, rec: &mut dyn ChainRecorder, x16: &DeviceVec, y: &DeviceVec, rows: usize) -> bool {
        if rows == 0 {
            return true;
        }
        let MatStorage::Quant(q) = &self.storage else {
            return false;
        };
        if !rec.matmul_rows_x16_f32(q, x16, y, rows) {
            return false;
        }
        if let Some(b) = &self.bias {
            rec.add_bias_rows(y, b, rows, self.n);
        }
        true
    }

    /// Load a Vidu-S3 fused QKV projection (`[heads, 3, head_dim, k]` -> de-interleaved into
    /// `[3, heads, head_dim, k]` with output rows permuted by `row_order[new_row] = old_row`),
    /// OR split Q/K/V projections (`q_prefix`, `k_prefix`, `v_prefix`) stacked & permuted.
    /// Row permutation operates on raw row slices without dequantizing `Q4_0`/`Q8_0`!
    pub fn load_reordered(
        index: &StIndex,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        prefix: &str,
        row_order: &[usize],
        prefer_q8: bool,
        force_f32: bool,
    ) -> Result<Self> {
        let wkey = format!("{prefix}.weight");
        let skey = format!("{prefix}.weight_scale");
        let bkey = format!("{prefix}.bias");
        let winfo = index.info(&wkey).map_err(candle_core::Error::wrap)?;

        let bias = if index.get(&bkey).is_some() {
            let (b, _) = read_f32(index, &bkey)?;
            let pb: Vec<f32> = row_order.iter().map(|&old| b[old]).collect();
            let dv = gpu.vec(pb.len());
            gpu.upload(&dv, &pb);
            Some(dv)
        } else {
            None
        };

        let permute_bytes = |src: &[u8], row_bytes: usize| -> Vec<u8> {
            let mut out = vec![0u8; row_order.len() * row_bytes];
            for (new_r, &old_r) in row_order.iter().enumerate() {
                out[new_r * row_bytes..(new_r + 1) * row_bytes]
                    .copy_from_slice(&src[old_r * row_bytes..(old_r + 1) * row_bytes]);
            }
            out
        };

        if !force_f32 && !comfy_quant::has_config(index, &wkey) {
            if let Some(sinfo) = index.get(&skey) {
                if winfo.dtype == Dtype::U8 && sinfo.dtype == Dtype::F16 {
                    let &[n, half_k] = winfo.shape.as_slice() else {
                        candle_core::bail!("{wkey}: expected 2D U8 INT4 weight");
                    };
                    let k = half_k * 2;
                    let groups = sinfo.shape[1];
                    let gs = k / groups;
                    if n == row_order.len() && k % 32 == 0 && gs % 32 == 0 {
                        let packed = index.read_par(&wkey).map_err(candle_core::Error::wrap)?;
                        let scales = index.read_par(&skey).map_err(candle_core::Error::wrap)?;
                        let q4 = pack_int4_groupwise_to_q4_0(&packed, &scales, n, k, gs)?;
                        let pq4 = permute_bytes(&q4, (k / 32) * 18);
                        if let Some(m) = try_upload_quant(gpu, ggml_quants::GgmlType::Q4_0, pq4, n, k, bias.clone()) {
                            return Ok(m);
                        }
                    }
                } else if winfo.dtype == Dtype::I8 && sinfo.dtype == Dtype::F32 {
                    let &[n, k] = winfo.shape.as_slice() else {
                        candle_core::bail!("{wkey}: expected 2D I8 INT8 weight");
                    };
                    let groups = sinfo.shape[1];
                    let gs = k / groups;
                    if n == row_order.len() && k % 32 == 0 && gs % 32 == 0 {
                        let raw = index.read_par(&wkey).map_err(candle_core::Error::wrap)?;
                        let scales = index.read_par(&skey).map_err(candle_core::Error::wrap)?;
                        let q8 = pack_int8_groupwise_to_q8_0(&raw, &scales, n, k, gs)?;
                        let pq8 = permute_bytes(&q8, (k / 32) * 34);
                        if let Some(m) = try_upload_quant(gpu, ggml_quants::GgmlType::Q8_0, pq8, n, k, bias.clone()) {
                            return Ok(m);
                        }
                    }
                }
            }
            if winfo.dtype == Dtype::BF16 {
                let &[n, k] = winfo.shape.as_slice() else {
                    candle_core::bail!("{wkey}: expected 2D BF16 weight");
                };
                if n == row_order.len() {
                    let raw = index.read_par(&wkey).map_err(candle_core::Error::wrap)?;
                    let praw = permute_bytes(&raw, k * 2);
                    if prefer_q8 && k % 32 == 0 {
                        let q8 = q8_0_bf16(&praw);
                        if let Some(m) = try_upload_quant(gpu, ggml_quants::GgmlType::Q8_0, q8, n, k, bias.clone()) {
                            return Ok(m);
                        }
                    }
                    if k % 2 == 0 {
                        if let Some(words) = f16_words(&praw) {
                            let v = gpu.vec(words.len());
                            gpu.upload(&v, &words);
                            let bias_bytes = bias.as_ref().map_or(0, |b| (b.len * 4) as u64);
                            return Ok(Self {
                                storage: MatStorage::F16(v),
                                bias,
                                n,
                                k,
                                approx_bytes: (words.len() * 4) as u64 + bias_bytes,
                            });
                        }
                    }
                }
            }
        }

        // General fallback (ConvRot / F32 / F16): decode to F32, permute rows, upload.
        let (vals, n, k) = if let Some(dq) = dequant_groupwise_to_f32(index, prefix)? {
            dq
        } else if comfy_quant::has_config(index, &wkey) {
            let t = comfy_quant::load(index, &wkey, &Device::Cpu, DType::F32)?
                .ok_or_else(|| err(format!("{wkey}: comfy_quant load failed")))?;
            let (n, k) = t.dims2()?;
            (t.flatten_all()?.to_vec1::<f32>()?, n, k)
        } else {
            let (v, sh) = read_f32(index, &wkey)?;
            let &[n, k] = sh.as_slice() else {
                candle_core::bail!("{wkey}: expected 2D shape");
            };
            (v, n, k)
        };
        if n != row_order.len() {
            candle_core::bail!("{wkey}: rows {n} != row_order len {}", row_order.len());
        }
        let mut pvals = vec![0.0f32; n * k];
        for (new_r, &old_r) in row_order.iter().enumerate() {
            pvals[new_r * k..(new_r + 1) * k].copy_from_slice(&vals[old_r * k..(old_r + 1) * k]);
        }
        Self::from_f32_parts(gpu, &pvals, bias, n, k, prefer_q8, force_f32)
    }
}

#[cfg(feature = "webgpu")]
fn append_bias(index: &StIndex, prefix: &str, n: usize, dst: &mut Vec<f32>) -> Result<()> {
    let bkey = format!("{prefix}.bias");
    if index.get(&bkey).is_some() {
        let (b, _) = read_f32(index, &bkey)?;
        if b.len() != n {
            candle_core::bail!("{bkey}: bias len {} != {n}", b.len());
        }
        dst.extend_from_slice(&b);
    } else {
        dst.resize(dst.len() + n, 0.0);
    }
    Ok(())
}

#[cfg(feature = "webgpu")]
fn try_upload_quant(
    gpu: &ggml_rs_wgpu::WgpuBackend,
    g: ggml_quants::GgmlType,
    bytes: Vec<u8>,
    n: usize,
    k: usize,
    bias: Option<DeviceVec>,
) -> Option<ViduMat> {
    if !ggml_rs_wgpu::WgpuBackend::supports(g) {
        return None;
    }
    let approx = bytes.len() as u64;
    let qt = QuantizedTensor::from_bytes_cpu(bytes, vec![n, k], g);
    let dev = gpu.to_device_quant(qt);
    if !gpu.holds(&dev) {
        return None;
    }
    let bias_bytes = bias.as_ref().map_or(0, |b| (b.len * 4) as u64);
    Some(ViduMat {
        storage: MatStorage::Quant(dev),
        bias,
        n,
        k,
        approx_bytes: approx + bias_bytes,
    })
}

/// Exact-length GPU `DeviceVec` recycling pool.
///
/// `WgpuBackend::vec()` allocates a fresh `wgpu::Buffer` via `create_buffer` on every call; at
/// 24 fps streaming (~350 temp buffers / 0.5 s chunk), recycling buffers **after** `gpu.settle()`
/// or `rec.finish()` eliminates Vulkan/WDDM allocation churn and memory fragmentation completely.
/// `Arc::strong_count(&v.inner) == 1` guarantees any buffer still referenced by a rolling KV or
/// causal conv cache is never recycled prematurely.
#[cfg(feature = "webgpu")]
#[derive(Default)]
pub(crate) struct VecPool {
    free: std::collections::HashMap<usize, Vec<DeviceVec>>,
}

#[cfg(feature = "webgpu")]
impl VecPool {
    pub fn take(&mut self, gpu: &ggml_rs_wgpu::WgpuBackend, len: usize) -> DeviceVec {
        let key = len.max(1);
        if let Some(v) = self.free.get_mut(&key).and_then(Vec::pop) {
            return v;
        }
        gpu.vec(len)
    }

    pub fn recycle(&mut self, v: DeviceVec) {
        if std::sync::Arc::strong_count(&v.inner) == 1 {
            self.free.entry(v.len.max(1)).or_default().push(v);
        }
    }

    pub fn recycle_all(&mut self, vs: impl IntoIterator<Item = DeviceVec>) {
        for v in vs {
            self.recycle(v);
        }
    }

    pub fn clear(&mut self) {
        self.free.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int4_g128_packs_bit_exact_into_q4_0() {
        let n = 2usize;
        let k = 128usize;
        let mut packed = vec![0u8; n * (k / 2)];
        let mut expected = vec![0.0f32; n * k];
        let scales = [half::f16::from_f32(0.125), half::f16::from_f32(0.5)];
        let mut scale_bytes = Vec::new();
        for &s in &scales {
            scale_bytes.extend_from_slice(&s.to_le_bytes());
        }
        for r in 0..n {
            for c in 0..k {
                // Cycle through all signed 4-bit values [-8, +7].
                let v = (((r * 13 + c) % 16) as i8) - 8;
                let nib = (v & 0x0F) as u8;
                let idx = r * (k / 2) + c / 2;
                if c % 2 == 0 {
                    packed[idx] |= nib;
                } else {
                    packed[idx] |= nib << 4;
                }
                expected[r * k + c] = v as f32 * scales[r].to_f32();
            }
        }
        let q4 = pack_int4_groupwise_to_q4_0(&packed, &scale_bytes, n, k, 128).unwrap();
        let mut deq = vec![0.0f32; n * k];
        #[cfg(feature = "webgpu")]
        {
            ggml_quants::dequantize(ggml_quants::GgmlType::Q4_0, &q4, &mut deq).unwrap();
            for (i, (&got, &want)) in deq.iter().zip(&expected).enumerate() {
                assert!((got - want).abs() < 1e-6, "idx {i}: got {got} != want {want}");
            }
        }
    }

    #[test]
    fn int8_g64_packs_into_q8_0() {
        let n = 2usize;
        let k = 128usize;
        let mut raw = vec![0u8; n * k];
        let scales = [0.0625f32, 0.125, 0.25, 0.5];
        let mut sbytes = Vec::new();
        for &s in &scales {
            sbytes.extend_from_slice(&s.to_le_bytes());
        }
        let mut expected = vec![0.0f32; n * k];
        for r in 0..n {
            for c in 0..k {
                let v = (((r * 31 + c * 3) % 255) as i32 - 127) as i8;
                raw[r * k + c] = v as u8;
                expected[r * k + c] = v as f32 * scales[r * 2 + c / 64];
            }
        }
        let q8 = pack_int8_groupwise_to_q8_0(&raw, &sbytes, n, k, 64).unwrap();
        #[cfg(feature = "webgpu")]
        {
            let mut deq = vec![0.0f32; n * k];
            ggml_quants::dequantize(ggml_quants::GgmlType::Q8_0, &q8, &mut deq).unwrap();
            for (i, (&got, &want)) in deq.iter().zip(&expected).enumerate() {
                assert!((got - want).abs() < 1e-4, "idx {i}: got {got} != want {want}");
            }
        }
    }

    #[test]
    fn f32_packs_cleanly_into_q4_0() {
        let (n, k) = (4usize, 64usize);
        let vals: Vec<f32> = (0..n * k).map(|i| ((i as f32 * 0.37).sin()) * 1.5).collect();
        let q4 = pack_f32_to_q4_0(&vals, n, k).unwrap();
        assert_eq!(q4.len(), n * (k / 32) * 18);
        #[cfg(feature = "webgpu")]
        {
            let mut deq = vec![0.0f32; n * k];
            ggml_quants::dequantize(ggml_quants::GgmlType::Q4_0, &q4, &mut deq).unwrap();
            let mse: f32 = vals.iter().zip(&deq).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / (vals.len() as f32);
            assert!(mse < 0.02, "Q4_0 MSE too high: {mse}");
        }
    }
}
