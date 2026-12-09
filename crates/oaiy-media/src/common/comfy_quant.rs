//! Direct Comfy Kitchen ConvRot checkpoint decoding, in memory only.
//! Storage semantics follow comfy_kitchen/backends/eager/w4a8_int8.py and
//! tensor/int8_utils.py (Comfy-Org/comfy-kitchen). Compute uses dense BF16;
//! this is compatibility loading, not a fused W4A8 activation kernel.
use candle_core::{DType, Device, Result, Tensor};
use oaiy_engine::safetensors::{Dtype, StIndex};
use oaiy_engine::json::Json;

/// Look up a layer's Comfy Kitchen quantization config from either the legacy per-tensor
/// `{prefix}.comfy_quant` sidecar tensor or the safetensors header `__metadata__["_quantization_metadata"]`
/// (`format_version: "1.0"`, `layers[prefix]`).
fn layer_config(s: &StIndex, prefix: &str) -> Result<Option<Json>> {
    let sidecar = format!("{prefix}.comfy_quant");
    if s.get(&sidecar).is_some() {
        let cfg = Json::parse(&s.read(&sidecar).map_err(candle_core::Error::wrap)?)
            .map_err(candle_core::Error::wrap)?;
        return Ok(Some(cfg));
    }
    let Some(raw) = s.metadata("_quantization_metadata") else {
        return Ok(None);
    };
    let meta = Json::parse(raw.as_bytes()).map_err(candle_core::Error::wrap)?;
    Ok(meta.get("layers").and_then(|l| l.get(prefix)).cloned())
}

/// Whether `name` (`*.weight`) carries a Comfy Kitchen quantization note (per-tensor sidecar or
/// header `_quantization_metadata`).
pub fn has_config(s: &StIndex, name: &str) -> bool {
    let Some(prefix) = name.strip_suffix(".weight") else {
        return false;
    };
    if s.get(&format!("{prefix}.comfy_quant")).is_some() {
        return true;
    }
    s.metadata("_quantization_metadata")
        .and_then(|raw| Json::parse(raw.as_bytes()).ok())
        .and_then(|meta| meta.get("layers").and_then(|l| l.get(prefix)).map(|_| ()))
        .is_some()
}

/// `name`'s shape as [`load`] gives it, where its storage's is not: a W4A8 matrix's columns twice its bytes'.
pub fn logical_shape(s: &StIndex, name: &str) -> Option<Vec<usize>> {
    let prefix = name.strip_suffix(".weight")?;
    let config = layer_config(s, prefix).ok()??;
    let info = s.info(name).ok()?;
    match (config.get("format").and_then(Json::as_str), info.shape.as_slice()) {
        (Some("asym_w4a8_int8"), &[rows, cols]) => Some(vec![rows, cols * 2]),
        _ => None,
    }
}

pub fn load(s: &StIndex, name: &str, dev: &Device, dtype: DType) -> Result<Option<Tensor>> {
    let Some(prefix) = name.strip_suffix(".weight") else {
        return Ok(None);
    };
    let Some(config) = layer_config(s, prefix)? else {
        return Ok(None);
    };
    let format = config.get("format").and_then(Json::as_str).unwrap_or("");
    // (a Comfy fp8 weight is an ordinary scaled fp8 one: read as any is)
    if format == "float8_e4m3fn" {
        return Ok(None);
    }
    let info = s.info(name).map_err(candle_core::Error::wrap)?;
    if info.dtype != Dtype::I8 || info.shape.len() != 2 {
        candle_core::bail!("{name}: ConvRot expects a matrix of I8 storage");
    }
    let (rows, packed_cols) = (info.shape[0], info.shape[1]);
    let mut cols = packed_cols;
    let bytes = s.read(name).map_err(candle_core::Error::wrap)?;
    let mut data = match format {
        "int8_tensorwise" => {
            let scale = s
                .read_f32(&format!("{prefix}.weight_scale"))
                .map_err(candle_core::Error::wrap)?;
            if scale.len() != 1 && scale.len() != rows {
                candle_core::bail!("{name}: expected scalar or per-row INT8 scale");
            }
            let mut data = vec![0.; bytes.len()];
            parallel_rows(&mut data, cols, |start, chunk| {
                for (r, row) in chunk.chunks_mut(cols).enumerate() {
                    let row_id = start + r;
                    let scale = scale[if scale.len() == 1 { 0 } else { row_id }];
                    for (out, &b) in row
                        .iter_mut()
                        .zip(&bytes[row_id * cols..(row_id + 1) * cols])
                    {
                        *out = b as i8 as f32 * scale;
                    }
                }
            });
            data
        }
        "asym_w4a8_int8" => {
            let W4a8Scales { rel, channel, book } = w4a8_scales(s, name, prefix, &config, rows, packed_cols)?;
            cols *= 2;
            let mut data = vec![0.; bytes.len() * 2];
            parallel_rows(&mut data, cols, |start, chunk| {
                for (r, row) in chunk.chunks_mut(cols).enumerate() {
                    let row_id = start + r;
                    let channel = channel[row_id];
                    for (g, group) in row.chunks_mut(16).enumerate() {
                        let scale = oaiy_engine::formats::fp8_e4m3_to_f32(rel[row_id * (cols / 16) + g]);
                        let packed = &bytes
                            [row_id * packed_cols + g * 8..row_id * packed_cols + (g + 1) * 8];
                        for (out, &b) in group.chunks_mut(2).zip(packed) {
                            // Low nibble is the even column; round to the INT8
                            // grid before channel scaling and inverse rotation.
                            out[0] = (book[(b & 15) as usize] * scale)
                                .round_ties_even()
                                .clamp(-127., 127.)
                                * channel;
                            out[1] = (book[(b >> 4) as usize] * scale)
                                .round_ties_even()
                                .clamp(-127., 127.)
                                * channel;
                        }
                    }
                }
            });
            data
        }
        _ => candle_core::bail!("{name}: unsupported comfy_quant format {format}"),
    };
    if rows == 0 || cols == 0 || data.iter().any(|v| !v.is_finite()) {
        candle_core::bail!("{name}: empty or nonfinite quantized tensor");
    }
    let rotation = convrot(&config, name, cols)?;
    if rotation != 0 {
        let gs = rotation;
        if dev.is_cpu() {
            // On the CPU the rotation's fast transform (log4 of the group's passes of four, where the matmul was
            // the group's multiply-adds a value: a W4A8 Qwen3-VL 8B 23 s to load for WebGPU's text encoder where
            // BF16's 7), each row's groups in turn on every core; W4A8's grid rounded to the compute dtype first, as
            // below.
            let w4a8 = format == "asym_w4a8_int8";
            let round = |v: f32| match dtype {
                DType::BF16 => half::bf16::from_f32(v).to_f32(),
                DType::F16 => half::f16::from_f32(v).to_f32(),
                _ => v,
            };
            parallel_rows(&mut data, cols, |_, chunk| {
                for group in chunk.chunks_mut(gs) {
                    if w4a8 {
                        group.iter_mut().for_each(|v| *v = round(*v));
                    }
                    rotate(group);
                }
            });
            return Ok(Some(Tensor::from_vec(data, (rows, cols), dev)?.to_dtype(dtype)?));
        }
        // GPU matmul amortizes inverse rotation across all rows. W4A8 rounds
        // the channel-scaled grid to compute dtype before rotating, like upstream.
        let t = Tensor::from_vec(std::mem::take(&mut data), (rows * cols / gs, gs), dev)?;
        let t = if format == "asym_w4a8_int8" {
            t.to_dtype(dtype)?.to_dtype(DType::F32)?
        } else {
            t
        };
        let h = Tensor::from_vec(hadamard(gs), (gs, gs), dev)?;
        return Ok(Some(t.matmul(&h)?.reshape((rows, cols))?.to_dtype(dtype)?));
    }
    Ok(Some(
        Tensor::from_vec(data, (rows, cols), dev)?.to_dtype(dtype)?,
    ))
}

/// A W4A8 matrix's FP8 group scales (16 columns a scale), its rows' scales and its codebook.
struct W4a8Scales {
    rel: Vec<u8>,
    channel: Vec<f32>,
    book: Vec<f32>,
}

/// `name`'s W4A8 scales, checked against its `rows` and packed columns (two codes a byte).
fn w4a8_scales(s: &StIndex, name: &str, prefix: &str, config: &Json, rows: usize, packed_cols: usize) -> Result<W4a8Scales> {
    let group = config.get("group_size").and_then(Json::as_i64).unwrap_or(0);
    if group != 16 {
        candle_core::bail!("{name}: supported W4A8 group_size is 16");
    }
    let cols = packed_cols
        .checked_mul(2)
        .ok_or_else(|| candle_core::Error::Msg("W4A8 shape overflow".into()))?;
    let rel_name = format!("{prefix}.weight_s_rel");
    let rel_info = s.info(&rel_name).map_err(candle_core::Error::wrap)?;
    if cols % 16 != 0
        || rel_info.shape != [rows, cols / 16]
        || !matches!(rel_info.dtype, Dtype::F8E4M3 | Dtype::U8)
    {
        candle_core::bail!("{name}: invalid W4A8 FP8 group scales");
    }
    if s.get(&format!("{prefix}.weight_correction")).is_some() {
        candle_core::bail!("{name}: asymmetric W4A8 correction is not supported");
    }
    let rel = s.read(&rel_name).map_err(candle_core::Error::wrap)?;
    let channel = s
        .read_f32(&format!("{prefix}.weight_s_channel"))
        .map_err(candle_core::Error::wrap)?;
    let book_name = format!("{prefix}.weight_codebook");
    let book = if s.get(&book_name).is_some() {
        s.read_f32(&book_name).map_err(candle_core::Error::wrap)?
    } else {
        (0..16).map(|n| (n - 8) as f32).collect()
    };
    if channel.len() != rows || book.len() != 16 {
        candle_core::bail!("{name}: invalid W4A8 codebook/channel scale");
    }
    Ok(W4a8Scales { rel, channel, book })
}

/// The ConvRot group size a note gives (0: not rotated), checked against the matrix's `cols`.
fn convrot(config: &Json, name: &str, cols: usize) -> Result<usize> {
    let rotation = match config.get("convrot") {
        Some(Json::Bool(true)) => config
            .get("convrot_groupsize")
            .and_then(Json::as_i64)
            .filter(|&n| n >= 4)
            .ok_or_else(|| {
                candle_core::Error::Msg(format!("{name}: missing or invalid ConvRot group size"))
            })?,
        Some(Json::Bool(false)) => 0,
        None => match config.get("convrot_groupsize") {
            None | Some(Json::Null) => 0,
            Some(v) => v
                .as_i64()
                .filter(|&n| n == 0 || n >= 4)
                .ok_or_else(|| {
                    candle_core::Error::Msg(format!("{name}: missing or invalid ConvRot group size"))
                })?,
        },
        _ => candle_core::bail!("{name}: invalid convrot flag"),
    };
    if rotation != 0
        && (rotation < 4
            || rotation > 4096
            || !(rotation as usize).is_power_of_two()
            || (rotation as usize).trailing_zeros() % 2 != 0
            || cols % rotation as usize != 0)
    {
        candle_core::bail!("{name}: invalid ConvRot group size {rotation}");
    }
    Ok(rotation as usize)
}

/// A W4A8 matrix as stored, for a GPU to decode itself (WebGPU's text encoder: [`load`]'s decode on the CPU some 8 s
/// of a Qwen3-VL 8B's load): its codes (`[rows, cols / 2]` bytes, the even column the low nibble), FP8 group scales
/// (`[rows, cols / 16]`), rows' scales and codebook, and the ConvRot group size (0: not rotated).
pub struct W4a8 {
    pub codes: Vec<u8>,
    pub rel: Vec<u8>,
    pub channel: Vec<f32>,
    pub book: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
    pub rotation: usize,
}

/// `name` as a [`W4a8`], where it is ComfyUI's W4A8 (None for anything else).
pub fn w4a8(s: &StIndex, name: &str) -> Result<Option<W4a8>> {
    let Some(prefix) = name.strip_suffix(".weight") else { return Ok(None) };
    let Some(config) = layer_config(s, prefix)? else {
        return Ok(None);
    };
    if config.get("format").and_then(Json::as_str) != Some("asym_w4a8_int8") {
        return Ok(None);
    }
    let info = s.info(name).map_err(candle_core::Error::wrap)?;
    let &[rows, packed_cols] = info.shape.as_slice() else { candle_core::bail!("{name}: W4A8 expects a matrix") };
    if info.dtype != Dtype::I8 {
        candle_core::bail!("{name}: W4A8 expects I8 storage");
    }
    let W4a8Scales { rel, channel, book } = w4a8_scales(s, name, prefix, &config, rows, packed_cols)?;
    let rotation = convrot(&config, name, packed_cols * 2)?;
    let codes = s.read_par(name).map_err(candle_core::Error::wrap)?;
    Ok(Some(W4a8 { codes, rel, channel, book, rows, cols: packed_cols * 2, rotation }))
}

/// A Comfy Kitchen `int8_tensorwise` matrix as stored, for streaming multi-core decode directly into
/// `Q8_0` blocks or packed `F16` words without allocating full-matrix `Vec<f32>` intermediates.
pub struct Int8Tensorwise {
    pub codes: Vec<u8>,
    /// Either length `1` (scalar per-tensor scale) or length `rows` (per-row scale), all finite.
    pub scale: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
    /// ConvRot Hadamard group size (`0` when unrotated; otherwise a power of 4 dividing `cols`).
    pub rotation: usize,
}

impl Int8Tensorwise {
    /// Decode a contiguous slice `codes` starting at flat element offset `at` into `x` (applying
    /// scalar/per-row scale and optional ConvRot inverse Hadamard rotation in place).
    /// `codes.len()` must equal `x.len()` and be a multiple of `self.rotation` when rotated.
    pub fn fill_group(&self, at: usize, codes: &[u8], x: &mut [f32]) {
        if self.scale.len() == 1 {
            let s = self.scale[0];
            for (dst, &b) in x.iter_mut().zip(codes) {
                *dst = b as i8 as f32 * s;
            }
        } else if (at % self.cols) + codes.len() <= self.cols {
            let s = self.scale[at / self.cols];
            for (dst, &b) in x.iter_mut().zip(codes) {
                *dst = b as i8 as f32 * s;
            }
        } else {
            for (j, (dst, &b)) in x.iter_mut().zip(codes).enumerate() {
                *dst = b as i8 as f32 * self.scale[(at + j) / self.cols];
            }
        }
        if self.rotation != 0 {
            x.chunks_exact_mut(self.rotation).for_each(rotate);
        }
    }
}

/// `name` as an [`Int8Tensorwise`], where it is ComfyUI's `int8_tensorwise` (None for anything else).
pub fn int8_tensorwise(s: &StIndex, name: &str) -> Result<Option<Int8Tensorwise>> {
    let Some(prefix) = name.strip_suffix(".weight") else { return Ok(None) };
    let Some(config) = layer_config(s, prefix)? else {
        return Ok(None);
    };
    if config.get("format").and_then(Json::as_str) != Some("int8_tensorwise") {
        return Ok(None);
    }
    let info = s.info(name).map_err(candle_core::Error::wrap)?;
    let &[rows, cols] = info.shape.as_slice() else {
        candle_core::bail!("{name}: INT8 ConvRot expects a matrix");
    };
    if info.dtype != Dtype::I8 {
        candle_core::bail!("{name}: INT8 ConvRot expects I8 storage");
    }
    if rows == 0 || cols == 0 {
        candle_core::bail!("{name}: empty quantized tensor");
    }
    let scale = s
        .read_f32(&format!("{prefix}.weight_scale"))
        .map_err(candle_core::Error::wrap)?;
    if (scale.len() != 1 && scale.len() != rows) || scale.iter().any(|v| !v.is_finite()) {
        candle_core::bail!("{name}: expected finite scalar or per-row INT8 scale");
    }
    let rotation = convrot(&config, name, cols)?;
    let codes = s.read_par(name).map_err(candle_core::Error::wrap)?;
    let expect = rows
        .checked_mul(cols)
        .ok_or_else(|| candle_core::Error::Msg(format!("{name}: INT8 shape overflow")))?;
    if codes.len() != expect {
        candle_core::bail!("{name}: truncated INT8 payload ({} != {expect})", codes.len());
    }
    Ok(Some(Int8Tensorwise { codes, scale, rows, cols, rotation }))
}

/// Read and dequantize only the selected `ids` rows of a Comfy Kitchen quantized matrix (such as
/// an INT8/W4A8 `embed_tokens.weight` table), seeking only those rows from disk. Returns `None`
/// when `name` has no `int8_tensorwise` / `asym_w4a8_int8` quantization config.
pub fn read_rows(s: &StIndex, name: &str, ids: &[u32]) -> Result<Option<Vec<f32>>> {
    use std::io::{Read, Seek, SeekFrom};
    let Some(prefix) = name.strip_suffix(".weight") else { return Ok(None) };
    let Some(config) = layer_config(s, prefix)? else { return Ok(None) };
    let format = config.get("format").and_then(Json::as_str).unwrap_or("");
    if !matches!(format, "int8_tensorwise" | "asym_w4a8_int8") {
        return Ok(None);
    }
    let info = s.info(name).map_err(candle_core::Error::wrap)?;
    if info.dtype != Dtype::I8 || info.shape.len() != 2 {
        candle_core::bail!("{name}: ConvRot expects a matrix of I8 storage");
    }
    let (rows, packed_cols) = (info.shape[0], info.shape[1]);
    if let Some(&bad) = ids.iter().find(|&&i| i as usize >= rows) {
        candle_core::bail!("{name}: row {bad} of {rows}");
    }
    let mut file = std::fs::File::open(s.shard_path(info.shard))?;
    let mut raw_row = vec![0u8; packed_cols];
    match format {
        "int8_tensorwise" => {
            let cols = packed_cols;
            let scale = s
                .read_f32(&format!("{prefix}.weight_scale"))
                .map_err(candle_core::Error::wrap)?;
            if (scale.len() != 1 && scale.len() != rows) || scale.iter().any(|v| !v.is_finite()) {
                candle_core::bail!("{name}: expected finite scalar or per-row INT8 scale");
            }
            let rotation = convrot(&config, name, cols)?;
            let mut out = vec![0.0f32; ids.len() * cols];
            for (dst, &id) in out.chunks_exact_mut(cols).zip(ids) {
                let off = info
                    .start
                    .checked_add((id as u64) * (cols as u64))
                    .ok_or_else(|| candle_core::Error::Msg(format!("{name}: row offset overflow")))?;
                file.seek(SeekFrom::Start(off))?;
                file.read_exact(&mut raw_row)?;
                let sc = scale[if scale.len() == 1 { 0 } else { id as usize }];
                for (d, &b) in dst.iter_mut().zip(&raw_row) {
                    *d = b as i8 as f32 * sc;
                }
                if rotation != 0 {
                    dst.chunks_exact_mut(rotation).for_each(rotate);
                }
            }
            Ok(Some(out))
        }
        "asym_w4a8_int8" => {
            let W4a8Scales { rel, channel, book } =
                w4a8_scales(s, name, prefix, &config, rows, packed_cols)?;
            let cols = packed_cols * 2;
            let rotation = convrot(&config, name, cols)?;
            let mut out = vec![0.0f32; ids.len() * cols];
            for (dst, &id) in out.chunks_exact_mut(cols).zip(ids) {
                let row_id = id as usize;
                let off = info
                    .start
                    .checked_add((row_id as u64) * (packed_cols as u64))
                    .ok_or_else(|| candle_core::Error::Msg(format!("{name}: row offset overflow")))?;
                file.seek(SeekFrom::Start(off))?;
                file.read_exact(&mut raw_row)?;
                let ch = channel[row_id];
                for (g, group) in dst.chunks_exact_mut(16).enumerate() {
                    let sc = oaiy_engine::formats::fp8_e4m3_to_f32(rel[row_id * (cols / 16) + g]);
                    let packed = &raw_row[g * 8..(g + 1) * 8];
                    for (pair, &b) in group.chunks_exact_mut(2).zip(packed) {
                        pair[0] = (book[(b & 15) as usize] * sc).round_ties_even().clamp(-127.0, 127.0) * ch;
                        pair[1] = (book[(b >> 4) as usize] * sc).round_ties_even().clamp(-127.0, 127.0) * ch;
                    }
                }
                if rotation != 0 {
                    for group in dst.chunks_exact_mut(rotation) {
                        group.iter_mut().for_each(|v| *v = half::bf16::from_f32(*v).to_f32());
                        rotate(group);
                    }
                }
            }
            Ok(Some(out))
        }
        _ => Ok(None),
    }
}

/// The ConvRot group size of a Comfy `int8_tensorwise` weight, when its note
/// says it was rotated (the stored rows are then Hadamard-rotated in groups).
/// None for weights without a note, or not rotated, and for Comfy's fp8 ones
/// (`float8_e4m3fn`: an fp8 matrix and its `weight_scale`, as any scaled fp8
/// checkpoint stores them, the note saying only so: LTX 2.3's mixed releases).
pub fn rotation(s: &StIndex, name: &str) -> Result<Option<usize>> {
    let Some(prefix) = name.strip_suffix(".weight") else { return Ok(None) };
    let Some(config) = layer_config(s, prefix)? else {
        return Ok(None);
    };
    let rotated = match config.get("convrot") {
        Some(Json::Bool(b)) => *b,
        None => config.get("convrot_groupsize").and_then(Json::as_i64).is_some_and(|n| n != 0),
        _ => candle_core::bail!("{name}: invalid convrot flag"),
    };
    match config.get("format").and_then(Json::as_str) {
        Some("int8_tensorwise") => {}
        Some("float8_e4m3fn") if !rotated => return Ok(None),
        other => candle_core::bail!("{name}: unsupported comfy_quant format {other:?}"),
    }
    if !rotated {
        return Ok(None);
    }
    let gs = config.get("convrot_groupsize").and_then(Json::as_i64).unwrap_or(0);
    let valid = gs >= 4 && gs <= 4096 && (gs as usize).is_power_of_two() && (gs as usize).trailing_zeros() % 2 == 0;
    if !valid {
        candle_core::bail!("{name}: invalid ConvRot group size {gs}");
    }
    Ok(Some(gs as usize))
}

/// Undo ConvRot on a decoded `[rows, cols]` weight: each group of `gs` columns
/// times the (symmetric, orthonormal) Hadamard matrix, in F32.
pub fn unrotate(t: &Tensor, gs: usize) -> Result<Tensor> {
    let (rows, cols) = t.dims2()?;
    if cols % gs != 0 {
        candle_core::bail!("ConvRot group size {gs} does not divide {cols} columns");
    }
    let h = Tensor::from_vec(hadamard(gs), (gs, gs), t.device())?;
    t.to_dtype(DType::F32)?.reshape((rows * cols / gs, gs))?.matmul(&h)?.reshape((rows, cols))
}

fn parallel_rows(data: &mut [f32], cols: usize, decode: impl Fn(usize, &mut [f32]) + Sync) {
    if cols == 0 || data.is_empty() {
        return;
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    let rows_per_chunk = (data.len() / cols).div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (i, chunk) in data.chunks_mut(rows_per_chunk * cols).enumerate() {
            let decode = &decode;
            scope.spawn(move || decode(i * rows_per_chunk, chunk));
        }
    });
}

/// `group` (a power of four long) times [`hadamard`]'s matrix of its size, in place: the matrix is the 4x4 one's
/// Kronecker power (an entry the product of the 4x4's at its indices' base-4 digits), so a pass of fours a digit.
pub(crate) fn rotate(group: &mut [f32]) {
    let n = group.len();
    let mut h = 1;
    while h < n {
        for i in (0..n).step_by(4 * h) {
            for j in i..i + h {
                let (a, b, c, d) = (group[j], group[j + h], group[j + 2 * h], group[j + 3 * h]);
                // the 4x4's columns: y[c] = sum over r of x[r] H[r][c]
                group[j] = a + b + c - d;
                group[j + h] = a + b - c + d;
                group[j + 2 * h] = a - b + c + d;
                group[j + 3 * h] = -a + b + c + d;
            }
        }
        h *= 4;
    }
    let scale = 1. / (n as f32).sqrt();
    group.iter_mut().for_each(|v| *v *= scale);
}

fn hadamard(size: usize) -> Vec<f32> {
    const H: [[f32; 4]; 4] = [
        [1., 1., 1., -1.],
        [1., 1., -1., 1.],
        [1., -1., 1., 1.],
        [-1., 1., 1., 1.],
    ];
    let mut out = vec![0.; size * size];
    for r in 0..size {
        for c in 0..size {
            let (mut a, mut b, mut value) = (r, c, 1. / (size as f32).sqrt());
            while a != 0 || b != 0 {
                value *= H[a % 4][b % 4];
                a /= 4;
                b /= 4;
            }
            out[r * size + c] = value;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where a W4A8 layer's load goes (`--ignored --nocapture`; OAIY_W4A8 a ComfyUI W4A8 Qwen3-VL 8B).
    #[test]
    #[ignore = "a measurement on a W4A8 checkpoint"]
    fn measure_a_w4a8_layers_load() -> Result<()> {
        let Ok(path) = std::env::var("OAIY_W4A8") else { return Ok(()) };
        let s = StIndex::open_file(std::path::Path::new(&path)).map_err(candle_core::Error::wrap)?;
        for m in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"] {
            let name = format!("model.layers.3.{m}.weight");
            let t = std::time::Instant::now();
            let bytes = s.read(&name).map_err(candle_core::Error::wrap)?;
            let read = t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            let w = load(&s, &name, &Device::Cpu, DType::F32)?.expect("a W4A8 weight");
            let all = t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            let v = w.flatten_all()?.to_vec1::<f32>()?;
            let out = t.elapsed().as_secs_f64();
            eprintln!("{m} {:?}: its {} MB read {:.3} s; load {:.3} s; out {:.3} s ({} values)", w.dims(), bytes.len() >> 20, read, all, out, v.len());
        }
        Ok(())
    }

    /// The fast rotation is the matrix's product (groups of 4, 16, 64 and 256).
    #[test]
    fn the_fast_rotation_is_the_hadamard_matrix() {
        let mut seed = 0x2545_f491u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as f32 / u32::MAX as f32 * 2. - 1.
        };
        for gs in [4usize, 16, 64, 256] {
            let x: Vec<f32> = (0..gs).map(|_| next()).collect();
            let h = hadamard(gs);
            let want: Vec<f32> = (0..gs).map(|c| (0..gs).map(|r| x[r] * h[r * gs + c]).sum()).collect();
            let mut got = x.clone();
            rotate(&mut got);
            for (c, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!((g - w).abs() < 1e-5, "group of {gs}, [{c}]: {g} against {w}");
            }
        }
    }
    /// Comfy's fp8 note (`float8_e4m3fn`, an fp8 matrix beside its `weight_scale`) says no rotation and no format of
    /// its own: the weight is read as any scaled fp8 one is. A rotated fp8 note is still refused.
    #[test]
    fn a_comfy_fp8_note_is_an_ordinary_scaled_fp8_weight() {
        let root = std::env::temp_dir().join(format!("oaiy-comfy-fp8-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let file = root.join("weights.safetensors");
        let notes: [(&str, &[u8]); 2] = [("a", br#"{"format": "float8_e4m3fn"}"#), ("b", br#"{"format": "float8_e4m3fn", "convrot": true, "convrot_groupsize": 4}"#)];
        let (mut header, mut data) = (Vec::new(), Vec::new());
        for (name, note) in notes {
            for (key, ty, shape, bytes) in [(format!("{name}.weight"), "F8_E4M3", vec![2i64, 4], vec![0x38u8; 8]), (format!("{name}.weight_scale"), "F32", vec![], 0.5f32.to_le_bytes().to_vec()), (format!("{name}.comfy_quant"), "U8", vec![note.len() as i64], note.to_vec())] {
                let start = data.len();
                data.extend(bytes);
                header.push((key, Json::obj([("dtype", Json::str(ty)), ("shape", Json::Arr(shape.into_iter().map(Json::Int).collect())), ("data_offsets", Json::Arr(vec![Json::Int(start as i64), Json::Int(data.len() as i64)]))])));
            }
        }
        let header = Json::Obj(header).to_json();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(data);
        std::fs::write(&file, bytes).unwrap();
        let s = StIndex::open_file(&file).unwrap();
        assert_eq!(rotation(&s, "a.weight").unwrap(), None);
        assert!(load(&s, "a.weight", &Device::Cpu, DType::F32).unwrap().is_none(), "read as scaled fp8, not by this module");
        assert!(rotation(&s, "b.weight").is_err(), "a rotated fp8 weight is not one this reads");
        let _ = std::fs::remove_dir_all(&root);
    }
    #[test]
    fn packed_codes_scales_rounding_and_rotation_match_reference() {
        let root = std::env::temp_dir().join(format!("oaiy-convrot-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let file = root.join("weights.safetensors");
        let mut data = Vec::new();
        let mut header = Vec::new();
        let mut add = |name: &str, ty: &str, shape: &[i64], bytes: Vec<u8>| {
            let start = data.len();
            data.extend(bytes);
            header.push((
                name.to_owned(),
                Json::obj([
                    ("dtype", Json::str(ty)),
                    (
                        "shape",
                        Json::Arr(shape.iter().map(|&n| Json::Int(n)).collect()),
                    ),
                    (
                        "data_offsets",
                        Json::Arr(vec![Json::Int(start as i64), Json::Int(data.len() as i64)]),
                    ),
                ]),
            ));
        };
        let f32s = |xs: &[f32]| xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let meta =
            br#"{"format":"asym_w4a8_int8","group_size":16,"convrot":true,"convrot_groupsize":4}"#;
        add("a.comfy_quant", "U8", &[meta.len() as i64], meta.to_vec());
        add(
            "a.weight",
            "I8",
            &[1, 8],
            vec![0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe],
        );
        add("a.weight_s_rel", "F8_E4M3", &[1, 1], vec![0x30]); // 0.5
        add("a.weight_s_channel", "F32", &[1], f32s(&[2.]));
        add(
            "a.weight_codebook",
            "F32",
            &[16],
            f32s(&(0..16).map(|n| (n - 8) as f32).collect::<Vec<_>>()),
        );
        let meta = br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":4}"#;
        add("b.comfy_quant", "U8", &[meta.len() as i64], meta.to_vec());
        add("b.weight", "I8", &[1, 4], vec![1, 2, 4, 8]);
        add("b.weight_scale", "F32", &[1, 1], f32s(&[1.]));
        add(
            "transformer_blocks.0.img_mlp.gate_up.weight",
            "F32",
            &[4, 2],
            f32s(&[1., 2., 3., 4., 5., 6., 7., 8.]),
        );
        let header = Json::Obj(header).to_json();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(data);
        std::fs::write(&file, bytes).unwrap();
        let mut weights = crate::common::weights::Weights::open(&file).unwrap();
        let a = weights
            .tensor("a.weight", &Device::Cpu, DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(
            a,
            vec![-9., -7., -5., -5., -5., -3., -1., -1., -1., 1., 3., 3., 3., 5., 7., 7.]
        );
        let b = weights
            .tensor("b.weight", &Device::Cpu, DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(b, vec![-0.5, 3.5, 5.5, 6.5]);
        let input = Tensor::new(&[[1f32, 1.]], &Device::Cpu).unwrap();
        // (each half's shape as its own: a WebGPU load sizes its matrices by them first)
        for name in ["gate_layer", "proj"] {
            assert_eq!(weights.shape(&format!("transformer_blocks.0.img_mlp.{name}.weight")).unwrap(), vec![2, 2], "{name}");
        }
        for (name, expected) in [("gate_layer", vec![3., 7.]), ("proj", vec![11., 15.])] {
            let linear = weights
                .linear(
                    &format!("transformer_blocks.0.img_mlp.{name}"),
                    &Device::Cpu,
                    DType::F32,
                    &mut crate::common::lora::Loras::default(),
                )
                .unwrap();
            assert_eq!(
                linear
                    .forward(&input)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap(),
                expected
            );
        }
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn regular_rotation_is_symmetric_and_self_inverse() {
        let h = Tensor::from_vec(hadamard(256), (256, 256), &Device::Cpu).unwrap();
        let identity = h.matmul(&h).unwrap().to_vec2::<f32>().unwrap();
        for (i, row) in identity.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                assert!((v - if i == j { 1. } else { 0. }).abs() < 1e-6);
            }
        }
        assert_eq!(
            hadamard(4),
            vec![
                0.5, 0.5, 0.5, -0.5, 0.5, 0.5, -0.5, 0.5, 0.5, -0.5, 0.5, 0.5, -0.5, 0.5, 0.5, 0.5
            ]
        );
    }
    #[test]
    fn header_quantization_metadata_w4a8_u8_rel_and_implicit_convrot() {
        let root = std::env::temp_dir().join(format!("oaiy-hdr-w4a8-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&root);
        let file = root.join("hdr_w4a8.safetensors");
        // 1 row, 16 logical columns (8 packed I8 bytes), group_size=16, convrot_groupsize=4 (no explicit convrot flag), U8 s_rel (0x38 = 1.0 in fp8_e4m3).
        let qmeta = r#"{"format_version":"1.0","layers":{"blocks.0.proj":{"format":"asym_w4a8_int8","group_size":16,"convrot_groupsize":4}}}"#;
        let book: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let mut data = Vec::new();
        let mut header = vec![("__metadata__".to_string(), Json::obj([("_quantization_metadata", Json::str(qmeta))]))];
        let mut add = |name: &str, ty: &str, shape: &[i64], bytes: &[u8]| {
            let s = data.len();
            data.extend_from_slice(bytes);
            header.push((
                name.to_string(),
                Json::obj([
                    ("dtype", Json::str(ty)),
                    ("shape", Json::Arr(shape.iter().copied().map(Json::Int).collect())),
                    ("data_offsets", Json::Arr(vec![Json::Int(s as i64), Json::Int(data.len() as i64)])),
                ]),
            ));
        };
        // Low nibble = 1, high nibble = 1 across all 8 bytes -> all 16 decoded elements = 1.0 * 0.5 = 0.5 before Hadamard.
        add("blocks.0.proj.weight", "I8", &[1, 8], &[0x11u8; 8]);
        add("blocks.0.proj.weight_s_rel", "U8", &[1, 1], &[0x38u8]);
        add("blocks.0.proj.weight_s_channel", "F32", &[1], &0.5f32.to_le_bytes());
        let book_bytes: Vec<u8> = book.iter().flat_map(|f| f.to_le_bytes()).collect();
        add("blocks.0.proj.weight_codebook", "F32", &[16], &book_bytes);
        let hjson = Json::Obj(header).to_json();
        let mut raw = (hjson.len() as u64).to_le_bytes().to_vec();
        raw.extend_from_slice(hjson.as_bytes());
        raw.extend_from_slice(&data);
        std::fs::write(&file, raw).unwrap();

        let s = StIndex::open_file(&file).unwrap();
        assert!(has_config(&s, "blocks.0.proj.weight"));
        assert!(!has_config(&s, "blocks.0.other.weight"));
        assert_eq!(logical_shape(&s, "blocks.0.proj.weight"), Some(vec![1, 16]));
        let q = w4a8(&s, "blocks.0.proj.weight").unwrap().expect("header W4A8 detected");
        assert_eq!((q.rows, q.cols, q.rotation), (1, 16, 4));
        let dec = load(&s, "blocks.0.proj.weight", &Device::Cpu, DType::F32).unwrap().unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        // Constant 0.5 vector times H_4 (each column sums to 1.0) stays 0.5.
        for &v in &dec {
            assert!((v - 0.5).abs() < 1e-5, "got {v}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn int8_tensorwise_streaming_matches_load_per_row_convrot_256() {
        let root = std::env::temp_dir().join(format!("oaiy-cq-i8-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&root);
        let file = root.join("i8.safetensors");
        let (rows, cols) = (3usize, 512usize);
        let mut codes = Vec::with_capacity(rows * cols);
        let mut seed = 0x1357_9bdfu32;
        for _ in 0..rows * cols {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            codes.push((((seed >> 24) as i32) - 128).clamp(-127, 127) as i8 as u8);
        }
        let scales = [0.0031f32, 0.0047, 0.0019];
        let note = br#"{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256, "per_row": true}"#;
        let mut data = Vec::new();
        let mut header = Vec::new();
        let mut add = |name: &str, ty: &str, shape: &[i64], bytes: &[u8]| {
            let s = data.len();
            data.extend_from_slice(bytes);
            header.push((
                name.to_string(),
                Json::obj([
                    ("dtype", Json::str(ty)),
                    ("shape", Json::Arr(shape.iter().copied().map(Json::Int).collect())),
                    ("data_offsets", Json::Arr(vec![Json::Int(s as i64), Json::Int(data.len() as i64)])),
                ]),
            ));
        };
        add("model.diffusion_model.blocks.0.attn.out_proj.weight", "I8", &[rows as i64, cols as i64], &codes);
        let sb: Vec<u8> = scales.iter().flat_map(|f| f.to_le_bytes()).collect();
        add("model.diffusion_model.blocks.0.attn.out_proj.weight_scale", "F32", &[rows as i64, 1], &sb);
        add("model.diffusion_model.blocks.0.attn.out_proj.comfy_quant", "U8", &[note.len() as i64], note);
        let hjson = Json::Obj(header).to_json();
        let mut raw = (hjson.len() as u64).to_le_bytes().to_vec();
        raw.extend_from_slice(hjson.as_bytes());
        raw.extend_from_slice(&data);
        std::fs::write(&file, raw).unwrap();

        let s = StIndex::open_file(&file).unwrap();
        let key = "model.diffusion_model.blocks.0.attn.out_proj.weight";
        let want = load(&s, key, &Device::Cpu, DType::F32).unwrap().unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let q = int8_tensorwise(&s, key).unwrap().expect("int8_tensorwise detected");
        assert_eq!((q.rows, q.cols, q.rotation), (rows, cols, 256));
        let mut got = vec![0.0f32; rows * cols];
        for (gi, (c, out)) in q.codes.chunks_exact(256).zip(got.chunks_exact_mut(256)).enumerate() {
            q.fill_group(gi * 256, c, out);
        }
        let max_diff = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6, "streaming int8_tensorwise diverged from load: {max_diff}");
        let _ = std::fs::remove_dir_all(&root);
    }
}
