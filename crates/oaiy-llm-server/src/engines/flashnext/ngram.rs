//! The hashed n-gram table: its rows read from disk and decoded as they are needed.
//!
//! Supports:
//! - EXL3 trellis-quantized tables (`shard_0.trellis`.. or `trellis`) with per-head bias.
//! - GGUF tables (`per_layer_token_embd.weight` in any supported GGML type, with optional F32 `.scale`).
//! - Official Hugging Face safetensors tables (`shard_0.weight`.. across multiple `.safetensors` files,
//!   or single `ngram_embedding.weight`) in BF16, F16, F32, or FP8 E4M3 (with optional scalar `weight_scale`).

use super::*;
use ggml_quants::GgmlType;

/// One contiguous shard of a safetensors n-gram table.
struct TableShard {
    shard_idx: usize,
    start: u64,
    first_row: u64,
    rows: u64,
    scale: f32,
}

enum NgramStorage {
    /// EXL3 trellis rows (`bits` per value, `1..=8`, with per-head `[heads, row_dim]` bias).
    Trellis {
        /// A handle per reading thread: Windows serializes positioned reads made through one handle.
        files: Vec<File>,
        start: u64,
        row_words: usize,
        bits: usize,
        bias: Vec<f32>,
        codebook: Vec<f32>,
    },
    /// GGUF `per_layer_token_embd.weight` rows in any GGML type `ggml_quants` decodes.
    Gguf {
        files: Vec<File>,
        start: u64,
        dtype: GgmlType,
        row_bytes: usize,
        scale: f32,
    },
    /// Official safetensors table split across one or more shards and `.safetensors` files.
    Safetensors {
        shards: Vec<TableShard>,
        /// Shared open handles indexed by safetensors shard index (one handle per `.safetensors` file).
        files: Arc<[Arc<File>]>,
        dtype: Dtype,
    },
}

/// The hashed n-gram table: variable-width rows (`row_dim` values, e.g. 128 for Qwen4-35B-A3B or
/// 160 for Qwen3.8-Flash-Next), read from disk as needed.
pub(super) struct NgramTable {
    pub(super) row_dim: usize,
    pub(super) rows: u64,
    pub(super) head_offsets: Vec<i64>,
    pub(super) head_sizes: Vec<i64>,
    pub(super) multipliers: Vec<i64>,
    storage: NgramStorage,
}

pub(super) const MUL1: u64 = 0x83DC_D12D;

/// Cap open handles per table file so multi-file checkpoints stay well under OS FD limits.
fn open_pool(path: &Path, max_per_file: usize) -> Result<Vec<File>> {
    let n = rayon::current_num_threads().clamp(1, max_per_file);
    (0..n).map(|_| File::open(path)).collect::<std::io::Result<_>>().map_err(Into::into)
}

/// The 65536 decoded `mul1` values, as fp16 (bit-exact with EXL3's codebook).
pub(super) fn mul1_codebook() -> Vec<f32> {
    let k_inv = oaiy_engine::formats::f16_to_f32(0x1eee);
    let k_bias = oaiy_engine::formats::f16_to_f32(0xc931);
    (0..65536u64)
        .map(|s| {
            let p = (s * MUL1) & 0xffff_ffff;
            let sum = (p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + ((p >> 24) & 255);
            round_f16((1024 + sum) as f32 * k_inv + k_bias)
        })
        .collect()
}

/// A trellis row of the n-gram table (`bytes`: its f16 scale, then `row_dim` codes of `k` bits, each value's 16-bit
/// state its own code and those of the `16 / k` before it, the row a ring) decoded into `out` with its head's `bias`:
/// each code read once, each state its codes shifted together.
pub(super) fn decode_row(bytes: &[u8], row_dim: usize, k: usize, codebook: &[f32], bias: &[f32], out: &mut [f32]) {
    let word = |i: usize| bytes.get(2 * i..2 * i + 2).map_or(0, |b| u16::from_le_bytes([b[0], b[1]])) as u32;
    let scale = oaiy_engine::formats::f16_to_f32(word(0) as u16);
    let mask = (1u32 << k) - 1;
    let mut stack = [0u32; 512];
    let mut heap = Vec::new();
    let codes: &mut [u32] = if row_dim <= stack.len() {
        &mut stack[..row_dim]
    } else {
        heap.resize(row_dim, 0);
        &mut heap
    };
    for (j, c) in codes.iter_mut().enumerate() {
        let b = j * k;
        let w = word(1 + b / 16) | (word(2 + b / 16) << 16);
        *c = (w >> (b % 16)) & mask;
    }
    let groups = 16usize.div_ceil(k);
    for (i, o) in out.iter_mut().enumerate().take(row_dim) {
        let mut state = 0u32;
        for g in 0..groups {
            state |= codes[(i + row_dim - g) % row_dim] << (g * k);
        }
        *o = codebook[(state & 0xffff) as usize] * scale + bias[i];
    }
}

fn validate_heads(head_offsets: &[i64], head_sizes: &[i64], heads: usize, rows: u64) -> Result<()> {
    if head_offsets.len() != heads
        || head_sizes.len() != heads
        || head_offsets.iter().zip(head_sizes).any(|(&o, &s)| o < 0 || s <= 0 || o.checked_add(s).is_none_or(|e| e as u64 > rows))
    {
        return Err(bad("n-gram table: head parameters do not match the heads"));
    }
    Ok(())
}

fn read_ple_meta(idx: &StIndex, ple_emb: &str, key: &str, heads: usize, rows: u64) -> Result<(Vec<i64>, Vec<i64>, Vec<i64>)> {
    let pick = |primary: String, fallback: String| -> Result<Vec<i64>> {
        if idx.get(&primary).is_some() {
            idx.read_i64(&primary)
        } else {
            idx.read_i64(&fallback)
        }
    };
    let head_offsets = pick(format!("{ple_emb}.ngram_heads_offsets"), format!("{key}.head_offsets"))?;
    let head_sizes = pick(format!("{ple_emb}.ngram_heads_vocab_sizes"), format!("{key}.head_vocab_sizes"))?;
    let multipliers = pick(format!("{ple_emb}.layer_multipliers"), format!("{key}.layer_multipliers"))?;
    validate_heads(&head_offsets, &head_sizes, heads, rows)?;
    Ok((head_offsets, head_sizes, multipliers))
}

fn decode_plain_row(dtype: Dtype, bytes: &[u8], scale: f32, out: &mut [f32]) -> Result<()> {
    match dtype {
        Dtype::BF16 => {
            for (c, o) in bytes.chunks_exact(2).zip(out.iter_mut()) {
                *o = oaiy_engine::formats::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])) * scale;
            }
        }
        Dtype::F16 => {
            for (c, o) in bytes.chunks_exact(2).zip(out.iter_mut()) {
                *o = oaiy_engine::formats::f16_to_f32(u16::from_le_bytes([c[0], c[1]])) * scale;
            }
        }
        Dtype::F32 => {
            for (c, o) in bytes.chunks_exact(4).zip(out.iter_mut()) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * scale;
            }
        }
        Dtype::F8E4M3 => {
            for (&b, o) in bytes.iter().zip(out.iter_mut()) {
                *o = oaiy_engine::formats::fp8_e4m3_to_f32(b) * scale;
            }
        }
        other => return Err(bad(format!("n-gram table: unsupported safetensors dtype {other:?}"))),
    }
    Ok(())
}

impl NgramTable {
    /// Open an EXL3 trellis-quantized n-gram table (`key` is `{pp}.ple_embedding.ngram_embedding`).
    pub(super) fn open(idx: &StIndex, key: &str, heads: usize, row_dim: usize) -> Result<Self> {
        if row_dim == 0 {
            return Err(bad("n-gram table: zero row width"));
        }
        let mut shards = Vec::new();
        while let Some(info) = idx.get(&format!("{key}.shard_{}.trellis", shards.len())) {
            shards.push(info.clone());
        }
        if shards.is_empty() {
            shards.push(idx.info(&format!("{key}.trellis"))?.clone());
        }
        let first = &shards[0];
        if first.dtype != Dtype::I16 || first.shape.len() != 2 || first.shape[1] <= 1 {
            return Err(bad("n-gram table: expected int16 trellis rows"));
        }
        let row_words = first.shape[1];
        let bits = (row_words - 1) * 16 / row_dim;
        if (row_dim * bits) % 16 != 0 || 1 + row_dim * bits / 16 != row_words || !(1..=8).contains(&bits) {
            return Err(bad("n-gram table: unexpected row width"));
        }
        // The shards sit back to back in one file: one table.
        let row_bytes = (row_words * 2) as u64;
        let mut rows = 0u64;
        for s in &shards {
            if s.dtype != Dtype::I16
                || s.shape.len() != 2
                || s.shard != first.shard
                || s.start != first.start + rows * row_bytes
                || s.shape[1] != row_words
            {
                return Err(bad("n-gram table shards are not contiguous"));
            }
            rows = rows
                .checked_add(s.shape[0] as u64)
                .ok_or_else(|| bad("n-gram table: row count overflow"))?;
        }
        let ple_emb = key.strip_suffix(".ngram_embedding").unwrap_or(key);
        let (head_offsets, head_sizes, multipliers) = read_ple_meta(idx, ple_emb, key, heads, rows)?;
        let bias = idx.read_f32(&format!("{key}.head_bias"))?;
        if bias.len() != heads * row_dim {
            return Err(bad("n-gram table: head bias does not match the heads"));
        }
        Ok(Self {
            row_dim,
            rows,
            head_offsets,
            head_sizes,
            multipliers,
            storage: NgramStorage::Trellis {
                files: open_pool(idx.shard_path(first.shard), 64)?,
                start: first.start,
                row_words,
                bits,
                bias,
                codebook: mul1_codebook(),
            },
        })
    }

    /// Open a GGUF `per_layer_token_embd.weight` table (any GGML dtype supported by `ggml_quants`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn open_gguf(
        path: &Path,
        start: u64,
        rows: u64,
        row_dim: usize,
        dtype: GgmlType,
        scale: f32,
        heads: usize,
        head_offsets: Vec<i64>,
        head_sizes: Vec<i64>,
        multipliers: Vec<i64>,
    ) -> Result<Self> {
        if row_dim == 0 || !ggml_quants::is_supported(dtype) || row_dim % dtype.block_size() != 0 {
            return Err(bad(format!("n-gram table: unsupported GGUF dtype {dtype:?} for row width {row_dim}")));
        }
        if !scale.is_finite() {
            return Err(bad("n-gram table: non-finite scale"));
        }
        validate_heads(&head_offsets, &head_sizes, heads, rows)?;
        let row_bytes = row_dim / dtype.block_size() * dtype.type_size();
        Ok(Self {
            row_dim,
            rows,
            head_offsets,
            head_sizes,
            multipliers,
            storage: NgramStorage::Gguf {
                files: open_pool(path, 64)?,
                start,
                dtype,
                row_bytes,
                scale,
            },
        })
    }

    /// Open an official Hugging Face safetensors n-gram table (`ple_emb` is `{pp}.ple_embedding`):
    /// either sharded `ngram_embedding.shard_0.weight`.. (spanning any number of `.safetensors` files)
    /// or a single `ngram_embedding.weight`, in BF16, F16, F32, or F8_E4M3 (with optional global or
    /// per-shard scalar `weight_scale` / `scale`). Shares one open handle per `.safetensors` shard.
    pub(super) fn open_safetensors(
        idx: &StIndex,
        files: Arc<[Arc<File>]>,
        ple_emb: &str,
        heads: usize,
        row_dim: usize,
    ) -> Result<Self> {
        if row_dim == 0 {
            return Err(bad("n-gram table: zero row width"));
        }
        let key = format!("{ple_emb}.ngram_embedding");
        let mut raw_shards = Vec::new();
        let mut sharded = false;
        while let Some(info) = idx.get(&format!("{key}.shard_{}.weight", raw_shards.len())) {
            raw_shards.push(info.clone());
            sharded = true;
        }
        if raw_shards.is_empty() {
            raw_shards.push(idx.info(&format!("{key}.weight"))?.clone());
        }
        let dtype = raw_shards[0].dtype;
        if !matches!(dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32 | Dtype::F8E4M3) {
            return Err(bad(format!("n-gram table: unsupported dtype {dtype:?}")));
        }
        let read_scalar = |name: &str| -> Result<f32> {
            let vals = idx.read_f32(name)?;
            if vals.len() != 1 || !vals[0].is_finite() {
                return Err(bad(format!("{name}: expected a single finite scalar")));
            }
            Ok(vals[0])
        };
        let global_scale = if let Some(name) = [
            format!("{key}.weight_scale"),
            format!("{key}.weight_scale_inv"),
            format!("{key}.scale"),
        ]
        .into_iter()
        .find(|n| idx.get(n).is_some())
        {
            read_scalar(&name)?
        } else {
            1.0
        };
        let mut shards = Vec::with_capacity(raw_shards.len());
        let mut total_rows = 0u64;
        let row_bytes = row_dim
            .checked_mul(dtype.size())
            .ok_or_else(|| bad("n-gram table: row size overflow"))? as u64;
        for (i, s) in raw_shards.iter().enumerate() {
            if s.dtype != dtype || s.shape.len() != 2 || s.shape[1] != row_dim {
                return Err(bad(format!(
                    "{key} shard {i}: {:?} of shape {:?}, expected {dtype:?} [*, {row_dim}]",
                    s.dtype, s.shape
                )));
            }
            let file = files
                .get(s.shard)
                .ok_or_else(|| bad(format!("{key} shard {i}: shard index {} out of range", s.shard)))?;
            let count = s.shape[0] as u64;
            let need_bytes = count
                .checked_mul(row_bytes)
                .ok_or_else(|| bad("n-gram table: byte size overflow"))?;
            let end = s
                .start
                .checked_add(need_bytes)
                .ok_or_else(|| bad("n-gram table: byte offset overflow"))?;
            if s.nbytes < need_bytes || end > file.metadata()?.len() {
                return Err(bad(format!("{key} shard {i}: tensor bytes past end of shard file")));
            }
            let shard_scale = if sharded {
                if let Some(name) = [
                    format!("{key}.shard_{i}.weight_scale"),
                    format!("{key}.shard_{i}.weight_scale_inv"),
                    format!("{key}.shard_{i}.scale"),
                ]
                .into_iter()
                .find(|n| idx.get(n).is_some())
                {
                    read_scalar(&name)?
                } else {
                    global_scale
                }
            } else {
                global_scale
            };
            shards.push(TableShard {
                shard_idx: s.shard,
                start: s.start,
                first_row: total_rows,
                rows: count,
                scale: shard_scale,
            });
            total_rows = total_rows
                .checked_add(count)
                .ok_or_else(|| bad("n-gram table: row count overflow"))?;
        }
        let (head_offsets, head_sizes, multipliers) = read_ple_meta(idx, ple_emb, &key, heads, total_rows)?;
        Ok(Self {
            row_dim,
            rows: total_rows,
            head_offsets,
            head_sizes,
            multipliers,
            storage: NgramStorage::Safetensors {
                shards,
                files,
                dtype,
            },
        })
    }

    /// Row `row` (of hash head `head`), decoded into `out[..self.row_dim]`.
    pub(super) fn row(&self, row: u64, head: usize, out: &mut [f32]) -> Result<()> {
        if row >= self.rows {
            return Err(bad("n-gram row out of range"));
        }
        let rd = self.row_dim;
        if out.len() < rd {
            return Err(bad("n-gram output buffer too small"));
        }
        let tid = rayon::current_thread_index().unwrap_or(0);
        let mut stack = [0u8; 1024];
        let mut heap = Vec::new();
        fn slice_buf<'a>(n: usize, stack: &'a mut [u8; 1024], heap: &'a mut Vec<u8>) -> &'a mut [u8] {
            if n <= stack.len() {
                &mut stack[..n]
            } else {
                heap.resize(n, 0);
                heap.as_mut_slice()
            }
        }
        match &self.storage {
            NgramStorage::Gguf { files, start, dtype, row_bytes, scale } => {
                let buf = slice_buf(*row_bytes, &mut stack, &mut heap);
                let file = &files[tid % files.len()];
                read_at(file, buf, start + row * (*row_bytes as u64))?;
                ggml_quants::dequantize(*dtype, buf, &mut out[..rd]).map_err(|e| bad(format!("n-gram row: {e}")))?;
                if *scale != 1.0 {
                    for v in &mut out[..rd] {
                        *v *= *scale;
                    }
                }
            }
            NgramStorage::Trellis { files, start, row_words, bits, bias, codebook } => {
                let nbytes = *row_words * 2;
                let buf = slice_buf(nbytes, &mut stack, &mut heap);
                let file = &files[tid % files.len()];
                read_at(file, buf, start + row * (nbytes as u64))?;
                decode_row(buf, rd, *bits, codebook, &bias[head * rd..(head + 1) * rd], &mut out[..rd]);
            }
            NgramStorage::Safetensors { shards, files, dtype } => {
                let si = shards.partition_point(|s| s.first_row + s.rows <= row);
                let s = shards.get(si).ok_or_else(|| bad("n-gram row out of shard range"))?;
                let local = row - s.first_row;
                let row_bytes = rd * dtype.size();
                let buf = slice_buf(row_bytes, &mut stack, &mut heap);
                read_at(&files[s.shard_idx], buf, s.start + local * (row_bytes as u64))?;
                decode_plain_row(*dtype, buf, s.scale, &mut out[..rd])?;
            }
        }
        Ok(())
    }
}

pub(super) fn read_at(f: &File, buf: &mut [u8], at: u64) -> Result<()> {
    oaiy_engine::io::read_exact_at(f, buf, at).map_err(Into::into)
}
