//! Direct GGUF tensor reader for LongCat-Video-Avatar (`Q4_K_M` DiT and `Q4_K_M` UMT5-XXL).
//!
//! Includes a self-contained GGUF v2/v3 header parser supporting up to **8D tensors** (needed for
//! 5D `Conv3d` weights like `patch_embedding.weight [4096, 16, 1, 2, 2]`, which exceed `candle`'s
//! 4D cap) and uploads native GGML block tensors (`Q4_K`, `Q6_K`, `Q5_K`, `Q3_K`, `Q4_0`, `Q8_0`)
//! straight onto WebGPU `QuantizedTensor` storage without dequantizing to F16/F32.

use oaiy_media::common::webgpu_weights::{bf16, ggml, on_cores_at};
use crate::vidu_s3::weights::ViduMat;
use candle_core::quantized::GgmlDType;
use candle_core::Result;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[cfg(feature = "webgpu")]
use ggml_rs::{Backend, DeviceChain, QuantizedTensor};

fn err(msg: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::Msg(format!("LongCat GGUF: {msg}"))
}

#[derive(Clone, Debug)]
pub struct GgufTensorMeta {
    /// Row-major (PyTorch) dimensions â€” reversed from GGUF's inner-first `ne[]` order.
    pub dims: Vec<usize>,
    pub ggml_dtype: GgmlDType,
    pub offset: u64,
}

impl GgufTensorMeta {
    pub fn elem_count(&self) -> usize {
        self.dims.iter().product()
    }
}

fn ggml_dtype_from_u32(v: u32) -> Result<GgmlDType> {
    Ok(match v {
        0 => GgmlDType::F32,
        1 => GgmlDType::F16,
        2 => GgmlDType::Q4_0,
        3 => GgmlDType::Q4_1,
        6 => GgmlDType::Q5_0,
        7 => GgmlDType::Q5_1,
        8 => GgmlDType::Q8_0,
        9 => GgmlDType::Q8_1,
        10 => GgmlDType::Q2K,
        11 => GgmlDType::Q3K,
        12 => GgmlDType::Q4K,
        13 => GgmlDType::Q5K,
        14 => GgmlDType::Q6K,
        15 => GgmlDType::Q8K,
        30 => GgmlDType::BF16,
        other => candle_core::bail!("LongCat GGUF: unsupported GGML tensor type id {other}"),
    })
}

fn parse_gguf_header<R: Read + Seek>(r: &mut R) -> Result<(HashMap<String, GgufTensorMeta>, u64)> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        candle_core::bail!("LongCat GGUF: invalid magic {magic:?}");
    }
    let read_u32 = |r: &mut R| -> Result<u32> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    };
    let read_u64 = |r: &mut R| -> Result<u64> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    };
    let read_str = |r: &mut R, keep: bool| -> Result<String> {
        let len = read_u64(r)?;
        if len > (1 << 24) {
            candle_core::bail!("LongCat GGUF: implausible string length {len}");
        }
        if !keep {
            r.seek(SeekFrom::Current(len as i64))?;
            return Ok(String::new());
        }
        let mut buf = vec![0u8; len as usize];
        r.read_exact(&mut buf)?;
        Ok(String::from_utf8_lossy(&buf).into_owned())
    };
    let scalar_size = |t: u32| -> Option<u64> {
        Some(match t {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            _ => return None,
        })
    };

    let version = read_u32(r)?;
    if !(2..=3).contains(&version) {
        candle_core::bail!("LongCat GGUF: unsupported GGUF version {version}");
    }
    let n_tensors = read_u64(r)?;
    let n_kv = read_u64(r)?;
    if n_tensors > (1 << 24) || n_kv > (1 << 20) {
        candle_core::bail!("LongCat GGUF: implausible counts tensors={n_tensors} kv={n_kv}");
    }

    let mut alignment: u64 = 32;
    for _ in 0..n_kv {
        let key = read_str(r, true)?;
        let vtype = read_u32(r)?;
        if key == "general.alignment" && matches!(vtype, 4 | 5 | 10 | 11) {
            let sz = scalar_size(vtype).unwrap() as usize;
            let mut b = [0u8; 8];
            r.read_exact(&mut b[..sz])?;
            let a = match vtype {
                4 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64,
                5 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]).max(1) as u64,
                10 => u64::from_le_bytes(b),
                _ => i64::from_le_bytes(b).max(1) as u64,
            };
            if a > 0 {
                alignment = a;
            }
        } else if vtype == 8 {
            let _ = read_str(r, false)?;
        } else if vtype == 9 {
            let elem_t = read_u32(r)?;
            let count = read_u64(r)?;
            if elem_t == 8 {
                for _ in 0..count {
                    let _ = read_str(r, false)?;
                }
            } else {
                let sz = scalar_size(elem_t)
                    .ok_or_else(|| err(format!("unsupported GGUF array element type {elem_t}")))?;
                let skip = count
                    .checked_mul(sz)
                    .and_then(|v| i64::try_from(v).ok())
                    .ok_or_else(|| err("GGUF array skip overflow"))?;
                r.seek(SeekFrom::Current(skip))?;
            }
        } else {
            let sz = scalar_size(vtype)
                .ok_or_else(|| err(format!("unsupported GGUF scalar type {vtype}")))?;
            r.seek(SeekFrom::Current(sz as i64))?;
        }
    }

    let mut tensors = HashMap::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = read_str(r, true)?;
        let n_dims = read_u32(r)?;
        if n_dims > 8 {
            candle_core::bail!("LongCat GGUF: tensor '{name}' has {n_dims} dims (max 8)");
        }
        let mut ne = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            ne.push(read_u64(r)? as usize);
        }
        // Reverse from GGUF inner-first order into PyTorch row-major order.
        ne.reverse();
        let ggml_dtype = ggml_dtype_from_u32(read_u32(r)?)?;
        let offset = read_u64(r)?;
        tensors.insert(
            name,
            GgufTensorMeta {
                dims: ne,
                ggml_dtype,
                offset,
            },
        );
    }

    let pos = r.stream_position()?;
    let rem = pos % alignment;
    let tensor_data_offset = if rem == 0 { pos } else { pos + (alignment - rem) };
    Ok((tensors, tensor_data_offset))
}

pub struct GgufSource {
    pub path: PathBuf,
    pub tensors: HashMap<String, GgufTensorMeta>,
    pub tensor_data_offset: u64,
    file: File,
}

impl GgufSource {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|e| err(format!("open {}: {e}", path.display())))?;
        let mut br = BufReader::with_capacity(1 << 20, file);
        let (tensors, tensor_data_offset) = parse_gguf_header(&mut br)
            .map_err(|e| err(format!("parse GGUF header {}: {e}", path.display())))?;
        let file = br.into_inner();
        Ok(Self {
            path: path.to_path_buf(),
            tensors,
            tensor_data_offset,
            file,
        })
    }

    pub fn has(&self, key: &str) -> bool {
        self.tensors.contains_key(key)
    }

    pub fn shape(&self, key: &str) -> Result<Vec<usize>> {
        let info = self
            .tensors
            .get(key)
            .ok_or_else(|| err(format!("missing tensor {key}")))?;
        Ok(info.dims.clone())
    }

    pub fn dtype(&self, key: &str) -> Option<GgmlDType> {
        self.tensors.get(key).map(|i| i.ggml_dtype)
    }

    /// Read raw stored bytes, GGML dtype, and row-major dimensions for `key`.
    pub fn read_raw(&mut self, key: &str) -> Result<(GgmlDType, Vec<u8>, Vec<usize>)> {
        let info = self
            .tensors
            .get(key)
            .ok_or_else(|| err(format!("missing tensor {key}")))?;
        let dt = info.ggml_dtype;
        let dims = info.dims.clone();
        let elems = info.elem_count();
        let bytes_len = elems / dt.block_size() * dt.type_size();
        let mut buf = vec![0u8; bytes_len];
        self.file
            .seek(SeekFrom::Start(self.tensor_data_offset + info.offset))?;
        self.file.read_exact(&mut buf)?;
        Ok((dt, buf, dims))
    }

    /// Read any GGUF tensor into host `Vec<f32>` (supports `F32`, `F16`, `BF16`, and all GGML quants).
    pub fn read_f32(&mut self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let (dt, raw, dims) = self.read_raw(key)?;
        let elems: usize = dims.iter().product();
        let vals = decode_ggml_to_f32(dt, &raw, elems)?;
        Ok((vals, dims))
    }

    /// Direct-seek and dequantize ONLY `row_ids` from a 2D `[vocab, dim]` GGUF tensor without
    /// loading the entire table into RAM (used for UMT5's `[256384, 4096]` `token_embd.weight`).
    pub fn read_rows_f32(&mut self, key: &str, row_ids: &[u32]) -> Result<Vec<f32>> {
        let info = self
            .tensors
            .get(key)
            .ok_or_else(|| err(format!("missing tensor {key}")))?;
        let dt = info.ggml_dtype;
        let dims = info.dims.clone();
        let &[rows, cols] = dims.as_slice() else {
            candle_core::bail!("LongCat GGUF {key}: expected 2D embedding table, got {dims:?}");
        };
        let bs = dt.block_size();
        if cols % bs != 0 {
            candle_core::bail!("LongCat GGUF {key}: cols={cols} not divisible by block_size={bs}");
        }
        let row_bytes = (cols / bs) * dt.type_size();
        let base_off = self.tensor_data_offset + info.offset;
        let mut raw_row = vec![0u8; row_bytes];
        let mut out = vec![0.0f32; row_ids.len() * cols];
        for (i, &rid) in row_ids.iter().enumerate() {
            let r = (rid as usize).min(rows.saturating_sub(1));
            self.file.seek(SeekFrom::Start(base_off + (r * row_bytes) as u64))?;
            self.file.read_exact(&mut raw_row)?;
            let dec = decode_ggml_to_f32(dt, &raw_row, cols)?;
            out[i * cols..(i + 1) * cols].copy_from_slice(&dec);
        }
        Ok(out)
    }

    /// Evaluate `y[i] = W x[i] + b` on CPU across all cores directly from disk for a batch of
    /// small vectors `xs` (e.g., all 9 AdaLN distillation timesteps) and immediately drop `W`!
    pub fn eval_host_linear_batch(
        &mut self,
        w_key: &str,
        b_key: Option<&str>,
        xs: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>> {
        let (dt, raw, dims) = self.read_raw(w_key)?;
        let &[n, k] = dims.as_slice() else {
            candle_core::bail!("LongCat GGUF {w_key}: expected 2D weight, got {dims:?}");
        };
        let bias = match b_key {
            Some(bk) if self.has(bk) => Some(self.read_f32(bk)?.0),
            _ => None,
        };
        let bs = dt.block_size();
        let row_bytes = (k / bs) * dt.type_size();
        let m = xs.len();
        let mut flat_out = vec![0.0f32; n * m];
        on_cores_at(&raw, row_bytes, &mut flat_out, m, |byte_off, src_rows, dst_rows| {
            let row0 = byte_off / row_bytes;
            let mut row_f32 = vec![0.0f32; k];
            for (r, (rb, dst_m)) in src_rows
                .chunks_exact(row_bytes)
                .zip(dst_rows.chunks_exact_mut(m))
                .enumerate()
            {
                let _ = decode_ggml_into_f32(dt, rb, &mut row_f32);
                let b_val = bias.as_ref().map_or(0.0f32, |bv| bv[row0 + r]);
                for (ti, x) in xs.iter().enumerate() {
                    let mut acc = b_val;
                    for (&wv, &xv) in row_f32.iter().zip(x.iter()) {
                        acc += wv * xv;
                    }
                    dst_m[ti] = acc;
                }
            }
        });
        let mut outs = vec![vec![0.0f32; n]; m];
        for r in 0..n {
            for ti in 0..m {
                outs[ti][r] = flat_out[r * m + ti];
            }
        }
        Ok(outs)
    }

    /// Load a 2D linear matrix directly onto WebGPU in its native GGML quantized format (`Q4_K`,
    /// `Q6_K`, `Q5_K`, `Q4_0`, `Q8_0`) with ZERO dequantization to F16/F32!
    #[cfg(feature = "webgpu")]
    pub fn load_vidu_mat(
        &mut self,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        w_key: &str,
        b_key: Option<&str>,
        prefer_q8: bool,
        force_f32: bool,
    ) -> Result<ViduMat> {
        let bias = match b_key {
            Some(bk) if self.has(bk) => {
                let (bv, _) = self.read_f32(bk)?;
                let dv = gpu.vec(bv.len());
                gpu.upload(&dv, &bv);
                Some(dv)
            }
            _ => None,
        };
        let (dt, raw, dims) = self.read_raw(w_key)?;
        let &[n, k] = dims.as_slice() else {
            candle_core::bail!("LongCat GGUF {w_key}: expected 2D matrix, got {dims:?}");
        };
        if !force_f32 {
            if let Some(gt) = ggml(dt) {
                let is_quant = !matches!(
                    gt,
                    ggml_quants::GgmlType::F32
                        | ggml_quants::GgmlType::F16
                        | ggml_quants::GgmlType::BF16
                );
                if is_quant
                    && k % gt.block_size() == 0
                    && ggml_rs_wgpu::WgpuBackend::supports(gt)
                {
                    let quant_bytes = raw.len() as u64;
                    let qt = QuantizedTensor::from_bytes_cpu(raw, vec![n, k], gt);
                    let dev = gpu.to_device_quant(qt);
                    if gpu.holds(&dev) {
                        return Ok(ViduMat::from_quant_parts(dev, bias, n, k, quant_bytes));
                    }
                    // Rare fallback if adapter declined this dtype: re-read and decode below.
                    let (vals, _) = self.read_f32(w_key)?;
                    return ViduMat::from_f32_parts(gpu, &vals, bias, n, k, prefer_q8, force_f32);
                }
            }
        }
        let vals = decode_ggml_to_f32(dt, &raw, n * k)?;
        ViduMat::from_f32_parts(gpu, &vals, bias, n, k, prefer_q8, force_f32)
    }
}

pub fn decode_ggml_into_f32(dt: GgmlDType, raw: &[u8], out: &mut [f32]) -> Result<()> {
    match dt {
        GgmlDType::F32 => {
            for (d, q) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *d = f32::from_le_bytes([q[0], q[1], q[2], q[3]]);
            }
            Ok(())
        }
        GgmlDType::F16 => {
            for (d, p) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *d = half::f16::from_le_bytes([p[0], p[1]]).to_f32();
            }
            Ok(())
        }
        GgmlDType::BF16 => {
            for (d, p) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *d = bf16(p);
            }
            Ok(())
        }
        other => {
            let gt = ggml(other).ok_or_else(|| err(format!("unsupported GGML dtype {other:?}")))?;
            ggml_quants::dequantize(gt, raw, out).map_err(|e| err(format!("dequant {other:?}: {e}")))
        }
    }
}

pub fn decode_ggml_to_f32(dt: GgmlDType, raw: &[u8], elems: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; elems];
    decode_ggml_into_f32(dt, raw, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn parses_5d_conv3d_gguf_header() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        buf.extend_from_slice(&0u64.to_le_bytes()); // 0 kv
        let name = b"patch_embedding.weight";
        buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        buf.extend_from_slice(name);
        buf.extend_from_slice(&5u32.to_le_bytes()); // 5D!
        for d in [2u64, 2, 1, 16, 4096] {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset 0
        let mut cur = Cursor::new(buf);
        let (tensors, data_off) = parse_gguf_header(&mut cur).unwrap();
        let meta = tensors.get("patch_embedding.weight").unwrap();
        assert_eq!(meta.dims, vec![4096, 16, 1, 2, 2]);
        assert_eq!(meta.ggml_dtype, GgmlDType::F32);
        assert_eq!(data_off % 32, 0);
    }
}
