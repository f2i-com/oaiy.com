//! `Qwen2_5_VisionTransformer` + `linear_proj` + per-token L2 normalization on WebGPU for
//! Ming-Image reference images (`image-edit`), matching `qwen2_5_vit.py`,
//! `image_processing_bailingmm2.py`, and `modeling_bailingmm2.py::extract_image_feature`.
//!
//! Only loaded when reference image(s) are supplied, and dropped immediately after encoding.

use crate::common::webgpu_weights::{f16_words, f16_words_f32};
use candle_core::Result;
use ggml_rs::{ChainRecorder, DeviceChain, DeviceVec};
use image::DynamicImage;
use oaiy_engine::io::read_exact_at;
use oaiy_engine::json::Json;
use oaiy_engine::safetensors::{Dtype, StIndex};
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

const IMAGE_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const IMAGE_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];
const EPS: f32 = 1e-6;
const ROPE_THETA: f64 = 10_000.0;

fn err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::Msg(format!("Ming-Image vision: {e}"))
}

#[derive(Clone, Debug)]
struct VitConfig {
    depth: usize,
    hidden: usize,
    ff: usize,
    heads: usize,
    head_dim: usize,
    patch_size: usize,
    temporal_patch_size: usize,
    spatial_merge_size: usize,
    window_size: usize,
    out_hidden: usize,
    llm_hidden: usize,
    fullatt_blocks: Vec<usize>,
    min_pixels: usize,
    max_pixels: usize,
}

impl VitConfig {
    fn load(mllm_dir: &Path) -> Result<Self> {
        let cfg = Json::parse(&std::fs::read(mllm_dir.join("config.json"))?).map_err(candle_core::Error::wrap)?;
        let vc = cfg.get("vision_config").ok_or_else(|| err("mllm/config.json missing vision_config"))?;
        let lc = cfg.get("llm_config").ok_or_else(|| err("mllm/config.json missing llm_config"))?;
        let pre = std::fs::read(mllm_dir.join("preprocessor_config.json"))
            .ok()
            .and_then(|b| Json::parse(&b).ok());
        let get_u = |o: &Json, k: &str, d: usize| -> usize {
            o.get(k).and_then(Json::as_i64).filter(|&v| v > 0).map_or(d, |v| v as usize)
        };
        let hidden = get_u(vc, "hidden_size", 1280);
        let heads = get_u(vc, "num_heads", 16);
        if hidden % heads != 0 {
            return Err(err(format!("vision hidden_size {hidden} not divisible by num_heads {heads}")));
        }
        let head_dim = hidden / heads;
        if head_dim == 0 || head_dim % 4 != 0 {
            return Err(err(format!("vision head_dim {head_dim} must be a positive multiple of 4")));
        }
        let patch_size = get_u(vc, "patch_size", 14);
        let spatial_merge_size = get_u(vc, "spatial_merge_size", 2);
        let window_size = get_u(vc, "window_size", 112);
        if window_size / spatial_merge_size / patch_size == 0 {
            return Err(err(format!("invalid vision window_size {window_size} for patch={patch_size}, merge={spatial_merge_size}")));
        }
        let fullatt_blocks = vc
            .get("fullatt_block_indexes")
            .and_then(Json::as_array)
            .map(|a| a.iter().filter_map(|x| x.as_i64().filter(|&v| v >= 0).map(|v| v as usize)).collect())
            .unwrap_or_else(|| vec![7, 15, 23, 31]);
        let min_pixels = pre.as_ref().map_or(451_584, |p| get_u(p, "min_pixels", 451_584));
        let max_pixels = pre.as_ref().map_or(451_584, |p| get_u(p, "max_pixels", 451_584));
        Ok(Self {
            depth: get_u(vc, "depth", 32),
            hidden,
            ff: get_u(vc, "intermediate_size", 3456),
            heads,
            head_dim,
            patch_size,
            temporal_patch_size: get_u(vc, "temporal_patch_size", 2),
            spatial_merge_size,
            window_size,
            out_hidden: get_u(vc, "out_hidden_size", 8192),
            llm_hidden: get_u(lc, "hidden_size", 2048),
            fullatt_blocks,
            min_pixels,
            max_pixels,
        })
    }
}

/// Exact `smart_resize` from `bailingmm_utils.py` / `image_processing_bailingmm2.py`.
pub fn smart_resize(h: usize, w: usize, factor: usize, min_pixels: usize, max_pixels: usize) -> Result<(usize, usize)> {
    if factor == 0 || h == 0 || w == 0 || max_pixels == 0 {
        return Err(err(format!("invalid smart_resize args: {w}x{h}, factor={factor}, max={max_pixels}")));
    }
    let area = h.checked_mul(w).ok_or_else(|| err("reference image area overflow"))?;
    let ratio = h.max(w) as f64 / h.min(w) as f64;
    if ratio > 200.0 {
        return Err(err(format!("reference image aspect ratio {ratio:.1} exceeds 200")));
    }
    let round_f = |v: f64| -> usize { ((v / factor as f64).round() as usize).max(1) * factor };
    let mut hb = round_f(h as f64);
    let mut wb = round_f(w as f64);
    if hb.saturating_mul(wb) > max_pixels {
        let beta = (area as f64 / max_pixels as f64).sqrt();
        hb = (((h as f64 / beta) / factor as f64).floor() as usize).max(1) * factor;
        wb = (((w as f64 / beta) / factor as f64).floor() as usize).max(1) * factor;
    } else if hb.saturating_mul(wb) < min_pixels {
        let beta = (min_pixels as f64 / area as f64).sqrt();
        hb = (((h as f64 * beta) / factor as f64).ceil() as usize).max(1) * factor;
        wb = (((w as f64 * beta) / factor as f64).ceil() as usize).max(1) * factor;
    }
    Ok((hb, wb))
}

fn read_tensor_bytes(idx: &StIndex, files: &[Arc<File>], name: &str) -> Result<(Dtype, Vec<usize>, Vec<u8>)> {
    let info = idx.get(name).ok_or_else(|| err(format!("missing tensor {name}")))?;
    let mut buf = vec![0u8; info.nbytes as usize];
    read_exact_at(&files[info.shard], &mut buf, info.start).map_err(candle_core::Error::wrap)?;
    Ok((info.dtype, info.shape.clone(), buf))
}

fn read_f32(idx: &StIndex, files: &[Arc<File>], name: &str) -> Result<Vec<f32>> {
    let (dt, _, raw) = read_tensor_bytes(idx, files, name)?;
    Ok(match dt {
        Dtype::F32 => raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
        Dtype::BF16 => raw.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect(),
        Dtype::F16 => raw.chunks_exact(2).map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
        other => return Err(err(format!("{name}: unsupported dtype {other:?}"))),
    })
}

fn upload_mat(idx: &StIndex, files: &[Arc<File>], gpu: &ggml_rs_wgpu::WgpuBackend, name: &str) -> Result<(DeviceVec, bool, usize, usize)> {
    let (dt, shape, raw) = read_tensor_bytes(idx, files, name)?;
    if shape.len() < 2 {
        return Err(err(format!("{name}: expected >=2D tensor, got {shape:?}")));
    }
    let n = shape[0];
    let k: usize = shape[1..].iter().copied().try_fold(1usize, usize::checked_mul)
        .ok_or_else(|| err(format!("{name}: shape overflow {shape:?}")))?;
    if n == 0 || k == 0 || k % 2 != 0 {
        return Err(err(format!("{name}: invalid matrix dims [{n}, {k}]")));
    }
    let (words, is_bf16) = match dt {
        Dtype::BF16 => match f16_words(&raw) {
            Some(w) => (w, false),
            None => {
                if raw.chunks_exact(2).any(|b| (u16::from_le_bytes([b[0], b[1]]) & 0x7f80) == 0x7f80) {
                    return Err(err(format!("{name}: contains non-finite bf16 weight")));
                }
                (
                    raw.chunks_exact(4)
                        .map(|b| f32::from_bits(u32::from_le_bytes([b[0], b[1], b[2], b[3]])))
                        .collect(),
                    true,
                )
            }
        },
        Dtype::F32 => {
            let vals: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            match f16_words_f32(&vals) {
                Some(w) => (w, false),
                None => {
                    if vals.iter().any(|v| !v.is_finite()) {
                        return Err(err(format!("{name}: contains non-finite f32 weight")));
                    }
                    (
                        vals.chunks_exact(2)
                            .map(|p| {
                                let lo = half::bf16::from_f32(p[0]).to_bits() as u32;
                                let hi = half::bf16::from_f32(p[1]).to_bits() as u32;
                                f32::from_bits(lo | (hi << 16))
                            })
                            .collect(),
                        true,
                    )
                }
            }
        }
        Dtype::F16 => (
            crate::common::webgpu_weights::f16_words_halves(&raw)
                .ok_or_else(|| err(format!("{name}: contains non-finite f16 weight")))?,
            false,
        ),
        other => return Err(err(format!("{name}: unsupported dtype {other:?}"))),
    };
    let v = gpu.vec(words.len());
    gpu.upload(&v, &words);
    Ok((v, is_bf16, n, k))
}

fn upload_vec(gpu: &ggml_rs_wgpu::WgpuBackend, vals: &[f32]) -> DeviceVec {
    let v = gpu.vec(vals.len().max(1));
    gpu.upload(&v, vals);
    v
}

struct Linear {
    w: DeviceVec,
    bf16: bool,
    b: Option<DeviceVec>,
    n: usize,
    k: usize,
}

impl Linear {
    fn load(idx: &StIndex, files: &[Arc<File>], gpu: &ggml_rs_wgpu::WgpuBackend, prefix: &str, bias: bool) -> Result<Self> {
        let (w, bf16, n, k) = upload_mat(idx, files, gpu, &format!("{prefix}.weight"))?;
        let b = if bias {
            Some(upload_vec(gpu, &read_f32(idx, files, &format!("{prefix}.bias"))?))
        } else {
            None
        };
        Ok(Self { w, bf16, b, n, k })
    }

    fn run(&self, r: &mut dyn ChainRecorder, x: &DeviceVec, y: &DeviceVec, rows: usize) {
        if self.bf16 {
            r.matmul_bf16_rows_f32(&self.w, self.n, self.k, x, y, rows);
        } else {
            r.matmul_f16_rows_ranged(&self.w, self.n, self.k, x, y, rows);
        }
        if let Some(b) = &self.b {
            r.add_bias_rows(y, b, rows, self.n);
        }
    }
}

/// Preprocess a single image to Qwen2.5-VL patch sequence `[grid_h * grid_w, 3 * t_patch * p * p]`
/// (grouped into `2x2` spatial-merge blocks as `image_processing_bailingmm2.py` does) and `grid_thw`.
fn preprocess_image(img: &DynamicImage, cfg: &VitConfig) -> Result<(Vec<f32>, [usize; 3])> {
    let factor = cfg.patch_size * cfg.spatial_merge_size;
    // Match `bailingmm_utils.py::fetch_image` (4*28^2..1024*28^2) then `BailingMM2ImageProcessor` (min/max_pixels).
    let (h0, w0) = (img.height() as usize, img.width() as usize);
    let (h1, w1) = smart_resize(h0, w0, factor, 4 * factor * factor, 1024 * factor * factor)?;
    // Composite RGBA over white for the 3-channel VLM vision encoder (matches qwen_image/reference.rs);
    // the VAE keeps full untouched 4-channel RGBA. For opaque images (a == 255), this is exact RGB.
    let rgba0 = img.to_rgba8();
    let mut rgb_raw = Vec::with_capacity(h0 * w0 * 3);
    for px in rgba0.pixels() {
        let a = px.0[3] as u32;
        if a == 255 {
            rgb_raw.extend_from_slice(&px.0[..3]);
        } else {
            let inv = 255 - a;
            for c in 0..3 {
                rgb_raw.push(((px.0[c] as u32 * a + 255 * inv + 127) / 255) as u8);
            }
        }
    }
    let rgb1 = image::RgbImage::from_raw(w0 as u32, h0 as u32, rgb_raw)
        .ok_or_else(|| err("failed to build RGB image for vision preprocessing"))?;
    let img1 = if (h1, w1) != (h0, w0) {
        image::imageops::resize(&rgb1, w1 as u32, h1 as u32, image::imageops::FilterType::CatmullRom)
    } else {
        rgb1
    };
    let (h2, w2) = smart_resize(h1, w1, factor, cfg.min_pixels, cfg.max_pixels)?;
    let rgb = if (h2, w2) != (h1, w1) {
        image::imageops::resize(&img1, w2 as u32, h2 as u32, image::imageops::FilterType::CatmullRom)
    } else {
        img1
    };
    let p = cfg.patch_size;
    let m = cfg.spatial_merge_size;
    let tp = cfg.temporal_patch_size;
    let gh = h2 / p;
    let gw = w2 / p;
    let patch_dim = 3 * tp * p * p;
    let mut patches = Vec::with_capacity(gh * gw * patch_dim);
    // Order: (gh/m, gw/m, m, m, c=3, tp=2, ph=p, pw=p), duplicating the single frame across `tp`.
    for by in 0..gh / m {
        for bx in 0..gw / m {
            for my in 0..m {
                for mx in 0..m {
                    let py0 = (by * m + my) * p;
                    let px0 = (bx * m + mx) * p;
                    for c in 0..3 {
                        for _t in 0..tp {
                            for dy in 0..p {
                                for dx in 0..p {
                                    let px = rgb.get_pixel((px0 + dx) as u32, (py0 + dy) as u32).0[c];
                                    patches.push((px as f32 / 255.0 - IMAGE_MEAN[c]) / IMAGE_STD[c]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((patches, [1, gh, gw]))
}

/// Encode reference image(s) through `vision.*` (`Qwen2_5_VisionTransformer`) + `linear_proj.*`
/// + per-token L2 normalization. Returns concatenated embeddings `[total_merged_tokens, llm_hidden]`
/// and per-image `grid_thw`.
pub fn encode_reference_images(
    mllm_dir: &Path,
    idx: &StIndex,
    files: &[Arc<File>],
    gpu: &ggml_rs_wgpu::WgpuBackend,
    images: &[DynamicImage],
) -> Result<(Vec<f32>, Vec<[usize; 3]>)> {
    if images.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let cfg = VitConfig::load(mllm_dir)?;
    let mut all_patches = Vec::new();
    let mut grids = Vec::with_capacity(images.len());
    for img in images {
        let (p, g) = preprocess_image(img, &cfg)?;
        all_patches.extend_from_slice(&p);
        grids.push(g);
    }
    let m = cfg.spatial_merge_size;
    let m2 = m * m;
    let seq_len: usize = grids.iter().map(|g| g[0] * g[1] * g[2]).sum();
    let patch_dim = 3 * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size;

    // 2D rotary embeddings per patch in spatial-merge order.
    let half_hd = cfg.head_dim / 2;
    let quarter = half_hd / 2;
    let inv_freq: Vec<f64> = (0..quarter)
        .map(|k| 1.0 / ROPE_THETA.powf((2 * k) as f64 / half_hd as f64))
        .collect();
    let mut freqs_raw: Vec<Vec<f32>> = Vec::with_capacity(seq_len);
    for &[gt, gh, gw] in &grids {
        for _ in 0..gt {
            for by in 0..gh / m {
                for bx in 0..gw / m {
                    for my in 0..m {
                        for mx in 0..m {
                            let hy = (by * m + my) as f64;
                            let wx = (bx * m + mx) as f64;
                            let mut row = Vec::with_capacity(cfg.head_dim);
                            for &f in &inv_freq {
                                let a = (hy * f) as f32;
                                row.push(a.sin());
                                row.push(a.cos());
                            }
                            for &f in &inv_freq {
                                let a = (wx * f) as f32;
                                row.push(a.sin());
                                row.push(a.cos());
                            }
                            freqs_raw.push(row);
                        }
                    }
                }
            }
        }
    }

    // Window permutation matching `Qwen2_5_VisionTransformer::get_window_index`.
    let vit_win = cfg.window_size / m / cfg.patch_size;
    let mut window_index: Vec<usize> = Vec::with_capacity(seq_len / m2);
    let mut cu_win: Vec<usize> = vec![0];
    let mut base_id = 0usize;
    for &[gt, gh, gw] in &grids {
        let (lh, lw) = (gh / m, gw / m);
        let pad_h = vit_win - (lh % vit_win);
        let pad_w = vit_win - (lw % vit_win);
        let nwh = (lh + pad_h) / vit_win;
        let nww = (lw + pad_w) / vit_win;
        for t in 0..gt {
            for wh in 0..nwh {
                for ww in 0..nww {
                    let mut cnt = 0usize;
                    for dy in 0..vit_win {
                        let r = wh * vit_win + dy;
                        if r >= lh {
                            continue;
                        }
                        for dx in 0..vit_win {
                            let c = ww * vit_win + dx;
                            if c >= lw {
                                continue;
                            }
                            window_index.push(base_id + t * lh * lw + r * lw + c);
                            cnt += 1;
                        }
                    }
                    if cnt > 0 {
                        cu_win.push(*cu_win.last().unwrap() + cnt * m2);
                    }
                }
            }
        }
        base_id += gt * lh * lw;
    }
    let mut cu_full: Vec<usize> = vec![0];
    for &[gt, gh, gw] in &grids {
        for _ in 0..gt {
            cu_full.push(*cu_full.last().unwrap() + gh * gw);
        }
    }

    // Permute patches and RoPE table into window order on the host.
    let mut perm_patches = Vec::with_capacity(all_patches.len());
    let mut rope_table = Vec::with_capacity(seq_len * cfg.head_dim);
    for &wi in &window_index {
        for sub in 0..m2 {
            let p_idx = wi * m2 + sub;
            perm_patches.extend_from_slice(&all_patches[p_idx * patch_dim..(p_idx + 1) * patch_dim]);
            rope_table.extend_from_slice(&freqs_raw[p_idx]);
        }
    }

    let d = cfg.hidden;
    let ff = cfg.ff;
    let hd = cfg.head_dim;
    let heads = cfg.heads;
    let scale = 1.0 / (hd as f32).sqrt();

    let patch_lin = Linear::load(idx, files, gpu, "vision.patch_embed.proj", false)?;
    let pv = upload_vec(gpu, &perm_patches);
    let x = gpu.vec(seq_len * d);
    {
        let mut rec = gpu.begin();
        rec.keep_groups(false);
        patch_lin.run(rec.as_mut(), &pv, &x, seq_len);
        rec.finish();
    }
    drop((patch_lin, pv));

    let rope_dev = upload_vec(gpu, &rope_table);
    let norm = gpu.vec(seq_len * d);
    let qkv = gpu.vec(seq_len * 3 * d);
    let q = gpu.vec(seq_len * d);
    let k_tmp = gpu.vec(seq_len * d);
    let v_tmp = gpu.vec(seq_len * d);
    let kv = gpu.vec(seq_len * 2 * d);
    let att_out = gpu.vec(seq_len * d);
    let max_seg = cu_full
        .windows(2)
        .chain(cu_win.windows(2))
        .map(|w| w[1] - w[0])
        .max()
        .unwrap_or(1);
    // Size `seg_att` across every segment length because `attention_rows_full_out_len` is non-monotonic at `rows = 16`.
    let seg_att_len = cu_full
        .windows(2)
        .chain(cu_win.windows(2))
        .map(|w| w[1] - w[0])
        .filter(|&sl| sl > 0)
        .map(|sl| gpu.attention_rows_full_out_len(sl, heads, hd, sl))
        .max()
        .unwrap_or(1);
    let seg_q = gpu.vec(max_seg * d);
    let seg_kv = gpu.vec(max_seg * 2 * d);
    let seg_att = gpu.vec(seg_att_len);
    let o = gpu.vec(seq_len * d);
    let gate = gpu.vec(seq_len * ff);
    let up = gpu.vec(seq_len * ff);
    let fused_ff = gpu.vec(seq_len * 2 * ff);
    let act_ff = gpu.vec(seq_len * ff);

    // Stream each of the 32 vision blocks one at a time.
    for i in 0..cfg.depth {
        let p = format!("vision.blocks.{i}");
        let n1 = upload_vec(gpu, &read_f32(idx, files, &format!("{p}.norm1.weight"))?);
        let n2 = upload_vec(gpu, &read_f32(idx, files, &format!("{p}.norm2.weight"))?);
        let w_qkv = Linear::load(idx, files, gpu, &format!("{p}.attn.qkv"), true)?;
        let w_proj = Linear::load(idx, files, gpu, &format!("{p}.attn.proj"), true)?;
        let w_gate = Linear::load(idx, files, gpu, &format!("{p}.mlp.gate_proj"), true)?;
        let w_up = Linear::load(idx, files, gpu, &format!("{p}.mlp.up_proj"), true)?;
        let w_down = Linear::load(idx, files, gpu, &format!("{p}.mlp.down_proj"), true)?;

        let segs = if cfg.fullatt_blocks.contains(&i) { &cu_full } else { &cu_win };
        let mut rec = gpu.begin();
        rec.keep_groups(false);
        let r = rec.as_mut();
        r.rmsnorm_rows(&x, &n1, &norm, seq_len, EPS);
        w_qkv.run(r, &norm, &qkv, seq_len);
        r.copy_cols(&qkv, &q, seq_len, d, 3 * d, 0);
        r.copy_cols(&qkv, &k_tmp, seq_len, d, 3 * d, d);
        r.copy_cols(&qkv, &v_tmp, seq_len, d, 3 * d, 2 * d);
        r.rope_rows(&q, seq_len, heads, hd, &rope_dev, true);
        r.rope_rows(&k_tmp, seq_len, heads, hd, &rope_dev, true);
        r.store_rows(&k_tmp, &kv, seq_len, d, 0, 2 * d, 0);
        r.store_rows(&v_tmp, &kv, seq_len, d, 0, 2 * d, d);

        for win in segs.windows(2) {
            let (s0, s1) = (win[0], win[1]);
            let sl = s1 - s0;
            if sl == 0 {
                continue;
            }
            r.copy(&q, s0 * d, &seg_q, 0, sl * d);
            r.copy(&kv, s0 * 2 * d, &seg_kv, 0, sl * 2 * d);
            r.attention_rows_full(&seg_q, &seg_kv, &seg_att, sl, heads, heads, hd, sl, scale);
            r.copy(&seg_att, 0, &att_out, s0 * d, sl * d);
        }
        w_proj.run(r, &att_out, &o, seq_len);
        r.add(&x, &o);

        r.rmsnorm_rows(&x, &n2, &norm, seq_len, EPS);
        w_gate.run(r, &norm, &gate, seq_len);
        w_up.run(r, &norm, &up, seq_len);
        r.store_rows(&gate, &fused_ff, seq_len, ff, 0, 2 * ff, 0);
        r.store_rows(&up, &fused_ff, seq_len, ff, 0, 2 * ff, ff);
        r.silu_mul_split_rows(&fused_ff, &act_ff, seq_len);
        w_down.run(r, &act_ff, &o, seq_len);
        r.add(&x, &o);
        rec.finish();
    }
    drop((rope_dev, norm, qkv, q, k_tmp, v_tmp, kv, att_out, seg_q, seg_kv, seg_att, o, gate, up, fused_ff, act_ff));

    // Patch merger + reverse window permutation + `linear_proj` (2-layer GELU MLP) + L2 norm.
    let merged_tokens = seq_len / m2;
    let merged_dim = d * m2;
    let ln_q = upload_vec(gpu, &read_f32(idx, files, "vision.merger.ln_q.weight")?);
    let m0 = Linear::load(idx, files, gpu, "vision.merger.mlp.0", true)?;
    let m2_lin = Linear::load(idx, files, gpu, "vision.merger.mlp.2", true)?;
    let lp0 = Linear::load(idx, files, gpu, "linear_proj.0", true)?;
    let lp2 = Linear::load(idx, files, gpu, "linear_proj.2", true)?;

    let xn = gpu.vec(seq_len * d);
    let mh = gpu.vec(merged_tokens * merged_dim);
    let ma = gpu.vec(merged_tokens * merged_dim);
    let mo = gpu.vec(merged_tokens * cfg.out_hidden);
    let lh = gpu.vec(merged_tokens * cfg.llm_hidden);
    let la = gpu.vec(merged_tokens * cfg.llm_hidden);
    let lo = gpu.vec(merged_tokens * cfg.llm_hidden);
    let mut rec = gpu.begin();
    rec.keep_groups(false);
    let r = rec.as_mut();
    r.rmsnorm_rows(&x, &ln_q, &xn, seq_len, EPS);
    m0.run(r, &xn, &mh, merged_tokens);
    r.gelu_erf(&mh, &ma, merged_tokens * merged_dim);
    m2_lin.run(r, &ma, &mo, merged_tokens);
    lp0.run(r, &mo, &lh, merged_tokens);
    r.gelu_erf(&lh, &la, merged_tokens * cfg.llm_hidden);
    lp2.run(r, &la, &lo, merged_tokens);
    r.read(&lo);
    let projected_perm = rec.finish().pop().ok_or_else(|| err("failed to read vision features"))?;
    drop(x);
    gpu.release_cached();

    // Un-permute back to raster spatial-merge order and L2-normalize each token (`extract_image_feature`).
    let mut out = vec![0f32; merged_tokens * cfg.llm_hidden];
    for (perm_i, &orig_i) in window_index.iter().enumerate() {
        let src = &projected_perm[perm_i * cfg.llm_hidden..(perm_i + 1) * cfg.llm_hidden];
        let dst = &mut out[orig_i * cfg.llm_hidden..(orig_i + 1) * cfg.llm_hidden];
        let l2 = src.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt().max(1e-12);
        let inv = (1.0 / l2) as f32;
        for (o, &v) in dst.iter_mut().zip(src) {
            *o = v * inv;
        }
    }
    Ok((out, grids))
}
