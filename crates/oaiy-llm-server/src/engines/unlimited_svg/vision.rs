//! DeepEncoder vision tower for `baidu/Unlimited-SVG` (DeepSeek-OCR architecture):
//!
//! ```text
//! RGB image -> EXIF transpose -> flatten alpha onto white -> bicubic pad to side×side (2048×2048, gray 127)
//!           -> normalize (px/255 - 0.5)/0.5 (BF16)
//!           -> SAM-ViT-B (patch 16 -> 128×128, 12 blocks: 8 window-14 + 4 global at [2,5,8,11],
//!                         decomposed 2D relative positional bias, exact GELU)
//!           -> neck (1×1 768->256, LN2d, 3×3 256->256, LN2d)
//!           -> net_2 (3×3 stride-2 256->512 -> 64×64) -> net_3 (3×3 stride-2 512->1024 -> 32×32 = 1024 tokens)
//!           -> CLIP-L-14-224 (prepends CLS, adds bicubic-AA pos_embed 16×16->32×32, pre-LN 1e-5,
//!                             24 Pre-LN bidirectional ViT blocks with quick_gelu, drops CLS -> 1024×1024)
//!           -> concat([CLIP, SAM], dim=-1) -> 1024×2048
//!           -> Linear(2048 -> 1280, bias=True)
//!           -> append image_newline to each of the 32 rows -> 1056×1280
//!           -> append view_seperator -> 1057×1280
//! ```

use std::sync::Arc;

use ggml_rs::chain::{DeviceChain, DeviceVec, RowNorm};
use ggml_rs::Backend;
use oaiy_engine::formats::{bf16_to_f32, f32_to_bf16};
use oaiy_engine::safetensors::{Dtype, StIndex};
use oaiy_engine::{Error, Result};
use rayon::prelude::*;

/// Default global canvas size used by `baidu/Unlimited-SVG` (`README.md`).
pub const DEFAULT_IMAGE_SIZE: usize = 2048;
/// Default patch size of `sam_vit_b`.
pub const PATCH_SIZE: usize = 16;
/// Downsample factor from SAM patch grid (`net_2` stride 2 × `net_3` stride 2).
pub const DOWNSAMPLE: usize = 4;
/// SAM window attention size (`deepencoder.py`).
const SAM_WINDOW: usize = 14;
/// Global attention layer indices inside SAM-ViT-B.
const SAM_GLOBAL: [usize; 4] = [2, 5, 8, 11];
const SAM_EPS: f32 = 1e-6;
const CLIP_EPS: f32 = 1e-5;

/// Number of soft vision tokens produced for a `side × side` global image (`32 * 33 + 1 = 1057` for 2048).
pub fn num_image_tokens(side: usize) -> usize {
    let q = (side / PATCH_SIZE).div_ceil(DOWNSAMPLE);
    q * (q + 1) + 1
}

/// Raw BF16 matrix `[n, k]` stored on GPU when WebGPU is active, plus optional CPU copy for fallback.
pub(super) struct Bf16Mat {
    pub n: usize,
    pub k: usize,
    pub gpu: Option<DeviceVec>,
    cpu: Vec<u16>,
}

impl Bf16Mat {
    pub(super) fn from_bf16_bytes(backend: &dyn Backend, bytes: Vec<u8>, n: usize, k: usize) -> Result<Self> {
        if bytes.len() != n * k * 2 {
            return Err(Error::Format(format!("BF16 matrix byte mismatch: {} for [{n}, {k}]", bytes.len())));
        }
        let gpu = upload_bf16(backend, &bytes);
        let cpu = if gpu.is_some() {
            Vec::new()
        } else {
            bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
        };
        Ok(Self { n, k, gpu, cpu })
    }

    pub(super) fn from_st(backend: &dyn Backend, idx: &StIndex, name: &str, n: usize, k: usize) -> Result<Self> {
        let info = idx.info(name)?;
        let numel: usize = info.shape.iter().product();
        if numel != n * k {
            return Err(Error::Format(format!("{name}: shape {:?}, expected {n}x{k}", info.shape)));
        }
        let bytes = if info.dtype == Dtype::BF16 {
            idx.read(name)?
        } else {
            let f = idx.read_f32(name)?;
            f32_to_bf16_bytes(&f)
        };
        Self::from_bf16_bytes(backend, bytes, n, k)
    }

    pub(super) fn cpu_matmul(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let (n, k) = (self.n, self.k);
        let mut out = vec![0.0f32; rows * n];
        out.par_chunks_exact_mut(n).enumerate().for_each(|(r, dst)| {
            let xr = &x[r * k..(r + 1) * k];
            for o in 0..n {
                let wr = &self.cpu[o * k..(o + 1) * k];
                let mut acc = 0.0f32;
                for c in 0..k {
                    acc += bf16_to_f32(wr[c]) * xr[c];
                }
                dst[o] = acc;
            }
        });
        out
    }
}

pub(super) fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

pub(super) fn upload_bf16(backend: &dyn Backend, bytes: &[u8]) -> Option<DeviceVec> {
    #[cfg(feature = "webgpu")]
    if let Some(wb) = backend.as_any().downcast_ref::<ggml_rs_wgpu::WgpuBackend>() {
        if bytes.len() >= 4 && bytes.len() % 4 == 0 {
            return Some(wb.vec_of_bytes(bytes));
        }
    }
    #[cfg(not(feature = "webgpu"))]
    let _ = (backend, bytes);
    None
}

fn upload_f32(chain: &dyn DeviceChain, vals: &[f32]) -> DeviceVec {
    let dv = chain.vec(vals.len());
    chain.upload(&dv, vals);
    dv
}

fn upload_ln(chain: &dyn DeviceChain, w: &[f32], b: &[f32]) -> DeviceVec {
    // `ChainRecorder::norm_mod_rows` applies `(1 + scale) * norm(x) + shift`.
    let mut mods = Vec::with_capacity(w.len() + b.len());
    mods.extend(w.iter().map(|&v| v - 1.0));
    mods.extend_from_slice(b);
    upload_f32(chain, &mods)
}

/// Read a 2D `3×3` conv weight `[cout, cin, 3, 3]` and transpose to `[cout, 9 * cin]` (`(ky, kx, ic)` inner order)
/// so HWC im2col is 9 contiguous slices of `cin` floats per pixel.
fn load_conv3x3_hwc(backend: &dyn Backend, idx: &StIndex, name: &str, cout: usize, cin: usize) -> Result<Bf16Mat> {
    let info = idx.info(name)?;
    if info.shape != [cout, cin, 3, 3] {
        return Err(Error::Format(format!("{name}: shape {:?}, expected [{cout}, {cin}, 3, 3]", info.shape)));
    }
    let src = idx.read_f32(name)?;
    let mut reordered = vec![0u8; cout * 9 * cin * 2];
    for oc in 0..cout {
        for ky in 0..3 {
            for kx in 0..3 {
                let kslot = ky * 3 + kx;
                let dst_base = (oc * 9 + kslot) * cin;
                for ic in 0..cin {
                    let v = src[((oc * cin + ic) * 3 + ky) * 3 + kx];
                    let b = f32_to_bf16(v).to_le_bytes();
                    let at = (dst_base + ic) * 2;
                    reordered[at] = b[0];
                    reordered[at + 1] = b[1];
                }
            }
        }
    }
    Bf16Mat::from_bf16_bytes(backend, reordered, cout, 9 * cin)
}

/// Decode raw image bytes (PNG/JPEG/WebP), honor EXIF orientation, composite alpha onto white,
/// bicubic-pad onto `(side, side)` with gray `(127, 127, 127)` (`ImageOps.pad`), and normalize to
/// BF16-rounded CHW `[3, side, side]` in `[-1, 1]`.
pub fn preprocess_image_bytes(bytes: &[u8], side: usize) -> std::result::Result<Vec<f32>, String> {
    use image::{ImageDecoder, ImageReader};
    if side == 0 || side % (PATCH_SIZE * DOWNSAMPLE) != 0 {
        return Err(format!("Unlimited-SVG image size {side} must be a positive multiple of {}", PATCH_SIZE * DOWNSAMPLE));
    }
    let reader = ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("image format: {e}"))?;
    let mut decoder = reader.into_decoder().map_err(|e| format!("image decode: {e}"))?;
    let (dw, dh) = decoder.dimensions();
    if dw == 0 || dh == 0 || (dw as u64).saturating_mul(dh as u64) > oaiy_image::MAX_PIXELS as u64 {
        return Err(format!("image dimensions {dw}x{dh} exceed limit"));
    }
    let orient = decoder.orientation().unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut dyn_img = image::DynamicImage::from_decoder(decoder).map_err(|e| format!("image decode: {e}"))?;
    dyn_img.apply_orientation(orient);

    // Flatten transparent pixels onto white (matching `README.md::flatten_alpha`).
    let rgba = dyn_img.to_rgba8();
    let (w, h) = (rgba.width() as usize, rgba.height() as usize);
    let mut rgb = Vec::with_capacity(w * h * 3);
    for px in rgba.pixels() {
        let [r, g, b, a] = px.0;
        if a == 255 {
            rgb.extend_from_slice(&[r, g, b]);
        } else if a == 0 {
            rgb.extend_from_slice(&[255, 255, 255]);
        } else {
            let af = a as u32;
            let inv = 255 - af;
            rgb.push(((r as u32 * af + 255 * inv + 127) / 255) as u8);
            rgb.push(((g as u32 * af + 255 * inv + 127) / 255) as u8);
            rgb.push(((b as u32 * af + 255 * inv + 127) / 255) as u8);
        }
    }
    let img = oaiy_image::Image { width: w, height: h, rgb };
    let padded = if w == side && h == side {
        img
    } else {
        oaiy_image::resize::pad(&img, side, side, [127, 127, 127])
    };
    let npix = side * side;
    let mut chw = vec![0.0f32; 3 * npix];
    let (rc, rest) = chw.split_at_mut(npix);
    let (gc, bc) = rest.split_at_mut(npix);
    // `transforms.ToTensor()` -> `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))` -> `.to(torch.bfloat16)`
    let lut: [f32; 256] = std::array::from_fn(|v| {
        let f = (v as f32 / 255.0 - 0.5) / 0.5;
        bf16_to_f32(f32_to_bf16(f))
    });
    for i in 0..npix {
        let b3 = i * 3;
        rc[i] = lut[padded.rgb[b3] as usize];
        gc[i] = lut[padded.rgb[b3 + 1] as usize];
        bc[i] = lut[padded.rgb[b3 + 2] as usize];
    }
    Ok(chw)
}

/// Pillow / PyTorch `bicubic` with `antialias=True` (`a = -0.5`) weight kernel.
fn cubic_aa_weight(x: f64) -> f64 {
    const A: f64 = -0.5;
    let ax = x.abs();
    if ax < 1.0 {
        ((A + 2.0) * ax - (A + 3.0)) * ax * ax + 1.0
    } else if ax < 2.0 {
        (((ax - 5.0) * ax + 8.0) * ax - 4.0) * A
    } else {
        0.0
    }
}

fn build_cubic_aa_table(src_len: usize, dst_len: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = src_len as f64 / dst_len as f64;
    let support = if scale > 1.0 { 2.0 * scale } else { 2.0 };
    let inv_scale = if scale > 1.0 { 1.0 / scale } else { 1.0 };
    (0..dst_len)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5).floor() as isize).max(0) as usize;
            let xmax = ((center + support + 0.5).floor() as isize).min(src_len as isize) as usize;
            let mut ws = Vec::with_capacity(xmax.saturating_sub(xmin));
            let mut sum = 0.0f64;
            for x in xmin..xmax {
                let w = cubic_aa_weight(((x as f64 + 0.5) - center) * inv_scale);
                ws.push(w);
                sum += w;
            }
            let norm: Vec<f32> = if sum != 0.0 {
                ws.into_iter().map(|w| (w / sum) as f32).collect()
            } else {
                vec![0.0; ws.len()]
            };
            (xmin, norm)
        })
        .collect()
}

/// Exact PyTorch `F.interpolate(..., mode='bicubic', antialias=True, align_corners=False)` on HWC `[sh, sw, c]`.
pub(crate) fn interpolate_bicubic_aa_2d(src: &[f32], sh: usize, sw: usize, c: usize, th: usize, tw: usize) -> Vec<f32> {
    if sh == th && sw == tw {
        return src.to_vec();
    }
    let tx = build_cubic_aa_table(sw, tw);
    let ty = build_cubic_aa_table(sh, th);
    // Horizontal pass: [sh, tw, c]
    let mut tmp = vec![0.0f32; sh * tw * c];
    for y in 0..sh {
        for x in 0..tw {
            let (xmin, ref ws) = tx[x];
            let dst = &mut tmp[(y * tw + x) * c..(y * tw + x + 1) * c];
            for (k, &w) in ws.iter().enumerate() {
                if w == 0.0 {
                    continue;
                }
                let s = &src[(y * sw + xmin + k) * c..(y * sw + xmin + k + 1) * c];
                for ch in 0..c {
                    dst[ch] += w * s[ch];
                }
            }
        }
    }
    // Vertical pass: [th, tw, c]
    let mut out = vec![0.0f32; th * tw * c];
    for y in 0..th {
        let (ymin, ref ws) = ty[y];
        for x in 0..tw {
            let dst = &mut out[(y * tw + x) * c..(y * tw + x + 1) * c];
            for (k, &w) in ws.iter().enumerate() {
                if w == 0.0 {
                    continue;
                }
                let s = &tmp[((ymin + k) * tw + x) * c..((ymin + k) * tw + x + 1) * c];
                for ch in 0..c {
                    dst[ch] += w * s[ch];
                }
            }
        }
    }
    out
}

/// Exact PyTorch `F.interpolate(..., mode='linear', align_corners=False)` on `[slen, c]`.
pub(crate) fn interpolate_linear_1d(src: &[f32], slen: usize, c: usize, tlen: usize) -> Vec<f32> {
    if slen == tlen {
        return src.to_vec();
    }
    let mut out = vec![0.0f32; tlen * c];
    for i in 0..tlen {
        let coord = (((i as f64 + 0.5) * slen as f64 / tlen as f64) - 0.5)
            .clamp(0.0, (slen - 1) as f64);
        let i0 = coord.floor() as usize;
        let i1 = (i0 + 1).min(slen - 1);
        let w1 = (coord - i0 as f64) as f32;
        let w0 = 1.0 - w1;
        let s0 = &src[i0 * c..(i0 + 1) * c];
        let s1 = &src[i1 * c..(i1 + 1) * c];
        let dst = &mut out[i * c..(i + 1) * c];
        for ch in 0..c {
            dst[ch] = bf16_to_f32(f32_to_bf16(s0[ch] * w0 + s1[ch] * w1));
        }
    }
    out
}

struct SamBlock {
    window_size: usize,
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    norm1_gpu: Option<DeviceVec>,
    qkv_w: Bf16Mat,
    qkv_b: Vec<f32>,
    qkv_b_gpu: Option<DeviceVec>,
    rel_pos_h: Vec<f32>,
    rel_pos_w: Vec<f32>,
    rel_len: usize,
    proj_w: Bf16Mat,
    proj_b: Vec<f32>,
    proj_b_gpu: Option<DeviceVec>,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    norm2_gpu: Option<DeviceVec>,
    lin1_w: Bf16Mat,
    lin1_b: Vec<f32>,
    lin1_b_gpu: Option<DeviceVec>,
    lin2_w: Bf16Mat,
    lin2_b: Vec<f32>,
    lin2_b_gpu: Option<DeviceVec>,
}

struct ClipLayer {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    ln1_gpu: Option<DeviceVec>,
    q_w: Bf16Mat,
    k_w: Bf16Mat,
    v_w: Bf16Mat,
    q_b: Vec<f32>,
    k_b: Vec<f32>,
    v_b: Vec<f32>,
    q_b_gpu: Option<DeviceVec>,
    k_b_gpu: Option<DeviceVec>,
    v_b_gpu: Option<DeviceVec>,
    o_w: Bf16Mat,
    o_b: Vec<f32>,
    o_b_gpu: Option<DeviceVec>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    ln2_gpu: Option<DeviceVec>,
    fc1_w: Bf16Mat,
    fc1_b: Vec<f32>,
    fc1_b_gpu: Option<DeviceVec>,
    fc2_w: Bf16Mat,
    fc2_b: Vec<f32>,
    fc2_b_gpu: Option<DeviceVec>,
}

pub struct DeepEncoder {
    backend: Arc<dyn Backend>,
    // SAM-ViT-B (embed=768, depth=12, heads=12, hd=64, mlp=3072)
    sam_dim: usize,
    sam_heads: usize,
    sam_hd: usize,
    sam_mlp: usize,
    sam_pos_grid: usize,
    sam_patch_w: Bf16Mat,
    sam_patch_b: Vec<f32>,
    sam_pos_embed: Vec<f32>,
    sam_blocks: Vec<SamBlock>,
    neck0_w: Bf16Mat,
    neck1_w: Vec<f32>,
    neck1_b: Vec<f32>,
    neck2_w: Bf16Mat,
    neck3_w: Vec<f32>,
    neck3_b: Vec<f32>,
    net2_w: Bf16Mat,
    net3_w: Bf16Mat,
    // CLIP-L-14-224 (embed=1024, depth=24, heads=16, hd=64, mlp=4096)
    clip_dim: usize,
    clip_heads: usize,
    clip_hd: usize,
    clip_mlp: usize,
    clip_pos_grid: usize,
    clip_cls: Vec<f32>,
    clip_pos_embed: Vec<f32>,
    clip_pre_ln_w: Vec<f32>,
    clip_pre_ln_b: Vec<f32>,
    clip_pre_ln_gpu: Option<DeviceVec>,
    clip_layers: Vec<ClipLayer>,
    // Projector & layout delimiters
    out_dim: usize,
    proj_w: Bf16Mat,
    proj_b: Vec<f32>,
    image_newline: Vec<f32>,
    view_seperator: Vec<f32>,
}

impl DeepEncoder {
    pub fn load(idx: &StIndex, backend: Arc<dyn Backend>, out_dim: usize) -> Result<Self> {
        let b = backend.as_ref();
        let chain = b.chain();
        let up_v = |v: &[f32]| chain.map(|c| upload_f32(c, v));
        let up_ln_opt = |w: &[f32], bi: &[f32]| chain.map(|c| upload_ln(c, w, bi));

        let (sam_dim, sam_heads, sam_hd, sam_mlp, sam_depth) = (768, 12, 64, 3072, 12);
        let sam_patch_w = Bf16Mat::from_st(b, idx, "model.sam_model.patch_embed.proj.weight", sam_dim, 3 * PATCH_SIZE * PATCH_SIZE)?;
        let sam_patch_b = idx.read_f32("model.sam_model.patch_embed.proj.bias")?;
        let pos_info = idx.info("model.sam_model.pos_embed")?;
        if pos_info.shape.len() != 4 || pos_info.shape[0] != 1 || pos_info.shape[1] != pos_info.shape[2] || pos_info.shape[3] != sam_dim {
            return Err(Error::Format(format!("unexpected sam pos_embed shape {:?}", pos_info.shape)));
        }
        let sam_pos_grid = pos_info.shape[1];
        let sam_pos_embed = idx.read_f32("model.sam_model.pos_embed")?;

        let mut sam_blocks = Vec::with_capacity(sam_depth);
        for i in 0..sam_depth {
            let p = format!("model.sam_model.blocks.{i}");
            let window_size = if SAM_GLOBAL.contains(&i) { 0 } else { SAM_WINDOW };
            let norm1_w = idx.read_f32(&format!("{p}.norm1.weight"))?;
            let norm1_b = idx.read_f32(&format!("{p}.norm1.bias"))?;
            let qkv_b = idx.read_f32(&format!("{p}.attn.qkv.bias"))?;
            let rel_info = idx.info(&format!("{p}.attn.rel_pos_h"))?;
            if rel_info.shape.len() != 2 || rel_info.shape[1] != sam_hd {
                return Err(Error::Format(format!("{p}.attn.rel_pos_h: unexpected shape {:?}", rel_info.shape)));
            }
            let rel_len = rel_info.shape[0];
            let rel_pos_h = idx.read_f32(&format!("{p}.attn.rel_pos_h"))?;
            let rel_pos_w = idx.read_f32(&format!("{p}.attn.rel_pos_w"))?;
            let proj_b = idx.read_f32(&format!("{p}.attn.proj.bias"))?;
            let norm2_w = idx.read_f32(&format!("{p}.norm2.weight"))?;
            let norm2_b = idx.read_f32(&format!("{p}.norm2.bias"))?;
            let lin1_b = idx.read_f32(&format!("{p}.mlp.lin1.bias"))?;
            let lin2_b = idx.read_f32(&format!("{p}.mlp.lin2.bias"))?;
            sam_blocks.push(SamBlock {
                window_size,
                norm1_gpu: up_ln_opt(&norm1_w, &norm1_b),
                norm1_w,
                norm1_b,
                qkv_w: Bf16Mat::from_st(b, idx, &format!("{p}.attn.qkv.weight"), 3 * sam_dim, sam_dim)?,
                qkv_b_gpu: up_v(&qkv_b),
                qkv_b,
                rel_pos_h,
                rel_pos_w,
                rel_len,
                proj_w: Bf16Mat::from_st(b, idx, &format!("{p}.attn.proj.weight"), sam_dim, sam_dim)?,
                proj_b_gpu: up_v(&proj_b),
                proj_b,
                norm2_gpu: up_ln_opt(&norm2_w, &norm2_b),
                norm2_w,
                norm2_b,
                lin1_w: Bf16Mat::from_st(b, idx, &format!("{p}.mlp.lin1.weight"), sam_mlp, sam_dim)?,
                lin1_b_gpu: up_v(&lin1_b),
                lin1_b,
                lin2_w: Bf16Mat::from_st(b, idx, &format!("{p}.mlp.lin2.weight"), sam_dim, sam_mlp)?,
                lin2_b_gpu: up_v(&lin2_b),
                lin2_b,
            });
        }
        let neck0_w = Bf16Mat::from_st(b, idx, "model.sam_model.neck.0.weight", 256, sam_dim)?;
        let neck1_w = idx.read_f32("model.sam_model.neck.1.weight")?;
        let neck1_b = idx.read_f32("model.sam_model.neck.1.bias")?;
        let neck2_w = load_conv3x3_hwc(b, idx, "model.sam_model.neck.2.weight", 256, 256)?;
        let neck3_w = idx.read_f32("model.sam_model.neck.3.weight")?;
        let neck3_b = idx.read_f32("model.sam_model.neck.3.bias")?;
        let net2_w = load_conv3x3_hwc(b, idx, "model.sam_model.net_2.weight", 512, 256)?;
        let net3_w = load_conv3x3_hwc(b, idx, "model.sam_model.net_3.weight", 1024, 512)?;

        let (clip_dim, clip_heads, clip_hd, clip_mlp, clip_depth) = (1024, 16, 64, 4096, 24);
        let clip_cls = idx.read_f32("model.vision_model.embeddings.class_embedding")?;
        let cpos_info = idx.info("model.vision_model.embeddings.position_embedding.weight")?;
        if cpos_info.shape.len() != 2 || cpos_info.shape[1] != clip_dim || cpos_info.shape[0] < 2 {
            return Err(Error::Format(format!("unexpected clip pos_embed shape {:?}", cpos_info.shape)));
        }
        let clip_pos_grid = ((cpos_info.shape[0] - 1) as f64).sqrt().round() as usize;
        if clip_pos_grid * clip_pos_grid + 1 != cpos_info.shape[0] {
            return Err(Error::Format(format!("non-square clip pos_embed {}", cpos_info.shape[0])));
        }
        let clip_pos_embed = idx.read_f32("model.vision_model.embeddings.position_embedding.weight")?;
        let clip_pre_ln_w = idx.read_f32("model.vision_model.pre_layrnorm.weight")?;
        let clip_pre_ln_b = idx.read_f32("model.vision_model.pre_layrnorm.bias")?;
        let clip_pre_ln_gpu = up_ln_opt(&clip_pre_ln_w, &clip_pre_ln_b);

        let mut clip_layers = Vec::with_capacity(clip_depth);
        for i in 0..clip_depth {
            let p = format!("model.vision_model.transformer.layers.{i}");
            let ln1_w = idx.read_f32(&format!("{p}.layer_norm1.weight"))?;
            let ln1_b = idx.read_f32(&format!("{p}.layer_norm1.bias"))?;
            let qkv_info = idx.info(&format!("{p}.self_attn.qkv_proj.weight"))?;
            if qkv_info.shape != [3 * clip_dim, clip_dim] {
                return Err(Error::Format(format!("{p}.self_attn.qkv_proj.weight: bad shape {:?}", qkv_info.shape)));
            }
            let qkv_bytes = if qkv_info.dtype == Dtype::BF16 {
                idx.read(&format!("{p}.self_attn.qkv_proj.weight"))?
            } else {
                f32_to_bf16_bytes(&idx.read_f32(&format!("{p}.self_attn.qkv_proj.weight"))?)
            };
            let part = clip_dim * clip_dim * 2;
            let q_w = Bf16Mat::from_bf16_bytes(b, qkv_bytes[..part].to_vec(), clip_dim, clip_dim)?;
            let k_w = Bf16Mat::from_bf16_bytes(b, qkv_bytes[part..2 * part].to_vec(), clip_dim, clip_dim)?;
            let v_w = Bf16Mat::from_bf16_bytes(b, qkv_bytes[2 * part..3 * part].to_vec(), clip_dim, clip_dim)?;
            let qkv_b = idx.read_f32(&format!("{p}.self_attn.qkv_proj.bias"))?;
            let q_b = qkv_b[..clip_dim].to_vec();
            let k_b = qkv_b[clip_dim..2 * clip_dim].to_vec();
            let v_b = qkv_b[2 * clip_dim..3 * clip_dim].to_vec();
            let o_b = idx.read_f32(&format!("{p}.self_attn.out_proj.bias"))?;
            let ln2_w = idx.read_f32(&format!("{p}.layer_norm2.weight"))?;
            let ln2_b = idx.read_f32(&format!("{p}.layer_norm2.bias"))?;
            let fc1_b = idx.read_f32(&format!("{p}.mlp.fc1.bias"))?;
            let fc2_b = idx.read_f32(&format!("{p}.mlp.fc2.bias"))?;
            clip_layers.push(ClipLayer {
                ln1_gpu: up_ln_opt(&ln1_w, &ln1_b),
                ln1_w,
                ln1_b,
                q_w,
                k_w,
                v_w,
                q_b_gpu: up_v(&q_b),
                k_b_gpu: up_v(&k_b),
                v_b_gpu: up_v(&v_b),
                q_b,
                k_b,
                v_b,
                o_w: Bf16Mat::from_st(b, idx, &format!("{p}.self_attn.out_proj.weight"), clip_dim, clip_dim)?,
                o_b_gpu: up_v(&o_b),
                o_b,
                ln2_gpu: up_ln_opt(&ln2_w, &ln2_b),
                ln2_w,
                ln2_b,
                fc1_w: Bf16Mat::from_st(b, idx, &format!("{p}.mlp.fc1.weight"), clip_mlp, clip_dim)?,
                fc1_b_gpu: up_v(&fc1_b),
                fc1_b,
                fc2_w: Bf16Mat::from_st(b, idx, &format!("{p}.mlp.fc2.weight"), clip_dim, clip_mlp)?,
                fc2_b_gpu: up_v(&fc2_b),
                fc2_b,
            });
        }

        let proj_w = Bf16Mat::from_st(b, idx, "model.projector.layers.weight", out_dim, clip_dim + 1024)?;
        let proj_b = idx.read_f32("model.projector.layers.bias")?;
        let image_newline = idx.read_f32("model.image_newline")?;
        let view_seperator = idx.read_f32("model.view_seperator")?;
        if image_newline.len() != out_dim || view_seperator.len() != out_dim {
            return Err(Error::Format("DeepEncoder delimiter length mismatch".into()));
        }

        Ok(Self {
            backend,
            sam_dim,
            sam_heads,
            sam_hd,
            sam_mlp,
            sam_pos_grid,
            sam_patch_w,
            sam_patch_b,
            sam_pos_embed,
            sam_blocks,
            neck0_w,
            neck1_w,
            neck1_b,
            neck2_w,
            neck3_w,
            neck3_b,
            net2_w,
            net3_w,
            clip_dim,
            clip_heads,
            clip_hd,
            clip_mlp,
            clip_pos_grid,
            clip_cls,
            clip_pos_embed,
            clip_pre_ln_w,
            clip_pre_ln_b,
            clip_pre_ln_gpu,
            clip_layers,
            out_dim,
            proj_w,
            proj_b,
            image_newline,
            view_seperator,
        })
    }

    fn run_linear(&self, mat: &Bf16Mat, bias: Option<&[f32]>, x: &[f32], rows: usize) -> Vec<f32> {
        let mut y = if let (Some(chain), Some(w)) = (self.backend.chain(), &mat.gpu) {
            let xd = chain.vec(rows * mat.k);
            let yd = chain.vec(rows * mat.n);
            chain.upload(&xd, x);
            let mut rec = chain.begin();
            rec.keep_groups(false);
            rec.matmul_bf16_rows_f32(w, mat.n, mat.k, &xd, &yd, rows);
            rec.read(&yd);
            rec.finish().pop().expect("matmul readback")
        } else {
            mat.cpu_matmul(x, rows)
        };
        if let Some(b) = bias {
            y.par_chunks_exact_mut(mat.n).for_each(|row| {
                for (o, &bv) in row.iter_mut().zip(b) {
                    *o += bv;
                }
            });
        }
        y
    }

    /// Encode normalized CHW `[3, side, side]` pixels into `[num_image_tokens(side), out_dim]` soft embeddings.
    pub fn encode(&self, pixels_chw: &[f32], side: usize) -> Result<Vec<f32>> {
        if pixels_chw.len() != 3 * side * side || side % (PATCH_SIZE * DOWNSAMPLE) != 0 {
            return Err(Error::Arg(format!("invalid image buffer for side {side}")));
        }
        let gh = side / PATCH_SIZE;
        let gw = gh;
        let sam_tokens = self.encode_sam(pixels_chw, side, gh, gw);
        let qh = gh / DOWNSAMPLE;
        let qw = gw / DOWNSAMPLE;
        let hw = qh * qw;
        let clip_tokens = self.encode_clip(&sam_tokens, qh, qw);

        // Concatenate [CLIP (skip CLS), SAM] along channel dimension -> [hw, 2048].
        let mut fused = Vec::with_capacity(hw * (self.clip_dim + 1024));
        for t in 0..hw {
            fused.extend_from_slice(&clip_tokens[(t + 1) * self.clip_dim..(t + 2) * self.clip_dim]);
            fused.extend_from_slice(&sam_tokens[t * 1024..(t + 1) * 1024]);
        }
        let proj = self.run_linear(&self.proj_w, Some(&self.proj_b), &fused, hw);

        // Append `image_newline` to each row and trailing `view_seperator` (matching `modeling_unlimitedsvg.py:486-494`).
        let mut out = Vec::with_capacity((qh * (qw + 1) + 1) * self.out_dim);
        for r in 0..qh {
            out.extend_from_slice(&proj[r * qw * self.out_dim..(r + 1) * qw * self.out_dim]);
            out.extend_from_slice(&self.image_newline);
        }
        out.extend_from_slice(&self.view_seperator);
        Ok(out)
    }

    fn encode_sam(&self, chw: &[f32], side: usize, gh: usize, gw: usize) -> Vec<f32> {
        let npix = side * side;
        let n_patches = gh * gw;
        let pdim = 3 * PATCH_SIZE * PATCH_SIZE;
        let mut patches = vec![0.0f32; n_patches * pdim];
        patches.par_chunks_exact_mut(pdim).enumerate().for_each(|(pi, dst)| {
            let py = (pi / gw) * PATCH_SIZE;
            let px = (pi % gw) * PATCH_SIZE;
            for c in 0..3 {
                let cbase = c * npix;
                for ky in 0..PATCH_SIZE {
                    let s = cbase + (py + ky) * side + px;
                    let d = (c * PATCH_SIZE + ky) * PATCH_SIZE;
                    dst[d..d + PATCH_SIZE].copy_from_slice(&chw[s..s + PATCH_SIZE]);
                }
            }
        });
        let mut x = self.run_linear(&self.sam_patch_w, Some(&self.sam_patch_b), &patches, n_patches);
        drop(patches);

        // Add bicubic-AA interpolated pos_embed (rounded to BF16 per `get_abs_pos_sam`).
        let pos = interpolate_bicubic_aa_2d(&self.sam_pos_embed, self.sam_pos_grid, self.sam_pos_grid, self.sam_dim, gh, gw);
        for (xv, pv) in x.iter_mut().zip(pos) {
            *xv += bf16_to_f32(f32_to_bf16(pv));
        }

        let d = self.sam_dim;
        let scale = 1.0 / (self.sam_hd as f32).sqrt();
        for blk in &self.sam_blocks {
            if let Some(chain) = self.backend.chain() {
                if blk.qkv_w.gpu.is_some() {
                    x = self.sam_block_gpu(chain, blk, &x, gh, gw, scale);
                    continue;
                }
            }
            // CPU fallback
            let shortcut = x.clone();
            let norm1 = layer_norm_rows(&x, &blk.norm1_w, &blk.norm1_b, d, SAM_EPS);
            let attn_out = if blk.window_size > 0 {
                let (win, hp, wp) = window_partition(&norm1, gh, gw, d, blk.window_size);
                let nwin = (hp / blk.window_size) * (wp / blk.window_size);
                let qkv = self.run_linear(&blk.qkv_w, Some(&blk.qkv_b), &win, nwin * blk.window_size * blk.window_size);
                let rh = interpolate_linear_1d(&blk.rel_pos_h, blk.rel_len, self.sam_hd, 2 * blk.window_size - 1);
                let rw = interpolate_linear_1d(&blk.rel_pos_w, blk.rel_len, self.sam_hd, 2 * blk.window_size - 1);
                let ao = sam_rel_attn_cpu(&qkv, &rh, &rw, nwin, blk.window_size, blk.window_size, self.sam_heads, self.sam_hd, scale);
                let po = self.run_linear(&blk.proj_w, Some(&blk.proj_b), &ao, nwin * blk.window_size * blk.window_size);
                window_unpartition(&po, blk.window_size, hp, wp, gh, gw, d)
            } else {
                let qkv = self.run_linear(&blk.qkv_w, Some(&blk.qkv_b), &norm1, n_patches);
                let rh = interpolate_linear_1d(&blk.rel_pos_h, blk.rel_len, self.sam_hd, 2 * gh - 1);
                let rw = interpolate_linear_1d(&blk.rel_pos_w, blk.rel_len, self.sam_hd, 2 * gw - 1);
                let ao = sam_rel_attn_cpu(&qkv, &rh, &rw, 1, gh, gw, self.sam_heads, self.sam_hd, scale);
                self.run_linear(&blk.proj_w, Some(&blk.proj_b), &ao, n_patches)
            };
            for i in 0..x.len() {
                x[i] = shortcut[i] + attn_out[i];
            }
            let norm2 = layer_norm_rows(&x, &blk.norm2_w, &blk.norm2_b, d, SAM_EPS);
            let mut h1 = self.run_linear(&blk.lin1_w, Some(&blk.lin1_b), &norm2, n_patches);
            h1.par_iter_mut().for_each(|v| *v = gelu_exact(*v));
            let h2 = self.run_linear(&blk.lin2_w, Some(&blk.lin2_b), &h1, n_patches);
            for i in 0..x.len() {
                x[i] += h2[i];
            }
        }

        // Neck + strided conv downsamplers: 128×128×768 -> 128×128×256 -> 64×64×512 -> 32×32×1024
        let n0 = self.run_linear(&self.neck0_w, None, &x, n_patches);
        let n1 = layer_norm_rows(&n0, &self.neck1_w, &self.neck1_b, 256, SAM_EPS);
        let c2_in = im2col_3x3_hwc(&n1, gh, gw, 256, 1, 1);
        let n2 = self.run_linear(&self.neck2_w, None, &c2_in, n_patches);
        drop(c2_in);
        let n3 = layer_norm_rows(&n2, &self.neck3_w, &self.neck3_b, 256, SAM_EPS);

        let (h2, w2) = (gh / 2, gw / 2);
        let net2_in = im2col_3x3_hwc(&n3, gh, gw, 256, 2, 1);
        let s2 = self.run_linear(&self.net2_w, None, &net2_in, h2 * w2);
        drop(net2_in);

        let (h3, w3) = (h2 / 2, w2 / 2);
        let net3_in = im2col_3x3_hwc(&s2, h2, w2, 512, 2, 1);
        self.run_linear(&self.net3_w, None, &net3_in, h3 * w3)
    }

    fn sam_block_gpu(&self, chain: &dyn DeviceChain, blk: &SamBlock, x_host: &[f32], gh: usize, gw: usize, scale: f32) -> Vec<f32> {
        let d = self.sam_dim;
        let n_patches = gh * gw;
        if blk.window_size > 0 {
            let ws = blk.window_size;
            let norm1 = layer_norm_rows(x_host, &blk.norm1_w, &blk.norm1_b, d, SAM_EPS);
            let (win, hp, wp) = window_partition(&norm1, gh, gw, d, ws);
            let nwin = (hp / ws) * (wp / ws);
            let rows = nwin * ws * ws;
            let rh = interpolate_linear_1d(&blk.rel_pos_h, blk.rel_len, self.sam_hd, 2 * ws - 1);
            let rw = interpolate_linear_1d(&blk.rel_pos_w, blk.rel_len, self.sam_hd, 2 * ws - 1);
            let win_d = upload_f32(chain, &win);
            let qkv_d = chain.vec(rows * 3 * d);
            let rh_d = upload_f32(chain, &rh);
            let rw_d = upload_f32(chain, &rw);
            let ao_d = chain.vec(rows * d);
            let po_d = chain.vec(rows * d);
            let mut rec = chain.begin();
            rec.keep_groups(false);
            rec.matmul_bf16_rows_f32(blk.qkv_w.gpu.as_ref().unwrap(), 3 * d, d, &win_d, &qkv_d, rows);
            rec.add_bias_rows(&qkv_d, blk.qkv_b_gpu.as_ref().unwrap(), rows, 3 * d);
            rec.sam_rel_attention(&qkv_d, &rh_d, &rw_d, &ao_d, nwin, ws, ws, self.sam_heads, self.sam_hd, scale);
            rec.matmul_bf16_rows_f32(blk.proj_w.gpu.as_ref().unwrap(), d, d, &ao_d, &po_d, rows);
            rec.add_bias_rows(&po_d, blk.proj_b_gpu.as_ref().unwrap(), rows, d);
            rec.read(&po_d);
            let po = rec.finish().pop().expect("sam window proj");
            let unpart = window_unpartition(&po, ws, hp, wp, gh, gw, d);
            let mut after_attn = vec![0.0f32; n_patches * d];
            for i in 0..after_attn.len() {
                after_attn[i] = x_host[i] + unpart[i];
            }
            let xd = upload_f32(chain, &after_attn);
            let n2 = chain.vec(n_patches * d);
            let h1 = chain.vec(n_patches * self.sam_mlp);
            let h1a = chain.vec(n_patches * self.sam_mlp);
            let h2 = chain.vec(n_patches * d);
            let mut rec = chain.begin();
            rec.keep_groups(false);
            rec.norm_mod_rows(&xd, &n2, n_patches, d, blk.norm2_gpu.as_ref().unwrap(), 0, Some(d), RowNorm::Layer, SAM_EPS);
            rec.matmul_bf16_rows_f32(blk.lin1_w.gpu.as_ref().unwrap(), self.sam_mlp, d, &n2, &h1, n_patches);
            rec.add_bias_rows(&h1, blk.lin1_b_gpu.as_ref().unwrap(), n_patches, self.sam_mlp);
            rec.gelu_erf(&h1, &h1a, n_patches * self.sam_mlp);
            rec.matmul_bf16_rows_f32(blk.lin2_w.gpu.as_ref().unwrap(), d, self.sam_mlp, &h1a, &h2, n_patches);
            rec.add_bias_rows(&h2, blk.lin2_b_gpu.as_ref().unwrap(), n_patches, d);
            rec.add(&xd, &h2);
            rec.read(&xd);
            rec.finish().pop().expect("sam window mlp")
        } else {
            // Entire global attention block in ONE GPU submission!
            let rh = interpolate_linear_1d(&blk.rel_pos_h, blk.rel_len, self.sam_hd, 2 * gh - 1);
            let rw = interpolate_linear_1d(&blk.rel_pos_w, blk.rel_len, self.sam_hd, 2 * gw - 1);
            let xd = upload_f32(chain, x_host);
            let norm = chain.vec(n_patches * d);
            let qkv_d = chain.vec(n_patches * 3 * d);
            let rh_d = upload_f32(chain, &rh);
            let rw_d = upload_f32(chain, &rw);
            let ao_d = chain.vec(n_patches * d);
            let po_d = chain.vec(n_patches * d);
            let h1 = chain.vec(n_patches * self.sam_mlp);
            let h1a = chain.vec(n_patches * self.sam_mlp);
            let mut rec = chain.begin();
            rec.keep_groups(false);
            rec.norm_mod_rows(&xd, &norm, n_patches, d, blk.norm1_gpu.as_ref().unwrap(), 0, Some(d), RowNorm::Layer, SAM_EPS);
            rec.matmul_bf16_rows_f32(blk.qkv_w.gpu.as_ref().unwrap(), 3 * d, d, &norm, &qkv_d, n_patches);
            rec.add_bias_rows(&qkv_d, blk.qkv_b_gpu.as_ref().unwrap(), n_patches, 3 * d);
            rec.sam_rel_attention(&qkv_d, &rh_d, &rw_d, &ao_d, 1, gh, gw, self.sam_heads, self.sam_hd, scale);
            rec.matmul_bf16_rows_f32(blk.proj_w.gpu.as_ref().unwrap(), d, d, &ao_d, &po_d, n_patches);
            rec.add_bias_rows(&po_d, blk.proj_b_gpu.as_ref().unwrap(), n_patches, d);
            rec.add(&xd, &po_d);
            rec.norm_mod_rows(&xd, &norm, n_patches, d, blk.norm2_gpu.as_ref().unwrap(), 0, Some(d), RowNorm::Layer, SAM_EPS);
            rec.matmul_bf16_rows_f32(blk.lin1_w.gpu.as_ref().unwrap(), self.sam_mlp, d, &norm, &h1, n_patches);
            rec.add_bias_rows(&h1, blk.lin1_b_gpu.as_ref().unwrap(), n_patches, self.sam_mlp);
            rec.gelu_erf(&h1, &h1a, n_patches * self.sam_mlp);
            rec.matmul_bf16_rows_f32(blk.lin2_w.gpu.as_ref().unwrap(), d, self.sam_mlp, &h1a, &po_d, n_patches);
            rec.add_bias_rows(&po_d, blk.lin2_b_gpu.as_ref().unwrap(), n_patches, d);
            rec.add(&xd, &po_d);
            rec.read(&xd);
            rec.finish().pop().expect("sam global block")
        }
    }

    fn encode_clip(&self, sam_tokens: &[f32], qh: usize, qw: usize) -> Vec<f32> {
        let d = self.clip_dim;
        let hw = qh * qw;
        let n_seq = hw + 1;
        let mut x = Vec::with_capacity(n_seq * d);
        x.extend_from_slice(&self.clip_cls);
        x.extend_from_slice(sam_tokens);

        // Add [cls_pos; bicubic_aa(pos_embed[1..])] rounded to BF16 per `get_abs_pos`.
        let cls_pos = &self.clip_pos_embed[..d];
        for c in 0..d {
            x[c] += cls_pos[c];
        }
        let grid_pos = interpolate_bicubic_aa_2d(&self.clip_pos_embed[d..], self.clip_pos_grid, self.clip_pos_grid, d, qh, qw);
        for i in 0..hw * d {
            x[d + i] += bf16_to_f32(f32_to_bf16(grid_pos[i]));
        }

        let scale = 1.0 / (self.clip_hd as f32).sqrt();
        if let Some(chain) = self.backend.chain() {
            if self.clip_layers.first().is_some_and(|l| l.q_w.gpu.is_some()) {
                let normed = upload_f32(chain, &x);
                let x_buf = chain.vec(n_seq * d);
                let q = chain.vec(n_seq * d);
                let k = chain.vec(n_seq * d);
                let v = chain.vec(n_seq * d);
                let kv = chain.vec(n_seq * 2 * d);
                let att_len = chain.attention_rows_full_out_len(n_seq, self.clip_heads, self.clip_hd, n_seq);
                let att = chain.vec(att_len);
                let att_view = DeviceVec { len: n_seq * d, inner: Arc::clone(&att.inner) };
                let proj = chain.vec(n_seq * d);
                let mlp_h = chain.vec(n_seq * self.clip_mlp);
                let mlp_a = chain.vec(n_seq * self.clip_mlp);
                let mut rec = chain.begin();
                rec.keep_groups(false);
                rec.norm_mod_rows(&normed, &x_buf, n_seq, d, self.clip_pre_ln_gpu.as_ref().unwrap(), 0, Some(d), RowNorm::Layer, CLIP_EPS);
                for l in &self.clip_layers {
                    rec.norm_mod_rows(&x_buf, &normed, n_seq, d, l.ln1_gpu.as_ref().unwrap(), 0, Some(d), RowNorm::Layer, CLIP_EPS);
                    rec.matmul_bf16_rows_f32(l.q_w.gpu.as_ref().unwrap(), d, d, &normed, &q, n_seq);
                    rec.add_bias_rows(&q, l.q_b_gpu.as_ref().unwrap(), n_seq, d);
                    rec.matmul_bf16_rows_f32(l.k_w.gpu.as_ref().unwrap(), d, d, &normed, &k, n_seq);
                    rec.add_bias_rows(&k, l.k_b_gpu.as_ref().unwrap(), n_seq, d);
                    rec.matmul_bf16_rows_f32(l.v_w.gpu.as_ref().unwrap(), d, d, &normed, &v, n_seq);
                    rec.add_bias_rows(&v, l.v_b_gpu.as_ref().unwrap(), n_seq, d);
                    rec.store_rows(&k, &kv, n_seq, d, 0, 2 * d, 0);
                    rec.store_rows(&v, &kv, n_seq, d, 0, 2 * d, d);
                    rec.attention_rows_full(&q, &kv, &att, n_seq, self.clip_heads, self.clip_heads, self.clip_hd, n_seq, scale);
                    rec.matmul_bf16_rows_f32(l.o_w.gpu.as_ref().unwrap(), d, d, &att_view, &proj, n_seq);
                    rec.add_bias_rows(&proj, l.o_b_gpu.as_ref().unwrap(), n_seq, d);
                    rec.add(&x_buf, &proj);
                    rec.norm_mod_rows(&x_buf, &normed, n_seq, d, l.ln2_gpu.as_ref().unwrap(), 0, Some(d), RowNorm::Layer, CLIP_EPS);
                    rec.matmul_bf16_rows_f32(l.fc1_w.gpu.as_ref().unwrap(), self.clip_mlp, d, &normed, &mlp_h, n_seq);
                    rec.add_bias_rows(&mlp_h, l.fc1_b_gpu.as_ref().unwrap(), n_seq, self.clip_mlp);
                    rec.quick_gelu(&mlp_h, &mlp_a, n_seq * self.clip_mlp);
                    rec.matmul_bf16_rows_f32(l.fc2_w.gpu.as_ref().unwrap(), d, self.clip_mlp, &mlp_a, &proj, n_seq);
                    rec.add_bias_rows(&proj, l.fc2_b_gpu.as_ref().unwrap(), n_seq, d);
                    rec.add(&x_buf, &proj);
                }
                rec.read(&x_buf);
                return rec.finish().pop().expect("clip tower");
            }
        }

        // CPU fallback
        let mut h = layer_norm_rows(&x, &self.clip_pre_ln_w, &self.clip_pre_ln_b, d, CLIP_EPS);
        for l in &self.clip_layers {
            let n1 = layer_norm_rows(&h, &l.ln1_w, &l.ln1_b, d, CLIP_EPS);
            let q = self.run_linear(&l.q_w, Some(&l.q_b), &n1, n_seq);
            let k = self.run_linear(&l.k_w, Some(&l.k_b), &n1, n_seq);
            let v = self.run_linear(&l.v_w, Some(&l.v_b), &n1, n_seq);
            let ao = full_attn_cpu(&q, &k, &v, n_seq, self.clip_heads, self.clip_hd, scale);
            let po = self.run_linear(&l.o_w, Some(&l.o_b), &ao, n_seq);
            for i in 0..h.len() {
                h[i] += po[i];
            }
            let n2 = layer_norm_rows(&h, &l.ln2_w, &l.ln2_b, d, CLIP_EPS);
            let mut f1 = self.run_linear(&l.fc1_w, Some(&l.fc1_b), &n2, n_seq);
            f1.par_iter_mut().for_each(|v| *v = *v / (1.0 + (-1.702 * *v).exp()));
            let f2 = self.run_linear(&l.fc2_w, Some(&l.fc2_b), &f1, n_seq);
            for i in 0..h.len() {
                h[i] += f2[i];
            }
        }
        h
    }
}

fn layer_norm_rows(x: &[f32], w: &[f32], b: &[f32], d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    out.par_chunks_exact_mut(d)
        .zip(x.par_chunks_exact(d))
        .for_each(|(dst, src)| {
            let mean = src.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
            let var = src.iter().map(|&v| { let t = v as f64 - mean; t * t }).sum::<f64>() / d as f64;
            let inv = (1.0 / (var + eps as f64).sqrt()) as f32;
            let mf = mean as f32;
            for i in 0..d {
                dst[i] = (src[i] - mf) * inv * w[i] + b[i];
            }
        });
    out
}

fn gelu_exact(x: f32) -> f32 {
    let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erf = x.signum() * (1.0 - poly * (-z * z).exp());
    0.5 * x * (1.0 + erf)
}

fn window_partition(x: &[f32], h: usize, w: usize, c: usize, ws: usize) -> (Vec<f32>, usize, usize) {
    let hp = h.next_multiple_of(ws);
    let wp = w.next_multiple_of(ws);
    let (nh, nw) = (hp / ws, wp / ws);
    let mut out = vec![0.0f32; nh * nw * ws * ws * c];
    for wy in 0..nh {
        for wx in 0..nw {
            let win_base = (wy * nw + wx) * ws * ws;
            for iy in 0..ws {
                let sy = wy * ws + iy;
                if sy >= h {
                    continue;
                }
                for ix in 0..ws {
                    let sx = wx * ws + ix;
                    if sx >= w {
                        continue;
                    }
                    let d = (win_base + iy * ws + ix) * c;
                    let s = (sy * w + sx) * c;
                    out[d..d + c].copy_from_slice(&x[s..s + c]);
                }
            }
        }
    }
    (out, hp, wp)
}

fn window_unpartition(win: &[f32], ws: usize, hp: usize, wp: usize, h: usize, w: usize, c: usize) -> Vec<f32> {
    let nw = wp / ws;
    let mut out = vec![0.0f32; h * w * c];
    for sy in 0..h {
        let (wy, iy) = (sy / ws, sy % ws);
        for sx in 0..w {
            let (wx, ix) = (sx / ws, sx % ws);
            let s = (((wy * nw + wx) * ws + iy) * ws + ix) * c;
            let d = (sy * w + sx) * c;
            out[d..d + c].copy_from_slice(&win[s..s + c]);
        }
    }
    let _ = hp;
    out
}

fn im2col_3x3_hwc(x: &[f32], h: usize, w: usize, c: usize, stride: usize, pad: usize) -> Vec<f32> {
    let oh = (h + 2 * pad - 3) / stride + 1;
    let ow = (w + 2 * pad - 3) / stride + 1;
    let row_len = 9 * c;
    let mut out = vec![0.0f32; oh * ow * row_len];
    out.par_chunks_exact_mut(row_len).enumerate().for_each(|(oi, dst)| {
        let oy = oi / ow;
        let ox = oi % ow;
        for ky in 0..3 {
            let iy = (oy * stride + ky) as isize - pad as isize;
            if iy < 0 || iy >= h as isize {
                continue;
            }
            for kx in 0..3 {
                let ix = (ox * stride + kx) as isize - pad as isize;
                if ix < 0 || ix >= w as isize {
                    continue;
                }
                let s = (iy as usize * w + ix as usize) * c;
                let d = (ky * 3 + kx) * c;
                dst[d..d + c].copy_from_slice(&x[s..s + c]);
            }
        }
    });
    out
}

pub(crate) fn sam_rel_attn_cpu(
    qkv: &[f32],
    rel_h: &[f32],
    rel_w: &[f32],
    batch: usize,
    h: usize,
    w: usize,
    heads: usize,
    hd: usize,
    scale: f32,
) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0f32; batch * hw * heads * hd];
    let items: Vec<(usize, usize)> = (0..batch).flat_map(|b| (0..heads).map(move |hd_i| (b, hd_i))).collect();
    let results: Vec<Vec<f32>> = items
        .par_iter()
        .map(|&(b, head)| {
            let q_at = |i: usize| ((b * hw + i) * 3 * heads + head) * hd;
            let k_at = |i: usize| (((b * hw + i) * 3 + 1) * heads + head) * hd;
            let v_at = |i: usize| (((b * hw + i) * 3 + 2) * heads + head) * hd;
            let mut local = vec![0.0f32; hw * hd];
            let mut bh = vec![0.0f32; h];
            let mut bw = vec![0.0f32; w];
            let mut scores = vec![0.0f32; hw];
            for qi in 0..hw {
                let q = &qkv[q_at(qi)..q_at(qi) + hd];
                let (qy, qx) = (qi / w, qi % w);
                for ky in 0..h {
                    let r = &rel_h[(qy + h - 1 - ky) * hd..];
                    bh[ky] = (0..hd).map(|d| q[d] * r[d]).sum();
                }
                for kx in 0..w {
                    let r = &rel_w[(qx + w - 1 - kx) * hd..];
                    bw[kx] = (0..hd).map(|d| q[d] * r[d]).sum();
                }
                let mut mx = f32::NEG_INFINITY;
                for ki in 0..hw {
                    let k = &qkv[k_at(ki)..k_at(ki) + hd];
                    let dot: f32 = (0..hd).map(|d| q[d] * k[d]).sum();
                    let s = dot * scale + bh[ki / w] + bw[ki % w];
                    scores[ki] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let mut sum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                let inv = 1.0 / sum;
                let dst = &mut local[qi * hd..(qi + 1) * hd];
                for ki in 0..hw {
                    let p = scores[ki] * inv;
                    let v = &qkv[v_at(ki)..v_at(ki) + hd];
                    for d in 0..hd {
                        dst[d] += p * v[d];
                    }
                }
            }
            local
        })
        .collect();
    for ((b, head), local) in items.into_iter().zip(results) {
        for qi in 0..hw {
            let dst = &mut out[((b * hw + qi) * heads + head) * hd..];
            dst[..hd].copy_from_slice(&local[qi * hd..(qi + 1) * hd]);
        }
    }
    out
}

fn full_attn_cpu(q: &[f32], k: &[f32], v: &[f32], seq: usize, heads: usize, hd: usize, scale: f32) -> Vec<f32> {
    let d = heads * hd;
    let mut out = vec![0.0f32; seq * d];
    out.par_chunks_exact_mut(d).enumerate().for_each(|(qi, dst)| {
        let mut scores = vec![0.0f32; seq];
        for h in 0..heads {
            let qv = &q[qi * d + h * hd..qi * d + (h + 1) * hd];
            let mut mx = f32::NEG_INFINITY;
            for ki in 0..seq {
                let kv = &k[ki * d + h * hd..ki * d + (h + 1) * hd];
                let s = (0..hd).map(|c| qv[c] * kv[c]).sum::<f32>() * scale;
                scores[ki] = s;
                if s > mx {
                    mx = s;
                }
            }
            let mut sum = 0.0f32;
            for s in &mut scores {
                *s = (*s - mx).exp();
                sum += *s;
            }
            let inv = 1.0 / sum;
            let o = &mut dst[h * hd..(h + 1) * hd];
            for ki in 0..seq {
                let p = scores[ki] * inv;
                let vv = &v[ki * d + h * hd..ki * d + (h + 1) * hd];
                for c in 0..hd {
                    o[c] += p * vv[c];
                }
            }
        }
    });
    out
}
