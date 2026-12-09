//! Parameterized Qwen3-VL text & vision encoder on WebGPU for MiniMax-H3 and MiniMax-H3-Image.
//!
//! Supports:
//! - Standard 50-layer truncated Qwen3-VL-32B (`hidden=5120, heads=64, kv_heads=8, hd=128, ff=25600`),
//!   full 64-layer Qwen3-VL-32B (taps unnormed layer 50), Qwen3-VL-4B (with P-H3-Image or ClipProj
//!   connector), and Qwen3-VL-8B (with ClipProj connector).
//! - GGUF checkpoints (all quants `Q2_K`..`Q8_0`, `UD-*`, HF names `model.layers.*` OR llama.cpp
//!   names `blk.*`), single-file safetensors, and sharded Hugging Face diffusers directories.
//! - Embedded Qwen3-VL vision tower (`visual.*` as in Unsloth `qwen3vl_32b_minimax_h3-*.gguf`,
//!   `model.visual.*` as in HF safetensors, or separate `mmproj` GGUF `v.blk.*`) with all 3
//!   DeepStack mergers injected after the first 3 LLM layers.
//! - Layer-by-layer WebGPU streaming (zero steady-state VRAM waste: the 18.2 GB Q4_K_M encoder runs
//!   comfortably even on 8-12 GB cards, leaving VRAM wide open for the DiT).
//! - Exact prompt formatting (`llm_conditioner.cpp:713-830`, `1538-1549`): no system prefix,
//!   `"Picture i: <|vision_start|>...<|vision_end|>"` for `MiniMax-H3-Image`,
//!   `"<Picture i>: <|vision_start|>...<|vision_end|>"` for `MiniMax-H3` video, and per-token
//!   modality tags (`0` for `<|vision_start|>..=<|vision_end|>`, `1` for text).

use super::{err, first, H3Mat, PreMat};
use crate::common::weights::Weights;
use candle_core::{DType, Device, Result};
use ggml_rs::{ChainRecorder, DeviceChain, DeviceVec, RowNorm};
use image::DynamicImage;
use std::path::Path;

const EPS: f32 = 1e-6;
const ROPE_THETA: f64 = 5_000_000.0;
const IMAGE_PAD_ID: u32 = 151_655;
const MAX_TEXT_TOKENS: usize = 4096;

// Qwen3-VL vision tower geometry (`fit_h3_vision_dims`, `llm_conditioner.cpp:590-601`).
const VIS_PATCH: usize = 16;
const VIS_MERGE: usize = 2;
const VIS_FACTOR: usize = VIS_PATCH * VIS_MERGE; // 32
const VIS_MAX_AREA: f64 = 12_845_056.0;
const VIS_MIN_AREA: f64 = 3_136.0;
const VIS_EPS: f32 = 1e-6;

/// Mode determines reference picture label format (`llm_conditioner.cpp:807-809`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptMode {
    /// `MiniMax-H3-Image`: `"Picture 1: <|vision_start|>..."`.
    Image,
    /// `MiniMax-H3` video (FL2VA keyframes / Ref2VA refs): `"<Picture 1>: <|vision_start|>..."`.
    Video,
}

/// Encoded prompt conditioning ready for `MiniMaxH3Dit::refine_context` and `build_layout`.
#[derive(Clone, Debug)]
pub struct EncodedPrompt {
    /// Flattened `[seq_len, 5120]` hidden states (unnormed layer 50, or connector-projected).
    pub hidden: Vec<f32>,
    pub seq_len: usize,
    pub dim: usize,
    /// Per-token modality tag (`0` for `<|vision_start|>..=<|vision_end|>`, `1` for text).
    pub tags: Vec<u8>,
}

enum Tok {
    Json(tokenizers::Tokenizer),
    Gguf(tokenizer::Tokenizer),
}

/// Extra special tokens declared in MiniMax-H3 FL2VA/Ref2VA `tokenizer_config.json`
/// (`additional_special_tokens`, IDs `151669..=151675`) that are omitted from `tokenizer.json`.
/// Registering them in this exact order matches upstream `comfy/text_encoders/minimax.py`.
const MINIMAX_EXTRA_TOKENS: [&str; 7] = [
    "<d>",
    "</d>",
    "<|cutoff|>",
    "<|lyrics_start|>",
    "<|lyrics_end|>",
    "<|caption_start|>",
    "<|caption_end|>",
];

impl Tok {
    fn open(tokenizer_path: Option<&Path>, checkpoint: &Path, mode: PromptMode) -> Result<Self> {
        if let Some(path) = tokenizer_path {
            let mut t = tokenizers::Tokenizer::from_file(path).map_err(err)?;
            t.with_padding(None);
            t.with_truncation(None).map_err(err)?;
            if mode == PromptMode::Video {
                let missing: Vec<tokenizers::AddedToken> = MINIMAX_EXTRA_TOKENS
                    .iter()
                    .filter(|&&tok| t.token_to_id(tok).is_none())
                    .map(|&tok| tokenizers::AddedToken::from(tok, true))
                    .collect();
                if !missing.is_empty() {
                    t.add_special_tokens(&missing);
                }
            }
            return Ok(Self::Json(t));
        }
        if checkpoint.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
            let gf = gguf::GgufFile::open(checkpoint).map_err(err)?;
            if let Ok(t) = tokenizer::Tokenizer::from_gguf(&gf) {
                return Ok(Self::Gguf(t));
            }
        }
        candle_core::bail!(
            "MiniMax-H3 text encoder needs Qwen3-VL's tokenizer.json (pass `tokenizer` or place processor/tokenizer.json beside the GGUF)"
        );
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        match self {
            Self::Json(t) => Ok(t.encode(text, false).map_err(err)?.get_ids().to_vec()),
            Self::Gguf(t) => t.encode(text, false).map_err(err),
        }
    }

    fn image_pad_id(&self) -> u32 {
        match self {
            Self::Json(t) => t.token_to_id("<|image_pad|>").unwrap_or(IMAGE_PAD_ID),
            Self::Gguf(t) => t.token_id("<|image_pad|>").unwrap_or(IMAGE_PAD_ID),
        }
    }
}

/// Optional text connector when using Qwen3-VL-4B (`PH3ImageTextConnector` or `ClipProj`)
/// or Qwen3-VL-8B (`ClipProj`) instead of Qwen3-VL-32B (`llm_conditioner.cpp:118-143`).
enum TextConnector {
    Ph3 {
        input_mean: Vec<f32>,
        input_std: Vec<f32>,
        proj_w: Vec<f32>, // [5120, 5 * 2560]
        output_mean: Vec<f32>,
        output_std: Vec<f32>,
        sink: Vec<f32>,
    },
    ClipProj {
        mean_in: Vec<f32>,
        std_in: Option<Vec<f32>>,
        weight: Vec<f32>, // [5120, in_dim]
        mean_out: Vec<f32>,
        std_out: Option<Vec<f32>>,
        in_dim: usize,
    },
}

impl TextConnector {
    fn load(path: &Path, in_dim: usize) -> Result<Self> {
        let mut w = Weights::open(path)?;
        let read = |w: &mut Weights, key: &str| -> Result<Vec<f32>> {
            w.tensor(key, &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()
        };
        for pfx in ["", "text_encoders.connector."] {
            let pk = format!("{pfx}proj.weight");
            if w.has(&pk) && w.has(&format!("{pfx}sink_embedding")) {
                return Ok(Self::Ph3 {
                    input_mean: read(&mut w, &format!("{pfx}input_mean"))?,
                    input_std: read(&mut w, &format!("{pfx}input_std"))?,
                    proj_w: read(&mut w, &pk)?,
                    output_mean: read(&mut w, &format!("{pfx}output_mean"))?,
                    output_std: read(&mut w, &format!("{pfx}output_std"))?,
                    sink: read(&mut w, &format!("{pfx}sink_embedding"))?,
                });
            }
            let mk = format!("{pfx}mean_in");
            if w.has(&mk) {
                let wk = ["weight", "proj.weight", "W"]
                    .into_iter()
                    .map(|s| format!("{pfx}{s}"))
                    .find(|k| w.has(k))
                    .ok_or_else(|| err("ClipProj connector missing projection weight"))?;
                let weight = read(&mut w, &wk)?;
                let mean_in = read(&mut w, &mk)?;
                let mean_out = read(&mut w, &format!("{pfx}mean_out"))?;
                let std_in = w.has(&format!("{pfx}std_in")).then(|| read(&mut w, &format!("{pfx}std_in"))).transpose()?;
                let std_out = w.has(&format!("{pfx}std_out")).then(|| read(&mut w, &format!("{pfx}std_out"))).transpose()?;
                return Ok(Self::ClipProj { mean_in, std_in, weight, mean_out, std_out, in_dim });
            }
        }
        candle_core::bail!("unrecognized MiniMax-H3 text connector format: {}", path.display());
    }

    fn apply(&self, taps: &[Vec<f32>], seq_len: usize) -> Result<Vec<f32>> {
        const OUT: usize = 5120;
        match self {
            Self::Ph3 { input_mean, input_std, proj_w, output_mean, output_std, sink } => {
                let d_in = input_mean.len();
                let mut out = vec![0.0f32; seq_len * OUT];
                if seq_len == 0 {
                    return Ok(out);
                }
                out[..OUT].copy_from_slice(&sink[..OUT]);
                let mut x = vec![0.0f32; d_in];
                for r in 1..seq_len {
                    let mut off = 0usize;
                    for tap in taps {
                        let td = tap.len() / seq_len;
                        for j in 0..td {
                            x[off + j] = (tap[r * td + j] - input_mean[off + j]) / input_std[off + j].max(1e-8);
                        }
                        off += td;
                    }
                    let dst = &mut out[r * OUT..(r + 1) * OUT];
                    for co in 0..OUT {
                        let wr = &proj_w[co * d_in..(co + 1) * d_in];
                        let mut acc = 0.0f32;
                        for j in 0..d_in {
                            acc += wr[j] * x[j];
                        }
                        dst[co] = acc * output_std[co] + output_mean[co];
                    }
                }
                Ok(out)
            }
            Self::ClipProj { mean_in, std_in, weight, mean_out, std_out, in_dim } => {
                let tap = taps.first().ok_or_else(|| err("missing ClipProj tap"))?;
                let d_in = *in_dim;
                let mut out = vec![0.0f32; seq_len * OUT];
                let mut x = vec![0.0f32; d_in];
                for r in 0..seq_len {
                    for j in 0..d_in {
                        let centered = tap[r * d_in + j] - mean_in[j];
                        x[j] = match std_in {
                            Some(s) => centered / s[j].max(1e-8),
                            None => centered,
                        };
                    }
                    let dst = &mut out[r * OUT..(r + 1) * OUT];
                    for co in 0..OUT {
                        let wr = &weight[co * d_in..(co + 1) * d_in];
                        let mut acc = 0.0f32;
                        for j in 0..d_in {
                            acc += wr[j] * x[j];
                        }
                        let scaled = match std_out {
                            Some(s) => acc * s[co],
                            None => acc,
                        };
                        dst[co] = scaled + mean_out[co];
                    }
                }
                Ok(out)
            }
        }
    }
}

/// Resize bounds matching `fit_h3_vision_dims` (`llm_conditioner.cpp:590-601, 725-738`).
fn vision_dims(height: usize, width: usize) -> (usize, usize) {
    let f = VIS_FACTOR as f64;
    let mut h_bar = ((height as f64 / f).round() as usize * VIS_FACTOR).max(VIS_FACTOR);
    let mut w_bar = ((width as f64 / f).round() as usize * VIS_FACTOR).max(VIS_FACTOR);
    let area = (h_bar as f64) * (w_bar as f64);
    if area > VIS_MAX_AREA {
        let beta = ((height as f64 * width as f64) / VIS_MAX_AREA).sqrt();
        h_bar = (((height as f64 / beta / f).floor() as usize) * VIS_FACTOR).max(VIS_FACTOR);
        w_bar = (((width as f64 / beta / f).floor() as usize) * VIS_FACTOR).max(VIS_FACTOR);
    } else if area < VIS_MIN_AREA {
        let beta = (VIS_MIN_AREA / (height as f64 * width as f64)).sqrt();
        h_bar = ((height as f64 * beta / f).ceil() as usize) * VIS_FACTOR;
        w_bar = ((width as f64 * beta / f).ceil() as usize) * VIS_FACTOR;
    }
    // Cap individual vision encoding area to avoid extreme memory spikes on huge 4K refs.
    const SAFE_MAX_AREA: f64 = 1024.0 * 1024.0;
    if (h_bar as f64) * (w_bar as f64) > SAFE_MAX_AREA {
        let beta = ((h_bar as f64 * w_bar as f64) / SAFE_MAX_AREA).sqrt();
        h_bar = (((h_bar as f64 / beta / f).floor() as usize) * VIS_FACTOR).max(VIS_FACTOR);
        w_bar = (((w_bar as f64 / beta / f).floor() as usize) * VIS_FACTOR).max(VIS_FACTOR);
    }
    (h_bar, w_bar)
}

/// Output of the embedded/mmproj Qwen3-VL vision tower for one reference image.
struct VisionFeatures {
    /// `[grid_h/2 * grid_w/2, lm_hidden]`.
    embedding: Vec<f32>,
    /// Three DeepStack merger outputs (injected after LLM layers 0, 1, 2).
    deep: Vec<Vec<f32>>,
    /// Merged grid height & width (`h_bar / 32`, `w_bar / 32`).
    mh: usize,
    mw: usize,
}

fn find_vision_prefix(w: &Weights) -> Option<&'static str> {
    ["visual", "model.visual", "text_encoders.llm.visual"]
        .into_iter()
        .find(|p| w.has(&format!("{p}.blocks.0.attn.qkv.weight")) || (*p == "model.visual" && w.has("v.blk.0.attn_qkv.weight")))
}

fn load_ln_mod(w: &mut Weights, gpu: &ggml_rs_wgpu::WgpuBackend, name: &str) -> Result<(DeviceVec, usize)> {
    let mut v = w.tensor(&format!("{name}.weight"), &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let n = v.len();
    for x in &mut v {
        *x -= 1.0;
    }
    v.extend(w.tensor(&format!("{name}.bias"), &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?);
    let dv = gpu.vec(v.len());
    gpu.upload(&dv, &v);
    Ok((dv, n))
}

/// Encode reference images through the Qwen3-VL vision tower on WebGPU (`visual.*` / `model.visual.*` / `v.blk.*`),
/// freeing all vision weights before the 50-layer LLM streams.
fn encode_vision_images(
    w: &mut Weights,
    prefix: &str,
    gpu: &ggml_rs_wgpu::WgpuBackend,
    images: &[DynamicImage],
    expected_out: usize,
) -> Result<Vec<VisionFeatures>> {
    if images.is_empty() {
        return Ok(Vec::new());
    }
    let pos_shape = w.shape(&format!("{prefix}.pos_embed.weight"))?;
    let &[num_pos, d] = pos_shape.as_slice() else {
        candle_core::bail!("vision pos_embed shape {pos_shape:?}");
    };
    let grid_side = (num_pos as f64).sqrt().round() as usize;
    if grid_side * grid_side != num_pos {
        candle_core::bail!("non-square vision pos_embed grid {num_pos}");
    }
    let patch_dim = 3 * 2 * VIS_PATCH * VIS_PATCH; // 1536
    let patch_w = if w.has("v.patch_embd.weight.1") && prefix == "model.visual" {
        let a = w.tensor("v.patch_embd.weight", &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let b = w.tensor("v.patch_embd.weight.1", &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        a.chunks(256).zip(b.chunks(256)).flat_map(|(a, b)| a.iter().chain(b).copied()).collect()
    } else {
        w.tensor(&format!("{prefix}.patch_embed.proj.weight"), &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?
    };
    if patch_w.len() != d * patch_dim {
        candle_core::bail!("vision patch_embed length {} != {} * {patch_dim}", patch_w.len(), d);
    }
    let patch_b = w.tensor(&format!("{prefix}.patch_embed.proj.bias"), &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let patch_mat = H3Mat::from_f32(gpu, &patch_w, Some(&patch_b), d, patch_dim, false)?;
    let pos_table = w.tensor(&format!("{prefix}.pos_embed.weight"), &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;

    let num_blocks = (0..).take_while(|&i| w.has(&format!("{prefix}.blocks.{i}.attn.qkv.weight"))).count();
    let heads = if d % 72 == 0 { d / 72 } else { d / 64 };
    let hd = d / heads;
    let fc1_shape = w.shape(&format!("{prefix}.blocks.0.mlp.linear_fc1.weight"))?;
    let ff = fc1_shape[0];
    let merged = 4 * d;

    struct VBlock {
        n1: DeviceVec,
        n2: DeviceVec,
        qkv: H3Mat,
        proj: H3Mat,
        fc1: H3Mat,
        fc2: H3Mat,
    }
    let mut blocks = Vec::with_capacity(num_blocks);
    for i in 0..num_blocks {
        let bp = format!("{prefix}.blocks.{i}");
        blocks.push(VBlock {
            n1: load_ln_mod(w, gpu, &format!("{bp}.norm1"))?.0,
            n2: load_ln_mod(w, gpu, &format!("{bp}.norm2"))?.0,
            qkv: H3Mat::load(w, gpu, &format!("{bp}.attn.qkv"), false, false)?,
            proj: H3Mat::load(w, gpu, &format!("{bp}.attn.proj"), false, false)?,
            fc1: H3Mat::load(w, gpu, &format!("{bp}.mlp.linear_fc1"), false, false)?,
            fc2: H3Mat::load(w, gpu, &format!("{bp}.mlp.linear_fc2"), false, false)?,
        });
    }
    struct VMerger {
        norm: (DeviceVec, usize),
        fc1: H3Mat,
        fc2: H3Mat,
    }
    let load_merger = |w: &mut Weights, mp: &str| -> Result<VMerger> {
        Ok(VMerger {
            norm: load_ln_mod(w, gpu, &format!("{mp}.norm"))?,
            fc1: H3Mat::load(w, gpu, &format!("{mp}.linear_fc1"), false, false)?,
            fc2: H3Mat::load(w, gpu, &format!("{mp}.linear_fc2"), false, false)?,
        })
    };
    let merger = load_merger(w, &format!("{prefix}.merger"))?;
    if merger.fc2.n != expected_out {
        candle_core::bail!("vision merger output dim {} != text encoder hidden {expected_out}", merger.fc2.n);
    }
    let mut deep_mergers = Vec::new();
    for i in 0..3 {
        let mp = format!("{prefix}.deepstack_merger_list.{i}");
        if w.has(&format!("{mp}.linear_fc1.weight")) {
            deep_mergers.push(load_merger(w, &mp)?);
        }
    }
    let deep_indices: [usize; 3] = if num_blocks == 24 { [5, 11, 17] } else { [8, 16, 24] };

    let run_merger = |r: &mut dyn ChainRecorder, m: &VMerger, x: &DeviceVec, n: usize, normed: &DeviceVec, h: &DeviceVec, g: &DeviceVec, out: &DeviceVec| {
        let (mods, width) = (&m.norm.0, m.norm.1);
        let rows = n * d / width;
        r.norm_mod_rows(x, normed, rows, width, mods, 0, Some(width), RowNorm::Layer, VIS_EPS);
        m.fc1.forward(r, normed, h, n / 4, true, false, None);
        r.gelu_erf(h, g, (n / 4) * merged);
        m.fc2.forward(r, g, out, n / 4, true, false, None);
    };

    let mut out_feats = Vec::with_capacity(images.len());
    for img in images {
        let (h_bar, w_bar) = vision_dims(img.height() as usize, img.width() as usize);
        let (gh, gw) = (h_bar / VIS_PATCH, w_bar / VIS_PATCH);
        let (mh, mw) = (gh / VIS_MERGE, gw / VIS_MERGE);
        let n = gh * gw;
        let resized = img.resize_exact(w_bar as u32, h_bar as u32, image::imageops::FilterType::Triangle).to_rgb8();
        let raw = resized.as_raw();

        // Build patches in 2x2 spatial-merge window order: (my, mx, dy, dx), each [3, 2, 16, 16] normalized to [-1, 1].
        let mut patches = vec![0.0f32; n * patch_dim];
        let mut pos_emb = vec![0.0f32; n * d];
        let mut rope_tab = Vec::with_capacity(n * hd);
        let gs_m1 = (grid_side - 1) as f32;
        let mut pi = 0usize;
        for my in 0..mh {
            for mx in 0..mw {
                for dy in 0..VIS_MERGE {
                    for dx in 0..VIS_MERGE {
                        let y = my * VIS_MERGE + dy;
                        let x = mx * VIS_MERGE + dx;
                        // Patch pixels (duplicate single frame across temporal pair t=0,1).
                        let dst_p = &mut patches[pi * patch_dim..(pi + 1) * patch_dim];
                        for py in 0..VIS_PATCH {
                            let iy = y * VIS_PATCH + py;
                            for px in 0..VIS_PATCH {
                                let ix = x * VIS_PATCH + px;
                                let off = (iy * w_bar + ix) * 3;
                                let p_idx = py * VIS_PATCH + px;
                                for c in 0..3 {
                                    let val = (raw[off + c] as f32) * (2.0 / 255.0) - 1.0;
                                    dst_p[c * 512 + p_idx] = val;
                                    dst_p[c * 512 + 256 + p_idx] = val;
                                }
                            }
                        }
                        // Bilinear learned position embedding.
                        let yy = (y as f32) * gs_m1 / ((gh - 1).max(1) as f32);
                        let xx = (x as f32) * gs_m1 / ((gw - 1).max(1) as f32);
                        let (y0, x0) = (yy.floor() as usize, xx.floor() as usize);
                        let (fy, fx) = (yy - y0 as f32, xx - x0 as f32);
                        let row = &mut pos_emb[pi * d..(pi + 1) * d];
                        for (py, px, wt) in [
                            (y0, x0, (1.0 - fy) * (1.0 - fx)),
                            (y0, (x0 + 1).min(grid_side - 1), (1.0 - fy) * fx),
                            ((y0 + 1).min(grid_side - 1), x0, fy * (1.0 - fx)),
                            ((y0 + 1).min(grid_side - 1), (x0 + 1).min(grid_side - 1), fy * fx),
                        ] {
                            let g = &pos_table[(py * grid_side + px) * d..(py * grid_side + px + 1) * d];
                            for (a, &gv) in row.iter_mut().zip(g) {
                                *a += gv * wt;
                            }
                        }
                        // 2D vision rotary table (row pairs then column pairs, NeoX).
                        for coord in [y, x] {
                            for j in 0..(hd / 4) {
                                let a = (coord as f64) / 10_000.0f64.powf((j as f64) / ((hd / 4) as f64));
                                rope_tab.push(a.sin() as f32);
                                rope_tab.push(a.cos() as f32);
                            }
                        }
                        pi += 1;
                    }
                }
            }
        }

        let v = |len: usize| gpu.vec(len.max(1));
        let (pd, posd, td) = (v(n * patch_dim), v(n * d), v(n * hd));
        gpu.upload(&pd, &patches);
        gpu.upload(&posd, &pos_emb);
        gpu.upload(&td, &rope_tab);
        let (x, normed, qkv, q, k, vv, kv, o) = (
            v(n * d), v(n * d), v(n * 3 * d), v(n * d), v(n * d), v(n * d), v(n * 2 * d), v(n * d),
        );
        let att = v(gpu.attention_rows_full_out_len(n, heads, hd, n));
        let (f, fg) = (v(n * ff), v(n * ff));
        let (mn, mh_b, mg_b) = (v((n / 4) * merged), v((n / 4) * merged), v((n / 4) * merged));
        let deep_devs: Vec<DeviceVec> = (0..deep_mergers.len()).map(|_| v((n / 4) * expected_out)).collect();
        let emb_dev = v((n / 4) * expected_out);

        {
            let mut rec = gpu.begin();
            rec.keep_groups(false);
            patch_mat.forward(&mut *rec, &pd, &x, n, false, true, None);
            rec.add(&x, &posd);
            rec.send();
        }
        let scale = 1.0 / (hd as f32).sqrt();
        for (bi, b) in blocks.iter().enumerate() {
            let mut rec = gpu.begin();
            rec.keep_groups(false);
            rec.norm_mod_rows(&x, &normed, n, d, &b.n1, 0, Some(d), RowNorm::Layer, VIS_EPS);
            b.qkv.forward(&mut *rec, &normed, &qkv, n, true, false, None);
            rec.copy_cols(&qkv, &q, n, d, 3 * d, 0);
            rec.copy_cols(&qkv, &k, n, d, 3 * d, d);
            rec.copy_cols(&qkv, &vv, n, d, 3 * d, 2 * d);
            rec.rope_rows(&q, n, heads, hd, &td, true);
            rec.rope_rows(&k, n, heads, hd, &td, true);
            rec.store_rows(&k, &kv, n, d, 0, 2 * d, 0);
            rec.store_rows(&vv, &kv, n, d, 0, 2 * d, d);
            rec.attention_rows_full(&q, &kv, &att, n, heads, heads, hd, n, scale);
            b.proj.forward(&mut *rec, &first(&att, n * d), &o, n, true, false, None);
            rec.add(&x, &o);
            rec.norm_mod_rows(&x, &normed, n, d, &b.n2, 0, Some(d), RowNorm::Layer, VIS_EPS);
            b.fc1.forward(&mut *rec, &normed, &f, n, true, false, None);
            rec.gelu(&f, &fg, n * ff);
            b.fc2.forward(&mut *rec, &fg, &o, n, true, false, None);
            rec.add(&x, &o);
            if let Some(j) = deep_indices.iter().position(|&l| l == bi) {
                if let Some(dm) = deep_mergers.get(j) {
                    run_merger(&mut *rec, dm, &x, n, &mn, &mh_b, &mg_b, &deep_devs[j]);
                }
            }
            rec.send();
        }
        let mut rec = gpu.begin();
        rec.keep_groups(false);
        run_merger(&mut *rec, &merger, &x, n, &mn, &mh_b, &mg_b, &emb_dev);
        rec.read(&emb_dev);
        for dd in &deep_devs {
            rec.read(dd);
        }
        let mut reads = rec.finish().into_iter();
        let embedding = reads.next().ok_or_else(|| err("failed to read vision embedding"))?;
        let deep = (0..deep_devs.len())
            .map(|_| reads.next().ok_or_else(|| err("failed to read DeepStack features")))
            .collect::<Result<Vec<_>>>()?;
        out_feats.push(VisionFeatures { embedding, deep, mh, mw });
    }
    Ok(out_feats)
}

/// Encode one or more prompts (optionally with reference images) using Qwen3-VL streamed layer-by-layer
/// on `gpu`. Automatically releases all LLM & vision GPU allocations before returning so the full
/// card is available for the MiniMax-H3 DiT.
#[allow(clippy::too_many_arguments)]
pub fn encode_prompts(
    checkpoint: &Path,
    tokenizer_path: Option<&Path>,
    mmproj_path: Option<&Path>,
    connector_path: Option<&Path>,
    gpu: &ggml_rs_wgpu::WgpuBackend,
    prompts: &[String],
    ref_images: &[DynamicImage],
    mode: PromptMode,
    mut report: impl FnMut(usize, usize),
) -> Result<Vec<EncodedPrompt>> {
    let mut w = Weights::open(checkpoint)?;
    let tok = Tok::open(tokenizer_path, checkpoint, mode)?;
    let image_pad = tok.image_pad_id();

    let prefix = ["model.language_model", "language_model", "model", ""]
        .into_iter()
        .find(|p| {
            let key = if p.is_empty() { "embed_tokens.weight".to_string() } else { format!("{p}.embed_tokens.weight") };
            w.has(&key)
        })
        .ok_or_else(|| err("text encoder missing embed_tokens.weight (expected Qwen3-VL-32B/8B/4B GGUF or safetensors)"))?;
    let k_pfx = |s: &str| if prefix.is_empty() { s.to_string() } else { format!("{prefix}.{s}") };

    let emb_key = k_pfx("embed_tokens.weight");
    let emb_shape = w.shape(&emb_key)?;
    let &[vocab, d] = emb_shape.as_slice() else {
        candle_core::bail!("embed_tokens.weight: invalid shape {emb_shape:?}");
    };
    let num_layers = (0..).take_while(|&i| w.has(&k_pfx(&format!("layers.{i}.input_layernorm.weight")))).count();
    let qn_shape = w.shape(&k_pfx("layers.0.self_attn.q_norm.weight"))?;
    let hd = qn_shape[0];
    let q_shape = w.shape(&k_pfx("layers.0.self_attn.q_proj.weight"))?;
    let k_shape = w.shape(&k_pfx("layers.0.self_attn.k_proj.weight"))?;
    let g_shape = w.shape(&k_pfx("layers.0.mlp.gate_proj.weight"))?;
    let heads = q_shape[0] / hd;
    let kv_heads = k_shape[0] / hd;
    let ff = g_shape[0];

    let connector = connector_path
        .map(|p| TextConnector::load(p, d))
        .transpose()?;

    // Select 1-based layer tap indices (`llm_conditioner.cpp:718`):
    // - Qwen3-VL-32B (50 or 64 layers): layer 50 unnormed (`layers[49]`).
    // - Qwen3-VL-4B + P-H3-Image connector: {13, 19, 25, 31, 37} (37 = final normed).
    // - Qwen3-VL-4B/8B + ClipProj connector: layer 24.
    let tap_layers: Vec<usize> = match &connector {
        Some(TextConnector::Ph3 { .. }) => {
            if d != 2560 || num_layers != 36 {
                candle_core::bail!("P-H3-Image text connector requires Qwen3-VL-4B (36 layers, hidden=2560)");
            }
            vec![13, 19, 25, 31, 37]
        }
        Some(TextConnector::ClipProj { .. }) => vec![24],
        None => {
            if d != 5120 || num_layers < 50 {
                candle_core::bail!(
                    "MiniMax-H3 requires Qwen3-VL-32B (hidden=5120, >=50 layers; got hidden={d}, layers={num_layers}), or Qwen3-VL-4B/8B with `connector`"
                );
            }
            vec![50]
        }
    };
    let run_layers = tap_layers.iter().copied().max().unwrap_or(50).min(num_layers);
    let need_final_norm = tap_layers.iter().any(|&t| t > num_layers);

    // Encode reference images first (if vision weights exist either embedded or in `mmproj`).
    let vision_feats = if !ref_images.is_empty() {
        if let Some(mp) = mmproj_path {
            let mut vw = Weights::open(mp)?;
            let vp = find_vision_prefix(&vw).ok_or_else(|| err("mmproj has no Qwen3-VL vision tensors"))?;
            encode_vision_images(&mut vw, vp, gpu, ref_images, d)?
        } else if let Some(vp) = find_vision_prefix(&w) {
            encode_vision_images(&mut w, vp, gpu, ref_images, d)?
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    // Build prompt token IDs, 3D MRoPE positions, vision spans, and modality tags.
    let image_prefix: String = (1..=vision_feats.len())
        .map(|i| match mode {
            PromptMode::Image => format!("Picture {i}: <|vision_start|><|image_pad|><|vision_end|>"),
            PromptMode::Video => format!("<Picture {i}>: <|vision_start|><|image_pad|><|vision_end|>"),
        })
        .collect();

    struct PromptBuf {
        s: usize,
        spans: Vec<(usize, usize)>,
        tags: Vec<u8>,
        x: DeviceVec,
        deep: DeviceVec,
        norm: DeviceVec,
        q: DeviceVec,
        k: DeviceVec,
        v: DeviceVec,
        qq: DeviceVec,
        kk: DeviceVec,
        o: DeviceVec,
        g: DeviceVec,
        u: DeviceVec,
        act: DeviceVec,
        kv: DeviceVec,
        att: DeviceVec,
        table: DeviceVec,
        taps: Vec<Vec<f32>>,
    }

    let mut bufs = Vec::with_capacity(prompts.len());
    for raw_prompt in prompts {
        let full_text = format!("{image_prefix}{raw_prompt}");
        let tokens = tok.encode(&full_text)?;
        let mut ids = Vec::with_capacity(tokens.len() + 64);
        let mut spans = Vec::new();
        let mut positions = Vec::with_capacity(tokens.len() + 64);
        let mut pos = 0usize;
        for id in tokens {
            if id == image_pad && spans.len() < vision_feats.len() {
                let vf = &vision_feats[spans.len()];
                let count = vf.mh * vf.mw;
                spans.push((ids.len(), count));
                for y in 0..vf.mh {
                    for x in 0..vf.mw {
                        ids.push(id);
                        positions.push([pos, pos + y, pos + x]);
                    }
                }
                pos += vf.mh.max(vf.mw);
            } else {
                ids.push(id);
                positions.push([pos; 3]);
                pos += 1;
            }
            if ids.len() >= MAX_TEXT_TOKENS {
                break;
            }
        }
        if ids.is_empty() {
            candle_core::bail!("prompt encoded to zero tokens");
        }
        let s = ids.len();
        if let Some(&bad) = ids.iter().find(|&&id| id as usize >= vocab) {
            candle_core::bail!("token id {bad} exceeds vocab size {vocab}");
        }
        let mut x0 = w.rows(&emb_key, &ids)?;
        // Replace <|image_pad|> embeddings with vision features.
        for (&(start, len), vf) in spans.iter().zip(&vision_feats) {
            let take = len.min(s.saturating_sub(start));
            x0[start * d..(start + take) * d].copy_from_slice(&vf.embedding[..take * d]);
        }
        // Build per-token modality tags (`llm_conditioner.cpp:1538-1549`):
        // default 1 (text); vision span including <|vision_start|> and <|vision_end|> = 0.
        let mut tags = vec![1u8; s];
        for &(start, len) in &spans {
            let lo = start.saturating_sub(1);
            let hi = (start + len + 1).min(s);
            tags[lo..hi].fill(0);
        }
        // Qwen3-VL interleaved 3-axis MRoPE table (`[sin, cos]` per pair, NeoX).
        let mut table = Vec::with_capacity(s * hd);
        for p in &positions {
            for j in 0..(hd / 2) {
                let axis = if j < 60 && j % 3 != 0 { j % 3 } else { 0 };
                let angle = (p[axis] as f64) / ROPE_THETA.powf((j as f64) / ((hd / 2) as f64));
                table.push(angle.sin() as f32);
                table.push(angle.cos() as f32);
            }
        }

        let xd = gpu.vec(s * d);
        gpu.upload(&xd, &x0);
        let td = gpu.vec(s * hd);
        gpu.upload(&td, &table);
        let att_len = gpu.attention_rows_out_len(s, heads, hd, s);
        bufs.push(PromptBuf {
            s,
            spans,
            tags,
            x: xd,
            deep: gpu.vec(if vision_feats.is_empty() { 1 } else { s * d }),
            norm: gpu.vec(s * d),
            q: gpu.vec(s * heads * hd),
            k: gpu.vec(s * kv_heads * hd),
            v: gpu.vec(s * kv_heads * hd),
            qq: gpu.vec(s * heads * hd),
            kk: gpu.vec(s * kv_heads * hd),
            o: gpu.vec(s * d),
            g: gpu.vec(s * ff),
            u: gpu.vec(s * ff),
            act: gpu.vec(s * ff),
            kv: gpu.vec(s * 2 * kv_heads * hd),
            att: gpu.vec(att_len),
            table: td,
            taps: Vec::with_capacity(tap_layers.len()),
        });
    }

    let up_1d = |w: &mut Weights, key: &str, expect: usize| -> Result<DeviceVec> {
        let v = w.tensor(key, &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        if v.len() != expect {
            candle_core::bail!("{key}: expected {expect}, got {}", v.len());
        }
        let dv = gpu.vec(expect);
        gpu.upload(&dv, &v);
        Ok(dv)
    };

    let scale = 1.0 / (hd as f32).sqrt();
    let kv_row = 2 * kv_heads * hd;

    // Stream LLM decoder layers with a 1-layer lookahead background reader (`sync_channel(1)`)
    // so NVMe disk I/O for layer `li + 1` overlaps PCIe DMA upload and GPU compute of layer `li`.
    struct PrefetchedLlmLayer {
        in_norm: Vec<f32>,
        post_norm: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        q_proj: PreMat,
        k_proj: PreMat,
        v_proj: PreMat,
        o_proj: PreMat,
        gate_proj: PreMat,
        up_proj: PreMat,
        down_proj: PreMat,
    }
    let (tx, rx) = std::sync::mpsc::sync_channel::<Result<PrefetchedLlmLayer>>(1);
    let ckpt_owned = checkpoint.to_path_buf();
    let pfx_owned = prefix.to_string();
    let reader = std::thread::spawn(move || {
        let mut rw = match Weights::open(&ckpt_owned) {
            Ok(rw) => rw,
            Err(e) => {
                let _ = tx.send(Err(e));
                return;
            }
        };
        let read_1d = |rw: &mut Weights, key: &str, expect: usize| -> Result<Vec<f32>> {
            let v = rw.tensor(key, &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            if v.len() != expect {
                candle_core::bail!("{key}: expected {expect}, got {}", v.len());
            }
            Ok(v)
        };
        for li in 0..run_layers {
            let lp = if pfx_owned.is_empty() {
                format!("layers.{li}")
            } else {
                format!("{pfx_owned}.layers.{li}")
            };
            let item = (|| -> Result<PrefetchedLlmLayer> {
                Ok(PrefetchedLlmLayer {
                    in_norm: read_1d(&mut rw, &format!("{lp}.input_layernorm.weight"), d)?,
                    post_norm: read_1d(&mut rw, &format!("{lp}.post_attention_layernorm.weight"), d)?,
                    q_norm: read_1d(&mut rw, &format!("{lp}.self_attn.q_norm.weight"), hd)?,
                    k_norm: read_1d(&mut rw, &format!("{lp}.self_attn.k_norm.weight"), hd)?,
                    q_proj: PreMat::read_host(&mut rw, &format!("{lp}.self_attn.q_proj"), false)?,
                    k_proj: PreMat::read_host(&mut rw, &format!("{lp}.self_attn.k_proj"), false)?,
                    v_proj: PreMat::read_host(&mut rw, &format!("{lp}.self_attn.v_proj"), false)?,
                    o_proj: PreMat::read_host(&mut rw, &format!("{lp}.self_attn.o_proj"), false)?,
                    gate_proj: PreMat::read_host(&mut rw, &format!("{lp}.mlp.gate_proj"), false)?,
                    up_proj: PreMat::read_host(&mut rw, &format!("{lp}.mlp.up_proj"), false)?,
                    down_proj: PreMat::read_host(&mut rw, &format!("{lp}.mlp.down_proj"), false)?,
                })
            })();
            if tx.send(item).is_err() {
                break;
            }
        }
    });
    let up_host = |vals: &[f32]| -> DeviceVec {
        let dv = gpu.vec(vals.len());
        gpu.upload(&dv, vals);
        dv
    };

    let mut prev_layer = None;
    for li in 0..run_layers {
        let pf = rx
            .recv()
            .map_err(|_| err("text encoder prefetch thread exited unexpectedly"))??;
        let in_norm = up_host(&pf.in_norm);
        let post_norm = up_host(&pf.post_norm);
        let q_norm = up_host(&pf.q_norm);
        let k_norm = up_host(&pf.k_norm);
        let q_proj = pf.q_proj.upload(gpu, false)?;
        let k_proj = pf.k_proj.upload(gpu, false)?;
        let v_proj = pf.v_proj.upload(gpu, false)?;
        let o_proj = pf.o_proj.upload(gpu, false)?;
        let gate_proj = pf.gate_proj.upload(gpu, false)?;
        let up_proj = pf.up_proj.upload(gpu, false)?;
        let down_proj = pf.down_proj.upload(gpu, false)?;

        let inject_deep = li < 3 && !vision_feats.is_empty() && vision_feats.iter().all(|vf| vf.deep.len() > li);
        if inject_deep {
            for p in &bufs {
                let mut host = vec![0.0f32; p.s * d];
                for (&(start, len), vf) in p.spans.iter().zip(&vision_feats) {
                    let take = len.min(p.s.saturating_sub(start));
                    host[start * d..(start + take) * d].copy_from_slice(&vf.deep[li][..take * d]);
                }
                gpu.upload(&p.deep, &host);
            }
        }

        let want_tap = tap_layers.contains(&(li + 1));
        let mut rec = gpu.begin();
        rec.keep_groups(false);
        for p in &bufs {
            let s = p.s;
            rec.rmsnorm_rows(&p.x, &in_norm, &p.norm, s, EPS);
            q_proj.forward(&mut *rec, &p.norm, &p.q, s, true, true, None);
            k_proj.forward(&mut *rec, &p.norm, &p.k, s, true, true, None);
            v_proj.forward(&mut *rec, &p.norm, &p.v, s, true, true, None);
            rec.rmsnorm_rows(&p.q, &q_norm, &p.qq, s * heads, EPS);
            rec.rmsnorm_rows(&p.k, &k_norm, &p.kk, s * kv_heads, EPS);
            rec.rope_rows(&p.qq, s, heads, hd, &p.table, true);
            rec.rope_rows(&p.kk, s, kv_heads, hd, &p.table, true);
            rec.store_rows(&p.kk, &p.kv, s, kv_heads * hd, 0, kv_row, 0);
            rec.store_rows(&p.v, &p.kv, s, kv_heads * hd, 0, kv_row, kv_heads * hd);
            rec.attention_rows(&p.qq, &p.kv, &p.att, s, heads, kv_heads, hd, 0, None, scale);
            o_proj.forward(&mut *rec, &first(&p.att, s * heads * hd), &p.o, s, true, true, None);
            rec.add(&p.x, &p.o);

            rec.rmsnorm_rows(&p.x, &post_norm, &p.norm, s, EPS);
            gate_proj.forward(&mut *rec, &p.norm, &p.g, s, true, true, None);
            up_proj.forward(&mut *rec, &p.norm, &p.u, s, true, true, None);
            rec.silu_mul(&p.g, &p.u, &p.act, s * ff);
            down_proj.forward(&mut *rec, &p.act, &p.o, s, true, true, None);
            rec.add(&p.x, &p.o);

            if inject_deep {
                rec.add(&p.x, &p.deep);
            }
            if want_tap {
                rec.read(&p.x);
            }
        }
        if want_tap {
            let reads = rec.finish();
            prev_layer = None;
            for (p, r) in bufs.iter_mut().zip(reads) {
                p.taps.push(r);
            }
        } else {
            rec.send();
            prev_layer = Some((
                in_norm, post_norm, q_norm, k_norm, q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj,
            ));
        }
        report(li + 1, run_layers);
    }
    drop(prev_layer);
    drop(rx);
    let _ = reader.join();

    if need_final_norm {
        let fn_key = k_pfx("norm.weight");
        let final_norm = up_1d(&mut w, &fn_key, d)?;
        let mut rec = gpu.begin();
        rec.keep_groups(false);
        for p in &bufs {
            rec.rmsnorm_rows(&p.x, &final_norm, &p.norm, p.s, EPS);
            rec.read(&p.norm);
        }
        for (p, r) in bufs.iter_mut().zip(rec.finish()) {
            p.taps.push(r);
        }
    }

    let mut results = Vec::with_capacity(bufs.len());
    for p in bufs {
        let hidden = match &connector {
            Some(conn) => conn.apply(&p.taps, p.s)?,
            None => p.taps.into_iter().next().ok_or_else(|| err("missing text encoder tap"))?,
        };
        let dim = hidden.len() / p.s;
        if hidden.iter().any(|v| !v.is_finite()) {
            candle_core::bail!("nonfinite hidden states from MiniMax-H3 text encoder");
        }
        results.push(EncodedPrompt { hidden, seq_len: p.s, dim, tags: p.tags });
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_tokenizer_registers_minimax_dialogue_tokens_when_present() {
        let path = Path::new("E:/models/MiniMax-H3/FL2VA/processor/tokenizer.json");
        if !path.is_file() {
            return;
        }
        let tok = Tok::open(Some(path), path, PromptMode::Video).expect("open video tokenizer");
        let Tok::Json(ref inner) = tok else { panic!("expected Json tokenizer") };
        for (i, &sym) in MINIMAX_EXTRA_TOKENS.iter().enumerate() {
            assert_eq!(
                inner.token_to_id(sym),
                Some(151_669 + i as u32),
                "unexpected token id for {sym}"
            );
        }
        let ids = tok.encode("He says: <d>[English] Wait!</d>").expect("encode");
        assert!(ids.contains(&151_669), "expected <d> (151669) in {ids:?}");
        assert!(ids.contains(&151_670), "expected </d> (151670) in {ids:?}");
    }
}
