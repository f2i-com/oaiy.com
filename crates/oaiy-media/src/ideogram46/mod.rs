//! Ideogram 4.6 dev: native Rust text-to-image and multi-reference image editing on WebGPU.
//!
//! Matches `ideogram-ai/Ideogram-4.6-dev` (`diffusers` `Ideogram46Pipeline` /
//! `Ideogram46Transformer2DModel`, official `ideogram-oss/ideogram4.6`, and
//! `stable-diffusion.cpp` `ideogram4.hpp`):
//! - Text encoder: Qwen3-VL-8B language model (`36` layers, `D = 4096`), tapping 13 hidden
//!   states `(0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)` before the final norm and
//!   interleaving `(T, 4096, 13) -> (T, 53248)`. Supports safetensors (BF16/F16/F32/INT8-ConvRot/
//!   W4A8) and GGUF checkpoints.
//! - Transformer: 34-layer single-stream DiT (`hidden = 4608`, `18 x 256` heads, SwiGLU
//!   `12288`, AdaLN `512`, 3-axis interleaved MRoPE with `rope_theta = 5_000_000`,
//!   `mrope_section = (24, 20, 20)` and `IMAGE_POSITION_OFFSET = 65536`). Supports both
//!   ComfyUI/GGUF fused `attention.qkv`/`attention.o` and Diffusers split
//!   `attention.to_q/to_k/to_v`/`attention.to_out.0` checkpoints across BF16/F16/F32/INT8/W4A8/GGUF.
//! - VAE: Flux.2 32-channel KL autoencoder (`flux2-vae.safetensors` / `ae.safetensors` /
//!   `ideogram46_vae_bf16.safetensors` / diffusers `vae/` folder), normalized with Ideogram 4.6's
//!   exact 128-element `LATENT_SHIFT` and `LATENT_SCALE` in `(dy, dx, c)` patch order.
//! - Schedule: Resolution-aware logit-normal flow-matching schedule (`steps = 12`, `mu = 1.25`,
//!   `std = 2.25`, `alpha = 0.25`), CFG-free by default (`cfg = 1.0`, optional `cfg > 1.0`).
//! - Editing: Up to 16 reference images packed in `4x4` reference latent patches (`512` dims,
//!   up to `20480` total reference tokens), with optional pure-Rust `diff_snapback` pixel
//!   restoration.

pub mod snapback;
#[cfg(feature = "webgpu")]
pub mod webgpu;

use oaiy_engine::json::Json;
use std::{io::Write, path::PathBuf, time::Instant};

pub const DEFAULT_STEPS: usize = 12;
pub const DEFAULT_MU: f64 = 1.25;
pub const DEFAULT_STD: f64 = 2.25;
pub const DEFAULT_ALPHA: f64 = 0.25;
pub const LOGSNR_MIN: f64 = -15.0;
pub const LOGSNR_MAX: f64 = 18.0;
pub const PATCH_SIZE: usize = 2;
pub const REFERENCE_PATCH_SIZE: usize = 4;
pub const AE_CHANNELS: usize = 32;
pub const VAE_SCALE_FACTOR: usize = 8;
pub const MIN_IMAGE_SIDE: usize = 256;
pub const MAX_IMAGE_SIDE: usize = 8192;
pub const MAX_IMAGE_PIXELS: usize = 4096 * 4096;
pub const MAX_ASPECT_RATIO: f64 = 6.0;
pub const MAX_REFERENCE_TOKENS: usize = 20_480;
pub const MAX_REFERENCES: usize = 16;
pub const IMAGE_POSITION_OFFSET: usize = 65_536;
pub const DEFAULT_ROPE_THETA: f64 = 5_000_000.0;
pub const DEFAULT_MROPE_SECTION: [usize; 3] = [24, 20, 20];

/// Exact 128-element latent normalization shift in `(dy, dx, c)` (`2 x 2 x 32`) order
/// from `ideogram-oss/ideogram4.6/src/ideogram4/latent_norm.py`.
#[allow(clippy::excessive_precision)]
pub const LATENT_SHIFT: [f32; 128] = [
    0.01984364, 0.10149707, 0.29689495, 0.27188619, -0.21445648, -0.15979549, 0.05021099, -0.15083604,
    -0.15360136, -0.20131799, 0.01922352, 0.0622626, 0.10140969, -0.06739428, 0.3758261, -0.233712,
    0.35164491, -0.02590912, -0.0271935, -0.10833897, -0.1476848, -0.01130957, -0.2298372, 0.23526423,
    -0.10893522, 0.11957631, 0.04047799, 0.3134589, -0.17225064, -0.18646109, -0.34691978, -0.03571246,
    0.02583857, 0.10190072, 0.28402294, 0.26952152, -0.21634675, -0.17938656, 0.04358909, -0.15007621,
    -0.1548502, -0.18971131, 0.02710861, 0.05609494, 0.10697846, -0.06854968, 0.38167698, -0.24269937,
    0.35705471, -0.03063305, -0.02946109, -0.11244286, -0.14336038, -0.01362137, -0.21863696, 0.23228983,
    -0.11739769, 0.11693044, 0.02563311, 0.31356594, -0.17420591, -0.19006285, -0.34905377, -0.04025005,
    0.01924137, 0.07652984, 0.2995608, 0.2628057, -0.22011674, -0.12715361, 0.04879879, -0.14075719,
    -0.15935895, -0.2123584, 0.01974813, 0.05523547, 0.10011992, -0.06428964, 0.37781868, -0.21491644,
    0.34254215, -0.03153528, -0.0310082, -0.10761415, -0.14730405, -0.02475182, -0.2285588, 0.2515081,
    -0.10445128, 0.12446, 0.07062869, 0.30880162, -0.18016875, -0.18869164, -0.34533499, -0.0129177,
    0.02578168, 0.07993659, 0.28642181, 0.26038408, -0.22459419, -0.14820155, 0.04059549, -0.14043529,
    -0.16111187, -0.2020305, 0.02602069, 0.04852717, 0.10432153, -0.06309942, 0.38402443, -0.22397003,
    0.34814481, -0.03774432, -0.03381438, -0.11245691, -0.14128767, -0.02853208, -0.21752016, 0.24872463,
    -0.11399775, 0.1222687, 0.05620835, 0.309178, -0.18065738, -0.19401479, -0.34495114, -0.01760592,
];

/// Exact 128-element latent normalization scale in `(dy, dx, c)` (`2 x 2 x 32`) order
/// from `ideogram-oss/ideogram4.6/src/ideogram4/latent_norm.py`.
#[allow(clippy::excessive_precision)]
pub const LATENT_SCALE: [f32; 128] = [
    1.63933691, 1.70204478, 1.73642566, 1.90004803, 1.6675316, 1.69059584, 1.56853198, 1.62314944,
    1.89106626, 1.58086668, 1.60822129, 1.60962993, 1.63322129, 1.56074359, 1.73419528, 1.7919265,
    1.64040632, 1.66802808, 1.60390303, 1.75480492, 1.63187587, 1.64334594, 1.61722884, 1.60146046,
    1.63459219, 1.55291476, 1.68771497, 1.68415657, 1.78966054, 1.66631641, 1.65626686, 1.65976433,
    1.63487607, 1.69513249, 1.72933756, 1.91310663, 1.67035057, 1.72286863, 1.56719251, 1.61934825,
    1.88628859, 1.56911539, 1.59455129, 1.60829869, 1.62470611, 1.56052853, 1.73677003, 1.77563606,
    1.63732541, 1.66370527, 1.59508952, 1.75153949, 1.63029275, 1.64517667, 1.61659342, 1.59722044,
    1.64103121, 1.5408531, 1.68610394, 1.67772755, 1.78998563, 1.66621713, 1.65458955, 1.66041308,
    1.64710857, 1.68163503, 1.74000294, 1.92784786, 1.67411194, 1.67395548, 1.57406532, 1.62199356,
    1.87618195, 1.5584375, 1.57438785, 1.61711053, 1.63094305, 1.55644029, 1.73124302, 1.80666627,
    1.6463621, 1.65932006, 1.60816188, 1.75682671, 1.64695873, 1.63121722, 1.61380832, 1.60478651,
    1.63396035, 1.53505068, 1.65534289, 1.67132281, 1.80317197, 1.6767314, 1.65700938, 1.68426259,
    1.65339716, 1.67540638, 1.73298504, 1.94067348, 1.67893609, 1.70635117, 1.5730906, 1.61928553,
    1.87148809, 1.56244866, 1.56697152, 1.61584394, 1.62759496, 1.55480378, 1.73484107, 1.79055143,
    1.64688773, 1.66121492, 1.60135887, 1.75254572, 1.64798332, 1.62989921, 1.61381592, 1.60792883,
    1.63939668, 1.53075757, 1.65371318, 1.66801185, 1.80029087, 1.67591476, 1.65655173, 1.68533454,
];

/// Inverse standard normal CDF (`torch.special.ndtri`), Acklam's rational approximation
/// (relative error < 1.15e-9 across `(0, 1)`, returning `-inf` at `0` and `+inf` at `1`).
pub fn ndtri(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Resolution-aware logit-normal schedule mean (`base_mu + alpha * ln((width * height) / (512 * 512))`).
pub fn resolution_aware_mu(width: usize, height: usize, base_mu: f64, alpha: f64) -> f64 {
    let pixels = (width as f64) * (height as f64);
    let base_pixels = 512.0 * 512.0;
    base_mu + alpha * (pixels / base_pixels).ln()
}

/// Ideogram 4.6 logit-normal sigma schedule (`steps + 1` decreasing values from noise `~0.9999`
/// down to terminal `0.0`, matching `Ideogram46Pipeline._logit_normal_sigmas` +
/// `FlowMatchEulerDiscreteScheduler`).
pub fn logit_normal_sigmas(steps: usize, mu: f64, std: f64) -> Vec<f32> {
    if steps == 0 {
        return vec![0.0];
    }
    let t_min = 1.0 / (1.0 + (0.5 * LOGSNR_MAX).exp());
    let t_max = 1.0 / (1.0 + (0.5 * LOGSNR_MIN).exp());
    let mut t_vals = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let u = i as f64 / steps as f64;
        let z = ndtri(u);
        let y = mu + std * z;
        let expit = if y.is_infinite() {
            if y.is_sign_positive() { 1.0 } else { 0.0 }
        } else {
            1.0 / (1.0 + (-y).exp())
        };
        let t = (1.0 - expit).clamp(t_min, t_max);
        t_vals.push(t);
    }
    // Convert model time (0 = noise, 1 = clean) -> sigma (1 = noise, 0 = clean), reverse,
    // drop trailing `1 - t_max`, and append terminal `0.0` (matching Diffusers scheduler).
    let mut sigmas = Vec::with_capacity(steps + 1);
    for i in (1..=steps).rev() {
        sigmas.push((1.0 - t_vals[i]) as f32);
    }
    sigmas.push(0.0);
    sigmas
}

/// Validate `(width, height)` against Ideogram 4.6's bounds.
pub fn check_image_size(name: &str, width: usize, height: usize) -> Result<(), String> {
    let min_s = width.min(height);
    let max_s = width.max(height);
    if min_s < MIN_IMAGE_SIDE
        || max_s > MAX_IMAGE_SIDE
        || width.saturating_mul(height) > MAX_IMAGE_PIXELS
        || (max_s as f64) > MAX_ASPECT_RATIO * (min_s as f64)
    {
        return Err(format!(
            "{name} is {width}x{height}, outside Ideogram 4.6 bounds (sides {MIN_IMAGE_SIDE}..={MAX_IMAGE_SIDE}, area <= {MAX_IMAGE_PIXELS}, aspect <= {MAX_ASPECT_RATIO}:1)"
        ));
    }
    Ok(())
}

/// Max pixel area encoded/decoded safely within WebGPU's 4 GiB single-buffer limit
/// (`WgpuSdxlVae` allocates `H * W * 128 * 4 = 512 bytes/pixel`; `2048 * 2048` = 2 GiB peak).
pub const MAX_VAE_SAFE_PIXELS: usize = 2048 * 2048;

/// Snap a reference image `(width, height)` to multiples of `32` (`vae_scale_factor * reference_patch_size`),
/// scaling down if area exceeds `MAX_VAE_SAFE_PIXELS` so high-resolution camera photos never exceed
/// WebGPU's 4 GiB `max_buffer_size` during Flux.2 VAE encoding.
pub fn snap_reference_size(width: usize, height: usize) -> (usize, usize) {
    let step = VAE_SCALE_FACTOR * REFERENCE_PATCH_SIZE; // 32
    let limit = MAX_IMAGE_PIXELS.min(MAX_VAE_SAFE_PIXELS);
    let scale = 1.0f64.min((limit as f64 / (width.max(1) as f64 * height.max(1) as f64)).sqrt());
    let new_w = ((width as f64 * scale) as usize / step * step).max(step);
    let new_h = ((height as f64 * scale) as usize / step * step).max(step);
    (new_w, new_h)
}

/// Snap an output size derived from a reference image to multiples of `16` (within Ideogram 4.6 & WebGPU VAE bounds).
pub fn snap_output_size_from_reference(width: usize, height: usize) -> (usize, usize) {
    let step = VAE_SCALE_FACTOR * PATCH_SIZE; // 16
    let limit = MAX_IMAGE_PIXELS.min(MAX_VAE_SAFE_PIXELS);
    let scale = 1.0f64.min((limit as f64 / (width.max(1) as f64 * height.max(1) as f64)).sqrt());
    let mut w = (((width as f64 * scale) / step as f64).round() as usize * step).clamp(MIN_IMAGE_SIDE, MAX_IMAGE_SIDE);
    let mut h = (((height as f64 * scale) / step as f64).round() as usize * step).clamp(MIN_IMAGE_SIDE, MAX_IMAGE_SIDE);
    while w.saturating_mul(h) > limit {
        if w >= h && w > MIN_IMAGE_SIDE {
            w -= step;
        } else if h > MIN_IMAGE_SIDE {
            h -= step;
        } else {
            break;
        }
    }
    (w, h)
}

/// Denormalize output image tokens `[grid_h * grid_w, 128]` with `LATENT_SCALE`/`LATENT_SHIFT`
/// and unpack `2x2` patches into `[2 * grid_h * 2 * grid_w, 32]` (HWC pixel rows for Flux.2 VAE decode).
///
/// Matches `pipeline_ideogram4_6.py:895-905`: token slot `(dy * 2 + dx) * 32 + c` maps to
/// latent pixel `(2 * gy + dy, 2 * gx + dx)`, channel `c`.
pub fn unpack_output_rows(tokens: &[f32], grid_h: usize, grid_w: usize) -> Vec<f32> {
    let lh = grid_h * PATCH_SIZE;
    let lw = grid_w * PATCH_SIZE;
    let mut latent = vec![0.0f32; lh * lw * AE_CHANNELS];
    for (at, tok) in tokens.chunks_exact(128).take(grid_h * grid_w).enumerate() {
        let (gy, gx) = (at / grid_w, at % grid_w);
        for dy in 0..PATCH_SIZE {
            for dx in 0..PATCH_SIZE {
                let slot_base = (dy * PATCH_SIZE + dx) * AE_CHANNELS;
                let pix = (gy * PATCH_SIZE + dy) * lw + (gx * PATCH_SIZE + dx);
                let dst = &mut latent[pix * AE_CHANNELS..(pix + 1) * AE_CHANNELS];
                for c in 0..AE_CHANNELS {
                    let p = slot_base + c;
                    dst[c] = tok[p] * LATENT_SCALE[p] + LATENT_SHIFT[p];
                }
            }
        }
    }
    latent
}

/// Normalize VAE-encoded reference latent moments `[lh * lw, 64]` (taking the first 32 mean
/// channels) using 2x2-tiled `LATENT_SHIFT`/`LATENT_SCALE` and pack into `4x4` reference tokens
/// `[ref_h * ref_w, 512]` in `(ry, rx, c)` order (`pipeline_ideogram4_6.py:357-369`).
pub fn pack_reference_rows(moments: &[f32], lh: usize, lw: usize) -> (Vec<f32>, usize, usize) {
    debug_assert_eq!(lh % REFERENCE_PATCH_SIZE, 0);
    debug_assert_eq!(lw % REFERENCE_PATCH_SIZE, 0);
    let ref_h = lh / REFERENCE_PATCH_SIZE;
    let ref_w = lw / REFERENCE_PATCH_SIZE;
    let ref_dim = AE_CHANNELS * REFERENCE_PATCH_SIZE * REFERENCE_PATCH_SIZE; // 512
    let mut tokens = vec![0.0f32; ref_h * ref_w * ref_dim];
    for rgy in 0..ref_h {
        for rgx in 0..ref_w {
            let tok = &mut tokens[(rgy * ref_w + rgx) * ref_dim..(rgy * ref_w + rgx + 1) * ref_dim];
            for ry in 0..REFERENCE_PATCH_SIZE {
                let ly = rgy * REFERENCE_PATCH_SIZE + ry;
                let dy = ly % PATCH_SIZE;
                for rx in 0..REFERENCE_PATCH_SIZE {
                    let lx = rgx * REFERENCE_PATCH_SIZE + rx;
                    let dx = lx % PATCH_SIZE;
                    let slot_base = (dy * PATCH_SIZE + dx) * AE_CHANNELS;
                    let tok_base = (ry * REFERENCE_PATCH_SIZE + rx) * AE_CHANNELS;
                    let mom_base = (ly * lw + lx) * (2 * AE_CHANNELS);
                    for c in 0..AE_CHANNELS {
                        let slot = slot_base + c;
                        tok[tok_base + c] = (moments[mom_base + c] - LATENT_SHIFT[slot]) / LATENT_SCALE[slot];
                    }
                }
            }
        }
    }
    (tokens, ref_h, ref_w)
}

/// Build `(t, h, w)` MRoPE position IDs for `[text_tokens, ref_tokens..., image_tokens]`
/// matching `pipeline_ideogram4_6.py:192-210` and `400-452`.
pub fn build_position_ids(
    text_len: usize,
    ref_grids: &[(usize, usize)],
    grid_h: usize,
    grid_w: usize,
) -> Vec<[f64; 3]> {
    let ref_tokens: usize = ref_grids.iter().map(|&(rh, rw)| rh * rw).sum();
    let img_tokens = grid_h * grid_w;
    let mut ids = Vec::with_capacity(text_len + ref_tokens + img_tokens);

    // 1. Text tokens: (i, i, i).
    for i in 0..text_len {
        let p = i as f64;
        ids.push([p, p, p]);
    }

    // 2. Reference image tokens anchored at `text_len`:
    //    Each grid starts at `offset = next_start + 1`, translated so first grid begins at `text_len`
    //    (which is equivalently starting `offset = text_len`, then advancing by `max(rh, rw) + 1`).
    if !ref_grids.is_empty() {
        let mut offset = text_len;
        for &(rh, rw) in ref_grids {
            for r in 0..rh {
                for c in 0..rw {
                    ids.push([offset as f64, (offset + r) as f64, (offset + c) as f64]);
                }
            }
            offset += rh.max(rw) + 1;
        }
    }

    // 3. Output image tokens starting at IMAGE_POSITION_OFFSET (65536).
    let off = IMAGE_POSITION_OFFSET as f64;
    for r in 0..grid_h {
        for c in 0..grid_w {
            ids.push([off, off + r as f64, off + c as f64]);
        }
    }
    ids
}

/// Build Ideogram 4.6 interleaved 3-axis MRoPE `(sin, cos)` table (`[seq, head_dim]`,
/// pair `k` stored as `[sin, cos]` for `ChainRecorder::rope_rows(..., neox: true)`).
///
/// Computed in f64 (downcast to f32 after trig) so `IMAGE_POSITION_OFFSET = 65536` never
/// loses precision. Interleaving matches `Ideogram46MRoPE`:
/// - `inv_freq[j] = 1 / rope_theta^(2*j / head_dim)` for `j in 0..head_dim/2`
/// - axis 1 (H) placed at `1, 4, 7, ..., 3 * mrope_section[1] - 2`
/// - axis 2 (W) placed at `2, 5, 8, ..., 3 * mrope_section[2] - 1`
/// - all other indices use axis 0 (T).
pub fn mrope_table(
    positions: &[[f64; 3]],
    head_dim: usize,
    rope_theta: f64,
    mrope_section: [usize; 3],
) -> Vec<f32> {
    let half = head_dim / 2;
    let mut inv_freq = Vec::with_capacity(half);
    let mut axis_for = vec![0usize; half];
    for j in 0..half {
        inv_freq.push(1.0 / rope_theta.powf((2 * j) as f64 / head_dim as f64));
    }
    for k in 0..mrope_section[1] {
        let idx = 1 + 3 * k;
        if idx < half {
            axis_for[idx] = 1;
        }
    }
    for k in 0..mrope_section[2] {
        let idx = 2 + 3 * k;
        if idx < half {
            axis_for[idx] = 2;
        }
    }
    let mut table = Vec::with_capacity(positions.len() * head_dim);
    for pos in positions {
        for j in 0..half {
            let angle = pos[axis_for[j]] * inv_freq[j];
            table.push(angle.sin() as f32);
            table.push(angle.cos() as f32);
        }
    }
    table
}

/// Ideogram 4.6 sinusoidal scalar timestep embedding (`transformer_ideogram4_6.py:240-269`):
/// `scaled = 1e4 * t_model`, `freq[i] = exp(i * -ln(1e4) / (half - 1))`,
/// output `[sin(scaled * freq), cos(scaled * freq)]`.
pub fn sinusoidal_timestep(t_model: f64, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let scaled = 1e4 * t_model;
    let log_scale = 1e4f64.ln() / (half.saturating_sub(1).max(1) as f64);
    let mut out = vec![0.0f32; dim];
    for i in 0..half {
        let phase = scaled * (-(i as f64) * log_scale).exp();
        out[i] = phase.sin() as f32;
        out[half + i] = phase.cos() as f32;
    }
    out
}

#[derive(Debug)]
pub struct Request {
    pub transformer: PathBuf,
    pub text_encoder: PathBuf,
    pub tokenizer: Option<PathBuf>,
    pub vae: PathBuf,
    pub output: PathBuf,
    pub prompts: Vec<String>,
    pub negative_prompt: String,
    pub references: Vec<PathBuf>,
    pub count: usize,
    pub size: Option<(usize, usize)>,
    pub steps: usize,
    pub cfg: f64,
    pub mu: f64,
    pub std: f64,
    pub alpha: f64,
    pub snapback: bool,
    pub seed: u64,
    pub device: usize,
}

impl Request {
    pub fn parse(j: &Json) -> Result<Self, String> {
        if !crate::common::job::backend_is_webgpu(j, "Ideogram 4.6")? {
            return Err("Ideogram 4.6 runs on WebGPU only: leave backend out".into());
        }
        let path = |key: &str, allow_dir: bool| -> Result<PathBuf, String> {
            let p = PathBuf::from(
                j.get(key)
                    .and_then(Json::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| format!("Ideogram 4.6 requires {key}"))?,
            );
            if !(p.is_file() || (allow_dir && p.is_dir())) {
                return Err(format!(
                    "{key} must be an existing {}: {}",
                    if allow_dir { "file or folder" } else { "file" },
                    p.display()
                ));
            }
            Ok(p)
        };
        let number = |key: &str, default: i64, min: i64, max: i64| -> Result<usize, String> {
            let v = match j.get(key) {
                None | Some(Json::Null) => default,
                Some(v) => v.as_i64().ok_or_else(|| format!("{key} must be an integer"))?,
            };
            if !(min..=max).contains(&v) {
                return Err(format!("{key} must be between {min} and {max}"));
            }
            Ok(v as usize)
        };
        let float = |key: &str, default: f64, min: f64, max: f64| -> Result<f64, String> {
            let v = match j.get(key) {
                None | Some(Json::Null) => default,
                Some(v) => v.as_f64().ok_or_else(|| format!("{key} must be a number"))?,
            };
            if !v.is_finite() || !(min..=max).contains(&v) {
                return Err(format!("{key} must be between {min} and {max}"));
            }
            Ok(v)
        };

        let transformer = path("transformer", true)?;
        let text_encoder = path("text_encoder", true)?;
        let vae = path("vae", true)?;
        let tokenizer = match j.get("tokenizer").and_then(Json::as_str).filter(|s| !s.trim().is_empty()) {
            Some(s) => {
                let p = PathBuf::from(s);
                if !p.is_file() {
                    return Err(format!("tokenizer must be an existing file: {}", p.display()));
                }
                Some(p)
            }
            None => find_sibling_tokenizer(&text_encoder, &transformer),
        };

        let count = number("n", 1, 1, 1000)?;
        let prompt = |v: &Json| v.as_str().filter(|s| !s.trim().is_empty() && s.len() <= 65536).map(str::to_owned);
        let prompts = match j.get("prompts") {
            Some(v) => v
                .as_array()
                .ok_or("prompts must be an array")?
                .iter()
                .map(|v| prompt(v).ok_or_else(|| "invalid prompt".to_owned()))
                .collect::<Result<Vec<_>, _>>()?,
            None => vec![j.get("prompt").and_then(prompt).ok_or("prompt must contain 1..65536 bytes")?],
        };
        if prompts.len() != 1 && prompts.len() != count {
            return Err("provide one reusable prompt or exactly n prompts".into());
        }
        let negative_prompt = j
            .get("negative_prompt")
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_owned();

        let references = match j.get("images") {
            None | Some(Json::Null) => Vec::new(),
            Some(v) => v
                .as_array()
                .ok_or_else(|| format!("images must be an array of up to {MAX_REFERENCES} local paths"))?
                .iter()
                .map(|v| {
                    v.as_str()
                        .filter(|s| !s.trim().is_empty())
                        .map(PathBuf::from)
                        .ok_or_else(|| "images must contain nonempty local paths".to_owned())
                })
                .collect::<Result<Vec<_>, _>>()?,
        };
        if references.len() > MAX_REFERENCES {
            return Err(format!("Ideogram 4.6 takes at most {MAX_REFERENCES} reference pictures"));
        }
        if let Some(p) = references.iter().find(|p| !p.is_file()) {
            return Err(format!("reference picture not found: {}", p.display()));
        }

        let size = match (
            j.get("width").filter(|v| !matches!(v, Json::Null)),
            j.get("height").filter(|v| !matches!(v, Json::Null)),
        ) {
            (None, None) => None,
            _ => {
                let w = number("width", 1024, MIN_IMAGE_SIDE as i64, MAX_IMAGE_SIDE as i64)?;
                let h = number("height", 1024, MIN_IMAGE_SIDE as i64, MAX_IMAGE_SIDE as i64)?;
                if w % 16 != 0 || h % 16 != 0 {
                    return Err("Ideogram 4.6 width and height must be multiples of 16".into());
                }
                check_image_size("output image", w, h)?;
                Some((w, h))
            }
        };

        let steps = number("steps", DEFAULT_STEPS as i64, 1, 100)?;
        let cfg = match j.get("cfg").or_else(|| j.get("guidance")) {
            None | Some(Json::Null) => 1.0,
            Some(v) => {
                let g = v.as_f64().ok_or("cfg must be a number")?;
                if !g.is_finite() || !(1.0..=15.0).contains(&g) {
                    return Err("cfg must be between 1.0 and 15.0".into());
                }
                g
            }
        };
        let mu = float("mu", DEFAULT_MU, -10.0, 10.0)?;
        let std = float("std", DEFAULT_STD, 0.05, 10.0)?;
        let alpha = float("alpha", DEFAULT_ALPHA, 0.0, 2.0)?;
        let snapback = j.get("snapback").and_then(Json::as_bool).unwrap_or(false);
        let seed = number("seed", 0, 0, i64::MAX - count as i64)? as u64;
        let output = j
            .get("output_dir")
            .and_then(Json::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or("output_dir is required")?
            .into();

        Ok(Self {
            transformer,
            text_encoder,
            tokenizer,
            vae,
            output,
            prompts,
            negative_prompt,
            references,
            count,
            size,
            steps,
            cfg,
            mu,
            std,
            alpha,
            snapback,
            seed,
            device: number("device", 0, 0, 31)?,
        })
    }
}

fn find_sibling_tokenizer(text_encoder: &std::path::Path, transformer: &std::path::Path) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if text_encoder.is_dir() {
        candidates.push(text_encoder.join("tokenizer.json"));
    } else if let Some(parent) = text_encoder.parent() {
        candidates.push(parent.join("tokenizer.json"));
        candidates.push(parent.join("tokenizer").join("tokenizer.json"));
        candidates.push(parent.join("processor").join("tokenizer.json"));
    }
    if let Some(parent) = transformer.parent() {
        candidates.push(parent.join("tokenizer").join("tokenizer.json"));
        candidates.push(parent.join("tokenizer.json"));
        candidates.push(parent.join("text_encoder").join("tokenizer.json"));
    }
    candidates.into_iter().find(|p| p.is_file())
}

#[cfg(feature = "webgpu")]
#[derive(Default)]
pub struct Kept {
    gpu: Option<(usize, ggml_rs_wgpu::WgpuBackend)>,
    model: Option<(String, webgpu::transformer::WgpuIdeogram46)>,
    vae: Option<((String, bool), crate::sdxl::webgpu::vae::WgpuSdxlVae)>,
    text: Option<(String, webgpu::text::WgpuIdeogram46Text)>,
}

#[cfg(feature = "webgpu")]
pub fn generate(r: &Request, event: impl FnMut(Json)) -> candle_core::Result<Json> {
    generate_with(r, crate::common::job::noise, event)
}

#[cfg(feature = "webgpu")]
pub fn generate_kept(r: &Request, kept: &mut Kept, event: impl FnMut(Json)) -> candle_core::Result<Json> {
    generate_inner(r, Some(kept), crate::common::job::noise, event)
}

#[cfg(not(feature = "webgpu"))]
pub fn generate(_: &Request, _: impl FnMut(Json)) -> candle_core::Result<Json> {
    candle_core::bail!("this build has no WebGPU (the webgpu feature)")
}

#[cfg(feature = "webgpu")]
pub fn generate_with(
    r: &Request,
    noise: impl Fn(u64, usize) -> Vec<f32>,
    event: impl FnMut(Json),
) -> candle_core::Result<Json> {
    generate_inner(r, None, noise, event)
}

#[cfg(feature = "webgpu")]
fn generate_inner(
    r: &Request,
    mut kept: Option<&mut Kept>,
    noise: impl Fn(u64, usize) -> Vec<f32>,
    mut event: impl FnMut(Json),
) -> candle_core::Result<Json> {
    use candle_core::bail;
    use image::imageops::FilterType;

    // Validate transformer header before doing expensive work.
    let _cfg = webgpu::transformer::Config::of(&crate::common::weights::Weights::open(&r.transformer)?)?;
    let clock = Instant::now();
    let do_cfg = r.cfg > 1.0 + 1e-6;
    let has_refs = !r.references.is_empty();

    // 1. Encode prompts through Qwen3-VL-8B (streaming layers, zero steady-state VRAM).
    event(Json::obj([
        ("stage", Json::str("encoding_text")),
        ("architecture", Json::str("ideogram-4.6")),
    ]));
    let (contexts, uncond_ctx) = {
        let tok_key = r.tokenizer.as_ref().map(|p| p.display().to_string()).unwrap_or_default();
        let text_key = format!("{}|{}|{}", r.text_encoder.display(), tok_key, r.device);
        let had = kept
            .as_deref_mut()
            .and_then(|k| k.text.take())
            .filter(|(k, _)| *k == text_key)
            .map(|(_, t)| t);
        let mut encoder = match had {
            Some(t) => t,
            None => webgpu::text::WgpuIdeogram46Text::load(&r.text_encoder, r.tokenizer.as_deref(), r.device)?,
        };
        let mut batch: Vec<(&str, bool)> = r.prompts.iter().map(|p| (p.as_str(), has_refs)).collect();
        if do_cfg {
            // Unconditional pass omits references and uses the text-only chat template (`pipeline_ideogram4_6.py:781`).
            batch.push((r.negative_prompt.as_str(), false));
        }
        let mut encoded = encoder.encode_all(&batch)?;
        encoder.backend().release_cached();
        if let Some(k) = kept.as_deref_mut() {
            k.text = Some((text_key, encoder));
        }
        let uncond = if do_cfg { encoded.pop() } else { None };
        (encoded, uncond)
    };

    // 2. Acquire GPU backend & Flux.2 VAE.
    let gpu = match kept.as_deref_mut().and_then(|k| k.gpu.clone()).filter(|(d, _)| *d == r.device) {
        Some((_, g)) => g,
        None => {
            let g = ggml_rs_wgpu::WgpuBackend::nth(r.device, None)
                .map_err(crate::qwen_image::webgpu::transformer::err)?;
            if let Some(k) = kept.as_deref_mut() {
                *k = Kept { gpu: Some((r.device, g.clone())), text: k.text.take(), ..Kept::default() };
            }
            g
        }
    };
    let _guard = crate::minimax_h3::webgpu::PiecesInFlightGuard::new(&gpu, 2);

    let vae_key = r.vae.to_string_lossy().into_owned();
    let had_vae = kept
        .as_deref_mut()
        .and_then(|k| k.vae.take())
        .filter(|((path, enc), _)| *path == vae_key && (*enc || !has_refs));
    let (vae_has_encoder, vae) = match had_vae {
        Some(((_, enc), v)) => (enc, v),
        None => {
            event(Json::obj([("stage", Json::str("loading_vae"))]));
            (has_refs, webgpu::load_flux2_vae(&r.vae, gpu.clone(), has_refs)?)
        }
    };

    // 3. Load & encode reference images into 4x4 reference latent tokens (512 dims).
    let mut ref_tokens = Vec::new();
    let mut ref_grids: Vec<(usize, usize)> = Vec::new();
    let mut first_ref_rgb: Option<image::RgbImage> = None;
    let mut first_ref_orig_size: Option<(usize, usize)> = None;
    if has_refs {
        let mut loaded_refs = Vec::with_capacity(r.references.len());
        let mut total_ref_tokens = 0usize;
        for (idx, path) in r.references.iter().enumerate() {
            let img = crate::minimax_h3::webgpu::load_bounded_image(path)?;
            let orig_w = img.width() as usize;
            let orig_h = img.height() as usize;
            let (sw, sh) = snap_reference_size(orig_w, orig_h);
            check_image_size(&format!("reference image {idx}"), sw, sh).map_err(candle_core::Error::Msg)?;
            total_ref_tokens += (sw / (VAE_SCALE_FACTOR * REFERENCE_PATCH_SIZE))
                * (sh / (VAE_SCALE_FACTOR * REFERENCE_PATCH_SIZE));
            if idx == 0 {
                first_ref_orig_size = Some((orig_w, orig_h));
                first_ref_rgb = Some(img.to_rgb8());
            }
            loaded_refs.push((img, sw, sh));
        }
        if total_ref_tokens > MAX_REFERENCE_TOKENS {
            bail!(
                "Ideogram 4.6 reference images require {total_ref_tokens} tokens, exceeding max {MAX_REFERENCE_TOKENS}"
            );
        }
        for (idx, (img, sw, sh)) in loaded_refs.into_iter().enumerate() {
            event(Json::obj([
                ("stage", Json::str("encoding_references")),
                ("image", Json::Int(idx as i64 + 1)),
                ("images", Json::Int(r.references.len() as i64)),
            ]));
            let rgb8 = if img.width() as usize == sw && img.height() as usize == sh {
                img.to_rgb8()
            } else {
                img.resize_exact(sw as u32, sh as u32, FilterType::CatmullRom).to_rgb8()
            };
            // Convert RGB8 [0..255] -> HWC f32 [-1, 1] as expected by WgpuSdxlVae::encode.
            let rgb_m11: Vec<f32> = rgb8.as_raw().iter().map(|&b| b as f32 * (2.0 / 255.0) - 1.0).collect();
            let (moments, lh, lw) = vae.encode(&rgb_m11, sh, sw)?;
            let (toks, rh, rw) = pack_reference_rows(&moments, lh, lw);
            ref_tokens.extend_from_slice(&toks);
            ref_grids.push((rh, rw));
        }
        gpu.release_cached();
    }

    // 4. Determine generation (width, height) & optional final resize back to reference's original size.
    let (width, height, output_resize) = match r.size {
        Some((w, h)) => (w, h, None),
        None => match first_ref_orig_size {
            Some((rw, rh)) => {
                let (gw, gh) = snap_output_size_from_reference(rw, rh);
                let resize = if (gw, gh) != (rw, rh) { Some((rw, rh)) } else { None };
                (gw, gh, resize)
            }
            None => (1024, 1024, None),
        },
    };
    if width % 16 != 0 || height % 16 != 0 {
        bail!("Ideogram 4.6 width and height must be multiples of 16, got {width}x{height}");
    }
    check_image_size("output image", width, height).map_err(candle_core::Error::Msg)?;

    // 5. Load (or reuse) Ideogram 4.6 34-layer transformer.
    let model_key = r.transformer.display().to_string();
    let had_model = kept
        .as_deref_mut()
        .and_then(|k| k.model.take())
        .filter(|(k, _)| *k == model_key)
        .map(|(_, m)| m);
    let mut model = match had_model {
        Some(m) => m,
        None => {
            event(Json::obj([("stage", Json::str("loading_transformer"))]));
            webgpu::transformer::WgpuIdeogram46::load_on(&r.transformer, gpu.clone(), |done, total| {
                event(Json::obj([
                    ("stage", Json::str("loading_transformer")),
                    ("loaded", Json::Int(done as i64)),
                    ("total", Json::Int(total as i64)),
                ]));
            })?
        }
    };

    // Pre-project unique text + reference conditioning once (saves 11x 53248->4608 projections!).
    let mut prepared_conds = Vec::with_capacity(contexts.len());
    for (text_feats, text_len) in &contexts {
        prepared_conds.push(model.prepare_conditioning(text_feats, *text_len, &ref_tokens, &ref_grids)?);
    }
    let prepared_uncond = match &uncond_ctx {
        Some((feats, len)) => Some(model.prepare_conditioning(feats, *len, &[], &[])?),
        None => None,
    };

    // 6. Prepare output directory & logit-normal schedule.
    std::fs::create_dir_all(&r.output)?;
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(candle_core::Error::wrap)?
        .as_nanos();
    let batch = r.output.join(format!("ideogram46-{}-{nanos}", std::process::id()));
    std::fs::create_dir(&batch)?;
    let mut manifest = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(batch.join("manifest.jsonl"))?;

    let (grid_h, grid_w) = (height / 16, width / 16);
    let img_tokens = grid_h * grid_w;
    let schedule_mu = resolution_aware_mu(width, height, r.mu, r.alpha);
    let sigmas = logit_normal_sigmas(r.steps, schedule_mu, r.std);
    let mut data = Vec::with_capacity(r.count);

    for i in 0..r.count {
        let seed = r.seed + i as u64;
        let prompt = &r.prompts[if r.prompts.len() == 1 { 0 } else { i }];
        let cond = &prepared_conds[if prepared_conds.len() == 1 { 0 } else { i }];
        let mut x = noise(seed, img_tokens * 128);
        let sample_clock = Instant::now();
        for step in 0..r.steps {
            let sigma = sigmas[step];
            let sigma_next = sigmas[step + 1];
            let t_model = (1.0 - sigma as f64).clamp(0.0, 1.0);
            let dt = sigma - sigma_next; // positive; velocity points noise -> data
            let mut v = model.predict(&x, t_model, cond, grid_h, grid_w)?;
            if let Some(uncond) = &prepared_uncond {
                let v_neg = model.predict(&x, t_model, uncond, grid_h, grid_w)?;
                let g = r.cfg as f32;
                for (vc, vn) in v.iter_mut().zip(&v_neg) {
                    *vc = *vn + g * (*vc - *vn);
                }
            }
            for (xi, vi) in x.iter_mut().zip(&v) {
                *xi += dt * vi;
            }
            event(Json::obj([
                ("stage", Json::str("sampling")),
                ("image", Json::Int(i as i64 + 1)),
                ("step", Json::Int(step as i64 + 1)),
                ("steps", Json::Int(r.steps as i64)),
            ]));
        }
        let sampling_seconds = sample_clock.elapsed().as_secs_f64();
        model.release_scratch();

        event(Json::obj([
            ("stage", Json::str("decoding")),
            ("image", Json::Int(i as i64 + 1)),
        ]));
        let decode_clock = Instant::now();
        let latent = unpack_output_rows(&x, grid_h, grid_w);
        let (pixels, ph, pw) = vae.decode(&latent, grid_h * PATCH_SIZE, grid_w * PATCH_SIZE)?;
        let decode_seconds = decode_clock.elapsed().as_secs_f64();
        if (ph, pw) != (height, width) || pixels.len() != width * height * 3 {
            bail!(
                "Ideogram 4.6 VAE decoder produced {pw}x{ph} ({} values) for {width}x{height}",
                pixels.len()
            );
        }
        if pixels.iter().any(|v| !v.is_finite()) {
            bail!("Ideogram 4.6 produced non-finite pixels; no image saved");
        }
        let bytes: Vec<u8> = pixels
            .iter()
            .map(|v| ((v.clamp(-1.0, 1.0) + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8)
            .collect();
        let mut picture = image::RgbImage::from_raw(width as u32, height as u32, bytes)
            .ok_or_else(|| crate::qwen_image::webgpu::transformer::err("invalid RGB image buffer"))?;

        if let Some((out_w, out_h)) = output_resize {
            picture = image::DynamicImage::ImageRgb8(picture)
                .resize_exact(out_w as u32, out_h as u32, FilterType::CatmullRom)
                .to_rgb8();
        }
        let applied_snapback = if r.snapback {
            if let Some(ref_rgb) = &first_ref_rgb {
                if (picture.width(), picture.height()) == (ref_rgb.width(), ref_rgb.height()) {
                    picture = snapback::diff_snapback(&picture, ref_rgb, snapback::SnapbackParams::default());
                    true
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };

        let path = batch.join(format!("image-{:04}-seed-{seed}.png", i + 1));
        picture.save(&path).map_err(candle_core::Error::wrap)?;
        let record = Json::obj([
            ("path", Json::str(path.to_string_lossy())),
            ("prompt", Json::str(prompt)),
            ("seed", Json::Int(seed as i64)),
            ("architecture", Json::str("ideogram-4.6")),
            ("steps", Json::Int(r.steps as i64)),
            ("cfg", Json::Num(r.cfg)),
            ("width", Json::Int(picture.width() as i64)),
            ("height", Json::Int(picture.height() as i64)),
            ("references", Json::Int(r.references.len() as i64)),
            ("snapback", Json::Bool(applied_snapback)),
            ("transformer", Json::str(r.transformer.to_string_lossy())),
            ("backend", Json::str("webgpu")),
            ("noise_generator", Json::str("oaiy-splitmix64-box-muller")),
            ("sampling_seconds", Json::Num(sampling_seconds)),
            ("decode_seconds", Json::Num(decode_seconds)),
        ]);
        writeln!(manifest, "{}", record.to_json())?;
        manifest.flush()?;
        event(Json::obj([
            ("stage", Json::str("image_saved")),
            ("image", Json::Int(i as i64 + 1)),
            ("path", Json::str(path.to_string_lossy())),
        ]));
        data.push(record);
    }

    if let Some(k) = kept {
        k.model = Some((model_key, model));
        k.vae = Some(((vae_key, vae_has_encoder), vae));
    }

    Ok(Json::obj([
        ("data", Json::Arr(data)),
        ("output_dir", Json::str(batch.to_string_lossy())),
        ("seconds", Json::Num(clock.elapsed().as_secs_f64())),
        ("residency", Json::obj([("device", Json::str("webgpu"))])),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ndtri_matches_standard_normal_quantiles() {
        assert!(ndtri(0.0).is_infinite() && ndtri(0.0).is_sign_negative());
        assert!(ndtri(1.0).is_infinite() && ndtri(1.0).is_sign_positive());
        assert!(ndtri(0.5).abs() < 1e-12);
        assert!((ndtri(0.8413447460685429) - 1.0).abs() < 1e-8);
        assert!((ndtri(0.15865525393145707) + 1.0).abs() < 1e-8);
        assert!((ndtri(0.975) - 1.959963984540054).abs() < 1e-8);
        assert!((ndtri(0.001) + 3.090232306167813).abs() < 1e-7);
    }

    #[test]
    fn logit_normal_schedule_is_strictly_decreasing_and_matches_reference() {
        let mu = resolution_aware_mu(1024, 1024, DEFAULT_MU, DEFAULT_ALPHA);
        assert!((mu - (1.25 + 0.25 * 4.0f64.ln())).abs() < 1e-12);
        let sigmas = logit_normal_sigmas(12, mu, DEFAULT_STD);
        assert_eq!(sigmas.len(), 13);
        // First sigma is `1 - t_min = 1 - 1/(1 + exp(9)) = 0.9998766`.
        assert!((sigmas[0] - 0.9998766).abs() < 1e-5, "sigmas[0]={}", sigmas[0]);
        assert_eq!(*sigmas.last().unwrap(), 0.0);
        for pair in sigmas.windows(2) {
            assert!(pair[0] > pair[1], "sigmas must strictly decrease: {sigmas:?}");
        }
    }

    #[test]
    fn reference_and_output_packing_match_ideogram_layout() {
        // Check 4x4 reference packing uses 2x2-tiled LATENT_SHIFT/SCALE and (ry, rx, c) order.
        let (lh, lw) = (4usize, 4usize);
        let mut moments = vec![0.0f32; lh * lw * 64];
        for ly in 0..lh {
            for lx in 0..lw {
                let slot_base = ((ly % 2) * 2 + (lx % 2)) * 32;
                for c in 0..32 {
                    // Choose raw moment so normalized value equals `(ly * 100 + lx * 10 + c) as f32`.
                    let norm_val = (ly * 100 + lx * 10 + c) as f32;
                    let slot = slot_base + c;
                    moments[(ly * lw + lx) * 64 + c] = norm_val * LATENT_SCALE[slot] + LATENT_SHIFT[slot];
                }
            }
        }
        let (ref_toks, rh, rw) = pack_reference_rows(&moments, lh, lw);
        assert_eq!((rh, rw, ref_toks.len()), (1, 1, 512));
        for ry in 0..4 {
            for rx in 0..4 {
                for c in 0..32 {
                    let got = ref_toks[(ry * 4 + rx) * 32 + c];
                    let want = (ry * 100 + rx * 10 + c) as f32;
                    assert!((got - want).abs() < 1e-4, "({ry},{rx},{c}): {got} vs {want}");
                }
            }
        }

        // Check 2x2 output unpacking inverse.
        let (gh, gw) = (2usize, 2usize);
        let mut tokens = vec![0.0f32; gh * gw * 128];
        for gy in 0..gh {
            for gx in 0..gw {
                for dy in 0..2 {
                    for dx in 0..2 {
                        for c in 0..32 {
                            let p = (dy * 2 + dx) * 32 + c;
                            let ly = gy * 2 + dy;
                            let lx = gx * 2 + dx;
                            tokens[(gy * gw + gx) * 128 + p] = (ly * 100 + lx * 10 + c) as f32;
                        }
                    }
                }
            }
        }
        let unpacked = unpack_output_rows(&tokens, gh, gw);
        assert_eq!(unpacked.len(), lh * lw * 32);
        for ly in 0..lh {
            for lx in 0..lw {
                for c in 0..32 {
                    let slot = ((ly % 2) * 2 + (lx % 2)) * 32 + c;
                    let want = (ly * 100 + lx * 10 + c) as f32 * LATENT_SCALE[slot] + LATENT_SHIFT[slot];
                    let got = unpacked[(ly * lw + lx) * 32 + c];
                    assert!((got - want).abs() < 1e-3, "({ly},{lx},{c}): {got} vs {want}");
                }
            }
        }
    }

    #[test]
    fn position_ids_and_interleaved_mrope_match_diffusers() {
        let ids = build_position_ids(3, &[(2, 3), (1, 2)], 2, 2);
        // 3 text + 6 ref0 + 2 ref1 + 4 image = 15 tokens.
        assert_eq!(ids.len(), 15);
        assert_eq!(ids[0], [0.0, 0.0, 0.0]);
        assert_eq!(ids[2], [2.0, 2.0, 2.0]);
        // Ref 0 anchored at 3: (3, 3+r, 3+c)
        assert_eq!(ids[3], [3.0, 3.0, 3.0]);
        assert_eq!(ids[8], [3.0, 4.0, 5.0]);
        // Ref 1 offset = 3 + max(2, 3) + 1 = 7: (7, 7+r, 7+c)
        assert_eq!(ids[9], [7.0, 7.0, 7.0]);
        assert_eq!(ids[10], [7.0, 7.0, 8.0]);
        // Output image starts at 65536
        assert_eq!(ids[11], [65536.0, 65536.0, 65536.0]);
        assert_eq!(ids[14], [65536.0, 65537.0, 65537.0]);

        // Interleaved MRoPE check: pair 0 -> axis 0 (T), pair 1 -> axis 1 (H), pair 2 -> axis 2 (W), pair 60 -> axis 0 (T).
        let tbl = mrope_table(&[[10.0, 20.0, 30.0]], 256, DEFAULT_ROPE_THETA, DEFAULT_MROPE_SECTION);
        assert_eq!(tbl.len(), 256);
        let check = |j: usize, coord: f64| {
            let inv = 1.0 / DEFAULT_ROPE_THETA.powf((2 * j) as f64 / 256.0);
            let angle = coord * inv;
            assert!((tbl[2 * j] - angle.sin() as f32).abs() < 1e-6);
            assert!((tbl[2 * j + 1] - angle.cos() as f32).abs() < 1e-6);
        };
        check(0, 10.0);
        check(1, 20.0);
        check(2, 30.0);
        check(58, 20.0); // 1 + 3*19
        check(59, 30.0); // 2 + 3*19
        check(60, 10.0); // past section -> T
        check(127, 10.0);
    }

    #[test]
    fn sinusoidal_timestep_matches_reference() {
        let emb = sinusoidal_timestep(0.5, 8);
        let half = 4usize;
        let scaled = 5000.0f64;
        for i in 0..half {
            let freq = (-(i as f64) * 1e4f64.ln() / (half as f64 - 1.0)).exp();
            let p = scaled * freq;
            assert!((emb[i] - p.sin() as f32).abs() < 1e-6);
            assert!((emb[half + i] - p.cos() as f32).abs() < 1e-6);
        }
    }
}
