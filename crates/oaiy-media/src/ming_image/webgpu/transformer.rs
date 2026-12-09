//! Ming-Image 6B single-stream `DiffusionTransformer` (Z-Image / Lumina-2 / NextDiT family) on WebGPU,
//! matching `inclusionAI/Ming-Image/diffusion/transformer.py` with `alignment_padding_mode = "zero_masked"`.
//!
//! For `batch_size = 1`, `zero_masked` alignment padding zeros the tail pad tokens and excludes them
//! from every attention mask, so real tokens never attend to padded positions and per-token norms/FFNs
//! are unaffected. We therefore compute attention/FFNs strictly over the real tokens while preserving
//! the exact `cap_padded_len = cap_ori_len + ((-cap_ori_len) % 32)` RoPE start offset for image tokens
//! (`start = (cap_padded_len + 1, 0, 0)`).

use crate::common::lora::Loras;
use crate::common::webgpu_weights::{f16_words, f16_words_f32, q8_0_bf16};
use crate::common::weights::{Raw, Weights};
use crate::qwen_image::webgpu::transformer::{coop_type, err, first, matrix_as, vector, Mat, W};
use candle_core::{DType, Device, Result};
use ggml_rs::{Backend, ChainRecorder, DeviceChain, DeviceVec, QuantizedTensor, RowNorm};
use oaiy_engine::json::Json;
use std::path::Path;

const ADALN_DIM: usize = 256;
const FREQ_DIM: usize = 256;
const SEQ_MULTI_OF: usize = 32;
const FINAL_LN_EPS: f32 = 1e-6;

#[derive(Clone, Debug)]
pub struct TransformerConfig {
    pub dim: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub n_layers: usize,
    pub n_refiner_layers: usize,
    pub mlp_dim: usize,
    pub in_channels: usize,
    pub cap_feat_dim: usize,
    pub patch_size: usize,
    pub f_patch_size: usize,
    pub norm_eps: f32,
    pub qk_norm: bool,
    pub rope_theta: f64,
    pub t_scale: f32,
    pub axes_dims: [usize; 3],
    pub axes_lens: [usize; 3],
}

impl TransformerConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let bytes = std::fs::read(dir.join("config.json"))?;
        let j = Json::parse(&bytes).map_err(candle_core::Error::wrap)?;
        let get_u = |k: &str, d: usize| -> usize {
            j.get(k).and_then(Json::as_i64).filter(|&v| v > 0).map_or(d, |v| v as usize)
        };
        let get_f = |k: &str, d: f64| -> f64 {
            j.get(k).and_then(Json::as_f64).filter(|v| v.is_finite()).unwrap_or(d)
        };
        let dim = get_u("dim", 3840);
        let n_heads = get_u("n_heads", 30);
        let n_kv_heads = get_u("n_kv_heads", n_heads);
        if n_kv_heads != n_heads || dim % n_heads != 0 {
            candle_core::bail!("Ming-Image transformer expects n_heads==n_kv_heads dividing dim ({dim}/{n_heads}/{n_kv_heads})");
        }
        let head_dim = dim / n_heads;
        let axes_arr = j
            .get("axes_dims")
            .and_then(Json::as_array)
            .ok_or_else(|| err("transformer/config.json missing axes_dims"))?;
        if axes_arr.len() != 3 {
            candle_core::bail!("axes_dims must have 3 entries");
        }
        let parse_pos_u = |v: &Json, name: &str| -> Result<usize> {
            v.as_i64()
                .filter(|&x| x > 0)
                .and_then(|x| usize::try_from(x).ok())
                .ok_or_else(|| err(format!("transformer/config.json {name} entries must be positive integers")))
        };
        let axes_dims = [
            parse_pos_u(&axes_arr[0], "axes_dims")?,
            parse_pos_u(&axes_arr[1], "axes_dims")?,
            parse_pos_u(&axes_arr[2], "axes_dims")?,
        ];
        if axes_dims.iter().sum::<usize>() != head_dim || axes_dims.iter().any(|&a| a % 2 != 0) {
            candle_core::bail!("axes_dims {axes_dims:?} must be even and sum to head_dim {head_dim}");
        }
        let axes_lens = match j.get("axes_lens").and_then(Json::as_array) {
            Some(a) if a.len() == 3 => [
                parse_pos_u(&a[0], "axes_lens")?,
                parse_pos_u(&a[1], "axes_lens")?,
                parse_pos_u(&a[2], "axes_lens")?,
            ],
            Some(_) => candle_core::bail!("axes_lens must have 3 entries"),
            None => [20_480, 512, 512],
        };
        let norm_eps = get_f("norm_eps", 1e-5) as f32;
        let rope_theta = get_f("rope_theta", 256.0);
        let t_scale = get_f("t_scale", 1000.0) as f32;
        if !norm_eps.is_finite() || norm_eps < 0.0 || !rope_theta.is_finite() || rope_theta <= 0.0 || !t_scale.is_finite() || t_scale <= 0.0 {
            candle_core::bail!("transformer/config.json contains invalid float parameters");
        }
        let patch_size = j
            .get("all_patch_size")
            .and_then(Json::as_array)
            .and_then(|a| a.first())
            .and_then(Json::as_i64)
            .unwrap_or(2) as usize;
        let f_patch_size = j
            .get("all_f_patch_size")
            .and_then(Json::as_array)
            .and_then(|a| a.first())
            .and_then(Json::as_i64)
            .unwrap_or(1) as usize;
        if patch_size != 2 || f_patch_size != 1 {
            candle_core::bail!("unsupported patch size {patch_size}-{f_patch_size}, expected 2-1");
        }
        let mlp_dim = ((dim as f64) / 3.0 * 8.0) as usize;
        Ok(Self {
            dim,
            n_heads,
            head_dim,
            n_layers: get_u("n_layers", 30),
            n_refiner_layers: get_u("n_refiner_layers", 2),
            mlp_dim,
            in_channels: get_u("in_channels", 16),
            cap_feat_dim: get_u("cap_feat_dim", 2560),
            patch_size,
            f_patch_size,
            norm_eps,
            qk_norm: j.get("qk_norm").and_then(Json::as_bool).unwrap_or(true),
            rope_theta,
            t_scale,
            axes_dims,
            axes_lens,
        })
    }

    pub fn patch_channels(&self) -> usize {
        self.f_patch_size * self.patch_size * self.patch_size * self.in_channels
    }
}

/// Stack multiple `[n_i, k]` matrices vertically into a single `Mat` (preserving native GGUF
/// quantized blocks when all inputs share a supported `coop_type`, Q8_0 from BF16 if `q8`, else f16).
fn matrix_stack_as(w: &mut Weights, gpu: &ggml_rs_wgpu::WgpuBackend, names: &[&str], q8: bool) -> Result<Mat> {
    let mut total_n = 0usize;
    let mut cols = None;
    let mut all_bf16 = true;
    let mut shared_ggml: Option<Option<ggml_quants::GgmlType>> = None;
    let allow_ggml = std::env::var_os("OAIY_WEBGPU_DEQUANTIZE").is_none();
    for name in names {
        let key = format!("{name}.weight");
        let shape = w.shape(&key)?;
        let &[n, k] = shape.as_slice() else {
            candle_core::bail!("{key}: expected 2D matrix, got {shape:?}");
        };
        if cols.is_some_and(|c| c != k) {
            candle_core::bail!("{key}: mismatched column count {k} vs {cols:?}");
        }
        cols = Some(k);
        total_n += n;
        all_bf16 &= w.raw_is_bf16(&key);
        let gt = if allow_ggml { w.ggml_dtype(&key).and_then(coop_type) } else { None };
        shared_ggml = Some(match shared_ggml {
            None => gt,
            Some(prev) if prev == gt => prev,
            Some(_) => None,
        });
    }
    let k = cols.ok_or_else(|| err("empty matrix stack"))?;
    if let (Some(Some(g)), 0) = (shared_ggml, k % 256) {
        let mut qbytes = Vec::new();
        let mut ok = true;
        for name in names {
            let key = format!("{name}.weight");
            if let Some(Raw::Ggml(_, raw)) = w.raw(&key)? {
                qbytes.extend_from_slice(&raw);
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            let size = qbytes.len();
            let q = gpu.to_device_quant(QuantizedTensor::from_bytes_cpu(qbytes, vec![total_n, k], g));
            if !q.is_device() {
                candle_core::bail!("out of VRAM uploading stacked {g:?} matrix [{total_n}, {k}] ({} MB)", size >> 20);
            }
            return Ok(Mat { w: W::Quant(q), n: total_n, k, lora: Vec::new() });
        }
    }
    if q8 && all_bf16 && k % 256 == 0 {
        let mut qbytes = Vec::with_capacity(total_n * k / 32 * 34);
        for name in names {
            let key = format!("{name}.weight");
            let Some(Raw::Bf16(raw)) = w.raw(&key)? else { unreachable!() };
            qbytes.extend_from_slice(&q8_0_bf16(&raw));
        }
        let q = gpu.to_device_quant(QuantizedTensor::from_bytes_cpu(
            qbytes,
            vec![total_n, k],
            ggml_quants::GgmlType::Q8_0,
        ));
        if !q.is_device() {
            candle_core::bail!("out of VRAM uploading stacked Q8_0 matrix [{total_n}, {k}]");
        }
        return Ok(Mat { w: W::Quant(q), n: total_n, k, lora: Vec::new() });
    }
    let mut words = Vec::with_capacity(total_n * k / 2);
    for name in names {
        let key = format!("{name}.weight");
        let wpart = if w.raw_is_bf16(&key) {
            let Some(Raw::Bf16(raw)) = w.raw(&key)? else { unreachable!() };
            f16_words(&raw)
        } else {
            let vals = w.tensor(&key, &Device::Cpu, DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            f16_words_f32(&vals)
        }
        .ok_or_else(|| err(format!("{key}: weight out of f16 range")))?;
        words.extend_from_slice(&wpart);
    }
    let v = gpu.vec(words.len());
    gpu.upload(&v, &words);
    Ok(Mat { w: W::F16(v), n: total_n, k, lora: Vec::new() })
}

struct Linear {
    m: Mat,
    b: Option<DeviceVec>,
}

struct Block {
    qkv: Mat,
    o: Mat,
    /// Stacked `[w1; w3]` so `silu_mul_split_rows` computes `silu(w1(x)) * w3(x)` in one pass.
    w1_w3: Mat,
    w2: Mat,
    norm_q: Option<DeviceVec>,
    norm_k: Option<DeviceVec>,
    attn_norm1: DeviceVec,
    attn_norm1_less_1: DeviceVec,
    attn_norm2: DeviceVec,
    ffn_norm1: DeviceVec,
    ffn_norm1_less_1: DeviceVec,
    ffn_norm2: DeviceVec,
    adaln: Option<Linear>,
}

/// Precomputed caption representation after `cap_embedder` + `context_refiner`.
pub struct RefinedCaption {
    pub tokens: DeviceVec,
    /// Number of real (unpadded) caption tokens (`n1 + n2`).
    pub ori_len: usize,
    /// Multiple-of-32 padded length used for image RoPE axis-0 start offset (`padded_len + 1`).
    pub padded_len: usize,
}

struct Scratch {
    rows: usize,
    mlp_chunk: usize,
    x_patches: DeviceVec,
    x: DeviceVec,
    norm: DeviceVec,
    norm_tile: DeviceVec,
    qkv: DeviceVec,
    q: DeviceVec,
    k: DeviceVec,
    v: DeviceVec,
    qq: DeviceVec,
    kk: DeviceVec,
    kv: DeviceVec,
    att: DeviceVec,
    o: DeviceVec,
    o_tile: DeviceVec,
    fused_ff: DeviceVec,
    act_ff: DeviceVec,
    vel: DeviceVec,
    t_freq: DeviceVec,
    t_mid: DeviceVec,
    t_mid_act: DeviceVec,
    t_emb: DeviceVec,
    t_emb_act: DeviceVec,
    mods: DeviceVec,
    mod_norm1: DeviceVec,
    mod_ffn1: DeviceVec,
    final_scale: DeviceVec,
}

/// Sinusoidal timestep embedding matching `TimestepEmbedder::timestep_embedding` (`cos` then `sin`).
pub fn timestep_embedding(t: f32) -> Vec<f32> {
    let half = FREQ_DIM / 2;
    let log_max = (10_000.0f64).ln();
    let mut out = Vec::with_capacity(FREQ_DIM);
    let freqs: Vec<f32> = (0..half)
        .map(|i| (-log_max * (i as f64) / (half as f64)).exp() as f32)
        .collect();
    for &f in &freqs {
        out.push((t * f).cos());
    }
    for &f in &freqs {
        out.push((t * f).sin());
    }
    out
}

/// 3D complex interleaved RoPE table (`[tokens, head_dim]`, `(sin, cos)` per pair for `rope_rows(..., neox=false)`),
/// matching `RopeEmbedder::precompute_freqs_cis` (`f64` frequencies, `theta = 256.0`, `axes_dims = [32, 48, 48]`).
pub fn rope_table_3d(ids: &[[usize; 3]], axes_dims: [usize; 3], theta: f64) -> Vec<f32> {
    let head_dim: usize = axes_dims.iter().sum();
    let freqs: [Vec<f64>; 3] = std::array::from_fn(|ax| {
        let d = axes_dims[ax];
        (0..d / 2)
            .map(|k| 1.0 / theta.powf((2 * k) as f64 / d as f64))
            .collect()
    });
    let mut table = Vec::with_capacity(ids.len() * head_dim);
    for pos in ids {
        for ax in 0..3 {
            let p = pos[ax] as f64;
            for &f in &freqs[ax] {
                let angle = (p * f) as f32;
                table.push(angle.sin());
                table.push(angle.cos());
            }
        }
    }
    table
}

/// Patchify `[frames, lat_h, lat_w, c]` (HWC per frame) into `[frames * (lat_h/2) * (lat_w/2), 4 * c]`
/// in `(f, h, w, ph=2, pw=2, c)` order matching `DiffusionTransformer::patchify_and_embed`.
pub fn patchify_hwc(frames_hwc: &[f32], frames: usize, lat_h: usize, lat_w: usize, c: usize) -> Vec<f32> {
    let (ht, wt) = (lat_h / 2, lat_w / 2);
    let mut out = Vec::with_capacity(frames * ht * wt * 4 * c);
    let frame_stride = lat_h * lat_w * c;
    for f in 0..frames {
        let fb = f * frame_stride;
        for hi in 0..ht {
            for wi in 0..wt {
                for ph in 0..2 {
                    for pw in 0..2 {
                        let at = fb + ((2 * hi + ph) * lat_w + (2 * wi + pw)) * c;
                        out.extend_from_slice(&frames_hwc[at..at + c]);
                    }
                }
            }
        }
    }
    out
}

/// Inverse of [`patchify_hwc`] for a single output frame (`[ht * wt, 4 * c]` -> `[lat_h * lat_w, c]`).
pub fn unpatchify_hwc(patches: &[f32], lat_h: usize, lat_w: usize, c: usize) -> Vec<f32> {
    let (ht, wt) = (lat_h / 2, lat_w / 2);
    let mut out = vec![0f32; lat_h * lat_w * c];
    let mut src = 0usize;
    for hi in 0..ht {
        for wi in 0..wt {
            for ph in 0..2 {
                for pw in 0..2 {
                    let dst = ((2 * hi + ph) * lat_w + (2 * wi + pw)) * c;
                    out[dst..dst + c].copy_from_slice(&patches[src..src + c]);
                    src += c;
                }
            }
        }
    }
    out
}

pub struct WgpuMingTransformer {
    gpu: ggml_rs_wgpu::WgpuBackend,
    cfg: TransformerConfig,
    x_embedder: Linear,
    cap_norm: DeviceVec,
    cap_proj: Linear,
    t_mlp0: Linear,
    t_mlp2: Linear,
    noise_refiner: Vec<Block>,
    context_refiner: Vec<Block>,
    layers: Vec<Block>,
    final_adaln: Linear,
    final_linear: Linear,
    quantized: bool,
    scratch: Option<Scratch>,
    tables: Vec<((usize, usize, usize, usize, usize), (DeviceVec, DeviceVec))>,
}

impl WgpuMingTransformer {
    pub fn load(
        config_dir: &Path,
        weights_path: &Path,
        gpu: ggml_rs_wgpu::WgpuBackend,
        mut progress: impl FnMut(usize, usize),
    ) -> Result<Self> {
        let cfg = TransformerConfig::load(config_dir)?;
        let mut w = Weights::open(weights_path)?;
        let mut none = Loras::open(&[])?;
        let block_params = 4 * cfg.dim * cfg.dim + 3 * cfg.dim * cfg.mlp_dim;
        let total_blocks = cfg.n_layers + 2 * cfg.n_refiner_layers;
        let f16_bytes = 2 * (block_params * total_blocks) as u64;
        let env_q8 = std::env::var("OAIY_MING_WEIGHTS")
            .or_else(|_| std::env::var("OAIY_MING_IMAGE_WEIGHTS"))
            .map(|v| v.to_ascii_lowercase());
        let auto_q8 = !gpu.f16_tensor_cores()
            || gpu
                .memory_budget()
                .is_some_and(|(budget, used)| f16_bytes + (5 << 30) > budget.saturating_sub(used));
        let q8 = match env_q8.as_deref() {
            Ok("f16") => false,
            Ok("q8_0" | "q8") => true,
            _ => auto_q8,
        };

        let load_linear = |w: &mut Weights, none: &mut Loras, name: &str, bias: bool, quant: bool| -> Result<Linear> {
            let m = matrix_as(w, none, &gpu, name, quant)?;
            let b = if bias {
                Some(vector(w, &gpu, &format!("{name}.bias"), 0.0)?)
            } else {
                None
            };
            Ok(Linear { m, b })
        };

        // Support both diffusers names (`all_x_embedder.2-1`, split `to_q/to_k/to_v`, `to_out.0`,
        // `norm_q/norm_k`, `all_final_layer.2-1`) and ComfyUI/GGUF native `lumina2` names
        // (`x_embedder`, fused `qkv`, `out`, `q_norm/k_norm`, `final_layer`).
        let x_name = if w.has("x_embedder.weight") { "x_embedder" } else { "all_x_embedder.2-1" };
        let x_embedder = load_linear(&mut w, &mut none, x_name, true, false)?;
        let cap_norm = vector(&mut w, &gpu, "cap_embedder.0.weight", 0.0)?;
        let cap_proj = load_linear(&mut w, &mut none, "cap_embedder.1", true, false)?;
        let t_mlp0 = load_linear(&mut w, &mut none, "t_embedder.mlp.0", true, false)?;
        let t_mlp2 = load_linear(&mut w, &mut none, "t_embedder.mlp.2", true, false)?;

        let load_block = |w: &mut Weights, none: &mut Loras, prefix: &str, modulated: bool, quant: bool| -> Result<Block> {
            let fused_qkv = format!("{prefix}.attention.qkv");
            let qkv = if w.has(&format!("{fused_qkv}.weight")) {
                matrix_as(w, none, &gpu, &fused_qkv, quant)?
            } else {
                let qname = format!("{prefix}.attention.to_q");
                let kname = format!("{prefix}.attention.to_k");
                let vname = format!("{prefix}.attention.to_v");
                matrix_stack_as(w, &gpu, &[&qname, &kname, &vname], quant)?
            };
            let out_native = format!("{prefix}.attention.out");
            let out_name = if w.has(&format!("{out_native}.weight")) {
                out_native
            } else {
                format!("{prefix}.attention.to_out.0")
            };
            let o = matrix_as(w, none, &gpu, &out_name, quant)?;
            let w1name = format!("{prefix}.feed_forward.w1");
            let w3name = format!("{prefix}.feed_forward.w3");
            let w1_w3 = matrix_stack_as(w, &gpu, &[&w1name, &w3name], quant)?;
            let w2 = matrix_as(w, none, &gpu, &format!("{prefix}.feed_forward.w2"), quant)?;
            let norm_q = if cfg.qk_norm {
                let native = format!("{prefix}.attention.q_norm.weight");
                let key = if w.has(&native) { native } else { format!("{prefix}.attention.norm_q.weight") };
                Some(vector(w, &gpu, &key, 0.0)?)
            } else {
                None
            };
            let norm_k = if cfg.qk_norm {
                let native = format!("{prefix}.attention.k_norm.weight");
                let key = if w.has(&native) { native } else { format!("{prefix}.attention.norm_k.weight") };
                Some(vector(w, &gpu, &key, 0.0)?)
            } else {
                None
            };
            let attn_norm1 = vector(w, &gpu, &format!("{prefix}.attention_norm1.weight"), 0.0)?;
            let attn_norm1_less_1 = vector(w, &gpu, &format!("{prefix}.attention_norm1.weight"), -1.0)?;
            let attn_norm2 = vector(w, &gpu, &format!("{prefix}.attention_norm2.weight"), 0.0)?;
            let ffn_norm1 = vector(w, &gpu, &format!("{prefix}.ffn_norm1.weight"), 0.0)?;
            let ffn_norm1_less_1 = vector(w, &gpu, &format!("{prefix}.ffn_norm1.weight"), -1.0)?;
            let ffn_norm2 = vector(w, &gpu, &format!("{prefix}.ffn_norm2.weight"), 0.0)?;
            let adaln = if modulated {
                Some(load_linear(w, none, &format!("{prefix}.adaLN_modulation.0"), true, false)?)
            } else {
                None
            };
            Ok(Block {
                qkv,
                o,
                w1_w3,
                w2,
                norm_q,
                norm_k,
                attn_norm1,
                attn_norm1_less_1,
                attn_norm2,
                ffn_norm1,
                ffn_norm1_less_1,
                ffn_norm2,
                adaln,
            })
        };

        let mut done = 0usize;
        let mut noise_refiner = Vec::with_capacity(cfg.n_refiner_layers);
        for i in 0..cfg.n_refiner_layers {
            noise_refiner.push(load_block(&mut w, &mut none, &format!("noise_refiner.{i}"), true, q8)?);
            done += 1;
            progress(done, total_blocks);
        }
        let mut context_refiner = Vec::with_capacity(cfg.n_refiner_layers);
        for i in 0..cfg.n_refiner_layers {
            context_refiner.push(load_block(&mut w, &mut none, &format!("context_refiner.{i}"), false, false)?);
            done += 1;
            progress(done, total_blocks);
        }
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(load_block(&mut w, &mut none, &format!("layers.{i}"), true, q8)?);
            done += 1;
            progress(done, total_blocks);
        }
        let final_prefix = if w.has("final_layer.linear.weight") {
            "final_layer"
        } else {
            "all_final_layer.2-1"
        };
        let final_adaln = load_linear(&mut w, &mut none, &format!("{final_prefix}.adaLN_modulation.1"), true, false)?;
        let final_linear = load_linear(&mut w, &mut none, &format!("{final_prefix}.linear"), true, false)?;
        let quantized = layers.iter().any(|b| matches!(b.o.w, W::Quant(_)));

        Ok(Self {
            gpu,
            cfg,
            x_embedder,
            cap_norm,
            cap_proj,
            t_mlp0,
            t_mlp2,
            noise_refiner,
            context_refiner,
            layers,
            final_adaln,
            final_linear,
            quantized,
            scratch: None,
            tables: Vec::new(),
        })
    }

    pub fn backend(&self) -> &ggml_rs_wgpu::WgpuBackend {
        &self.gpu
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.cfg
    }

    pub fn quantized(&self) -> bool {
        self.quantized
    }

    pub fn release_scratch(&mut self) {
        self.scratch = None;
        self.tables.clear();
        self.gpu.release_cached();
    }

    fn vec(&self, len: usize) -> DeviceVec {
        self.gpu.vec(len.max(1))
    }

    fn upload(&self, data: &[f32]) -> DeviceVec {
        let v = self.vec(data.len());
        self.gpu.upload(&v, data);
        v
    }

    fn mat(r: &mut dyn ChainRecorder, m: &Mat, x: &DeviceVec, y: &DeviceVec, rows: usize, exact: bool) {
        match &m.w {
            W::F16(v) if exact => r.matmul_f16_rows_f32(v, m.n, m.k, x, y, rows),
            // Use ranged (power-of-two scaled) f16 tensor cores so BF16 SwiGLU / caption outliers > 65,504 cannot overflow to Inf/NaN.
            W::F16(v) => r.matmul_f16_rows_ranged(v, m.n, m.k, x, y, rows),
            W::Quant(q) => r.matmul_rows_ranged(q, x, y, rows),
        }
    }

    fn linear(r: &mut dyn ChainRecorder, l: &Linear, x: &DeviceVec, y: &DeviceVec, rows: usize, exact: bool) {
        Self::mat(r, &l.m, x, y, rows, exact);
        if let Some(b) = &l.b {
            r.add_bias_rows(y, b, rows, l.m.n);
        }
    }

    /// Run `cap_embedder` (on `cap_feats`, `[n1, cap_feat_dim]`), concatenate `cap_feats_2` (`[n2, dim]`),
    /// and pass through `context_refiner` once per prompt.
    pub fn refine_caption(
        &self,
        cap_feats: Option<(&[f32], usize)>,
        cap_feats_2: Option<(&[f32], usize)>,
        text_encoder_norm: bool,
    ) -> Result<RefinedCaption> {
        let d = self.cfg.dim;
        let n1 = cap_feats.map_or(0, |(_, n)| n);
        let n2 = cap_feats_2.map_or(0, |(_, n)| n);
        let ori_len = n1 + n2;
        if ori_len == 0 {
            candle_core::bail!("Ming-Image transformer requires non-empty caption conditioning");
        }
        let pad_len = (SEQ_MULTI_OF - (ori_len % SEQ_MULTI_OF)) % SEQ_MULTI_OF;
        let padded_len = ori_len + pad_len;
        if padded_len + 1 >= self.cfg.axes_lens[0] {
            candle_core::bail!(
                "caption length {ori_len} (padded {padded_len}) exceeds transformer RoPE axis-0 limit {}",
                self.cfg.axes_lens[0]
            );
        }

        let cap_ids: Vec<[usize; 3]> = (0..ori_len).map(|i| [1 + i, 0, 0]).collect();
        let table = self.upload(&rope_table_3d(&cap_ids, self.cfg.axes_dims, self.cfg.rope_theta));

        let x = self.vec(ori_len * d);
        let norm = self.vec(ori_len * d);
        let qkv = self.vec(ori_len * 3 * d);
        let (q, k, v) = (self.vec(ori_len * d), self.vec(ori_len * d), self.vec(ori_len * d));
        let (qq, kk, kv) = (self.vec(ori_len * d), self.vec(ori_len * d), self.vec(ori_len * 2 * d));
        let att = self.vec(self.gpu.attention_rows_full_out_len(ori_len, self.cfg.n_heads, self.cfg.head_dim, ori_len));
        let o = self.vec(ori_len * d);
        let fused_ff = self.vec(ori_len * 2 * self.cfg.mlp_dim);
        let act_ff = self.vec(ori_len * self.cfg.mlp_dim);

        let cap1_in = if let Some((vals, n)) = cap_feats {
            if vals.len() != n * self.cfg.cap_feat_dim {
                candle_core::bail!("cap_feats length {} != {n}*{}", vals.len(), self.cfg.cap_feat_dim);
            }
            if text_encoder_norm {
                let mut normed = vals.to_vec();
                for row in normed.chunks_exact_mut(self.cfg.cap_feat_dim) {
                    let s = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt().max(1e-12);
                    let f = (1000.0 / s) as f32;
                    for v in row {
                        *v *= f;
                    }
                }
                Some(self.upload(&normed))
            } else {
                Some(self.upload(vals))
            }
        } else {
            None
        };
        let cap1_normed = cap1_in.as_ref().map(|_| self.vec(n1 * self.cfg.cap_feat_dim));
        let cap2_in = if let Some((vals, n)) = cap_feats_2 {
            if vals.len() != n * d {
                candle_core::bail!("cap_feats_2 length {} != {n}*{d}", vals.len());
            }
            Some(self.upload(vals))
        } else {
            None
        };

        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        let r = rec.as_mut();
        if let (Some(c1), Some(c1n)) = (&cap1_in, &cap1_normed) {
            if n1 > 0 {
                r.rmsnorm_rows(c1, &self.cap_norm, c1n, n1, self.cfg.norm_eps);
                Self::linear(r, &self.cap_proj, c1n, &first(&x, n1 * d), n1, true);
            }
        }
        if let Some(c2) = &cap2_in {
            if n2 > 0 {
                r.copy(c2, 0, &x, n1 * d, n2 * d);
            }
        }

        let scale = 1.0 / (self.cfg.head_dim as f32).sqrt();
        for blk in &self.context_refiner {
            r.rmsnorm_rows(&x, &blk.attn_norm1, &norm, ori_len, self.cfg.norm_eps);
            Self::mat(r, &blk.qkv, &norm, &qkv, ori_len, true);
            r.copy_cols(&qkv, &q, ori_len, d, 3 * d, 0);
            r.copy_cols(&qkv, &k, ori_len, d, 3 * d, d);
            r.copy_cols(&qkv, &v, ori_len, d, 3 * d, 2 * d);
            let q_rot = if let Some(nq) = &blk.norm_q {
                r.rmsnorm_rows(&q, nq, &qq, ori_len * self.cfg.n_heads, self.cfg.norm_eps);
                &qq
            } else {
                &q
            };
            let k_rot = if let Some(nk) = &blk.norm_k {
                r.rmsnorm_rows(&k, nk, &kk, ori_len * self.cfg.n_heads, self.cfg.norm_eps);
                &kk
            } else {
                &k
            };
            r.rope_rows(q_rot, ori_len, self.cfg.n_heads, self.cfg.head_dim, &table, false);
            r.rope_rows(k_rot, ori_len, self.cfg.n_heads, self.cfg.head_dim, &table, false);
            r.store_rows(k_rot, &kv, ori_len, d, 0, 2 * d, 0);
            r.store_rows(&v, &kv, ori_len, d, 0, 2 * d, d);
            r.attention_rows_full(q_rot, &kv, &att, ori_len, self.cfg.n_heads, self.cfg.n_heads, self.cfg.head_dim, ori_len, scale);
            Self::mat(r, &blk.o, &first(&att, ori_len * d), &o, ori_len, true);
            r.rmsnorm_rows(&o, &blk.attn_norm2, &norm, ori_len, self.cfg.norm_eps);
            r.add(&x, &norm);

            r.rmsnorm_rows(&x, &blk.ffn_norm1, &norm, ori_len, self.cfg.norm_eps);
            Self::mat(r, &blk.w1_w3, &norm, &fused_ff, ori_len, true);
            r.silu_mul_split_rows(&fused_ff, &act_ff, ori_len);
            Self::mat(r, &blk.w2, &act_ff, &o, ori_len, true);
            r.rmsnorm_rows(&o, &blk.ffn_norm2, &norm, ori_len, self.cfg.norm_eps);
            r.add(&x, &norm);
        }
        rec.finish();
        self.gpu.release_cached();
        Ok(RefinedCaption { tokens: x, ori_len, padded_len })
    }

    fn rope_tables(&mut self, frames: usize, ht: usize, wt: usize, cap_ori: usize, cap_padded: usize) -> Result<(DeviceVec, DeviceVec)> {
        let start_t = cap_padded + 1;
        if start_t + frames > self.cfg.axes_lens[0] || ht > self.cfg.axes_lens[1] || wt > self.cfg.axes_lens[2] {
            candle_core::bail!(
                "Ming-Image token grid ({frames} @ t={start_t}, {ht}x{wt}) exceeds RoPE axes_lens {:?}",
                self.cfg.axes_lens
            );
        }
        let key = (frames, ht, wt, cap_ori, cap_padded);
        if let Some((_, pair)) = self.tables.iter().find(|(k, _)| *k == key) {
            return Ok((pair.0.clone(), pair.1.clone()));
        }
        let mut img_ids = Vec::with_capacity(frames * ht * wt);
        for f in 0..frames {
            for hi in 0..ht {
                for wi in 0..wt {
                    img_ids.push([start_t + f, hi, wi]);
                }
            }
        }
        let img_tbl = rope_table_3d(&img_ids, self.cfg.axes_dims, self.cfg.rope_theta);
        let cap_ids: Vec<[usize; 3]> = (0..cap_ori).map(|i| [1 + i, 0, 0]).collect();
        let cap_tbl = rope_table_3d(&cap_ids, self.cfg.axes_dims, self.cfg.rope_theta);
        let mut uni_tbl = Vec::with_capacity(img_tbl.len() + cap_tbl.len());
        uni_tbl.extend_from_slice(&img_tbl);
        uni_tbl.extend_from_slice(&cap_tbl);
        let d_img = self.upload(&img_tbl);
        let d_uni = self.upload(&uni_tbl);
        self.tables.push((key, (d_img.clone(), d_uni.clone())));
        Ok((d_img, d_uni))
    }

    fn ensure_scratch(&mut self, rows: usize) -> Result<Scratch> {
        if let Some(s) = self.scratch.take().filter(|s| s.rows >= rows) {
            return Ok(s);
        }
        drop(self.scratch.take());
        let d = self.cfg.dim;
        let pc = self.cfg.patch_channels();
        let ff = self.cfg.mlp_dim;
        let max_b = self.gpu.max_binding();
        let att_len = self.gpu.attention_rows_full_out_len(rows, self.cfg.n_heads, self.cfg.head_dim, rows);
        let largest_fixed = [
            ("qkv", (rows as u64).saturating_mul(3 * d as u64).saturating_mul(4)),
            ("kv", (rows as u64).saturating_mul(2 * d as u64).saturating_mul(4)),
            ("att", (att_len as u64).saturating_mul(4)),
        ];
        for (label, bytes) in largest_fixed {
            if bytes > max_b {
                candle_core::bail!(
                    "Ming-Image {label} scratch buffer ({:.2} GiB for {rows} tokens) exceeds WebGPU max_binding ({:.2} GiB); use a smaller resolution",
                    bytes as f64 / (1u64 << 30) as f64,
                    max_b as f64 / (1u64 << 30) as f64
                );
            }
        }
        // Tile MLP rows so `fused_ff` (`[mlp_chunk, 2 * mlp_dim]`) always fits comfortably inside WebGPU `max_binding`.
        let ff_row_bytes = (2 * ff as u64).saturating_mul(4).max(1);
        let safe_binding = (max_b / 10 * 9).min(1024 << 20);
        let mlp_chunk = ((safe_binding / ff_row_bytes) as usize).max(1).min(rows);
        let v = |n: usize| self.vec(n);
        Ok(Scratch {
            rows,
            mlp_chunk,
            x_patches: v(rows * pc),
            x: v(rows * d),
            norm: v(rows * d),
            norm_tile: v(if mlp_chunk < rows { mlp_chunk * d } else { 1 }),
            qkv: v(rows * 3 * d),
            q: v(rows * d),
            k: v(rows * d),
            v: v(rows * d),
            qq: v(rows * d),
            kk: v(rows * d),
            kv: v(rows * 2 * d),
            att: v(att_len),
            o: v(rows * d),
            o_tile: v(if mlp_chunk < rows { mlp_chunk * d } else { 1 }),
            fused_ff: v(mlp_chunk * 2 * ff),
            act_ff: v(mlp_chunk * ff),
            vel: v(rows * pc),
            t_freq: v(FREQ_DIM),
            t_mid: v(self.t_mlp0.m.n),
            t_mid_act: v(self.t_mlp0.m.n),
            t_emb: v(ADALN_DIM),
            t_emb_act: v(ADALN_DIM),
            mods: v(4 * d),
            mod_norm1: v(d),
            mod_ffn1: v(d),
            final_scale: v(d),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn record_mod_block(
        cfg: &TransformerConfig,
        r: &mut dyn ChainRecorder,
        blk: &Block,
        x: &DeviceVec,
        rows: usize,
        table: &DeviceVec,
        s: &Scratch,
    ) {
        let d = cfg.dim;
        let eps = cfg.norm_eps;
        let adaln = blk.adaln.as_ref().expect("modulated block has adaLN");
        // mods = [scale_msa, gate_msa, scale_mlp, gate_mlp]
        Self::linear(r, adaln, &s.t_emb, &s.mods, 1, true);
        // Combined RMSNorm scale: 1 + ((w - 1) + w * scale) = w * (1 + scale)
        r.copy(&blk.attn_norm1_less_1, 0, &s.mod_norm1, 0, d);
        r.add_gated_rows(&s.mod_norm1, &blk.attn_norm1, 1, d, &s.mods, 0, false);
        r.copy(&blk.ffn_norm1_less_1, 0, &s.mod_ffn1, 0, d);
        r.add_gated_rows(&s.mod_ffn1, &blk.ffn_norm1, 1, d, &s.mods, 2 * d, false);

        let norm = first(&s.norm, rows * d);
        let qkv = first(&s.qkv, rows * 3 * d);
        let q = first(&s.q, rows * d);
        let k = first(&s.k, rows * d);
        let v = first(&s.v, rows * d);
        let qq = first(&s.qq, rows * d);
        let kk = first(&s.kk, rows * d);
        let o = first(&s.o, rows * d);
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();

        // Attention sub-block
        r.norm_mod_rows(x, &norm, rows, d, &s.mod_norm1, 0, None, RowNorm::Rms, eps);
        Self::mat(r, &blk.qkv, &norm, &qkv, rows, false);
        r.copy_cols(&qkv, &q, rows, d, 3 * d, 0);
        r.copy_cols(&qkv, &k, rows, d, 3 * d, d);
        r.copy_cols(&qkv, &v, rows, d, 3 * d, 2 * d);
        let q_rot = if let Some(nq) = &blk.norm_q {
            r.rmsnorm_rows(&q, nq, &qq, rows * cfg.n_heads, eps);
            &qq
        } else {
            &q
        };
        let k_rot = if let Some(nk) = &blk.norm_k {
            r.rmsnorm_rows(&k, nk, &kk, rows * cfg.n_heads, eps);
            &kk
        } else {
            &k
        };
        r.rope_rows(q_rot, rows, cfg.n_heads, cfg.head_dim, table, false);
        r.rope_rows(k_rot, rows, cfg.n_heads, cfg.head_dim, table, false);
        r.store_rows(k_rot, &s.kv, rows, d, 0, 2 * d, 0);
        r.store_rows(&v, &s.kv, rows, d, 0, 2 * d, d);
        r.attention_rows_full(q_rot, &s.kv, &s.att, rows, cfg.n_heads, cfg.n_heads, cfg.head_dim, rows, scale);
        Self::mat(r, &blk.o, &first(&s.att, rows * d), &o, rows, false);
        r.rmsnorm_rows(&o, &blk.attn_norm2, &norm, rows, eps);
        r.add_gated_rows(x, &norm, rows, d, &s.mods, d, true);

        // SwiGLU FFN sub-block (tiled along rows when `rows > s.mlp_chunk` to stay under `max_binding`).
        r.norm_mod_rows(x, &norm, rows, d, &s.mod_ffn1, 0, None, RowNorm::Rms, eps);
        if rows <= s.mlp_chunk {
            let fused = first(&s.fused_ff, rows * 2 * cfg.mlp_dim);
            let act = first(&s.act_ff, rows * cfg.mlp_dim);
            Self::mat(r, &blk.w1_w3, &norm, &fused, rows, false);
            r.silu_mul_split_rows(&fused, &act, rows);
            Self::mat(r, &blk.w2, &act, &o, rows, false);
        } else {
            for r0 in (0..rows).step_by(s.mlp_chunk) {
                let cnt = (rows - r0).min(s.mlp_chunk);
                let nt = first(&s.norm_tile, cnt * d);
                let ot = first(&s.o_tile, cnt * d);
                let fused = first(&s.fused_ff, cnt * 2 * cfg.mlp_dim);
                let act = first(&s.act_ff, cnt * cfg.mlp_dim);
                r.copy(&norm, r0 * d, &nt, 0, cnt * d);
                Self::mat(r, &blk.w1_w3, &nt, &fused, cnt, false);
                r.silu_mul_split_rows(&fused, &act, cnt);
                Self::mat(r, &blk.w2, &act, &ot, cnt, false);
                r.copy(&ot, 0, &o, r0 * d, cnt * d);
            }
        }
        r.rmsnorm_rows(&o, &blk.ffn_norm2, &norm, rows, eps);
        r.add_gated_rows(x, &norm, rows, d, &s.mods, 3 * d, true);
    }

    /// Predict raw model output patches (`[ht * wt, patch_channels]`, frame 0 only, BEFORE the pipeline's
    /// negation `noise_pred = -model_out`). `latent_patches` holds `[frames * ht * wt, patch_channels]`,
    /// where `frames = 1` for text-to-image or `2` for image editing (first reference image is VAE-encoded
    /// per `bailingmm_utils.py:247`, while all references go to the MLLM vision encoder).
    /// `t_norm = (1000.0 - scheduler_t) / 1000.0 = 1.0 - sigma`.
    pub fn predict(
        &mut self,
        latent_patches: &[f32],
        frames: usize,
        ht: usize,
        wt: usize,
        t_norm: f32,
        caption: &RefinedCaption,
    ) -> Result<Vec<f32>> {
        let d = self.cfg.dim;
        let pc = self.cfg.patch_channels();
        let ni_out = ht * wt;
        let ni = frames * ni_out;
        let nc = caption.ori_len;
        if latent_patches.len() != ni * pc {
            candle_core::bail!("latent_patches length {} != {ni}*{pc}", latent_patches.len());
        }
        let all = ni + nc;
        let (img_table, uni_table) = self.rope_tables(frames, ht, wt, nc, caption.padded_len)?;
        let s = self.ensure_scratch(all)?;
        self.gpu.upload(&s.x_patches, latent_patches);
        self.gpu.upload(&s.t_freq, &timestep_embedding(t_norm * self.cfg.t_scale));

        // Submit in small layer chunks so a 2048x2048 step never exceeds Windows WDDM TDR (~2s).
        {
            let mut rec = self.gpu.begin();
            rec.keep_groups(false);
            let r = rec.as_mut();
            Self::linear(r, &self.t_mlp0, &s.t_freq, &s.t_mid, 1, true);
            r.mul_sigmoid(&s.t_mid, &s.t_mid, &s.t_mid_act, self.t_mlp0.m.n);
            Self::linear(r, &self.t_mlp2, &s.t_mid_act, &s.t_emb, 1, true);

            let x_img = first(&s.x, ni * d);
            Self::linear(r, &self.x_embedder, &first(&s.x_patches, ni * pc), &x_img, ni, false);
            for blk in &self.noise_refiner {
                Self::record_mod_block(&self.cfg, r, blk, &x_img, ni, &img_table, &s);
            }
            // Append pre-refined caption tokens to form unified [image, caption] stream.
            r.copy(&caption.tokens, 0, &s.x, ni * d, nc * d);
            rec.finish();
        }

        let chunk = if all >= 8192 { 2 } else { 6 };
        let x_all = first(&s.x, all * d);
        for grp in self.layers.chunks(chunk) {
            let mut rec = self.gpu.begin();
            rec.keep_groups(false);
            let r = rec.as_mut();
            for blk in grp {
                Self::record_mod_block(&self.cfg, r, blk, &x_all, all, &uni_table, &s);
            }
            rec.finish();
        }

        let out = {
            let mut rec = self.gpu.begin();
            rec.keep_groups(false);
            let r = rec.as_mut();
            r.mul_sigmoid(&s.t_emb, &s.t_emb, &s.t_emb_act, ADALN_DIM);
            Self::linear(r, &self.final_adaln, &s.t_emb_act, &s.final_scale, 1, true);
            let x_out = first(&s.x, ni_out * d);
            let norm_out = first(&s.norm, ni_out * d);
            let vel_out = first(&s.vel, ni_out * pc);
            r.norm_mod_rows(&x_out, &norm_out, ni_out, d, &s.final_scale, 0, None, RowNorm::Layer, FINAL_LN_EPS);
            Self::linear(r, &self.final_linear, &norm_out, &vel_out, ni_out, false);
            r.read(&vel_out);
            rec.finish().pop().ok_or_else(|| err("failed to read transformer output"))?
        };
        self.scratch = Some(s);
        Ok(out)
    }
}
