//! Vidu-S3 48 kHz Stereo DAC Audio VAE Encoder (`DACEncoderWrapper`) + windowed-sinc resampler.
//!
//! Encodes stereo 48 kHz waveforms `[1, 2, L]` into normalized 64-channel audio latents
//! `[1, 64, L / 960]` (50 Hz token grid: 8 tokens for the 1/6 s head, 25 tokens per 0.5 s body
//! chunk with 5-token left overlap context).

use super::weights::read_f32;
use candle_core::{DType, Device, Result, Tensor};
use oaiy_engine::json::Json;
use oaiy_engine::safetensors::StIndex;
use std::path::Path;
use std::sync::OnceLock;

#[cfg(feature = "webgpu")]
use super::weights::VecPool;
#[cfg(feature = "webgpu")]
use ggml_rs::{ChainRecorder, DeviceChain, DeviceVec};

pub const AVATAR_AUDIO_RATE: usize = 48_000;
pub const DAC_HOP: usize = 960;
pub const DAC_LATENT_DIM: usize = 64;
pub const HEAD_SAMPLES: usize = AVATAR_AUDIO_RATE / 6; // 8,000 samples -> ~8 tokens (7680)
pub const CHUNK_SAMPLES: usize = AVATAR_AUDIO_RATE / 2; // 24,000 samples -> 25 tokens
pub const HEAD_AUDIO_TOKENS: usize = 8;
pub const BODY_AUDIO_TOKENS: usize = 25;
pub const DAC_CONTEXT_TOKENS: usize = 5;

/// Default 64-channel latent mean from `GensPI/Vidu-S3/audio_vae/config.json`.
pub const DEFAULT_LATENTS_MEAN: [f32; 64] = [
    -0.1961, 0.2751, 0.0189, 0.2923, -0.3236, -0.0272, -0.1296, 0.4313,
    -0.2886, 0.5231, 0.4465, -0.0813, 0.2086, -0.1283, -0.0211, 0.0017,
    -0.0566, 0.1159, 0.0091, -0.1048, -0.052, 0.0835, 0.434, 0.1743,
    0.3087, 0.0541, 0.9065, -0.5884, -0.1799, -0.3186, 0.4385, 0.0213,
    0.2578, 0.7204, -0.3814, -0.1017, -0.2176, 0.0614, -0.6047, 0.2908,
    -0.1152, 0.3646, 0.0294, -1.1741, 0.4901, 0.1737, 0.1913, -0.1915,
    -0.1581, 0.1682, -0.3743, 0.2634, -0.2776, 0.4319, -0.1213, -0.2772,
    -0.1042, -0.3167, -0.4177, 0.0998, -0.0656, -0.1122, 0.1927, 0.7442,
];

/// Default 64-channel latent variance from `GensPI/Vidu-S3/audio_vae/config.json`.
pub const DEFAULT_LATENTS_VAR: [f32; 64] = [
    3.2034, 7.4605, 3.1397, 2.3667, 2.688, 3.2924, 2.8555, 3.0628,
    3.1276, 4.2131, 3.8147, 2.6604, 2.565, 3.5137, 3.5638, 2.66,
    3.3266, 5.5724, 2.6346, 2.365, 2.2552, 3.9891, 3.2819, 2.2812,
    4.3712, 6.7808, 3.8843, 4.1135, 2.9577, 2.4677, 3.3533, 2.9443,
    3.6669, 6.6369, 17.9852, 8.1713, 3.8652, 3.0163, 5.6197, 5.4066,
    2.2426, 3.4678, 3.6658, 8.3749, 3.2715, 2.925, 2.4466, 16.9879,
    2.476, 2.3279, 3.3374, 4.452, 3.0116, 2.5371, 2.4958, 3.346,
    2.5434, 6.2361, 2.432, 3.5987, 3.9119, 3.3373, 3.2265, 7.1812,
];

fn build_sinc_bank(of: usize, nf: usize) -> (isize, usize, Vec<f32>) {
    let lowpass_filter_width: f64 = 6.0;
    let rolloff: f64 = 0.99;
    let base_freq = (of.min(nf) as f64) * rolloff;
    let width = (lowpass_filter_width * (of as f64) / base_freq).ceil() as isize;
    let kernel_len = (2 * width + of as isize) as usize;
    let mut kernels = vec![0.0f32; nf * kernel_len];
    let scale = base_freq / (of as f64);
    for p in 0..nf {
        let p_off = -(p as f64) / (nf as f64);
        for k in 0..kernel_len {
            let idx = (k as isize) - width;
            let mut t = p_off + (idx as f64) / (of as f64);
            t = (t * base_freq).clamp(-lowpass_filter_width, lowpass_filter_width);
            let win = (t * std::f64::consts::PI / lowpass_filter_width / 2.0).cos().powi(2);
            let tp = t * std::f64::consts::PI;
            let sinc = if tp.abs() < 1e-12 { 1.0 } else { tp.sin() / tp };
            kernels[p * kernel_len + k] = (sinc * win * scale) as f32;
        }
    }
    (width, kernel_len, kernels)
}

/// Windowed-sinc resampler matching `engine/wav2vec/encoder.py::sinc_resample`.
pub fn sinc_resample(samples: &[f32], orig_freq: usize, new_freq: usize) -> Vec<f32> {
    if orig_freq == new_freq || samples.is_empty() {
        return samples.to_vec();
    }
    let g = gcd(orig_freq, new_freq);
    let of = orig_freq / g;
    let nf = new_freq / g;
    static BANK_3_1: OnceLock<(isize, usize, Vec<f32>)> = OnceLock::new();
    let owned_bank;
    let (width, kernel_len, kernels): (isize, usize, &[f32]) = if of == 3 && nf == 1 {
        let (w, kl, ks) = BANK_3_1.get_or_init(|| build_sinc_bank(3, 1));
        (*w, *kl, ks.as_slice())
    } else {
        owned_bank = build_sinc_bank(of, nf);
        (owned_bank.0, owned_bank.1, owned_bank.2.as_slice())
    };

    let target_len = (samples.len() * nf).div_ceil(of);
    let pad_left = width as usize;
    let pad_right = (width as usize) + of;
    let padded_len = samples.len() + pad_left + pad_right;
    let mut padded = vec![0.0f32; padded_len];
    padded[pad_left..pad_left + samples.len()].copy_from_slice(samples);

    let n_blocks = (padded_len - kernel_len) / of + 1;
    let mut out = Vec::with_capacity(target_len);
    for blk in 0..n_blocks {
        let base = blk * of;
        for p in 0..nf {
            if out.len() >= target_len {
                break;
            }
            let ker = &kernels[p * kernel_len..(p + 1) * kernel_len];
            let mut acc = 0.0f32;
            for (a, b) in padded[base..base + kernel_len].iter().zip(ker.iter()) {
                acc += a * b;
            }
            out.push(acc);
        }
        if out.len() >= target_len {
            break;
        }
    }
    out.truncate(target_len);
    out
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

/// Folded weight-normed 1-D convolution (weight `[cout, cin, k]`, bias `[cout]`).
struct Conv1d {
    w: Tensor,
    b: Tensor,
    stride: usize,
    padding: usize,
    dilation: usize,
}

impl Conv1d {
    fn load(index: &StIndex, prefix: &str, stride: usize, padding: usize, dilation: usize) -> Result<Self> {
        let bkey = format!("{prefix}.bias");
        let (bvals, bsh) = read_f32(index, &bkey)?;
        let b = Tensor::from_vec(bvals, bsh, &Device::Cpu)?;

        // Handle plain `.weight`, legacy `.weight_g`/`.weight_v`, and parametrized
        // `.parametrizations.weight.original0`/`.original1`.
        let w = if index.get(&format!("{prefix}.weight")).is_some() {
            let (wv, sh) = read_f32(index, &format!("{prefix}.weight"))?;
            Tensor::from_vec(wv, sh, &Device::Cpu)?
        } else {
            let (gkey, vkey) = if index.get(&format!("{prefix}.weight_g")).is_some() {
                (format!("{prefix}.weight_g"), format!("{prefix}.weight_v"))
            } else {
                (
                    format!("{prefix}.parametrizations.weight.original0"),
                    format!("{prefix}.parametrizations.weight.original1"),
                )
            };
            let (g, gsh) = read_f32(index, &gkey)?;
            let (v, vsh) = read_f32(index, &vkey)?;
            let &[cout, cin, k] = vsh.as_slice() else {
                candle_core::bail!("DAC {vkey}: expected 3D conv weight, got {vsh:?}");
            };
            if g.len() != cout || gsh.first().copied() != Some(cout) {
                candle_core::bail!("DAC {gkey}: expected {cout} scales, got {:?}", gsh);
            }
            let per = cin * k;
            let mut folded = vec![0.0f32; v.len()];
            for o in 0..cout {
                let slice = &v[o * per..(o + 1) * per];
                let norm = slice.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt().max(1e-12);
                let scale = (g[o] as f64 / norm) as f32;
                for (dst, &src) in folded[o * per..(o + 1) * per].iter_mut().zip(slice.iter()) {
                    *dst = src * scale;
                }
            }
            Tensor::from_vec(folded, (cout, cin, k), &Device::Cpu)?
        };
        Ok(Self { w, b, stride, padding, dilation })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.conv1d(&self.w, self.padding, self.stride, self.dilation, 1)?;
        let cout = self.b.dim(0)?;
        y.broadcast_add(&self.b.reshape((1, cout, 1))?)
    }
}

struct Snake1d {
    alpha: Tensor,
    inv_alpha: Tensor,
}

impl Snake1d {
    fn load(index: &StIndex, prefix: &str) -> Result<Self> {
        let (vals, _) = read_f32(index, &format!("{prefix}.alpha"))?;
        let c = vals.len();
        let inv: Vec<f32> = vals.iter().map(|&a| 1.0 / (a + 1e-9)).collect();
        Ok(Self {
            alpha: Tensor::from_vec(vals, (1, c, 1), &Device::Cpu)?,
            inv_alpha: Tensor::from_vec(inv, (1, c, 1), &Device::Cpu)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let s = x.broadcast_mul(&self.alpha)?.sin()?.sqr()?;
        x + s.broadcast_mul(&self.inv_alpha)?
    }
}

struct ResidualUnit {
    snake1: Snake1d,
    conv1: Conv1d,
    snake2: Snake1d,
    conv2: Conv1d,
}

impl ResidualUnit {
    fn load(index: &StIndex, prefix: &str, dilation: usize) -> Result<Self> {
        let pad = (6 * dilation) / 2;
        Ok(Self {
            snake1: Snake1d::load(index, &format!("{prefix}.block.0"))?,
            conv1: Conv1d::load(index, &format!("{prefix}.block.1"), 1, pad, dilation)?,
            snake2: Snake1d::load(index, &format!("{prefix}.block.2"))?,
            conv2: Conv1d::load(index, &format!("{prefix}.block.3"), 1, 0, 1)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.snake1.forward(x)?;
        let y = self.conv1.forward(&y)?;
        let y = self.snake2.forward(&y)?;
        let y = self.conv2.forward(&y)?;
        let xl = x.dim(2)?;
        let yl = y.dim(2)?;
        let pad = xl.saturating_sub(yl) / 2;
        let skip = if pad > 0 { x.narrow(2, pad, yl)? } else { x.clone() };
        skip + y
    }
}

struct EncoderBlock {
    res1: ResidualUnit,
    res3: ResidualUnit,
    res9: ResidualUnit,
    snake: Snake1d,
    down: Conv1d,
}

impl EncoderBlock {
    fn load(index: &StIndex, prefix: &str, stride: usize) -> Result<Self> {
        let pad = stride.div_ceil(2);
        Ok(Self {
            res1: ResidualUnit::load(index, &format!("{prefix}.block.0"), 1)?,
            res3: ResidualUnit::load(index, &format!("{prefix}.block.1"), 3)?,
            res9: ResidualUnit::load(index, &format!("{prefix}.block.2"), 9)?,
            snake: Snake1d::load(index, &format!("{prefix}.block.3"))?,
            down: Conv1d::load(index, &format!("{prefix}.block.4"), stride, pad, 1)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.res1.forward(x)?;
        let x = self.res3.forward(&x)?;
        let x = self.res9.forward(&x)?;
        let x = self.snake.forward(&x)?;
        self.down.forward(&x)
    }
}

#[cfg(feature = "webgpu")]
struct Conv1dGpu {
    w: DeviceVec,
    b: DeviceVec,
    cout: usize,
    cin: usize,
    k: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
}

#[cfg(feature = "webgpu")]
impl Conv1dGpu {
    fn from_cpu(gpu: &ggml_rs_wgpu::WgpuBackend, c: &Conv1d) -> Result<Option<Self>> {
        let (cout, cin, k) = c.w.dims3()?;
        let wv = c.w.flatten_all()?.to_vec1::<f32>()?;
        let bv = c.b.flatten_all()?.to_vec1::<f32>()?;
        let Some(w) = gpu.conv1d_weights(&wv, cout, cin, k) else {
            return Ok(None);
        };
        let b = gpu.vec(bv.len());
        gpu.upload(&b, &bv);
        Ok(Some(Self {
            w,
            b,
            cout,
            cin,
            k,
            stride: c.stride,
            padding: c.padding,
            dilation: c.dilation,
        }))
    }

    fn out_len(&self, in_len: usize) -> usize {
        let eff_k = (self.k - 1) * self.dilation + 1;
        (in_len + 2 * self.padding).saturating_sub(eff_k) / self.stride + 1
    }

    fn forward(
        &self,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        pool: &mut VecPool,
        rec: &mut dyn ChainRecorder,
        x: &DeviceVec,
        in_len: usize,
    ) -> (DeviceVec, usize) {
        let out_len = self.out_len(in_len);
        let y = pool.take(gpu, out_len * self.cout);
        if self.stride == 1 && out_len == in_len {
            rec.conv1d_padded_rows(
                &self.w,
                &self.b,
                self.cout,
                self.cin,
                self.k,
                self.dilation,
                self.padding,
                x,
                in_len,
                &y,
            );
        } else {
            rec.conv1d_strided_rows(
                &self.w,
                &self.b,
                self.cout,
                self.cin,
                self.k,
                self.stride,
                self.dilation,
                self.padding,
                x,
                in_len,
                out_len,
                &y,
            );
        }
        (y, out_len)
    }
}

#[cfg(feature = "webgpu")]
struct ResidualUnitGpu {
    snake1: DeviceVec,
    conv1: Conv1dGpu,
    snake2: DeviceVec,
    conv2: Conv1dGpu,
    channels: usize,
}

#[cfg(feature = "webgpu")]
impl ResidualUnitGpu {
    fn from_cpu(gpu: &ggml_rs_wgpu::WgpuBackend, r: &ResidualUnit) -> Result<Option<Self>> {
        let upload = |t: &Tensor| -> Result<DeviceVec> {
            let v = t.flatten_all()?.to_vec1::<f32>()?;
            let dv = gpu.vec(v.len());
            gpu.upload(&dv, &v);
            Ok(dv)
        };
        let Some(conv1) = Conv1dGpu::from_cpu(gpu, &r.conv1)? else { return Ok(None) };
        let Some(conv2) = Conv1dGpu::from_cpu(gpu, &r.conv2)? else { return Ok(None) };
        let channels = conv1.cin;
        Ok(Some(Self {
            snake1: upload(&r.snake1.alpha)?,
            conv1,
            snake2: upload(&r.snake2.alpha)?,
            conv2,
            channels,
        }))
    }

    fn forward(
        &self,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        pool: &mut VecPool,
        rec: &mut dyn ChainRecorder,
        x: &DeviceVec,
        len: usize,
        hold: &mut Vec<DeviceVec>,
    ) -> (DeviceVec, usize) {
        let s1 = pool.take(gpu, len * self.channels);
        rec.copy(x, 0, &s1, 0, len * self.channels);
        rec.snake_rows(&s1, &self.snake1, len, self.channels);
        let (h1, l1) = self.conv1.forward(gpu, pool, rec, &s1, len);
        rec.snake_rows(&h1, &self.snake2, l1, self.conv1.cout);
        let (h2, l2) = self.conv2.forward(gpu, pool, rec, &h1, l1);
        debug_assert_eq!(l2, len, "DAC ResidualUnit expects length-preserving convs");
        rec.add(&h2, x);
        hold.push(s1);
        hold.push(h1);
        (h2, l2)
    }
}

#[cfg(feature = "webgpu")]
struct EncoderBlockGpu {
    res1: ResidualUnitGpu,
    res3: ResidualUnitGpu,
    res9: ResidualUnitGpu,
    snake: DeviceVec,
    down: Conv1dGpu,
    in_ch: usize,
}

#[cfg(feature = "webgpu")]
impl EncoderBlockGpu {
    fn from_cpu(gpu: &ggml_rs_wgpu::WgpuBackend, b: &EncoderBlock) -> Result<Option<Self>> {
        let Some(res1) = ResidualUnitGpu::from_cpu(gpu, &b.res1)? else { return Ok(None) };
        let Some(res3) = ResidualUnitGpu::from_cpu(gpu, &b.res3)? else { return Ok(None) };
        let Some(res9) = ResidualUnitGpu::from_cpu(gpu, &b.res9)? else { return Ok(None) };
        let Some(down) = Conv1dGpu::from_cpu(gpu, &b.down)? else { return Ok(None) };
        let av = b.snake.alpha.flatten_all()?.to_vec1::<f32>()?;
        let snake = gpu.vec(av.len());
        gpu.upload(&snake, &av);
        let in_ch = down.cin;
        Ok(Some(Self { res1, res3, res9, snake, down, in_ch }))
    }

    fn forward(
        &self,
        gpu: &ggml_rs_wgpu::WgpuBackend,
        pool: &mut VecPool,
        rec: &mut dyn ChainRecorder,
        x: &DeviceVec,
        len: usize,
        hold: &mut Vec<DeviceVec>,
    ) -> (DeviceVec, usize) {
        let (x1, l1) = self.res1.forward(gpu, pool, rec, x, len, hold);
        let (x2, l2) = self.res3.forward(gpu, pool, rec, &x1, l1, hold);
        let (x3, l3) = self.res9.forward(gpu, pool, rec, &x2, l2, hold);
        rec.snake_rows(&x3, &self.snake, l3, self.in_ch);
        let (y, ly) = self.down.forward(gpu, pool, rec, &x3, l3);
        hold.extend([x1, x2, x3]);
        (y, ly)
    }
}

#[cfg(feature = "webgpu")]
struct DacGpu {
    gpu: ggml_rs_wgpu::WgpuBackend,
    in_conv: Conv1dGpu,
    blocks: Vec<EncoderBlockGpu>,
    final_snake: DeviceVec,
    final_conv: Conv1dGpu,
    proj_out: Conv1dGpu,
    pool: std::sync::Mutex<VecPool>,
}

#[cfg(feature = "webgpu")]
impl DacGpu {
    fn from_cpu(gpu: ggml_rs_wgpu::WgpuBackend, cpu: &DacEncoder) -> Result<Option<Self>> {
        let Some(in_conv) = Conv1dGpu::from_cpu(&gpu, &cpu.in_conv)? else { return Ok(None) };
        let mut blocks = Vec::with_capacity(cpu.blocks.len());
        for b in &cpu.blocks {
            let Some(gb) = EncoderBlockGpu::from_cpu(&gpu, b)? else { return Ok(None) };
            blocks.push(gb);
        }
        let av = cpu.final_snake.alpha.flatten_all()?.to_vec1::<f32>()?;
        let final_snake = gpu.vec(av.len());
        gpu.upload(&final_snake, &av);
        let Some(final_conv) = Conv1dGpu::from_cpu(&gpu, &cpu.final_conv)? else { return Ok(None) };
        let Some(proj_out) = Conv1dGpu::from_cpu(&gpu, &cpu.proj_out)? else { return Ok(None) };
        Ok(Some(Self {
            gpu,
            in_conv,
            blocks,
            final_snake,
            final_conv,
            proj_out,
            pool: std::sync::Mutex::new(VecPool::default()),
        }))
    }

    fn encode_stereo(&self, left: &[f32], right: &[f32], latent_dim: usize, mean: &[f32], inv_std: &[f32]) -> Result<(Vec<f32>, usize)> {
        let len = left.len();
        let mut interleaved = Vec::with_capacity(len * 2);
        for (&l, &r) in left.iter().zip(right.iter()) {
            interleaved.push(l);
            interleaved.push(r);
        }
        let mut pool = self.pool.lock().unwrap_or_else(|p| p.into_inner());
        let x0 = pool.take(&self.gpu, interleaved.len());
        self.gpu.upload(&x0, &interleaved);

        let mut hold = Vec::new();
        let mut rec = self.gpu.begin();
        rec.keep_groups(false);
        let (mut h, mut cur_len) = self.in_conv.forward(&self.gpu, &mut pool, rec.as_mut(), &x0, len);
        for blk in &self.blocks {
            let (next_h, next_len) = blk.forward(&self.gpu, &mut pool, rec.as_mut(), &h, cur_len, &mut hold);
            hold.push(h);
            h = next_h;
            cur_len = next_len;
        }
        rec.snake_rows(&h, &self.final_snake, cur_len, self.final_conv.cin);
        let (fc, fc_len) = self.final_conv.forward(&self.gpu, &mut pool, rec.as_mut(), &h, cur_len);
        let (proj, frames) = self.proj_out.forward(&self.gpu, &mut pool, rec.as_mut(), &fc, fc_len);
        rec.read(&proj);
        let raw = rec.finish().pop().unwrap_or_default();

        // Recycle steady-state body chunk buffers right after synchronous `rec.finish()`.
        let keep_in_pool = len == (DAC_CONTEXT_TOKENS + BODY_AUDIO_TOKENS) * DAC_HOP;
        if keep_in_pool {
            pool.recycle_all(hold);
            pool.recycle(x0);
            pool.recycle(h);
            pool.recycle(fc);
            pool.recycle(proj);
        } else {
            drop(hold);
            drop(x0);
            drop(h);
            drop(fc);
            drop(proj);
        }
        drop(pool);

        let proj_c = self.proj_out.cout;
        let mut out = Vec::with_capacity(frames * latent_dim);
        for row in raw.chunks_exact(proj_c) {
            for c in 0..latent_dim {
                out.push((row[c] - mean[c]) * inv_std[c]);
            }
        }
        Ok((out, frames))
    }
}

/// Vidu-S3 48 kHz Stereo DAC Audio VAE Encoder (`[1, 2, L] -> [1, 64, L / 960]`).
pub struct DacEncoder {
    in_conv: Conv1d,
    blocks: Vec<EncoderBlock>,
    final_snake: Snake1d,
    final_conv: Conv1d,
    proj_out: Conv1d,
    #[cfg(feature = "webgpu")]
    gpu_enc: Option<DacGpu>,
    mean: Vec<f32>,
    inv_std: Vec<f32>,
    pub sample_rate: usize,
    pub downsampling_ratio: usize,
    pub latent_dim: usize,
}

impl DacEncoder {
    /// Load DAC encoder weights from a `.safetensors` file or folder containing `model.safetensors`
    /// (and optional `config.json` / sibling `.json`).
    pub fn load(path: &Path) -> Result<Self> {
        let (weights_path, cfg_path) = if path.is_dir() {
            (path.join("model.safetensors"), Some(path.join("config.json")))
        } else {
            let sidecar = path.with_extension("json");
            let dir_cfg = path.parent().map(|p| p.join("config.json"));
            let cfg = if sidecar.is_file() {
                Some(sidecar)
            } else {
                dir_cfg.filter(|p| p.is_file())
            };
            (path.to_path_buf(), cfg)
        };
        let index = StIndex::open_file(&weights_path).map_err(candle_core::Error::wrap)?;
        let cfg = cfg_path
            .and_then(|p| std::fs::read(p).ok())
            .and_then(|b| Json::parse(&b).ok());

        let strides: Vec<usize> = cfg
            .as_ref()
            .and_then(|c| c.get("encoder"))
            .and_then(|e| e.get("strides"))
            .and_then(Json::as_array)
            .map(|arr| arr.iter().filter_map(|v| v.as_i64().map(|n| n as usize)).collect())
            .filter(|v: &Vec<usize>| !v.is_empty())
            .unwrap_or_else(|| vec![4, 5, 6, 8]);
        let sample_rate = cfg
            .as_ref()
            .and_then(|c| c.get("sample_rate"))
            .and_then(Json::as_i64)
            .unwrap_or(AVATAR_AUDIO_RATE as i64) as usize;
        let downsampling_ratio = cfg
            .as_ref()
            .and_then(|c| c.get("downsampling_ratio"))
            .and_then(Json::as_i64)
            .unwrap_or(DAC_HOP as i64) as usize;
        let latent_dim = cfg
            .as_ref()
            .and_then(|c| c.get("latent_dim"))
            .and_then(Json::as_i64)
            .unwrap_or(DAC_LATENT_DIM as i64) as usize;
        let mean: Vec<f32> = cfg
            .as_ref()
            .and_then(|c| c.get("latents_mean"))
            .and_then(Json::as_array)
            .map(|arr| arr.iter().filter_map(|v| v.as_f64().map(|n| n as f32)).collect())
            .filter(|v: &Vec<f32>| v.len() == latent_dim)
            .unwrap_or_else(|| DEFAULT_LATENTS_MEAN.to_vec());
        let inv_std: Vec<f32> = cfg
            .as_ref()
            .and_then(|c| c.get("latents_var"))
            .and_then(Json::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_f64().map(|n| 1.0 / (n as f32).sqrt().max(1e-12)))
                    .collect()
            })
            .filter(|v: &Vec<f32>| v.len() == latent_dim)
            .unwrap_or_else(|| DEFAULT_LATENTS_VAR.iter().map(|&v| 1.0 / v.sqrt()).collect());

        // Support both `encoder.encoder.block.*` (GensPI / locraft) and `encoder.block.*` (DeepBeepMeep).
        let (enc_prefix, proj_prefix) = if index.get("encoder.encoder.block.0.bias").is_some() {
            ("encoder.encoder.block", "encoder.proj_out")
        } else if index.get("encoder.block.0.bias").is_some() {
            ("encoder.block", "proj_out")
        } else {
            candle_core::bail!("DAC: unrecognized audio_vae checkpoint layout in {}", weights_path.display());
        };

        let in_conv = Conv1d::load(&index, &format!("{enc_prefix}.0"), 1, 3, 1)?;
        let mut blocks = Vec::with_capacity(strides.len());
        for (i, &s) in strides.iter().enumerate() {
            blocks.push(EncoderBlock::load(&index, &format!("{enc_prefix}.{}", i + 1), s)?);
        }
        let final_snake = Snake1d::load(&index, &format!("{enc_prefix}.{}", strides.len() + 1))?;
        let final_conv = Conv1d::load(&index, &format!("{enc_prefix}.{}", strides.len() + 2), 1, 1, 1)?;
        let proj_out = Conv1d::load(&index, proj_prefix, 1, 0, 1)?;

        Ok(Self {
            in_conv,
            blocks,
            final_snake,
            final_conv,
            proj_out,
            #[cfg(feature = "webgpu")]
            gpu_enc: None,
            mean,
            inv_std,
            sample_rate,
            downsampling_ratio,
            latent_dim,
        })
    }

    /// Load DAC encoder and upload its ~16 MB Conv1d/Snake weights to WebGPU (`~3 ms` per chunk
    /// instead of `~550 ms` on CPU!).
    #[cfg(feature = "webgpu")]
    pub fn load_with_gpu(path: &Path, gpu: ggml_rs_wgpu::WgpuBackend) -> Result<Self> {
        let mut enc = Self::load(path)?;
        enc.gpu_enc = DacGpu::from_cpu(gpu, &enc)?;
        Ok(enc)
    }

    #[cfg(feature = "webgpu")]
    pub fn uses_gpu(&self) -> bool {
        self.gpu_enc.is_some()
    }

    /// Encode stereo 48 kHz waveform `[2, samples]` (flattened as `[L.. , R..]`) into
    /// normalized latents `[64, frames]` (returned as `Vec<f32>` in `[T, 64]` row-major order
    /// plus `T`).
    pub fn encode_stereo(&self, left: &[f32], right: &[f32]) -> Result<(Vec<f32>, usize)> {
        if left.len() != right.len() || left.is_empty() {
            candle_core::bail!("DAC: invalid stereo buffer lengths ({}, {})", left.len(), right.len());
        }
        #[cfg(feature = "webgpu")]
        if let Some(gpu_enc) = &self.gpu_enc {
            return gpu_enc.encode_stereo(left, right, self.latent_dim, &self.mean, &self.inv_std);
        }
        let len = left.len();
        let mut flat = Vec::with_capacity(2 * len);
        flat.extend_from_slice(left);
        flat.extend_from_slice(right);
        let x = Tensor::from_vec(flat, (1, 2, len), &Device::Cpu)?;
        let mut h = self.in_conv.forward(&x)?;
        for blk in &self.blocks {
            h = blk.forward(&h)?;
        }
        h = self.final_snake.forward(&h)?;
        h = self.final_conv.forward(&h)?;
        let proj = self.proj_out.forward(&h)?; // [1, 128, T]
        let mean_lat = proj.narrow(1, 0, self.latent_dim)?; // [1, 64, T]
        let frames = mean_lat.dim(2)?;
        // Transpose to [T, 64] and apply `(z - mean) / std`.
        let t_major = mean_lat
            .squeeze(0)?
            .transpose(0, 1)?
            .contiguous()?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut out = t_major;
        for row in out.chunks_exact_mut(self.latent_dim) {
            for c in 0..self.latent_dim {
                row[c] = (row[c] - self.mean[c]) * self.inv_std[c];
            }
        }
        Ok((out, frames))
    }

    /// Streaming-aligned chunk encoding matching `engine/runtime/backbone.py::_audio_condition`:
    /// - `previous_stereo = None`: encodes `head` (`8,000` samples of silence) and keeps last 8 tokens.
    /// - `previous_stereo = Some((pl, pr))`: prepends `5 * 960 = 4,800` context samples from previous
    ///   chunk, encodes, and keeps the last `25` tokens (`[25, 64]`).
    pub fn encode_chunk(
        &self,
        left: &[f32],
        right: &[f32],
        previous: Option<(&[f32], &[f32])>,
    ) -> Result<(Vec<f32>, usize)> {
        let (tokens, l_in, r_in) = match previous {
            None => (HEAD_AUDIO_TOKENS, left.to_vec(), right.to_vec()),
            Some((pl, pr)) => {
                let ctx = (DAC_CONTEXT_TOKENS * self.downsampling_ratio).min(pl.len()).min(pr.len());
                let mut l = Vec::with_capacity(ctx + left.len());
                let mut r = Vec::with_capacity(ctx + right.len());
                l.extend_from_slice(&pl[pl.len() - ctx..]);
                l.extend_from_slice(left);
                r.extend_from_slice(&pr[pr.len() - ctx..]);
                r.extend_from_slice(right);
                (BODY_AUDIO_TOKENS, l, r)
            }
        };
        let (all, frames) = self.encode_stereo(&l_in, &r_in)?;
        if frames < tokens {
            candle_core::bail!("DAC produced {frames} frames, need at least {tokens}");
        }
        let start = (frames - tokens) * self.latent_dim;
        Ok((all[start..].to_vec(), tokens))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sinc_resample_preserves_dc_and_length() {
        let dc = vec![0.5f32; 24_000]; // 0.5 s at 48 kHz
        let down = sinc_resample(&dc, 48_000, 16_000);
        assert_eq!(down.len(), 8_000);
        // Interior samples must preserve DC level closely.
        for &v in &down[100..7_900] {
            assert!((v - 0.5).abs() < 1e-2, "DC drift: {v}");
        }
        let up = sinc_resample(&down, 16_000, 48_000);
        assert_eq!(up.len(), 24_000);
    }

    #[cfg(feature = "webgpu")]
    #[test]
    fn gpu_strided_conv1d_matches_cpu_reference() {
        let Ok(gpu) = ggml_rs_wgpu::WgpuBackend::nth(0, None) else { return };
        let (cin, cout, k, stride, pad, in_len) = (8usize, 12usize, 8usize, 4usize, 2usize, 64usize);
        let w: Vec<f32> = (0..cout * cin * k).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01).collect();
        let b: Vec<f32> = (0..cout).map(|i| (i as f32) * 0.05 - 0.2).collect();
        let x_ncl: Vec<f32> = (0..cin * in_len).map(|i| ((i * 19 % 89) as f32 - 44.0) * 0.02).collect();
        let cpu = Conv1d {
            w: Tensor::from_vec(w, (cout, cin, k), &Device::Cpu).unwrap(),
            b: Tensor::from_vec(b, (cout,), &Device::Cpu).unwrap(),
            stride,
            padding: pad,
            dilation: 1,
        };
        let x_t = Tensor::from_vec(x_ncl.clone(), (1, cin, in_len), &Device::Cpu).unwrap();
        let y_cpu = cpu
            .forward(&x_t)
            .unwrap()
            .squeeze(0)
            .unwrap()
            .transpose(0, 1)
            .unwrap()
            .contiguous()
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        let gpu_c = Conv1dGpu::from_cpu(&gpu, &cpu).unwrap().unwrap();
        // Transpose [cin, in_len] -> [in_len, cin]
        let mut x_lc = vec![0.0f32; in_len * cin];
        for c in 0..cin {
            for t in 0..in_len {
                x_lc[t * cin + c] = x_ncl[c * in_len + t];
            }
        }
        let xd = gpu.vec(x_lc.len());
        gpu.upload(&xd, &x_lc);
        let mut pool = VecPool::default();
        let mut rec = gpu.begin();
        rec.keep_groups(false);
        let (yd, out_len) = gpu_c.forward(&gpu, &mut pool, rec.as_mut(), &xd, in_len);
        rec.read(&yd);
        let y_gpu = rec.finish().pop().unwrap();
        assert_eq!(out_len * cout, y_cpu.len());
        assert_eq!(y_gpu.len(), y_cpu.len());
        let max_err = y_gpu
            .iter()
            .zip(y_cpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "GPU strided conv1d max error {max_err} >= 1e-3");
    }

    #[cfg(feature = "webgpu")]
    #[test]
    fn gpu_full_dac_pipeline_matches_cpu_on_nonzero_audio() {
        let Ok(gpu) = ggml_rs_wgpu::WgpuBackend::nth(0, None) else { return };
        struct Rng(u64);
        impl Rng {
            fn next_f(&mut self, scale: f32) -> f32 {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((self.0 >> 33) as u32) as f32 / (u32::MAX as f32);
                (u * 2.0 - 1.0) * scale
            }
            fn conv(&mut self, cout: usize, cin: usize, k: usize, stride: usize, padding: usize, dilation: usize) -> Conv1d {
                let s = (1.0 / ((cin * k) as f32).sqrt()) * 0.5;
                let w: Vec<f32> = (0..cout * cin * k).map(|_| self.next_f(s)).collect();
                let b: Vec<f32> = (0..cout).map(|_| self.next_f(0.05)).collect();
                Conv1d {
                    w: Tensor::from_vec(w, (cout, cin, k), &Device::Cpu).unwrap(),
                    b: Tensor::from_vec(b, (cout,), &Device::Cpu).unwrap(),
                    stride,
                    padding,
                    dilation,
                }
            }
            fn snake(&mut self, c: usize) -> Snake1d {
                let a: Vec<f32> = (0..c).map(|_| 0.5 + self.next_f(0.4).abs()).collect();
                let inv: Vec<f32> = a.iter().map(|&v| 1.0 / (v + 1e-9)).collect();
                Snake1d {
                    alpha: Tensor::from_vec(a, (1, c, 1), &Device::Cpu).unwrap(),
                    inv_alpha: Tensor::from_vec(inv, (1, c, 1), &Device::Cpu).unwrap(),
                }
            }
            fn res(&mut self, c: usize, dilation: usize) -> ResidualUnit {
                let pad = (6 * dilation) / 2;
                ResidualUnit {
                    snake1: self.snake(c),
                    conv1: self.conv(c, c, 7, 1, pad, dilation),
                    snake2: self.snake(c),
                    conv2: self.conv(c, c, 1, 1, 0, 1),
                }
            }
            fn blk(&mut self, cin: usize, cout: usize, stride: usize) -> EncoderBlock {
                EncoderBlock {
                    res1: self.res(cin, 1),
                    res3: self.res(cin, 3),
                    res9: self.res(cin, 9),
                    snake: self.snake(cin),
                    down: self.conv(cout, cin, 2 * stride, stride, stride.div_ceil(2), 1),
                }
            }
        }

        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let latent_dim = 16usize;
        let cpu_enc = DacEncoder {
            in_conv: rng.conv(8, 2, 7, 1, 3, 1),
            blocks: vec![rng.blk(8, 16, 4), rng.blk(16, 32, 5)],
            final_snake: rng.snake(32),
            final_conv: rng.conv(32, 32, 3, 1, 1, 1),
            proj_out: rng.conv(latent_dim * 2, 32, 1, 1, 0, 1),
            gpu_enc: None,
            mean: (0..latent_dim).map(|i| (i as f32) * 0.03 - 0.2).collect(),
            inv_std: vec![0.5; latent_dim],
            sample_rate: AVATAR_AUDIO_RATE,
            downsampling_ratio: 20,
            latent_dim,
        };
        let gpu_inner = DacGpu::from_cpu(gpu, &cpu_enc).unwrap().expect("DacGpu init");

        // Multi-frequency non-zero stereo waveform (400 samples -> 20 latent frames at ratio 20).
        let n = 400usize;
        let left: Vec<f32> = (0..n)
            .map(|i| 0.4 * (i as f32 * 0.09).sin() + 0.25 * (i as f32 * 0.31).cos())
            .collect();
        let right: Vec<f32> = (0..n)
            .map(|i| 0.35 * (i as f32 * 0.13 + 0.5).sin() - 0.2 * (i as f32 * 0.27).sin())
            .collect();

        let (y_cpu, f_cpu) = cpu_enc.encode_stereo(&left, &right).unwrap();
        let (y_gpu, f_gpu) = gpu_inner
            .encode_stereo(&left, &right, cpu_enc.latent_dim, &cpu_enc.mean, &cpu_enc.inv_std)
            .unwrap();
        assert_eq!(f_cpu, f_gpu);
        assert_eq!(y_cpu.len(), y_gpu.len());
        let max_abs = y_cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1.0);
        let max_err = y_gpu
            .iter()
            .zip(y_cpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let rel_err = max_err / max_abs;
        assert!(
            rel_err < 2e-3,
            "Full DacGpu vs CPU (F32 weights): max_err={max_err} max_abs={max_abs} rel_err={rel_err}"
        );

        // With F16-rounded weights (matching `gpu.conv1d_weights`), GPU and CPU must agree to FP32 tolerance!
        let round_f16 = |t: &Tensor| -> Tensor {
            let v: Vec<f32> = t
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .into_iter()
                .map(|x| half::f16::from_f32(x).to_f32())
                .collect();
            Tensor::from_vec(v, t.shape(), &Device::Cpu).unwrap()
        };
        let round_conv = |c: &Conv1d| Conv1d {
            w: round_f16(&c.w),
            b: c.b.clone(),
            stride: c.stride,
            padding: c.padding,
            dilation: c.dilation,
        };
        let round_res = |r: &ResidualUnit| ResidualUnit {
            snake1: Snake1d { alpha: r.snake1.alpha.clone(), inv_alpha: r.snake1.inv_alpha.clone() },
            conv1: round_conv(&r.conv1),
            snake2: Snake1d { alpha: r.snake2.alpha.clone(), inv_alpha: r.snake2.inv_alpha.clone() },
            conv2: round_conv(&r.conv2),
        };
        let cpu_f16 = DacEncoder {
            in_conv: round_conv(&cpu_enc.in_conv),
            blocks: cpu_enc
                .blocks
                .iter()
                .map(|b| EncoderBlock {
                    res1: round_res(&b.res1),
                    res3: round_res(&b.res3),
                    res9: round_res(&b.res9),
                    snake: Snake1d { alpha: b.snake.alpha.clone(), inv_alpha: b.snake.inv_alpha.clone() },
                    down: round_conv(&b.down),
                })
                .collect(),
            final_snake: Snake1d {
                alpha: cpu_enc.final_snake.alpha.clone(),
                inv_alpha: cpu_enc.final_snake.inv_alpha.clone(),
            },
            final_conv: round_conv(&cpu_enc.final_conv),
            proj_out: round_conv(&cpu_enc.proj_out),
            gpu_enc: None,
            mean: cpu_enc.mean.clone(),
            inv_std: cpu_enc.inv_std.clone(),
            sample_rate: cpu_enc.sample_rate,
            downsampling_ratio: cpu_enc.downsampling_ratio,
            latent_dim: cpu_enc.latent_dim,
        };
        let (y_cpu16, _) = cpu_f16.encode_stereo(&left, &right).unwrap();
        let max_err16 = y_gpu
            .iter()
            .zip(y_cpu16.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err16 < 1e-4,
            "Full DacGpu vs CPU (F16 weights): max_err={max_err16} >= 1e-4"
        );
    }
}
