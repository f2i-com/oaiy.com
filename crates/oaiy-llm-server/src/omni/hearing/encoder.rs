//! The audio encoder and the projector after it, on the CPU: Whisper medium's encoder (two convolutions, a learned
//! position each 20 ms, pre-norm blocks of full attention and a GELU MLP, a last norm) as the publisher runs it a
//! stretch at a time, each stretch's queries over the keys and values kept of those before it and its own; then two
//! linear layers to the language model's width.
//!
//! Its matrices stay in the file as published: a row of one is widened to f32 where it is multiplied.

use half::f16;
use half::slice::HalfFloatSliceExt;
use rayon::prelude::*;

use ggml_quants::f32_dot::{axpy_fast, dot_rows_fast};
use ggml_quants::GgmlType;
use ggml_rs::QuantizedTensor;
use gguf::{Array, GgufFile};

use super::mel::{Filters, HOP, LONGEST};
use crate::llm::loader::{load_tensor_f32, load_tensor_packed};

/// PyTorch's `LayerNorm`'s, which the publisher's layers leave as it is.
pub(super) const EPS: f32 = 1e-5;
/// A convolution's taps, and the zeros past each end of what it is given.
pub(super) const TAPS: usize = 3;

/// `y = W x + b`, `W` `[n, k]` in the file.
pub(super) struct Linear {
    pub(super) w: QuantizedTensor,
    pub(super) b: Option<Vec<f32>>,
    pub(super) n: usize,
    pub(super) k: usize,
}

/// A layer norm's weight and bias.
pub(super) struct Norm {
    pub(super) w: Vec<f32>,
    pub(super) b: Vec<f32>,
}

pub(super) struct Block {
    pub(super) norm1: Norm,
    pub(super) q: Linear,
    pub(super) k: Linear,
    pub(super) v: Linear,
    pub(super) o: Linear,
    pub(super) norm2: Norm,
    pub(super) fc1: Linear,
    pub(super) fc2: Linear,
}

/// The encoder's weights and what the file says of its shape.
pub(super) struct Encoder {
    pub(super) width: usize,
    pub(super) heads: usize,
    /// Rows averaged into one of the language model's.
    pub(super) pool: usize,
    pub(super) mels: usize,
    /// Each over a step's neighbours laid out channel by channel (`[width, channels * TAPS]`, as the file has them).
    pub(super) conv1: Linear,
    pub(super) conv2: Linear,
    /// `[positions, width]`
    pub(super) embed: Vec<f32>,
    pub(super) positions: usize,
    pub(super) blocks: Vec<Block>,
    pub(super) post: Norm,
    pub(super) up: Linear,
    pub(super) down: Linear,
}

/// A stretch of sound for the encoder.
pub(super) struct Stretch<'a> {
    /// `[frames, mels]`
    pub(super) mel: &'a [f32],
    /// The convolved rows left out before those wanted (heard for the convolutions' sake alone), and those wanted.
    pub(super) lead: usize,
    pub(super) rows: usize,
}

/// The keys and values of the rows heard so far, a block's by head, each `[rows, head_dim]`.
pub(super) struct Memory {
    pub(super) rows: usize,
    /// The most rows it will be given.
    room: usize,
    blocks: Vec<Vec<(Vec<f32>, Vec<f32>)>>,
}

impl Memory {
    pub(super) fn clear(&mut self) {
        self.rows = 0;
    }
}

/// The rows `frames` mel frames are after the second convolution's stride of 2.
pub(super) fn convolved(frames: usize) -> usize {
    frames.div_ceil(2)
}

impl Linear {
    fn load(g: &GgufFile, name: &str, shape: &[usize], bias: bool) -> Result<Linear, String> {
        let weight = format!("{name}.weight");
        let info = g.tensor_by_name(&weight).ok_or_else(|| format!("no tensor {weight}"))?;
        let have: Vec<usize> = info.shape.iter().rev().map(|&d| d as usize).collect();
        if have != shape {
            return Err(format!("{weight} is {have:?} where {shape:?} is wanted"));
        }
        let (n, k) = (shape[0], shape[1..].iter().product::<usize>());
        // (a row at a time is widened: its blocks must be its own)
        if !ggml_quants::is_supported(info.dtype) || shape.last().is_none_or(|l| l % info.dtype.block_size() != 0) {
            return Err(format!("{weight}: no way to read {:?} here", info.dtype));
        }
        let w = load_tensor_packed(g, info).map_err(|e| format!("{weight}: {e}"))?;
        let b = if bias { Some(vector(g, &format!("{name}.bias"), n)?) } else { None };
        Ok(Linear { w, b, n, k })
    }

    /// Rows `from..` of the matrix, as many as `out` holds, as f32.
    fn widen(&self, from: usize, out: &mut [f32], halves: &mut Vec<f16>) {
        let dtype = self.w.dtype();
        let bytes = |values: usize| values / dtype.block_size() * dtype.type_size();
        let at = bytes(from * self.k);
        let raw = &self.w.bytes()[at..at + bytes(out.len())];
        if dtype == GgmlType::F16 {
            halves.clear();
            halves.extend(raw.chunks_exact(2).map(|b| f16::from_le_bytes([b[0], b[1]])));
            halves.convert_to_f32_slice(out);
        } else {
            ggml_quants::dequantize(dtype, raw, out).expect("a kind of matrix checked as it was loaded");
        }
    }

    /// The whole matrix as f32.
    pub(super) fn dense(&self) -> Vec<f32> {
        let mut out = vec![0f32; self.n * self.k];
        out.par_chunks_mut(self.k * 64).enumerate().for_each_init(Vec::new, |halves, (i, rows)| self.widen(i * 64, rows, halves));
        out
    }

    /// Each row of `x` (`[rows, k]`) through the layer: `[rows, n]`.
    fn run(&self, x: &[f32]) -> Vec<f32> {
        // (outputs a task widens and multiplies together)
        const TOGETHER: usize = 16;
        let rows = x.len() / self.k;
        // each task's outputs, `[outputs, rows]`-wise by task: a row's lie side by side within one
        let mut parts = vec![0f32; self.n * rows];
        parts.par_chunks_mut(TOGETHER * rows).enumerate().for_each_init(
            || (vec![0f32; TOGETHER * self.k], Vec::new()),
            |(w, halves), (i, part)| {
                let n = part.len() / rows;
                let w = &mut w[..n * self.k];
                self.widen(i * TOGETHER, w, halves);
                for (x, y) in x.chunks_exact(self.k).zip(part.chunks_exact_mut(n)) {
                    dot_rows_fast(w, x, n, self.k, y);
                }
            },
        );
        let mut y = vec![0f32; self.n * rows];
        y.par_chunks_mut(self.n).enumerate().for_each(|(r, y)| {
            for (y, part) in y.chunks_mut(TOGETHER).zip(parts.chunks(TOGETHER * rows)) {
                let n = y.len();
                y.copy_from_slice(&part[r * n..(r + 1) * n]);
            }
            if let Some(b) = &self.b {
                y.iter_mut().zip(b).for_each(|(y, b)| *y += b);
            }
        });
        y
    }
}

/// The tensor `name` of `n` values, as f32.
fn vector(g: &GgufFile, name: &str, n: usize) -> Result<Vec<f32>, String> {
    let info = g.tensor_by_name(name).ok_or_else(|| format!("no tensor {name}"))?;
    if info.numel() != n as u64 {
        return Err(format!("{name} is {:?} where {n} values are wanted", info.shape));
    }
    Ok(load_tensor_f32(g, info).map_err(|e| format!("{name}: {e}"))?.data().to_vec())
}

impl Norm {
    fn load(g: &GgufFile, name: &str, n: usize) -> Result<Norm, String> {
        Ok(Norm { w: vector(g, &format!("{name}.weight"), n)?, b: vector(g, &format!("{name}.bias"), n)? })
    }

    fn run(&self, x: &[f32]) -> Vec<f32> {
        let d = self.w.len();
        let mut out = vec![0f32; x.len()];
        out.par_chunks_mut(d).zip(x.par_chunks(d)).for_each(|(out, x)| {
            let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / d as f64;
            let var = x.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / d as f64;
            let (mean, over) = (mean as f32, (1.0 / (var + f64::from(EPS)).sqrt()) as f32);
            for (((o, x), w), b) in out.iter_mut().zip(x).zip(&self.w).zip(&self.b) {
                *o = (x - mean) * over * w + b;
            }
        });
        out
    }
}

/// The exact GELU (Whisper's), its erf by Abramowitz and Stegun's 7.1.26 as the devices' kernel has it (within 1.5e-7).
fn gelu(x: &mut [f32]) {
    x.par_chunks_mut(4096).for_each(|x| {
        for v in x {
            let z = v.abs() * std::f32::consts::FRAC_1_SQRT_2;
            let t = 1.0 / (1.0 + 0.327_591_1 * z);
            let poly = t * (0.254_829_6 + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
            let erf = v.signum() * (1.0 - poly * (-z * z).exp());
            *v = 0.5 * *v * (1.0 + erf);
        }
    });
}

/// What a convolution of [`TAPS`] multiplies for its outputs `rows`, `stride` steps apart: each one's step of `x`
/// (`[steps, channels]`) and its neighbours, channel by channel, zeros past the ends. `[rows, channels * TAPS]`.
fn neighbours(x: &[f32], channels: usize, stride: usize, rows: std::ops::Range<usize>) -> Vec<f32> {
    let steps = x.len() / channels;
    let mut out = vec![0f32; rows.len() * channels * TAPS];
    for (row, out) in rows.zip(out.chunks_exact_mut(channels * TAPS)) {
        for tap in 0..TAPS {
            let Some(step) = (row * stride + tap).checked_sub(TAPS / 2).filter(|&s| s < steps) else { continue };
            for (c, v) in x[step * channels..(step + 1) * channels].iter().enumerate() {
                out[c * TAPS + tap] = *v;
            }
        }
    }
    out
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
}

impl Encoder {
    /// The weights in `g`, each held to the shape the file's own numbers give it, and its mel filters.
    pub(super) fn load(g: &GgufFile) -> Result<(Encoder, Filters), String> {
        let number = |key: &str| {
            let v = g.get_u64(key).map_err(|e| format!("{key}: {e}"))?;
            usize::try_from(v).ok().filter(|v| (1..=1 << 20).contains(v)).ok_or_else(|| format!("{key} is {v}"))
        };
        let (width, heads, ff, layers) = (number("d_model")?, number("encoder_attention_heads")?, number("encoder_ffn_dim")?, number("encoder_layers")?);
        let (pool, mels, bins) = (number("audio_pool_step")?, number("n_mel")?, number("n_fft")?);
        if width % heads != 0 {
            return Err(format!("{heads} heads of a width of {width}"));
        }
        let filters = match g.get("filters").map_err(|e| format!("filters: {e}"))?.as_array() {
            Some(Array::F32(w)) => Filters::new(w, mels, bins)?,
            _ => return Err("filters: not a list of f32".into()),
        };
        let shape = |name: &str| -> Result<Vec<usize>, String> {
            let info = g.tensor_by_name(name).ok_or_else(|| format!("no tensor {name}"))?;
            Ok(info.shape.iter().rev().map(|&d| d as usize).collect())
        };
        let embed = "encoder.positional_embedding";
        let positions = shape(embed)?.first().copied().unwrap_or(0);
        // (a clip's longest piece has a position a row)
        if positions < convolved(LONGEST / HOP) || positions > 1 << 20 {
            return Err(format!("{embed}: {positions} positions"));
        }
        let out = shape("audio_projector.linear2.weight")?.first().copied().unwrap_or(0);
        let mut blocks = Vec::new();
        for i in 0..layers {
            let of = |part: &str| format!("encoder.blocks.{i}.{part}");
            blocks.push(Block {
                norm1: Norm::load(g, &of("attn_ln"), width)?,
                q: Linear::load(g, &of("attn.query"), &[width, width], true)?,
                k: Linear::load(g, &of("attn.key"), &[width, width], false)?,
                v: Linear::load(g, &of("attn.value"), &[width, width], true)?,
                o: Linear::load(g, &of("attn.out"), &[width, width], true)?,
                norm2: Norm::load(g, &of("mlp_ln"), width)?,
                fc1: Linear::load(g, &of("mlp.0"), &[ff, width], true)?,
                fc2: Linear::load(g, &of("mlp.2"), &[width, ff], true)?,
            });
        }
        let encoder = Encoder {
            width,
            heads,
            pool,
            mels,
            conv1: Linear::load(g, "encoder.conv1", &[width, mels, TAPS], true)?,
            conv2: Linear::load(g, "encoder.conv2", &[width, width, TAPS], true)?,
            embed: vector(g, embed, positions.saturating_mul(width))?,
            positions,
            blocks,
            post: Norm::load(g, "encoder.ln_post", width)?,
            up: Linear::load(g, "audio_projector.linear1", &[out, width], true)?,
            down: Linear::load(g, "audio_projector.linear2", &[out, out], true)?,
        };
        Ok((encoder, filters))
    }

    /// Nothing heard yet, with room for `room` rows.
    pub(super) fn memory(&self, room: usize) -> Memory {
        Memory { rows: 0, room, blocks: self.blocks.iter().map(|_| vec![(Vec::new(), Vec::new()); self.heads]).collect() }
    }

    /// The encoder's states of a stretch after what `memory` holds, which then holds it too: `[rows, width]`.
    pub(super) fn states(&self, s: &Stretch<'_>, memory: &mut Memory) -> Result<Vec<f32>, String> {
        let d = self.width;
        let past = memory.rows;
        if past + s.rows > memory.room.min(self.positions) {
            return Err(format!("{} rows of sound after {past}, of {} at most", s.rows, memory.room.min(self.positions)));
        }
        let frames = s.mel.len() / self.mels;
        let mut c = self.conv1.run(&neighbours(s.mel, self.mels, 1, 0..frames));
        gelu(&mut c);
        let mut x = self.conv2.run(&neighbours(&c, d, 2, s.lead..s.lead + s.rows));
        gelu(&mut x);
        add(&mut x, &self.embed[past * d..(past + s.rows) * d]);
        for (block, kept) in self.blocks.iter().zip(&mut memory.blocks) {
            let normed = block.norm1.run(&x);
            let att = self.attend(&block.q.run(&normed), &block.k.run(&normed), &block.v.run(&normed), kept, past, memory.room);
            add(&mut x, &block.o.run(&att));
            let mut f = block.fc1.run(&block.norm2.run(&x));
            gelu(&mut f);
            add(&mut x, &block.fc2.run(&f));
        }
        memory.rows = past + s.rows;
        Ok(self.post.run(&x))
    }

    /// The states in the language model's width: `[rows, out]`, not yet pooled.
    pub(super) fn project(&self, states: &[f32]) -> Vec<f32> {
        let mut x = self.up.run(states);
        x.iter_mut().for_each(|v| *v = v.max(0.0));
        self.down.run(&x)
    }

    /// Every query over the `past` keys and values kept and the stretch's own (each `[rows, width]`), then kept too.
    fn attend(&self, q: &[f32], k: &[f32], v: &[f32], kept: &mut [(Vec<f32>, Vec<f32>)], past: usize, room: usize) -> Vec<f32> {
        let (d, hd) = (self.width, self.width / self.heads);
        let scale = 1.0 / (hd as f32).sqrt();
        let rows = q.len() / d;
        let total = past + rows;
        let heads: Vec<Vec<f32>> = kept
            .par_iter_mut()
            .enumerate()
            .map(|(h, (ks, vs))| {
                for (all, new) in [(&mut *ks, k), (&mut *vs, v)] {
                    all.truncate(past * hd);
                    // (all its room at once: grown by doubling it would be half as much again)
                    all.reserve_exact(room * hd - all.len());
                    new.chunks_exact(d).for_each(|row| all.extend_from_slice(&row[h * hd..(h + 1) * hd]));
                }
                let mut out = vec![0f32; rows * hd];
                let mut w = vec![0f32; total];
                for (q, out) in q.chunks_exact(d).zip(out.chunks_exact_mut(hd)) {
                    dot_rows_fast(ks, &q[h * hd..(h + 1) * hd], total, hd, &mut w);
                    let most = w.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    w.iter_mut().for_each(|w| *w = ((*w - most) * scale).exp());
                    let over = 1.0 / w.iter().sum::<f32>();
                    for (v, w) in vs.chunks_exact(hd).zip(&w) {
                        axpy_fast(out, v, w * over);
                    }
                }
                out
            })
            .collect();
        let mut out = vec![0f32; rows * d];
        for (h, head) in heads.iter().enumerate() {
            for (row, part) in out.chunks_exact_mut(d).zip(head.chunks_exact(hd)) {
                row[h * hd..(h + 1) * hd].copy_from_slice(part);
            }
        }
        out
    }
}
