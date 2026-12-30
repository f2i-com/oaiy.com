//! The flow: noise to the mel spectrogram the encoder's rows lead to, by a diffusion transformer's few steps. A row
//! attends to the voice's prompt and to the newest rows of the turn, each step to that step's own.

use ggml_quants::f32_dot::{axpy_fast, dot_rows_fast};
use rayon::prelude::*;

use super::layers::{exp, map, silu, softmax, standardise, Conv, File, Linear, Norm};
use super::HISTORY;

/// The guided and the free pass, run as one batch.
pub(super) const PASSES: usize = 2;
/// How far a step goes past the free pass towards the guided one (the publisher's; the files do not say it).
pub(super) const GUIDANCE: f32 = 0.7;
/// The blocks' own norms have no weights, and this epsilon; so does the last layer's.
pub(super) const EPS: f32 = 1e-6;

pub(super) struct Block {
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub out: Linear,
    /// Of each head's part of a query, and of a key.
    pub q_norm: Norm,
    pub k_norm: Norm,
    pub conv1: Conv,
    pub conv_norm: Norm,
    pub conv2: Conv,
    pub up: Linear,
    pub down: Linear,
    /// Each step's shift, scale and gate for the attention, the feed-forward and the convolutions (`[steps, 9, width]`).
    pub mods: Vec<f32>,
}

pub(super) struct Flow {
    pub mels: usize,
    pub width: usize,
    pub heads: usize,
    /// The times of the steps, and where the last one ends.
    pub times: Vec<f32>,
    pub enter: Linear,
    pub blocks: Vec<Block>,
    /// Each step's shift and scale before the last layer (`[steps, 2, width]`).
    pub last_mods: Vec<f32>,
    pub leave: Linear,
    /// The default voice, as the flow is told of it (`[mels]`).
    pub speaker: Vec<f32>,
    pub prompt: Prompt,
}

/// The voice's recording's keys and values, for each step, block, pass and head: the turns share them.
#[derive(Default)]
pub(super) struct Prompt {
    pub rows: usize,
    /// `[rows, head]` each.
    pub keys: Vec<f32>,
    /// `[head, rows]` each: an attention's sum of them is then one matrix by one vector.
    pub values: Vec<f32>,
}

/// What a turn keeps of one block in one step.
#[derive(Clone)]
pub(super) struct Past {
    /// Its newest rows' keys and values, a pass's head together (`[passes x heads][rows, head]`): the newest chunk
    /// first, each chunk's rows in their order, and cut off at the end. (So the oldest chunk still held, when only part of
    /// it is, is held by its first rows: the publisher's program does so, and the attention knows no places to mind.)
    pub keys: Vec<Vec<f32>>,
    pub values: Vec<Vec<f32>>,
    /// The last two rows into each of the two convolutions, for each pass (`[2 rows, width]`).
    pub into1: [Vec<f32>; PASSES],
    pub into2: [Vec<f32>; PASSES],
}

#[cfg(test)]
impl Past {
    pub fn size(&self) -> usize {
        self.keys.iter().chain(&self.values).chain(&self.into1).chain(&self.into2).map(Vec::len).sum()
    }
}

/// A turn's: every step's blocks in turn.
pub(super) type Memory = Vec<Past>;

/// `x` less its length.
fn unit(x: &[f32]) -> Vec<f32> {
    let length = (x.iter().map(|v| v * v).sum::<f32>() + 1e-12).sqrt();
    x.iter().map(|v| v / length).collect()
}

/// `x tanh(ln(1 + e^x))`.
fn mish(x: f32) -> f32 {
    let e = exp(x.min(20.0));
    let e = e * (e + 2.0);
    x * (e / (e + 2.0))
}

/// `x (1 + tanh(u)) / 2`, the usual stand-in for the exact one, its tanh written as the logistic function it is.
fn gelu(x: f32) -> f32 {
    x / (1.0 + exp(-2.0 * 0.797_884_6 * x * (1.0 + 0.044_715 * x * x)))
}

/// The blocks `flow` has.
fn blocks(flow: &File) -> usize {
    (0..).take_while(|i| flow.shape(&format!("estimator.blocks.{i}.attn.to_q.weight")).is_ok()).count()
}

impl Flow {
    /// The network, for a voice of the speaker's vector `voice`, that takes `steps` steps and has heard nothing yet.
    pub fn load(flow: &File, extra: &File, steps: usize, voice: &[f32]) -> Result<Self, String> {
        let (width, inputs) = match flow.shape("estimator.in_proj.weight")?[..] {
            [w, i] if w > 0 && i > 0 && i % 4 == 0 => (w, i),
            ref other => return Err(format!("flow_matching.gguf: the first layer is {other:?}")),
        };
        let mels = inputs / 4;
        let head = match flow.shape("estimator.blocks.0.attn.q_norm.weight")?[..] {
            [h] if h > 0 && width % h == 0 => h,
            ref other => return Err(format!("flow_matching.gguf: a head's norm is {other:?} for rows of {width}")),
        };
        let heads = width / head;
        let count = blocks(flow);
        if count == 0 {
            return Err("flow_matching.gguf: no blocks".into());
        }
        let times: Vec<f32> = (0..=steps).map(|i| (1.0 - (i as f64 / steps as f64 * std::f64::consts::FRAC_PI_2).cos()) as f32).collect();
        // what each step's time does is the same in every chunk: worked out once
        let waves = match flow.shape("estimator.t_embedder.mlp.0.weight")?[..] {
            [_, k] if k > 0 && k % 2 == 0 => k,
            ref other => return Err(format!("flow_matching.gguf: the time's layer is {other:?}")),
        };
        let mut time = vec![0.0f32; steps * waves];
        for (row, &t) in time.chunks_exact_mut(waves).zip(&times) {
            for i in 0..waves / 2 {
                let angle = t as f64 * 1000.0 * (-(10_000f64.ln()) * i as f64 / (waves / 2) as f64).exp();
                row[i] = angle.cos() as f32;
                row[waves / 2 + i] = angle.sin() as f32;
            }
        }
        let mut time = flow.linear("estimator.t_embedder.mlp.0", width, waves)?.run(&time);
        map(&mut time, silu);
        let mut time = flow.linear("estimator.t_embedder.mlp.2", width, width)?.run(&time);
        map(&mut time, silu);
        let blocks = (0..count)
            .map(|i| {
                let name = |part: &str| format!("estimator.blocks.{i}.{part}");
                let inner = match flow.shape(&name("mlp.fc1.weight"))?[..] {
                    [n, _] if n > 0 => n,
                    ref other => return Err(format!("flow_matching.gguf: block {i}'s feed-forward is {other:?}")),
                };
                Ok(Block {
                    q: flow.linear(&name("attn.to_q"), width, width)?,
                    k: flow.linear(&name("attn.to_k"), width, width)?,
                    v: flow.linear(&name("attn.to_v"), width, width)?,
                    out: flow.linear(&name("attn.proj"), width, width)?,
                    q_norm: flow.norm(&name("attn.q_norm"), head, 1e-5)?,
                    k_norm: flow.norm(&name("attn.k_norm"), head, 1e-5)?,
                    conv1: flow.conv(&name("conv.block.1"), width, width)?,
                    conv_norm: flow.norm(&name("conv.block.3"), width, 1e-5)?,
                    conv2: flow.conv(&name("conv.block.6"), width, width)?,
                    up: flow.linear(&name("mlp.fc1"), inner, width)?,
                    down: flow.linear(&name("mlp.fc2"), width, inner)?,
                    mods: flow.linear(&name("adaLN_modulation.1"), 9 * width, width)?.run(&time),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        if let Some(i) = blocks.iter().position(|b| b.conv1.k != 3 || b.conv2.k != 3) {
            return Err(format!("flow_matching.gguf: block {i}'s convolutions are not of three taps"));
        }
        Ok(Self {
            mels,
            width,
            heads,
            times,
            enter: flow.linear("estimator.in_proj", width, inputs)?,
            blocks,
            last_mods: flow.linear("estimator.final_layer.adaLN_modulation.1", 2 * width, width)?.run(&time),
            leave: flow.linear("estimator.final_layer.linear", mels, width)?,
            speaker: extra.linear("spk_embed_affine_layer", mels, voice.len())?.run(&unit(voice)),
            prompt: Prompt::default(),
        })
    }

    /// The steps the published voice's cache was made for, and its speaker's vector.
    pub fn published_voice(flow: &File, prompt: &File) -> Result<(usize, Vec<f32>), String> {
        let slots = match prompt.shape("prompt_cache.estimator_cnn_cache")?[..] {
            [PASSES, slots, 2, _] => slots,
            ref other => return Err(format!("prompt_cache.gguf: the flow's convolutions' cache is {other:?}")),
        };
        let count = blocks(flow);
        if count == 0 || slots == 0 || slots % count != 0 {
            return Err(format!("prompt_cache.gguf: the flow's cache is of {slots} blocks, where it has {count} a step"));
        }
        let shape = prompt.shape("prompt_cache.spk_cb")?;
        match shape[..] {
            [1, _] | [_] => Ok((slots / count, prompt.values("prompt_cache.spk_cb", &shape)?)),
            ref other => Err(format!("prompt_cache.gguf: the voice is {other:?}")),
        }
    }

    /// Takes the published voice's recording for heard; the memory a turn starts with.
    pub fn published(&mut self, prompt: &File) -> Result<Memory, String> {
        let (width, heads, head) = (self.width, self.heads, self.width / self.heads);
        let (steps, count) = (self.steps(), self.blocks.len());
        let rows = match prompt.shape("prompt_cache.estimator_att_cache")?[..] {
            [_, _, rows, _] if rows > 0 => rows,
            ref other => return Err(format!("prompt_cache.gguf: the flow's cache is {other:?}")),
        };
        let cache = prompt.values("prompt_cache.estimator_att_cache", &[PASSES, steps * count * heads, rows, 2 * head])?;
        let slots = steps * count * PASSES * heads;
        // the file has the passes outermost; a block's attention reads both passes' heads
        let slot_of = |slot: usize| -> &[f32] {
            let (block, pass, h) = (slot / (PASSES * heads), slot / heads % PASSES, slot % heads);
            &cache[(pass * steps * count * heads + block * heads + h) * rows * 2 * head..][..rows * 2 * head]
        };
        let (mut keys, mut values) = (vec![0.0f32; slots * rows * head], vec![0.0f32; slots * rows * head]);
        keys.par_chunks_mut(rows * head).zip(values.par_chunks_mut(rows * head)).enumerate().for_each(|(slot, (keys, values))| {
            for (r, row) in slot_of(slot).chunks_exact(2 * head).enumerate() {
                keys[r * head..(r + 1) * head].copy_from_slice(&row[..head]);
                row[head..].iter().enumerate().for_each(|(d, &v)| values[d * rows + r] = v);
            }
        });
        drop(cache);
        let convs = prompt.values("prompt_cache.estimator_cnn_cache", &[PASSES, steps * count, 2, 2 * width])?;
        let memory = (0..steps * count)
            .map(|block| {
                let into = |pass: usize, at: usize| -> Vec<f32> {
                    let start = (pass * steps * count + block) * 4 * width;
                    convs[start..start + 4 * width].chunks_exact(2 * width).flat_map(|row| &row[at..at + width]).copied().collect()
                };
                let none = || vec![Vec::new(); PASSES * heads];
                Past { keys: none(), values: none(), into1: [into(0, 0), into(1, 0)], into2: [into(0, width), into(1, width)] }
            })
            .collect();
        self.prompt = Prompt { rows, keys, values };
        Ok(memory)
    }

    /// Hears a voice's recording: `mel`, its spectrogram, and `lead`, what the encoder makes of its tokens. The memory a
    /// turn starts with.
    pub fn hear(&mut self, lead: &[f32], mel: &[f32], noise: Vec<f32>) -> Memory {
        let (rows, head) = (mel.len() / self.mels, self.width / self.heads);
        let deaf = || {
            let (none, zeros) = (|| vec![Vec::new(); PASSES * self.heads], || vec![0.0; 2 * self.width]);
            Past { keys: none(), values: none(), into1: [zeros(), zeros()], into2: [zeros(), zeros()] }
        };
        let mut memory: Memory = (0..self.steps() * self.blocks.len()).map(|_| deaf()).collect();
        self.go(lead, mel, noise, &mut memory, rows);
        let kept = |of: fn(&mut Past) -> &mut Vec<Vec<f32>>, memory: &mut Memory| -> Vec<Vec<f32>> { memory.iter_mut().flat_map(|past| of(past).iter_mut().map(std::mem::take)).collect() };
        let keys = kept(|past| &mut past.keys, &mut memory).concat();
        let across = kept(|past| &mut past.values, &mut memory);
        let mut values = vec![0.0f32; keys.len()];
        values.par_chunks_mut(rows * head).zip(across).for_each(|(values, across)| {
            for (r, row) in across.chunks_exact(head).enumerate() {
                row.iter().enumerate().for_each(|(d, &v)| values[d * rows + r] = v);
            }
        });
        self.prompt = Prompt { rows, keys, values };
        memory
    }

    pub fn steps(&self) -> usize {
        self.times.len() - 1
    }

    /// The mel spectrogram (`[rows, mels]`) `lead` (the encoder's rows) and `noise` (as many) come to.
    pub fn run(&self, lead: &[f32], noise: Vec<f32>, memory: &mut Memory) -> Vec<f32> {
        self.go(lead, &[], noise, memory, HISTORY)
    }

    /// [`Self::run`], told that the spectrogram is `known` (or nothing of it), with the newest `keep` rows kept.
    fn go(&self, lead: &[f32], known: &[f32], noise: Vec<f32>, memory: &mut Memory, keep: usize) -> Vec<f32> {
        let mut x = noise;
        for step in 0..self.steps() {
            let v = self.one(step, &x, lead, known, memory, keep);
            let (guided, free) = v.split_at(x.len());
            let ahead = self.times[step + 1] - self.times[step];
            for ((x, g), f) in x.iter_mut().zip(guided).zip(free) {
                *x += ahead * ((1.0 + GUIDANCE) * g - GUIDANCE * f);
            }
        }
        x
    }

    /// Where step `step` would take `x`: the guided pass's rows, then the free one's.
    #[cfg(test)]
    pub fn step(&self, step: usize, x: &[f32], lead: &[f32], memory: &mut Memory) -> Vec<f32> {
        self.one(step, x, lead, &[], memory, HISTORY)
    }

    fn one(&self, step: usize, x: &[f32], lead: &[f32], known: &[f32], memory: &mut Memory, keep: usize) -> Vec<f32> {
        let (w, mels, rows) = (self.width, self.mels, x.len() / self.mels);
        // (the free pass is told neither what is said nor by whom; the last quarter is the spectrogram where it is known,
        // which only a voice's own recording's is)
        let mut into = vec![0.0f32; PASSES * rows * 4 * mels];
        for (r, row) in into.chunks_exact_mut(4 * mels).enumerate() {
            row[..mels].copy_from_slice(&x[r % rows * mels..][..mels]);
            if r < rows {
                row[mels..2 * mels].copy_from_slice(&lead[r * mels..][..mels]);
                row[2 * mels..3 * mels].copy_from_slice(&self.speaker);
                if let Some(known) = known.get(r * mels..(r + 1) * mels) {
                    row[3 * mels..].copy_from_slice(known);
                }
            }
        }
        let mut h = self.enter.run(&into);
        for (b, block) in self.blocks.iter().enumerate() {
            let slot = step * self.blocks.len() + b;
            let mods = &block.mods[step * 9 * w..(step + 1) * 9 * w];
            let m = |i: usize| &mods[i * w..(i + 1) * w];
            let y = self.attention(block, slot, &modulated(&h, m(0), m(1)), &mut memory[slot], keep);
            add_gated(&mut h, &y, m(2));
            let y = convolved(block, &modulated(&h, m(6), m(7)), &mut memory[slot]);
            add_gated(&mut h, &y, m(8));
            let mut y = block.up.run(&modulated(&h, m(3), m(4)));
            map(&mut y, gelu);
            add_gated(&mut h, &block.down.run(&y), m(5));
        }
        let mods = &self.last_mods[step * 2 * w..(step + 1) * 2 * w];
        self.leave.run(&modulated(&h, &mods[..w], &mods[w..]))
    }

    /// Each pass's rows attending to the prompt's, the turn's newest and each other.
    fn attention(&self, block: &Block, slot: usize, x: &[f32], past: &mut Past, keep: usize) -> Vec<f32> {
        let (w, heads) = (self.width, self.heads);
        let (head, rows) = (w / heads, x.len() / w / PASSES);
        let (mut q, mut k, v) = (block.q.run(x), block.k.run(x), block.v.run(x));
        block.q_norm.run(&mut q);
        block.k_norm.run(&mut k);
        for (new, to) in [(&k, &mut past.keys), (&v, &mut past.values)] {
            to.par_iter_mut().enumerate().for_each(|(lane, to)| {
                let (pass, h) = (lane / heads, lane % heads);
                let mut all: Vec<f32> = new[pass * rows * w..(pass + 1) * rows * w].chunks_exact(w).flat_map(|row| &row[h * head..(h + 1) * head]).copied().collect();
                all.extend_from_slice(to);
                *to = all;
            });
        }
        let scale = 1.0 / (head as f32).sqrt();
        let old = self.prompt.rows;
        let mut y = vec![0.0f32; x.len()];
        y.par_chunks_mut(head).enumerate().for_each(|(at, y)| {
            let lane = at / heads / rows * heads + at % heads;
            let query = &q[at * head..(at + 1) * head];
            let start = (slot * PASSES * heads + lane) * old * head;
            let prompt = start..start + old * head;
            let newer = past.keys[lane].len() / head;
            let mut scores = vec![0.0f32; old + newer];
            let (first, second) = scores.split_at_mut(old);
            dot_rows_fast(&self.prompt.keys[prompt.clone()], query, old, head, first);
            dot_rows_fast(&past.keys[lane], query, newer, head, second);
            scores.iter_mut().for_each(|s| *s *= scale);
            softmax(&mut scores);
            dot_rows_fast(&self.prompt.values[prompt], &scores[..old], head, old, y);
            for (value, &weight) in past.values[lane].chunks_exact(head).zip(&scores[old..]) {
                axpy_fast(y, value, weight);
            }
        });
        past.keys.iter_mut().chain(&mut past.values).for_each(|held| held.truncate(keep * head));
        block.out.run(&y)
    }
}

/// The block's two convolutions, each pass going on from its own last rows.
fn convolved(block: &Block, x: &[f32], past: &mut Past) -> Vec<f32> {
    let half = x.len() / PASSES;
    let mut out = Vec::with_capacity(x.len());
    for (pass, x) in x.chunks_exact(half).enumerate() {
        let mut h = block.conv1.run(&super::encoder::joined(&mut past.into1[pass], x), 1, 1, 0, 0);
        block.conv_norm.run(&mut h);
        map(&mut h, mish);
        out.extend(block.conv2.run(&super::encoder::joined(&mut past.into2[pass], &h), 1, 1, 0, 0));
    }
    out
}

/// `x`'s rows normed, times `1 + scale`, plus `shift`.
fn modulated(x: &[f32], shift: &[f32], scale: &[f32]) -> Vec<f32> {
    let mut out = x.to_vec();
    out.par_chunks_mut(shift.len()).for_each(|row| {
        standardise(row, EPS);
        for ((v, scale), shift) in row.iter_mut().zip(scale).zip(shift) {
            *v = *v * (1.0 + scale) + shift;
        }
    });
    out
}

fn add_gated(x: &mut [f32], y: &[f32], gate: &[f32]) {
    x.par_chunks_mut(gate.len()).zip(y.par_chunks(gate.len())).for_each(|(x, y)| {
        for ((x, y), g) in x.iter_mut().zip(y).zip(gate) {
            *x += y * g;
        }
    });
}
