//! The upsampling conformer: audio tokens (25 a second) to the 50 rows a second the flow is led by. Each token's rows wait
//! for the three tokens after it, and look back over all that is kept of the turn.

use ggml_quants::f32_dot::{axpy_fast, dot_rows_fast};
use rayon::prelude::*;

use super::layers::{map, silu, softmax, Conv, File, Linear, Norm};
use super::{CHUNK, HISTORY, LOOKAHEAD, ROWS};

/// One conformer layer: attention that knows how far apart two rows are, then a feed-forward.
pub(super) struct Layer {
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub out: Linear,
    /// What each head adds to a query against the keys, and against the distances (`[heads, head]`).
    pub by_key: Vec<f32>,
    pub by_place: Vec<f32>,
    /// Each distance's row for each head (`[heads, distances, head]`), the farthest back first: see [`Stage::farthest`].
    pub places: Vec<f32>,
    pub norm_attention: Norm,
    pub norm_forward: Norm,
    pub up: Linear,
    pub down: Linear,
}

/// The tokens a chunk is heard with: those of the voice's prompt, the newest kept behind them, and the most a chunk has.
#[derive(Clone, Copy)]
pub(super) struct Reach {
    pub prompt: usize,
    pub history: usize,
    pub most: usize,
}

impl Reach {
    /// A turn's, in a voice whose recording has `prompt` tokens.
    pub fn speaking(prompt: usize) -> Self {
        Self { prompt, history: HISTORY / ROWS, most: CHUNK + LOOKAHEAD }
    }

    /// That recording's own: heard whole, and all of it kept.
    pub fn hearing(prompt: usize) -> Self {
        Self { prompt, history: 0, most: prompt }
    }
}

/// The layers at one rate, and the window they look back over.
pub(super) struct Stage {
    pub layers: Vec<Layer>,
    /// Rows of the voice's prompt, which are never dropped, and the newest rows kept behind them.
    pub prompt: usize,
    pub history: usize,
    /// The most rows one chunk has.
    pub most: usize,
}

impl Stage {
    /// The distance of the first row of a [`Layer::places`]: the last query of the largest chunk to the oldest key.
    pub fn farthest(&self) -> usize {
        self.prompt + self.history + self.most - 1
    }

    /// Distances from [`Self::farthest`] back down to a chunk's first query's to its last key.
    pub fn distances(&self) -> usize {
        self.farthest() + self.most
    }
}

pub(super) struct Encoder {
    /// The tokens' rows (`[tokens, width]`).
    pub tokens: Vec<f32>,
    pub vocabulary: usize,
    pub width: usize,
    pub heads: usize,
    pub embed: Linear,
    pub embed_norm: Norm,
    pub look1: Conv,
    pub look2: Conv,
    /// The six layers at the tokens' rate, and the four at the sound's.
    pub slow: Stage,
    pub up: Conv,
    pub up_embed: Linear,
    pub up_norm: Norm,
    pub fast: Stage,
    pub last_norm: Norm,
    pub to_mels: Linear,
}

/// One layer's keys and values so far, a head's together (`[rows, head]` each).
#[derive(Clone)]
pub(super) struct Past {
    pub keys: Vec<Vec<f32>>,
    pub values: Vec<Vec<f32>>,
}

/// What a turn keeps between chunks.
#[derive(Clone)]
pub(super) struct Memory {
    /// The rows the second look-ahead convolution, and the upsampling one, still need (`[2, width]`, `[4, width]`).
    pub look: Vec<f32>,
    pub up: Vec<f32>,
    pub slow: Vec<Past>,
    pub fast: Vec<Past>,
}

#[cfg(test)]
impl Memory {
    pub fn size(&self) -> usize {
        let layers = self.slow.iter().chain(&self.fast);
        self.look.len() + self.up.len() + layers.flat_map(|p| p.keys.iter().chain(&p.values)).map(Vec::len).sum::<usize>()
    }
}

pub(super) const LEAK: f32 = 0.01;

impl Encoder {
    pub fn load(encoder: &File, extra: &File, reach: Reach, mels: usize) -> Result<Self, String> {
        let (vocabulary, width) = match extra.shape("input_embedding.weight")?[..] {
            [n, w] if n > 0 && w > 0 => (n, w),
            ref other => return Err(format!("flow_extra.gguf: the token table is {other:?}")),
        };
        let heads = match encoder.shape("encoders.0.self_attn.pos_bias_u")?[..] {
            [h, d] if h > 0 && h.checked_mul(d) == Some(width) => h,
            ref other => return Err(format!("encoder.gguf: the heads are {other:?} for rows of {width}")),
        };
        // (`rows` of a token's: one at the tokens' rate, two at the sound's)
        let stage = |prefix: &str, rows: usize| -> Result<Stage, String> {
            let mut stage = Stage { layers: Vec::new(), prompt: rows * reach.prompt, history: rows * reach.history, most: rows * reach.most };
            let places = places(&stage, width);
            for i in (0..).take_while(|i| encoder.shape(&format!("{prefix}.{i}.norm_mha.weight")).is_ok()) {
                stage.layers.push(Layer::load(encoder, &format!("{prefix}.{i}"), width, heads, &places)?);
            }
            if stage.layers.is_empty() {
                return Err(format!("encoder.gguf: no layers {prefix}"));
            }
            Ok(stage)
        };
        let this = Self {
            tokens: extra.values("input_embedding.weight", &[vocabulary, width])?,
            vocabulary,
            width,
            heads,
            embed: encoder.linear("embed.out.0", width, width)?,
            embed_norm: encoder.norm("embed.out.1", width, 1e-5)?,
            look1: encoder.conv("pre_lookahead_layer.conv1", width, width)?,
            look2: encoder.conv("pre_lookahead_layer.conv2", width, width)?,
            slow: stage("encoders", 1)?,
            up: encoder.conv("up_layer.conv", width, width)?,
            up_embed: encoder.linear("up_embed.out.0", width, width)?,
            up_norm: encoder.norm("up_embed.out.1", width, 1e-5)?,
            fast: stage("up_encoders", ROWS)?,
            last_norm: encoder.norm("after_norm", width, 1e-5)?,
            to_mels: extra.linear("encoder_proj", mels, width)?,
        };
        if this.look1.k != LOOKAHEAD + 1 {
            return Err(format!("the encoder looks {} tokens ahead, not {LOOKAHEAD}", this.look1.k - 1));
        }
        Ok(this)
    }

    /// A turn's memory before anything is heard.
    pub fn deaf(&self) -> Memory {
        let none = |stage: &Stage| {
            let none = || vec![Vec::new(); self.heads];
            stage.layers.iter().map(|_| Past { keys: none(), values: none() }).collect()
        };
        let rows = |conv: &Conv| vec![0.0; (conv.k - 1) * self.width];
        Memory { look: rows(&self.look2), up: rows(&self.up), slow: none(&self.slow), fast: none(&self.fast) }
    }

    /// The tokens of the recording `prompt` (the published voice's) has.
    pub fn published_tokens(prompt: &File) -> Result<usize, String> {
        match prompt.shape("prompt_cache.conformer_att_cache")?[..] {
            [_, _, f, _] if f > 0 && f % ROWS == 0 && f <= 1 << 14 => Ok(f / ROWS),
            ref other => Err(format!("prompt_cache.gguf: the encoder's cache is {other:?}")),
        }
    }

    /// A turn's memory as hearing the published voice left it.
    pub fn published(&self, prompt: &File) -> Result<Memory, String> {
        let (width, heads, frames) = (self.width, self.heads, self.fast.prompt);
        let slow = self.slow.layers.len();
        let layers = slow + self.fast.layers.len();
        let (look, up) = (self.look2.k - 1, self.up.k - 1);
        let rows = prompt.values("prompt_cache.conformer_cnn_cache", &[1, look + up, width])?;
        let cache = prompt.values("prompt_cache.conformer_att_cache", &[layers, heads, frames, 2 * width / heads])?;
        let head = width / heads;
        let past = |layer: usize, rows: usize| {
            // (a layer at the tokens' rate has half the rows: the cache's second half repeats them)
            let part = |at: usize| {
                (0..heads)
                    .map(|h| {
                        let start = (layer * heads + h) * frames * 2 * head;
                        cache[start..start + rows * 2 * head].chunks_exact(2 * head).flat_map(|r| &r[at..at + head]).copied().collect()
                    })
                    .collect()
            };
            Past { keys: part(0), values: part(head) }
        };
        Ok(Memory {
            look: rows[..look * width].to_vec(),
            up: rows[look * width..].to_vec(),
            slow: (0..slow).map(|l| past(l, frames / ROWS)).collect(),
            fast: (slow..layers).map(|l| past(l, frames)).collect(),
        })
    }

    /// The rows (`[2 rows a token, mels]`) `tokens` lead the flow by: of all but the last three, which stay the next
    /// chunk's, or of all where the turn ends here (`last`).
    pub fn run(&self, tokens: &[u32], last: bool, memory: &mut Memory) -> Vec<f32> {
        let w = self.width;
        let mut x: Vec<f32> = tokens.iter().flat_map(|&t| &self.tokens[t as usize * w..(t as usize + 1) * w]).copied().collect();
        x = self.embedded(&self.embed, &self.embed_norm, &x);
        if last {
            x.resize(x.len() + LOOKAHEAD * w, 0.0);
        }
        // the look-ahead: each row gains what the three after it say
        let mut ahead = self.look1.run(&x, 1, 1, 0, 0);
        map(&mut ahead, |v| if v > 0.0 { v } else { LEAK * v });
        let looked = self.look2.run(&joined(&mut memory.look, &ahead), 1, 1, 0, 0);
        x.truncate(looked.len());
        super::layers::add(&mut x, &looked);
        x = self.slow.run(x, w, self.heads, &mut memory.slow);
        // twice the rows, smoothed
        let twice: Vec<f32> = x.chunks_exact(w).flat_map(|row| [row, row]).flatten().copied().collect();
        x = self.up.run(&joined(&mut memory.up, &twice), 1, 1, 0, 0);
        x = self.embedded(&self.up_embed, &self.up_norm, &x);
        x = self.fast.run(x, w, self.heads, &mut memory.fast);
        self.last_norm.run(&mut x);
        self.to_mels.run(&x)
    }

    fn embedded(&self, linear: &Linear, norm: &Norm, x: &[f32]) -> Vec<f32> {
        let mut y = linear.run(x);
        norm.run(&mut y);
        let scale = (self.width as f32).sqrt();
        map(&mut y, |v| v * scale);
        y
    }
}

/// `kept` and the new rows behind it; `kept` moves on to the newest of them.
pub(super) fn joined(kept: &mut Vec<f32>, new: &[f32]) -> Vec<f32> {
    let mut all = std::mem::take(kept);
    let len = all.len();
    all.extend_from_slice(new);
    *kept = all[all.len() - len..].to_vec();
    all
}

/// Each distance's position row (`[distances, width]`), [`Stage::farthest`] first.
fn places(stage: &Stage, width: usize) -> Vec<f32> {
    let mut rows = vec![0.0f32; stage.distances() * width];
    for (i, row) in rows.chunks_exact_mut(width).enumerate() {
        let distance = stage.farthest() as f64 - i as f64;
        for (k, pair) in row.chunks_exact_mut(2).enumerate() {
            let angle = distance * (-(10_000f64.ln()) * (2 * k) as f64 / width as f64).exp();
            pair[0] = angle.sin() as f32;
            pair[1] = angle.cos() as f32;
        }
    }
    rows
}

impl Layer {
    fn load(file: &File, prefix: &str, width: usize, heads: usize, places: &[f32]) -> Result<Self, String> {
        let head = width / heads;
        let rows = file.matrix(&format!("{prefix}.self_attn.linear_pos"), width, width)?.run(places);
        let distances = rows.len() / width;
        let mut by_head = vec![0.0f32; rows.len()];
        for (at, row) in rows.chunks_exact(width).enumerate() {
            for (h, part) in row.chunks_exact(head).enumerate() {
                by_head[(h * distances + at) * head..][..head].copy_from_slice(part);
            }
        }
        let inner = match file.shape(&format!("{prefix}.feed_forward.w_1.weight"))?[..] {
            [n, _] if n > 0 => n,
            ref other => return Err(format!("encoder.gguf: {prefix}'s feed-forward is {other:?}")),
        };
        Ok(Self {
            q: file.linear(&format!("{prefix}.self_attn.linear_q"), width, width)?,
            k: file.linear(&format!("{prefix}.self_attn.linear_k"), width, width)?,
            v: file.linear(&format!("{prefix}.self_attn.linear_v"), width, width)?,
            out: file.linear(&format!("{prefix}.self_attn.linear_out"), width, width)?,
            by_key: file.values(&format!("{prefix}.self_attn.pos_bias_u"), &[heads, head])?,
            by_place: file.values(&format!("{prefix}.self_attn.pos_bias_v"), &[heads, head])?,
            places: by_head,
            norm_attention: file.norm(&format!("{prefix}.norm_mha"), width, 1e-12)?,
            norm_forward: file.norm(&format!("{prefix}.norm_ff"), width, 1e-12)?,
            up: file.linear(&format!("{prefix}.feed_forward.w_1"), inner, width)?,
            down: file.linear(&format!("{prefix}.feed_forward.w_2"), width, inner)?,
        })
    }

    /// `x`'s rows attending to all of `past` and to each other, whichever comes first: a chunk is heard whole.
    fn attention(&self, x: &[f32], width: usize, heads: usize, farthest: usize, past: &mut Past) -> Vec<f32> {
        let (head, rows) = (width / heads, x.len() / width);
        let (q, k, v) = (self.q.run(x), self.k.run(x), self.v.run(x));
        for (new, to) in [(&k, &mut past.keys), (&v, &mut past.values)] {
            for (h, to) in to.iter_mut().enumerate() {
                new.chunks_exact(width).for_each(|row| to.extend_from_slice(&row[h * head..(h + 1) * head]));
            }
        }
        let total = past.keys.first().map_or(0, |k| k.len() / head);
        let distances = self.places.len() / width;
        let scale = 1.0 / (head as f32).sqrt();
        let mut y = vec![0.0f32; x.len()];
        y.par_chunks_mut(head).enumerate().for_each(|(at, y)| {
            let (i, h) = (at / heads, at % heads);
            let query = &q[at * head..(at + 1) * head];
            let with = |bias: &[f32]| -> Vec<f32> { query.iter().zip(&bias[h * head..]).map(|(q, b)| q + b).collect() };
            let (mut scores, mut place) = (vec![0.0f32; total], vec![0.0f32; total]);
            dot_rows_fast(&past.keys[h], &with(&self.by_key), total, head, &mut scores);
            // key `j` is `total - rows + i - j` back from query `i`
            let first = (h * distances + farthest - (total - rows + i)) * head;
            dot_rows_fast(&self.places[first..first + total * head], &with(&self.by_place), total, head, &mut place);
            scores.iter_mut().zip(&place).for_each(|(s, p)| *s = (*s + p) * scale);
            softmax(&mut scores);
            for (value, &weight) in past.values[h].chunks_exact(head).zip(&scores) {
                axpy_fast(y, value, weight);
            }
        });
        self.out.run(&y)
    }
}

impl Stage {
    fn run(&self, mut x: Vec<f32>, width: usize, heads: usize, memory: &mut [Past]) -> Vec<f32> {
        let head = width / heads;
        for (layer, past) in self.layers.iter().zip(memory) {
            let mut h = x.clone();
            layer.norm_attention.run(&mut h);
            super::layers::add(&mut x, &layer.attention(&h, width, heads, self.farthest(), past));
            h.copy_from_slice(&x);
            layer.norm_forward.run(&mut h);
            let mut h = layer.up.run(&h);
            map(&mut h, silu);
            super::layers::add(&mut x, &layer.down.run(&h));
            // the prompt and the newest rows stay
            for rows in past.keys.iter_mut().chain(&mut past.values) {
                let over = (rows.len() / head).saturating_sub(self.prompt + self.history);
                rows.drain(self.prompt * head..(self.prompt + over) * head);
            }
        }
        x
    }
}
