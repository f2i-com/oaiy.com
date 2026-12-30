//! The voice's networks on the backend's device ([`ggml_rs::chain`]), as the host's modules compute them, a chunk in two
//! runs: the tokens to the mel spectrogram (the encoder, then every step of the flow), and, once the host has made the
//! source from the pitch in it, the vocoder's network to the rows its sound is made of.
//!
//! The flow's two passes go through as one: its rows lie guided, free, guided, free, so that a pair is one row of twice
//! the heads for the attention, and a causal convolution over time is one over every second row. All convolutions but the
//! vocoder's are matrices over windows of rows, which a device has its fastest kernels for.
//!
//! A turn's memory, the default voice's keys and values at the front of each layer's, stays on the device, and goes back
//! to the voice for the next turn when the turn is dropped: turns come and go without new vectors.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use ggml_rs::chain::{ChainRecorder, DeviceChain, DeviceVec, RowNorm};
use ggml_rs::Backend;

use crate::llm::chain::mmproj::vector;

use super::encoder::{self, Encoder};
use super::flow::{self, Flow, GUIDANCE, PASSES};
use super::layers::{Conv, Linear, Norm};
use super::vocoder::{self, Vocoder, Window};
use super::{CHUNK, HISTORY, LOOKAHEAD, ROWS};

/// The most spectrogram rows a chunk has, and the most rows a layer has with both passes and what it leans on.
const MOST: usize = ROWS * (CHUNK + LOOKAHEAD);
const MOST_ROWS: usize = PASSES * MOST + 8;
/// The rows of a full chunk, which most are.
const FULL: usize = ROWS * CHUNK;
/// Turns' memories kept for turns to come (some 300 MB each): turns are spoken one after another.
const SPARE: usize = 1;

/// `y = W x + b` for rows of `k`, `W` as f16.
struct Matrix {
    w: DeviceVec,
    b: DeviceVec,
    n: usize,
    k: usize,
}

/// A convolution as a matrix over windows of rows: `taps` rows, `spread` apart.
struct Windowed {
    m: Matrix,
    taps: usize,
    spread: usize,
    /// Each window's rows, one window after another.
    index: DeviceVec,
}

struct EncoderLayer {
    norm_attention: DeviceVec,
    qkv: Matrix,
    biases: DeviceVec,
    places: DeviceVec,
    out: Matrix,
    norm_forward: DeviceVec,
    up: Matrix,
    down: Matrix,
}

struct EncoderStage {
    layers: Vec<EncoderLayer>,
    prompt: usize,
    history: usize,
    farthest: usize,
}

struct DeviceEncoder {
    /// The tokens' rows, on the host: a chunk's few go up with it.
    tokens: Vec<f32>,
    width: usize,
    heads: usize,
    embed: Matrix,
    embed_norm: DeviceVec,
    look1: Windowed,
    look2: Windowed,
    slow: EncoderStage,
    /// Each row twice.
    twice: DeviceVec,
    up: Windowed,
    up_embed: Matrix,
    up_norm: DeviceVec,
    fast: EncoderStage,
    last_norm: DeviceVec,
    to_mels: Matrix,
    leak: f32,
    /// The epsilons of the norms outside the layers, and of those inside.
    eps: f32,
    layer_eps: f32,
}

struct Block {
    qkv: Matrix,
    q_norm: DeviceVec,
    k_norm: DeviceVec,
    out: Matrix,
    conv1: Windowed,
    conv_norm: DeviceVec,
    conv2: Windowed,
    up: Matrix,
    down: Matrix,
    mods: DeviceVec,
    /// The norms' epsilons: a head's, and the convolutions'.
    head_eps: f32,
    conv_eps: f32,
}

struct DeviceFlow {
    mels: usize,
    width: usize,
    heads: usize,
    prompt: usize,
    steps: usize,
    enter: Matrix,
    blocks: Vec<Block>,
    last_mods: DeviceVec,
    leave: Matrix,
    speaker: DeviceVec,
    /// What a step adds to the rows of each pass's answer (`[steps, 2, mels]`, a pass's all one number).
    ahead: DeviceVec,
}

struct Kernel {
    w: DeviceVec,
    b: DeviceVec,
    cout: usize,
    cin: usize,
    k: usize,
}

struct Part {
    alpha1: DeviceVec,
    conv1: Kernel,
    spread: usize,
    alpha2: DeviceVec,
    conv2: Kernel,
}

struct Scale {
    rate: usize,
    stride: usize,
    /// Each row `rate` times.
    repeat: DeviceVec,
    up: Kernel,
    down: Kernel,
    source: Vec<Part>,
    branches: Vec<Vec<Part>>,
    /// The source's spectrum, from where this scale begins.
    heard: DeviceVec,
}

struct DeviceVocoder {
    mels: usize,
    enter: Windowed,
    leak: f32,
    scales: Vec<Scale>,
    leave: Kernel,
    mel: DeviceVec,
    x: DeviceVec,
    /// Vectors of the widest scale's size.
    work: [DeviceVec; 7],
}

/// Vectors every chunk is computed through. Whoever holds them has the device's part of the voice to itself.
struct Room {
    tokens: DeviceVec,
    x: DeviceVec,
    a: DeviceVec,
    b: DeviceVec,
    n: DeviceVec,
    y: DeviceVec,
    joined: DeviceVec,
    windows: DeviceVec,
    qkv: DeviceVec,
    wide1: DeviceVec,
    wide2: DeviceVec,
    attended: DeviceVec,
    kept: DeviceVec,
    zeros: DeviceVec,
    ones: DeviceVec,
    lead: DeviceVec,
    into: DeviceVec,
    mel: DeviceVec,
    v: DeviceVec,
    guided: DeviceVec,
    free: DeviceVec,
}

pub(super) struct Device {
    backend: Arc<dyn Backend>,
    encoder: DeviceEncoder,
    flow: DeviceFlow,
    vocoder: DeviceVocoder,
    /// The rows the convolutions go on from as the default voice left them.
    start: Vec<f32>,
    /// The first memory's keys and values: the default voice's rows of any other's are copied from it, none of them ever
    /// being written again.
    first: (Vec<DeviceVec>, Vec<DeviceVec>),
    spare: Arc<Mutex<Vec<State>>>,
    room: Mutex<Room>,
}

/// A turn's memory.
struct State {
    /// The encoder's layers' keys and values (`[rows, 2 width]`), and those of each step's blocks (`[rows, 2 passes x
    /// width]`).
    heard: Vec<DeviceVec>,
    kept: Vec<DeviceVec>,
    /// The rows each convolution goes on from: the encoder's two, then each step's blocks' two.
    rows: DeviceVec,
    slow: usize,
    fast: usize,
    history: History,
}

/// A turn's memory while the turn lasts: none before its first chunk, so that a turn asked for before the one it
/// interrupts is dropped has that one's.
pub(super) struct Memory {
    state: Option<State>,
    spare: Arc<Mutex<Vec<State>>>,
}

impl Drop for Memory {
    fn drop(&mut self) {
        let mut spare = locked(&self.spare);
        if let Some(state) = self.state.take().filter(|_| spare.len() < SPARE) {
            spare.push(state);
        }
    }
}

/// Which of the rows behind the default voice's a turn holds, as runs of them, the newest chunk's first: what
/// [`flow::Past`] holds in that order. The attention knows no places, so on the device they lie wherever there was room.
#[derive(Clone, Default)]
struct History {
    /// (first row, rows)
    runs: Vec<(usize, usize)>,
}

/// Where a chunk's rows go: first the runs `moves` (from, to, rows) out of the way, by a copy aside; then the chunk's at
/// `at`; and the attention is over the first `len`.
struct Placed {
    moves: Vec<(usize, usize, usize)>,
    at: usize,
    len: usize,
}

impl History {
    fn place(&mut self, rows: usize) -> Placed {
        let held: usize = self.runs.iter().map(|r| r.1).sum();
        let len = held + rows;
        let mut lie = self.runs.clone();
        lie.sort_unstable();
        // a chunk as large as the gap the rows let go left (every full chunk, once the history is) goes there
        let gap = lie.iter().scan(0, |end, &(from, rows)| {
            let gap = (*end, from - *end);
            *end = from + rows;
            Some(gap)
        });
        let end = lie.last().map_or(0, |r| r.0 + r.1);
        let gaps: Vec<_> = gap.chain([(end, len.saturating_sub(end))]).filter(|g| g.1 > 0).collect();
        let (moves, at) = match gaps[..] {
            [(at, free)] if free == rows => (Vec::new(), at),
            _ => {
                let mut to = 0;
                let aside = |run: &mut (usize, usize)| {
                    let moved = (run.0, to, run.1);
                    run.0 = to;
                    to += run.1;
                    moved
                };
                (self.runs.iter_mut().map(aside).collect(), held)
            }
        };
        self.runs.insert(0, (at, rows));
        let mut left = HISTORY;
        for run in &mut self.runs {
            run.1 = run.1.min(left);
            left -= run.1;
        }
        self.runs.retain(|r| r.1 > 0);
        Placed { moves, at, len }
    }
}

/// The rows the flow runs for a chunk of `rows`: a small chunk's as many as a full one's, what is behind its own seen by
/// none of them. All but its attention is then a full chunk's work again, which the device has at hand; thousands of
/// steps of a size it has not seen take the host longer to write down than the device to run.
fn run_as(rows: usize) -> usize {
    rows.max(FULL)
}

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // (a turn's memory is made anew from the voice's start, and the room holds nothing between chunks)
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Matrix {
    /// `parts`, which read the same rows, as one.
    fn of(chain: &dyn DeviceChain, parts: &[&Linear]) -> Option<Self> {
        let together = |values: fn(&Linear) -> &Vec<f32>| parts.iter().flat_map(|&l| values(l)).copied().collect::<Vec<f32>>();
        Self::new(chain, &together(|l| &l.w), &together(|l| &l.b), parts.first()?.k)
    }

    /// None of rows of an odd length, which the device's f16 matmuls do not take (two values a word), or of a matrix
    /// with no bias.
    fn new(chain: &dyn DeviceChain, w: &[f32], b: &[f32], k: usize) -> Option<Self> {
        if !k.is_multiple_of(2) || w.len() != b.len() * k {
            return None;
        }
        Some(Self { w: chain.vec_f16_rounded(w)?, b: vector(chain, b), n: b.len(), k })
    }

    /// (A device may take `x` as f16 too: the largest value into any of these is some 1,500, of the 65,504 there are.)
    fn run(&self, r: &mut dyn ChainRecorder, x: &DeviceVec, y: &DeviceVec, rows: usize) {
        r.matmul_f16_rows(&self.w, self.n, self.k, x, y, rows);
        r.add_bias_rows(y, &self.b, rows, self.n);
    }
}

impl Windowed {
    /// `conv`, its taps `spread` rows apart, for at most `rows` windows.
    fn of(chain: &dyn DeviceChain, conv: &Conv, spread: usize, rows: usize) -> Option<Self> {
        let index: Vec<f32> = (0..rows).flat_map(|r| (0..conv.k).map(move |t| f32::from_bits((r + t * spread) as u32))).collect();
        let m = Matrix::new(chain, &conv.w, &conv.b, conv.k * conv.cin)?;
        Some(Self { m, taps: conv.k, spread, index: vector(chain, &index) })
    }

    /// Rows a window has before its last.
    fn before(&self) -> usize {
        (self.taps - 1) * self.spread
    }

    /// The windows that lie in `x`'s `rows` + [`Self::before`] rows.
    fn run(&self, r: &mut dyn ChainRecorder, x: &DeviceVec, windows: &DeviceVec, y: &DeviceVec, rows: usize) {
        r.gather_rows(x, &self.index, windows, rows * self.taps, self.m.k / self.taps, 0, rows + self.before());
        self.m.run(r, windows, y, rows);
    }

    /// `x`'s rows behind the last of the chunk before (`kept`, from value `at`), which then are the last of `x`'s first
    /// `new`.
    #[allow(clippy::too_many_arguments)]
    fn go_on(&self, r: &mut dyn ChainRecorder, x: &DeviceVec, (kept, at): (&DeviceVec, usize), room: &Room, y: &DeviceVec, rows: usize, new: usize) {
        let w = self.m.k / self.taps;
        let before = self.before() * w;
        r.copy(kept, at, &room.joined, 0, before);
        r.copy(x, 0, &room.joined, before, rows * w);
        r.copy(&room.joined, new * w, kept, at, before);
        self.run(r, &room.joined, &room.windows, y, rows);
    }
}

/// A layer norm's weight less one, then its bias: a modulated norm's scale and shift.
fn norm(chain: &dyn DeviceChain, norm: &Norm) -> DeviceVec {
    vector(chain, &norm.w.iter().map(|w| w - 1.0).chain(norm.b.iter().copied()).collect::<Vec<f32>>())
}

/// `x`'s rows normed with [`norm`]'s weights.
fn normed(r: &mut dyn ChainRecorder, x: &DeviceVec, out: &DeviceVec, rows: usize, n: usize, weights: &DeviceVec, eps: f32) {
    r.norm_mod_rows(x, out, rows, n, weights, 0, Some(n), RowNorm::Layer, eps);
}

/// `x += y` for `rows` rows of `n`, `ones` as many ones.
fn added(r: &mut dyn ChainRecorder, x: &DeviceVec, y: &DeviceVec, rows: usize, n: usize, ones: &DeviceVec) {
    r.add_gated_rows(x, y, rows, n, ones, 0, false);
}

impl EncoderStage {
    fn of(chain: &dyn DeviceChain, stage: &encoder::Stage) -> Option<Self> {
        let layers = stage
            .layers
            .iter()
            .map(|l| {
                Some(EncoderLayer {
                    norm_attention: norm(chain, &l.norm_attention),
                    qkv: Matrix::of(chain, &[&l.q, &l.k, &l.v])?,
                    biases: vector(chain, &[&l.by_key[..], &l.by_place[..]].concat()),
                    places: vector(chain, &l.places),
                    out: Matrix::of(chain, &[&l.out])?,
                    norm_forward: norm(chain, &l.norm_forward),
                    up: Matrix::of(chain, &[&l.up])?,
                    down: Matrix::of(chain, &[&l.down])?,
                })
            })
            .collect::<Option<_>>()?;
        Some(Self { layers, prompt: stage.prompt, history: stage.history, farthest: stage.farthest() })
    }

    /// The stage over `room.x`'s rows, `held` of the turn's before them.
    #[allow(clippy::too_many_arguments)]
    fn run(&self, r: &mut dyn ChainRecorder, room: &Room, rows: usize, w: usize, heads: usize, eps: f32, past: &[DeviceVec], held: &mut usize) {
        let head = w / heads;
        let (at, len) = (self.prompt + *held, self.prompt + *held + rows);
        let over = (*held + rows).saturating_sub(self.history);
        for (layer, past) in self.layers.iter().zip(past) {
            normed(r, &room.x, &room.n, rows, w, &layer.norm_attention, eps);
            layer.qkv.run(r, &room.n, &room.qkv, rows);
            for part in [1, 2] {
                r.copy_cols(&room.qkv, &room.a, rows, w, 3 * w, part * w);
                r.store_rows(&room.a, past, rows, w, at, 2 * w, (part - 1) * w);
            }
            r.copy_cols(&room.qkv, &room.a, rows, w, 3 * w, 0);
            r.attention_relative_rows(&room.a, past, &layer.places, &layer.biases, &room.attended, rows, heads, head, len, self.farthest, 1.0 / (head as f32).sqrt());
            layer.out.run(r, &room.attended, &room.y, rows);
            added(r, &room.x, &room.y, rows, w, &room.ones);
            normed(r, &room.x, &room.n, rows, w, &layer.norm_forward, eps);
            layer.up.run(r, &room.n, &room.wide1, rows);
            r.silu_mul(&room.wide1, &room.ones, &room.wide2, rows * layer.up.n);
            layer.down.run(r, &room.wide2, &room.y, rows);
            added(r, &room.x, &room.y, rows, w, &room.ones);
            if over > 0 {
                // the newest rows back to the prompt's end, their order being the distances between them
                r.copy(past, (self.prompt + over) * 2 * w, &room.kept, 0, self.history * 2 * w);
                r.copy(&room.kept, 0, past, self.prompt * 2 * w, self.history * 2 * w);
            }
        }
        *held += rows - over;
    }
}

impl DeviceEncoder {
    fn of(chain: &dyn DeviceChain, e: &Encoder) -> Option<Self> {
        Some(Self {
            tokens: e.tokens.clone(),
            width: e.width,
            heads: e.heads,
            embed: Matrix::of(chain, &[&e.embed])?,
            embed_norm: norm(chain, &e.embed_norm),
            look1: Windowed::of(chain, &e.look1, 1, MOST)?,
            look2: Windowed::of(chain, &e.look2, 1, MOST)?,
            slow: EncoderStage::of(chain, &e.slow)?,
            twice: vector(chain, &(0..MOST).map(|r| f32::from_bits((r / ROWS) as u32)).collect::<Vec<f32>>()),
            up: Windowed::of(chain, &e.up, 1, MOST)?,
            up_embed: Matrix::of(chain, &[&e.up_embed])?,
            up_norm: norm(chain, &e.up_norm),
            fast: EncoderStage::of(chain, &e.fast)?,
            last_norm: norm(chain, &e.last_norm),
            to_mels: Matrix::of(chain, &[&e.to_mels])?,
            leak: encoder::LEAK,
            eps: e.embed_norm.eps,
            layer_eps: e.slow.layers.first()?.norm_attention.eps,
        })
    }

    /// Values the convolutions go on from.
    fn kept(&self) -> usize {
        (self.look2.before() + self.up.before()) * self.width
    }

    /// [`Encoder::run`] of the `count` tokens whose rows are `room.tokens`, into `room.lead`.
    fn run(&self, r: &mut dyn ChainRecorder, room: &Room, state: &mut State, count: usize, last: bool) {
        let w = self.width;
        self.embedded(r, &self.embed, &self.embed_norm, &room.tokens, room, count);
        if last {
            r.copy(&room.zeros, 0, &room.x, count * w, LOOKAHEAD * w);
        }
        let rows = if last { count } else { count - LOOKAHEAD };
        self.look1.run(r, &room.x, &room.windows, &room.a, rows);
        r.leaky_relu(&room.a, &room.a, rows * w, self.leak);
        self.look2.go_on(r, &room.a, (&state.rows, 0), room, &room.y, rows, rows);
        added(r, &room.x, &room.y, rows, w, &room.ones);
        let (slow, fast) = state.heard.split_at(self.slow.layers.len());
        self.slow.run(r, room, rows, w, self.heads, self.layer_eps, slow, &mut state.slow);
        let rows = ROWS * rows;
        r.gather_rows(&room.x, &self.twice, &room.b, rows, w, 0, rows / ROWS);
        self.up.go_on(r, &room.b, (&state.rows, self.look2.before() * w), room, &room.a, rows, rows);
        // (`embedded` computes through `room.a`: its input is out of the way)
        r.copy(&room.a, 0, &room.b, 0, rows * w);
        self.embedded(r, &self.up_embed, &self.up_norm, &room.b, room, rows);
        self.fast.run(r, room, rows, w, self.heads, self.layer_eps, fast, &mut state.fast);
        normed(r, &room.x, &room.n, rows, w, &self.last_norm, self.eps);
        self.to_mels.run(r, &room.n, &room.lead, rows);
    }

    /// `x`'s rows through a layer, its norm and the width's root, into `room.x`.
    fn embedded(&self, r: &mut dyn ChainRecorder, linear: &Matrix, weights: &DeviceVec, x: &DeviceVec, room: &Room, rows: usize) {
        linear.run(r, x, &room.a, rows);
        normed(r, &room.a, &room.x, rows, self.width, weights, self.eps);
        r.scale_in_place(&room.x, rows * self.width, (self.width as f32).sqrt());
    }
}

impl DeviceFlow {
    fn of(chain: &dyn DeviceChain, f: &Flow) -> Option<Self> {
        let blocks = f
            .blocks
            .iter()
            .map(|b| {
                Some(Block {
                    qkv: Matrix::of(chain, &[&b.q, &b.k, &b.v])?,
                    q_norm: norm(chain, &b.q_norm),
                    k_norm: norm(chain, &b.k_norm),
                    out: Matrix::of(chain, &[&b.out])?,
                    conv1: Windowed::of(chain, &b.conv1, PASSES, PASSES * MOST)?,
                    conv_norm: norm(chain, &b.conv_norm),
                    conv2: Windowed::of(chain, &b.conv2, PASSES, PASSES * MOST)?,
                    up: Matrix::of(chain, &[&b.up])?,
                    down: Matrix::of(chain, &[&b.down])?,
                    mods: vector(chain, &b.mods),
                    head_eps: b.q_norm.eps,
                    conv_eps: b.conv_norm.eps,
                })
            })
            .collect::<Option<_>>()?;
        let ahead: Vec<f32> = (0..f.steps())
            .flat_map(|s| [1.0 + GUIDANCE, -GUIDANCE].map(|share| share * (f.times[s + 1] - f.times[s])))
            .flat_map(|v| std::iter::repeat_n(v, f.mels))
            .collect();
        Some(Self {
            mels: f.mels,
            width: f.width,
            heads: f.heads,
            prompt: f.prompt.rows,
            steps: f.steps(),
            enter: Matrix::of(chain, &[&f.enter])?,
            blocks,
            last_mods: vector(chain, &f.last_mods),
            leave: Matrix::of(chain, &[&f.leave])?,
            speaker: vector(chain, &f.speaker),
            ahead: vector(chain, &ahead),
        })
    }

    /// The keys' and values' values a row has.
    fn kv(&self) -> usize {
        2 * PASSES * self.width
    }

    /// [`Flow::run`] of the noise in `room.mel` led by `room.lead`; the spectrogram is where the noise was.
    fn run(&self, r: &mut dyn ChainRecorder, room: &Room, state: &mut State, rows: usize, rows_at: usize) {
        let m = self.mels;
        let pair = PASSES * 4 * m;
        // (what the free pass is told is what these rows were made with: nothing)
        r.store_rows(&room.lead, &room.into, rows, m, 0, pair, m);
        r.broadcast_rows(&self.speaker, &room.into, rows, m, pair, 2 * m);
        let placed = state.history.place(rows);
        let run = run_as(rows);
        for step in 0..self.steps {
            self.step(r, room, state, &placed, step, rows, rows_at);
            for (pass, part) in [&room.guided, &room.free].into_iter().enumerate() {
                r.copy_cols(&room.v, part, run, m, PASSES * m, pass * m);
                r.add_gated_rows(&room.mel, part, run, m, &self.ahead, (step * PASSES + pass) * m, false);
            }
        }
    }

    /// [`Flow::step`]: `room.mel`'s rows to `room.v`, a row's two passes side by side.
    #[allow(clippy::too_many_arguments)]
    fn step(&self, r: &mut dyn ChainRecorder, room: &Room, state: &State, placed: &Placed, step: usize, rows: usize, rows_at: usize) {
        let (w, m, run) = (self.width, self.mels, run_as(rows));
        let both = PASSES * run;
        for pass in 0..PASSES {
            r.store_rows(&room.mel, &room.into, run, m, 0, PASSES * 4 * m, pass * 4 * m);
        }
        self.enter.run(r, &room.into, &room.x, both);
        for (b, block) in self.blocks.iter().enumerate() {
            let slot = step * self.blocks.len() + b;
            let at = |i: usize| (step * 9 + i) * w;
            let modulated = |r: &mut dyn ChainRecorder, shift: usize| {
                r.norm_mod_rows(&room.x, &room.n, both, w, &block.mods, at(shift + 1), Some(at(shift)), RowNorm::Layer, flow::EPS);
            };
            modulated(r, 0);
            self.attention(r, room, block, &state.kept[slot], placed, rows);
            r.add_gated_rows(&room.x, &room.y, both, w, &block.mods, at(2), false);
            modulated(r, 6);
            let kept = rows_at + slot * 2 * block.conv1.before() * w;
            block.conv1.go_on(r, &room.n, (&state.rows, kept), room, &room.a, both, PASSES * rows);
            normed(r, &room.a, &room.n, both, w, &block.conv_norm, block.conv_eps);
            r.mish_in_place(&room.n, both * w);
            block.conv2.go_on(r, &room.n, (&state.rows, kept + block.conv1.before() * w), room, &room.y, both, PASSES * rows);
            r.add_gated_rows(&room.x, &room.y, both, w, &block.mods, at(8), false);
            modulated(r, 3);
            block.up.run(r, &room.n, &room.wide1, both);
            r.gelu(&room.wide1, &room.wide2, both * block.up.n);
            block.down.run(r, &room.wide2, &room.y, both);
            r.add_gated_rows(&room.x, &room.y, both, w, &block.mods, at(5), false);
        }
        r.norm_mod_rows(&room.x, &room.n, both, w, &self.last_mods, (step * 2 + 1) * w, Some(step * 2 * w), RowNorm::Layer, flow::EPS);
        self.leave.run(r, &room.n, &room.v, both);
    }

    /// `room.n`'s rows' attention into `room.y`: `rows` queries of both passes' heads.
    fn attention(&self, r: &mut dyn ChainRecorder, room: &Room, block: &Block, past: &DeviceVec, placed: &Placed, rows: usize) {
        let (w, both, kv, head) = (self.width, PASSES * run_as(rows), self.kv(), self.width / self.heads);
        for &(from, to, rows) in &placed.moves {
            r.copy(past, (self.prompt + from) * kv, &room.kept, to * kv, rows * kv);
        }
        for &(_, to, rows) in &placed.moves {
            r.copy(&room.kept, to * kv, past, (self.prompt + to) * kv, rows * kv);
        }
        block.qkv.run(r, &room.n, &room.qkv, both);
        r.copy_cols(&room.qkv, &room.a, both, w, 3 * w, w);
        normed(r, &room.a, &room.b, both * self.heads, head, &block.k_norm, block.head_eps);
        r.store_rows(&room.b, past, rows, kv / 2, self.prompt + placed.at, kv, 0);
        r.copy_cols(&room.qkv, &room.a, both, w, 3 * w, 2 * w);
        r.store_rows(&room.a, past, rows, kv / 2, self.prompt + placed.at, kv, kv / 2);
        r.copy_cols(&room.qkv, &room.a, both, w, 3 * w, 0);
        normed(r, &room.a, &room.b, both * self.heads, head, &block.q_norm, block.head_eps);
        let heads = PASSES * self.heads;
        r.attention_rows_full(&room.b, past, &room.attended, rows, heads, heads, head, self.prompt + placed.len, 1.0 / (head as f32).sqrt());
        block.out.run(r, &room.attended, &room.y, both);
    }
}

impl Kernel {
    fn of(chain: &dyn DeviceChain, c: &Conv) -> Option<Self> {
        Some(Self { w: chain.conv1d_weights(&c.file_order(), c.cout, c.cin, c.k)?, b: vector(chain, &c.b), cout: c.cout, cin: c.cin, k: c.k })
    }

    /// [`Conv::causal`].
    fn causal(&self, r: &mut dyn ChainRecorder, x: &DeviceVec, y: &DeviceVec, rows: usize, spread: usize) {
        r.conv1d_padded_rows(&self.w, &self.b, self.cout, self.cin, self.k, spread, (self.k - 1) * spread, x, rows, y);
    }
}

fn residual(chain: &dyn DeviceChain, parts: &vocoder::Residual) -> Option<Vec<Part>> {
    let part = |p: &vocoder::Part| {
        Some(Part {
            alpha1: vector(chain, &p.alpha1),
            conv1: Kernel::of(chain, &p.conv1)?,
            spread: p.spread,
            alpha2: vector(chain, &p.alpha2),
            conv2: Kernel::of(chain, &p.conv2)?,
        })
    };
    parts.parts.iter().map(part).collect()
}

impl DeviceVocoder {
    fn of(chain: &dyn DeviceChain, v: &Vocoder) -> Option<Self> {
        let most = v.most_rows();
        let mut rows = most;
        let mut largest = most * v.enter.cout.max(v.enter.k * v.mels);
        let mut scales = Vec::new();
        for s in &v.scales {
            let repeat: Vec<f32> = (0..rows * s.rate).map(|r| f32::from_bits((r / s.rate) as u32)).collect();
            rows *= s.rate;
            // (one row more: the last scale's, which the sound's spectrum has too)
            largest = largest.max((rows + 1) * s.up.cin.max(s.up.cout));
            scales.push(Scale {
                rate: s.rate,
                stride: s.stride,
                repeat: vector(chain, &repeat),
                up: Kernel::of(chain, &s.up)?,
                down: Kernel::of(chain, &s.down)?,
                source: residual(chain, &s.source)?,
                branches: s.branches.iter().map(|b| residual(chain, b)).collect::<Option<_>>()?,
                heard: chain.vec((rows + 1) * s.stride * s.down.cin),
            });
        }
        Some(Self {
            mels: v.mels,
            enter: Windowed::of(chain, &v.enter, 1, most)?,
            leak: v.leak,
            scales,
            leave: Kernel::of(chain, &v.leave)?,
            mel: chain.vec((most + v.enter.k) * v.mels),
            x: chain.vec(largest),
            work: std::array::from_fn(|_| chain.vec(largest)),
        })
    }

    /// `x`'s rows through a residual's three parts, in place, by way of `t` and `u`.
    fn residual(r: &mut dyn ChainRecorder, parts: &[Part], x: &DeviceVec, [t, u]: [&DeviceVec; 2], rows: usize, ones: &DeviceVec) {
        for part in parts {
            let c = part.conv1.cin;
            r.copy(x, 0, t, 0, rows * c);
            r.snake_rows(t, &part.alpha1, rows, c);
            part.conv1.causal(r, t, u, rows, part.spread);
            r.snake_rows(u, &part.alpha2, rows, c);
            part.conv2.causal(r, u, t, rows, 1);
            added(r, x, t, rows, c, ones);
        }
    }

    /// [`Vocoder::network`].
    fn run(&self, chain: &dyn DeviceChain, window: &Window, starts: &vocoder::Starts, room: &Room) -> Vec<f32> {
        let before = self.enter.before();
        let mut mel = window.mel[starts.mel * self.mels..].to_vec();
        if window.last {
            mel.resize(mel.len() + before * self.mels, 0.0);
        }
        chain.upload(&self.mel, &mel);
        let heard: Vec<usize> = self
            .scales
            .iter()
            .zip(&starts.scales)
            .map(|(scale, start)| {
                let part = &window.spectrum[start.source * scale.stride * scale.down.cin..];
                chain.upload(&scale.heard, part);
                part.len() / scale.down.cin
            })
            .collect();
        let mut recording = chain.begin();
        recording.keep_groups(!window.last && window.samples.len() == FULL * vocoder::ROW);
        let r = &mut *recording;
        let mut rows = mel.len() / self.mels - before;
        self.enter.run(r, &self.mel, &self.work[0], &self.x, rows);
        let mut from = starts.mel;
        let [y, h, s, t, u, sum, side] = &self.work;
        for (i, ((scale, start), heard)) in self.scales.iter().zip(&starts.scales).zip(heard).enumerate() {
            let (cin, c) = (scale.up.cin, scale.up.cout);
            r.leaky_relu(&self.x, &self.x, rows * cin, self.leak);
            let all = rows * scale.rate;
            r.gather_rows(&self.x, &scale.repeat, t, all, cin, 0, rows);
            scale.up.causal(r, t, y, all, 1);
            let skip = start.input - from * scale.rate;
            // (the last scale has its second row once more before the others)
            let more = usize::from(i + 1 == self.scales.len());
            let missing = more.saturating_sub(skip);
            if missing > 0 {
                r.copy(y, c, h, 0, c);
            }
            let n = all + more - skip;
            r.copy(y, skip.saturating_sub(more) * c, h, missing * c, (n - missing) * c);
            // the source's part, begun as much earlier as its own convolutions look back
            let made = (heard + scale.stride - 1 - scale.down.k) / scale.stride + 1;
            r.conv1d_strided_rows(&scale.down.w, &scale.down.b, c, scale.down.cin, scale.down.k, scale.stride, 1, scale.stride - 1, &scale.heard, heard, made, s);
            Self::residual(r, &scale.source, s, [t, u], made, &room.ones);
            let lead = start.input - start.source;
            r.copy(s, lead * c, y, 0, (made - lead).min(n) * c);
            added(r, h, y, (made - lead).min(n), c, &room.ones);
            // each branch by itself, the first one's vector their sum
            for (b, branch) in scale.branches.iter().enumerate() {
                let v = if b == 0 { sum } else { side };
                r.copy(h, 0, v, 0, n * c);
                Self::residual(r, branch, v, [t, u], n, &room.ones);
                if b > 0 {
                    added(r, sum, v, n, c, &room.ones);
                }
            }
            r.scale_in_place(sum, n * c, 1.0 / scale.branches.len() as f32);
            let skip = start.output - start.input;
            rows = n - skip;
            r.copy(sum, skip * c, &self.x, 0, rows * c);
            from = start.output;
        }
        let c = self.leave.cout;
        r.leaky_relu(&self.x, &self.x, rows * self.leave.cin, vocoder::LAST_LEAK);
        self.leave.causal(r, &self.x, y, rows, 1);
        r.read_range(y, (window.wanted.start - from) * c, window.wanted.len() * c);
        recording.finish().pop().unwrap_or_default()
    }
}

impl Room {
    fn of(chain: &dyn DeviceChain, e: &Encoder, f: &Flow) -> Self {
        let inner = |up: &mut dyn Iterator<Item = &Linear>| up.map(|l| l.n).max().unwrap_or(0);
        let inner = inner(&mut e.slow.layers.iter().chain(&e.fast.layers).map(|l| &l.up)).max(inner(&mut f.blocks.iter().map(|b| &b.up)));
        let (w, m) = (e.width.max(f.width), f.mels);
        let taps = f.blocks.iter().flat_map(|b| [b.conv1.k, b.conv2.k]).chain([e.look1.k, e.look2.k, e.up.k]).max().unwrap_or(1);
        let heads = PASSES * f.heads;
        let attended = (1..=MOST).map(|rows| chain.attention_rows_full_out_len(rows, heads, f.width / f.heads, f.prompt.rows + HISTORY + MOST)).max().unwrap_or(0);
        let rows = |c: usize| chain.vec(MOST_ROWS * c);
        Self {
            tokens: rows(w),
            x: rows(w),
            a: rows(w),
            b: rows(w),
            n: rows(w),
            y: rows(w),
            joined: rows(w),
            windows: rows(taps * w),
            qkv: rows(3 * w),
            wide1: rows(inner),
            wide2: rows(inner),
            attended: chain.vec(attended.max(MOST_ROWS * w)),
            kept: chain.vec(HISTORY * 2 * PASSES * w),
            zeros: chain.vec(LOOKAHEAD * w),
            ones: vector(chain, &vec![1.0; MOST_ROWS * inner.max(w)]),
            lead: rows(m),
            into: rows(4 * m),
            mel: rows(m),
            v: rows(m),
            guided: rows(m),
            free: rows(m),
        }
    }
}

impl Device {
    /// The networks and a first turn's memory on `backend`'s device: None where it runs no chains, does not hold such
    /// weights, or is known to have too little room.
    pub fn of(backend: Arc<dyn Backend>, e: &Encoder, f: &Flow, start: &(encoder::Memory, flow::Memory), v: &Vocoder, weights: u64) -> Option<Self> {
        let chain = backend.chain()?;
        // (the kernel of the encoder's attention holds a row's weights beside each other)
        if [&e.slow, &e.fast].iter().any(|s| s.prompt + s.history + s.most > 1024) {
            return None;
        }
        let rows = |prompt: usize, history: usize, most: usize| prompt + history + most;
        let heard = [&e.slow, &e.fast].iter().map(|s| s.layers.len() * rows(s.prompt, s.history, s.most) * 2 * e.width).sum::<usize>();
        let kept = f.steps() * f.blocks.len() * rows(f.prompt.rows, HISTORY, MOST) * 2 * PASSES * f.width;
        // (the weights as f16, a turn's memory, and some 96 MB of vectors between)
        if chain.room_known() && !chain.has_room(weights / 2 + 4 * (heard + kept) as u64 + (96 << 20)) {
            return None;
        }
        let (encoder, flow, vocoder) = (DeviceEncoder::of(chain, e)?, DeviceFlow::of(chain, f)?, DeviceVocoder::of(chain, v)?);
        let heard: Vec<DeviceVec> = [(&e.slow, &start.0.slow), (&e.fast, &start.0.fast)]
            .into_iter()
            .flat_map(|(stage, past)| {
                past.iter().map(move |past| {
                    let kv = chain.vec(rows(stage.prompt, stage.history, stage.most) * 2 * e.width);
                    let head = e.width / e.heads;
                    let row = |r: usize| past.keys.iter().chain(&past.values).flat_map(move |lane| &lane[r * head..(r + 1) * head]).copied();
                    chain.upload(&kv, &(0..stage.prompt).flat_map(row).collect::<Vec<f32>>());
                    kv
                })
            })
            .collect();
        let kept: Vec<DeviceVec> = (0..f.steps() * f.blocks.len())
            .map(|slot| {
                let (old, head, lanes) = (f.prompt.rows, f.width / f.heads, PASSES * f.heads);
                let kv = chain.vec(rows(old, HISTORY, MOST) * 2 * PASSES * f.width);
                let size = lanes * old * head;
                let (keys, values) = (&f.prompt.keys[slot * size..][..size], &f.prompt.values[slot * size..][..size]);
                let mut held = Vec::with_capacity(2 * size);
                for r in 0..old {
                    held.extend((0..lanes).flat_map(|lane| &keys[(lane * old + r) * head..][..head]));
                    held.extend((0..lanes * head).map(|d| values[d * old + r]));
                }
                chain.upload(&kv, &held);
                kv
            })
            .collect();
        // a convolution's rows of the two passes, in turn
        let paired = |into: &[Vec<f32>; PASSES]| -> Vec<f32> {
            let rows = into[0].chunks_exact(f.width).zip(into[1].chunks_exact(f.width));
            rows.flat_map(|(guided, free)| [guided, free]).flatten().copied().collect()
        };
        let flows = start.1.iter().flat_map(|past| [paired(&past.into1), paired(&past.into2)]).flatten();
        let start: Vec<f32> = start.0.look.iter().chain(&start.0.up).copied().chain(flows).collect();
        let state = State { heard: heard.clone(), kept: kept.clone(), rows: chain.vec(start.len()), slow: 0, fast: 0, history: History::default() };
        let room = Mutex::new(Room::of(chain, e, f));
        Some(Self { encoder, flow, vocoder, start, first: (heard, kept), spare: Arc::new(Mutex::new(vec![state])), room, backend })
    }

    /// A new turn's memory.
    pub fn turn(&self) -> Memory {
        Memory { state: None, spare: Arc::clone(&self.spare) }
    }

    /// The memory of a turn that has said nothing: one that another gave back, or a new one.
    fn begun(&self, chain: &dyn DeviceChain) -> State {
        let spare = locked(&self.spare).pop();
        let state = spare.unwrap_or_else(|| self.made(chain));
        chain.upload(&state.rows, &self.start);
        State { slow: 0, fast: 0, history: History::default(), ..state }
    }

    fn made(&self, chain: &dyn DeviceChain) -> State {
        let mut r = chain.begin();
        r.keep_groups(false);
        let mut copied = |from: &[DeviceVec], rows: &dyn Fn(usize) -> usize| -> Vec<DeviceVec> {
            let one = |(i, from): (usize, &DeviceVec)| {
                let to = chain.vec(from.len);
                r.copy(from, 0, &to, 0, rows(i));
                to
            };
            from.iter().enumerate().map(one).collect()
        };
        let e = &self.encoder;
        let heard = copied(&self.first.0, &|i| 2 * e.width * if i < e.slow.layers.len() { e.slow.prompt } else { e.fast.prompt });
        let kept = copied(&self.first.1, &|_| self.flow.prompt * self.flow.kv());
        r.finish();
        State { heard, kept, rows: chain.vec(self.start.len()), slow: 0, fast: 0, history: History::default() }
    }

    fn chain(&self) -> Result<&dyn DeviceChain, String> {
        self.backend.chain().ok_or_else(|| "the voice's device is gone".to_string())
    }

    /// The spectrogram (`[rows, mels]`) of `tokens`, from `noise` as large.
    pub fn mel(&self, tokens: &[u32], last: bool, noise: &[f32], memory: &mut Memory) -> Result<Vec<f32>, String> {
        let (chain, w, m) = (self.chain()?, self.encoder.width, self.flow.mels);
        let rows = ROWS * (tokens.len() - if last { 0 } else { LOOKAHEAD });
        if tokens.len() > CHUNK + LOOKAHEAD || noise.len() != rows * m {
            return Err(format!("the voice speaks {} tokens at once, not {}", CHUNK + LOOKAHEAD, tokens.len()));
        }
        if !Arc::ptr_eq(&memory.spare, &self.spare) {
            return Err("the turn is another voice's".into());
        }
        let room = locked(&self.room);
        let state = memory.state.get_or_insert_with(|| self.begun(chain));
        let told: Vec<f32> = tokens.iter().flat_map(|&t| &self.encoder.tokens[t as usize * w..][..w]).copied().collect();
        chain.upload(&room.tokens, &told);
        // (the rows behind a small chunk's own start from nothing each time, not from where the last chunk took them)
        let mut noise = noise.to_vec();
        noise.resize(run_as(rows) * m, 0.0);
        chain.upload(&room.mel, &noise);
        let mut r = chain.begin();
        // (a full chunk's work comes again and again; others' sizes are many)
        r.keep_groups(rows == FULL);
        self.encoder.run(&mut *r, &room, state, tokens.len(), last);
        r.keep_groups(rows <= FULL);
        self.flow.run(&mut *r, &room, state, rows, self.encoder.kept());
        r.read_range(&room.mel, 0, rows * m);
        r.finish().pop().ok_or_else(|| "the voice's device gave nothing back".to_string())
    }

    #[cfg(test)]
    pub fn spare(&self) -> usize {
        locked(&self.spare).len()
    }

    /// The encoder's rows of a new turn's first chunk, and where the first step would take `noise` ([`Flow::step`]'s).
    #[cfg(test)]
    pub fn first_step(&self, tokens: &[u32], noise: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let (m, rows) = (self.flow.mels, ROWS * (tokens.len() - LOOKAHEAD));
        self.mel(tokens, false, noise, &mut self.turn()).unwrap();
        let (chain, room) = (self.chain().unwrap(), locked(&self.room));
        // (the chunk's rows of the encoder, and all the flow was told, are still there)
        let mut state = self.begun(chain);
        chain.upload(&room.mel, noise);
        let mut r = chain.begin();
        let placed = state.history.place(rows);
        self.flow.step(&mut *r, &room, &state, &placed, 0, rows, self.encoder.kept());
        r.read_range(&room.lead, 0, rows * m);
        r.read_range(&room.v, 0, PASSES * rows * m);
        let mut read = r.finish();
        locked(&self.spare).push(state);
        let (v, lead) = (read.pop().unwrap(), read.pop().unwrap());
        let pass = |pass: usize| v.chunks_exact(m).skip(pass).step_by(PASSES).flatten().copied().collect::<Vec<f32>>();
        (lead, [pass(0), pass(1)].concat())
    }

    /// [`Vocoder::network`] of the same vocoder.
    pub fn network(&self, vocoder: &Vocoder, window: &Window) -> Result<Vec<f32>, String> {
        let chain = self.chain()?;
        let room = locked(&self.room);
        Ok(self.vocoder.run(chain, window, &vocoder.starts(window.wanted.start), &room))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Chunks of all sizes, as a turn's come: the attention is over what [`flow::Past`] holds and the chunk, no more.
    #[test]
    fn a_turns_history_is_where_it_is_said_to_lie() {
        let mut history = History::default();
        let (mut rows, mut held): (Vec<usize>, Vec<usize>) = (vec![usize::MAX; HISTORY + MOST], Vec::new());
        let (mut next, mut moved) = (0, Vec::new());
        for chunk in [18, 50, 50, 50, 34, 50, 50, 50, 50, 2, 56, 50, 4, 4, 4, 50, 50, 50, 56, 56, 56, 1, 50, 50, 50] {
            let placed = history.place(chunk);
            let before = rows.clone();
            placed.moves.iter().for_each(|&(from, to, n)| rows[to..to + n].copy_from_slice(&before[from..from + n]));
            moved.push(!placed.moves.is_empty());
            let new: Vec<usize> = (next..next + chunk).collect();
            next += chunk;
            rows[placed.at..placed.at + chunk].copy_from_slice(&new);
            held.splice(..0, new);
            let mut lie = rows[..placed.len].to_vec();
            let mut want = held.clone();
            lie.sort_unstable();
            want.sort_unstable();
            assert_eq!(lie, want, "a chunk of {chunk} rows");
            held.truncate(HISTORY);
        }
        assert!(moved[3] && !moved[7] && !moved[8], "full chunks one after another leave the rows where they are: {moved:?}");
    }
}
