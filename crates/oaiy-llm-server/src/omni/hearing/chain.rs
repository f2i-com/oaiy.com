//! The encoder and the projector chained on the backend's device ([`ggml_rs::chain`]), a stretch in one recording: as
//! [`super::encoder`] computes it. The matrices are f16 there (as the file has them), and so are the keys and values
//! kept of what was heard (a call's are 150 MB at their most, the 29 seconds between two starts of the positions).

use std::sync::{Arc, Mutex, PoisonError};

use ggml_rs::{ChainRecorder, DeviceChain, DeviceVec, RowNorm};

use super::encoder::{convolved, Encoder, Linear, Norm, Stretch, EPS, TAPS};
use super::mel::{EXTRA, UNIT};
use super::ROWS;

struct Lin {
    w: DeviceVec,
    b: Option<DeviceVec>,
    n: usize,
    k: usize,
}

struct Block {
    norm1: DeviceVec,
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    norm2: DeviceVec,
    fc1: Lin,
    fc2: Lin,
}

/// What a stretch is computed in, each for the most rows one has: made once, for one stretch at a time.
struct Bench {
    mel: DeviceVec,
    conv1: [DeviceVec; 2],
    conv2: [DeviceVec; 2],
    x: DeviceVec,
    normed: DeviceVec,
    q: DeviceVec,
    k: DeviceVec,
    v: DeviceVec,
    /// The keys and values as f32, for a device whose attention does not read halves.
    kv: DeviceVec,
    att: DeviceVec,
    o: DeviceVec,
    ff: [DeviceVec; 2],
    up: DeviceVec,
    down: DeviceVec,
}

/// The weights on the device.
pub(super) struct Tower {
    conv1: Lin,
    conv2: Lin,
    embed: DeviceVec,
    blocks: Vec<Block>,
    post: DeviceVec,
    up: Lin,
    down: Lin,
    heads: usize,
    positions: usize,
    bench: Mutex<Bench>,
    idle: Idle,
}

/// The memories of conversations that are over, for the next: the device's kept bind groups name their buffers, so one
/// let go of would not be freed, and a new one's would be more beside it.
type Idle = Arc<Mutex<Vec<Vec<DeviceVec>>>>;

/// The keys and values of the rows heard so far, a block's a vector: a row its keys then its values, f16 two a word.
pub(super) struct Memory {
    pub(super) rows: usize,
    blocks: Vec<DeviceVec>,
    idle: Idle,
}

impl Drop for Memory {
    fn drop(&mut self) {
        self.idle.lock().unwrap_or_else(PoisonError::into_inner).push(std::mem::take(&mut self.blocks));
    }
}

/// The frames of a stretch of [`ROWS`], [`EXTRA`] either side.
const FRAMES: usize = UNIT + 2 * EXTRA;

fn vector(chain: &dyn DeviceChain, values: &[f32]) -> DeviceVec {
    let v = chain.vec(values.len().max(1));
    chain.upload(&v, values);
    v
}

/// A layer norm as a modulated norm's scale (its weight less one) then shift.
fn norm(chain: &dyn DeviceChain, n: &Norm) -> DeviceVec {
    vector(chain, &n.w.iter().map(|w| w - 1.0).chain(n.b.iter().copied()).collect::<Vec<_>>())
}

impl Lin {
    fn of(chain: &dyn DeviceChain, l: &Linear) -> Option<Lin> {
        (l.k % 2 == 0).then_some(())?;
        Some(Lin { w: chain.vec_f16_rounded(&l.dense())?, b: l.b.as_ref().map(|b| vector(chain, b)), n: l.n, k: l.k })
    }

    fn convolution(chain: &dyn DeviceChain, l: &Linear) -> Option<Lin> {
        let k = l.k / TAPS;
        Some(Lin { w: chain.conv1d_weights(&l.dense(), l.n, k, TAPS)?, b: Some(vector(chain, l.b.as_ref()?)), n: l.n, k })
    }

    fn run(&self, r: &mut dyn ChainRecorder, x: &DeviceVec, y: &DeviceVec, rows: usize) {
        r.matmul_f16_rows_ranged(&self.w, self.n, self.k, x, y, rows);
        if let Some(b) = &self.b {
            r.add_bias_rows(y, b, rows, self.n);
        }
    }

    /// As a convolution of `x`'s `len` steps, its first `out` outputs `stride` steps apart.
    fn convolve(&self, r: &mut dyn ChainRecorder, stride: usize, x: &DeviceVec, len: usize, y: &DeviceVec, out: usize) {
        if let Some(b) = &self.b {
            r.conv1d_strided_rows(&self.w, b, self.n, self.k, TAPS, stride, 1, TAPS / 2, x, len, out, y);
        }
    }
}

impl Tower {
    /// `e`'s weights on `chain`'s device: None where one cannot be there (a value past f16's range), and the encoder
    /// then runs on the CPU.
    pub(super) fn of(e: &Encoder, chain: &dyn DeviceChain) -> Option<Tower> {
        let d = e.width;
        let blocks = e
            .blocks
            .iter()
            .map(|b| {
                Some(Block {
                    norm1: norm(chain, &b.norm1),
                    q: Lin::of(chain, &b.q)?,
                    k: Lin::of(chain, &b.k)?,
                    v: Lin::of(chain, &b.v)?,
                    o: Lin::of(chain, &b.o)?,
                    norm2: norm(chain, &b.norm2),
                    fc1: Lin::of(chain, &b.fc1)?,
                    fc2: Lin::of(chain, &b.fc2)?,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let ff = blocks.iter().map(|b| b.fc1.n).max()?;
        let (up, down) = (Lin::of(chain, &e.up)?, Lin::of(chain, &e.down)?);
        let v = |len: usize| chain.vec(len);
        let wide = || v(ROWS * d);
        let bench = Bench {
            mel: v(FRAMES * e.mels),
            conv1: [v(FRAMES * d), v(FRAMES * d)],
            conv2: [v(convolved(FRAMES) * d), v(convolved(FRAMES) * d)],
            x: wide(),
            normed: wide(),
            q: wide(),
            k: wide(),
            v: wide(),
            kv: v(e.positions * 2 * d),
            att: v(chain.attention_rows_full_out_len(ROWS, e.heads, d / e.heads, e.positions)),
            o: wide(),
            ff: [v(ROWS * ff), v(ROWS * ff)],
            up: v(ROWS * up.n),
            down: v(ROWS * down.n),
        };
        Some(Tower {
            conv1: Lin::convolution(chain, &e.conv1)?,
            conv2: Lin::convolution(chain, &e.conv2)?,
            embed: vector(chain, &e.embed),
            blocks,
            post: norm(chain, &e.post),
            up,
            down,
            heads: e.heads,
            positions: e.positions,
            bench: Mutex::new(bench),
            idle: Idle::default(),
        })
    }

    /// Nothing heard yet, with room for every position.
    pub(super) fn memory(&self, chain: &dyn DeviceChain) -> Memory {
        let idle = self.idle.lock().unwrap_or_else(PoisonError::into_inner).pop();
        let blocks = idle.unwrap_or_else(|| {
            // (rows to 128 past the last: the tensor cores' attention then reads them where they lie)
            let words = self.positions.div_ceil(128) * 128 * self.conv2.n;
            self.blocks.iter().map(|_| chain.vec(words)).collect()
        });
        Memory { rows: 0, blocks, idle: Arc::clone(&self.idle) }
    }

    /// Memories kept for the conversations to come.
    #[cfg(test)]
    pub(super) fn idle(&self) -> usize {
        self.idle.lock().unwrap_or_else(PoisonError::into_inner).len()
    }

    /// A stretch of at most [`ROWS`] after what `memory` holds, which then holds it too: its rows in the language
    /// model's width, not yet pooled; with `states` the encoder's own instead (`[rows, width]`).
    pub(super) fn run(&self, chain: &dyn DeviceChain, s: &Stretch<'_>, memory: &mut Memory, states: bool) -> Result<Vec<f32>, String> {
        // (a stretch that failed half way leaves nothing here another reads before writing it)
        let bench = self.bench.lock().unwrap_or_else(PoisonError::into_inner);
        let t = &*bench;
        let (d, rows, past) = (self.conv2.n, s.rows, memory.rows);
        let (frames, total) = (s.mel.len() / self.conv1.k, past + rows);
        if rows == 0 || rows > ROWS || frames > FRAMES || convolved(frames) < s.lead + rows || total > self.positions {
            return Err(format!("{rows} rows of {frames} frames of sound after {past}, of {} at most", self.positions));
        }
        let hd = d / self.heads;
        let scale = 1.0 / (hd as f32).sqrt();
        chain.upload(&t.mel, s.mel);
        let mut rec = chain.begin();
        // (every bind group kept, those over the memory too: its lengths are the same 29 again after each start of the
        // positions, and groups made anew each second grew the process by 4 MB a unit on Windows' software adapter, for
        // as long as it ran)
        rec.sizes_recur(true);
        let r = rec.as_mut();
        let layer = |r: &mut dyn ChainRecorder, x: &DeviceVec, n: &DeviceVec| r.norm_mod_rows(x, &t.normed, rows, d, n, 0, Some(d), RowNorm::Layer, EPS);
        let ([c1, g1], [c2, g2]) = (&t.conv1, &t.conv2);
        self.conv1.convolve(r, 1, &t.mel, frames, c1, frames);
        r.gelu_erf(c1, g1, frames * d);
        let out = s.lead + rows;
        self.conv2.convolve(r, 2, g1, frames, c2, out);
        r.gelu_erf(c2, g2, out * d);
        r.copy(&self.embed, past * d, &t.x, 0, rows * d);
        r.copy(g2, s.lead * d, &t.o, 0, rows * d);
        r.add(&t.x, &t.o);
        for (block, kept) in self.blocks.iter().zip(&memory.blocks) {
            layer(r, &t.x, &block.norm1);
            block.q.run(r, &t.normed, &t.q, rows);
            block.k.run(r, &t.normed, &t.k, rows);
            block.v.run(r, &t.normed, &t.v, rows);
            // (to the nearest half whatever the adapter: cut short of it, as Windows' software one does, every key and
            // value is a little small, which adds up over a query's where roundings cancel, and the encoder's most
            // easily moved rows went to a cosine of 0.987)
            r.store_rows_halved_nearest(&t.k, kept, rows, d, past, 2 * d, 0);
            r.store_rows_halved_nearest(&t.v, kept, rows, d, past, 2 * d, d);
            if !r.attention_rows_full_halved(&t.q, kept, &t.att, rows, self.heads, self.heads, hd, total, scale) {
                r.unhalve(kept, 0, &t.kv, 0, total * 2 * d);
                r.attention_rows_full(&t.q, &t.kv, &t.att, rows, self.heads, self.heads, hd, total, scale);
            }
            block.o.run(r, &t.att, &t.o, rows);
            r.add(&t.x, &t.o);
            layer(r, &t.x, &block.norm2);
            let [f, g] = &t.ff;
            block.fc1.run(r, &t.normed, f, rows);
            r.gelu_erf(f, g, rows * block.fc1.n);
            block.fc2.run(r, g, &t.o, rows);
            r.add(&t.x, &t.o);
        }
        layer(r, &t.x, &self.post);
        let (out, n) = if states {
            (&t.normed, d)
        } else {
            self.up.run(r, &t.normed, &t.up, rows);
            // (a ReLU)
            r.leaky_relu(&t.up, &t.up, rows * self.up.n, 0.0);
            self.down.run(r, &t.up, &t.down, rows);
            (&t.down, self.down.n)
        };
        r.read(out);
        let mut values = rec.finish().pop().ok_or("the device gave no rows of the sound back")?;
        values.truncate(rows * n);
        memory.rows = total;
        Ok(values)
    }
}
