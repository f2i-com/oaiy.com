//! Engram: n-gram hash lookups added into the residual stream at layers 1
//! and 14 (reference `engram.py`, `Engram`, `ParallelEngramEmbedding`).
//!
//! Each position hashes the n-grams (2..=4 tokens) ending at it, over a
//! *compressed* token vocabulary (tokens that normalize alike collapse), into
//! 24 rows (3 n-gram sizes x 8 heads) of a ~384M-row fp8 table per layer.
//! The rows go through `wkv` to one key per residual copy plus a shared
//! value; a signed-sqrt sigmoid gate on the normalized key/stream dot decides
//! how much value each copy receives.
//!
//! The compressed token map needs Unicode NFKC/NFD normalization, and the
//! hash moduli come from sympy primes and numpy's PCG64 — none of it is
//! reproducible from std Rust, so `tools/dsv41/oracle.py` exports it once as
//! `engram_meta.safetensors` and this module only does the arithmetic.
//!
//! The tables (2 x 101 GB) stay on disk: 24 rows x (256 + 8 bytes) per
//! token per layer, positioned reads through the page cache, which keeps
//! hot n-grams in RAM for free.

use std::fs::File;
use std::path::Path;
use std::sync::mpsc;

use oaiy_engine::{Error, Result};
use rayon::prelude::*;

use crate::dsv41::config::Config;
use crate::dsv41::formats::{e8m0_to_f32, fp8_e4m3_to_f32, to_bf16};
use crate::dsv41::hc::HC;
use crate::dsv41::io::read_exact_at;
use crate::dsv41::linear::{Out, Weight};
use crate::dsv41::safetensors::{Dtype, StIndex};

/// Marks a position that takes no part in an n-gram (image tokens).
const DEAD: i64 = -1;

/// The same precompute comes from tensors in older checkpoints and metadata
/// arrays in GGUFs with per-layer embeddings (PLE).
pub(super) struct HashParams {
    pub token_map: Vec<i64>,
    pub pad: i64,
    /// `[engram layer][max_ngram]`
    pub multipliers: Vec<i64>,
    /// `[engram layer][max_ngram - 1][heads]`
    pub primes: Vec<i64>,
    /// `[engram layer][cols]`
    pub offsets: Vec<i64>,
}

/// Rolling n-gram hasher with the token history of the current sequence.
pub struct NgramHasher {
    params: HashParams,
    n_layers: usize,
    max_ngram: usize,
    heads: usize,
    cache: Vec<i64>,
}

impl NgramHasher {
    /// The token history it hashes from, for a [`crate::dsv41::model::Checkpoint`].
    pub(crate) fn history(&self) -> &[i64] {
        &self.cache
    }

    /// Put back a history taken by [`history`](Self::history).
    pub(crate) fn set_cache(&mut self, cache: &[i64]) {
        self.cache.copy_from_slice(cache);
    }

    /// Keep only the matched history when a prompt's ending changes.
    pub(super) fn set_prefix(&mut self, history: &[i64]) {
        self.cache[..history.len()].copy_from_slice(history);
        self.cache[history.len()..].fill(0);
    }

    /// Load the precompute written by `oracle.py`.
    pub fn load(meta: &Path, cfg: &Config, max_seq: usize) -> Result<NgramHasher> {
        let m = StIndex::open_file(meta)?;
        let pad = *m.read_i64("pad_id")?.first().ok_or_else(|| Error::Format("engram_meta: empty pad_id".into()))?;
        Self::from_index(&m, "", pad, cfg, max_seq)
    }

    /// The precompute as `m` serves it (`{prefix}token_map`, `{prefix}multipliers`, `{prefix}primes`,
    /// `{prefix}offsets`), the pad token `pad`: `oracle.py`'s file's, or a GGUF's (which carries it beside the weights).
    pub fn from_index(m: &StIndex, prefix: &str, pad: i64, cfg: &Config, max_seq: usize) -> Result<NgramHasher> {
        let params = HashParams {
            token_map: m.read_i64(&format!("{prefix}token_map"))?,
            pad,
            multipliers: m.read_i64(&format!("{prefix}multipliers"))?,
            primes: m.read_i64(&format!("{prefix}primes"))?,
            offsets: m.read_i64(&format!("{prefix}offsets"))?,
        };
        Self::new(params, cfg, max_seq)
    }

    pub(super) fn new(params: HashParams, cfg: &Config, max_seq: usize) -> Result<NgramHasher> {
        let (n_layers, max_ngram, heads) = (cfg.engram_layer_ids.len(), cfg.engram_max_ngram_size, cfg.engram_n_heads);
        let cols = max_ngram.checked_sub(1).and_then(|n| n.checked_mul(heads));
        if !cols.is_some_and(|n| n > 0 && n.checked_mul(n_layers) == Some(params.primes.len()))
            || n_layers.checked_mul(max_ngram) != Some(params.multipliers.len())
            || params.offsets.len() != params.primes.len()
            || params.token_map.len() < cfg.vocab_size
            || params.primes.iter().zip(&params.offsets).any(|(&p, &o)| p <= 0 || o < 0 || p.checked_add(o).is_none())
        {
            return Err(Error::Format("invalid Engram hash parameters for this model".into()));
        }
        Ok(NgramHasher { params, n_layers, max_ngram, heads, cache: vec![0; max_seq] })
    }

    pub fn cols(&self) -> usize {
        (self.max_ngram - 1) * self.heads
    }

    /// Hash ids for `ids` at positions `start_pos..`: `[t][engram layer][cols]`, flattened.
    pub fn forward(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<i64>> {
        self.forward_masked(ids, start_pos, None)
    }

    /// [`forward`](Self::forward) with image tokens (`image[i]`): they enter
    /// the history as DEAD, so no n-gram reaches into or across an image
    /// span (the reference's `token_mask`); their own hashes are all-pad
    /// ones, whose rows the caller gates off.
    /// Take a restored sequence's token history: `ids` are its tokens from
    /// position 0 (text only).
    pub fn set_history(&mut self, ids: &[u32]) -> Result<()> {
        if ids.len() > self.cache.len() {
            return Err(Error::Arg("sequence longer than the n-gram history".into()));
        }
        for (slot, &id) in self.cache.iter_mut().zip(ids) {
            *slot = *self.params.token_map.get(id as usize).ok_or_else(|| Error::Arg(format!("token {id} outside the vocabulary")))?;
        }
        Ok(())
    }

    pub fn forward_masked(&mut self, ids: &[u32], start_pos: usize, image: Option<&[bool]>) -> Result<Vec<i64>> {
        if start_pos + ids.len() > self.cache.len() {
            return Err(Error::Arg("sequence longer than the n-gram history".into()));
        }
        if image.is_some_and(|m| m.len() != ids.len()) {
            return Err(Error::Arg("image mask length differs from the tokens'".into()));
        }
        for (i, &id) in ids.iter().enumerate() {
            let c = *self.params.token_map.get(id as usize).ok_or_else(|| Error::Arg(format!("token {id} outside the vocabulary")))?;
            self.cache[start_pos + i] = if image.is_some_and(|m| m[i]) { DEAD } else { c };
        }
        let cols = self.cols();
        let mut out = Vec::with_capacity(ids.len() * self.n_layers * cols);
        for i in 0..ids.len() {
            let pos = start_pos + i;
            let mut tokens = vec![0i64; self.max_ngram];
            let mut blocked = false;
            for (shift, tok) in tokens.iter_mut().enumerate() {
                let src = self.cache[pos.saturating_sub(shift)];
                blocked |= pos < shift || src == DEAD;
                *tok = if blocked { self.params.pad } else { src };
            }
            for l in 0..self.n_layers {
                let mult = &self.params.multipliers[l * self.max_ngram..(l + 1) * self.max_ngram];
                let mut rolling = tokens[0].wrapping_mul(mult[0]);
                for n in 1..self.max_ngram {
                    rolling ^= tokens[n].wrapping_mul(mult[n]);
                    for h in 0..self.heads {
                        let c = (n - 1) * self.heads + h;
                        let prime = self.params.primes[l * cols + c];
                        out.push(rolling.rem_euclid(prime) + self.params.offsets[l * cols + c]);
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Reader threads per table, each with its own file handles. Windows
/// serializes the reads on one synchronous handle (positioned reads from
/// several threads through one `File` wait for each other), so a shared
/// handle sends the drive one row at a time: measured on the T9, a decode
/// step's rows took 12.9 ms that way and 3.0 ms with a handle per reader; a
/// 2,000-token prompt's 20.3 s and 2.8-3.5 s (16-32 readers). The readers
/// live as long as the table: spawning them for every lookup cost 0.9 ms a
/// layer, even when the page cache held every row.
const READERS: usize = 24;

/// Where one layer's table lies in its shards: fp8 rows and their scales, or (a GGUF's) rows of GGML blocks, `blocks`
/// their type.
#[derive(Clone, Copy)]
struct Layout {
    w_start: u64,
    s_start: u64,
    rows: u64,
    dim: usize,
    blocks: Option<ggml_quants::GgmlType>,
}

/// One reader's own handles on a table (a GGUF's has no scales' file).
struct Reader {
    weight: File,
    scale: Option<File>,
    at: Layout,
}

impl Reader {
    /// Row `r`, dequantized and rounded to bf16 like the reference lookup.
    fn row(&self, r: i64, dst: &mut [f32]) -> Result<()> {
        let at = &self.at;
        let r = u64::try_from(r).ok().filter(|&r| r < at.rows).ok_or_else(|| Error::Format(format!("engram row {r} out of range")))?;
        if let Some(t) = at.blocks {
            let each = at.dim / t.block_size() * t.type_size();
            let mut w = vec![0u8; each];
            read_exact_at(&self.weight, &mut w, at.w_start + r * each as u64)?;
            ggml_quants::dequantize(t, &w, dst).map_err(|e| Error::Format(format!("engram row {r}: {e}")))?;
            for d in dst.iter_mut() {
                *d = to_bf16(*d);
            }
            return Ok(());
        }
        let scale = self.scale.as_ref().expect("an fp8 table's scales");
        let mut w = vec![0u8; at.dim];
        let mut s = vec![0u8; at.dim / 32];
        read_exact_at(&self.weight, &mut w, at.w_start + r * at.dim as u64)?;
        read_exact_at(scale, &mut s, at.s_start + r * (at.dim / 32) as u64)?;
        for (j, (d, &q)) in dst.iter_mut().zip(&w).enumerate() {
            *d = to_bf16(fp8_e4m3_to_f32(q) * e8m0_to_f32(s[j / 32]));
        }
        Ok(())
    }
}

/// A reader's share of one lookup: its rows, and where their values go.
struct Job {
    rows: Vec<i64>,
    part: usize,
    reply: mpsc::Sender<(usize, Result<Vec<f32>>)>,
}

/// One layer's table, read row by row by [`READERS`] threads, which stop
/// when the table is dropped.
struct Table {
    readers: Vec<mpsc::Sender<Job>>,
    dim: usize,
}

impl Table {
    fn open(idx: &StIndex, layer: usize, dim: usize) -> Result<Table> {
        let w = idx.info(&format!("layers.{layer}.engram.embed.weight"))?;
        // (a GGUF's table: rows of GGML blocks, `[rows, dim]`, no scales of their own)
        let (at, scale_shard) = match w.dtype {
            Dtype::Ggml(t) => {
                let t = ggml_quants::GgmlType::from_u32(t).map_err(|e| Error::Format(format!("layer {layer}'s engram table: {e}")))?;
                if w.shape != [w.shape[0], dim] || dim % t.block_size() != 0 || w.nbytes != (w.shape[0] * (dim / t.block_size() * t.type_size())) as u64 {
                    return Err(Error::Format(format!("layer {layer}: unexpected engram table layout")));
                }
                (Layout { w_start: w.start, s_start: 0, rows: w.shape[0] as u64, dim, blocks: Some(t) }, None)
            }
            _ => {
                let s = idx.info(&format!("layers.{layer}.engram.embed.scale"))?;
                if w.dtype != Dtype::F8E4M3 || s.dtype != Dtype::F8E8M0 || w.shape != [w.shape[0], dim] || s.shape != [w.shape[0], dim / 32] {
                    return Err(Error::Format(format!("layer {layer}: unexpected engram table layout")));
                }
                (Layout { w_start: w.start, s_start: s.start, rows: w.shape[0] as u64, dim, blocks: None }, Some(s.shard))
            }
        };
        let readers = (0..READERS)
            .map(|_| -> Result<mpsc::Sender<Job>> {
                let scale = scale_shard.map(|s| File::open(idx.shard_path(s))).transpose()?;
                let reader = Reader { weight: File::open(idx.shard_path(w.shard))?, scale, at };
                let (tx, rx) = mpsc::channel::<Job>();
                std::thread::Builder::new().name(format!("engram {layer}")).spawn(move || {
                    for job in rx {
                        let mut out = vec![0.0f32; job.rows.len() * reader.at.dim];
                        let res = job.rows.iter().zip(out.chunks_exact_mut(reader.at.dim)).try_for_each(|(&r, dst)| reader.row(r, dst)).map(|()| out);
                        // a lookup that has failed already stopped listening
                        let _ = job.reply.send((job.part, res));
                    }
                })?;
                Ok(tx)
            })
            .collect::<Result<_>>()?;
        Ok(Table { readers, dim })
    }

    /// Rows `uniq` asked of the readers, split among them: their values to come ([`Asked::rows`]).
    fn ask(&self, uniq: &[i64]) -> Result<Asked> {
        let gone = || Error::Io(std::io::Error::other("engram reader thread exited"));
        let per = uniq.len().div_ceil(READERS).max(1);
        let (tx, rx) = mpsc::channel();
        let mut parts = 0;
        for (part, (rows, reader)) in uniq.chunks(per).zip(&self.readers).enumerate() {
            reader.send(Job { rows: rows.to_vec(), part, reply: tx.clone() }).map_err(|_| gone())?;
            parts += 1;
        }
        Ok(Asked { rx, parts, per, len: uniq.len(), dim: self.dim })
    }
}

/// Rows asked of a table's readers ([`Table::ask`]).
struct Asked {
    rx: mpsc::Receiver<(usize, Result<Vec<f32>>)>,
    parts: usize,
    per: usize,
    len: usize,
    dim: usize,
}

impl Asked {
    /// The rows, `[len][dim]`, once every reader has read its share.
    fn rows(self) -> Result<Vec<f32>> {
        let mut got = vec![0.0f32; self.len * self.dim];
        for _ in 0..self.parts {
            let (part, vals) = self.rx.recv().map_err(|_| Error::Io(std::io::Error::other("engram reader thread exited")))?;
            let vals = vals?;
            got[part * self.per * self.dim..][..vals.len()].copy_from_slice(&vals);
        }
        Ok(got)
    }
}

/// An Engram layer's rows for a pass, asked of its table before the pass reaches the layer ([`Engram::begin`]): a
/// token's n-grams are known from its ids alone, and its rows (two small reads each, at random places in a 101 GB
/// shard) then come while the layers before run, where asked at the layer each step waited for the drive.
pub struct Begun {
    hashes: Vec<i64>,
    uniq: Vec<i64>,
    asked: Asked,
}

pub struct Engram {
    /// Index of this layer among `engram_layer_ids`.
    pub hash_index: usize,
    table: Table,
    wkv: Weight,
    /// `q_weight * k_weight`, `[HC][dim]` f32.
    qk: Vec<f32>,
}

impl Engram {
    /// Its dense weight, for [`crate::dsv41::model::Model::offload`].
    pub(crate) fn weight_mut(&mut self) -> &mut Weight {
        &mut self.wkv
    }

    pub fn load(idx: &StIndex, cfg: &Config, layer: usize) -> Result<Engram> {
        let p = format!("layers.{layer}.engram");
        let gate = format!("{p}.gate.weight");
        let qk = if idx.get(&gate).is_some() {
            idx.read_f32(&gate)?
        } else {
            let q = idx.read_f32(&format!("{p}.q_weight"))?;
            let k = idx.read_f32(&format!("{p}.k_weight"))?;
            q.iter().zip(&k).map(|(a, b)| a * b).collect()
        };
        if cfg.dim.checked_mul(HC) != Some(qk.len()) {
            return Err(Error::Format(format!("{p}: unexpected gate size")));
        }
        Ok(Engram {
            hash_index: cfg.engram_layer_ids.iter().position(|&l| l == layer).ok_or_else(|| Error::Arg(format!("layer {layer} has no engram")))?,
            table: Table::open(idx, layer, cfg.engram_head_dim)?,
            wkv: Weight::load(idx, &format!("{p}.wkv"))?,
            qk,
        })
    }

    /// `h`: `[t, HC, dim]` (bf16 values); `hashes`: `[t][cols]` for this layer.
    pub fn forward(&self, cfg: &Config, h: &[f32], t: usize, hashes: &[i64]) -> Result<Vec<f32>> {
        let begun = self.begin(hashes)?;
        self.forward_begun(cfg, h, t, begun, None)
    }

    /// The rows for `hashes` (`[t][cols]` for this layer) asked of the table now, for [`Self::forward_begun`].
    pub fn begin(&self, hashes: &[i64]) -> Result<Begun> {
        let mut uniq = hashes.to_vec();
        uniq.sort_unstable();
        uniq.dedup();
        let asked = self.table.ask(&uniq)?;
        Ok(Begun { hashes: hashes.to_vec(), uniq, asked })
    }

    /// [`Self::forward`] of rows asked for already ([`Self::begin`]). The rows `skip` marks (an image's tokens) take
    /// none: their rows made zero, whose key and value are zero, so the gate adds exactly nothing to their stream (the
    /// reference shuts their gate).
    pub fn forward_begun(&self, cfg: &Config, h: &[f32], t: usize, begun: Begun, skip: Option<&[bool]>) -> Result<Vec<f32>> {
        let mut out = h.to_vec();
        self.forward_begun_in_place(cfg, &mut out, t, begun, skip)?;
        Ok(out)
    }

    /// The model owns the stream and can update it after the table lookup succeeds.
    /// At 4,096 tokens this avoids replacing a 320 MiB buffer at every Engram layer.
    pub(super) fn forward_begun_in_place(&self, cfg: &Config, h: &mut [f32], t: usize, begun: Begun, skip: Option<&[bool]>) -> Result<()> {
        let head_dim = cfg.engram_head_dim;
        if head_dim != self.table.dim {
            return Err(Error::Arg(format!("engram rows are {} wide, not {head_dim}", self.table.dim)));
        }
        let Begun { hashes, uniq, asked } = begun;
        let mut emb = spread(&hashes, &uniq, &asked.rows()?, head_dim);
        if let Some(skip) = skip {
            let w = emb.len() / t.max(1);
            for (row, _) in emb.chunks_exact_mut(w).zip(skip).filter(|(_, &s)| s) {
                row.fill(0.0);
            }
        }
        let kv = self.wkv.forward(&emb, t, Out::Bf16);
        gate_in_place(h, &kv, &self.qk, cfg.dim, cfg.norm_eps);
        Ok(())
    }

    /// The table rows for `hashes`, dequantized to bf16 values, `[len][head_dim]`.
    ///
    /// Each row is two small positioned reads (264 bytes) at a random spot in
    /// a 101 GB shard, so they are latency-bound: the table's [`READERS`]
    /// threads issue them at once rather than one after another (a drive
    /// serves dozens of such reads in about the time of one). A row that
    /// several tokens share (a repeated n-gram, the all-pad ones at the
    /// start) is read once.
    pub fn rows(&self, hashes: &[i64], head_dim: usize) -> Result<Vec<f32>> {
        if head_dim != self.table.dim {
            return Err(Error::Arg(format!("engram rows are {} wide, not {head_dim}", self.table.dim)));
        }
        let mut uniq = hashes.to_vec();
        uniq.sort_unstable();
        uniq.dedup();
        let got = self.table.ask(&uniq)?.rows()?;
        Ok(spread(hashes, &uniq, &got, head_dim))
    }

    pub fn wkv(&self) -> &Weight {
        &self.wkv
    }

    /// `q_weight * k_weight`, `[HC][dim]`.
    pub fn qk(&self) -> &[f32] {
        &self.qk
    }
}

/// Each hash's row of `got` (the rows of `uniq`, sorted, `[len][head_dim]`), `[hashes][head_dim]`.
fn spread(hashes: &[i64], uniq: &[i64], got: &[f32], head_dim: usize) -> Vec<f32> {
    let mut emb = vec![0.0f32; hashes.len() * head_dim];
    let copy = |(dst, h): (&mut [f32], &i64)| {
        let i = uniq.binary_search(h).expect("every hash has its row");
        dst.copy_from_slice(&got[i * head_dim..(i + 1) * head_dim]);
    };
    if emb.len() >= 1 << 18 {
        emb.par_chunks_exact_mut(head_dim).zip_eq(hashes.par_iter()).with_min_len(32).for_each(copy);
    } else {
        emb.chunks_exact_mut(head_dim).zip(hashes).for_each(copy);
    }
    emb
}

/// The Engram gate: per token and residual copy, a signed-sqrt sigmoid of
/// the normalized (stream . qk . key) decides how much of the shared value
/// is added: `bf16(h + gate * value)`. `h` is `[t, HC, d]`, `kv` is
/// `[t][HC keys + 1 value][d]`.
pub fn gate(h: &[f32], kv: &[f32], qk: &[f32], d: usize, eps: f32) -> Vec<f32> {
    let mut out = h.to_vec();
    gate_in_place(&mut out, kv, qk, d, eps);
    out
}

fn gate_in_place(h: &mut [f32], kv: &[f32], qk: &[f32], d: usize, eps: f32) {
    let (clamp, scale) = (1e-6f32, (d as f32).powf(-0.5));
    // Preserve f32::sum's signed zero. In particular a negative zero dot
    // product selects the negative side of the clamp below.
    let zero = std::iter::empty::<f32>().sum::<f32>();
    let token = |(i, stream): (usize, &mut [f32])| {
        let kvr = &kv[i * (HC + 1) * d..(i + 1) * (HC + 1) * d];
        let value = &kvr[HC * d..];
        for (c, hs) in stream.chunks_exact_mut(d).enumerate() {
            let key = &kvr[c * d..(c + 1) * d];
            let w = &qk[c * d..(c + 1) * d];
            // All three sums consume columns in their original order. Only
            // this copy of this token depends on them, so overwrite it last.
            let (mut h2, mut k2, mut dot) = (zero, zero, zero);
            for ((&a, &b), &k) in hs.iter().zip(w).zip(key) {
                h2 += a * a;
                k2 += k * k;
                dot += a * b * k;
            }
            let rstd = 1.0 / (h2 / d as f32 + eps).sqrt() * (1.0 / (k2 / d as f32 + eps).sqrt());
            let dot = dot * rstd * scale;
            let g = crate::dsv41::ops::sigmoid(dot.abs().max(clamp).sqrt().copysign(dot));
            for (v, &add) in hs.iter_mut().zip(value) {
                *v = to_bf16(*v + g * add);
            }
        }
    };
    if h.len() >= 1 << 18 && h.len() / (HC * d) >= 16 {
        h.par_chunks_exact_mut(HC * d).enumerate().for_each(token);
    } else {
        h.chunks_exact_mut(HC * d).enumerate().for_each(token);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_hashes_keep_their_rows_across_parallel_chunks() {
        let head = 256;
        let uniq: Vec<i64> = (0..53).map(|i| i * 137).collect();
        let got: Vec<_> = (0..uniq.len() * head).map(|i| (i as f32 - 300.0) / 17.0).collect();
        for count in [1, 24, 1023, 1024, 1031] {
            let hashes: Vec<_> = (0..count).map(|i| uniq[(i * 7) % uniq.len()]).collect();
            let out = spread(&hashes, &uniq, &got, head);
            assert_eq!(out.len(), count * head);
            for (i, row) in out.chunks_exact(head).enumerate() {
                let start = ((i * 7) % uniq.len()) * head;
                assert_eq!(row, &got[start..start + head]);
            }
        }
    }

    #[test]
    fn in_place_gate_matches_separate_sums_and_stream() {
        let eps = 1e-6f32;
        for (tokens, d) in [(1, 37), (15, 5120), (16, 5120), (133, 512)] {
            let values = |n: usize, step: usize| -> Vec<f32> {
                (0..n).map(|i| to_bf16(((i * step % 197) as f32 - 98.0) / 19.0)).collect()
            };
            let (stride, kstride) = (HC * d, (HC + 1) * d);
            let mut h = values(tokens * stride, 7);
            let mut kv = values(tokens * kstride, 11);
            let mut w = values(stride, 29);
            // The sign of a zero dot product reaches the signed clamp.
            h[..d].fill(-0.0);
            kv[..d].fill(1.0);
            w[..d].fill(1.0);
            // Image tokens have zero keys and values.
            if tokens > 1 {
                kv[kstride..2 * kstride].fill(0.0);
            }
            let mut actual = h.clone();
            gate_in_place(&mut actual, &kv, &w, d, eps);
            let ms = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>() / d as f32;
            let scale = (d as f32).powf(-0.5);
            for i in 0..tokens {
                let value = &kv[i * kstride + stride..(i + 1) * kstride];
                for c in 0..HC {
                    let start = i * stride + c * d;
                    let row = &h[start..start + d];
                    let key = &kv[i * kstride + c * d..i * kstride + (c + 1) * d];
                    let qk = &w[c * d..(c + 1) * d];
                    let rstd = 1.0 / (ms(row) + eps).sqrt() * (1.0 / (ms(key) + eps).sqrt());
                    let dot = row.iter().zip(qk).zip(key).map(|((a, b), k)| a * b * k).sum::<f32>() * rstd * scale;
                    let g = crate::dsv41::ops::sigmoid(dot.abs().max(1e-6).sqrt().copysign(dot));
                    for j in 0..d {
                        assert_eq!(actual[start + j].to_bits(), to_bf16(row[j] + g * value[j]).to_bits());
                    }
                }
            }
        }
    }
}
