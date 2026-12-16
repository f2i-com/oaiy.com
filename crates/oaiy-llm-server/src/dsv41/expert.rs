//! Routed experts served straight from the checkpoint shards, and the expert
//! forward pass.
//!
//! # Record
//!
//! OAIY's cache layer ([`oaiy_engine::ecache::Ecache`]) deals in byte
//! records addressed by `(layer, expert)`. One original DeepSeek-V4.1 expert record
//! is the six checkpoint tensors in a fixed order:
//!
//! ```text
//!   w1.weight | w2.weight | w3.weight | w1.scale | w2.scale | w3.scale
//!   5,898,240   5,898,240   5,898,240   368,640    368,640    368,640   = 18,800,640 bytes
//! ```
//!
//! w1/w3 are `[2304, 5120]` and w2 is `[5120, 2304]` in packed e2m1 (two per
//! byte, low nibble first), each with one e8m0 scale per 32 along K. That
//! order is the order the checkpoint stores them in, so the six tensors
//! coalesce into two contiguous runs (weights, then scales, which the writer
//! grouped by dtype into a separate region) and a fetch is two positioned
//! reads. Runs are discovered at open rather than assumed: a checkpoint
//! written in another order still works, one read per tensor.

use std::path::Path;
use std::sync::Mutex;

use oaiy_engine::store::WeightStore;
use oaiy_engine::{Error, Result};

use crate::dsv41::formats::{e8m0_to_f32, fake_quant_fp8, to_bf16, FP4_VALUES};
use crate::dsv41::io::{read_direct, read_exact_at, AlignedScratch, ReadHandles};
use crate::dsv41::safetensors::{Dtype, StIndex};

pub const DIM: usize = 5120;
pub const INTER: usize = 2304;
/// Elements per e8m0 scale (weights) and per fp8 activation scale.
pub const BLOCK: usize = 32;

/// Byte ranges of the six parts inside a record.
pub const W1: std::ops::Range<usize> = 0..W;
pub const W2: std::ops::Range<usize> = W..2 * W;
pub const W3: std::ops::Range<usize> = 2 * W..3 * W;
pub const S1: std::ops::Range<usize> = 3 * W..3 * W + S;
pub const S2: std::ops::Range<usize> = 3 * W + S..3 * W + 2 * S;
pub const S3: std::ops::Range<usize> = 3 * W + 2 * S..RECORD_BYTES;
const W: usize = INTER * DIM / 2;
const S: usize = INTER * DIM / BLOCK;
pub const RECORD_BYTES: usize = 3 * W + 3 * S;

/// Suffixes in record order, with the dtype and byte size each must have.
const PARTS: [(&str, Dtype, usize); 6] = [
    ("w1.weight", Dtype::I8, W),
    ("w2.weight", Dtype::I8, W),
    ("w3.weight", Dtype::I8, W),
    ("w1.scale", Dtype::F8E8M0, S),
    ("w2.scale", Dtype::F8E8M0, S),
    ("w3.scale", Dtype::F8E8M0, S),
];

/// Where an EXL3 expert's projection lies in its record (byte offsets of its `suh` and `svh`, f16, its `mul1` and its
/// `trellis`), and its shape, `k -> n` at `tile_words` 16-bit words a 16x16 tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exl3Proj {
    pub suh: usize,
    pub svh: usize,
    pub mul1: usize,
    pub trellis: usize,
    pub k: usize,
    pub n: usize,
    pub tile_words: usize,
}

/// Where a GGUF expert's projection lies in its record: `n` rows of `k` from `at`, each a whole number of blocks of
/// GGML type `dtype` (its number).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GgufProj {
    pub dtype: u32,
    pub at: usize,
    pub k: usize,
    pub n: usize,
}

impl GgufProj {
    /// Its GGML type.
    pub fn ggml(&self) -> ggml_quants::GgmlType {
        ggml_quants::GgmlType::from_u32(self.dtype).expect("a GGUF expert's type is checked when its store opens")
    }

    /// Its bytes a row, and in all.
    pub fn row_bytes(&self) -> usize {
        let t = self.ggml();
        self.k / t.block_size() * t.type_size()
    }

    pub fn bytes(&self) -> usize {
        self.n * self.row_bytes()
    }
}

/// How a checkpoint stores its routed experts, and so what a record holds.
#[derive(Clone, Debug, PartialEq)]
pub enum ExpertFormat {
    /// The original's: packed e2m1 with e8m0 scales, [`RECORD_BYTES`] a record (the module's notes).
    Fp4,
    /// An EXL3 checkpoint's: each projection's `mul1`, `suh`, `svh` and `trellis`, in the order the checkpoint keeps
    /// them (so a record is one read where the writer kept an expert's tensors together). Each layer its
    /// own layout, gate (`w1`), up (`w3`) and down (`w2`): a layer's bitrate may be another's (2 bits where 3). A
    /// record is `bytes`, the largest layer's; a smaller one's bytes past its own are unused.
    Exl3 { layers: Vec<[Exl3Proj; 3]>, bytes: usize },
    /// A GGUF's (llama.cpp's `deepseek41` layout): each layer's gate (`w1`), up (`w3`) and down (`w2`) one tensor of every
    /// expert's blocks, a record an expert's slice of each, in that order. A layer's types its own, a projection's
    /// another's (1-bit beside 2-bit). `bytes` sizes a scratch buffer for any layer. RAM holds just the three slices.
    Gguf { layers: Vec<[GgufProj; 3]>, bytes: usize },
}

impl ExpertFormat {
    /// The last projection ends exactly at the end of this layer's packed record.
    pub fn gguf_record_bytes([_, _, down]: &[GgufProj; 3]) -> usize {
        down.at + down.bytes()
    }

    pub fn record_bytes(&self) -> usize {
        match self {
            ExpertFormat::Fp4 => RECORD_BYTES,
            ExpertFormat::Exl3 { bytes, .. } | ExpertFormat::Gguf { bytes, .. } => *bytes,
        }
    }
}

/// A GGUF checkpoint's routed experts for `prefix`'s layer (`{prefix}.experts.{w1,w3,w2}`, each `[experts, n, k]` of
/// GGML blocks): their record layout, and each projection's tensor (its shard, its start and an expert's bytes).
fn gguf_parts(idx: &StIndex, prefix: &str, experts: u32) -> Result<([GgufProj; 3], [(usize, u64, usize); 3])> {
    let mut projs = [GgufProj { dtype: 0, at: 0, k: 0, n: 0 }; 3];
    let mut where_ = [(0usize, 0u64, 0usize); 3];
    let mut at = 0;
    for (i, w) in ["w1", "w3", "w2"].into_iter().enumerate() {
        let name = format!("{prefix}.experts.{w}");
        let t = idx.info(&name)?;
        let (Dtype::Ggml(dtype), &[e, n, k]) = (t.dtype, &t.shape[..]) else {
            return Err(Error::Format(format!("{name}: expected [experts, n, k] of GGML blocks, got {:?} {:?}", t.dtype, t.shape)));
        };
        let p = GgufProj { dtype, at, k, n };
        let ok = ggml_quants::GgmlType::from_u32(dtype).is_ok_and(|g| k % g.block_size() == 0);
        if !ok || e != experts as usize || t.nbytes as usize != e * p.bytes() {
            return Err(Error::Format(format!("{name}: {e} experts of [{n}, {k}] in {} bytes, type {dtype}", t.nbytes)));
        }
        projs[i] = p;
        where_[i] = (t.shard, t.start, p.bytes());
        at += p.bytes();
    }
    let [g, u, d] = projs;
    if (g.k, g.n) != (DIM, INTER) || (u.k, u.n) != (DIM, INTER) || (d.k, d.n) != (INTER, DIM) {
        return Err(Error::Format(format!("{prefix}: GGUF experts of {}x{} / {}x{}, expected {DIM}x{INTER}", g.k, g.n, d.k, d.n)));
    }
    Ok((projs, where_))
}

/// An EXL3 checkpoint's record parts for `layer` (each `(suffix, dtype, bytes)`, in record order) and their layout, from
/// its expert 0 (every expert of the layer is then held to the same). The parts lie in the record as expert 0's lie in
/// the checkpoint, so an expert its writer kept together is one read: a writer that put each projection's `suh`,
/// `svh`, `mul1` and `trellis` in that order, laid out as `mul1` first, was nine reads (three of them a 4-byte value, each
/// a block of the drive's own).
fn exl3_parts(idx: &StIndex, prefix: &str) -> Result<(Vec<(String, Dtype, usize)>, [Exl3Proj; 3])> {
    let mut projs = Vec::new();
    // (which projection, which part, its suffix, dtype and bytes, and where expert 0's lies)
    let mut all = Vec::new();
    for (i, w) in ["w1", "w2", "w3"].into_iter().enumerate() {
        let name = format!("{prefix}.experts.0.{w}.trellis");
        let t = idx.info(&name)?;
        let [kt, nt, tw] = t.shape[..] else {
            return Err(Error::Format(format!("{name}: expected [k/16, n/16, words], got {:?}", t.shape)));
        };
        let (k, n, trellis) = (kt * 16, nt * 16, kt * nt * tw * 2);
        projs.push(Exl3Proj { suh: 0, svh: 0, mul1: 0, trellis: 0, k, n, tile_words: tw });
        for (part, dtype, bytes) in [("mul1", Dtype::I32, 4), ("suh", Dtype::F16, 2 * k), ("svh", Dtype::F16, 2 * n), ("trellis", Dtype::I16, trellis)] {
            let at = idx.info(&format!("{prefix}.experts.0.{w}.{part}"))?;
            all.push((i, part, format!("{w}.{part}"), dtype, bytes, (at.shard, at.start)));
        }
    }
    all.sort_by_key(|a| a.5);
    let mut parts = Vec::new();
    let mut at = 0usize;
    for (i, part, suffix, dtype, bytes, _) in all {
        let p = &mut projs[i];
        match part {
            "mul1" => p.mul1 = at,
            "suh" => p.suh = at,
            "svh" => p.svh = at,
            _ => p.trellis = at,
        }
        parts.push((suffix, dtype, bytes));
        at += bytes;
    }
    let [w1, w2, w3] = projs[..] else { unreachable!("three projections") };
    if (w1.k, w1.n) != (DIM, INTER) || (w3.k, w3.n) != (DIM, INTER) || (w2.k, w2.n) != (INTER, DIM) {
        return Err(Error::Format(format!("{prefix}: EXL3 experts of {}x{} / {}x{}, expected {DIM}x{INTER}", w1.k, w1.n, w2.k, w2.n)));
    }
    Ok((parts, [w1, w3, w2]))
}

/// One contiguous file range landing at `dst_off` inside the record.
#[derive(Clone, Copy, Debug)]
struct Run {
    shard: u32,
    file_off: u64,
    dst_off: usize,
    len: usize,
}

/// `WeightStore` over the routed experts of a safetensors checkpoint.
pub struct SafetensorsExpertStore {
    files: Vec<ReadHandles>,
    direct: bool,
    layers: u32,
    experts: u32,
    /// Runs of expert `(l, e)` are `runs[starts[i]..starts[i + 1]]`, i = l * experts + e.
    runs: Vec<Run>,
    starts: Vec<u32>,
    /// Scratch for direct reads, one per concurrent fetch (checked out, never shared).
    scratch: Mutex<Vec<AlignedScratch>>,
    /// What a record holds.
    format: ExpertFormat,
}

impl SafetensorsExpertStore {
    /// Index experts `layers.{0..layers}.ffn.experts.{0..experts}` of the
    /// checkpoint. `direct` asks for page-cache-bypassing reads (see `io`).
    pub fn open(idx: &StIndex, layers: u32, experts: u32, direct: bool) -> Result<Self> {
        Self::open_named(idx, layers, experts, direct, &|l| format!("layers.{l}.ffn"))
    }

    /// [`Self::open`] of experts `<prefix(l)>.experts.{0..experts}` for `l` in `0..layers` (DSpark's drafter's,
    /// `mtp.<l>.ffn`).
    pub fn open_named(idx: &StIndex, layers: u32, experts: u32, direct: bool, prefix: &dyn Fn(u32) -> String) -> Result<Self> {
        let mut runs: Vec<Run> = Vec::new();
        let mut starts = Vec::with_capacity((layers * experts) as usize + 1);
        // A GGUF keeps each layer's experts a tensor a projection (`ExpertFormat::Gguf`): an expert's three slices.
        if matches!(idx.get(&format!("{}.experts.w1", prefix(0))).map(|t| t.dtype), Some(Dtype::Ggml(_))) {
            let mut layouts = Vec::with_capacity(layers as usize);
            for l in 0..layers {
                let (layout, tensors) = gguf_parts(idx, &prefix(l), experts)?;
                for e in 0..experts as u64 {
                    starts.push(runs.len() as u32);
                    for (p, &(shard, start, each)) in layout.iter().zip(&tensors) {
                        runs.push(Run { shard: shard as u32, file_off: start + e * each as u64, dst_off: p.at, len: each });
                    }
                }
                layouts.push(layout);
            }
            starts.push(runs.len() as u32);
            let bytes = layouts.iter().map(ExpertFormat::gguf_record_bytes).max().unwrap_or(0);
            return Self::with_runs(idx, layers, experts, direct, runs, starts, ExpertFormat::Gguf { layers: layouts, bytes });
        }
        // An EXL3 checkpoint stores each projection as its trellis and transforms (`ExpertFormat::Exl3`).
        let exl3 = idx.get(&format!("{}.experts.0.w1.trellis", prefix(0))).is_some();
        let mut layouts = Vec::new();
        for l in 0..layers {
            let parts: Vec<(String, Dtype, usize)> = if exl3 {
                let (parts, layout) = exl3_parts(idx, &prefix(l))?;
                layouts.push(layout);
                parts
            } else {
                PARTS.iter().map(|&(suffix, dtype, bytes)| (suffix.to_string(), dtype, bytes)).collect()
            };
            for e in 0..experts {
                let first_run = runs.len();
                starts.push(first_run as u32);
                let mut dst_off = 0;
                for (suffix, dtype, bytes) in parts.iter().map(|(s, d, b)| (s.as_str(), *d, *b)) {
                    let name = format!("{}.experts.{e}.{suffix}", prefix(l));
                    let t = idx.info(&name)?;
                    if t.dtype != dtype || t.nbytes as usize != bytes {
                        return Err(Error::Format(format!(
                            "{name}: {:?} x {} bytes, expected {dtype:?} x {bytes}",
                            t.dtype, t.nbytes
                        )));
                    }
                    let run = Run { shard: t.shard as u32, file_off: t.start, dst_off, len: bytes };
                    // extend this expert's previous run when the part follows it in the same file
                    let own_prev = if runs.len() > first_run { runs.last_mut() } else { None };
                    match own_prev {
                        Some(prev)
                            if prev.shard == run.shard
                                && prev.file_off + prev.len as u64 == run.file_off
                                && prev.dst_off + prev.len == run.dst_off =>
                        {
                            prev.len += run.len
                        }
                        _ => runs.push(run),
                    }
                    dst_off += bytes;
                }
            }
        }
        starts.push(runs.len() as u32);
        let format = if exl3 {
            let bytes = layouts.iter().map(|[g, u, d]| [g, u, d].iter().map(|p| p.trellis + p.k / 16 * (p.n / 16) * p.tile_words * 2).max().unwrap_or(0)).max().unwrap_or(0);
            ExpertFormat::Exl3 { layers: layouts, bytes }
        } else {
            ExpertFormat::Fp4
        };
        Self::with_runs(idx, layers, experts, direct, runs, starts, format)
    }

    /// The store of `runs` (each expert's, from `starts`) over `idx`'s files, its records as `format` says.
    fn with_runs(idx: &StIndex, layers: u32, experts: u32, direct: bool, runs: Vec<Run>, starts: Vec<u32>, format: ExpertFormat) -> Result<Self> {
        let mut files = Vec::with_capacity(idx.shard_count());
        let mut all_direct = direct;
        // Each GGUF layer keeps hundreds of experts in the same shard. Four independent
        // handles let the warm-up and prompt readers overlap their reads on Windows.
        let readers = if matches!(format, ExpertFormat::Gguf { .. }) { 4 } else { 1 };
        for i in 0..idx.shard_count() {
            let (f, d) = ReadHandles::open(idx.shard_path(i), direct, readers)?;
            all_direct &= d;
            files.push(f);
        }
        Ok(SafetensorsExpertStore {
            files,
            direct: all_direct,
            layers,
            experts,
            runs,
            starts,
            scratch: Mutex::new(Vec::new()),
            format,
        })
    }

    /// What its records hold.
    pub fn format(&self) -> &ExpertFormat {
        &self.format
    }

    /// Positioned reads per expert (2 for the DeepSeek-V4.1 checkpoints).
    pub fn reads_per_expert(&self, layer: u32, expert: u32) -> usize {
        let i = (layer * self.experts + expert) as usize;
        (self.starts[i + 1] - self.starts[i]) as usize
    }

    /// Open the checkpoint directory and index all 40 x 384 routed experts.
    pub fn open_dir(dir: &Path, direct: bool) -> Result<Self> {
        Self::open(&StIndex::open(dir)?, 40, 384, direct)
    }
}

impl WeightStore for SafetensorsExpertStore {
    fn record_bytes(&self) -> usize {
        self.format.record_bytes()
    }

    fn shape(&self) -> (u32, u32) {
        (self.layers, self.experts)
    }

    fn fetch(&self, layer: u32, expert: u32, dst: &mut [u8]) -> Result<()> {
        if layer >= self.layers || expert >= self.experts {
            return Err(Error::Arg(format!("expert ({layer}, {expert}) out of range")));
        }
        let i = (layer * self.experts + expert) as usize;
        let runs = &self.runs[self.starts[i] as usize..self.starts[i + 1] as usize];
        let need = match &self.format {
            ExpertFormat::Gguf { layers, .. } => ExpertFormat::gguf_record_bytes(&layers[layer as usize]),
            other => other.record_bytes(),
        };
        if dst.len() != need && dst.len() != self.format.record_bytes() {
            return Err(Error::Arg(format!("record buffer is {} bytes, need {need}", dst.len())));
        }
        let ctx = |e: std::io::Error| Error::Io(std::io::Error::new(e.kind(), format!("expert ({layer}, {expert}): {e}")));
        if self.direct {
            let mut scratch = self.scratch.lock().unwrap_or_else(|p| p.into_inner()).pop().unwrap_or_default();
            let res = runs.iter().try_for_each(|r| {
                read_direct(self.files[r.shard as usize].reader(), &mut dst[r.dst_off..r.dst_off + r.len], r.file_off, &mut scratch)
            });
            self.scratch.lock().unwrap_or_else(|p| p.into_inner()).push(scratch);
            res.map_err(ctx)
        } else {
            runs.iter()
                .try_for_each(|r| read_exact_at(self.files[r.shard as usize].reader(), &mut dst[r.dst_off..r.dst_off + r.len], r.file_off))
                .map_err(ctx)
        }
    }

    fn direct_io(&self) -> bool {
        self.direct
    }
}

/// `y[t][r] = sum_k x[t][k] * dequant(w)[r, k]` for one packed-fp4 matrix
/// `[rows, k]` with per-32 e8m0 scales and `x` holding `nt` rows (already
/// fake-quantized). Each weight row is decoded once for all `nt` tokens;
/// every dot product runs in the same order whatever `nt` is, so batching
/// never changes a result. Output rows are split across threads.
fn fp4_matmul(x: &[f32], nt: usize, w: &[u8], s: &[u8], rows: usize, k: usize) -> Vec<f32> {
    debug_assert_eq!(w.len(), rows * k / 2);
    debug_assert_eq!(s.len(), rows * k / BLOCK);
    debug_assert_eq!(x.len(), nt * k);
    let mut yt = vec![0.0f32; rows * nt]; // [rows][nt] so each thread owns a contiguous run
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(rows);
    let per = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        for (t, out) in yt.chunks_mut(per * nt).enumerate() {
            scope.spawn(move || {
                let mut row = vec![0.0f32; k];
                for (j, yr) in out.chunks_mut(nt).enumerate() {
                    let r = t * per + j;
                    let wrow = &w[r * k / 2..(r + 1) * k / 2];
                    for (i, &byte) in wrow.iter().enumerate() {
                        row[2 * i] = FP4_VALUES[(byte & 0x0f) as usize];
                        row[2 * i + 1] = FP4_VALUES[(byte >> 4) as usize];
                    }
                    let srow = &s[r * k / BLOCK..(r + 1) * k / BLOCK];
                    for (tok, yv) in yr.iter_mut().enumerate() {
                        let xr = &x[tok * k..(tok + 1) * k];
                        let mut acc = 0.0f32;
                        for (b, &sb) in srow.iter().enumerate() {
                            let (xb, wb) = (&xr[b * BLOCK..(b + 1) * BLOCK], &row[b * BLOCK..(b + 1) * BLOCK]);
                            let mut part = 0.0f32;
                            for i in 0..BLOCK / 2 {
                                part += xb[2 * i] * wb[2 * i] + xb[2 * i + 1] * wb[2 * i + 1];
                            }
                            acc += part * e8m0_to_f32(sb);
                        }
                        *yv = acc;
                    }
                }
            });
        }
    });
    let mut y = vec![0.0f32; nt * rows];
    for r in 0..rows {
        for tok in 0..nt {
            y[tok * rows + r] = yt[r * nt + tok];
        }
    }
    y
}

/// One routed expert on one token, as the reference `Expert.forward`:
/// fp8-quantized input, fp4 w1/w3 with outputs rounded to bf16, SwiGLU with
/// the training clamps (up to +-limit, gate from above), optional route
/// weight, bf16 round, fp8-quantized again for w2, output rounded to bf16.
/// `x` is the bf16 activation (as f32 values); `record` is a fetched record.
pub fn expert_forward(record: &[u8], x: &[f32], route_weight: Option<f32>, swiglu_limit: f32) -> Vec<f32> {
    expert_forward_batch(record, x, route_weight.as_ref().map(std::slice::from_ref), swiglu_limit)
}

/// [`expert_forward`] for every row of `x` (`[nt, DIM]`) at once, reading the
/// record once; `route_weights` has one weight per row. Identical results.
pub fn expert_forward_batch(record: &[u8], x: &[f32], route_weights: Option<&[f32]>, swiglu_limit: f32) -> Vec<f32> {
    assert_eq!(record.len(), RECORD_BYTES);
    assert_eq!(x.len() % DIM, 0);
    let nt = x.len() / DIM;
    if let Some(w) = route_weights {
        assert_eq!(w.len(), nt);
    }
    let xq = fake_quant_fp8(x, BLOCK);
    let gate = fp4_matmul(&xq, nt, &record[W1], &record[S1], INTER, DIM);
    let up = fp4_matmul(&xq, nt, &record[W3], &record[S3], INTER, DIM);
    let hq = fake_quant_fp8(&swiglu(&gate, &up, route_weights, swiglu_limit), BLOCK);
    fp4_matmul(&hq, nt, &record[W2], &record[S2], DIM, INTER).into_iter().map(to_bf16).collect()
}

/// [`expert_forward_batch`] on the caller's thread through a row kernel (the model's: `simd`'s SIMD one where
/// a caller chose it for this CPU), a row of `x` at a time: each output row is summed in [`expert_forward`]'s order, so the same
/// bits. For a prompt's experts of a few rows, many of them computed at once on a pool's threads:
/// `expert_forward_batch` starts a thread a core for each of its three matrices, under workers that already fill
/// the cores, and decodes each weight through a table one at a time (a 91-token prompt's 7,200 experts on the CPU
/// took 22 s that way).
pub fn expert_forward_rows(kernel: crate::dsv41::cpu_experts::RowKernel, record: &[u8], x: &[f32], route_weights: Option<&[f32]>, swiglu_limit: f32) -> Vec<f32> {
    assert_eq!(record.len(), RECORD_BYTES);
    assert_eq!(x.len() % DIM, 0);
    let nt = x.len() / DIM;
    if let Some(w) = route_weights {
        assert_eq!(w.len(), nt);
    }
    let (mut gate, mut up, mut y) = (vec![0.0f32; INTER], vec![0.0f32; INTER], vec![0.0f32; DIM]);
    let mut out = Vec::with_capacity(nt * DIM);
    for t in 0..nt {
        let xq = fake_quant_fp8(&x[t * DIM..(t + 1) * DIM], BLOCK);
        kernel(&xq, &record[W1], &record[S1], DIM, 0, &mut gate);
        kernel(&xq, &record[W3], &record[S3], DIM, 0, &mut up);
        let hq = fake_quant_fp8(&swiglu(&gate, &up, route_weights.map(|w| &w[t..t + 1]), swiglu_limit), BLOCK);
        kernel(&hq, &record[W2], &record[S2], INTER, 0, &mut y);
        out.extend(y.iter().map(|&v| to_bf16(v)));
    }
    out
}

/// [`expert_forward_batch`] on the caller's thread through a tokens kernel (the model's: `simd`'s SIMD one where
/// a caller chose it for this CPU): the record read once for all the rows of `x`, each sum in [`expert_forward`]'s
/// order, so the same bits. For a prompt's experts, many of them computed at once on workers that fill the cores:
/// [`expert_forward_rows`] read the record once a row (an expert of 13 tokens streamed 245 MB, and 3,500 such on
/// every core took 16 s, the cores waiting for memory).
pub fn expert_forward_tokens(kernel: crate::dsv41::cpu_experts::TokensKernel, record: &[u8], x: &[f32], route_weights: Option<&[f32]>, swiglu_limit: f32) -> Vec<f32> {
    assert_eq!(record.len(), RECORD_BYTES);
    assert_eq!(x.len() % DIM, 0);
    let nt = x.len() / DIM;
    if let Some(w) = route_weights {
        assert_eq!(w.len(), nt);
    }
    if nt == 0 {
        return Vec::new();
    }
    let xq = fake_quant_fp8(x, BLOCK);
    let (mut gate, mut up, mut y) = (vec![0.0f32; nt * INTER], vec![0.0f32; nt * INTER], vec![0.0f32; nt * DIM]);
    kernel(&xq, nt, &record[W1], &record[S1], DIM, 0, &mut gate);
    kernel(&xq, nt, &record[W3], &record[S3], DIM, 0, &mut up);
    let hq = fake_quant_fp8(&swiglu(&gate, &up, route_weights, swiglu_limit), BLOCK);
    kernel(&hq, nt, &record[W2], &record[S2], INTER, 0, &mut y);
    for v in y.iter_mut() {
        *v = to_bf16(*v);
    }
    y
}

/// The middle of [`expert_forward_batch`]: from the gate and up sums (`[rows, INTER]`, f32) to the activation the down
/// projection takes (before its fp8 quantization): each rounded to bf16, clamped, `silu(gate) * up`, times the row's
/// routing weight, rounded again.
pub fn swiglu(gate: &[f32], up: &[f32], route_weights: Option<&[f32]>, swiglu_limit: f32) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .enumerate()
        .map(|(i, (&g, &u))| {
            let (mut g, mut u) = (to_bf16(g), to_bf16(u));
            if swiglu_limit > 0.0 {
                u = u.clamp(-swiglu_limit, swiglu_limit);
                g = g.min(swiglu_limit);
            }
            let mut v = g / (1.0 + (-g).exp()) * u;
            if let Some(w) = route_weights {
                v *= w[i / INTER];
            }
            to_bf16(v)
        })
        .collect()
}

/// One expert's share of a prompt for an [`ExpertsKernel`]: which expert of the layer, its record, its tokens' rows
/// (`[rows, DIM]`) and their routing weights.
pub struct ExpertJob<'a> {
    pub expert: u32,
    pub record: &'a [u8],
    pub x: &'a [f32],
    pub weights: &'a [f32],
}

/// A displaced device record. Where the card can send its original bytes back,
/// `restore` finishes that transfer on the refill thread, off the decode path.
pub struct Evicted {
    pub layer: u32,
    pub expert: u32,
    pub restore: Option<Box<dyn FnOnce(&mut [u8]) -> bool + Send>>,
}

/// A prompt's input already uploaded for all the experts of one layer.
/// Each list of indices names the original tokens for a job, in order.
/// Only singleton jobs still carry their host row for the decode kernels.
pub trait IndexedExperts: Sync {
    /// When true, both methods return two already-weighted bf16 values per
    /// f32 word (low half first). Only the final expert sum interprets them.
    fn packed_outputs(&self) -> bool {
        false
    }

    fn forward(&self, jobs: &[ExpertJob<'_>], rows: &[&[usize]], limit: f32) -> Vec<Vec<f32>>;
    fn forward_held(&self, jobs: &[(u32, &[f32], &[f32])], rows: &[&[usize]], limit: f32) -> Vec<Vec<f32>>;
}

/// [`expert_forward_batch`] for several experts at once, their matmuls made elsewhere (a GPU's): each job's output,
/// `[rows, DIM]`, in order. It quantizes the activations and takes the SwiGLU as [`expert_forward_batch`] does (with
/// `fake_quant_fp8` and [`swiglu`]), so only the sums are made there.
pub trait ExpertsKernel: Send + Sync {
    /// Share an activation matrix across the layer's batches where every
    /// eligible device can use it. Otherwise gather each job on the host.
    fn indexed_prompt(&self, _layer: u32, _x: &[f32]) -> Option<Box<dyn IndexedExperts + '_>> {
        None
    }

    /// `layer`'s experts `jobs` (an EXL3 checkpoint's records are laid out a layer's way).
    fn forward(&self, layer: u32, jobs: &[ExpertJob<'_>], swiglu_limit: f32) -> Vec<Vec<f32>>;

    /// Which of a layer's `experts`, each used by `tokens[i]` of a pass's tokens, the device keeps (their records
    /// resident there, so nobody need read them): [`Self::forward_held`] computes those. Every use counts toward what
    /// it keeps, held or not. By default it keeps none.
    fn holds(&self, layer: u32, experts: &[u32], tokens: &[usize]) -> Vec<bool> {
        let _ = (layer, tokens);
        vec![false; experts.len()]
    }

    /// [`Self::forward`] for experts it holds, `(expert, x, weights)` each, from their resident records.
    fn forward_held(&self, layer: u32, jobs: &[(u32, &[f32], &[f32])], swiglu_limit: f32) -> Vec<Vec<f32>> {
        let _ = (layer, jobs, swiglu_limit);
        panic!("this experts kernel holds no experts")
    }

    /// [`Self::forward_held`] begun: what is left of it is the closure's to finish, and what the caller does before
    /// it calls that runs beside the device's work (a decode step's experts on the CPU, with no thread started for
    /// the device). By default nothing is begun and the closure makes it all.
    fn begin_held<'a>(&'a self, layer: u32, jobs: &[(u32, &[f32], &[f32])], swiglu_limit: f32) -> Box<dyn FnOnce() -> Vec<Vec<f32>> + 'a> {
        let owned: Vec<(u32, Vec<f32>, Vec<f32>)> = jobs.iter().map(|(e, x, w)| (*e, x.to_vec(), w.to_vec())).collect();
        Box::new(move || {
            let jobs: Vec<(u32, &[f32], &[f32])> = owned.iter().map(|(e, x, w)| (*e, &x[..], &w[..])).collect();
            self.forward_held(layer, &jobs, swiglu_limit)
        })
    }

    /// The order to read a layer's `experts` in before its router has chosen (a prompt's, while its attention runs):
    /// those it holds left out, the rest most used first. By default all of them, by id.
    fn prefetch_order(&self, layer: u32, experts: u32) -> Vec<u32> {
        let _ = layer;
        (0..experts).collect()
    }

    /// Records a decode step has just read for experts it did not hold: it keeps any used more often than what it
    /// would replace, and says which, so the caller can drop its own copies (each tier then holds what the other does
    /// not).
    fn offer(&self, layer: u32, records: &[(u32, &[u8])]) -> Vec<u32> {
        let _ = (layer, records);
        Vec::new()
    }

    /// Records it displaced since the last call, for [`crate::dsv41::moe::Experts::settle_tiers`]
    /// to return to RAM. By default none.
    fn evicted(&self) -> Vec<Evicted> {
        Vec::new()
    }

    /// A decode step's experts it does not hold (`jobs`, one row each) made on the host's cores as it would make them
    /// itself, to the bit, each output weighted as [`Self::forward`]'s: where the host does it quicker than it takes
    /// their records in. None where it does not, and the caller sends them to [`Self::forward`].
    fn forward_here(&self, layer: u32, jobs: &[ExpertJob<'_>], swiglu_limit: f32) -> Option<Vec<Vec<f32>>> {
        let _ = (layer, jobs, swiglu_limit);
        None
    }

    /// Records of experts a step made on the host ([`Self::forward_here`]): it may take some in, used enough, off the
    /// steps' path (RAM then lets them go: [`Self::taken`]). By default it takes none.
    fn consider(&self, layer: u32, records: &[(u32, std::sync::Arc<Vec<u8>>)]) {
        let _ = (layer, records);
    }

    /// The experts it took in off the steps' path ([`Self::consider`]) since it was last asked: RAM may let them go.
    fn taken(&self) -> Vec<(u32, u32)> {
        Vec::new()
    }

    /// Whether it holds `layer`'s `expert` now (not counted as a use, as [`Self::holds`] counts one).
    fn keeps(&self, layer: u32, expert: u32) -> bool {
        let _ = (layer, expert);
        false
    }

    /// Itself, as a device program's steps take it, where it makes `layer`'s held experts in the router's own call
    /// ([`crate::dsv41::linear::Step::Candidates`] and `Held`: the layer's experts held in one place beside its
    /// weights); None where it does not.
    fn fused(&self, layer: u32) -> Option<&dyn std::any::Any> {
        let _ = layer;
        None
    }

    /// `n` of `layer`'s held experts a step made in the router's call (counted as those it makes itself are).
    fn took_fused(&self, layer: u32, n: usize) {
        let _ = (layer, n);
    }

    /// Whether `layer`'s `expert` is where the router's call makes it ([`Self::fused`]) now.
    fn in_fused(&self, layer: u32, expert: u32) -> bool {
        let _ = (layer, expert);
        false
    }

    /// A forward pass of `tokens` tokens has ended: after a prompt it may take in the experts the prompt used most
    /// (from `cache`, the RAM tier, never from the drive), after a decode step age what it counts.
    fn pass_done(&self, tokens: usize, cache: &oaiy_engine::ecache::Ecache, store: &dyn WeightStore) {
        let _ = (tokens, cache, store);
    }
}
