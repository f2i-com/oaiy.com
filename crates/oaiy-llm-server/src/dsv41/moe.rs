//! MoE: router, routed experts through the expert cache, shared expert
//! (reference `Gate`, `Expert`, `MoE`).
//!
//! Routing: `sqrt(softplus(x . W_gate))`; the correction bias picks the top
//! 6 but the weights come from the unbiased scores, normalized and scaled by
//! `route_scale`. Outputs accumulate in f32 in ascending expert id order
//! (the reference's loop order), then the shared expert, then one bf16 round.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};

use oaiy_engine::ecache::{Ecache, HostLease};
use oaiy_engine::store::WeightStore;
use oaiy_engine::{Error, Result};
use rayon::prelude::*;

use crate::dsv41::config::Config;
use crate::dsv41::expert::Evicted;
use crate::dsv41::formats::to_bf16;
use crate::dsv41::linear::{load_vec, Out, Weight};
use crate::dsv41::ops::{silu, softplus};
use crate::dsv41::safetensors::StIndex;

/// Where routed expert records come from: a store behind a bounded cache.
pub struct Experts {
    pub store: Arc<dyn WeightStore>,
    pub cache: Arc<Ecache>,
    /// What reads the experts a GPU let go of back into `cache` ([`Self::settle_tiers`]).
    pub refill: Refill,
    /// Workers for a decode step's routed experts, all of a token's at once (the same results as one at a time);
    /// none: one after another on the caller's thread.
    pub pool: Option<crate::dsv41::cpu_experts::CpuExperts>,
    /// Where a prompt's busy experts (those [`GPU_MIN_ROWS`] or more of its tokens chose) have their matmuls made, a
    /// group of [`GPU_GROUP`] a call: a GPU's (`crate::dsv41::expert::ExpertsKernel`). None: all on the CPU.
    pub gpu: Option<Arc<dyn crate::dsv41::expert::ExpertsKernel>>,
    /// The row kernel a prompt's experts on the CPU run through (`pool`'s is its own): the portable one unless a
    /// caller chose this CPU's ([`crate::dsv41::model::Model::set_expert_row_kernel`]).
    pub kernel: crate::dsv41::cpu_experts::RowKernel,
    /// The kernel a prompt's experts on the CPU run through, all of an expert's tokens at once: the portable one
    /// unless a caller chose this CPU's ([`crate::dsv41::model::Model::set_expert_tokens_kernel`]).
    pub tokens: crate::dsv41::cpu_experts::TokensKernel,
    /// Every routed expert's uses of late: what the tiers are ordered by.
    pub uses: Uses,
    /// What a record holds: the original's fp4, or an EXL3 checkpoint's projections (run by `exl3_experts`).
    pub format: crate::dsv41::expert::ExpertFormat,
}

/// [`Experts::settle_tiers`] returns device records and reads from the drive on independent
/// workers. A slow file read must not hold up the return of a card's staging buffers. Each
/// worker starts on first use and finishes when its owner drops the sender.
#[derive(Default)]
pub struct Refill {
    drive: RefillWorker,
    device: RefillWorker,
}

impl Refill {
    fn send(&self, picks: Vec<Evicted>, cache: &Arc<Ecache>, store: &Arc<dyn WeightStore>, gpu: &Arc<dyn crate::dsv41::expert::ExpertsKernel>) {
        let (copies, reads) = picks.into_iter().partition(|p| p.restore.is_some());
        self.device.send(copies, cache, store, gpu);
        self.drive.send(reads, cache, store, gpu);
    }
}

#[derive(Default)]
struct RefillWorker {
    tx: Mutex<Option<mpsc::Sender<Vec<Evicted>>>>,
}

impl RefillWorker {
    fn send(&self, picks: Vec<Evicted>, cache: &Arc<Ecache>, store: &Arc<dyn WeightStore>, gpu: &Arc<dyn crate::dsv41::expert::ExpertsKernel>) {
        if picks.is_empty() {
            return;
        }
        let mut tx = self.tx.lock().unwrap_or_else(|p| p.into_inner());
        if tx.is_none() {
            let (sender, rx) = mpsc::channel::<Vec<Evicted>>();
            let (cache, store, gpu) = (Arc::clone(cache), Arc::clone(store), Arc::clone(gpu));
            let spawned = std::thread::Builder::new().name("oaiy-expert-refill".into()).spawn(move || {
                while let Ok(picks) = rx.recv() {
                    for Evicted { layer, expert: e, restore } in picks {
                        if !cache.can_fit(layer) || cache.probe(layer, e) || gpu.keeps(layer, e) {
                            continue;
                        }
                        // the lease dropped at once: a leased record is never evicted
                        let _ = cache.acquire_or_restore(layer, e, store.as_ref(), |dst| restore.is_some_and(|copy| copy(dst)));
                    }
                }
            });
            if spawned.is_err() {
                return;
            }
            *tx = Some(sender);
        }
        if let Some(t) = tx.as_ref() {
            let _ = t.send(picks);
        }
    }
}

/// Decode steps after which every expert's count of uses halves ([`Uses`], and the RAM cache's own counts with
/// them): some two or three replies. Unaged, an expert a long conversation used ten thousand times would outrank, for
/// as long again, one a new subject uses at every step.
pub const USES_AGE_STEPS: u64 = 512;

/// Every routed expert's uses of late, whatever tier holds it: one for each call that routed to it (a decode step,
/// or a prompt's pass), halved every [`USES_AGE_STEPS`] decode steps. The model's 15,360 experts fit no computer's
/// memory whole, so where each lives is decided by this: the most used where they are computed quickest (a GPU's
/// memory, where there is one), the next in RAM, the rest on the drive. It is also what a usage profile keeps from
/// one run to the next, so a start-up reads the experts in that order.
pub struct Uses {
    counts: std::sync::Mutex<Vec<u32>>,
    per_layer: usize,
    decoded: std::sync::atomic::AtomicU64,
}

impl Uses {
    pub fn new(layers: usize, per_layer: usize) -> Uses {
        Uses { counts: std::sync::Mutex::new(vec![0; layers * per_layer]), per_layer, decoded: std::sync::atomic::AtomicU64::new(0) }
    }

    fn held(&self) -> std::sync::MutexGuard<'_, Vec<u32>> {
        self.counts.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Where `(layer, expert)`'s count is, if it is one of a layer's experts.
    fn at(&self, layer: u32, expert: u32) -> Option<usize> {
        ((expert as usize) < self.per_layer).then(|| layer as usize * self.per_layer + expert as usize)
    }

    /// A call routed to `experts` of `layer`.
    pub fn add(&self, layer: u32, experts: &[u32]) {
        let mut counts = self.held();
        for &e in experts {
            if let Some(n) = self.at(layer, e).and_then(|i| counts.get_mut(i)) {
                *n = n.saturating_add(1);
            }
        }
    }

    pub fn of(&self, layer: u32, expert: u32) -> u32 {
        self.at(layer, expert).and_then(|i| self.held().get(i).copied()).unwrap_or(0)
    }

    /// `(layers, experts a layer)`.
    pub fn shape(&self) -> (usize, usize) {
        (self.held().len() / self.per_layer.max(1), self.per_layer)
    }

    /// Every count, layer by layer (`layer * experts a layer + expert`).
    pub fn counts(&self) -> Vec<u32> {
        self.held().clone()
    }

    /// Start from `counts` (another run's, by [`Self::counts`]); false, and nothing changed, if they are not this
    /// model's shape.
    pub fn seed(&self, counts: &[u32]) -> bool {
        let mut held = self.held();
        if counts.len() != held.len() {
            return false;
        }
        held.copy_from_slice(counts);
        true
    }

    /// The experts in the order a start-up should read them: the most used first, and of equals every layer's expert
    /// `e` before any layer's `e + 1` (a step uses each layer's alike).
    pub fn order(&self) -> Vec<(u32, u32)> {
        let counts = self.held();
        let layers = counts.len() / self.per_layer.max(1);
        let mut order: Vec<(u32, u32)> = (0..counts.len()).map(|i| ((i % layers) as u32, (i / layers) as u32)).collect();
        order.sort_by_key(|&(layer, expert)| std::cmp::Reverse(counts[layer as usize * self.per_layer + expert as usize]));
        order
    }

    /// A decode step is done: whether the counts were halved for it.
    pub fn step(&self) -> bool {
        if (self.decoded.fetch_add(1, Ordering::Relaxed) + 1) % USES_AGE_STEPS != 0 {
            return false;
        }
        for n in self.held().iter_mut() {
            *n /= 2;
        }
        true
    }
}

/// Tokens a pass needs before its layers' experts are read while their attention runs: a prompt this long uses most of
/// every layer's experts (a 2,000-token one, 80% of them), and the drive is idle otherwise; a shorter pass would fill
/// the cache with experts it does not use.
pub const PREFETCH_TOKENS: usize = 256;

impl Experts {
    /// Read `layer`'s routed experts into the RAM cache until `stop` (its router has chosen): those not cached already,
    /// in the order the GPU's kernel gives (what it holds left out), on [`READERS`] threads. A record its MoE then asks
    /// for is a hit, or, still being read, waited for rather than read again.
    pub fn prefetch(&self, layer: u32, experts: u32, stop: &std::sync::atomic::AtomicBool) {
        let order: Vec<u32> = match &self.gpu {
            Some(g) => g.prefetch_order(layer, experts),
            None => (0..experts).collect(),
        };
        let order: Vec<u32> = order.into_iter().filter(|&e| !self.cache.probe(layer, e)).collect();
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..READERS.min(order.len()) {
                scope.spawn(|| {
                    while !stop.load(Ordering::Relaxed) {
                        let Some(&e) = order.get(next.fetch_add(1, Ordering::Relaxed)) else { break };
                        // the lease dropped at once: a leased record is never evicted
                        let _ = self.cache.acquire(layer, e, self.store.as_ref());
                    }
                });
            }
        });
    }

    /// Release RAM copies the GPU took and put displaced records back in RAM. For GGUF,
    /// do this after each layer so the device can reuse its readback buffers. Where the
    /// device cannot return the original bytes, refill from the drive in the background.
    /// Skip records that are already back in either tier or would displace another.
    pub fn settle_tiers(&self) {
        let Some(gpu) = &self.gpu else { return };
        for (layer, e) in gpu.taken() {
            self.cache.remove(layer, e);
        }
        let evicted = gpu.evicted();
        if !evicted.is_empty() {
            self.refill.send(evicted, &self.cache, &self.store, gpu);
        }
    }

    /// Read `picks` (`(layer, expert)` each) into the RAM cache on [`READERS`] threads: the drive read ahead of the
    /// steps that will ask for them. One already there is left as it is.
    pub fn warm(&self, picks: &[(u32, u32)]) {
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..READERS.min(picks.len()) {
                scope.spawn(|| {
                    while let Some(&(layer, e)) = picks.get(next.fetch_add(1, Ordering::Relaxed)) {
                        if !self.cache.probe(layer, e) {
                            // the lease dropped at once: a leased record is never evicted
                            let _ = self.cache.acquire(layer, e, self.store.as_ref());
                        }
                    }
                });
            }
        });
    }
}

/// Tokens of a prompt an expert needs before a GPU may take it from the CPU's workers (its record's upload is 18.8 MB):
/// with fewer, a worker's matmuls of a few rows are quicker than the copy.
pub const GPU_MIN_ROWS: usize = 8;

/// [`GPU_MIN_ROWS`], or what OAIY_DSV41_GPU_MIN_ROWS says (a measurement's: where the CPU's workers and a card's
/// uploads balance on a machine). An EXL3 checkpoint's experts go to a GPU from one token: the CPU decodes their
/// trellis at milliseconds of every core an expert, slower than its upload. A GGUF's too: the host's decoding sums
/// otherwise than the GPU's.
fn gpu_min_rows(format: &crate::dsv41::expert::ExpertFormat) -> usize {
    static ROWS: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let asked = *ROWS.get_or_init(|| std::env::var("OAIY_DSV41_GPU_MIN_ROWS").ok().and_then(|v| v.parse().ok()));
    asked.unwrap_or(match format {
        crate::dsv41::expert::ExpertFormat::Exl3 { .. } | crate::dsv41::expert::ExpertFormat::Gguf { .. } => 1,
        crate::dsv41::expert::ExpertFormat::Fp4 => GPU_MIN_ROWS,
    })
}
/// Experts a GPU takes in one call: their records' upload bounded (about 600 MB), the matmuls a stage's round trip.
pub const GPU_GROUP: usize = 32;
/// Rows an EXL3 checkpoint's pass may have and its experts still go a decode step's way on a GPU (a draft's check): the
/// cards' experts begun before any record is read, and what is read kept on them as a step's is. A prompt's way read
/// with threads started for each layer and kept nothing, so a check's experts went up again pass after pass.
const FEW_ROWS: usize = 8;
/// Threads reading a layer's expert records from the drive at once.
const READERS: usize = 8;

pub struct Moe {
    layer: u32,
    gate: Weight,
    bias: Vec<f32>,
    /// The correction bias an image's tokens choose their experts by (the checkpoint's `gate.bias_vl`), where the model
    /// reads images ([`Self::set_image_bias`]).
    bias_vl: Option<Vec<f32>>,
    shared: [Weight; 3],
}

impl Moe {
    /// Its dense weights by name (the router and the shared expert), for [`crate::dsv41::model::Model::offload`].
    pub(crate) fn weights_mut(&mut self) -> Vec<(&'static str, &mut Weight)> {
        let [w1, w2, w3] = &mut self.shared;
        vec![("gate", &mut self.gate), ("shared.w1", w1), ("shared.w2", w2), ("shared.w3", w3)]
    }

    /// The router's weight and the shared expert's gate, up and down projections: what a device program makes of the
    /// sublayer's input ([`Self::forward_from`] takes the rest).
    pub(crate) fn router_and_shared(&self) -> [&Weight; 4] {
        [&self.gate, &self.shared[0], &self.shared[2], &self.shared[1]]
    }

    /// The router's correction bias (a score's, as [`route`] takes it).
    pub(crate) fn bias(&self) -> &[f32] {
        &self.bias
    }

    /// The correction bias an image's tokens choose their experts by, where it was read.
    pub(crate) fn image_bias(&self) -> Option<&[f32]> {
        self.bias_vl.as_deref()
    }

    /// The correction bias an image's tokens choose their experts by (`gate.bias_vl`, as long as the text's).
    pub(crate) fn set_image_bias(&mut self, bias_vl: Vec<f32>) -> Result<()> {
        if bias_vl.len() != self.bias.len() {
            return Err(Error::Format(format!("layer {}: an image bias of {} experts, where the router has {}", self.layer, bias_vl.len(), self.bias.len())));
        }
        self.bias_vl = Some(bias_vl);
        Ok(())
    }
}

/// The routed experts a decode step's router call likely picks, that a device program makes beside it where the experts'
/// kernel holds a layer's experts beside its weights ([`crate::dsv41::linear::Step::Candidates`]).
pub(crate) const FUSED_CANDIDATES: usize = 8;

/// A layer's held experts a device made in the router's call ([`crate::dsv41::linear::Step::Held`]): the experts it
/// made and each one's output (`[dim]`, unweighted), as the experts' kernel makes them alone.
pub(crate) struct Fused {
    experts: Vec<u32>,
    outs: Vec<Vec<f32>>,
}

/// A layer's [`Fused`] experts and shared output, computed while the host routes the rest.
pub(crate) type FusedLater<'a> = Box<dyn FnOnce() -> (Fused, Vec<f32>) + 'a>;

impl Fused {
    /// From what the call read back: its `k` candidates' experts then their slots (u32 bits, [`u32::MAX`] where not
    /// held), and their outputs (`[k, d]`).
    pub(crate) fn from_read(ids: &[f32], outs: &[f32], k: usize, d: usize) -> Fused {
        let mut f = Fused { experts: Vec::new(), outs: Vec::new() };
        for r in 0..k {
            if ids[k + r].to_bits() != u32::MAX {
                f.experts.push(ids[r].to_bits());
                f.outs.push(outs[r * d..(r + 1) * d].to_vec());
            }
        }
        f
    }
}

/// The shared expert's activation of every bf16 gate, by the gate's bits: `silu(min(g, limit))` (no limit where it is
/// not positive), [`Moe::shared_forward`]'s to the bit, for a device program's
/// ([`crate::dsv41::linear::Step::SwigluBf16`]). Made once a limit.
pub(crate) fn silu_bf16_table(limit: f32) -> &'static [f32] {
    static MADE: Mutex<Vec<(u32, &'static [f32])>> = Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(&(_, t)) = made.iter().find(|(l, _)| *l == limit.to_bits()) {
        return t;
    }
    let table: Vec<f32> = (0..1u32 << 16)
        .map(|bits| {
            let g = f32::from_bits(bits << 16);
            silu(if limit > 0.0 { g.min(limit) } else { g })
        })
        .collect();
    let table: &'static [f32] = Box::leak(table.into_boxed_slice());
    made.push((limit.to_bits(), table));
    table
}

/// `ids`' records, in order: those `there` (in the RAM tier) taken on this thread, the rest read on up to [`READERS`]
/// threads at once. A decode step's are nearly all there, and a thread started for each cost more than taking it (75 us
/// a layer, 3 ms a token); one alone to read is read here too.
fn read_all(ids: &[u32], there: &dyn Fn(u32) -> bool, acquire: &(dyn Fn(u32) -> Result<HostLease> + Sync)) -> Result<Vec<HostLease>> {
    let missing: Vec<usize> = (0..ids.len()).filter(|&i| !there(ids[i])).collect();
    if missing.len() <= 1 {
        return ids.iter().map(|&e| acquire(e)).collect();
    }
    let readers = READERS.min(missing.len());
    let mut got: Vec<Option<Result<HostLease>>> = (0..ids.len()).map(|_| None).collect();
    std::thread::scope(|scope| {
        let missing = &missing;
        let handles: Vec<_> =
            (0..readers).map(|r| scope.spawn(move || (r..missing.len()).step_by(readers).map(|m| (missing[m], acquire(ids[missing[m]]))).collect::<Vec<_>>())).collect();
        for i in (0..ids.len()).filter(|i| !missing.contains(i)) {
            got[i] = Some(acquire(ids[i]));
        }
        for (i, record) in handles.into_iter().flat_map(|h| h.join().expect("an expert reader panicked")) {
            got[i] = Some(record);
        }
    });
    got.into_iter().map(|record| record.expect("every record asked for")).collect()
}

/// Routed experts one token was sent to, with their weights.
#[derive(Clone, Debug, PartialEq)]
pub struct Route {
    pub experts: Vec<u32>,
    pub weights: Vec<f32>,
}

impl Moe {
    pub fn load(idx: &StIndex, layer: usize) -> Result<Moe> {
        Self::load_named(idx, layer, &format!("layers.{layer}.ffn"))
    }

    /// [`Moe::load`] of the weights named `p.*` (DSpark's drafter's `mtp.<i>.ffn`), `layer` its experts' layer in their
    /// store.
    pub fn load_named(idx: &StIndex, layer: usize, p: &str) -> Result<Moe> {
        Ok(Moe {
            layer: layer as u32,
            gate: Weight::load(idx, &format!("{p}.gate"))?,
            bias: load_vec(idx, &format!("{p}.gate.bias"))?,
            bias_vl: None,
            shared: [
                Weight::load(idx, &format!("{p}.shared_experts.w1"))?,
                Weight::load(idx, &format!("{p}.shared_experts.w2"))?,
                Weight::load(idx, &format!("{p}.shared_experts.w3"))?,
            ],
        })
    }

    /// Router decision for `t` tokens of `x` (`[t, dim]`, bf16 values).
    pub fn route(&self, cfg: &Config, x: &[f32], t: usize) -> Vec<Route> {
        route(cfg, &self.gate.forward(x, t, Out::F32), &self.bias, t)
    }

    /// One row's experts by the router's `logits` as it ranks them (score and correction bias), the `k` most likely
    /// first: a foretelling of a step's experts from logits of another row (OAIY_DSV41_FORETELL).
    pub fn ranked(&self, logits: &[f32], k: usize) -> Vec<u32> {
        let n = self.bias.len();
        let score: Vec<f32> = logits[..n].iter().zip(&self.bias).map(|(&v, b)| softplus(v).sqrt() + b).collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
        order.into_iter().take(k).map(|e| e as u32).collect()
    }
}

/// Routing from the gate's f32 logits (`[t, n_experts]`) and correction bias:
/// the bias picks the top experts, the unbiased `sqrt(softplus)` scores
/// weight them (normalized, times `route_scale`). Ties: lower id first.
pub fn route(cfg: &Config, logits: &[f32], bias: &[f32], t: usize) -> Vec<Route> {
    route_mixed(cfg, logits, bias, None, t)
}

/// [`route`] where image tokens (`image_bias.1[i]`) pick their experts with
/// the vision correction bias `image_bias.0` (the checkpoint's `bias_vl`,
/// the reference `Gate`'s `image_mask` path).
pub fn route_mixed(cfg: &Config, logits: &[f32], bias: &[f32], image_bias: Option<(&[f32], &[bool])>, t: usize) -> Vec<Route> {
    route_rows(logits, bias, image_bias, t, cfg.n_activated_experts, cfg.route_scale)
}

fn route_rows(logits: &[f32], bias: &[f32], image_bias: Option<(&[f32], &[bool])>, t: usize, k: usize, scale: f32) -> Vec<Route> {
    let n = bias.len();
    // Each worker can reuse its score buffer and permutation. Ties are broken
    // by id, so the permutation left by its preceding row cannot change a pick.
    let scratch = || (vec![0.0f32; n], (0..n).collect::<Vec<_>>());
    let select = |(scores, order): &mut (Vec<f32>, Vec<usize>), i: usize| {
        let bias = match image_bias {
            Some((vl, mask)) if mask[i] => vl,
            _ => bias,
        };
        for (score, &logit) in scores.iter_mut().zip(&logits[i * n..(i + 1) * n]) {
            *score = softplus(logit).sqrt();
        }
        select_route(scores, bias, order, k, scale)
    };
    if t >= PARALLEL_ROWS {
        (0..t).into_par_iter().with_min_len(8).map_init(scratch, select).collect()
    } else {
        let mut work = scratch();
        (0..t).map(|i| select(&mut work, i)).collect()
    }
}

/// Only the top six of 384 scores need sorting. The id breaks ties at the
/// cutoff, and sorting those selected keeps the normalization sum in order.
fn select_route(scores: &[f32], bias: &[f32], order: &mut [usize], k: usize, scale: f32) -> Route {
    let cmp = |&a: &usize, &b: &usize| (scores[b] + bias[b]).total_cmp(&(scores[a] + bias[a])).then(a.cmp(&b));
    let chosen = if k < order.len() { order.select_nth_unstable_by(k, cmp).0 } else { order };
    chosen.sort_unstable_by(cmp);
    let mut weights: Vec<f32> = chosen.iter().map(|&e| scores[e]).collect();
    if weights.len() > 1 {
        let s = weights.iter().sum::<f32>() + 1e-20;
        weights.iter_mut().for_each(|w| *w /= s);
    }
    weights.iter_mut().for_each(|w| *w *= scale);
    Route { experts: chosen.iter().map(|&e| e as u32).collect(), weights }
}

/// An expert's tokens, their rows of x and their weights in token order.
type ExpertRows<'a> = (Vec<usize>, std::borrow::Cow<'a, [f32]>, Vec<f32>);

/// Count each expert's rows before copying them. A long prompt gathers
/// hundreds of MB a layer, so avoid growing the matrices as each row arrives.
fn gather_rows<'a>(routes: &[Route], used: &[u32], x: &'a [f32], d: usize, scratch: Option<&'a mut Vec<f32>>) -> Vec<ExpertRows<'a>> {
    if let [route] = routes {
        // Every expert sees the same input during decode. Sharing the slice also
        // lets the device upload that row once for a whole group of experts.
        return used.iter().map(|e| {
            let i = route.experts.iter().position(|id| id == e).expect("a used expert is routed");
            (vec![0], std::borrow::Cow::Borrowed(&x[..d]), vec![route.weights[i]])
        }).collect();
    }
    // The used ids are in ascending order. Reuse the histogram to look up
    // each expert's position in that order in the scatter pass.
    let mut indices = vec![0usize; used.last().map_or(0, |&id| id as usize + 1)];
    for &e in routes.iter().flat_map(|r| &r.experts) {
        indices[e as usize] += 1;
    }
    let mut gathered: Vec<ExpertRows<'_>> = Vec::with_capacity(used.len());
    for (j, &e) in used.iter().enumerate() {
        let rows = std::mem::replace(&mut indices[e as usize], j);
        let capacity = if routes.len() < PARALLEL_ROWS { rows * d } else { 0 };
        gathered.push((Vec::with_capacity(rows), std::borrow::Cow::Owned(Vec::with_capacity(capacity)), Vec::with_capacity(rows)));
    }
    for (i, route) in routes.iter().enumerate() {
        for (&e, &weight) in route.experts.iter().zip(&route.weights) {
            let (toks, xs, ws) = &mut gathered[indices[e as usize]];
            toks.push(i);
            if routes.len() < PARALLEL_ROWS {
                xs.to_mut().extend_from_slice(&x[i * d..(i + 1) * d]);
            }
            ws.push(weight);
        }
    }
    if routes.len() >= PARALLEL_ROWS {
        let Some(scratch) = scratch else {
            // Multi-row kernels select original tokens on the card. A batch
            // of one-row jobs can still take its usual decode kernel.
            for (toks, xs, _) in &mut gathered {
                if let &[i] = toks.as_slice() {
                    *xs = std::borrow::Cow::Borrowed(&x[i * d..(i + 1) * d]);
                }
            }
            return gathered;
        };
        // All layers route the same number of rows. Reuse the storage across
        // layers, and split the copy by row even if a few experts dominate.
        let order: Vec<_> = gathered.iter().flat_map(|g| g.0.iter().copied()).collect();
        scratch.resize(order.len() * d, 0.0);
        scratch.par_chunks_exact_mut(d).zip_eq(order.par_iter()).for_each(|(dst, &i)| {
            dst.copy_from_slice(&x[i * d..(i + 1) * d]);
        });
        let mut rest = &scratch[..];
        for (toks, xs, _) in &mut gathered {
            let (here, tail) = rest.split_at(toks.len() * d);
            *xs = std::borrow::Cow::Borrowed(here);
            rest = tail;
        }
    }
    gathered
}

// Six routes at 5,120 floats each are 15 MiB of copies either way at 128 rows.
// Keep the small path free of worker dispatch and per-row bookkeeping.
const PARALLEL_ROWS: usize = 128;

/// Decode each pair only as it is added to the result. Preserve the exact
/// f32 accumulation order for both lanes, including the leading +0 and
/// the shared expert last. Round to bf16 only after the full sum.
fn combine_packed_row(dst: &mut [f32], row: &[&[f32]]) {
    let low = |x: u32| f32::from_bits(x << 16);
    let high = |x: u32| f32::from_bits(x & 0xffff_0000);
    if let [a, b, c, d, e, f] = row {
        let n = dst.len() / 2;
        assert!(a.len() == n && b.len() == n && c.len() == n);
        assert!(d.len() == n && e.len() == n && f.len() == n);
        for (j, pair) in dst.chunks_exact_mut(2).enumerate() {
            let [a, b, c, d, e, f] = [a[j], b[j], c[j], d[j], e[j], f[j]].map(f32::to_bits);
            pair[0] = to_bf16(0.0 + low(a) + low(b) + low(c) + low(d) + low(e) + low(f) + pair[0]);
            pair[1] = to_bf16(0.0 + high(a) + high(b) + high(c) + high(d) + high(e) + high(f) + pair[1]);
        }
    } else {
        for (j, pair) in dst.chunks_exact_mut(2).enumerate() {
            let (mut lo, mut hi) = (0.0, 0.0);
            for src in row {
                let word = src[j].to_bits();
                lo += low(word);
                hi += high(word);
            }
            pair[0] = to_bf16(lo + pair[0]);
            pair[1] = to_bf16(hi + pair[1]);
        }
    }
}

/// Group references to the routed outputs in ascending expert id order. Use
/// the shared expert's buffer for the result, adding its value last as before.
fn combine_rows(shared: &mut [f32], outs: &[(Vec<usize>, Vec<f32>)], d: usize, k: usize, packed: bool) {
    assert!(!packed || d % 2 == 0);
    let stride = if packed { d / 2 } else { d };
    let mut rows: Vec<_> = (0..shared.len() / d).map(|_| Vec::with_capacity(k)).collect();
    for (toks, out) in outs {
        assert_eq!(out.len(), toks.len() * stride);
        for (j, &i) in toks.iter().enumerate() {
            rows[i].push(&out[j * stride..(j + 1) * stride]);
        }
    }
    shared.par_chunks_exact_mut(d).zip_eq(rows.par_iter()).for_each(|(dst, row)| {
        if packed {
            return combine_packed_row(dst, row);
        }
        // Keep the six-term sum in registers. The initial +0 preserves the
        // sign of a sum of negative zeroes in the original accumulation.
        if let [a, b, c, d, e, f] = row.as_slice() {
            // Prove all six bounds once so the inner loop can vectorize.
            assert!(a.len() == dst.len() && b.len() == dst.len() && c.len() == dst.len());
            assert!(d.len() == dst.len() && e.len() == dst.len() && f.len() == dst.len());
            for (j, v) in dst.iter_mut().enumerate() {
                *v = to_bf16(0.0 + a[j] + b[j] + c[j] + d[j] + e[j] + f[j] + *v);
            }
        } else {
            for (j, v) in dst.iter_mut().enumerate() {
                let sum = row.iter().fold(0.0, |acc, src| acc + src[j]);
                *v = to_bf16(sum + *v);
            }
        }
    });
}

impl Moe {

    /// `x`: `[t, dim]` (bf16 values); returns `[t, dim]` bf16 and the routes taken.
    pub fn forward(&self, cfg: &Config, x: &[f32], t: usize, experts: &Experts) -> Result<(Vec<f32>, Vec<Route>)> {
        let (y, routes, _) = self.forward_side(cfg, x, t, experts, None, None)?;
        Ok((y, routes))
    }

    /// [`Self::forward`], and `side`'s projection of its own input (`(weight, input)`: the sublayer's mixing projection
    /// of the stream, [`crate::dsv41::hc::HcParams::on_device`]) made in the router's call, `[t, side.n()]` in f32.
    /// `image`: which rows are an image's tokens (they choose their experts by the image bias), where any is.
    #[allow(clippy::type_complexity)]
    pub fn forward_side(&self, cfg: &Config, x: &[f32], t: usize, experts: &Experts, side: Option<(&Weight, &[f32])>, image: Option<&[bool]>) -> Result<(Vec<f32>, Vec<Route>, Option<Vec<f32>>)> {
        self.forward_side_in(cfg, x, t, experts, side, image, &mut Vec::new(), Vec::new())
    }

    /// As [`Self::forward_side`], reusing the scratch for routed inputs across a prompt's layers.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(super) fn forward_side_in(
        &self, cfg: &Config, x: &[f32], t: usize, experts: &Experts, side: Option<(&Weight, &[f32])>, image: Option<&[bool]>, scratch: &mut Vec<f32>,
        spare: Vec<f32>,
    ) -> Result<(Vec<f32>, Vec<Route>, Option<Vec<f32>>)> {
        #[cfg(not(feature = "webgpu"))]
        drop(spare);
        #[cfg(feature = "webgpu")]
        if t >= PARALLEL_ROWS && side.is_none() && matches!(experts.format, crate::dsv41::expert::ExpertFormat::Gguf { .. }) {
            if let Some((logits, shared)) = self.prompt_shared(x, t, cfg.swiglu_limit, spare) {
                let (y, routes) = self.forward_from(cfg, x, t, experts, logits, None, Some(shared), None, image, scratch)?;
                return Ok((y, routes, None));
            }
        }
        let [w1, w2, w3] = &self.shared;
        // A decode step's shared expert whole and the router's logits in one call, where a device holds them (its
        // down projection was a round trip of its own, a layer); else the router's and the shared expert's
        // projections of x together, and its down projection after the routed experts.
        let mut others: Vec<(&Weight, &[f32], std::ops::Range<usize>, Out)> = vec![(&self.gate, x, 0..self.gate.n(), Out::F32)];
        if let Some((w, input)) = side {
            others.push((w, input, 0..w.n(), Out::F32));
        }
        let whole = (t == 1).then(|| crate::dsv41::linear::gated_together(w1, w3, w2, x, cfg.swiglu_limit, &others)).flatten();
        let (logits, shared_parts, shared_whole, side_out) = match whole {
            Some((shared, mut made)) => {
                let side_out = side.map(|_| made.pop().expect("the side projection"));
                (made.pop().expect("the router's logits"), None, Some(shared), side_out)
            }
            None => {
                let mut items: Vec<(&Weight, &[f32], usize, std::ops::Range<usize>, Out)> =
                    vec![(&self.gate, x, t, 0..self.gate.n(), Out::F32), (w1, x, t, 0..w1.n(), Out::Bf16), (w3, x, t, 0..w3.n(), Out::Bf16)];
                if let Some((w, input)) = side {
                    items.push((w, input, t, 0..w.n(), Out::F32));
                }
                let mut made = crate::dsv41::linear::forward_together(&items);
                let side_out = side.map(|_| made.pop().expect("the side projection"));
                let [logits, gate, up]: [Vec<f32>; 3] = made.try_into().expect("three projections");
                (logits, Some((gate, up)), None, side_out)
            }
        };
        let (y, routes) = self.forward_from(cfg, x, t, experts, logits, shared_parts, shared_whole, None, image, scratch)?;
        Ok((y, routes, side_out))
    }

    /// One recording for a GGUF prompt's router and shared expert. The gate and up sums
    /// stay on the card through SwiGLU and the down projection. Each matrix keeps the
    /// row counts of `chained` since changing them can change its reduction order.
    #[cfg(feature = "webgpu")]
    fn prompt_shared(&self, x: &[f32], t: usize, limit: f32, mut shared: Vec<f32>) -> Option<(Vec<f32>, Vec<f32>)> {
        use crate::dsv41::linear::{run_program_once, Step};
        use ggml_rs_wgpu::exl3::chained_rows;

        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("OAIY_DSV41_PROMPT_SHARED").as_deref() != Ok("0")) {
            return None;
        }
        let [router, gate, up, down] = self.router_and_shared();
        let (d, width) = (router.k(), gate.n());
        // Bound the lifetime and size of the temporary vectors to one prefill chunk.
        if t == 0 || t > 4096 || [router, gate, up, down].iter().any(|w| !matches!(w, Weight::Device { fp8: false, .. }) || w.n() == 0)
            || t > chained_rows(router.n()) || x.len() != t * d || gate.k() != d || up.k() != d || up.n() != width || down.k() != width || down.n() != d
        {
            return None;
        }

        let mut steps = vec![Step::Input(x), Step::Mul { w: router, x: 0, rows: t }];
        let mut reads = vec![(1, 0, t * router.n())];
        let silu = silu_bf16_table(limit);
        let mut activations = Vec::new();
        for first in (0..t).step_by(chained_rows(width)) {
            let rows = (t - first).min(chained_rows(width));
            let input = if first == 0 {
                0
            } else {
                steps.push(Step::Input(&x[first * d..(first + rows) * d]));
                steps.len() - 1
            };
            let g = steps.len();
            steps.push(Step::Mul { w: gate, x: input, rows });
            steps.push(Step::Mul { w: up, x: input, rows });
            steps.push(Step::SwigluBf16 { gate: g, up: g + 1, len: rows * width, silu, limit });
            activations.push((first, first + rows, g + 2));
        }
        for first in (0..t).step_by(chained_rows(d)) {
            let rows = (t - first).min(chained_rows(d));
            let input = if rows == t && activations.len() == 1 {
                activations[0].2
            } else {
                // A down tile can span two gate tiles. Copy their intersections as
                // flat ranges. The activation is already bf16, so this copy is exact.
                let dst = steps.len();
                steps.push(Step::Scratch(rows * width));
                for &(lo, hi, src) in &activations {
                    let (start, end) = (first.max(lo), (first + rows).min(hi));
                    if start < end {
                        steps.push(Step::CopyColsBf16 {
                            src, src_stride: (hi - lo) * width, src_at: (start - lo) * width,
                            dst, dst_stride: rows * width, dst_at: (start - first) * width,
                            width: (end - start) * width, rows: 1,
                        });
                    }
                }
                dst
            };
            reads.push((steps.len(), 0, rows * d));
            steps.push(Step::Mul { w: down, x: input, rows });
        }
        let mut outputs = run_program_once(&steps, &reads)?.into_iter();
        let logits = outputs.next()?;
        // The residual update has consumed attention's output. Round each
        // down tile directly into that same buffer, leaving logits untouched.
        // Each tile can span several workers, even when there is only one.
        shared.resize(t * d, 0.0);
        let mut rest = &mut shared[..];
        for tile in outputs {
            let (dst, next) = rest.split_at_mut(tile.len());
            dst.par_iter_mut().zip_eq(tile.par_iter()).with_min_len(16384).for_each(|(v, &sum)| *v = to_bf16(sum));
            rest = next;
        }
        assert!(rest.is_empty());
        Some((logits, shared))
    }

    /// [`Self::forward`] from the router's logits and the shared expert's projections made already (`shared_parts`: its
    /// gate's and up's rows, bf16; `shared_whole`: its output, where its down projection was made with them), and the
    /// held experts made with them (`fused`): a decode step's router made in a device program with the sublayer before
    /// it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_from(
        &self,
        cfg: &Config,
        x: &[f32],
        t: usize,
        experts: &Experts,
        logits: Vec<f32>,
        shared_parts: Option<(Vec<f32>, Vec<f32>)>,
        shared_whole: Option<Vec<f32>>,
        fused: Option<FusedLater<'_>>,
        image: Option<&[bool]>,
        scratch: &mut Vec<f32>,
    ) -> Result<(Vec<f32>, Vec<Route>)> {
        // (held experts made behind the router's call come from a GPU's kernel alone)
        #[cfg(not(feature = "webgpu"))]
        drop(fused);
        let d = cfg.dim;
        let routes = match (&self.bias_vl, image) {
            (Some(vl), Some(mask)) => route_mixed(cfg, &logits, &self.bias, Some((vl, mask)), t),
            (None, Some(_)) => return Err(Error::Arg(format!("layer {}: an image's tokens, and no image bias to route them by", self.layer))),
            _ => route(cfg, &logits, &self.bias, t),
        };
        let mut y = if t < PARALLEL_ROWS { vec![0.0f32; t * d] } else { Vec::new() };
        let mut used: Vec<u32> = routes.iter().flat_map(|r| r.experts.iter().copied()).collect();
        used.sort_unstable();
        used.dedup();
        experts.uses.add(self.layer, &used);
        // Each expert's (tokens, outputs), every expert's computed before any is added, then added in ascending
        // expert order, as one at a time added them: the same sums either way.
        // Their records, read on several threads at once: an SSD serves a queue of reads several times faster than one
        // at a time (the cache reads a record outside its lock, and the store keeps a scratch buffer a read).
        let acquire = |e: u32| experts.cache.acquire(self.layer, e, experts.store.as_ref());
        // An EXL3 checkpoint's decode step. With a GPU's kernel, every expert there: those the cards hold from their
        // slots, the rest read (RAM, else the drive), taken into a free slot while there is one (and let go from RAM),
        // and what is left through the scratch slots (a record's upload is a fraction of a millisecond, its trellis
        // decoded on the CPU some milliseconds of every core). Without one, on every core, each projection's columns in
        // tasks of their own (the pool's workers run the fp4 kernels).
        // (and a pass of a few rows, a draft's check, where a GPU's kernel runs them: each expert on its rows, kept on
        // the cards as a step's are, where a prompt's are not)
        // (a GGUF checkpoint's so too where a GPU's kernel runs them: their misses through its scratch slots)
        #[cfg(feature = "webgpu")]
        if matches!(experts.format, crate::dsv41::expert::ExpertFormat::Exl3 { .. } | crate::dsv41::expert::ExpertFormat::Gguf { .. })
            && (t == 1 || (t <= FEW_ROWS && experts.gpu.is_some()))
            && (experts.gpu.is_some() || matches!(experts.format, crate::dsv41::expert::ExpertFormat::Exl3 { .. }))
        {
            // every row routed to each expert, in row order: its rows of x and their weights
            let gathered = gather_rows(&routes, &used, x, d, Some(scratch));
            let gpu = experts.gpu.as_ref();
            let held = gpu.map_or_else(|| vec![false; used.len()], |g| g.holds(self.layer, &used, &gathered.iter().map(|g| g.0.len()).collect::<Vec<_>>()));
            // (those the router's call is making behind it, where the kernel makes the layer's held experts there: the
            // ones in its pool now)
            let by_call: Vec<bool> = match (&fused, gpu) {
                (Some(_), Some(g)) => used.iter().zip(&held).map(|(&e, &h)| h && g.in_fused(self.layer, e)).collect(),
                _ => vec![false; used.len()],
            };
            let ids: Vec<u32> = (0..used.len()).filter(|&j| !held[j]).map(|j| used[j]).collect();
            let mut shared = shared_whole;
            let outs: Vec<Vec<f32>> = match gpu {
                // Run the held experts beside the rest, including the shared expert's down projection
                // where that still needs its own call.
                Some(gpu) => {
                    let there: Vec<usize> = (0..used.len()).filter(|&j| held[j] && !by_call[j]).collect();
                    let mut outs: Vec<Vec<f32>> = vec![Vec::new(); used.len()];
                    let held_jobs: Vec<(u32, &[f32], &[f32])> = there.iter().map(|&j| (used[j], &gathered[j].1[..], &gathered[j].2[..])).collect();
                    // GGUF protects every routed slot until the next layer. With all missing records
                    // in RAM, overlap even the host's work submitting the held jobs with the uploads.
                    // On a cold read, start the held jobs first to hide them behind the disk access.
                    static OVERLAP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let overlap = t == 1
                        && !ids.is_empty()
                        && !held_jobs.is_empty()
                        && matches!(experts.format, crate::dsv41::expert::ExpertFormat::Gguf { .. })
                        && *OVERLAP.get_or_init(|| std::env::var("OAIY_DSV41_OVERLAP_HELD").as_deref() != Ok("0"))
                        && ids.iter().all(|&e| experts.cache.probe(self.layer, e));
                    let cards = (!overlap && !held_jobs.is_empty()).then(|| gpu.begin_held(self.layer, &held_jobs, cfg.swiglu_limit));
                    std::thread::scope(|scope| -> Result<()> {
                        let down = match (&shared, &shared_parts) {
                            (None, Some((gate, up))) => Some(scope.spawn(move || self.shared_forward(cfg, gate, up, t))),
                            _ => None,
                        };
                        let reading = std::time::Instant::now();
                        let leases = if overlap {
                            ids.iter().copied().map(&acquire).collect::<Result<Vec<_>>>()?
                        } else {
                            read_all(&ids, &|e| experts.cache.probe(self.layer, e), &acquire)?
                        };
                        crate::dsv41::profile::add(crate::dsv41::profile::Part::ExpertRead, reading);
                        let computing = std::time::Instant::now();
                        // What was read: a step's made on the host's cores where the kernel makes them there as it
                        // would itself (its upload a millisecond or two of a card's link, the cores' work half of
                        // one), the cards taking in what is used enough off the step's path; else through the
                        // scratch slots, the cards keeping what is used enough. RAM then lets it go: an expert in one
                        // place.
                        let read: Vec<(u32, &[u8])> = ids.iter().zip(&leases).map(|(&e, l)| (e, &**l)).collect();
                        let at = |e: u32| used.iter().position(|&u| u == e).expect("a used expert");
                        let mut here = false;
                        if !read.is_empty() {
                            let jobs: Vec<crate::dsv41::expert::ExpertJob<'_>> =
                                read.iter().map(|&(e, record)| crate::dsv41::expert::ExpertJob { expert: e, record, x: &gathered[at(e)].1, weights: &gathered[at(e)].2 }).collect();
                            let made = match (t == 1 && !overlap).then(|| gpu.forward_here(self.layer, &jobs, cfg.swiglu_limit)).flatten() {
                                Some(made) => {
                                    here = true;
                                    crate::dsv41::profile::add(crate::dsv41::profile::Part::ExpertCpu, computing);
                                    made
                                }
                                None if overlap => {
                                    // Neither branch takes a lock into the join. The held call submits and
                                    // finishes on one worker and never takes the mapped scratch pool's lock.
                                    let (scratch, resident) = rayon::join(
                                        || gpu.forward(self.layer, &jobs, cfg.swiglu_limit),
                                        || gpu.forward_held(self.layer, &held_jobs, cfg.swiglu_limit),
                                    );
                                    for (&j, out) in there.iter().zip(resident) {
                                        outs[j] = out;
                                    }
                                    scratch
                                }
                                None => gpu.forward(self.layer, &jobs, cfg.swiglu_limit),
                            };
                            for (&(e, _), out) in read.iter().zip(made) {
                                outs[at(e)] = out;
                            }
                        }
                        let taken = if here {
                            gpu.consider(self.layer, &ids.iter().zip(&leases).map(|(&e, l)| (e, l.to_arc())).collect::<Vec<_>>());
                            Vec::new()
                        } else {
                            gpu.offer(self.layer, &read)
                        };
                        // The router's call's held experts (made behind it meanwhile), each weighted and rounded as the
                        // kernel's own outputs are; one it did not make (not among its candidates, or come into its pool
                        // after it was submitted: rare) read and made here.
                        if let Some(later) = fused {
                            let (f, output) = later();
                            shared = Some(output);
                            let mut lost: Vec<u32> = Vec::new();
                            let mut n = 0;
                            for j in (0..used.len()).filter(|&j| by_call[j]) {
                                match f.experts.iter().position(|&e| e == used[j]) {
                                    Some(i) => {
                                        let w = gathered[j].2[0];
                                        outs[j] = f.outs[i].iter().map(|&v| to_bf16(v * w)).collect();
                                        n += 1;
                                    }
                                    None => lost.push(used[j]),
                                }
                            }
                            gpu.took_fused(self.layer, n);
                            if !lost.is_empty() {
                                let records = read_all(&lost, &|e| experts.cache.probe(self.layer, e), &acquire)?;
                                let jobs: Vec<crate::dsv41::expert::ExpertJob<'_>> =
                                    lost.iter().zip(&records).map(|(&e, r)| crate::dsv41::expert::ExpertJob { expert: e, record: &r[..], x: &gathered[at(e)].1, weights: &gathered[at(e)].2 }).collect();
                                let made = gpu.forward_here(self.layer, &jobs, cfg.swiglu_limit).unwrap_or_else(|| gpu.forward(self.layer, &jobs, cfg.swiglu_limit));
                                for (&e, out) in lost.iter().zip(made) {
                                    outs[at(e)] = out;
                                }
                            }
                        }
                        if let Some(finish) = cards {
                            for (&j, out) in there.iter().zip(finish()) {
                                outs[j] = out;
                            }
                        }
                        if let Some(h) = down {
                            shared = Some(h.join().expect("the shared expert panicked"));
                        }
                        crate::dsv41::profile::add(crate::dsv41::profile::Part::ExpertGpu, computing);
                        drop(read);
                        drop(leases);
                        for e in taken {
                            experts.cache.remove(self.layer, e);
                        }
                        Ok(())
                    })?;
                    outs
                }
                // (one row: no GPU takes more; an EXL3 checkpoint's alone comes here without one)
                None => {
                    let crate::dsv41::expert::ExpertFormat::Exl3 { layers, .. } = &experts.format else { unreachable!("a GGUF's step comes here with a GPU") };
                    let reading = std::time::Instant::now();
                    let leases = read_all(&ids, &|e| experts.cache.probe(self.layer, e), &acquire)?;
                    crate::dsv41::profile::add(crate::dsv41::profile::Part::ExpertRead, reading);
                    let computing = std::time::Instant::now();
                    let records: Vec<&[u8]> = leases.iter().map(|l| &l[..]).collect();
                    let weights: Vec<f32> = gathered.iter().map(|g| g.2[0]).collect();
                    let outs = crate::dsv41::exl3_experts::forward_step(&records, &layers[self.layer as usize], x, &weights, cfg.swiglu_limit)?;
                    crate::dsv41::profile::add(crate::dsv41::profile::Part::ExpertCpu, computing);
                    outs
                }
            };
            // (the sums in ascending expert order, as the other paths add them, each row its own)
            for ((toks, ..), out) in gathered.iter().zip(&outs) {
                for (k, &i) in toks.iter().enumerate() {
                    for (acc, v) in y[i * d..(i + 1) * d].iter_mut().zip(&out[k * d..(k + 1) * d]) {
                        *acc += v;
                    }
                }
            }
            let shared = match (shared, shared_parts) {
                (Some(shared), _) => shared,
                (None, Some((gate, up))) => self.shared_forward(cfg, &gate, &up, t),
                (None, None) => unreachable!("the shared expert is made one way or the other"),
            };
            for (acc, v) in y.iter_mut().zip(shared) {
                *acc = to_bf16(*acc + v);
            }
            return Ok((y, routes));
        }
        let mut packed = false;
        let outs: Vec<(Vec<usize>, Vec<f32>)> = match (&experts.pool, t) {
            // A GGUF checkpoint's decode step: every expert read (RAM, else the drive), then all of them on the host's
            // cores at once through their blocks' decoders (the pool's workers run the fp4 kernels alone).
            (_, 1) if matches!(experts.format, crate::dsv41::expert::ExpertFormat::Gguf { .. }) => {
                let crate::dsv41::expert::ExpertFormat::Gguf { layers, .. } = &experts.format else { unreachable!("matched as GGUF") };
                let r = &routes[0];
                let weights: Vec<f32> = used.iter().map(|e| r.weights[r.experts.iter().position(|x| x == e).expect("a used expert is routed")]).collect();
                let reading = std::time::Instant::now();
                let leases = read_all(&used, &|e| experts.cache.probe(self.layer, e), &acquire)?;
                crate::dsv41::profile::add(crate::dsv41::profile::Part::ExpertRead, reading);
                let computing = std::time::Instant::now();
                let records: Vec<&[u8]> = leases.iter().map(|l| &l[..]).collect();
                let outs = crate::dsv41::gguf_experts::forward_step(&records, &layers[self.layer as usize], x, &weights, cfg.swiglu_limit)?;
                crate::dsv41::profile::add(crate::dsv41::profile::Part::ExpertCpu, computing);
                outs.into_iter().map(|out| (vec![0], out)).collect()
            }
            // A decode step: the token's experts the GPU keeps computed there, while the rest are read and computed at
            // once on the CPU's workers; then the GPU may take in what was read.
            (Some(pool), 1) => {
                let r = &routes[0];
                let weights: Vec<f32> = used.iter().map(|e| r.weights[r.experts.iter().position(|x| x == e).expect("a used expert is routed")]).collect();
                let gpu = experts.gpu.as_ref();
                let held = gpu.map_or_else(|| vec![false; used.len()], |g| g.holds(self.layer, &used, &vec![1; used.len()]));
                let (there, here): (Vec<usize>, Vec<usize>) = (0..used.len()).partition(|&j| held[j]);
                let mut outs: Vec<Vec<f32>> = vec![Vec::new(); used.len()];
                // The device's experts are begun and later taken, the rest read and computed by the workers meanwhile:
                // no thread is started for the device (one was each layer, and one more for each card past the first:
                // some 60 us each to start and as much to join). Which is begun first is what hides the other: with a
                // record to read from the drive, the device's (the read is milliseconds); with all of them in RAM,
                // the workers', and the device's calls are made beside their matmuls.
                let begin = || {
                    gpu.filter(|_| !there.is_empty()).map(|gpu| {
                        let w: Vec<[f32; 1]> = there.iter().map(|&j| [weights[j]]).collect();
                        let jobs: Vec<(u32, &[f32], &[f32])> = there.iter().zip(&w).map(|(&j, w)| (used[j], x, &w[..])).collect();
                        let beginning = std::time::Instant::now();
                        let finish = gpu.begin_held(self.layer, &jobs, cfg.swiglu_limit);
                        (finish, beginning.elapsed())
                    })
                };
                let ids: Vec<u32> = here.iter().map(|&j| used[j]).collect();
                let to_read = ids.iter().any(|&e| !experts.cache.probe(self.layer, e));
                let mut device = if to_read { begin() } else { None };
                let reading = std::time::Instant::now();
                let leases = read_all(&ids, &|e| experts.cache.probe(self.layer, e), &acquire)?;
                crate::dsv41::profile::add(crate::dsv41::profile::Part::ExpertRead, reading);
                let computing = std::time::Instant::now();
                let workers = (!here.is_empty()).then(|| {
                    let (tx, rx) = mpsc::channel();
                    let records: Vec<_> = leases.iter().map(|l| l.to_arc()).collect();
                    let w: Vec<f32> = here.iter().map(|&j| weights[j]).collect();
                    pool.spawn(records, w, x.to_vec(), cfg.swiglu_limit, Box::new(move |out| drop(tx.send(out))));
                    rx
                });
                if !to_read {
                    device = begin();
                }
                if let Some(rx) = workers {
                    let made = rx.recv().expect("CPU expert job answered").expect("CPU expert job");
                    for (&j, out) in here.iter().zip(made) {
                        outs[j] = out;
                    }
                    crate::dsv41::profile::add(crate::dsv41::profile::Part::ExpertCpu, computing);
                }
                if let Some((finish, begun)) = device {
                    let finishing = std::time::Instant::now();
                    for (&j, out) in there.iter().zip(finish()) {
                        outs[j] = out;
                    }
                    crate::dsv41::profile::add_spent(crate::dsv41::profile::Part::ExpertGpu, begun + finishing.elapsed());
                }
                // What the GPU takes in leaves the RAM tier (once the leases are gone): the two hold different
                // experts, so between them more.
                let taken = gpu.map_or_else(Vec::new, |gpu| {
                    let read: Vec<(u32, &[u8])> = ids.iter().zip(&leases).map(|(&e, l)| (e, &**l)).collect();
                    gpu.offer(self.layer, &read)
                });
                drop(leases);
                for e in taken {
                    experts.cache.remove(self.layer, e);
                }
                outs.into_iter().map(|out| (vec![0], out)).collect()
            }
            // A prompt: each expert's tokens as one batch. The records are handed over as they land, the busy experts'
            // (GPU_MIN_ROWS tokens or more) to the GPU when there is one, a group (GPU_GROUP) as soon as a group's worth
            // has arrived, the rest to the CPU's workers meanwhile: the reads, the GPU and the CPU overlap. Done one
            // after another, the reads were a third of a prompt's MoE and the experts' matmuls the rest.
            _ => {
                // every token routed to each expert, in token order
                let indexed = if t >= 512 && matches!(experts.format, crate::dsv41::expert::ExpertFormat::Gguf { .. }) {
                    experts.gpu.as_ref().and_then(|g| g.indexed_prompt(self.layer, x))
                } else {
                    None
                };
                packed = indexed.as_ref().is_some_and(|prompt| prompt.packed_outputs());
                let gathered = gather_rows(&routes, &used, x, d, indexed.is_none().then_some(scratch));
                let done = self.prompt_experts(cfg, experts, &used, &gathered, indexed.as_deref(), &acquire)?;
                gathered.into_iter().zip(done).map(|((toks, _, _), out)| (toks, out)).collect()
            }
        };
        let shared = match (shared_whole, shared_parts) {
            (Some(shared), _) => shared,
            (None, Some((gate, up))) => self.shared_forward(cfg, &gate, &up, t),
            (None, None) => unreachable!("the shared expert is made one way or the other"),
        };
        if t >= PARALLEL_ROWS {
            y = shared;
            combine_rows(&mut y, &outs, d, routes[0].experts.len(), packed);
        } else {
            for (toks, out) in outs {
                for (j, &i) in toks.iter().enumerate() {
                    for (acc, v) in y[i * d..(i + 1) * d].iter_mut().zip(&out[j * d..(j + 1) * d]) {
                        *acc += v;
                    }
                }
            }
            for (acc, v) in y.iter_mut().zip(shared) {
                *acc = to_bf16(*acc + v);
            }
        }
        Ok((y, routes))
    }

    /// A prompt's routed experts, each expert `used[j]` on its tokens' rows `gathered[j]`: its outputs, in `used`'s
    /// order. What a GPU holds it computes, and nobody reads. The rest are read (most tokens first) into one queue
    /// kept by their tokens, and taken from both ends as hands come free: the CPU's workers the fewest tokens' (an
    /// expert's tokens all at once through the tokens kernel, each worker its own thread's), the GPU, once it has
    /// made what it holds, the most tokens' a group at a time ([`GPU_MIN_ROWS`] tokens or more: under that the upload
    /// costs more than a worker's matmuls). So the two work at once and share the experts by what each gets
    /// through, whatever the machine: with no GPU the workers take all, and a GPU beside few cores takes most.
    /// Before, the busy ones were the GPU's whatever the workers had to do, and what it held was made before a
    /// worker was given anything: a 276-token prompt's experts were 9.5 s on a card with every core idle. The
    /// outputs are the ones each expert alone gives, whatever makes them and in whatever order.
    fn prompt_experts(
        &self,
        cfg: &Config,
        experts: &Experts,
        used: &[u32],
        gathered: &[ExpertRows<'_>],
        indexed: Option<&dyn crate::dsv41::expert::IndexedExperts>,
        acquire: &(dyn Fn(u32) -> Result<HostLease> + Sync),
    ) -> Result<Vec<Vec<f32>>> {
        /// What has been read and nobody has taken (fewest tokens first), how many records are still to land, and
        /// the first read that failed.
        struct Landed<E> {
            ready: std::collections::VecDeque<(usize, HostLease)>,
            left: usize,
            failed: Option<E>,
        }
        let n = used.len();
        let gpu = experts.gpu.as_ref();
        let tokens: Vec<usize> = gathered.iter().map(|g| g.0.len()).collect();
        let held = gpu.map_or_else(|| vec![false; n], |g| g.holds(self.layer, used, &tokens));
        let mut order: Vec<usize> = (0..n).filter(|&j| !held[j]).collect();
        // (workers on every hardware thread but two where a GPU works beside them: the thread that drives it quantizes
        // its rows and makes their SwiGLU between its calls, and on a core it shared with a worker what the GPU held
        // took 5.8 s of a 276-token prompt where 3.5)
        let all = std::thread::available_parallelism().map_or(1, |n| n.get());
        // (an EXL3 checkpoint's experts all on the GPU where there is one: the CPU decodes their trellis at milliseconds
        // of every core an expert, slower than the upload, and its sums round apart from the GPU's, so a prompt's output
        // hung on which of them each expert happened to go to; a GGUF's alike)
        let exl3 = !matches!(experts.format, crate::dsv41::expert::ExpertFormat::Fp4);
        let threads = if exl3 && gpu.is_some() {
            0
        } else if experts.pool.is_none() {
            1
        } else if gpu.is_some() {
            all.saturating_sub(2).max(1)
        } else {
            all
        };
        // A GPU working alone has to take all the rows, even when the
        // configured threshold for sharing with host workers is higher.
        let floor = if threads == 0 { 1 } else { gpu_min_rows(&experts.format) };
        // On a warm layer the caller can take the leases directly. This
        // avoids eight thread starts per layer and fills the first GPU group.
        let mut ready = std::collections::VecDeque::with_capacity(order.len());
        if threads == 0 && order.iter().all(|&j| experts.cache.probe(self.layer, used[j])) {
            order.sort_by_key(|&j| tokens[j]);
            for j in order.drain(..) {
                ready.push_back((j, acquire(used[j])?));
            }
        } else {
            order.sort_by_key(|&j| std::cmp::Reverse(tokens[j]));
        }
        let state = Mutex::new(Landed { ready, left: order.len(), failed: None });
        let landed = std::sync::Condvar::new();
        let next = AtomicUsize::new(0);
        let mut done: Vec<Option<Vec<f32>>> = (0..n).map(|_| None).collect();
        let (out_tx, out_rx) = mpsc::channel::<(usize, Vec<f32>)>();
        std::thread::scope(|scope| {
            let (state, landed, order, next, tokens) = (&state, &landed, &order, &next, &tokens);
            for _ in 0..READERS.min(order.len()) {
                scope.spawn(move || {
                    while let Some(&j) = order.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let record = acquire(used[j]);
                        let mut s = state.lock().unwrap_or_else(|p| p.into_inner());
                        s.left -= 1;
                        match record {
                            Ok(record) => {
                                let at = s.ready.partition_point(|(i, _)| tokens[*i] <= tokens[j]);
                                s.ready.insert(at, (j, record));
                            }
                            Err(e) => {
                                s.failed.get_or_insert(e);
                            }
                        }
                        drop(s);
                        landed.notify_all();
                    }
                });
            }
            let (row_kernel, tokens_kernel) = (experts.kernel, experts.tokens);
            for _ in 0..threads.min(order.len()) {
                let out_tx = out_tx.clone();
                scope.spawn(move || loop {
                    let job = {
                        let mut s = state.lock().unwrap_or_else(|p| p.into_inner());
                        loop {
                            if let Some(job) = s.ready.pop_front() {
                                break Some(job);
                            }
                            if s.left == 0 {
                                break None;
                            }
                            s = landed.wait(s).unwrap_or_else(|p| p.into_inner());
                        }
                    };
                    let Some((j, record)) = job else { break };
                    // (one token: the row kernel, which decodes nothing it does not multiply at once)
                    let (x, w) = (&gathered[j].1, &gathered[j].2);
                    // An EXL3 checkpoint's expert through its own decoder; a record it refuses fails the pass (its
                    // output left empty: the pass returns the error before it is used).
                    #[cfg(feature = "webgpu")]
                    if let crate::dsv41::expert::ExpertFormat::Exl3 { layers, .. } = &experts.format {
                        let out = crate::dsv41::exl3_experts::forward_rows(&record, &layers[self.layer as usize], x, Some(w), cfg.swiglu_limit).unwrap_or_else(|e| {
                            state.lock().unwrap_or_else(|p| p.into_inner()).failed.get_or_insert(e);
                            Vec::new()
                        });
                        if out_tx.send((j, out)).is_err() {
                            break;
                        }
                        continue;
                    }
                    // (a GGUF checkpoint's through its blocks' decoders, a refused record failing the pass alike)
                    if let crate::dsv41::expert::ExpertFormat::Gguf { layers, .. } = &experts.format {
                        let out = crate::dsv41::gguf_experts::forward_rows(&record, &layers[self.layer as usize], x, Some(w), cfg.swiglu_limit).unwrap_or_else(|e| {
                            state.lock().unwrap_or_else(|p| p.into_inner()).failed.get_or_insert(e);
                            Vec::new()
                        });
                        if out_tx.send((j, out)).is_err() {
                            break;
                        }
                        continue;
                    }
                    let out = if w.len() == 1 {
                        crate::dsv41::expert::expert_forward_rows(row_kernel, &record, x, Some(w), cfg.swiglu_limit)
                    } else {
                        crate::dsv41::expert::expert_forward_tokens(tokens_kernel, &record, x, Some(w), cfg.swiglu_limit)
                    };
                    if out_tx.send((j, out)).is_err() {
                        break;
                    }
                });
            }
            drop(out_tx);
            if let Some(gpu) = gpu {
                // What the cards hold, made on a thread of its own while the rest are put through their scratch slots
                // here: one waited for the other before (an agent's step of 470 tokens: its held experts 2.8 s, then
                // the others' uploads and calls 4.4 s). The same calls, so the same outputs.
                let there: Vec<usize> = (0..n).filter(|&j| held[j]).collect();
                let layer = self.layer;
                let holding = scope.spawn(move || {
                    let mut made: Vec<(usize, Vec<f32>)> = Vec::with_capacity(there.len());
                    // (timed by the kernel itself as its held experts, beside this thread's other work)
                    for part in there.chunks(GPU_GROUP) {
                        let jobs: Vec<(u32, &[f32], &[f32])> = part.iter().map(|&j| (used[j], &gathered[j].1[..], &gathered[j].2[..])).collect();
                        let outputs = match indexed {
                            Some(input) => {
                                let rows: Vec<_> = part.iter().map(|&j| gathered[j].0.as_slice()).collect();
                                input.forward_held(&jobs, &rows, cfg.swiglu_limit)
                            }
                            None => gpu.forward_held(layer, &jobs, cfg.swiglu_limit),
                        };
                        made.extend(part.iter().copied().zip(outputs));
                    }
                    made
                });
                // then the most tokens' of what has landed, a group at a time, until nothing of its kind is left
                loop {
                    let group: Vec<(usize, HostLease)> = {
                        let mut s = state.lock().unwrap_or_else(|p| p.into_inner());
                        loop {
                            let mine = s.ready.iter().rev().take_while(|(j, _)| tokens[*j] >= floor).count().min(GPU_GROUP);
                            if mine > 0 {
                                let at = s.ready.len() - mine;
                                break s.ready.split_off(at).into_iter().collect();
                            }
                            if s.left == 0 {
                                break Vec::new();
                            }
                            let waiting = std::time::Instant::now();
                            s = landed.wait(s).unwrap_or_else(|p| p.into_inner());
                            crate::dsv41::profile::add(crate::dsv41::profile::Part::ExpertRead, waiting);
                        }
                    };
                    if group.is_empty() {
                        break;
                    }
                    let jobs: Vec<crate::dsv41::expert::ExpertJob<'_>> =
                        group.iter().map(|(j, record)| crate::dsv41::expert::ExpertJob { expert: used[*j], record, x: &gathered[*j].1, weights: &gathered[*j].2 }).collect();
                    let computing = std::time::Instant::now();
                    let got = match indexed {
                        Some(input) => {
                            let rows: Vec<_> = group.iter().map(|(j, _)| gathered[*j].0.as_slice()).collect();
                            input.forward(&jobs, &rows, cfg.swiglu_limit)
                        }
                        None => gpu.forward(self.layer, &jobs, cfg.swiglu_limit),
                    };
                    crate::dsv41::profile::add(crate::dsv41::profile::Part::ExpertGpu, computing);
                    for ((j, _), out) in group.iter().zip(got) {
                        done[*j] = Some(out);
                    }
                }
                let waiting = std::time::Instant::now();
                for (j, out) in holding.join().expect("the held experts' thread panicked") {
                    done[j] = Some(out);
                }
                crate::dsv41::profile::add(crate::dsv41::profile::Part::ExpertGpu, waiting);
            }
            let waiting = std::time::Instant::now();
            let mut made = 0usize;
            for (j, out) in out_rx {
                done[j] = Some(out);
                made += 1;
            }
            if made > 0 {
                crate::dsv41::profile::add(crate::dsv41::profile::Part::ExpertCpu, waiting);
            }
        });
        if let Some(e) = state.into_inner().unwrap_or_else(|p| p.into_inner()).failed {
            return Err(e);
        }
        Ok(done.into_iter().map(|o| o.expect("every expert computed")).collect())
    }

    /// The fp8 shared expert from its gate and up projections: same SwiGLU as a routed one, no route weight.
    fn shared_forward(&self, cfg: &Config, gate: &[f32], up: &[f32], t: usize) -> Vec<f32> {
        let w2 = &self.shared[1];
        let lim = cfg.swiglu_limit;
        let h: Vec<f32> = gate
            .iter()
            .zip(up)
            .map(|(&g, &u)| {
                let (g, u) = if lim > 0.0 { (g.min(lim), u.clamp(-lim, lim)) } else { (g, u) };
                to_bf16(silu(g) * u)
            })
            .collect();
        w2.forward(&h, t, Out::Bf16)
    }
}

#[cfg(test)]
mod routing_tests {
    use super::*;

    #[cfg(feature = "webgpu")]
    #[test]
    #[ignore = "requires a WebGPU adapter"]
    fn prompt_shared_gpu_matches_separate_projections_across_tile_boundaries() {
        let b = ggml_rs_wgpu::WgpuBackend::new(Some(1 << 30)).expect("a WebGPU adapter");
        let mut place = crate::engines::dsv41_portable::test_placer(&b);
        let (d, width, limit) = (2560, 2304, 1.5f32);
        let mut matrix = |n, k| {
            let w = (0..n * k).map(|i| to_bf16(((i * 31 % 79) as f32 - 39.0) / 1024.0).to_bits().wrapping_shr(16) as u16).collect();
            place("w", &Weight::Bf16 { w, n, k }).unwrap()
        };
        let moe = Moe {
            layer: 0, gate: matrix(32, d), bias: vec![0.0; 32], bias_vl: None,
            shared: [matrix(width, d), matrix(d, width), matrix(width, d)],
        };
        for t in [147, 3585] {
            let x: Vec<_> = (0..t * d).map(|i| to_bf16(((i * 17 % 101) as f32 - 50.0) / 32.0)).collect();
            let spare = vec![f32::NAN; x.len()];
            let ptr = spare.as_ptr();
            let (logits, result) = moe.prompt_shared(&x, t, limit, spare).unwrap();
            assert_eq!(result.as_ptr(), ptr);
            let [router, gate, up, down] = moe.router_and_shared();
            let expected = router.forward(&x, t, Out::F32);
            assert!(logits == expected, "router at {t} rows");
            let g = gate.forward(&x, t, Out::Bf16);
            let u = up.forward(&x, t, Out::Bf16);
            let a: Vec<_> = g.into_iter().zip(u).map(|(g, u)| to_bf16(silu(g.min(limit)) * u.clamp(-limit, limit))).collect();
            let expected = down.forward(&a, t, Out::Bf16);
            assert!(result == expected, "shared expert at {t} rows");
        }
    }

    #[cfg(feature = "webgpu")]
    #[test]
    fn prompt_shared_joins_uneven_gate_tiles_and_rounds_only_the_shared_output() {
        use crate::dsv41::linear::{DenseKernel, Step};
        if std::env::var("OAIY_DSV41_PROMPT_SHARED").as_deref() == Ok("0") {
            return;
        }
        // Two input columns keep this test small. The gate has the real model's
        // width, so the last row comes from a second gate tile.
        const WIDTH: usize = 2304;
        struct Check;
        impl DenseKernel for Check {
            fn forward_rows(&self, _: &[f32], _: usize, _: std::ops::Range<usize>) -> Vec<f32> {
                unreachable!("the projections must be submitted together")
            }

            fn run_program_once(&self, steps: &[Step<'_>], reads: &[(usize, usize, usize)]) -> Option<Vec<Vec<f32>>> {
                let tile = ggml_rs_wgpu::exl3::chained_rows(WIDTH);
                let rows = tile + 1;
                let mut copies = Vec::new();
                for step in steps {
                    if let Step::CopyColsBf16 { src, src_stride, src_at, dst, dst_stride, dst_at, width, rows: count } = *step {
                        assert!(matches!(steps[src], Step::SwigluBf16 { len, .. } if len == src_stride));
                        assert!(matches!(steps[dst], Step::Scratch(len) if len == rows * WIDTH && len == dst_stride));
                        copies.push((src_at, dst_at, width, count));
                    }
                }
                assert_eq!(copies, [(0, 0, tile * WIDTH, 1), (0, tile * WIDTH, WIDTH, 1)]);
                assert_eq!(reads, [(1, 0, rows), (steps.len() - 1, 0, rows * 2)]);
                Some(vec![vec![1.001; rows], vec![1.007; rows * 2]])
            }
        }
        let device = |n, k| Weight::Device { kernel: Arc::new(Check), n, k, fp8: false };
        let mut moe = Moe {
            layer: 0, gate: device(1, 2), bias: vec![0.0], bias_vl: None,
            shared: [device(WIDTH, 2), device(2, WIDTH), device(WIDTH, 2)],
        };
        let rows = ggml_rs_wgpu::exl3::chained_rows(WIDTH) + 1;
        let x = vec![0.5; rows * 2];
        let (logits, shared) = moe.prompt_shared(&x, rows, 10.0, vec![f32::NAN; rows * 2 + 1]).unwrap();
        assert_eq!(logits, vec![1.001; rows]);
        assert_eq!(shared, vec![to_bf16(1.007); rows * 2]);
        moe.gate = Weight::F32 { w: vec![0.5; 2], n: 1, k: 2 };
        assert!(moe.prompt_shared(&x, rows, 10.0, Vec::new()).is_none());
    }

    #[test]
    fn partial_selection_matches_sorting_every_score() {
        let n = 384;
        let mut order: Vec<_> = (0..n).collect();
        // Reuse the permutation across rows. Force equal scores at the cutoff.
        for shift in [0, 1, 17] {
            let scores: Vec<_> = (0..n).map(|i| ((i * 31 + shift) % 17) as f32 / 7.0).collect();
            let bias: Vec<_> = (0..n).map(|i| ((i + shift) % 3) as f32 / 5.0).collect();
            let mut sorted: Vec<_> = (0..n).collect();
            sorted.sort_by(|&a, &b| (scores[b] + bias[b]).total_cmp(&(scores[a] + bias[a])).then(a.cmp(&b)));
            for k in [6, 1, 0, n, n + 1] {
                let got = select_route(&scores, &bias, &mut order, k, 1.5);
                let ids = &sorted[..k.min(n)];
                let sum = ids.iter().map(|&j| scores[j]).sum::<f32>() + 1e-20;
                let expected: Vec<_> = ids.iter().map(|&j| if k > 1 { scores[j] / sum } else { scores[j] }).map(|w| w * 1.5).collect();
                assert_eq!(got.experts, ids.iter().map(|&j| j as u32).collect::<Vec<_>>());
                assert_eq!(got.weights, expected);
            }
        }
    }

    #[test]
    fn parallel_routes_match_sequential_mixed_rows() {
        let (t, n) = (2 * PARALLEL_ROWS + 1, 384);
        let logits: Vec<_> = (0..t * n).map(|i| (i % 137) as f32 * 0.125 - 8.0).collect();
        let bias: Vec<_> = (0..n).map(|i| (i % 13) as f32 / 32.0).collect();
        let image_bias: Vec<_> = bias.iter().rev().copied().collect();
        let mask: Vec<_> = (0..t).map(|i| i % 3 == 1).collect();
        let got = route_rows(&logits, &bias, Some((&image_bias, &mask)), t, 6, 1.5);
        assert_eq!(got.len(), t);
        let mut order: Vec<_> = (0..n).collect();
        for (i, row) in logits.chunks_exact(n).enumerate() {
            let scores: Vec<_> = row.iter().map(|&v| softplus(v).sqrt()).collect();
            let expected = select_route(&scores, if mask[i] { &image_bias } else { &bias }, &mut order, 6, 1.5);
            assert_eq!(got[i].experts, expected.experts);
            assert!(got[i].weights.iter().zip(&expected.weights).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    #[test]
    fn six_routes_reuse_the_gather_buffer_and_sum_in_id_order() {
        let (t, d) = (PARALLEL_ROWS + 3, 37);
        let x: Vec<_> = (0..t * d).map(|i| i as f32).collect();
        let mut scratch = vec![f32::NAN; t * d * 6];
        let base = scratch.as_ptr();
        for shift in [0, 4] {
            let routes: Vec<_> = (0..t).map(|i| Route {
                experts: (0..6).rev().map(|e| ((e + i + shift) % 9) as u32).collect(),
                weights: vec![1.0; 6],
            }).collect();
            let rows = gather_rows(&routes, &[0, 1, 2, 3, 4, 5, 6, 7, 8], &x, d, Some(&mut scratch));
            assert_eq!(rows[0].1.as_ptr(), base);
            let mut outs = Vec::new();
            let mut expected = vec![0.0; t * d];
            for (e, (toks, xs, _)) in rows.into_iter().enumerate() {
                let mut out = Vec::with_capacity(xs.len());
                for (&i, row) in toks.iter().zip(xs.chunks_exact(d)) {
                    assert!(routes[i].experts.contains(&(e as u32)));
                    assert_eq!(row, &x[i * d..(i + 1) * d]);
                    for j in 0..d {
                        let v = if j == 0 { -0.0 } else { [1e16, -1e16, 1.0, -0.75, 0.125, 1e-5][(j + e) % 6] };
                        out.push(v);
                        expected[i * d + j] += v;
                    }
                }
                outs.push((toks, out));
            }
            let mut shared: Vec<_> = x.iter().map(|v| -v / 137.0).collect();
            for (dst, &v) in expected.iter_mut().zip(&shared) {
                *dst = to_bf16(*dst + v);
            }
            combine_rows(&mut shared, &outs, d, 6, false);
            assert!(shared.iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    #[test]
    fn packed_prompt_rows_match_expanded_bit_for_bit() {
        let (n, d) = (PARALLEL_ROWS + 1, 514);
        for k in [3, 6] {
            let mut expanded = Vec::new();
            let mut packed = Vec::new();
            for e in 0..k + 1 {
                let toks: Vec<_> = (0..n).filter(|i| i % (k + 1) != e).collect();
                let values: Vec<_> = (0..toks.len() * d).map(|i| {
                    if i % d == 0 {
                        -0.0
                    } else if i % d == 1 {
                        // The high lane turns the packed word into a NaN as
                        // f32. Its bits must still pass through untouched.
                        f32::INFINITY
                    } else {
                        to_bf16([1e16, -1e16, 0.125, -0.25, 1.0, 1e-5, -0.0][(i + e) % 7])
                    }
                }).collect();
                let words = values.chunks_exact(2).map(|v| f32::from_bits((v[0].to_bits() >> 16) | v[1].to_bits())).collect();
                packed.push((toks.clone(), words));
                expanded.push((toks, values));
            }
            let mut a: Vec<_> = (0..n * d).map(|i| if i % d == 0 { -0.0 } else { i as f32 / 137.0 }).collect();
            let mut b = a.clone();
            combine_rows(&mut a, &expanded, d, k, false);
            combine_rows(&mut b, &packed, d, k, true);
            assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }

    #[test]
    fn prompt_rows_keep_expert_order_and_add_shared_last() {
        let n = PARALLEL_ROWS + 1;
        let x: Vec<_> = (0..n * 3).map(|i| i as f32).collect();
        let routes: Vec<_> = (0..n).map(|i| Route { experts: vec![7, 4, (i % 2) as u32], weights: vec![1.0; 3] }).collect();
        let mut scratch = Vec::new();
        let rows = gather_rows(&routes, &[0, 1, 4, 7], &x, 3, Some(&mut scratch));
        let mut outs = Vec::new();
        for ((toks, xs, _), v) in rows.into_iter().zip([1e16, 1e16, -1e16, 1.0]) {
            for (row, &i) in xs.chunks_exact(3).zip(&toks) {
                assert_eq!(row, &x[i * 3..i * 3 + 3]);
            }
            outs.push((toks, vec![v; xs.len()]));
        }
        let mut y = x.clone();
        combine_rows(&mut y, &outs, 3, 3, false);
        assert_eq!(y, x.iter().map(|v| to_bf16(1.0 + v)).collect::<Vec<_>>());
    }

    #[test]
    fn gathered_rows_match_one_scan_per_expert() {
        let routes = [
            Route { experts: vec![9, 1], weights: vec![0.3, 1.2] },
            Route { experts: vec![2, 9], weights: vec![0.7, 0.8] },
            Route { experts: vec![1, 2], weights: vec![1.1, 0.4] },
        ];
        let x = [0., 1., 2., 3., 4., 5.];
        for rows in 1..=routes.len() {
            let mut used: Vec<_> = routes[..rows].iter().flat_map(|r| r.experts.iter().copied()).collect();
            used.sort_unstable();
            used.dedup();
            let mut scratch = Vec::new();
            let gathered = gather_rows(&routes[..rows], &used, &x, 2, Some(&mut scratch));
            for (&e, got) in used.iter().zip(gathered) {
                let mut want = (Vec::new(), Vec::new(), Vec::new());
                for (i, r) in routes[..rows].iter().enumerate() {
                    if let Some(j) = r.experts.iter().position(|&id| id == e) {
                        want.0.push(i);
                        want.1.extend_from_slice(&x[2 * i..2 * i + 2]);
                        want.2.push(r.weights[j]);
                    }
                }
                if rows == 1 {
                    assert!(std::ptr::eq(got.1.as_ref(), &x[..2]));
                }
                assert_eq!((got.0, got.1.into_owned(), got.2), want);
            }
        }
    }
}

#[cfg(test)]
mod uses_tests {
    use super::*;

    /// The counts are a call's worth each, halve once every [`USES_AGE_STEPS`] decode steps, give a start-up its order
    /// (the most used first, then every layer's expert e before any layer's e + 1), and carry over to another run of
    /// the same shape and to no other.
    #[test]
    fn the_counts_age_and_order_a_start_up() {
        let uses = Uses::new(3, 4);
        assert_eq!(uses.shape(), (3, 4));
        for _ in 0..6 {
            uses.add(2, &[1, 3]);
        }
        uses.add(0, &[3]);
        uses.add(0, &[3, 9]);
        assert_eq!((uses.of(2, 1), uses.of(2, 3), uses.of(0, 3), uses.of(1, 0), uses.of(0, 9)), (6, 6, 2, 0, 0));
        assert_eq!(uses.order()[..6], [(2, 1), (2, 3), (0, 3), (0, 0), (1, 0), (2, 0)]);
        assert_eq!(uses.order().len(), 12);
        assert_eq!((0..USES_AGE_STEPS - 1).filter(|_| uses.step()).count(), 0);
        assert!(uses.step(), "the last of the steps halves");
        assert_eq!((uses.of(2, 1), uses.of(0, 3)), (3, 1));
        let next = Uses::new(3, 4);
        assert!(next.seed(&uses.counts()) && next.counts() == uses.counts());
        assert!(!Uses::new(3, 5).seed(&uses.counts()), "another shape's counts are not taken");
    }
}
