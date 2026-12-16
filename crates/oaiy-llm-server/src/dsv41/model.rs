//! The DeepSeek-V4.1 backbone (reference `Transformer`, `Block`): embed ->
//! 4 hyper-connection copies -> 40 blocks (Engram in front of layers 1 and
//! 14) -> collapse -> norm -> head. CPU reference path: every trunk weight
//! resident in RAM in its stored form, routed experts through the expert
//! cache. DSpark's drafter is `crate::dsv41::dspark`; vision is not built here (docs/DEEPSEEK_V41.md).

use std::path::Path;
use std::sync::Arc;

use oaiy_engine::ecache::Ecache;
use oaiy_engine::{CachePolicy, Error, Result};
use rayon::prelude::*;

use crate::dsv41::attention::{AttnState, Attention, DeviceCaches, Newer, Shared};
use crate::dsv41::config::Config;
use crate::dsv41::engram::{Engram, NgramHasher};
use crate::dsv41::expert::{ExpertFormat, SafetensorsExpertStore};
use crate::dsv41::hc::{self, HcParams, Mix, HC};
use crate::dsv41::linear::{load_vec, Out, Weight};
use crate::dsv41::moe::{Experts, Moe};
use crate::dsv41::ops::{rmsnorm, rmsnorm_row, Rope};
use crate::dsv41::safetensors::StIndex;

pub struct ModelOptions {
    /// Longest sequence (prompt + generation); sizes every cache.
    pub max_seq: usize,
    /// RAM for the routed-expert cache (0 = read every expert every time).
    pub expert_cache_bytes: usize,
    /// Bypass the page cache for expert reads.
    pub direct_io: bool,
}

impl Default for ModelOptions {
    fn default() -> Self {
        ModelOptions { max_seq: 4096, expert_cache_bytes: 16 << 30, direct_io: true }
    }
}

struct Layer {
    attn: Attention,
    moe: Moe,
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    hc_attn: HcParams,
    hc_ffn: HcParams,
    engram: Option<Engram>,
}

pub struct Model {
    pub cfg: Config,
    embed: Weight,
    norm: Vec<f32>,
    head: Weight,
    layers: Vec<Layer>,
    hasher: NgramHasher,
    states: Vec<AttnState>,
    shared: Shared,
    experts: Experts,
    max_seq: usize,
    /// Whether a decode step's mixing is made on the device where it holds the projections (true unless
    /// OAIY_DSV41_HOST_MIXING=1, or [`Model::set_device_mixing`]): within roundings of the host's.
    device_mixing: bool,
    /// A decode step's attention made on the device ([`Model::attend_on`]): its caches there. With `attend_check`, the
    /// host's is made as before and the device's against it, from the host's caches, what it found in `attend_found`.
    attend: Option<DeviceCaches>,
    attend_check: bool,
    attend_found: AttendCheck,
    /// The images of the prompt being read ([`Model::set_images`]): the rows of their spans' tokens.
    images: Vec<ImageSpan>,
    /// The running forward's rows that are an image's tokens (empty: none).
    image_mask: Vec<bool>,
}

/// An image in the sequence: from position `start`, `rows.len() / dim` tokens take these rows as their input in place
/// of their token's embedding (the tower's span, [`crate::dsv41::vision::span_rows`]), choose their experts by the image
/// bias and take no part in Engram's n-grams. A span may begin before a forward's rows and end after them; each forward
/// uses the part it covers.
#[derive(Clone, Debug)]
pub struct ImageSpan {
    pub start: usize,
    pub rows: Arc<Vec<f32>>,
}

/// Each row's image row for positions `start..start + t`, where it is an image's token.
fn image_rows(images: &[ImageSpan], start: usize, t: usize, d: usize) -> Result<Vec<Option<&[f32]>>> {
    let mut rows = vec![None; t];
    for span in images {
        if !span.rows.len().is_multiple_of(d) {
            return Err(Error::Arg("an image span's rows are not whole embeddings".into()));
        }
        let n = span.rows.len() / d;
        for p in span.start.max(start)..(span.start + n).min(start + t) {
            rows[p - start] = Some(&span.rows[(p - span.start) * d..(p - span.start + 1) * d]);
        }
    }
    Ok(rows)
}

/// What a check of a decode step's attention on the device found, layer by layer (OAIY_DSV41_GPU_ATTENTION=check): the
/// heads' outputs' and the mixing's largest differences from the host's, and of the rows it kept and the picks it
/// made, how many were the host's to the bit.
#[derive(Default)]
struct AttendCheck {
    layers: usize,
    /// (largest difference over the host's largest magnitude, its layer)
    o: (f32, usize),
    mix: f32,
    /// (what, the same to the bit, of, largest relative difference)
    rows: Vec<(&'static str, usize, usize, f32)>,
    /// (the same set, of; of the layers past a ratio of 1 and of 1)
    picks: [(usize, usize); 2],
    /// Diagnostic lines collected when `attend_check` is enabled (returned via [`Model::attend_check_report`], never printed from library code).
    notes: Vec<String>,
}

impl AttendCheck {
    fn row(&mut self, what: &'static str, got: &[f32], want: &[f32]) {
        let exact = got.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()) && got.len() == want.len();
        let rel = largest_rel(got, want);
        match self.rows.iter_mut().find(|r| r.0 == what) {
            Some(r) => {
                r.1 += usize::from(exact);
                r.2 += 1;
                r.3 = r.3.max(rel);
            }
            None => self.rows.push((what, usize::from(exact), 1, rel)),
        }
    }

    fn line(&self, pos: usize) -> String {
        let rows: Vec<String> = self.rows.iter().map(|(what, same, of, rel)| format!("{what}s {same}/{of} to the bit (at most {rel:.1e} off)")).collect();
        format!(
            "attention check at {pos}: {} layers; heads' outputs at most {:.2e} off (layer {}), mixing {:.2e}; {}; picks the same {}/{} (ratio 2), {}/{} (ratio 1)",
            self.layers,
            self.o.0,
            self.o.1,
            self.mix,
            rows.join(", "),
            self.picks[0].0,
            self.picks[0].1,
            self.picks[1].0,
            self.picks[1].1
        )
    }
}

/// The largest difference of `got` from `want` over `want`'s largest magnitude.
fn largest_rel(got: &[f32], want: &[f32]) -> f32 {
    let most = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    got.iter().zip(want).fold(0.0f32, |m, (a, b)| m.max((a - b).abs())) / most
}

/// Intermediate-value sink for tests and debugging: `(name, values)`.
pub type Trace<'a> = &'a mut dyn FnMut(&str, &[f32]);

/// Teacher forcing for tests: given layer `l >= 1`, the stream and `pre_mix`
/// to feed it (normally the previous layer's output), replacing what this
/// model computed. Isolates each layer's error from everything upstream.
pub type Teacher<'a> = &'a dyn Fn(usize) -> Result<(Vec<f32>, Vec<[f32; HC]>)>;

/// What the golden-file tests drive: the CPU [`Model`] and the GPU model
/// (dsv41-cuda) both implement it, so one test suite validates both.
pub trait Backbone {
    fn config(&self) -> &Config;
    fn config_mut(&mut self) -> &mut Config;
    /// Forward with optional teacher forcing; `trace` receives the same
    /// names as [`Model::forward`] (`layerNN.out`, `.attn_out`, ...).
    fn forward_traced(&mut self, ids: &[u32], start_pos: usize, teacher: Option<Teacher<'_>>, trace: Trace<'_>) -> Result<Vec<f32>>;
}

impl Backbone for Model {
    fn config(&self) -> &Config {
        &self.cfg
    }
    fn config_mut(&mut self) -> &mut Config {
        &mut self.cfg
    }
    fn forward_traced(&mut self, ids: &[u32], start_pos: usize, teacher: Option<Teacher<'_>>, trace: Trace<'_>) -> Result<Vec<f32>> {
        self.forward_impl(ids, start_pos, teacher, trace, &mut Rows::last())
    }
}

/// What a forward hands back of its rows: the last one's logits or every row's, and for a drafter what it reads of the
/// trunk at the layers `targets`, of the rows from `from` on ([`Model::forward_rows`]).
struct Rows<'a> {
    all: bool,
    targets: &'a [usize],
    from: usize,
    features: Vec<f32>,
}

impl Rows<'_> {
    fn last() -> Self {
        Rows { all: false, targets: &[], from: 0, features: Vec::new() }
    }
}

impl Model {
    /// Load the trunk from `model_dir` (the checkpoint, used in place) and the
    /// Engram precompute from `engram_meta`.
    pub fn load(model_dir: &Path, engram_meta: &Path, opts: &ModelOptions) -> Result<Model> {
        // (a GGUF of the checkpoint: its tensors under the same names, its hyperparameters its metadata's)
        let (cfg, idx, engram_pad, hashes) = match crate::dsv41::gguf_file::backbone(model_dir) {
            Some(_) => {
                let opened = crate::dsv41::gguf_file::open(model_dir)?;
                (opened.config, opened.index, Some(opened.engram_pad), opened.hashes)
            }
            None => (Config::load(model_dir)?, StIndex::open(model_dir)?, None, None),
        };
        if opts.max_seq == 0 || !opts.max_seq.is_multiple_of(2) {
            return Err(Error::Arg("max_seq must be a positive even number".into()));
        }
        let rope_window = Arc::new(Rope::new(cfg.rope_head_dim, opts.max_seq, 0, cfg.rope_theta, cfg.rope_factor, cfg.beta_fast, cfg.beta_slow));
        let rope_compress = Arc::new(Rope::new(
            cfg.rope_head_dim,
            opts.max_seq,
            cfg.original_seq_len,
            cfg.compress_rope_theta,
            cfg.rope_factor,
            cfg.beta_fast,
            cfg.beta_slow,
        ));
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let rope = if cfg.ratio(l) > 0 { rope_compress.clone() } else { rope_window.clone() };
            let p = format!("layers.{l}");
            let mut moe = Moe::load(&idx, l)?;
            let image_bias = format!("{p}.ffn.gate.bias_vl");
            if engram_pad.is_some() && idx.get(&image_bias).is_some() {
                moe.set_image_bias(load_vec(&idx, &image_bias)?)?;
            }
            layers.push(Layer {
                attn: Attention::load(&idx, &cfg, l, rope)?,
                moe,
                attn_norm: load_vec(&idx, &format!("{p}.attn_norm.weight"))?,
                ffn_norm: load_vec(&idx, &format!("{p}.ffn_norm.weight"))?,
                hc_attn: HcParams::load(&idx, &p, "attn")?,
                hc_ffn: HcParams::load(&idx, &p, "ffn")?,
                engram: if cfg.engram_layer_ids.contains(&l) { Some(Engram::load(&idx, &cfg, l)?) } else { None },
            });
        }
        let states = layers.iter().map(|ly| ly.attn.new_state(&cfg, opts.max_seq)).collect();
        let store = SafetensorsExpertStore::open(&idx, cfg.n_layers as u32, cfg.n_routed_experts as u32, opts.direct_io)?;
        let format = store.format().clone();
        // A mixed-quant GGUF can have many more small layers than large ones. Paying the largest
        // record's size for all of them would leave tens of GiB of padding in the RAM tier.
        let cache = match &format {
            ExpertFormat::Gguf { layers, .. } => {
                let sizes = layers.iter().map(ExpertFormat::gguf_record_bytes).collect();
                Ecache::with_layer_sizes(opts.expert_cache_bytes, sizes, CachePolicy::Lfru)
            }
            _ => Ecache::new(opts.expert_cache_bytes, format.record_bytes(), CachePolicy::Lfru),
        };
        Ok(Model {
            embed: Weight::load(&idx, "embed")?,
            norm: load_vec(&idx, "norm.weight")?,
            head: Weight::load(&idx, "head")?,
            // (a GGUF carries its n-gram hashing beside its weights)
            hasher: match (hashes, engram_pad) {
                (Some(params), _) => NgramHasher::new(params, &cfg, opts.max_seq)?,
                (_, Some(pad)) if idx.get("engram.token_map").is_some() => NgramHasher::from_index(&idx, "engram.", pad, &cfg, opts.max_seq)?,
                _ => NgramHasher::load(engram_meta, &cfg, opts.max_seq)?,
            },
            layers,
            states,
            shared: Shared::default(),
            experts: Experts {
                // Every hardware thread for the routed experts (a decode step's at once, a prompt's spread out).
                pool: Some(crate::dsv41::cpu_experts::CpuExperts::new(0)),
                kernel: crate::dsv41::cpu_experts::fp4_rows,
                tokens: crate::dsv41::cpu_experts::fp4_tokens,
                gpu: None,
                store: Arc::new(store),
                cache: Arc::new(cache),
                refill: crate::dsv41::moe::Refill::default(),
                uses: crate::dsv41::moe::Uses::new(cfg.n_layers, cfg.n_routed_experts),
                format,
            },
            max_seq: opts.max_seq,
            device_mixing: std::env::var("OAIY_DSV41_HOST_MIXING").as_deref() != Ok("1"),
            attend: None,
            attend_check: false,
            attend_found: AttendCheck::default(),
            images: Vec::new(),
            image_mask: Vec::new(),
            cfg,
        })
    }

    /// Make each decode step's attention on `dev` (the device that holds the trunk's weights), in each layer's one call
    /// with its output and its router's: its caches there, the host's kept for prompts and brought over to whichever
    /// side is behind. With `check`, the host makes it as before and the device too, from the host's caches, each step's
    /// differences said. Its caches' bytes on the device.
    pub fn attend_on(&mut self, dev: Arc<dyn ggml_rs::chain::DeviceChain>, check: bool) -> usize {
        let attns: Vec<&Attention> = self.layers.iter().map(|ly| &ly.attn).collect();
        let caches = DeviceCaches::new(dev, &self.cfg, &attns, self.max_seq);
        let bytes = caches.bytes();
        self.attend = Some(caches);
        self.attend_check = check;
        bytes
    }

    /// Diagnostic lines from the most recent forward when `attend_on(..., true)` is enabled.
    pub fn attend_check_report(&self) -> &[String] {
        &self.attend_found.notes
    }

    /// Whether a forward of `t` rows at `start_pos` makes its attention on the device, the caches brought over to the
    /// side that makes it: a decode step within the device's reach there, anything else here.
    fn attend_where(&mut self, t: usize, start_pos: usize) -> bool {
        let Model { attend, states, cfg, attend_check, attend_found, .. } = self;
        let Some(dc) = attend.as_mut() else { return false };
        let device = t == 1 && start_pos < dc.reach;
        if device {
            if dc.newer == Newer::Host {
                dc.upload(cfg, states, start_pos);
                // (a check: the caches read back as they went, the same)
                if *attend_check {
                    let mut back = states.clone();
                    dc.download(cfg, &mut back, start_pos);
                    let same = back.iter().zip(states.iter()).filter(|(a, b)| a.same_as(b)).count();
                    attend_found.notes.push(format!(
                        "attention check: the caches of {start_pos} positions to the device and back, {same} of {} layers' the same",
                        states.len()
                    ));
                }
            }
            dc.newer = if *attend_check { Newer::Neither } else { Newer::Device };
        } else {
            if dc.newer == Newer::Device {
                dc.download(cfg, states, start_pos);
            }
            dc.newer = Newer::Host;
        }
        dc.upto = start_pos + t;
        device
    }

    /// The host's caches as up to date as the device's (a decode step's attention made there wrote only its own).
    fn caches_here(&mut self) {
        let Model { attend, states, cfg, .. } = self;
        if let Some(dc) = attend.as_mut().filter(|dc| dc.newer == Newer::Device) {
            dc.download(cfg, states, dc.upto);
            dc.newer = Newer::Neither;
        }
    }

    /// Make a decode step's mixing on the device where it holds the projections (`on`), or here.
    pub fn set_device_mixing(&mut self, on: bool) {
        self.device_mixing = on;
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub fn expert_cache(&self) -> &Ecache {
        &self.experts.cache
    }

    /// Where the routed experts' records are read from.
    pub fn expert_store(&self) -> &Arc<dyn oaiy_engine::store::WeightStore> {
        &self.experts.store
    }

    /// What the routed experts' records hold.
    pub fn expert_format(&self) -> &crate::dsv41::expert::ExpertFormat {
        &self.experts.format
    }

    /// Every routed expert's uses of late ([`crate::dsv41::moe::Uses`]).
    pub fn expert_uses(&self) -> &crate::dsv41::moe::Uses {
        &self.experts.uses
    }

    /// Run `ids` at positions `start_pos..` (a prefill at 0, then one token at
    /// a time) and return the last position's logits (f32, `[vocab]`).
    pub fn forward(&mut self, ids: &[u32], start_pos: usize, trace: Trace<'_>) -> Result<Vec<f32>> {
        self.forward_impl(ids, start_pos, None, trace, &mut Rows::last())
    }

    /// Read one ordinary prompt chunk, retaining an earlier window without
    /// splitting the forward pass or recomputing any expert projections.
    pub(crate) fn forward_with_prefix(&mut self, ids: &[u32], start: usize, at: usize) -> Result<Option<crate::dsv41::attention::PrefixWindow>> {
        self.shared.prefix = crate::dsv41::attention::PrefixWindow::new(&self.cfg, at, start, ids.len());
        let result = self.forward(ids, start, &mut |_, _| {});
        let prefix = self.shared.prefix.take();
        result?;
        Ok(prefix.filter(|p| p.complete(self.cfg.n_layers)))
    }

    /// [`forward`](Self::forward) with every row's logits where `all` (`[t, vocab]`: a draft's check, each row's choice
    /// of the next token), and the rows' from `from` on mean of the four streams entering each of the layers `targets`
    /// (after their Engram), rounded to bf16 and laid end to end (`[t - from, targets.len() * dim]`: what DSpark's
    /// drafter reads of the trunk; a long prompt's last rows are all it keeps).
    pub fn forward_rows(&mut self, ids: &[u32], start_pos: usize, targets: &[usize], all: bool, from: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let from = from.min(ids.len());
        let mut rows = Rows { all, targets, from, features: vec![0.0; (ids.len() - from) * targets.len() * self.cfg.dim] };
        let logits = self.forward_impl(ids, start_pos, None, &mut |_, _| {}, &mut rows)?;
        Ok((logits, rows.features))
    }

    /// [`forward`](Self::forward), but every layer after the first starts
    /// from `teacher`'s stream instead of the previous layer's output.
    pub fn forward_teacher(&mut self, ids: &[u32], start_pos: usize, teacher: Teacher<'_>, trace: Trace<'_>) -> Result<Vec<f32>> {
        self.forward_impl(ids, start_pos, Some(teacher), trace, &mut Rows::last())
    }

    fn forward_impl(&mut self, ids: &[u32], start_pos: usize, teacher: Option<Teacher<'_>>, trace: Trace<'_>, rows: &mut Rows<'_>) -> Result<Vec<f32>> {
        let (d, t) = (self.cfg.dim, ids.len());
        if t == 0 || start_pos + t > self.max_seq {
            return Err(Error::Arg(format!("{t} tokens at {start_pos} do not fit max_seq {}", self.max_seq)));
        }
        self.attend_found = AttendCheck::default();
        let on_device = self.attend_where(t, start_pos);
        // (an image's tokens take its span's rows in place of their embedding, and no part in the n-grams)
        let pictured = image_rows(&self.images, start_pos, t, d)?;
        self.image_mask = if pictured.iter().any(Option::is_some) { pictured.iter().map(Option::is_some).collect() } else { Vec::new() };
        let hashes = self.hasher.forward_masked(ids, start_pos, (!self.image_mask.is_empty()).then_some(&self.image_mask[..]))?;
        trace("engram_hashes", &hashes.iter().map(|&v| v as f32).collect::<Vec<_>>());

        let mut emb = vec![0.0f32; t * d];
        for (i, &id) in ids.iter().enumerate() {
            if id as usize >= self.cfg.vocab_size {
                return Err(Error::Arg(format!("token {id} outside the vocabulary")));
            }
            match pictured[i] {
                Some(row) => emb[i * d..(i + 1) * d].copy_from_slice(row),
                None => self.embed.row(id as usize, &mut emb[i * d..(i + 1) * d]),
            }
        }
        drop(pictured);
        trace("embed", &emb);
        let mut h = token_rows(t, HC * d, |i, row| {
            for copy in row.chunks_exact_mut(d) {
                copy.copy_from_slice(&emb[i * d..(i + 1) * d]);
            }
        });
        // The stream now holds the embeddings. Reuse their 80 MiB at 4,096 rows
        // for each layer's attention input and then its FFN input.
        let mut input = emb;
        let mut pre_mix: Vec<[f32; HC]> = vec![[1.0, 0.0, 0.0, 0.0]; t];

        let cols = self.hasher.cols();
        let n_eng = self.cfg.engram_layer_ids.len();
        // Every Engram layer's rows asked of its table now: they come from the drive while the layers before it run
        // (a fresh subject's step waited some 5 ms for them at the layers, a familiar one's page cache a fraction).
        let mut begun: Vec<Option<crate::dsv41::engram::Begun>> = Vec::with_capacity(self.layers.len());
        for ly in &self.layers {
            begun.push(match &ly.engram {
                Some(eg) => {
                    let hs: Vec<i64> = (0..t)
                        .flat_map(|i| hashes[(i * n_eng + eg.hash_index) * cols..(i * n_eng + eg.hash_index + 1) * cols].iter().copied())
                        .collect();
                    Some(eg.begin(&hs)?)
                }
                None => None,
            });
        }
        // Keep both residual buffers across the layers. At 4,096 rows each is 320 MiB.
        let mut intermediate = Vec::new();
        // The six routed inputs can occupy 480 MiB at 4,096 rows. Reuse their
        // pages between layers, releasing them when the prompt chunk ends.
        let mut routed = Vec::new();
        // One [t, dim] buffer passes from attention to the shared expert,
        // then through the routed sum to the next layer's attention.
        let mut projection = Vec::new();
        // Teacher forcing can replace both the stream and the coefficients
        // between layers. Only prepare the next input across unchanged boundaries.
        let chain_inputs = t >= 128 && teacher.is_none() && !on_device;
        for l in 0..self.cfg.n_layers {
            if let (Some(teach), true) = (teacher, l > 0) {
                let (th, tp) = teach(l)?;
                if th.len() != h.len() || tp.len() != t {
                    return Err(Error::Arg(format!("teacher input for layer {l} has the wrong shape")));
                }
                h = th;
                pre_mix = tp;
            }
            if let (Some(eg), Some(rows)) = (&self.layers[l].engram, begun[l].take()) {
                let looking_up = std::time::Instant::now();
                eg.forward_begun_in_place(&self.cfg, &mut h, t, rows, (!self.image_mask.is_empty()).then_some(&self.image_mask[..]))?;
                crate::dsv41::profile::add(crate::dsv41::profile::Part::Engram, looking_up);
            }
            if let Some(at) = rows.targets.iter().position(|&target| target == l) {
                let width = rows.targets.len() * d;
                for i in rows.from..t {
                    let streams = &h[i * HC * d..(i + 1) * HC * d];
                    let r = i - rows.from;
                    let out = &mut rows.features[r * width + at * d..r * width + (at + 1) * d];
                    for (f, o) in out.iter_mut().enumerate() {
                        *o = crate::dsv41::formats::to_bf16((0..HC).map(|s| streams[s * d + f]).sum::<f32>() / HC as f32);
                    }
                }
            }
            let next_pre = self.block(l, &mut h, &mut intermediate, &mut input, &mut routed, &mut projection, t, start_pos, &pre_mix, on_device, chain_inputs, trace)?;
            // Let the refill thread finish transfers as subsequent layers run. Waiting for
            // a whole pass would exhaust the small pool of device readback buffers.
            if matches!(self.experts.format, ExpertFormat::Gguf { .. }) {
                self.experts.settle_tiers();
            }
            pre_mix = next_pre;
            trace(&format!("layer{l:02}.out"), &h);
            trace(&format!("layer{l:02}.pre_mix"), &pre_mix.iter().flatten().copied().collect::<Vec<_>>());
        }

        if on_device && self.attend_check {
            let summary = self.attend_found.line(start_pos);
            self.attend_found.notes.push(summary);
            // (OAIY_DSV41_GPU_ATTENTION=check is asked for to be read, and nothing reads `attend_check_report` for
            // it: what the step found is said here, as it was)
            for note in &self.attend_found.notes {
                eprintln!("    {note}");
            }
        }
        if let Some(gpu) = &self.experts.gpu {
            gpu.pass_done(t, &self.experts.cache, self.experts.store.as_ref());
        }
        self.experts.settle_tiers();
        // The experts' counts of uses age as the tokens go by, and the RAM cache's own with them: both then say what
        // has been used of late.
        if t == 1 && self.experts.uses.step() {
            self.experts.cache.decay();
        }
        let first = if rows.all { 0 } else { t - 1 };
        let x: Vec<f32> = (first..t).flat_map(|i| hc::pre(&h[i * HC * d..(i + 1) * HC * d], &pre_mix[i])).collect();
        let x = rmsnorm(&x, &self.norm, self.cfg.norm_eps);
        let logits = self.head.forward(&x, t - first, Out::F32);
        trace("logits", &logits);
        Ok(logits)
    }

    /// One `Block`: attention and MoE, each between `hc_pre` and `hc_post`.
    /// The mix a sublayer computes is used by the next one, so this returns
    /// the FFN's `pre` for the next block's attention.
    #[allow(clippy::too_many_arguments)]
    fn block(
        &mut self,
        l: usize,
        stream: &mut [f32],
        intermediate: &mut Vec<f32>,
        x: &mut [f32],
        routed: &mut Vec<f32>,
        projection: &mut Vec<f32>,
        t: usize,
        start_pos: usize,
        pre_mix: &[[f32; HC]],
        on_device: bool,
        chain_inputs: bool,
        trace: Trace<'_>,
    ) -> Result<Vec<[f32; HC]>> {
        use crate::dsv41::linear::Step;
        let Model { cfg, layers, states, shared, experts, device_mixing, attend, attend_check, attend_found, image_mask, .. } = self;
        let image = (!image_mask.is_empty()).then_some(&image_mask[..]);
        let ly = &layers[l];
        // Use one rule at both ends of a boundary. Engram changes the stream
        // before attention, so its layer must collapse the updated rows itself.
        let prepared = |i: usize| chain_inputs && i > 0 && i < cfg.n_layers && layers[i].engram.is_none();
        let (d, eps) = (cfg.dim, cfg.norm_eps);
        // token i's [HC, dim] stream inside a [t, HC, dim] buffer
        let tok = |i: usize| i * HC * d..(i + 1) * HC * d;
        // Each token's mixing on its own, so spread over the threads: the same results. One by one, a 2,000-token
        // prompt's dot products alone took 29 s (24 of HC * dim a token, twice a layer; `hc`'s timing test).
        let (iters, hc_eps) = (cfg.hc_sinkhorn_iters, cfg.hc_eps);
        let mixes = |x: &[f32], p: &HcParams| -> Vec<Mix> {
            let mix = |i| hc::mixes(&x[tok(i)], p, eps, iters, hc_eps);
            if t == 1 { vec![mix(0)] } else { (0..t).into_par_iter().map(mix).collect() }
        };

        // A long prompt's experts of this layer are read while its attention runs, until its router has chosen.
        let experts: &Experts = experts;
        let n_experts = cfg.n_routed_experts as u32;
        let stop = std::sync::atomic::AtomicBool::new(false);
        // (the step's attention made on the device: its caches there; with a check, the host's made as before and the
        // device's beside it from the host's caches; a prompt's chunk's there too where they are, its own program)
        let caches = attend.as_ref().filter(|_| t > 1);
        let attend = attend.as_ref().filter(|_| on_device);
        let check = *attend_check;
        let (h1, m, ffn_mix) = std::thread::scope(|scope| -> Result<_> {
            let h = &*stream;
            if t >= crate::dsv41::moe::PREFETCH_TOKENS {
                let stop = &stop;
                scope.spawn(move || experts.prefetch(l as u32, n_experts, stop));
            }
            // A decode step's mixing projections where a device holds them: made in the sublayer's own call there (the
            // attention's projections of x, the router's), the host making only their cheap tail; else all of it here.
            let (side_attn, side_ffn) = if t == 1 && *device_mixing { (ly.hc_attn.on_device(), ly.hc_ffn.on_device()) } else { (None, None) };
            let mixing = std::time::Instant::now();
            // The coefficients only take effect *after* attention or MoE. For a batch
            // let the CPU compute them while the device works on the same sublayer.
            let overlap = t >= 32 && caches.is_some();
            if !prepared(l) {
                fill_rows(x, d, |i, row| {
                    hc::pre_into(&h[tok(i)], &pre_mix[i], row);
                    rmsnorm_row(row, &ly.attn_norm, eps);
                });
            }
            // Get the attention input ready before the much longer mixing
            // projections compete for the same CPU workers.
            let pending = overlap.then(|| scope.spawn(|| mixes(h, &ly.hc_attn)));
            crate::dsv41::profile::add(crate::dsv41::profile::Part::Mixing, mixing);
            let mut foretold = None;
            let tail = match (attend, side_attn, side_ffn) {
                // A decode step's attention on the device: there, with its mixing, its output and the router's call, in
                // one program (the queries' call before the host's attention, and the round trip between, gone).
                (Some(dc), Some(aw), Some(fw)) if !check => {
                    let words = dc.words(cfg, l, start_pos, hc::sumsq(h));
                    let mut steps: Vec<Step<'_>> = vec![Step::Input(x), Step::Input(h), Step::Input(&words)];
                    let program = ly.attn.device_steps(cfg, dc, 0, 2, start_pos, &mut steps).and_then(|o| {
                        let mi = mix_steps(cfg, &ly.hc_attn, aw, 1, 2, &mut steps);
                        let a = ly.attn.output_steps_from(cfg, o, &mut steps)?;
                        run_tail(cfg, ly, experts, l, fw, steps, a, 1, mi)
                    });
                    stop.store(true, std::sync::atomic::Ordering::Relaxed);
                    program.ok_or_else(|| Error::Format(format!("layer {l}: a decode step's attention could not be made on the device")))?
                }
                _ => {
                    // (a check: the device's attention of the step, from the host's caches as the step finds them)
                    let checked = match (attend, side_attn) {
                        (Some(dc), Some(aw)) if check => Some((dc, check_device(cfg, ly, dc, aw, x, h, l, start_pos))),
                        _ => None,
                    };
                    // (OAIY_DSV41_FORETELL=1: the layer's router on the attention's input too, in the same call, and how
                    // much of what it then routes to that foretold, counted for the log: what an upload begun before
                    // attention could know)
                    static FORETELL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let router = ly.moe.router_and_shared()[0];
                    let foretell = t == 1 && matches!(router, crate::dsv41::linear::Weight::Device { .. }) && *FORETELL.get_or_init(|| std::env::var("OAIY_DSV41_FORETELL").as_deref() == Ok("1"));
                    // (the stream as the attention takes it, normed as the FFN norms its own input: the router's way of
                    // seeing it)
                    let ffn_seen = foretell.then(|| {
                        let collapsed = hc::pre(h, &pre_mix[0]);
                        rmsnorm(&collapsed, &ly.ffn_norm, eps)
                    });
                    let mut sides: Vec<(&crate::dsv41::linear::Weight, &[f32])> = side_attn.map(|w| (w, h)).into_iter().collect();
                    if let Some(seen) = &ffn_seen {
                        sides.push((router, &seen[..]));
                    }
                    // (a prompt's chunk attending on the card, where the decode steps' caches are: its output made there)
                    let o = ly.attn.forward_core_into(cfg, x, t, start_pos, states, shared, &sides, caches, std::mem::take(projection));
                    stop.store(true, std::sync::atomic::Ordering::Relaxed);
                    let (o, mut made_sides, projected) = o?;
                    foretold = foretell.then(|| made_sides.pop().expect("the foretelling router's logits"));
                    let attn_proj = made_sides.pop();
                    let mixing = std::time::Instant::now();
                    let attn_mix = match (pending, attn_proj) {
                        (Some(job), _) => job.join().expect("attention mixing"),
                        (None, Some(proj)) => vec![hc::mixes_of(&proj, h, &ly.hc_attn, eps, iters, hc_eps)],
                        (None, None) => mixes(h, &ly.hc_attn),
                    };
                    crate::dsv41::profile::add(crate::dsv41::profile::Part::Mixing, mixing);
                    if let Some((dc, got)) = checked {
                        match got {
                            Some(got) => compare_check(attend_found, cfg, ly, dc, states, shared, l, start_pos, got, &o, &attn_mix[0]),
                            None => attend_found.notes.push(format!("attention check: layer {l}'s program could not be made on the device")),
                        }
                        // (the device's caches then the host's again, as the next layer's step finds them)
                        let picks = ly.attn.roles().2.is_some().then(|| shared.first_picks()).flatten().map(|p| (p, cfg.window_size));
                        dc.upload_step(cfg, states, l, start_pos, picks);
                    }
                    // A decode step's output projection, the hyper-connection's spread of it and the FFN's input (its
                    // collapse and norm), and the router's, the shared expert's and the mixing's projections of those, in
                    // one program on the device where it holds them all: the output's call and the router's were a round
                    // trip each, and the host's mixing and norm between them. Else each as before.
                    let program = side_ffn.filter(|_| !projected).and_then(|fw| {
                        let flat = attn_mix[0].flat();
                        let mut steps = Vec::new();
                        let a = ly.attn.output_steps(cfg, &o, &mut steps)?;
                        let (hi, mi) = (steps.len(), steps.len() + 1);
                        steps.push(Step::Input(h));
                        steps.push(Step::Input(&flat));
                        run_tail(cfg, ly, experts, l, fw, steps, a, hi, mi)
                    });
                    match program {
                        Some(tail) => tail,
                        None => {
                            let a = if projected { o } else { ly.attn.output(cfg, &o, t) };
                            let mixing = std::time::Instant::now();
                            let mut h1 = std::mem::take(intermediate);
                            h1.resize(t * HC * d, 0.0);
                            sublayer_input(&a, h, &attn_mix, &ly.ffn_norm, eps, &mut h1, x);
                            crate::dsv41::profile::add(crate::dsv41::profile::Part::Mixing, mixing);
                            LayerTail::Host { a, h1 }
                        }
                    }
                }
            };
            let mut ffn_mix_here = None;
            let (h1, m, routes, ffn_proj) = match tail {
                LayerTail::Host { a, h1 } => {
                    trace(&format!("layer{l:02}.attn_out"), &a);
                    let (m, routes, proj) = std::thread::scope(|scope| {
                        let pending = overlap.then(|| scope.spawn(|| mixes(&h1, &ly.hc_ffn)));
                        let result = ly.moe.forward_side_in(cfg, x, t, experts, side_ffn.map(|w| (w, &h1[..])), image, routed, a);
                        ffn_mix_here = pending.map(|job| job.join().expect("FFN mixing"));
                        result
                    })?;
                    (h1, m, routes, proj)
                }
                LayerTail::Whole([a, h1, x, logits, proj, shared]) => {
                    let shared = shared.into_iter().map(crate::dsv41::formats::to_bf16).collect();
                    let (m, routes) = ly.moe.forward_from(cfg, &x, t, experts, logits, None, Some(shared), None, image, routed)?;
                    trace(&format!("layer{l:02}.attn_out"), &a);
                    (h1, m, routes, Some(proj))
                }
                LayerTail::Split { x, logits, later } => {
                    // The residual stream is only used after the expert outputs are in.
                    // Collect it with the held experts while the host uploads the misses.
                    let mut rest = None;
                    let finish = || {
                        let [a, h1, proj, shared, ids, outs]: [Vec<f32>; 6] = later().try_into().expect("six deferred reads");
                        rest = Some((a, h1, proj));
                        let shared = shared.into_iter().map(crate::dsv41::formats::to_bf16).collect();
                        (crate::dsv41::moe::Fused::from_read(&ids, &outs, crate::dsv41::moe::FUSED_CANDIDATES, d), shared)
                    };
                    let (m, routes) = ly.moe.forward_from(cfg, &x, t, experts, logits, None, None, Some(Box::new(finish)), image, routed)?;
                    let (a, h1, proj) = rest.expect("the router's held experts were collected");
                    trace(&format!("layer{l:02}.attn_out"), &a);
                    (h1, m, routes, Some(proj))
                }
            };
            let ffn_mix = match (ffn_mix_here, ffn_proj) {
                (Some(m), _) => m,
                (None, Some(proj)) => vec![hc::mixes_of(&proj, &h1, &ly.hc_ffn, eps, iters, hc_eps)],
                (None, None) => mixes(&h1, &ly.hc_ffn),
            };
            if let (Some(logits), Some(r)) = (&foretold, routes.first()) {
                crate::dsv41::profile::foretold(&r.experts, &ly.moe.ranked(logits, 8));
            }
            trace(&format!("layer{l:02}.moe_out"), &m);
            trace(&format!("layer{l:02}.route_ids"), &routes.iter().flat_map(|r| r.experts.iter().map(|&e| e as f32)).collect::<Vec<_>>());
            trace(&format!("layer{l:02}.route_w"), &routes.iter().flat_map(|r| r.weights.iter().copied()).collect::<Vec<_>>());
            Ok((h1, m, ffn_mix))
        })?;
        let mixing = std::time::Instant::now();
        if prepared(l + 1) {
            // The FFN is finished with x. Refill it while the four rounded
            // copies are still local, saving a full stream read next layer.
            sublayer_input(&m, &h1, &ffn_mix, &layers[l + 1].attn_norm, eps, stream, x);
        } else {
            fill_rows(stream, HC * d, |i, row| hc::post_into(&m[i * d..(i + 1) * d], &h1[tok(i)], &ffn_mix[i], row));
        }
        *intermediate = h1;
        *projection = m;
        crate::dsv41::profile::add(crate::dsv41::profile::Part::Mixing, mixing);
        Ok(ffn_mix.iter().map(|m| m.pre).collect())
    }
}

/// The attention's mixing coefficients of the stream (a program's step `hi`) made on the device: `w`, its 24
/// projections, there, and their tail ([`hc::mixes_of`]), its sum of squares the host's in the step's `words`
/// ([`DeviceCaches::words`]). Their step.
fn mix_steps<'a>(cfg: &Config, p: &'a HcParams, w: &'a Weight, hi: usize, words: usize, steps: &mut Vec<crate::dsv41::linear::Step<'a>>) -> usize {
    use crate::dsv41::linear::Step;
    let proj = steps.len();
    steps.push(Step::Mul { w, x: hi, rows: 1 });
    let (base, scale) = p.base_scale();
    let word = crate::dsv41::attention::W_SUMSQ;
    steps.push(Step::HcMix { proj, pos: words, word, base, scale, n: HC * cfg.dim, norm_eps: cfg.norm_eps, iters: cfg.hc_sinkhorn_iters, hc_eps: cfg.hc_eps });
    proj + 1
}

/// A layer's attention followed by a host router, a whole device program, or a device
/// program that releases the router's input and logits ahead of the other reads.
enum LayerTail<'a> {
    Host { a: Vec<f32>, h1: Vec<f32> },
    Whole([Vec<f32>; 6]),
    Split { x: Vec<f32>, logits: Vec<f32>, later: crate::dsv41::linear::Later<'a> },
}

/// What follows a decode step's attention output (the step `a` of `steps`; `hi` the stream's, `mi` the attention's
/// mixing coefficients'): the hyper-connection's spread and the FFN's input (its collapse and norm), the router's, the
/// shared expert's (whole: its activation the host's to the bit) and the FFN mixing's projections (`fw`), run with the
/// steps before them as one program; and the layer's held experts the router likely picks, where the experts' kernel
/// holds them beside the layer's weights, made behind it in a recording submitted after it, the host routing and making
/// the rest meanwhile. The six vectors read (the output, the stream after it, the FFN's input, the router's logits, the
/// mixing's projections, the shared expert's sums) and what gives the held experts'.
#[allow(clippy::too_many_arguments)]
fn run_tail<'a, 'k: 'a>(
    cfg: &Config,
    ly: &'k Layer,
    experts: &'k Experts,
    l: usize,
    fw: &'k Weight,
    mut steps: Vec<crate::dsv41::linear::Step<'a>>,
    a: usize,
    hi: usize,
    mi: usize,
) -> Option<LayerTail<'k>> {
    use crate::dsv41::linear::Step;
    let d = cfg.dim;
    let h1 = steps.len();
    steps.push(Step::HcPost { out: a, res: hi, mix: mi, d });
    steps.push(Step::HcPre { h: h1, mix: mi, d });
    let xn = steps.len();
    steps.push(Step::Norm { x: h1 + 1, weight: &ly.ffn_norm, eps: cfg.norm_eps, rows: 1, width: d });
    let [router, w1, w3, w2] = ly.moe.router_and_shared();
    let made = steps.len();
    steps.push(Step::Mul { w: router, x: xn, rows: 1 });
    // The host can route as soon as the logits and normalized input arrive.
    let split = steps.len();
    steps.push(Step::Mul { w: fw, x: h1, rows: 1 });
    let gate = steps.len();
    steps.push(Step::Mul { w: w1, x: xn, rows: 1 });
    steps.push(Step::Mul { w: w3, x: xn, rows: 1 });
    let act = steps.len();
    let limit = cfg.swiglu_limit;
    steps.push(Step::SwigluBf16 { gate, up: gate + 1, len: w1.n(), silu: crate::dsv41::moe::silu_bf16_table(limit), limit });
    steps.push(Step::Mul { w: w2, x: act, rows: 1 });
    let reads = [(a, 0, d), (h1, 0, HC * d), (xn, 0, d), (made, 0, router.n()), (made + 1, 0, fw.n()), (act + 1, 0, w2.n())];
    let k = crate::dsv41::moe::FUSED_CANDIDATES;
    match experts.gpu.as_ref().and_then(|g| g.fused(l as u32)) {
        Some(held) => {
            let cands = steps.len();
            steps.push(Step::Candidates { logits: made, bias: ly.moe.bias(), held, layer: l as u32, k });
            steps.push(Step::Held { held, layer: l as u32, x: xn, cands, limit });
            let tail = [reads[0], reads[1], reads[4], reads[5], (cands, 2 * k, 2 * k), (cands + 1, 0, k * d)];
            let (now, later) = crate::dsv41::linear::run_program_parts(router, &steps, &reads[2..4], split, &tail)?;
            let [x, logits] = now.try_into().ok()?;
            Some(LayerTail::Split { x, logits, later })
        }
        None => Some(LayerTail::Whole(crate::dsv41::linear::run_program(&steps, &reads)?.try_into().ok()?)),
    }
}

/// A check's device program of layer `l`'s attention at `pos` (OAIY_DSV41_GPU_ATTENTION=check), from its normed row
/// `x` and the stream `h` on the caches as the host's are: the heads' outputs, the mixing coefficients (`aw` the
/// mixing's projection), the rows it kept ([`DeviceCaches::step_reads`]) and, an index source's, its picks, read back
/// in that order. None where it could not be made.
#[allow(clippy::too_many_arguments)]
fn check_device(cfg: &Config, ly: &Layer, dc: &DeviceCaches, aw: &Weight, x: &[f32], h: &[f32], l: usize, pos: usize) -> Option<Vec<Vec<f32>>> {
    use crate::dsv41::linear::Step;
    let words = dc.words(cfg, l, pos, hc::sumsq(h));
    let mut steps: Vec<Step<'_>> = vec![Step::Input(x), Step::Input(h), Step::Input(&words)];
    let o = ly.attn.device_steps(cfg, dc, 0, 2, pos, &mut steps)?;
    let mi = mix_steps(cfg, &ly.hc_attn, aw, 1, 2, &mut steps);
    let mut reads = vec![(o, 0, cfg.n_heads * cfg.head_dim), (mi, 0, hc::MIX)];
    let state = |v: &ggml_rs::chain::DeviceVec| steps.iter().position(|s| matches!(s, Step::State(w) if std::ptr::eq(*w, v)));
    for (v, at, len, _) in dc.step_reads(cfg, l, pos) {
        reads.push((state(v)?, at, len));
    }
    if ly.attn.roles().2.is_some() {
        reads.push((state(dc.picks())?, 0, cfg.index_topk));
    }
    crate::dsv41::linear::run_program(&steps, &reads)
}

/// A check's device reads of layer `l`'s step at `pos` ([`check_device`]) against the host's: its heads' outputs `o`,
/// its mixing `mix`, the rows its caches then hold and the picks it made, into `found`.
#[allow(clippy::too_many_arguments)]
fn compare_check(found: &mut AttendCheck, cfg: &Config, ly: &Layer, dc: &DeviceCaches, states: &[AttnState], shared: &Shared, l: usize, pos: usize, got: Vec<Vec<f32>>, o: &[f32], mix: &Mix) {
    let mut got = got.into_iter();
    let mut next = || got.next().unwrap_or_default();
    found.layers += 1;
    let rel = largest_rel(&next(), o);
    if rel > found.o.0 {
        found.o = (rel, l);
    }
    let flat = mix.flat();
    found.mix = next().iter().zip(&flat).fold(found.mix, |m, (a, b)| m.max((a - b).abs()));
    for ((_, _, _, what), want) in dc.step_reads(cfg, l, pos).into_iter().zip(dc.host_rows(cfg, states, l, pos)) {
        found.row(what, &next(), want);
    }
    if ly.attn.roles().2.is_some() {
        let device: Vec<u32> = next().iter().map(|v| v.to_bits()).filter(|&p| p != u32::MAX).collect();
        let mut device = device;
        device.sort_unstable();
        let mut host: Vec<u32> = shared.first_picks().unwrap_or_default().iter().filter(|&&p| p >= 0).map(|&p| (p as usize - cfg.window_size) as u32).collect();
        host.sort_unstable();
        let which = usize::from(cfg.ratio(l) == 1);
        found.picks[which].1 += 1;
        found.picks[which].0 += usize::from(device == host);
    }
}

/// Update the stream and prepare the next sublayer's normalized input in one
/// pass. Both writes for a token belong to the same worker.
fn sublayer_input(a: &[f32], h: &[f32], mix: &[Mix], norm: &[f32], eps: f32, h1: &mut [f32], x: &mut [f32]) {
    let d = norm.len();
    let fill = |i: usize, stream: &mut [f32], row: &mut [f32]| {
        hc::post_pre_into(&a[i * d..(i + 1) * d], &h[i * HC * d..(i + 1) * HC * d], &mix[i], stream, row);
        rmsnorm_row(row, norm, eps);
    };
    if x.len() == d {
        fill(0, h1, x);
    } else {
        h1.par_chunks_mut(HC * d).zip_eq(x.par_chunks_mut(d)).enumerate().for_each(|(i, (stream, row))| fill(i, stream, row));
    }
}

/// Write the residual stream in token order. Each worker owns complete rows,
/// so it can fill the result in place without a gather or a second copy.
fn token_rows(t: usize, width: usize, fill: impl Fn(usize, &mut [f32]) + Sync) -> Vec<f32> {
    let mut rows = vec![0.0; t * width];
    fill_rows(&mut rows, width, fill);
    rows
}

fn fill_rows(rows: &mut [f32], width: usize, fill: impl Fn(usize, &mut [f32]) + Sync) {
    if rows.len() == width {
        fill(0, rows);
    } else {
        rows.par_chunks_mut(width).enumerate().for_each(|(i, row)| fill(i, row));
    }
}

#[test]
fn prepared_attention_input_matches_separate_block_boundaries() {
    use crate::dsv41::formats::to_bf16;
    for (t, d) in [(128, 37), (131, 128), (3, 5120)] {
        let values = |n: usize, step: usize| -> Vec<f32> {
            (0..n).map(|i| to_bf16(((i * step % 257) as f32 - 128.0) / 31.0)).collect()
        };
        let mixes = |offset: usize| -> Vec<Mix> {
            (0..t).map(|i| {
                let coeff = |j: usize| ((i * 17 + j * 13 + offset) % 41) as f32 / 29.0 - 0.7;
                Mix {
                    pre: std::array::from_fn(coeff),
                    post: std::array::from_fn(|j| coeff(HC + j)),
                    comb: std::array::from_fn(|r| std::array::from_fn(|j| coeff(2 * HC + r * HC + j))),
                }
            }).collect()
        };
        let (attn_mix, ffn_mix) = (mixes(5), mixes(31));
        let (attn_out, ffn_out) = (values(t * d, 7), values(t * d, 19));
        let (ffn_norm, next_norm) = (values(d, 23), values(d, 3));
        let mut stream = values(t * HC * d, 37);
        let initial = stream.clone();
        let mut intermediate = vec![f32::NAN; stream.len()];
        let mut x = vec![f32::NAN; t * d];

        // The second half overwrites both the original stream and the FFN
        // input. Use different coefficients and norms for the two boundaries.
        sublayer_input(&attn_out, &stream, &attn_mix, &ffn_norm, 1e-6, &mut intermediate, &mut x);
        sublayer_input(&ffn_out, &intermediate, &ffn_mix, &next_norm, 1e-6, &mut stream, &mut x);
        for i in 0..t {
            let row = i * d..(i + 1) * d;
            let copies = i * HC * d..(i + 1) * HC * d;
            let first = hc::post(&attn_out[row.clone()], &initial[copies.clone()], &attn_mix[i]);
            let second = hc::post(&ffn_out[row.clone()], &first, &ffn_mix[i]);
            let expected = rmsnorm(&hc::pre(&second, &ffn_mix[i].pre), &next_norm, 1e-6);
            assert!(stream[copies].iter().zip(second).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert!(x[row].iter().zip(expected).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }
}

#[test]
fn residual_rows_keep_the_token_order_and_rounding() {
    use crate::dsv41::formats::to_bf16;
    let d = 37;
    let mix = Mix {
        pre: [0.1, -0.25, 0.4, 0.9],
        post: [0.125, 0.7, 1.25, -0.4],
        comb: std::array::from_fn(|i| std::array::from_fn(|j| (i * HC + j) as f32 / 17.0)),
    };
    for t in [1, 2, 9, 32, 129] {
        let h: Vec<_> = (0..t * HC * d).map(|i| to_bf16((i % 139) as f32 / 23.0 - 3.0)).collect();
        let token = |i| &h[i * HC * d..(i + 1) * HC * d];
        let x = token_rows(t, d, |i, row| hc::pre_into(token(i), &mix.pre, row));
        let mut y = vec![f32::NAN; t * HC * d];
        fill_rows(&mut y, HC * d, |i, row| hc::post_into(&x[i * d..(i + 1) * d], token(i), &mix, row));
        let w: Vec<_> = (0..d).map(|i| (i as f32 - 7.0) / 17.0).collect();
        let normalized = token_rows(t, d, |i, row| {
            hc::pre_into(token(i), &mix.pre, row);
            rmsnorm_row(row, &w, 1e-6);
        });
        assert_eq!(normalized, rmsnorm(&x, &w, 1e-6));
        // The single pass must use the rounded stream, even with different
        // coefficients per row, and overwrite every value of both buffers.
        let mixes: Vec<_> = (0..t).map(|i| {
            let mut m = mix;
            m.pre.rotate_left(i % HC);
            m.post.rotate_right(i % HC);
            m
        }).collect();
        let mut stream = vec![f32::NAN; h.len()];
        let mut input = normalized;
        sublayer_input(&x, &h, &mixes, &w, 1e-6, &mut stream, &mut input);
        for i in 0..t {
            let post = hc::post(&x[i * d..(i + 1) * d], token(i), &mixes[i]);
            let expected = rmsnorm(&hc::pre(&post, &mixes[i].pre), &w, 1e-6);
            assert!(stream[i * HC * d..(i + 1) * HC * d].iter().zip(post).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert!(input[i * d..(i + 1) * d].iter().zip(expected).all(|(a, b)| a.to_bits() == b.to_bits()));
            for k in 0..d {
                let v = |r: usize| token(i)[r * d + k];
                let a = to_bf16((0..HC).map(|r| mix.pre[r] * v(r)).sum());
                assert_eq!(x[i * d + k].to_bits(), a.to_bits());
                for j in 0..HC {
                    let b = (0..HC).map(|r| mix.comb[r][j] * v(r)).sum::<f32>();
                    assert_eq!(y[(i * HC + j) * d + k].to_bits(), to_bf16(mix.post[j] * a + b).to_bits());
                }
            }
        }
    }
}

/// What the model's state holds after some tokens, to come back to with [`Model::restore`]: a conversation's next turn
/// starts with the prompt the last one read but not with the reply's tokens (its chat template writes the reply its own
/// way), so the state the reply moved on from is the one it can use. Every layer's caches and the n-gram history.
#[derive(Clone)]
pub struct Checkpoint {
    states: Vec<AttnState>,
    history: Vec<i64>,
}

impl Checkpoint {
    /// Its layers' caches and the n-gram history: what a state kept on disk is made of ([`Checkpoint::from_parts`]).
    pub(crate) fn parts(&self) -> (&[AttnState], &[i64]) {
        (&self.states, &self.history)
    }

    pub(crate) fn from_parts(states: Vec<AttnState>, history: Vec<i64>) -> Checkpoint {
        Checkpoint { states, history }
    }
}

impl Model {
    /// Whether `c` is a state of this model's shape: as many layers, each vector as long (a state read from disk,
    /// before [`Model::restore`] takes it).
    pub fn fits(&self, c: &Checkpoint) -> bool {
        c.states.len() == self.states.len() && c.states.iter().zip(&self.states).all(|(a, b)| a.parts().iter().zip(b.parts()).all(|(x, y)| x.0.len() == y.0.len()))
    }

    /// The state as it stands (the caller knows how many tokens it covers).
    pub fn checkpoint(&mut self) -> Checkpoint {
        self.caches_here();
        Checkpoint { states: self.states.clone(), history: self.hasher.history().to_vec() }
    }

    /// The images of the prompt the next forwards read, each a span of rows from its position (none: text alone).
    /// They stand until they are set again.
    pub fn set_images(&mut self, images: Vec<ImageSpan>) {
        self.images = images;
    }

    /// Whether the router takes an image's tokens: each layer's image bias read ([`Model::load_image_bias`]).
    pub fn reads_images(&self) -> bool {
        self.layers.iter().all(|ly| ly.moe.image_bias().is_some())
    }

    /// Each layer's correction bias for an image's tokens (`layers.<l>.ffn.gate.bias_vl`) from `idx`: the checkpoint's
    /// own, or for older GGUFs the folder their vision tower is read from.
    pub fn load_image_bias(&mut self, idx: &StIndex) -> Result<()> {
        for (l, ly) in self.layers.iter_mut().enumerate() {
            ly.moe.set_image_bias(load_vec(idx, &format!("layers.{l}.ffn.gate.bias_vl"))?)?;
        }
        Ok(())
    }

    /// Back to `c`: the next forward continues from the tokens it covered.
    pub fn restore(&mut self, c: &Checkpoint) {
        self.states.clone_from(&c.states);
        self.hasher.set_cache(&c.history);
        if let Some(dc) = &mut self.attend {
            dc.newer = Newer::Host;
        }
    }

    /// Restore an aligned prefix using only the matching rows in its parent checkpoint.
    pub(crate) fn restore_prefix(&mut self, c: &Checkpoint, prefix: &crate::dsv41::attention::PrefixWindow) {
        prefix.restore(&self.cfg, &mut self.states, &c.states);
        self.hasher.set_prefix(&c.history[..prefix.position()]);
        if let Some(dc) = &mut self.attend {
            dc.newer = Newer::Host;
        }
    }

    /// What a pass of `t` rows from `start` writes over in every layer's caches ([`Model::rewind`]): a draft's check,
    /// of which only the rows up to the first the model chose otherwise stand. A few slots a layer, where a
    /// [`Checkpoint`] is every cache whole. The n-gram history needs nothing: it is held by position.
    pub fn save(&self, start: usize, t: usize) -> Vec<crate::dsv41::attention::Saved> {
        self.states.iter().map(|s| s.save(self.cfg.head_dim, start, t)).collect()
    }

    /// The caches as they would be had the pass `saved` was taken for read only its first `keep` rows: the next
    /// forward continues from there.
    pub fn rewind(&mut self, saved: &[crate::dsv41::attention::Saved], keep: usize) {
        for (l, (state, saved)) in self.states.iter_mut().zip(saved).enumerate() {
            state.rewind(self.cfg.head_dim, saved, keep, self.cfg.ratio(l));
        }
    }

    /// Read up to `count` routed experts the RAM cache does not hold into it, from `*cursor` on (every layer's expert
    /// `e` before any layer's `e + 1`: a step uses each layer's alike), while the cache has room: a cold decode step
    /// waits for the drive for every expert it has not met (some 13 ms each from a 1.4 GB/s drive, and a step routes
    /// to 240), so what is read while nothing is asked is a wait a later step does not have. False once every expert
    /// has been looked at or the cache is full (reading past that would only swap one unused record for another).
    /// `elsewhere(layer, expert)`: an expert another tier holds for good (a GPU's), which RAM need not.
    pub fn warm_experts(&self, cursor: &mut usize, count: usize, elsewhere: &dyn Fn(u32, u32) -> bool) -> bool {
        let layers = self.cfg.n_layers;
        self.warm_by(&|i| ((i % layers) as u32, (i / layers) as u32), cursor, count, elsewhere)
    }

    /// [`Self::warm_experts`] in `order` (every expert once: [`crate::dsv41::moe::Uses::order`]'s, the most used of an
    /// earlier run first), so what RAM holds when it is full is what is most likely to be asked for.
    pub fn warm_experts_in(&self, order: &[(u32, u32)], cursor: &mut usize, count: usize, elsewhere: &dyn Fn(u32, u32) -> bool) -> bool {
        assert_eq!(order.len(), self.cfg.n_layers * self.cfg.n_routed_experts, "an order of every expert");
        self.warm_by(&|i| order[i], cursor, count, elsewhere)
    }

    fn warm_by(&self, at: &dyn Fn(usize) -> (u32, u32), cursor: &mut usize, count: usize, elsewhere: &dyn Fn(u32, u32) -> bool) -> bool {
        let cache = &self.experts.cache;
        let total = self.cfg.n_layers * self.cfg.n_routed_experts;
        let mut room = cache.budget_bytes().saturating_sub(cache.held_bytes());
        let mut picks = Vec::with_capacity(count.min(total));
        while *cursor < total && picks.len() < count {
            let (l, e) = at(*cursor);
            *cursor += 1;
            // Account for the entire batch before spawning readers. Later layers may have
            // smaller records, so a large one that would evict something can be skipped.
            let bytes = cache.record_bytes(l);
            if bytes <= room && !cache.probe(l, e) && !elsewhere(l, e) {
                room -= bytes;
                picks.push((l, e));
            }
        }
        self.experts.warm(&picks);
        *cursor < total
    }

    /// Run the routed experts on the CPU through `kernel` (a decode step's pool and a prompt's workers both): the
    /// crate `dsv41::simd` picks this CPU's fastest, which this crate may define but not call (it forbids `unsafe`).
    /// Every kernel gives the same bits.
    pub fn set_expert_row_kernel(&mut self, kernel: crate::dsv41::cpu_experts::RowKernel) {
        self.experts.pool = Some(crate::dsv41::cpu_experts::CpuExperts::with_kernel(0, kernel));
        self.experts.kernel = kernel;
    }

    /// Run a prompt's routed experts on the CPU through `kernel` (all of an expert's tokens at once), as
    /// [`Self::set_expert_row_kernel`] sets a decode step's: `dsv41::simd` picks this CPU's. The same bits each.
    pub fn set_expert_tokens_kernel(&mut self, kernel: crate::dsv41::cpu_experts::TokensKernel) {
        self.experts.tokens = kernel;
    }

    /// Have a prompt's busy routed experts' matmuls made by `kernel` (a GPU's: see [`crate::dsv41::moe::Experts::gpu`]).
    pub fn set_experts_kernel(&mut self, kernel: Option<Arc<dyn crate::dsv41::expert::ExpertsKernel>>) {
        self.experts.gpu = kernel;
    }

    /// Hand the trunk's dense weights to `place` (a GPU's), each with its name (`layers.<l>.attn.wq_b`, `head`): the
    /// weight it returns replaces the one it was given (a [`Weight::Device`]), None leaves it here. The embedding stays
    /// (a prompt reads rows of it). How many were placed, and their bytes as stored.
    pub fn offload(&mut self, mut place: impl FnMut(&str, &Weight) -> Option<Weight>) -> (usize, u64) {
        let mut named: Vec<(String, &mut Weight)> = Vec::new();
        for (l, layer) in self.layers.iter_mut().enumerate() {
            for (name, w) in layer.attn.weights_mut() {
                named.push((format!("layers.{l}.attn.{name}"), w));
            }
            for (name, w) in layer.moe.weights_mut() {
                named.push((format!("layers.{l}.ffn.{name}"), w));
            }
            if let Some(e) = &mut layer.engram {
                named.push((format!("layers.{l}.engram.wkv"), e.weight_mut()));
            }
            named.push((format!("layers.{l}.hc_attn_fn"), layer.hc_attn.weight_mut()));
            named.push((format!("layers.{l}.hc_ffn_fn"), layer.hc_ffn.weight_mut()));
        }
        named.push(("head".into(), &mut self.head));
        let placed = place_all(named, &mut place);
        // (a mixing projection no device took is made here from the host's own copy: its stored one let go)
        for layer in &mut self.layers {
            for w in [layer.hc_attn.weight_mut(), layer.hc_ffn.weight_mut()] {
                if let Weight::F32 { w, k, .. } = w {
                    *w = Vec::new();
                    *k = 0;
                }
            }
        }
        placed
    }

    /// The embedding (a drafter's rows are made of it too).
    pub fn embed(&self) -> &Weight {
        &self.embed
    }

    /// The output head (a drafter's logits are made by it too).
    pub fn head(&self) -> &Weight {
        &self.head
    }
}

/// [`Model::offload`]'s placing of `named` weights: each given to `place` with its name, the weight it returns put in its
/// place. A stack's parts are placed one by one (an EXL3 checkpoint's `wo_a`, a slice a group), by their own names,
/// after the stack is offered whole (`{name}.group`: a device that takes it so keeps its group, which a step's
/// program then multiplies in one pass). How many were placed, and their bytes as stored.
pub(crate) fn place_all(named: Vec<(String, &mut Weight)>, place: &mut impl FnMut(&str, &Weight) -> Option<Weight>) -> (usize, u64) {
    let (mut count, mut bytes) = (0usize, 0u64);
    for (name, w) in named {
        if matches!(w, Weight::Stacked { group: None, .. }) {
            let made = place(&format!("{name}.group"), w).map(Box::new);
            if let Weight::Stacked { group, .. } = w {
                *group = made;
            }
        }
        let parts: Vec<(String, &mut Weight)> = match w {
            Weight::Stacked { parts, .. } => parts.iter_mut().enumerate().map(|(i, p)| (format!("{name}.slice.{i}"), p)).collect(),
            w => vec![(name, w)],
        };
        for (name, w) in parts {
            let size = match w {
                Weight::Fp8 { w, s, .. } => (w.len() + s.len()) as u64,
                Weight::Bf16 { w, .. } => w.len() as u64 * 2,
                Weight::F32 { w, .. } => w.len() as u64 * 4,
                Weight::Exl3 { data, .. } => data.words.len() as u64 * 4 + (data.suh.len() + data.svh.len()) as u64 * 2,
                Weight::Ggml { bytes, .. } => bytes.len() as u64,
                Weight::Device { .. } | Weight::Stacked { .. } => continue,
            };
            if let Some(new) = place(&name, w) {
                *w = new;
                count += 1;
                bytes += size;
            }
        }
    }
    (count, bytes)
}

/// Index of the largest logit (greedy decoding).
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}
