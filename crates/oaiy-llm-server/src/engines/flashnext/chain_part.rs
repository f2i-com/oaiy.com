//! The recording of one part of a chained run (`run_part`): a step, a check's few rows, or a prompt's chunk, whole
//! or up to a device's handoff and on from it.

use super::*;

impl FlashNext {
    /// [`Self::run_begin`] whole, or a prompt's chunk over two devices in two parts ([`Self::forward_chunks`]): its
    /// first device's layers recorded and gone ([`Stage::First`]: `kv` committed, the chunk parked where its next
    /// device's layers begin), then, once the chunk after's first part is gone too, the rest from there
    /// ([`Stage::Rest`]: `tokens` and `embeds` not read, the chunk's own kept with it). So each device has its next
    /// chunk's work behind the one it runs, where a chunk whole left the first device idle while the host recorded
    /// the second's layers and stored rows, and the second while the host recorded the next chunk's first.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_part<'a>(&'a self, tokens: &[u32], embeds: &Tensor, kv: &mut KvCache, check: bool, prev: &mut Option<ChainedRun<'a>>, ple: Option<Vec<f32>>, stage: Stage<'a>, taps: &[usize]) -> Option<Went<'a>> {
        use ggml_rs::{ChainRecorder, DeltaNet};
        use std::sync::atomic::Ordering;
        if std::env::var_os("OAIY_NO_CHAIN").is_some() {
            return None;
        }
        let cfg = &self.config;
        let first_only = matches!(stage, Stage::First);
        let mut parked = match stage {
            Stage::Rest(p) => Some(p),
            _ => None,
        };
        let resumed = parked.is_some();
        let past = parked.as_ref().map_or(kv.len, |p| p.past);
        let t = parked.as_ref().map_or(tokens.len(), |p| p.t);
        let ratio = cfg.index_ratio;
        let phases = std::env::var_os("OAIY_FN_LOG").is_some() && t > 64;
        let clock = std::time::Instant::now();
        let mut marks: Vec<(&str, f64)> = Vec::new();
        let mut mark = |what: &'static str| {
            if phases {
                marks.push((what, clock.elapsed().as_secs_f64() * 1e3));
            }
        };
        // (past the dense span the attention layers' queries attend to their QSA blocks: however many there are. Up
        // to 4096, 16,384 positions, was all a device selected among, and a run that reached past them was left to
        // the host's path, every row of a prompt from there on and every token decoded: 7 rows a second and under 2
        // tokens where 200 and 10)
        if t == 0 {
            return None;
        }
        let sparse = past + t > cfg.index_budget / ratio * ratio + ratio - 1;
        // a device without QSA's kernels (a workgroup's memory too small for its selection) leaves it to the host path
        if sparse && self.devices.iter().filter_map(|b| b.chain()).any(|c| c.qsa_attention_out_len(1, cfg.heads, cfg.head_dim, cfg.index_budget / ratio, ratio) == 0) {
            return None;
        }
        let st = self.chain_state()?;
        let chains: Vec<&dyn ggml_rs::DeviceChain> = self.devices.iter().map(|b| b.chain()).collect::<Option<_>>()?;
        let (h, s) = (cfg.hidden, cfg.streams);
        let (nh, nkv, hd, rot) = (cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.rope_dim);
        let (kvd, row) = (nkv * hd, 2 * nkv * hd);
        let conv_dim = 2 * cfg.nk * cfg.kd + cfg.nv * cfg.vd;
        let eps = cfg.eps;
        let few = (2..=CHECK_ROWS).contains(&t);
        assert!(!check || few, "a check of 2 to {CHECK_ROWS} rows");
        let id_dim = cfg.index_dim;
        let mut m = st.m.lock().unwrap_or_else(|p| p.into_inner());
        // the devices' copies of the attention caches: room for this run, the rows the host wrote since (a resumed
        // chunk's when it began)
        // A request that needs more rows than the device keeps its cache for (`resident_rows`) runs with the cache on
        // the host (`offload.rs`): one device's, and not a check of drafts, whose undoing is the device copy's. So does
        // one whose copy the device has no room for at all.
        let has_expert_slots = self.layers.iter().any(|l| l.moe.experts.part_held() || l.moe.experts.host_rest());
        let resident_limit = resident_rows_for(has_expert_slots);
        let offloadable = st.attn_of.len() == 1 && !check && !resumed;
        let mut offload = false;
        for (d, layers) in st.attn_of.iter().enumerate().filter(|_| !resumed) {
            let g = &mut m.kv[d];
            let kept = |g: &ChainKv| if g.owner == kv.id { kv.dirty_from.min(past) } else { 0 };
            let needed = (past + t).max(kv.expect.min(kv.max_len));
            // Keep an already-resident GPU cache for this conversation instead of tearing it down and
            // ping-ponging gigabytes over PCIe between offloaded steps and GPU-resident MTP checks.
            let already_fits = g.owner == kv.id && g.cap >= past + t;
            let mut off = offloadable && !already_fits && needed > resident_limit;
            if !off {
                // (the device's copy of the cache: the offloaded run's stream let go first, for its room)
                if let Some(o) = g.off.as_mut() {
                    o.stream = None;
                }
                // Room for this run's rows, and for those the cache's user has said are coming (a prompt's): made at
                // the prompt's first run, before anything of the prompt is on the device, and not as its rows come.
                // (It was made when a run first reached past what was there: for a prompt longer than the last, in
                // the middle of it, beside its chunk's scratch and its experts just taken in, and a 17,619-token
                // prompt after a 14,974-token one found no room, "Allocation of 512.00 MB failed", where the same
                // prompt alone had it.) The old vectors go as the new ones come, a layer at a time, and before any
                // new one where none of their rows is kept: made all at once beside the old ones, a cache's growth
                // took both caches' memory of a card that holds little more than one (the 27B's did, `llm`'s
                // `reserve`).
                let least = (past + t).next_power_of_two().max(256);
                let whole = needed.next_power_of_two().max(256);
                let out_len = |cap: usize| chains[d].attention_out_len(nh, hd, cap);
                // (a size the device had no room for is not asked for again in the same request, nor a larger one;
                // another request, a prompt of another length or one begun anew, asks afresh)
                if past == 0 || kv.expect != g.refused_for {
                    g.refused = 0;
                }
                let refused = |g: &ChainKv, cap: usize| g.refused != 0 && cap >= g.refused;
                if g.cap < whole && !refused(g, whole) && !g.grow(chains[d], layers.len(), whole, kept(g), row, id_dim, out_len(whole)) {
                    (g.refused, g.refused_for) = (whole, kv.expect);
                    eprintln!("flash-next: the GPU has no room for its attention cache at {whole} rows: the cache is the host's past {} rows", whole / 2);
                }
                // (no room for the whole of it, at this run or an earlier one: for this run's rows then, else the
                // cache is the host's)
                if g.cap < past + t && (refused(g, least) || !g.grow(chains[d], layers.len(), least, kept(g), row, id_dim, out_len(least))) {
                    (g.refused, g.refused_for) = (least, kv.expect);
                    // Over two devices a chunk's first part may have gone ahead on the other device, and its second
                    // part reads this copy: the run is not left to the host from here. The refusal is the request's,
                    // as a device's refusal was before any of this.
                    assert!(st.attn_of.len() == 1, "flash-next: no room on GPU {d} for its attention cache at {least} rows (MemoryError)");
                    if !offloadable {
                        return None;
                    }
                    off = true;
                }
            }
            if off {
                offload = true;
                // the device's copy let go (its room the stream's, and the expert slots'), and the host's pooled keys
                // kept for the rows unchanged since they were pooled (as a device's copy keeps its rows)
                g.layers.clear();
                g.raw.clear();
                g.qsa = None;
                g.pooled_gpu.clear();
                g.pooled_gpu_valid.clear();
                g.pooled_table = None;
                g.cap = 0;
                g.owner = 0;
                g.out = chains[d].vec(1);
                let unchanged = if g.pooled_owner == kv.id { kv.dirty_from.min(past) } else { 0 };
                g.pooled.resize_with(layers.len(), Default::default);
                for p in g.pooled.iter_mut() {
                    p.valid = p.valid.min(unchanged / cfg.index_ratio);
                }
                g.pooled_owner = kv.id;
                if g.off.is_none() {
                    let c = chains[d];
                    g.off = Some(Offload {
                        iqv: c.vec(CHECK_ROWS * cfg.index_heads * id_dim),
                        iqn: c.vec(CHECK_ROWS * cfg.index_heads * id_dim),
                        out: c.vec(CHECK_ROWS * nh * hd),
                        stream: None,
                    });
                }
                // a prompt's chunk: one layer's rows at a time, up to the prompt's whole length (made once a prompt)
                if t > CHECK_ROWS {
                    let o = g.off.as_mut().expect("made");
                    if o.stream.as_ref().is_none_or(|s| s.cap < past + t) {
                        o.stream = None;
                        let cap = needed.div_ceil(1024) * 1024;
                        let c = chains[d];
                        c.let_go_of_spare();
                        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Stream { layer: c.vec(cap * row), raw: c.vec(cap * id_dim), cap }));
                        match made {
                            Ok(stream) => o.stream = Some(stream),
                            Err(panic) if ggml_rs::chain::no_room(panic.as_ref()) => {
                                eprintln!("flash-next: the GPU has no room for one attention layer's {cap} rows: the prompt is run on the host, slowly");
                                return None;
                            }
                            Err(panic) => std::panic::resume_unwind(panic),
                        }
                    }
                }
                continue;
            }
            // (a growth the device refused left nobody's copy: every row is written again)
            let from = kept(g);
            for v in &mut g.pooled_gpu_valid {
                *v = (*v).min(from / ratio);
            }
            if from < past {
                for (slot, &l) in layers.iter().enumerate() {
                    let (kh, vh) = (kv.k_buffer(l).to_host(), kv.v_buffer(l).to_host());
                    let mut rows = Vec::with_capacity((past - from) * row);
                    for t in from..past {
                        rows.extend_from_slice(&kh.data()[t * kvd..(t + 1) * kvd]);
                        rows.extend_from_slice(&vh.data()[t * kvd..(t + 1) * kvd]);
                    }
                    chains[d].upload_at(&g.layers[slot], from * row, &rows);
                    // and its raw indexer keys
                    let Mixer::Attn(a) = &self.layers[l].mixer else { unreachable!("layer {l} attends") };
                    let raw = kv.k_buffer(a.index_slot).to_host();
                    chains[d].upload_at(&g.raw[slot], from * id_dim, &raw.data()[from * id_dim..past * id_dim]);
                }
            }
            g.owner = kv.id;
            if sparse && !layers.is_empty() {
                if g.pooled_table.as_ref().is_none_or(|tb| tb.len < (g.cap / ratio * rot).max(1)) {
                    g.pooled_table = Some(self.qsa_block_table(chains[d], g.cap));
                }
                if g.pooled_gpu.len() != layers.len() && g.cap >= ratio {
                    let blocks_cap = g.cap / ratio;
                    let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        (0..layers.len()).map(|_| chains[d].vec(blocks_cap * id_dim)).collect::<Vec<_>>()
                    }));
                    if let Ok(bufs) = made {
                        g.pooled_gpu = bufs;
                        g.pooled_gpu_valid = vec![0; layers.len()];
                    }
                }
                if t <= CHECK_ROWS && g.qsa.is_none() {
                    let tb = g.pooled_table.clone();
                    let has_pool = g.pooled_gpu.len() == layers.len() && g.pooled_gpu.first().is_some_and(|p| p.len >= (g.cap / ratio) * id_dim);
                    g.qsa = Some(self.qsa_vecs(chains[d], CHECK_ROWS, g.cap, tb.as_ref(), has_pool));
                }
            }
        }
        // (the host's pooled keys out of the device's state for the run, back at its end; the vectors a layer's rows
        // are in on the device: its copy of the cache, or a prompt's stream of it)
        let mut host_pooled: Vec<HostPooled> = if offload { std::mem::take(&mut m.kv[0].pooled) } else { Vec::new() };
        let mut pooled_valid_updates: Vec<(usize, usize, usize)> = Vec::new();
        let mut staging: Vec<f32> = Vec::new();
        let cache_vecs = |g: &ChainKv, slot: usize| -> (ggml_rs::DeviceVec, ggml_rs::DeviceVec) {
            match g.off.as_ref().and_then(|o| o.stream.as_ref()).filter(|_| offload) {
                Some(s) => (s.layer.clone(), s.raw.clone()),
                None => (g.layers[slot].clone(), g.raw[slot].clone()),
            }
        };
        // the delta-net layers' recurrent states as the chain's vectors (the cache aliasing them)
        let mut states = Vec::with_capacity(st.gdn.len());
        for (slot, &l) in st.gdn.iter().enumerate() {
            let c = chains[self.layers[l].device];
            let (ps, pc) = &mut m.pool[slot];
            let adopt = |pool: &mut ggml_rs::DeviceVec, t: &mut Option<Tensor>, shape: Vec<usize>| -> ggml_rs::DeviceVec {
                let len: usize = shape.iter().product();
                if let Some(v) = t.as_ref().and_then(|t| c.aliased(t)).filter(|v| v.len == len) {
                    return v;
                }
                let host = t.take().map(|t| t.to_host());
                if Arc::strong_count(&pool.inner) > 1 {
                    *pool = c.vec(len);
                }
                match host.filter(|h| h.numel() == len) {
                    Some(h) => c.upload(pool, h.data()),
                    None => c.zero(pool),
                }
                *t = Some(c.alias(pool, shape));
                pool.clone()
            };
            let sv = adopt(ps, &mut kv.ssm_state[l], vec![cfg.nv, cfg.vd, cfg.kd]);
            let cv = adopt(pc, &mut kv.ssm_conv[l], vec![cfg.conv - 1, conv_dim]);
            states.push((sv, cv));
        }
        // the n-gram layer's window as the chain's vector (the cache aliasing it), where the layer is chained
        let ple_device = self.layers[cfg.ple_layer].device;
        let ple_window = st.ple.as_ref().map(|_| {
            let c = chains[ple_device];
            let shape = vec![(cfg.ple_kernel - 1) * cfg.ngram, s * h];
            let len: usize = shape.iter().product();
            let slot = ple_slot(cfg);
            if let Some(v) = kv.ssm_conv[slot].as_ref().and_then(|t| c.aliased(t)).filter(|v| v.len == len) {
                return v;
            }
            let host = kv.ssm_conv[slot].take().map(|t| t.to_host());
            if Arc::strong_count(&m.ple_window.inner) > 1 {
                m.ple_window = c.vec(len);
            }
            match host.filter(|h| h.numel() == len) {
                Some(hv) => c.upload(&m.ple_window, hv.data()),
                None => c.zero(&m.ple_window),
            }
            kv.ssm_conv[slot] = Some(c.alias(&m.ple_window, shape));
            m.ple_window.clone()
        });
        // The states the run keeps from inside it (`taps`: after that many of its rows, ascending; a resumed chunk's
        // its own): a pair of vectors a delta net and one for the n-gram layer's window, and what the caller is given
        // of them: a checkpoint's tensors, as the cache holds its own (the n-gram layer's history its tokens').
        let (kept, mut tapped): (Vec<Tap>, Vec<crate::llm::Tapped>) = match parked.as_mut() {
            Some(p) => (std::mem::take(&mut p.kept), std::mem::take(&mut p.tapped)),
            None if taps.is_empty() => (Vec::new(), Vec::new()),
            None => {
                assert!(!check && taps.windows(2).all(|w| w[0] < w[1]) && taps[0] > 0 && taps[taps.len() - 1] <= t && t - taps[0] <= TAP_ROWS, "a run of {t} rows keeps states after {taps:?}");
                let before = self.ple_history(kv);
                let ctx = cfg.ngram - 1;
                let kept: Vec<Tap> = taps
                    .iter()
                    .map(|&row| Tap {
                        row,
                        gdn: st.gdn.iter().zip(&states).map(|(&l, (sv, cv))| (chains[self.layers[l].device].vec(sv.len), chains[self.layers[l].device].vec(cv.len))).collect(),
                        window: ple_window.as_ref().map(|w| chains[ple_device].vec(w.len)),
                    })
                    .collect();
                let tapped = kept
                    .iter()
                    .map(|tap| {
                        let none = || (0..kv.ssm_state.len()).map(|_| None).collect::<Vec<Option<Tensor>>>();
                        let (mut ss, mut cs) = (none(), none());
                        for (slot, &l) in st.gdn.iter().enumerate() {
                            let c = chains[self.layers[l].device];
                            ss[l] = Some(c.alias(&tap.gdn[slot].0, vec![cfg.nv, cfg.vd, cfg.kd]));
                            cs[l] = Some(c.alias(&tap.gdn[slot].1, vec![cfg.conv - 1, conv_dim]));
                        }
                        if let Some(w) = &tap.window {
                            cs[ple_slot(cfg)] = Some(chains[ple_device].alias(w, vec![(cfg.ple_kernel - 1) * cfg.ngram, s * h]));
                        }
                        let ids: Vec<i64> = before.iter().copied().chain(tokens[..tap.row].iter().map(|&v| v as i64)).collect();
                        ss[ple_slot(cfg)] = Some(Tensor::from_vec(ids[ids.len() - ctx..].iter().map(|&v| v as f32).collect(), vec![ctx]));
                        crate::llm::Tapped { at: past + tap.row, states: ss, convs: cs }
                    })
                    .collect();
                (kept, tapped)
            }
        };
        let segs: Option<&Vec<TapSeg>> = kept.first().filter(|tap| tap.row < t).map(|_| {
            st.seg.get_or_init(|| {
                chains
                    .iter()
                    .map(|c| {
                        let v = |n: usize| c.vec(TAP_ROWS * n);
                        TapSeg { qkv: v(conv_dim), conv: v(conv_dim), z: v(cfg.nv * cfg.vd), ba: v(2 * cfg.nv), core: v(cfg.nv * cfg.vd), x: v(s * h), gated: v(s * h), conv_in: v(s * h) }
                    })
                    .collect()
            })
        });
        // a step's vectors and a few rows' (their bind groups kept); a prompt's chunk's its own.
        // Force matching multi-row kernels (`rows_alike`) ONLY when speculative drafting is active,
        // so non-MTP single-token decode takes single-row split DP4A (`Q8_0`/`Q6_K`) and `DELTA_NET_STEP`.
        let keep = t == 1 || few;
        let alike = keep && st.mtp.is_some();
        let few_set = few.then(|| {
            st.few[t - 2].get_or_init(|| {
                let pd = self.layers[cfg.ple_layer].device;
                FewSet {
                    devs: chains.iter().map(|c| chain_dev(*c, cfg, st.rank, t, t)).collect(),
                    ple: st.ple.as_ref().map(|_| ple_vecs(chains[pd], cfg, t)),
                    keys: chains.iter().zip(&st.attn_of).map(|(c, a)| a.iter().map(|_| c.vec(t * cfg.index_dim)).collect()).collect(),
                    q1: chains.iter().map(|c| c.vec(cfg.heads * cfg.head_dim)).collect(),
                }
            })
        });
        let owned: Option<Arc<Vec<ChainDev>>> = (t != 1 && few_set.is_none()).then(|| match &parked {
            Some(p) => Arc::clone(&p.devs),
            None => Arc::new(chains.iter().map(|c| chain_dev(*c, cfg, st.rank, t, 1)).collect()),
        });
        let devs: &[ChainDev] = match (&owned, few_set) {
            (Some(o), _) => o,
            (None, Some(f)) => &f.devs,
            (None, None) => &st.devs,
        };
        // a check: what undoing it needs (the delta nets' and the n-gram window's backups are taken as it runs)
        if check {
            if m.undo.is_none() {
                let ple_window = st.ple.as_ref().map(|_| chains[self.layers[cfg.ple_layer].device].vec((cfg.ple_kernel.max(1) - 1) * cfg.ngram * s * h));
                let (backups, inputs) = st
                    .gdn
                    .iter()
                    .map(|&l| {
                        let c = chains[self.layers[l].device];
                        ((c.vec(cfg.nv * cfg.vd * cfg.kd), c.vec((cfg.conv - 1) * conv_dim)), (c.vec(CHECK_ROWS * conv_dim), c.vec(CHECK_ROWS * 2 * cfg.nv)))
                    })
                    .unzip();
                m.undo = Some(Undo { backups, inputs, window: ple_window, tokens: Vec::new(), history: None });
            }
            let u = m.undo.as_mut().expect("made");
            u.tokens = tokens.to_vec();
            u.history = kv.ssm_state[ple_slot(cfg)].clone();
        }
        // the partial RoPE's sines and cosines at these positions, on every device: the next ones in order, or the
        // ones the run was given, a pair's angle then its axis's position (time, height, width, interleaved over the
        // pairs by Qwen's sections of 11, 11 and 10, as the host's `multimodal_rope::text` rotates them)
        let axis = |k: usize| if k % 3 == 1 && k < 33 { 1 } else if k % 3 == 2 && k < 30 { 2 } else { 0 };
        let given = self.placed.lock().unwrap_or_else(|p| p.into_inner()).clone().filter(|p| p.len() == t);
        let table: Vec<f32> = (0..t)
            .flat_map(|row| {
                let at = given.as_ref().map(|p| p[row]);
                (0..rot / 2).flat_map(move |k| {
                    let pos = at.map_or(past + row, |p| p[axis(k)] as usize);
                    let (sn, cs) = (pos as f32 * cfg.rope_theta.powf(-2.0 * k as f32 / rot as f32)).sin_cos();
                    [sn, cs]
                })
            })
            .collect();
        for (c, dv) in chains.iter().zip(devs).filter(|_| !resumed) {
            c.upload(&dv.table, &table);
        }
        // When custom 3D MRoPE positions are supplied (`given.is_some()`), keep QSA indexer
        // queries in the same 1D sequential RoPE frame (`past..past+t`) as `q.table`, `pool_host`,
        // and `forward_host` so image grids cannot introduce a position phase mismatch past
        // `index_budget`.
        let iq_table_1d: Vec<Option<ggml_rs::DeviceVec>> = if given.is_some() && (sparse || offload) {
            let seq_table = self.rope_table(past, t);
            chains
                .iter()
                .enumerate()
                .map(|(d, c)| {
                    (!st.attn_of[d].is_empty()).then(|| {
                        let v = c.vec(seq_table.len());
                        c.upload(&v, &seq_table);
                        v
                    })
                })
                .collect()
        } else {
            vec![None; chains.len()]
        };
        // a prompt's attention scratch, on every device with attention layers (a few rows' kept, grown as positions are)
        let attn_rows: Vec<Option<ggml_rs::DeviceVec>> = match &parked {
            Some(p) => p.attn_rows.clone(),
            None => chains
                .iter()
                .enumerate()
                .map(|(d, c)| {
                    if t == 1 || st.attn_of[d].is_empty() {
                        return None;
                    }
                    let len = c.attention_rows_out_len(t, nh, hd, past + t);
                    if !few {
                        return Some(c.vec(len));
                    }
                    if m.rows_out[d].len < len {
                        m.rows_out[d] = c.vec(len.next_power_of_two());
                    }
                    Some(m.rows_out[d].clone())
                })
                .collect(),
        };
        // a prompt's chunk's QSA vectors (past the dense span) and its rows' raw indexer keys, on every device with
        // attention layers
        let prompt_qsa: Arc<Vec<Option<QsaVecs>>> = match &parked {
            Some(p) => Arc::clone(&p.qsa),
            None => Arc::new(
                chains
                    .iter()
                    .enumerate()
                    .map(|(d, c)| {
                        // (over the device's copy of the cache, or a layer's stream of it)
                        let cap = m.kv[d].off.as_ref().and_then(|o| o.stream.as_ref()).filter(|_| offload).map_or(m.kv[d].cap, |s| s.cap);
                        let tb = (!offload).then(|| m.kv[d].pooled_table.as_ref()).flatten();
                        let has_pool = !offload && m.kv[d].pooled_gpu.len() == st.attn_of[d].len() && m.kv[d].pooled_gpu.first().is_some_and(|p| p.len >= (cap / ratio) * id_dim);
                        (sparse && t > CHECK_ROWS && !st.attn_of[d].is_empty()).then(|| self.qsa_vecs(*c, t, cap, tb, has_pool))
                    })
                    .collect(),
            ),
        };
        let prompt_keys: Vec<Option<ggml_rs::DeviceVec>> = match &parked {
            Some(p) => p.keys.clone(),
            None => chains.iter().enumerate().map(|(d, c)| (t > CHECK_ROWS && !st.attn_of[d].is_empty()).then(|| c.vec(t * id_dim))).collect(),
        };
        // the n-gram features (on the n-gram layer's device, where it is chained), then the embedding in every stream
        // (a prompt's chunk's read already, as the chunk before ran). Defer updating `kv`'s carried n-gram history
        // until the run actually commits so an early `?` fallback leaves `kv` untouched.
        let (ple_emb, ple_next_history) = match ple {
            _ if resumed => (Vec::new(), None),
            Some(f) => {
                let mut history = self.ple_history(kv);
                history.extend(tokens.iter().map(|&t| t as i64));
                (f, Some(history))
            }
            None => {
                let mut history = self.ple_history(kv);
                history.extend(tokens.iter().map(|&t| t as i64));
                let f = self.ngram_embedding(&history).ok()?;
                (f, Some(history))
            }
        };

        let ple_owned: Option<Arc<PleVecs>> = (st.ple.is_some() && t != 1 && !few).then(|| match &parked {
            Some(p) => Arc::clone(p.ple.as_ref().expect("the chunk's n-gram vectors")),
            None => Arc::new(ple_vecs(chains[ple_device], cfg, t)),
        });
        let ple_vs: Option<(&ChainPle, &PleVecs)> = match &st.ple {
            Some((p, step)) if t == 1 => Some((p, step)),
            Some((p, _)) if few => few_set.and_then(|f| f.ple.as_ref()).map(|v| (p, v)),
            Some((p, _)) => ple_owned.as_deref().map(|v| (p, v)),
            None => None,
        };
        // where the layers go on from: the first, or a resumed chunk's next device's first
        let start = parked.as_ref().map_or(0, |p| p.at);
        let mut d = self.layers[start].device;
        let e = match &parked {
            Some(p) => p.e.clone(),
            None => embeds.to_host(),
        };
        if !resumed {
            if let Some((_, v)) = ple_vs {
                chains[ple_device].upload(&v.emb, &ple_emb);
            }
            let mut x0 = Vec::with_capacity(t * s * h);
            for row in e.data().chunks_exact(h).take(t) {
                for _ in 0..s {
                    x0.extend_from_slice(row);
                }
            }
            chains[d].upload(&devs[d].x, &x0);
        }
        let hc = |rec: &mut dyn ChainRecorder, dv: &ChainDev, rows: usize, hcv: &HcVecs, pending: Option<(&ggml_rs::DeviceVec, &ggml_rs::DeviceVec)>, post: &ggml_rs::DeviceVec, out: &ggml_rs::DeviceVec| {
            if let Some((y, p)) = pending {
                rec.stream_apply_rmsnorm(&dv.x, y, p, &hcv.norm, &dv.normed, rows, s, h, eps);
            } else {
                rec.rmsnorm_streams(&dv.x, &hcv.norm, &dv.normed, rows, s, eps);
            }
            hcv.project(&mut *rec, &dv.normed, &dv.t, post, &dv.logits, out, rows, s, h);
        };
        // The experts are routed on their GPU (each layer's router then its experts, a device's layers one submit; a
        // prompt's rows grouped by expert there too, where the tensor cores take them), else by the host between a
        // layer's submits (how many rows each expert takes is what the dispatches are sized by). OAIY_HOST_ROUTE
        // routes on the host.
        let on_gpu = cfg.experts <= 1024 && cfg.top_k <= 32 && std::env::var_os("OAIY_HOST_ROUTE").is_none();
        let undo = m.undo.as_ref().filter(|_| check);
        // a prompt's rows as the host routed them (between a layer's submits); on the GPU, each layer's are recorded
        // after its router, their sums added to the streams there
        enum Routed {
            Host(Vec<Vec<(usize, f32)>>),
            /// A layer's experts run on the host (none of its GPU's): their sums, for the device they go up to.
            Summed(usize, Vec<f32>),
            /// A layer's experts its GPU holds some of, a prompt's rows as the host planned them: those it holds by
            /// their places there, and the sums of the rest, run on the host, for the device they go up to.
            Both(usize, Vec<Vec<(usize, f32)>>, Option<Vec<f32>>),
        }
        let experts = |rec: &mut dyn ChainRecorder, dv: &ChainDev, layer: usize, routed: Routed| match routed {
            Routed::Host(assign) => rec.moe_rows(self.layers[layer].moe.experts.as_ref(), &dv.y2_in, &dv.moe_out, &assign),
            Routed::Summed(device, sums) => chains[device].upload(&dv.moe_out, &sums),
            Routed::Both(device, assign, sums) => {
                rec.moe_rows(self.layers[layer].moe.experts.as_ref(), &dv.y2_in, &dv.moe_out, &assign);
                if let Some(sums) = sums {
                    // (the attention's output vector is free until this layer's attention writes it)
                    chains[device].upload(&dv.y_out, &sums);
                    let rows = sums.len();
                    rec.add(&ggml_rs::DeviceVec { len: rows, inner: dv.moe_out.inner.clone() }, &ggml_rs::DeviceVec { len: rows, inner: dv.y_out.inner.clone() });
                }
            }
        };
        // an attention layer's K and V rows and its indexer keys (`[t, index_dim]`), read back, into the host's cache
        let (iq, id) = (cfg.index_heads * cfg.index_dim, cfg.index_dim);
        let to_cache = |i: usize, kvrows: Vec<f32>, raw: Vec<f32>, kv: &mut KvCache| self.cache_rows(kv, i, past, t, kvrows, raw);
        // the recording open on device `d`, and the attention layers whose rows and keys it reads (in order, before
        // whatever else it reads)
                let mut open: Option<Box<dyn ChainRecorder + '_>> = None;
        let mut attn_reads: Vec<usize> = Vec::new();
        // a device's attention layers' rows and keys read at its handoff, into the host's cache once the next device's
        // layers are recorded (as that device runs them)
        let mut to_store: Vec<(usize, Vec<f32>, Vec<f32>)> = Vec::new();
        // a device's recording (its work submitted, its reads its streams and its layers' rows) whose streams go up
        // to the next device (its work held until they do), and its attention layers read
        let mut handoffs: Vec<(Box<dyn ChainRecorder + '_>, usize, Vec<usize>)> = parked.as_mut().map(|p| std::mem::take(&mut p.handoffs)).unwrap_or_default();
        let mut pending: Option<Routed> = None;
        // (OAIY_FN_HOST_LOG: what the run's host layers cost, the waits for their read-backs and their experts)
        static HOST_LOG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let host_log = *HOST_LOG.get_or_init(|| std::env::var_os("OAIY_FN_HOST_LOG").is_some());
        let (mut host_layers, mut host_waited, mut host_ran) = (0usize, 0f64, 0f64);
        if resumed {
            // (as after a handoff: this device's work held till the streams are up)
            let mut r = chains[d].begin();
            r.keep_groups(keep);
            // (a step's row by a check's kernels: a check's rows its steps' bit for bit, and its IQ4_XS matrices the faster)
            r.rows_alike(alike);
            r.hold();
            open = Some(r);
        }
        mark("ready");
        for (i, (layer, cl)) in self.layers.iter().zip(&st.layers).enumerate().skip(start) {
            let dev = layer.device;
            let ple_here = i == cfg.ple_layer;
            if dev != d && pending.is_none() && !(ple_here && ple_vs.is_none()) {
                // the next device's layers recorded as this one runs its own (its streams uploaded to the next once
                // it has, the next's work held until then)
                let mut rec = open.take().unwrap_or_else(|| {
                    let mut r = chains[d].begin();
                    r.keep_groups(keep);
                    // (a step's row by a check's kernels: a check's rows its steps' bit for bit, and its IQ4_XS matrices the faster)
                    r.rows_alike(alike);
                    r
                });
                rec.read(&devs[d].x);
                rec.flush();
                mark("first device recorded and gone");
                handoffs.push((rec, dev, std::mem::take(&mut attn_reads)));
                if first_only {
                    // the chunk parked here: its next device's layers after the next chunk's first part
                    for (pdev, sl, nb) in pooled_valid_updates {
                        if sl < m.kv[pdev].pooled_gpu_valid.len() {
                            m.kv[pdev].pooled_gpu_valid[sl] = nb;
                        }
                    }
                    if let Some(history) = &ple_next_history {
                        self.ple_carry(history, kv);
                    }
                    kv.commit(t);
                    kv.dirty_from = usize::MAX;
                    return Some(Went::Parked(Box::new(Parked { past, t, e, devs: owned.clone()?, ple: ple_owned.clone(), attn_rows, qsa: prompt_qsa, keys: prompt_keys, handoffs, at: i, kept, tapped })));
                }
                // the chunk before's last device done with (its scratch back) before this chunk's work there
                                if let Some(p) = prev.take() {
                    p.finish(self, kv);
                }
                mark("the chunk before finished");
                                d = dev;
                let mut r = chains[d].begin();
                r.keep_groups(keep);
                // (a step's row by a check's kernels: a check's rows its steps' bit for bit, and its IQ4_XS matrices the faster)
                r.rows_alike(alike);
                r.hold();
                open = Some(r);
            } else if dev != d || ple_here && ple_vs.is_none() {
                if let Some(p) = prev.take() {
                    p.finish(self, kv);
                }
                // (a handoff before this one's first: its streams up to its next device before that one's held work
                // is finished below)
                for (from, to, reads) in handoffs.drain(..) {
                    let mut got = from.finish().into_iter();
                    for &a in &reads {
                        let (kvrows, raw) = (got.next().expect("a layer's K and V"), got.next().expect("its indexer keys"));
                        to_store.push((a, kvrows, raw));
                    }
                    chains[to].upload(&devs[to].x, &got.next().expect("the streams"));
                }
                // what this device has pending, then the streams through the host (to the next device, or the
                // n-gram layer where it is not chained)
                let dv = &devs[d];
                let mut rec = open.take().unwrap_or_else(|| {
                    let mut r = chains[d].begin();
                    r.keep_groups(keep);
                    // (a step's row by a check's kernels: a check's rows its steps' bit for bit, and its IQ4_XS matrices the faster)
                    r.rows_alike(alike);
                    r
                });
                if let Some(routed) = pending.take() {
                    experts(&mut *rec, dv, i - 1, routed);
                    rec.stream_apply(&dv.x, &dv.moe_out, &dv.post2, t, s, h);
                }
                rec.read(&dv.x);
                let mut got = rec.finish().into_iter();
                for &a in &attn_reads {
                    let (kvrows, raw) = (got.next().expect("a layer's K and V"), got.next().expect("its indexer keys"));
                    to_store.push((a, kvrows, raw));
                }
                attn_reads.clear();
                let mut x = Tensor::from_vec(got.next().expect("the streams"), vec![t, s * h]);
                if ple_here && ple_vs.is_none() {
                    let b = self.devices[dev].as_ref();
                    let emb = b.to_device(Tensor::from_vec(ple_emb.clone(), vec![t, cfg.ple_dim]));
                    x = self.ple_forward(b, &b.to_device(x), &emb, kv).to_host();
                }
                d = dev;
                chains[d].upload(&devs[d].x, x.data());
            }
            let dv = &devs[d];
            let rec: &mut dyn ChainRecorder = &mut **open.get_or_insert_with(|| {
                let mut r = chains[d].begin();
                r.keep_groups(keep);
                // (a step's row by a check's kernels: a check's rows its steps' bit for bit, and its IQ4_XS matrices the faster)
                r.rows_alike(alike);
                // a prompt's chunk's work on its first device held till its handoff too, then let go at once: its
                // pieces submitted one by one as they were recorded ran the GPU's kernels some three times as long
                // (a chunk of 512 some 340 ms of them where held 100; a step's own few go as they are)
                if t > CHECK_ROWS && self.devices.len() > 1 {
                    r.hold();
                }
                r
            });
            if let (true, Some((p, v)), Some(window)) = (ple_here, ple_vs, &ple_window) {
                // the n-gram layer on its device: the last layer's experts written back first
                if let Some(routed) = pending.take() {
                    experts(&mut *rec, dv, i - 1, routed);
                    rec.stream_apply(&dv.x, &dv.moe_out, &dv.post2, t, s, h);
                }
                if let Some(backup) = undo.and_then(|u| u.window.as_ref()) {
                    rec.copy(window, 0, backup, 0, window.len);
                }
                p.key.mul(&mut *rec, s * h, cfg.ple_dim, &v.emb, &v.key, t);
                p.value.mul(&mut *rec, h, cfg.ple_dim, &v.emb, &v.value, t);
                rec.ple_gate(&v.key, &dv.x, &v.value, &p.norm_key, &p.norm_query, &p.norm_conv, &v.gated, &v.conv_in, t, s, h, eps);
                if kept.is_empty() {
                    rec.ple_conv(&dv.x, &v.gated, &v.conv_in, window, &p.conv, t, s * h, cfg.ple_kernel, cfg.ngram);
                } else {
                    // the conv in parts, each kept state's rows then the window's copy: the first part where the rows
                    // are, the later ones (few) through the parts' own vectors and back
                    let w = s * h;
                    let mut done = 0;
                    for (end, to) in kept.iter().map(|tap| (tap.row, tap.window.as_ref())).chain(std::iter::once((t, None))) {
                        let n = end - done;
                        if n > 0 && done == 0 {
                            rec.ple_conv(&dv.x, &v.gated, &v.conv_in, window, &p.conv, n, w, cfg.ple_kernel, cfg.ngram);
                        } else if n > 0 {
                            let seg = &segs.expect("a tapped run's later rows' vectors")[d];
                            let (sx, sg, sc) = (first_of(&seg.x, n * w), first_of(&seg.gated, n * w), first_of(&seg.conv_in, n * w));
                            rec.copy(&dv.x, done * w, &sx, 0, n * w);
                            rec.copy(&v.gated, done * w, &sg, 0, n * w);
                            rec.copy(&v.conv_in, done * w, &sc, 0, n * w);
                            rec.ple_conv(&sx, &sg, &sc, window, &p.conv, n, w, cfg.ple_kernel, cfg.ngram);
                            rec.copy(&sx, 0, &dv.x, done * w, n * w);
                        }
                        if let Some(to) = to {
                            rec.copy(window, 0, to, 0, window.len);
                        }
                        done = end;
                    }
                }
            }
            let applied = pending.take().map(|routed| experts(&mut *rec, dv, i - 1, routed)).is_some();
            hc(&mut *rec, dv, t, &cl.attn_hc, applied.then_some((&dv.moe_out, &dv.post2)), &dv.post, &dv.y_in);
            match (&layer.mixer, &cl.mixer) {
                (Mixer::Gdn(g), ChainMixer::Gdn { ba, conv, a, dt, norm, slot }) => {
                    let (sv, cv) = &states[*slot];
                    // a check's qkv and beta-alpha rows where undoing it finds them, its state and window backed up
                    let (qkv, bav) = match undo {
                        Some(u) => (&u.inputs[*slot].0, &u.inputs[*slot].1),
                        None => (&dv.qkv, &dv.ba),
                    };
                    rec.exl3_rows(chain_packed(&g.qkv)?, &dv.y_in, qkv, t);
                    rec.exl3_rows(chain_packed(&g.z)?, &dv.y_in, &dv.z, t);
                    ba.mul(&mut *rec, 2 * cfg.nv, h, &dv.y_in, bav, t);
                    if let Some(u) = undo {
                        rec.copy(sv, 0, &u.backups[*slot].0, 0, sv.len);
                        rec.copy(cv, 0, &u.backups[*slot].1, 0, cv.len);
                    }
                    let dn = DeltaNet { rows: t, v_heads: cfg.nv, k_heads: cfg.nk, k_dim: cfg.kd, v_dim: cfg.vd, scale_q: 1.0 / (cfg.vd as f32).sqrt(), eps, sigmoid_gate: true };
                    if kept.is_empty() {
                        rec.ssm_conv(qkv, conv, cv, &dv.conv, t, conv_dim, cfg.conv);
                        rec.delta_net(&dv.conv, &dv.z, bav, a, dt, norm, sv, &dv.core, dn);
                    } else {
                        // the recurrence in parts, each kept state's rows then its copies (as the n-gram layer's)
                        let vw = cfg.nv * cfg.vd;
                        let mut done = 0;
                        for (end, to) in kept.iter().map(|tap| (tap.row, Some(&tap.gdn[*slot]))).chain(std::iter::once((t, None))) {
                            let n = end - done;
                            if n > 0 && done == 0 {
                                rec.ssm_conv(qkv, conv, cv, &dv.conv, n, conv_dim, cfg.conv);
                                rec.delta_net(&dv.conv, &dv.z, bav, a, dt, norm, sv, &dv.core, DeltaNet { rows: n, ..dn });
                            } else if n > 0 {
                                let seg = &segs.expect("a tapped run's later rows' vectors")[d];
                                let (sq, sc, sz, sb, so) = (first_of(&seg.qkv, n * conv_dim), first_of(&seg.conv, n * conv_dim), first_of(&seg.z, n * vw), first_of(&seg.ba, n * 2 * cfg.nv), first_of(&seg.core, n * vw));
                                rec.copy(qkv, done * conv_dim, &sq, 0, n * conv_dim);
                                rec.copy(&dv.z, done * vw, &sz, 0, n * vw);
                                rec.copy(bav, done * 2 * cfg.nv, &sb, 0, n * 2 * cfg.nv);
                                rec.ssm_conv(&sq, conv, cv, &sc, n, conv_dim, cfg.conv);
                                rec.delta_net(&sc, &sz, &sb, a, dt, norm, sv, &so, DeltaNet { rows: n, ..dn });
                                rec.copy(&so, 0, &dv.core, done * vw, n * vw);
                            }
                            if let Some((ts, tc)) = to {
                                rec.copy(sv, 0, ts, 0, sv.len);
                                rec.copy(cv, 0, tc, 0, cv.len);
                            }
                            done = end;
                        }
                    }
                    rec.exl3_rows(chain_packed(&g.out)?, &dv.core, &dv.y_out, t);
                }
                (Mixer::Attn(a), ChainMixer::Attn { q_norm, k_norm, iq_norm, ik_norm, slot }) => {
                    // the cache the host's: a prompt's chunk reads this layer's rows streamed up from it (the chunk
                    // before's in it first, and the device's work so far gone ahead of the write, whose last layer read
                    // the same vectors); a step's or a few rows' attention is the host's (below)
                    let hosted = offload && t <= CHECK_ROWS;
                    if offload && !hosted {
                        if let Some(p) = prev.take() {
                            p.finish(self, kv);
                        }
                        rec.flush();
                        let s = m.kv[d].off.as_ref().and_then(|o| o.stream.as_ref()).expect("a prompt's stream");
                        self.stream_rows(chains[d], kv, i, a.index_slot, past, s, &mut staging);
                    }
                    let g = &m.kv[d];
                    let streamed = g.off.as_ref().and_then(|o| o.stream.as_ref()).filter(|_| offload && !hosted);
                    // (where the device holds the layer's rows: its copy of the cache, or the stream)
                    let (kvl, rawl) = match streamed {
                        Some(s) => (Some(s.layer.clone()), Some(s.raw.clone())),
                        None if hosted => (None, None),
                        None => (Some(g.layers[*slot].clone()), Some(g.raw[*slot].clone())),
                    };
                    rec.exl3_rows(chain_packed(&a.q)?, &dv.y_in, &dv.qfull, t);
                    rec.exl3_rows(chain_packed(&a.k)?, &dv.y_in, &dv.k, t);
                    rec.exl3_rows(chain_packed(&a.v)?, &dv.y_in, &dv.v, t);
                    rec.exl3_rows(chain_packed(&a.index_qk)?, &dv.y_in, &dv.index, t);
                    if on_gpu {
                        // the run's indexer keys out of the vector the device's next attention layer writes (a
                        // prompt's are read from the device's copy of them)
                        match few_set {
                            Some(f) => rec.copy_cols(&dv.index, &f.keys[d][*slot], t, id, iq + id, iq),
                            None if t == 1 => rec.copy(&dv.index, iq, &st.keys[d], slot * id, id),
                            None => {}
                        }
                    }
                    // and into the device's copy of the raw keys (QSA's pool reads them past the dense span)
                    match (t, few_set, &prompt_keys[d], &rawl) {
                        (_, _, _, None) => {}
                        (1, _, _, Some(rawl)) => {
                            // `past * id` changes every step; skip caching this bind group so `chain_groups` does not thrash.
                            rec.keep_groups(false);
                            rec.copy(&dv.index, iq, rawl, past * id, id);
                            rec.keep_groups(keep);
                        }
                        (_, Some(f), _, Some(rawl)) => rec.store_rows(&f.keys[d][*slot], rawl, t, id, past, id, 0),
                        (_, None, Some(keys), Some(rawl)) => {
                            rec.copy_cols(&dv.index, keys, t, id, iq + id, iq);
                            rec.store_rows(keys, rawl, t, id, past, id, 0);
                        }
                        _ => unreachable!("a run's raw keys have a place"),
                    }
                    rec.copy_cols(&dv.qfull, &dv.q, t * nh, hd, 2 * hd, 0);
                    rec.copy_cols(&dv.qfull, &dv.gate, t * nh, hd, 2 * hd, hd);
                    rec.rmsnorm_rows(&dv.q, q_norm, &dv.qn, t * nh, eps);
                    rec.rmsnorm_rows(&dv.k, k_norm, &dv.kn, t * nkv, eps);
                    rec.rope_partial_rows(&dv.qn, t, nh, hd, rot, &dv.table);
                    rec.rope_partial_rows(&dv.kn, t, nkv, hd, rot, &dv.table);
                    if let Some(kvl) = &kvl {
                        rec.store_rows(&dv.kn, kvl, t, kvd, past, row, 0);
                        rec.store_rows(&dv.v, kvl, t, kvd, past, row, kvd);
                    }
                    let scale = 1.0 / (hd as f32).sqrt();
                    let qsa = g.qsa.as_ref().filter(|q| q.rows >= t).or(prompt_qsa[d].as_ref());
                    let hosted_out;
                    let out = match (&attn_rows[d], qsa, &kvl, &rawl) {
                        (_, _, None, _) | (_, _, _, None) => {
                            // The host's: the rows' queries and index queries (normed and rotated as the device's
                            // are), their keys and values and raw indexer keys read back, the rows into the host's
                            // cache, and their attention there, its output up for the layer to go on with.
                            let o = g.off.as_ref().expect("the offloaded run's vectors");
                            let (ih, ow) = (cfg.index_heads, nh * hd);
                            let (iqv, iqn, out) = (first(&o.iqv, t * ih * id), first(&o.iqn, t * ih * id), first(&o.out, t * ow));
                            rec.copy_cols(&dv.index, &iqv, t, ih * id, iq + id, 0);
                            rec.rmsnorm_rows(&iqv, iq_norm, &iqn, t * ih, eps);
                            rec.rope_partial_rows(&iqn, t, ih, id, rot, iq_table_1d[d].as_ref().unwrap_or(&dv.table));
                            rec.flush();
                            let mut r = chains[d].begin();
                            r.read_range(&dv.qn, 0, t * ow);
                            r.read_range(&iqn, 0, t * ih * id);
                            r.read_range(&dv.kn, 0, t * kvd);
                            r.read_range(&dv.v, 0, t * kvd);
                            r.read_range(&dv.index, 0, t * (iq + id));
                            let waiting = std::time::Instant::now();
                            let mut got = r.finish().into_iter();
                            host_waited += waiting.elapsed().as_secs_f64() * 1e3;
                            let running = std::time::Instant::now();
                            let (qn, iqn_h, kn, v, index) = (got.next().expect("q"), got.next().expect("index q"), got.next().expect("k"), got.next().expect("v"), got.next().expect("index"));
                            let kvrows: Vec<f32> = kn.chunks_exact(kvd).zip(v.chunks_exact(kvd)).flat_map(|(k, v)| k.iter().chain(v).copied()).collect();
                            let raw: Vec<f32> = index.chunks_exact(iq + id).take(t).flat_map(|r| r[iq..].iter().copied()).collect();
                            to_cache(i, kvrows, raw, kv);
                            let blocks = (past + t) / cfg.index_ratio;
                            self.pool_host(a, kv, &mut host_pooled[*slot], blocks);
                            let y = self.host_attention(i, kv, &host_pooled[*slot], &qn, &iqn_h, past, t);
                            chains[d].upload_at(&out, 0, &y);
                            host_ran += running.elapsed().as_secs_f64() * 1e3;
                            hosted_out = out;
                            &hosted_out
                        }
                        (_, Some(q), Some(kvl), Some(rawl)) if sparse => {
                            // past the dense span: the indexer's queries, incrementally cached pooled+normed+RoPE'd
                            // block keys (recomputing only newly completed blocks via fused `qsa_pool_norm_rope`),
                            // each row's top blocks, and its attention over them and its tail block.
                            let (ih, nb, keep) = (cfg.index_heads, (past + t) / ratio, cfg.index_budget / ratio);
                            let (iqv, iqn) = (first(&q.iq, t * ih * id), first(&q.iqn, t * ih * id));
                            rec.copy_cols(&dv.index, &iqv, t, ih * id, iq + id, 0);
                            rec.rmsnorm_rows(&iqv, iq_norm, &iqn, t * ih, eps);
                            rec.rope_partial_rows(&iqn, t, ih, id, rot, iq_table_1d[d].as_ref().unwrap_or(&dv.table));
                            let pooledn = if streamed.is_none() && *slot < g.pooled_gpu.len() && g.pooled_gpu[*slot].len >= nb * id {
                                let valid = g.pooled_gpu_valid[*slot].min(past / ratio).min(nb);
                                let dst = first(&g.pooled_gpu[*slot], nb * id);
                                if valid < nb {
                                    rec.qsa_pool_norm_rope(rawl, ik_norm, &q.table, &dst, valid, nb, ratio, id, rot, eps);
                                }
                                pooled_valid_updates.push((d, *slot, nb));
                                dst
                            } else {
                                let dst = first(&q.pooledn, nb * id);
                                rec.qsa_pool_norm_rope(rawl, ik_norm, &q.table, &dst, 0, nb, ratio, id, rot, eps);
                                dst
                            };
                            rec.qsa_scores(&iqn, &pooledn, &q.scores, t, ih, id, nb, past, ratio, 1.0 / (id as f32).sqrt());
                            rec.qsa_select(&q.scores, &q.list, t, nb, past, ratio, keep);
                            rec.qsa_attention(&dv.qn, kvl, &q.list, &q.out, t, nh, nkv, hd, past, ratio, keep, scale);
                            &q.out
                        }
                        (Some(scratch), _, Some(kvl), _) if few => {
                            // a row at a time as a step attends (the decode kernel's sums: a check's rows a step's bit
                            // for bit)
                            let (q1, qh) = (&few_set.expect("a few rows' vectors").q1[d], nh * hd);
                            for r in 0..t {
                                rec.copy(&dv.qn, r * qh, q1, 0, qh);
                                rec.attention(q1, kvl, &g.out, nh, nkv, hd, 0, past + r + 1, g.cap, scale);
                                rec.copy(&g.out, 0, scratch, r * qh, qh);
                            }
                            scratch
                        }
                        (Some(scratch), _, Some(kvl), _) => {
                            rec.attention_rows(&dv.qn, kvl, scratch, t, nh, nkv, hd, past, None, scale);
                            scratch
                        }
                        (None, _, Some(kvl), _) => {
                            rec.attention(&dv.qn, kvl, &g.out, nh, nkv, hd, 0, past + 1, g.cap, scale);
                            &g.out
                        }
                    };
                    rec.mul_sigmoid(out, &dv.gate, &dv.gated, t * nh * hd);
                    rec.exl3_rows(chain_packed(&a.o)?, &dv.gated, &dv.y_out, t);
                }
                _ => unreachable!("layer {i}'s vectors are its mixer's"),
            }
            hc(&mut *rec, dv, t, &cl.mlp_hc, Some((&dv.y_out, &dv.post)), &dv.post2, &dv.y2_in);
            cl.router.mul(&mut *rec, cfg.experts + 1, h, &dv.y2_in, &dv.router, t);
            // (experts the GPU holds some of: the rest are the host's, which reads the layer's router and input back)
            let rest = layer.moe.experts.host_rest();
            if on_gpu && !cl.host && rec.moe_routed_into(layer.moe.experts.as_ref(), &dv.y2_in, &dv.x, &dv.post2, &dv.router, cfg.top_k, t, s) {
                // the experts after it, on the device, their sums into the streams; the recording goes on
                // (a step's or a few rows' rows the host's already, where the cache is)
                if let ChainMixer::Attn { slot, .. } = &cl.mixer {
                    if !(offload && t <= CHECK_ROWS) {
                        let (lv, rv) = cache_vecs(&m.kv[d], *slot);
                        rec.read_range(&lv, past * row, t * row);
                        match few_set {
                            Some(f) => rec.read(&f.keys[d][*slot]),
                            None if t == 1 => rec.read_range(&st.keys[d], slot * id, id),
                            None => rec.read_range(&rv, past * id, t * id),
                        }
                        attn_reads.push(i);
                    }
                }
                if !rest {
                    continue;
                }
                // the experts the device does not hold: its run waited for, the rest run here, their sum added to the
                // streams as the next layer begins; and the next layer's router on this one's input, which predicts
                // most of the experts it will route to (those it does not hold read ahead from the drive meanwhile)
                rec.read(&dv.router);
                rec.read_range(&dv.y2_in, 0, t * h);
                // (OAIY_FN_READ_AHEAD=0: none read ahead, and the next layer's router not run for it; else the experts
                // read ahead where their drive is quick, about three records for each one used)
                static AHEAD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let ahead = *AHEAD.get_or_init(|| std::env::var_os("OAIY_FN_READ_AHEAD").is_none_or(|v| v != "0"));
                let next = (ahead && i + 1 < cfg.layers && self.layers[i + 1].device == d && self.layers[i + 1].moe.experts.host_rest()).then(|| &st.layers[i + 1]);
                if let Some(nl) = next {
                    nl.router.mul(&mut *rec, cfg.experts + 1, h, &dv.y2_in, &dv.router_next, t);
                    rec.read_range(&dv.router_next, 0, t * (cfg.experts + 1));
                }
                if let Some(p) = prev.take() {
                    p.finish(self, kv);
                }
                for (from, to, reads) in handoffs.drain(..) {
                    let mut got = from.finish().into_iter();
                    for &a in &reads {
                        let (kvrows, raw) = (got.next().expect("a layer's K and V"), got.next().expect("its indexer keys"));
                        to_store.push((a, kvrows, raw));
                    }
                    chains[to].upload(&devs[to].x, &got.next().expect("the streams"));
                }
                let waiting = std::time::Instant::now();
                let mut got = open.take().expect("the layer's recording").finish().into_iter();
                host_waited += waiting.elapsed().as_secs_f64() * 1e3;
                for a in attn_reads.drain(..) {
                    let (kvrows, raw) = (got.next().expect("a layer's K and V"), got.next().expect("its indexer keys"));
                    to_store.push((a, kvrows, raw));
                }
                let width = cfg.experts + 1;
                let logits = got.next().expect("the router's logits");
                let x = got.next().expect("the experts' input");
                if next.is_some() {
                    let predicted = got.next().expect("the next layer's router on this one's input");
                    self.layers[i + 1].moe.experts.read_ahead(&Tensor::from_vec(predicted, vec![t, width]), cfg.top_k);
                }
                let running = std::time::Instant::now();
                if route_dumping() {
                    let assign: Vec<Vec<(usize, f32)>> = (0..t).map(|r| ggml_rs::exl3::route(&logits[r * width..(r + 1) * width], cfg.top_k)).collect();
                    route_dump(i, past, &assign);
                }
                let sums = layer.moe.experts.forward_rest(&Tensor::from_vec(x, vec![t, h]), &Tensor::from_vec(logits[..t * width].to_vec(), vec![t, width]), cfg.top_k);
                host_layers += 1;
                host_ran += running.elapsed().as_secs_f64() * 1e3;
                pending = sums.map(|sums| Routed::Summed(d, sums.to_host().data().to_vec()));
                continue;
            }
            // The host between this layer's submits: to route its rows, or (a layer no GPU had room for) to run its
            // experts on their input.
            let width = cfg.experts + 1;
            // (a host layer's shared expert on the device where it is there: its outputs read back with the rest)
            let shared = cl.host && rec.moe_shared(layer.moe.experts.as_ref(), &dv.y2_in, &dv.moe_out, t);
            rec.read(&dv.router);
            if cl.host || rest {
                rec.read_range(&dv.y2_in, 0, t * h);
            }
            if shared {
                rec.read_range(&dv.moe_out, 0, t * h);
            }
            let attn_slot = match &cl.mixer {
                ChainMixer::Attn { slot, .. } if !(offload && t <= CHECK_ROWS) => {
                    rec.read_range(&cache_vecs(&m.kv[d], *slot).0, past * row, t * row);
                    rec.read(&dv.index);
                    true
                }
                _ => false,
            };
            // (what this device's recording waits on first: the chunk before's run, and the streams of the device
            // before, whose handoff holds this one's work)
            if let Some(p) = prev.take() {
                p.finish(self, kv);
            }
            for (from, to, reads) in handoffs.drain(..) {
                let mut got = from.finish().into_iter();
                for &a in &reads {
                    let (kvrows, raw) = (got.next().expect("a layer's K and V"), got.next().expect("its indexer keys"));
                    to_store.push((a, kvrows, raw));
                }
                chains[to].upload(&devs[to].x, &got.next().expect("the streams"));
            }
            let waiting = std::time::Instant::now();
            let mut got = open.take().expect("the layer's recording").finish().into_iter();
            host_waited += waiting.elapsed().as_secs_f64() * 1e3;
            // (the device's attention layers before this one, routed on it: their rows and keys are this recording's)
            for a in attn_reads.drain(..) {
                let (kvrows, raw) = (got.next().expect("a layer's K and V"), got.next().expect("its indexer keys"));
                to_store.push((a, kvrows, raw));
            }
            let logits = got.next().expect("the router's logits");
            let input = (cl.host || rest).then(|| got.next().expect("the experts' input"));
            let shared = shared.then(|| got.next().expect("the shared expert's outputs"));
            if attn_slot {
                let (kvrows, index) = (got.next().expect("the run's K and V"), got.next().expect("the run's indexer keys"));
                let raw: Vec<f32> = index.chunks_exact(iq + id).take(t).flat_map(|r| r[iq..].iter().copied()).collect();
                to_cache(i, kvrows, raw, kv);
            }
            pending = Some(match input {
                // a prompt's rows of experts the GPU holds some of: planned on the host (what it lacks taken in first)
                Some(x) if rest && !cl.host => {
                    let running = std::time::Instant::now();
                    let (x, logits) = (Tensor::from_vec(x, vec![t, h]), Tensor::from_vec(logits[..t * width].to_vec(), vec![t, width]));
                    if route_dumping() {
                        let assign: Vec<Vec<(usize, f32)>> = (0..t).map(|r| ggml_rs::exl3::route(&logits.data()[r * width..(r + 1) * width], cfg.top_k)).collect();
                        route_dump(i, past, &assign);
                    }
                    let (assign, sums) = layer.moe.experts.plan_rows(&x, &logits, cfg.top_k).expect("a plan of experts the GPU holds some of");
                    host_layers += 1;
                    host_ran += running.elapsed().as_secs_f64() * 1e3;
                    Routed::Both(d, assign, sums.map(|s| s.to_host().data().to_vec()))
                }
                Some(x) => {
                    let running = std::time::Instant::now();
                    if route_dumping() {
                        let assign: Vec<Vec<(usize, f32)>> = (0..t).map(|r| ggml_rs::exl3::route(&logits[r * width..(r + 1) * width], cfg.top_k)).collect();
                        route_dump(i, past, &assign);
                    }
                    let (x, logits) = (Tensor::from_vec(x, vec![t, h]), Tensor::from_vec(logits[..t * width].to_vec(), vec![t, width]));
                    let sums = match &shared {
                        Some(shared) => layer.moe.experts.forward_given(&x, &logits, cfg.top_k, shared),
                        None => layer.moe.experts.forward(&x, &logits, cfg.top_k),
                    };
                    host_layers += 1;
                    host_ran += running.elapsed().as_secs_f64() * 1e3;
                    Routed::Summed(d, sums.to_host().data().to_vec())
                }
                None => {
                    let assign: Vec<Vec<(usize, f32)>> = (0..t).map(|r| ggml_rs::exl3::route(&logits[r * width..(r + 1) * width], cfg.top_k)).collect();
                    route_dump(i, past, &assign);
                    Routed::Host(assign)
                }
            });
        }
        // the last layer's experts, its write-back, the streams' collapse and the head, on the last device (the
        // chain's state saw to it)
        debug_assert_eq!(d, self.devices.len() - 1);
        let dv = &devs[d];
        let mut rec = open.take().unwrap_or_else(|| {
            let mut r = chains[d].begin();
            r.keep_groups(keep);
            // (a step's row by a check's kernels: a check's rows its steps' bit for bit, and its IQ4_XS matrices the faster)
            r.rows_alike(alike);
            r
        });
        if let Some(routed) = pending.take() {
            experts(&mut *rec, dv, cfg.layers - 1, routed);
            rec.stream_apply(&dv.x, &dv.moe_out, &dv.post2, t, s, h);
        }
        // the trunk's streams for the prediction layer: a step's or a check's rows; a prompt's chunk fills the layer's
        // cache over its positions (but the last, whose next token it does not have) and keeps its last row
        let mut hid = None;
        if let (Some(mc), Some(mp)) = (&st.mtp, &self.mtp) {
            // If a checkpoint restore rolled the trunk back behind cached MTP rows, clamp `g.valid`
            // so speculative drafts never attend to K/V entries from a discarded branch.
            if !resumed {
                if let Some(g) = m.mtp_kv.as_mut().filter(|g| g.owner == kv.id) {
                    let clean = kv.dirty_from.min(past);
                    if g.valid > clean {
                        g.valid = clean;
                        if g.start > g.valid {
                            g.start = g.valid;
                        }
                    }
                }
            }
            if given.is_some() || offload {
                // Multimodal MRoPE runs have 3D positions that diverge from sequential 1D `past..past+t`,
                // and host-offloaded single-GPU runs have no VRAM headroom for GPU MTP KV allocations;
                // invalidate the 1D MTP KV cache instead of filling it or triggering unguarded GPU OOM.
                if let Some(g) = m.mtp_kv.as_mut() {
                    g.owner = 0;
                    g.valid = 0;
                }
                hid = Some((0, 0));
            } else if t <= CHECK_ROWS {
                rec.copy(&dv.x, 0, &mc.hid, 0, t * s * h);
                hid = Some((past, t));
            } else {
                self.mtp_prompt(mp, mc, &mut m, chains[d], &mut *rec, &e, &dv.x, t, past, kv.id);
                rec.copy(&dv.x, (t - 1) * s * h, &mc.hid, 0, s * h);
                hid = Some((past + t - 1, 1));
            }
        }
        // (a greedy request's run: its rows' tokens picked here, those read where megabytes of logits were)
        let pick = self.pick.load(Ordering::Relaxed);
        if check {
            // every row's streams collapsed, then the head
            hc(&mut *rec, dv, t, &st.collapse, None, &dv.post, &dv.mixed);
            rec.exl3_rows(chain_packed(&self.head)?, &dv.mixed, &dv.head, t);
            if pick {
                rec.argmax_rows(&dv.head, t, cfg.vocab, &dv.picks);
                rec.read(&dv.picks);
            } else {
                rec.read(&dv.head);
            }
        } else {
            // the last row's streams collapsed (in a step's own vectors), then the head
            let one = &st.devs[d];
            if t > 1 {
                rec.copy(&dv.x, (t - 1) * s * h, &one.x, 0, s * h);
            }
            hc(&mut *rec, one, 1, &st.collapse, None, &one.post, &one.mixed);
            rec.exl3_rows(chain_packed(&self.head)?, &one.mixed, &one.head, 1);
            if pick {
                rec.argmax_rows(&one.head, 1, cfg.vocab, &one.picks);
                rec.read(&one.picks);
            } else {
                rec.read(&one.head);
            }
        }
        mark("last device recorded");
        if host_log && host_layers > 0 {
            eprintln!("    fn run of {t} at {past}: {host_layers} layers' experts on the host {host_ran:.2} ms, the waits for their inputs {host_waited:.2} ms, {:.2} ms in all so far", clock.elapsed().as_secs_f64() * 1e3);
        }
                // each handoff in turn: its device's streams (once it has run) up to the next, whose held work then goes
        for (from, to, reads) in handoffs.drain(..) {
            let mut got = from.finish().into_iter();
            mark("first device waited for and read");
            for &a in &reads {
                let (kvrows, raw) = (got.next().expect("a layer's K and V"), got.next().expect("its indexer keys"));
                to_store.push((a, kvrows, raw));
            }
            chains[to].upload(&devs[to].x, &got.next().expect("the streams"));
        }
        mark("streams up");
                // the last device's work going (held till its streams were up) as the host stores the others' rows
        rec.flush();
        mark("last device gone");
                if let Some(p) = prev.take() {
            p.finish(self, kv);
        }
        for (a, kvrows, raw) in to_store.drain(..) {
            to_cache(a, kvrows, raw, kv);
        }
        if offload {
            m.kv[0].pooled = host_pooled;
        }
        for (dev, sl, nb) in pooled_valid_updates {
            if sl < m.kv[dev].pooled_gpu_valid.len() {
                m.kv[dev].pooled_gpu_valid[sl] = nb;
            }
        }
        if let Some(at) = hid {
            m.mtp_hid = at;
        }
        if !resumed {
            if let Some(history) = &ple_next_history {
                self.ple_carry(history, kv);
            }
            kv.commit(t);
        }
        kv.dirty_from = usize::MAX;
        if t == 1 {
            self.decoded.store(true, Ordering::Relaxed);
        }
        st.runs.fetch_add(1, Ordering::Relaxed);
        mark("rows stored");
        if phases {
            eprintln!("    fn run of {t} at {past}: {}", marks.iter().map(|(w, ms)| format!("{w} {ms:.0}")).collect::<Vec<_>>().join(", "));
        }
        drop(kept);
        Some(Went::Run(ChainedRun { rec, attn_reads, at: past, t, tapped: std::mem::take(&mut tapped) }))
    }
}
