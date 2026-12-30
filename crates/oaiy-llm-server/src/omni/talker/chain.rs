//! The speech decoder's layers chained on the backend's device ([`ggml_rs::chain`]): a unit's words in one submit, then
//! a submit an audio token, of which a second of speech has 25. The matrices are the file's f16 as they are.

use ggml_rs::{DeviceChain, DeviceVec, Tensor};

use super::Layer;
use crate::llm::loader::Weight;
use crate::llm::LlamaConfig;

struct LayerVecs {
    attn_norm: DeviceVec,
    q: DeviceVec,
    k: DeviceVec,
    v: DeviceVec,
    out: DeviceVec,
    ffn_norm: DeviceVec,
    gate_up: DeviceVec,
    down: DeviceVec,
}

pub(super) struct Layers {
    layers: Vec<LayerVecs>,
    norm: DeviceVec,
    head: DeviceVec,
}

/// A run's vectors for a number of rows; one set for a step's row, another for a unit's words.
struct Work {
    rows: usize,
    x: DeviceVec,
    xn: DeviceVec,
    q: DeviceVec,
    k: DeviceVec,
    v: DeviceVec,
    att: DeviceVec,
    /// The attention's result alone: the same buffer without its scratch.
    seen: DeviceVec,
    y: DeviceVec,
    gate_up: DeviceVec,
    act: DeviceVec,
    table: DeviceVec,
    last: DeviceVec,
    last_n: DeviceVec,
    logits: DeviceVec,
}

/// A turn's keys and values on the device, a buffer a layer (a row its key then its value), and the runs' vectors.
#[derive(Default)]
pub(super) struct Cache {
    layers: Vec<DeviceVec>,
    cap: usize,
    step: Option<Work>,
    words: Option<Work>,
}

/// Rows a cache is first made for: some ten seconds of speech, twice as many each time it is outgrown.
const FIRST_ROWS: usize = 512;

impl Layers {
    /// The weights on `chain`'s device; None where a value is past what f16 holds.
    pub(super) fn new(chain: &dyn DeviceChain, cfg: &LlamaConfig, layers: &[Layer], norm: &Tensor, head: &Weight) -> Option<Layers> {
        let half = |w: &Weight| match w {
            Weight::Dense(t) => chain.vec_f16_rounded(t.data()),
            _ => None,
        };
        let vector = |t: &Tensor| {
            let v = chain.vec(t.numel());
            chain.upload(&v, t.data());
            v
        };
        if cfg.embedding_dim % 4 != 0 || cfg.ff_dim % 4 != 0 {
            return None;
        }
        let layers = layers
            .iter()
            .map(|w| {
                // (the gate and the up one matrix, one matmul)
                let (Weight::Dense(gate), Weight::Dense(up)) = (&w.gate, &w.up) else { return None };
                Some(LayerVecs {
                    attn_norm: vector(&w.attn_norm),
                    q: half(&w.q)?,
                    k: half(&w.k)?,
                    v: half(&w.v)?,
                    out: half(&w.out)?,
                    ffn_norm: vector(&w.ffn_norm),
                    gate_up: chain.vec_f16_rounded(&[gate.data(), up.data()].concat())?,
                    down: half(&w.down)?,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Layers { layers, norm: vector(norm), head: half(head)? })
    }

    /// `rows` rows (`x`, `[rows, d]`) after the `past` the cache holds: the last one's logits.
    pub(super) fn run(&self, chain: &dyn DeviceChain, cfg: &LlamaConfig, cache: &mut Cache, x: &[f32], rows: usize, past: usize) -> Vec<f32> {
        let (d, h, hd, ff, codes, eps) = (cfg.embedding_dim, cfg.n_heads, cfg.head_dim, cfg.ff_dim, cfg.vocab_size, cfg.rms_eps);
        let stride = 2 * d;
        let grown = (past + rows > cache.cap).then(|| {
            let cap = (past + rows).next_power_of_two().max(FIRST_ROWS).min(cfg.context_length.max(past + rows));
            let old = std::mem::replace(&mut cache.layers, self.layers.iter().map(|_| chain.vec(cap * stride)).collect());
            cache.cap = cap;
            (cache.step, cache.words) = (None, None);
            old
        });
        let cap = cache.cap;
        let slot = if rows == 1 { &mut cache.step } else { &mut cache.words };
        if slot.as_ref().is_none_or(|w| w.rows != rows) {
            *slot = Some(Work::new(chain, cfg, rows, cap));
        }
        let w = slot.as_ref().expect("the run's vectors");
        chain.upload(&w.x, x);
        chain.upload(&w.table, &rope_table(cfg.rope_theta, hd, past, rows));
        let neox = matches!(cfg.arch.rope_type(), ggml_rs::RopeType::NeoX);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut r = chain.begin();
        if let Some(old) = &grown {
            for (from, to) in old.iter().zip(&cache.layers).filter(|_| past > 0) {
                r.copy(from, 0, to, 0, past * stride);
            }
        }
        for (l, kv) in self.layers.iter().zip(&cache.layers) {
            r.rmsnorm_rows(&w.x, &l.attn_norm, &w.xn, rows, eps);
            r.matmul_f16_rows_f32(&l.q, d, d, &w.xn, &w.q, rows);
            r.matmul_f16_rows_f32(&l.k, d, d, &w.xn, &w.k, rows);
            r.matmul_f16_rows_f32(&l.v, d, d, &w.xn, &w.v, rows);
            r.rope_rows(&w.q, rows, h, hd, &w.table, neox);
            r.rope_rows(&w.k, rows, h, hd, &w.table, neox);
            r.store_rows(&w.k, kv, rows, d, past, stride, 0);
            r.store_rows(&w.v, kv, rows, d, past, stride, d);
            if rows == 1 {
                r.attention(&w.q, kv, &w.att, h, h, hd, 0, past + 1, cap, scale);
            } else {
                r.attention_rows(&w.q, kv, &w.att, rows, h, h, hd, past, None, scale);
            }
            r.matmul_f16_rows_f32(&l.out, d, d, &w.seen, &w.y, rows);
            r.add(&w.x, &w.y);
            r.rmsnorm_rows(&w.x, &l.ffn_norm, &w.xn, rows, eps);
            r.matmul_f16_rows_f32(&l.gate_up, 2 * ff, d, &w.xn, &w.gate_up, rows);
            r.silu_mul_split_rows(&w.gate_up, &w.act, rows);
            r.matmul_f16_rows_f32(&l.down, d, ff, &w.act, &w.y, rows);
            r.add(&w.x, &w.y);
        }
        r.copy(&w.x, (rows - 1) * d, &w.last, 0, d);
        r.rmsnorm(&w.last, &self.norm, &w.last_n, eps);
        r.matmul_f16_rows_f32(&self.head, codes, d, &w.last_n, &w.logits, 1);
        r.read(&w.logits);
        r.finish().pop().unwrap_or_default()
    }
}

impl Work {
    fn new(chain: &dyn DeviceChain, cfg: &LlamaConfig, rows: usize, cap: usize) -> Work {
        let (d, h, hd, ff) = (cfg.embedding_dim, cfg.n_heads, cfg.head_dim, cfg.ff_dim);
        let v = |len: usize| chain.vec(len);
        let att = v(if rows == 1 { chain.attention_out_len(h, hd, cap) } else { chain.attention_rows_out_len(rows, h, hd, cap) });
        Work {
            rows,
            x: v(rows * d),
            xn: v(rows * d),
            q: v(rows * d),
            k: v(rows * d),
            v: v(rows * d),
            seen: DeviceVec { len: rows * d, inner: att.inner.clone() },
            att,
            y: v(rows * d),
            gate_up: v(rows * 2 * ff),
            act: v(rows * ff),
            table: v(rows * hd),
            last: v(d),
            last_n: v(d),
            logits: v(cfg.vocab_size),
        }
    }
}

/// Each row's rotary pairs, `[rows, head_dim]`: a pair's sine then its cosine.
fn rope_table(theta: f32, hd: usize, past: usize, rows: usize) -> Vec<f32> {
    let inv: Vec<f32> = (0..hd / 2).map(|j| 1.0 / theta.powf(2.0 * j as f32 / hd as f32)).collect();
    (past..past + rows)
        .flat_map(|p| {
            inv.iter().flat_map(move |f| {
                let (s, c) = (p as f32 * f).sin_cos();
                [s, c]
            })
        })
        .collect()
}
