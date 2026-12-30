//! MiniCPM-o 5.5's speech decoder: a small Llama that turns what the language model says into audio tokens, 25 for each
//! second, which [`super::voice`] makes sound of. It is given each spoken token with the state the language model was in
//! when it had written it, so it speaks the words as the model means them, not as text read out.
//!
//! The weights are the publisher's `tts/…-tts-F16.gguf`, read in place. Its layers run chained on the backend's device
//! ([`chain`]), or on the CPU. A turn is spoken a unit at a time, each unit's words and sound carrying on from the ones
//! before; how it is sampled is the publisher's `MiniCPMTTS.generate_chunk`.

mod chain;

use std::path::Path;
use std::sync::Arc;

use ggml_rs::{ops, Backend, CpuBackend, Tensor};
use gguf::{GgufFile, TensorInfo};

use crate::llm::kv_cache::KvCache;
use crate::llm::loader::{TensorIndex, Weight};
use crate::llm::LlamaConfig;

/// The audio tokens a unit's speech is made of: a second of sound.
pub const UNIT_CODES: usize = 25;

const TEMPERATURE: f32 = 0.8;
const REPEAT_PENALTY: f32 = 1.05;
const REPEAT_WINDOW: usize = 16;

/// A layer's weights on the host: its norms, its projections (`[out, in]`), the gate and up of its feed-forward.
struct Layer {
    attn_norm: Tensor,
    q: Weight,
    k: Weight,
    v: Weight,
    out: Weight,
    ffn_norm: Tensor,
    gate: Weight,
    up: Weight,
    down: Weight,
}

/// What runs the layers: they are on one side alone.
enum Body {
    Host { layers: Vec<Layer>, norm: Tensor, head: Weight },
    Device { backend: Arc<dyn Backend>, layers: chain::Layers },
}

pub struct Talker {
    cfg: LlamaConfig,
    /// What runs beside the layers, a row at a time, and the layers where no device does.
    cpu: CpuBackend,
    body: Body,
    /// The file, whose table of the language model's words (248,144 rows) is read a row at a time where it lies.
    file: GgufFile,
    words: TensorInfo,
    /// The audio tokens' rows, `[codes, d]`.
    codes: Vec<f32>,
    n_codes: usize,
    /// The language model's state into this one's width: two layers with a ReLU between.
    project: [(Tensor, Tensor); 2],
    /// The width of the language model whose states it reads.
    hidden: usize,
    text_eos: u32,
    audio_bos: u32,
}

/// A turn as it is spoken: the cache of what has been said in it.
pub struct Talking {
    at: usize,
    cache: Cache,
    seed: u64,
}

enum Cache {
    Host(Box<KvCache>),
    Device(chain::Cache),
}

impl Talking {
    /// The turn over, or its cache full: the next words are a new turn's.
    pub fn restart(&mut self) {
        self.at = 0;
        if let Cache::Host(kv) = &mut self.cache {
            kv.reset();
        }
    }
}

impl Talker {
    /// The decoder in the file `path`. `text_eos` and `audio_bos` are the language model's tokens for the end of a
    /// turn's words and the start of its sound ([`super::tokens::Tokens`]).
    pub fn load(path: &Path, backend: Arc<dyn Backend>, text_eos: u32, audio_bos: u32) -> Result<Talker, String> {
        let said = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        let file = GgufFile::open(path).map_err(|e| said(&e))?;
        let mut cfg = LlamaConfig::from_gguf(&file).map_err(|e| said(&e))?;
        let idx = TensorIndex::new(&file);
        let d = cfg.embedding_dim;
        let table = |name: &str| -> Result<Tensor, String> { idx.take(name, &[]).map_err(|e| said(&e)) };
        let matrix = |name: &str, n: usize, k: usize| -> Result<Tensor, String> {
            let t = table(name)?;
            if t.shape() != [n, k] {
                return Err(said(&format!("{name} is {:?} where [{n}, {k}] is meant", t.shape())));
            }
            Ok(t)
        };
        let codes = table("emb_code.0.weight")?;
        let n_codes = codes.shape()[0];
        if n_codes < 2 || codes.numel() != n_codes * d || cfg.n_heads * cfg.head_dim != d || cfg.n_kv_heads != cfg.n_heads {
            return Err(said(&"not a speech decoder's layout"));
        }
        cfg.vocab_size = n_codes;
        let words = idx.info("emb_text.weight").cloned().ok_or_else(|| said(&"no emb_text.weight"))?;
        if words.shape.first() != Some(&(d as u64)) || words.dtype != gguf::GgmlType::F16 || words.numel() / d as u64 <= text_eos.max(audio_bos) as u64 {
            return Err(said(&"emb_text.weight is not the language model's words in f16"));
        }
        let (p1, p2) = (table("projector_semantic.linear1.weight")?, matrix("projector_semantic.linear2.weight", d, d)?);
        let hidden = p1.shape().get(1).copied().unwrap_or(0);
        if p1.shape() != [d, hidden] || hidden == 0 {
            return Err(said(&"projector_semantic.linear1.weight has another width"));
        }
        let bias = |name: &str| -> Result<Tensor, String> {
            let t = table(name)?;
            if t.numel() != d {
                return Err(said(&format!("{name} has {} values where {d} are meant", t.numel())));
            }
            Ok(t)
        };
        let project = [(p1, bias("projector_semantic.linear1.bias")?), (p2, bias("projector_semantic.linear2.bias")?)];
        let ff = cfg.ff_dim;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let w = |part: &str, n: usize, k: usize| matrix(&format!("blk.{l}.{part}.weight"), n, k).map(Weight::Dense);
            layers.push(Layer {
                attn_norm: bias(&format!("blk.{l}.attn_norm.weight"))?,
                q: w("attn_q", d, d)?,
                k: w("attn_k", d, d)?,
                v: w("attn_v", d, d)?,
                out: w("attn_output", d, d)?,
                ffn_norm: bias(&format!("blk.{l}.ffn_norm.weight"))?,
                gate: w("ffn_gate", ff, d)?,
                up: w("ffn_up", ff, d)?,
                down: w("ffn_down", d, ff)?,
            });
        }
        let norm = bias("output_norm.weight")?;
        let head = Weight::Dense(matrix("head_code.0.weight", n_codes, d)?);
        let on_device = match backend.chain() {
            Some(c) if std::env::var_os("OAIY_NO_CHAIN").is_none() => chain::Layers::new(c, &cfg, &layers, &norm, &head),
            _ => None,
        };
        let body = match on_device {
            Some(layers) => Body::Device { backend, layers },
            None => Body::Host { layers, norm, head },
        };
        Ok(Talker { cfg, cpu: CpuBackend::new(), body, words, codes: codes.data().to_vec(), n_codes, project, hidden, text_eos, audio_bos, file })
    }

    /// The width of the language model's states it is given.
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// Whether its layers are on the device.
    pub fn on_device(&self) -> bool {
        matches!(self.body, Body::Device { .. })
    }

    /// A conversation's speaking: one turn after another. `seed` draws its audio tokens.
    pub fn talk(&self, seed: u64) -> Talking {
        let cache = match &self.body {
            Body::Host { .. } => Cache::Host(Box::new(KvCache::new(&self.cpu, self.cfg.n_layers, self.cfg.context_length, self.cfg.n_kv_heads, self.cfg.head_dim))),
            Body::Device { .. } => Cache::Device(chain::Cache::default()),
        };
        Talking { at: 0, cache, seed }
    }

    /// A unit's words into audio tokens: `words` are the tokens spoken in it, each with the language model's state after
    /// it ([`Self::hidden`] values). A unit within a turn makes [`UNIT_CODES`]; its first and its last make what the words
    /// take, `most` at most. `end`: the turn ends with these words, and the next ones are another's.
    pub fn say(&self, turn: &mut Talking, words: &[(u32, Vec<f32>)], end: bool, most: usize) -> Result<Vec<u32>, String> {
        let d = self.cfg.embedding_dim;
        let mut rows = Vec::with_capacity((words.len() + 2) * d);
        for (id, state) in words {
            let word = self.word(*id)?;
            let meant = self.meant(state)?;
            rows.extend(word.iter().zip(&meant).map(|(a, b)| a + b));
        }
        if end {
            rows.extend(self.word(self.text_eos)?);
        }
        rows.extend(self.word(self.audio_bos)?);
        let n = rows.len() / d;
        if n + most >= self.cfg.context_length {
            return Err(format!("{n} words in a unit are more than the speech decoder reads"));
        }
        // (a turn past what the decoder was made for goes on without what it said before: over a minute with no pause)
        if turn.at + n + most > self.cfg.context_length {
            turn.restart();
        }
        let least = if end || turn.at == 0 { 0 } else { most };
        let eos = self.n_codes - 1;
        let mut out: Vec<u32> = Vec::with_capacity(most);
        let mut logits = self.run(turn, &rows, n)?;
        while out.len() < most {
            let code = draw(&mut logits, &out, (out.len() < least).then_some(eos), &mut turn.seed);
            if code == eos {
                break;
            }
            out.push(code as u32);
            logits = self.run(turn, &self.codes[code * d..(code + 1) * d], 1)?;
        }
        if end {
            turn.restart();
        }
        Ok(out)
    }

    /// The row of the language model's token `id`.
    fn word(&self, id: u32) -> Result<Vec<f32>, String> {
        let row = self.cfg.embedding_dim * 2;
        let bytes = self.file.tensor_bytes(&self.words).map_err(|e| e.to_string())?;
        let at = id as usize * row;
        let row = bytes.get(at..at + row).ok_or_else(|| format!("token {id} is not a word the speech decoder knows"))?;
        Ok(row.chunks_exact(2).map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32()).collect())
    }

    /// The language model's state in this model's width, its length one.
    fn meant(&self, state: &[f32]) -> Result<Vec<f32>, String> {
        if state.len() != self.hidden {
            return Err(format!("a state of {} values where the speech decoder reads {}", state.len(), self.hidden));
        }
        let mut x = Tensor::from_vec(state.to_vec(), vec![1, self.hidden]);
        for (i, (w, b)) in self.project.iter().enumerate() {
            x = self.cpu.linear(&x, w);
            x.data_mut().iter_mut().zip(b.data()).for_each(|(v, b)| *v += b);
            if i == 0 {
                x.data_mut().iter_mut().for_each(|v| *v = v.max(0.0));
            }
        }
        let long = x.data().iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        Ok(x.data().iter().map(|v| v / long).collect())
    }

    /// `n` rows after what the turn holds: the last one's logits over the audio tokens.
    fn run(&self, turn: &mut Talking, rows: &[f32], n: usize) -> Result<Vec<f32>, String> {
        let past = turn.at;
        let logits = match (&self.body, &mut turn.cache) {
            (Body::Device { backend, layers }, Cache::Device(cache)) => layers.run(backend.chain().ok_or("the device's chain is gone")?, &self.cfg, cache, rows, n, past),
            (Body::Host { layers, norm, head }, Cache::Host(kv)) => self.run_host(layers, norm, head, kv, rows, n),
            _ => return Err("a turn of another speech decoder".into()),
        };
        turn.at += n;
        if logits.iter().any(|v| !v.is_finite()) {
            return Err("the speech decoder's sums are not numbers".into());
        }
        Ok(logits)
    }

    fn run_host(&self, layers: &[Layer], norm: &Tensor, head: &Weight, kv: &mut KvCache, rows: &[f32], n: usize) -> Vec<f32> {
        let (b, cfg) = (&self.cpu as &dyn Backend, &self.cfg);
        let (h, hd, d) = (cfg.n_heads, cfg.head_dim, cfg.embedding_dim);
        let past = kv.len;
        let positions: Vec<u32> = (past..past + n).map(|p| p as u32).collect();
        let mut x = Tensor::from_vec(rows.to_vec(), vec![n, d]);
        let heads = |t: Tensor| t.reshape(vec![n, h, hd]).expect("a row's heads");
        for (l, w) in layers.iter().enumerate() {
            let xn = ops::rmsnorm(b, &x, &w.attn_norm, cfg.rms_eps);
            let (mut q, mut k, v) = (heads(w.q.linear(b, &xn)), heads(w.k.linear(b, &xn)), heads(w.v.linear(b, &xn)));
            ops::rope(b, &mut q, &positions, hd, cfg.arch.rope_type(), cfg.rope_theta);
            ops::rope(b, &mut k, &positions, hd, cfg.arch.rope_type(), cfg.rope_theta);
            kv.append(b, l, &k, &v);
            let att = ops::attention(b, &q, kv.k_buffer(l), kv.v_buffer(l), past + n, 1.0 / (hd as f32).sqrt(), past);
            let att = w.out.linear(b, &att.reshape(vec![n, d]).expect("a row's heads side by side"));
            let xn = ops::add_inplace_then_rmsnorm(b, &mut x, &att, &w.ffn_norm, cfg.rms_eps);
            let act = b.silu_mul(&w.gate.linear(b, &xn), &w.up.linear(b, &xn));
            ops::add_inplace(b, &mut x, &w.down.linear(b, &act));
        }
        kv.commit(n);
        let last = Tensor::from_vec(x.data()[(n - 1) * d..].to_vec(), vec![1, d]);
        head.linear(b, &ops::rmsnorm(b, &last, norm, cfg.rms_eps)).data().to_vec()
    }
}

/// An audio token of `logits`, as the publisher draws it: at [`TEMPERATURE`], one said again among the unit's last
/// [`REPEAT_WINDOW`] the less likely for each time, `never` not at all.
fn draw(logits: &mut [f32], said: &[u32], never: Option<usize>, seed: &mut u64) -> usize {
    logits.iter_mut().for_each(|v| *v /= TEMPERATURE);
    let recent = &said[said.len().saturating_sub(REPEAT_WINDOW)..];
    for (i, &c) in recent.iter().enumerate() {
        if recent[..i].contains(&c) {
            continue;
        }
        let by = REPEAT_PENALTY.powi(recent.iter().filter(|&&r| r == c).count() as i32);
        let v = &mut logits[c as usize];
        *v = if *v < 0.0 { *v * by } else { *v / by };
    }
    if let Some(i) = never {
        logits[i] = f32::NEG_INFINITY;
    }
    super::sampling::draw(logits, seed)
}

#[cfg(test)]
mod tests;
