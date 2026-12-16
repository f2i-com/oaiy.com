//! DeepSeek-V4.1 from a GGUF: llama.cpp's `deepseek41` layout (as the GSQ-RCO quantizations ship it: their routed
//! experts in 1- and 2-bit grid types, the trunk in K-quants and Q8_0, the rest BF16 and F32), its Engram tables a GGUF
//! of their own beside the backbone's shards (`deepseek41-engram`) or a single PLE tensor in the backbone.
//! The tensors are the checkpoint's (its floats the
//! safetensors checkpoint's to the bit, its dimensions reversed), so they are served under the names the safetensors
//! loader asks for ([`open`]: an index of where each lies in the files, nothing read): the trunk's quantized matrices as
//! GGML blocks ([`crate::dsv41::linear::Weight::Ggml`]), each layer's routed experts as one tensor a projection
//! (`layers.{l}.ffn.experts.{w1,w2,w3}`, `[experts, n, k]`) from which a record takes an expert's slices
//! ([`crate::dsv41::expert::ExpertFormat::Gguf`]), the Engram tables' rows as IQ4_NL blocks.

use std::path::{Path, PathBuf};

use gguf::GgufFile;
use oaiy_engine::safetensors::{Dtype, StIndex, TensorInfo};
use oaiy_engine::{Error, Result};

use crate::dsv41::config::{gguf_ints, Config};
use crate::dsv41::engram::HashParams;
use crate::dsv41::tokenizer::Tokenizer;

/// The backbone's architecture, and the Engram tables' file's.
pub const ARCH: &str = "deepseek41";
pub const ENGRAM_ARCH: &str = "deepseek41-engram";

/// The `.gguf` files at `path`: the file itself, or a directory's, in name order.
fn ggufs(path: &Path) -> Vec<PathBuf> {
    if path.is_file() {
        return vec![path.to_path_buf()];
    }
    let mut found: Vec<PathBuf> = std::fs::read_dir(path)
        .map(|d| d.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf"))).collect())
        .unwrap_or_default();
    found.sort();
    found
}

/// A GGUF file's architecture (its header alone read).
fn architecture(path: &Path) -> Option<String> {
    let g = GgufFile::open_streaming(path).ok()?;
    g.architecture().ok().map(str::to_string)
}

/// The first shard of the DeepSeek-V4.1 GGUF at `path` (that file, or the lowest-named of a directory's whose
/// architecture is `deepseek41`), or None.
pub fn backbone(path: &Path) -> Option<PathBuf> {
    // (a later shard names the first's architecture too, its reader following the splits: the lowest name is the first)
    ggufs(path).into_iter().find(|p| architecture(p).as_deref() == Some(ARCH))
}

/// The Engram tables' GGUF beside the backbone at `first` (in its directory).
fn engram_tables(first: &Path) -> Option<PathBuf> {
    ggufs(first.parent()?).into_iter().find(|p| architecture(p).as_deref() == Some(ENGRAM_ARCH))
}

/// A DeepSeek-V4.1 GGUF opened: its tensors under the safetensors loader's names (the Engram's n-gram hashing under
/// `engram.*`, its pad token `engram_pad`), its hyperparameters and its tokenizer.
pub struct Opened {
    pub index: StIndex,
    pub config: Config,
    pub tokenizer: Tokenizer,
    pub engram_pad: i64,
    pub(super) hashes: Option<HashParams>,
}

/// The name the safetensors loader gives a GGUF tensor of `deepseek41`'s (llama.cpp's names), or None for one it does
/// not know.
fn renamed(name: &str) -> Option<String> {
    match name {
        "token_embd.weight" => return Some("embed.weight".into()),
        "output.weight" => return Some("head.weight".into()),
        "output_norm.weight" => return Some("norm.weight".into()),
        // (the Engram's n-gram hashing, which a safetensors checkpoint has from `oracle.py`'s file beside it)
        "engram_token_map.weight" => return Some("engram.token_map".into()),
        "engram_multipliers.weight" => return Some("engram.multipliers".into()),
        "engram_primes.weight" => return Some("engram.primes".into()),
        "engram_offsets.weight" => return Some("engram.offsets".into()),
        _ => {}
    }
    let (layer, part) = name.strip_prefix("blk.")?.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    let to = match part {
        "attn_norm.weight" => "attn_norm.weight",
        "ffn_norm.weight" => "ffn_norm.weight",
        "hc_attn_fn.weight" => "hc_attn_fn",
        "hc_attn_base.weight" => "hc_attn_base",
        "hc_attn_scale.weight" => "hc_attn_scale",
        "hc_ffn_fn.weight" => "hc_ffn_fn",
        "hc_ffn_base.weight" => "hc_ffn_base",
        "hc_ffn_scale.weight" => "hc_ffn_scale",
        "attn_q_a.weight" => "attn.wq_a.weight",
        "attn_q_a_norm.weight" => "attn.q_norm.weight",
        "attn_q_b.weight" => "attn.wq_b.weight",
        "attn_kv.weight" => "attn.wkv.weight",
        "attn_kv_a_norm.weight" => "attn.kv_norm.weight",
        "attn_output_a.weight" => "attn.wo_a.weight",
        "attn_output_b.weight" => "attn.wo_b.weight",
        "attn_sinks.weight" => "attn.attn_sink",
        "attn_compressor_kv.weight" => "attn.compressor.wkv.weight",
        "attn_compressor_gate.weight" => "attn.compressor.wgate.weight",
        "attn_compressor_norm.weight" => "attn.compressor.norm.weight",
        "indexer.attn_q_b.weight" => "attn.indexer.wq_b.weight",
        "indexer.proj.weight" => "attn.indexer.weights_proj.weight",
        "indexer.attn_k.weight" => "attn.indexer.wk.weight",
        "indexer.k_norm.weight" => "attn.indexer.k_norm.weight",
        "ffn_gate_inp.weight" => "ffn.gate.weight",
        "exp_probs_b.bias" => "ffn.gate.bias",
        "exp_probs_b_vl.bias" => "ffn.gate.bias_vl",
        "ffn_gate_shexp.weight" => "ffn.shared_experts.w1.weight",
        "ffn_up_shexp.weight" => "ffn.shared_experts.w3.weight",
        "ffn_down_shexp.weight" => "ffn.shared_experts.w2.weight",
        "ffn_gate_exps.weight" => "ffn.experts.w1",
        "ffn_up_exps.weight" => "ffn.experts.w3",
        "ffn_down_exps.weight" => "ffn.experts.w2",
        "engram_q.weight" => "engram.q_weight",
        "engram_k.weight" => "engram.k_weight",
        "engram_gate.weight" => "engram.gate.weight",
        "engram_wkv.weight" | "engram_kv.weight" => "engram.wkv.weight",
        "engram_embd.weight" => "engram.embed.weight",
        _ => return None,
    };
    Some(format!("layers.{layer}.{to}"))
}

/// `t`'s type as the index keeps it: the float types as themselves, a block type by its number.
fn dtype(t: gguf::GgmlType) -> Dtype {
    use gguf::GgmlType as G;
    match t {
        G::F32 => Dtype::F32,
        G::F16 => Dtype::F16,
        G::BF16 => Dtype::BF16,
        G::I32 => Dtype::I32,
        G::I64 => Dtype::I64,
        other => Dtype::Ggml(other as u32),
    }
}

/// Offsets in the shared PLE tensor are global, including for the second layer.
/// Each head owns a consecutive range and their union must cover the table.
fn check_ple_ranges(offsets: &[i64], sizes: &[i64], rows: u64) -> Result<()> {
    let mut next = 0i64;
    for (&offset, &size) in offsets.iter().zip(sizes) {
        if offset != next || size <= 0 {
            return Err(Error::Format("invalid DeepSeek PLE head range".into()));
        }
        next = next.checked_add(size).ok_or_else(|| Error::Format("PLE row count overflows".into()))?;
    }
    if offsets.len() != sizes.len() || next as u64 != rows {
        return Err(Error::Format("PLE head ranges do not cover the embedding table".into()));
    }
    Ok(())
}

/// The DeepSeek-V4.1 GGUF at `path` (its first shard, or a directory holding its shards).
pub fn open(path: &Path) -> Result<Opened> {
    let bad = |m: String| Error::Format(format!("{}: {m}", path.display()));
    let first = backbone(path).ok_or_else(|| bad("no DeepSeek-V4.1 GGUF (architecture deepseek41)".into()))?;
    let g = GgufFile::open_streaming(&first).map_err(|e| bad(e.to_string()))?;
    let shards = gguf::reader::split_shard_paths(&first, g.n_shards()).filter(|_| g.n_shards() > 1).unwrap_or_else(|| vec![first.clone()]);
    let tokenizer = Tokenizer::from_gguf(&g)?;
    let config = Config::from_gguf(&g, tokenizer.vocab_size())?;
    let ple = g.metadata().contains_key("deepseek41.ple.layers");
    let pad_key = if ple { "deepseek41.engram.pad_token_id" } else { "deepseek41.engram_pad_token_id" };
    let engram_pad = g.metadata().get(pad_key).map_or(Ok(2), |v| v.as_i64().ok_or_else(|| bad(format!("invalid {pad_key}"))))?;
    let hashes = if ple {
        let table = g.tensor_by_name("per_layer_token_embd.weight").ok_or_else(|| bad("missing PLE embedding table".into()))?;
        if table.shape.len() != 2 || table.shape[0] != config.engram_head_dim as u64 || config.engram_head_dim == 0 {
            return Err(bad("invalid PLE embedding dimensions".into()));
        }
        let offsets = gguf_ints(&g, "ple.head_offsets")?;
        let primes = gguf_ints(&g, "ple.head_vocab_sizes")?;
        check_ple_ranges(&offsets, &primes, table.shape[1])?;
        Some(HashParams {
            token_map: gguf_ints(&g, "engram.token_map")?,
            pad: engram_pad,
            multipliers: gguf_ints(&g, "ple.layer_multipliers")?,
            primes,
            offsets,
        })
    } else {
        None
    };
    let mut tensors = Vec::with_capacity(g.tensors().len() + 2);
    let mut unknown = Vec::new();
    let mut add = |g: &GgufFile, shard_base: usize, tensors: &mut Vec<(String, TensorInfo)>| {
        for t in g.tensors() {
            let shape: Vec<usize> = t.shape.iter().rev().map(|&d| d as usize).collect();
            let info = TensorInfo { shard: shard_base + g.shard_of(t), dtype: dtype(t.dtype), shape, start: g.tensor_data_offset(t) as u64, nbytes: t.nbytes() };
            if ple && t.name == "per_layer_token_embd.weight" {
                // Each reader addresses the same file range using the global head offsets.
                for l in &config.engram_layer_ids {
                    tensors.push((format!("layers.{l}.engram.embed.weight"), info.clone()));
                }
            } else if let Some(name) = renamed(&t.name) {
                tensors.push((name, info));
            } else {
                unknown.push(t.name.clone());
            }
        }
    };
    add(&g, 0, &mut tensors);
    let mut files = shards;
    if let Some(tables) = (!ple).then(|| engram_tables(&first)).flatten() {
        let e = GgufFile::open_streaming(&tables).map_err(|e| bad(format!("its Engram tables: {e}")))?;
        let base = files.len();
        add(&e, base, &mut tensors);
        files.push(tables);
    }
    if !unknown.is_empty() {
        return Err(bad(format!("{} tensors of no known part ({})", unknown.len(), unknown.iter().take(4).cloned().collect::<Vec<_>>().join(", "))));
    }
    if !config.engram_layer_ids.is_empty() && !tensors.iter().any(|(n, _)| n.ends_with("engram.embed.weight")) {
        return Err(bad("its Engram tables' GGUF (architecture deepseek41-engram) is not beside it".into()));
    }
    Ok(Opened { index: StIndex::from_parts(files, tensors, Vec::new()), config, tokenizer, engram_pad, hashes })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exercise every layer's offsets and both reader modes against the actual checkpoint, including
    /// narrower records read into a scratch buffer that can also hold the widest layer.
    #[test]
    #[ignore = "needs a DeepSeek-V4.1 GGUF directory (DSV41_GGUF)"]
    fn compact_gguf_experts_match_full_scratch_reads() {
        use crate::dsv41::expert::{ExpertFormat, SafetensorsExpertStore};
        use oaiy_engine::store::WeightStore;

        let dir = std::env::var_os("DSV41_GGUF").expect("DSV41_GGUF");
        let model = open(Path::new(&dir)).unwrap();
        let store = |direct| {
            SafetensorsExpertStore::open(&model.index, model.config.n_layers as u32, model.config.n_routed_experts as u32, direct).unwrap()
        };
        let (direct, buffered) = (store(true), store(false));
        let ExpertFormat::Gguf { layers, bytes } = direct.format() else { panic!("expected GGUF experts") };
        let mut scratch = vec![0; *bytes];
        for (i, layout) in layers.iter().enumerate() {
            let (l, e) = (i as u32, (i * 37 % model.config.n_routed_experts) as u32);
            let size = ExpertFormat::gguf_record_bytes(layout);
            let mut compact = vec![0; size];
            direct.fetch(l, e, &mut compact).unwrap();
            buffered.fetch(l, e, &mut scratch).unwrap();
            assert!(compact == scratch[..size], "layer {l}, expert {e}");
            assert!(direct.fetch(l, e, &mut compact[1..]).is_err());
        }
    }

    #[test]
    fn shared_ple_offsets_never_restart_between_layers() {
        assert!(check_ple_ranges(&[0, 2, 5, 10], &[2, 3, 5, 7], 17).is_ok());
        assert!(check_ple_ranges(&[0, 2, 0, 5], &[2, 3, 5, 7], 17).is_err());
        assert!(check_ple_ranges(&[0, 2], &[2, 3], 4).is_err());
        assert!(check_ple_ranges(&[0], &[2, 3], 2).is_err());
        assert!(check_ple_ranges(&[0], &[0], 0).is_err());
        assert!(check_ple_ranges(&[0, i64::MAX], &[i64::MAX, 1], 1).is_err());
    }

    /// A DeepSeek-V4.1 GGUF (DSV41_GGUF: its directory), its tokenizer against the safetensors checkpoint's
    /// (DSV41_MODEL: a directory with its `tokenizer.json`): the same ids for the tests' long text and for every special
    /// token, so its Engram's n-gram table (keyed by ids) is the checkpoint's.
    #[test]
    #[ignore = "needs a DeepSeek-V4.1 GGUF (DSV41_GGUF) and the safetensors checkpoint's tokenizer.json (DSV41_MODEL)"]
    fn a_ggufs_tokenizer_is_the_checkpoints() {
        let (Some(gguf), Some(model)) = (std::env::var_os("DSV41_GGUF"), std::env::var_os("DSV41_MODEL")) else { return };
        let opened = open(Path::new(&gguf)).expect("the GGUF");
        let want = Tokenizer::load(Path::new(&model)).expect("tokenizer.json");
        assert_eq!(opened.tokenizer.vocab_size(), want.vocab_size());
        let text = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/dsv41-prompt.md")).replace("\r\n", "\n");
        let chat = "<｜begin▁of▁sentence｜><｜User｜>Hello there, 你好! 12345 <think>\n</think>\n<｜Assistant｜>";
        for t in [text.as_str(), chat] {
            assert_eq!(opened.tokenizer.encode(t), want.encode(t), "the GGUF's ids of a text");
        }
        for id in 0..want.vocab_size() as u32 {
            assert_eq!(opened.tokenizer.token_bytes(id), want.token_bytes(id), "token {id}'s bytes");
        }
        let cfg = &opened.config;
        assert_eq!((cfg.n_layers, cfg.dim, cfg.n_heads, cfg.head_dim, cfg.n_activated_experts), (40, 5120, 64, 512, 6));
        for name in ["layers.0.attn.wq_a.weight", "layers.0.attn.wo_a.weight", "layers.12.ffn.experts.w1", "layers.1.engram.embed.weight", "embed.weight"] {
            assert!(opened.index.get(name).is_some(), "{name} served");
        }
        // its n-gram hashing the one `oracle.py` wrote for the checkpoint (where its file is beside the tokenizer)
        if let Ok(meta) = StIndex::open_file(&Path::new(&model).join("engram_meta.safetensors")) {
            if let Some(h) = opened.hashes {
                assert_eq!(h.token_map, meta.read_i64("token_map").unwrap());
                assert_eq!(h.multipliers, meta.read_i64("multipliers").unwrap());
                assert_eq!(h.primes, meta.read_i64("primes").unwrap());
                let mut expected = meta.read_i64("offsets").unwrap();
                let mut base = 0;
                for (layer, &rows) in expected.chunks_mut(cfg.engram_cols()).zip(&cfg.engram_num_embeddings) {
                    for offset in layer { *offset += base; }
                    base += rows as i64;
                }
                assert_eq!(h.offsets, expected);
            } else {
                for part in ["token_map", "multipliers", "primes", "offsets"] {
                    assert_eq!(opened.index.read_i64(&format!("engram.{part}")).unwrap(), meta.read_i64(part).unwrap(), "the n-gram hashing's {part}");
                }
            }
            assert_eq!(meta.read_i64("pad_id").unwrap(), vec![opened.engram_pad]);
        }
    }
}
