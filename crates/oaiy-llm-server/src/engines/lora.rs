//! PEFT LoRA/rsLoRA inference alongside the original packed Orca weights, and
//! llama.cpp GGUF LoRAs: for Qwen3.8-Flash-Next (read into Hugging Face names and
//! order), and for a dense Qwen3.5 GGUF (the same names and order as the model's). Adapter tensors stay separate; only already-dense tiny projections are
//! combined in device memory. Never rewrite or requantize the base checkpoint.
use oaiy_engine::safetensors::{Dtype, StIndex};
use ggml_rs::{exl3::PackedLinear, Backend, Tensor};
use crate::llm::loader::Weight;
use oaiy_engine::{json::Json, Error, Result};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::Read,
    path::Path,
    sync::Arc,
};

fn bad(s: impl Into<String>) -> Error {
    Error::Format(format!("LoRA: {}", s.into()))
}

/// The model an adapter is for.
pub(crate) enum Base {
    /// Qwen3.8-27B (OrcaSAQ-2-27B): PEFT adapters.
    Qwen27B,
    /// Qwen3.8-Flash-Next: PEFT adapters, or llama.cpp GGUF LoRAs (whose Gated DeltaNet
    /// value heads llama.cpp stores reordered; these are its head counts and widths).
    FlashNext(VHeads),
}

/// Gated DeltaNet head counts and widths, to undo llama.cpp's value-head order.
pub(crate) struct VHeads {
    pub k_heads: usize,
    pub v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
}

impl Base {
    fn accepts(&self, base: &str) -> bool {
        match self {
            Self::Qwen27B => base == "Qwen/Qwen3.8-27B" || base.ends_with("/Qwen/Qwen3.8-27B") || base == "orcarouter/OrcaSAQ-2-27B",
            Self::FlashNext(_) => {
                base == "Qwen/Qwen3.8-Flash-Next"
                    || base.ends_with("/Qwen3.8-Flash-Next")
                    || base == "Qwen/Qwen4-35B-A3B"
                    || base.ends_with("/Qwen4-35B-A3B")
            }
        }
    }
    fn names(&self) -> &'static str {
        match self {
            Self::Qwen27B => "Qwen/Qwen3.8-27B or orcarouter/OrcaSAQ-2-27B",
            Self::FlashNext(_) => "Qwen/Qwen3.8-Flash-Next or Qwen/Qwen4-35B-A3B",
        }
    }
}

struct Config {
    rank: usize,
    scale: f32,
}
impl Config {
    #[cfg(test)]
    fn parse(c: &Json) -> Result<Self> {
        Self::parse_for(c, &Base::Qwen27B)
    }
    fn parse_for(c: &Json, model: &Base) -> Result<Self> {
        if c.get("peft_type").and_then(Json::as_str) != Some("LORA") {
            return Err(bad("adapter must use PEFT LORA"));
        }
        let base = c
            .get("base_model_name_or_path")
            .and_then(Json::as_str)
            .unwrap_or("")
            .replace('\\', "/");
        if !model.accepts(&base) {
            return Err(bad(format!("adapter must identify {} as its base", model.names())));
        }
        for key in [
            "use_dora",
            "use_qalora",
            "lora_bias",
            "fan_in_fan_out",
            "ensure_weight_tying",
        ] {
            if c.get(key)
                .is_some_and(|v| !matches!(v, Json::Null) && v.as_bool() != Some(false))
            {
                return Err(bad(format!("unsupported {key}")));
            }
        }
        for key in [
            "rank_pattern",
            "alpha_pattern",
            "modules_to_save",
            "layer_replication",
            "target_parameters",
            "trainable_token_indices",
            "alora_invocation_tokens",
            "use_bdlora",
            "arrow_config",
            "corda_config",
            "lora_ga_config",
            "monteclora_config",
            "velora_config",
            "megatron_config",
        ] {
            if c.get(key).is_some_and(|v| {
                !matches!(v, Json::Null)
                    && !v.as_array().is_some_and(|a| a.is_empty())
                    && !v.as_object().is_some_and(|o| o.is_empty())
            }) {
                return Err(bad(format!("unsupported nonempty {key}")));
            }
        }
        if c.get("bias")
            .and_then(Json::as_str)
            .is_some_and(|v| v != "none")
        {
            return Err(bad("trained base biases are unsupported"));
        }
        let rank = c.get("r").and_then(Json::as_f64).unwrap_or(0.0);
        let alpha = c
            .get("lora_alpha")
            .and_then(Json::as_f64)
            .unwrap_or(f64::NAN);
        if !rank.is_finite()
            || rank.fract() != 0.0
            || !(1.0..=1024.0).contains(&rank)
            || !alpha.is_finite()
            || alpha < 0.0
        {
            return Err(bad("invalid rank or alpha"));
        }
        let rs = match c.get("use_rslora") {
            None | Some(Json::Null) => false,
            Some(v) => v.as_bool().ok_or_else(|| bad("invalid use_rslora"))?,
        };
        let scale = (alpha / if rs { rank.sqrt() } else { rank }) as f32;
        if !scale.is_finite() {
            return Err(bad("scaling overflows FP32"));
        }
        Ok(Self {
            rank: rank as usize,
            scale,
        })
    }
}

/// One adapted matrix's A and B: tensors of a PEFT file, or a GGUF LoRA's, read already
/// (Hugging Face order, A `[rank, k]`, B `[n, rank]`, with their own scale).
enum Pair {
    Keys(String, String),
    Loaded { a: Vec<f32>, b: Vec<f32>, rank: usize, scale: f32 },
}

pub(crate) struct Adapter {
    index: Option<StIndex>,
    config: Config,
    pairs: BTreeMap<String, Pair>,
    /// The targets read so far (a layer loads on several threads).
    used: std::sync::Mutex<BTreeSet<String>>,
    pub fingerprint: u64,
}

/// Rows `offset..offset + rows` of a matrix, adapted as the Hugging Face matrix `name` (its
/// rows reordered by `output`, as the base weight's were).
pub(crate) struct Part<'a> {
    pub name: String,
    pub offset: usize,
    pub rows: usize,
    pub output: Option<&'a [u32]>,
}

/// Every adapter's LoRA for the parts of one `n x k` matrix, stacked into one low-rank
/// pair: A `[R, k]`, B `[n, R]` (scales applied), R the ranks' sum. None if none has any.
pub(crate) fn stacked(adapters: &[Adapter], parts: &[Part<'_>], k: usize, n: usize, input: Option<&[u32]>) -> Result<Option<(Vec<f32>, Vec<f32>, usize)>> {
    let mut pieces = Vec::new();
    for adapter in adapters {
        for part in parts {
            if let Some((a, b, rank)) = adapter.part(&part.name, k, part.rows, input, part.output)? {
                pieces.push((a, b, rank, part.offset));
            }
        }
    }
    if pieces.is_empty() {
        return Ok(None);
    }
    let total: usize = pieces.iter().map(|p| p.2).sum();
    let mut a_all = Vec::with_capacity(total * k);
    let mut b_all = vec![0f32; n * total];
    let mut col = 0;
    for (a, b, rank, offset) in pieces {
        a_all.extend_from_slice(&a);
        for row in 0..b.len() / rank {
            b_all[(offset + row) * total + col..(offset + row) * total + col + rank].copy_from_slice(&b[row * rank..(row + 1) * rank]);
        }
        col += rank;
    }
    Ok(Some((a_all, b_all, total)))
}

/// `base` plus the low-rank `b @ a` (from `stacked`), on `backend`: beside a packed projection on WebGPU, an update
/// a chain runs with it (`ggml_rs_wgpu`'s `LowRank`: the model's steps and prompts stay one submit each); else the
/// generic one, whose update the backend adds op by op.
pub(crate) fn adapted(base: Weight, a: Vec<f32>, b: Vec<f32>, rank: usize, backend: Arc<dyn Backend>) -> Weight {
    #[cfg(feature = "webgpu")]
    if let (Weight::Packed(packed), Some(gpu)) = (&base, backend.as_any().downcast_ref::<ggml_rs_wgpu::WgpuBackend>()) {
        // (an update whose values f16 cannot hold stays the generic one: f32 on the host's path)
        if let Ok(w) = gpu.low_rank(Arc::clone(packed), a.clone(), b.clone(), rank) {
            return Weight::Packed(w);
        }
    }
    let k = a.len() / rank;
    let n = b.len() / rank;
    let a = backend.to_device(Tensor::from_vec(a, vec![rank, k]));
    let b = backend.to_device(Tensor::from_vec(b, vec![n, rank]));
    Weight::Packed(Arc::new(LoraLinear { base, a, b, backend }))
}

impl Adapter {
    /// Scale its effect: 1 is as trained. The prompt cache keys on it too.
    pub fn with_strength(mut self, strength: f32) -> Self {
        if strength != 1.0 {
            self.config.scale *= strength;
            for pair in self.pairs.values_mut() {
                if let Pair::Loaded { scale, .. } = pair { *scale *= strength; }
            }
            self.fingerprint = crate::engines::disk::fnv(&strength.to_le_bytes(), self.fingerprint);
        }
        self
    }

    /// A PEFT adapter folder for the 27B.
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_for(path, &Base::Qwen27B)
    }

    /// An adapter for `model`: a PEFT folder (`adapter_config.json`), or for Flash-Next a
    /// llama.cpp GGUF LoRA (the file, or a folder holding just it).
    pub fn open_for(path: &Path, model: &Base) -> Result<Self> {
        if let Some(gguf) = gguf_lora(path) {
            return match model {
                Base::FlashNext(heads) => Self::open_gguf(&gguf, heads),
                Base::Qwen27B => Err(bad(format!("{}: GGUF LoRAs are read for Qwen3.8-Flash-Next only", gguf.display()))),
            };
        }
        let config_path = path.join("adapter_config.json");
        let config_bytes = std::fs::read(&config_path)
            .map_err(|error| bad(format!("reading {}: {error}", config_path.display())))?;
        let config = Config::parse_for(&Json::parse(&config_bytes)?, model)?;
        let weights = path.join("adapter_model.safetensors");
        let index = StIndex::open_file(&weights)
            .map_err(|error| bad(format!("opening {}: {error}", weights.display())))?;
        let mut pairs = BTreeMap::new();
        for key in index.names() {
            let name = key
                .strip_prefix("base_model.model.")
                .ok_or_else(|| bad(format!("unsupported tensor {key}")))?;
            let (name, side) = if let Some(n) = name.strip_suffix(".lora_A.weight") {
                (n, 0)
            } else if let Some(n) = name.strip_suffix(".lora_B.weight") {
                (n, 1)
            } else {
                return Err(bad(format!("unsupported tensor {key}")));
            };
            let pair = pairs
                .entry(name.to_string())
                .or_insert_with(|| (String::new(), String::new()));
            if side == 0 {
                pair.0 = key.into();
            } else {
                pair.1 = key.into();
            }
        }
        if pairs.is_empty() || pairs.values().any(|(a, b): &(String, String)| a.is_empty() || b.is_empty()) {
            return Err(bad(
                "adapter has no complete A/B pairs or contains an unpaired tensor",
            ));
        }
        // Hash actual contents: replacing a file in place must not resurrect
        // states from another adapter, even when path and byte count match.
        let mut fingerprint = crate::engines::disk::fnv(b"peft-orca-lora-v1", 0);
        fingerprint = crate::engines::disk::fnv(&config_bytes, fingerprint);
        let mut file = std::fs::File::open(weights)?;
        let mut buf = vec![0; 1024 * 1024];
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            for &b in &buf[..n] {
                fingerprint = (fingerprint ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
        }
        Ok(Self {
            index: Some(index),
            config,
            pairs: pairs.into_iter().map(|(name, (a, b))| (name, Pair::Keys(a, b))).collect(),
            used: Default::default(),
            fingerprint,
        })
    }

    /// A llama.cpp LoRA for Qwen3.8-Flash-Next, read into Hugging Face names and order.
    fn open_gguf(path: &Path, heads: &VHeads) -> Result<Self> {
        let g = gguf::GgufFile::open(path).map_err(|e| bad(format!("opening {}: {e}", path.display())))?;
        let text = |key: &str| g.get_str(key).ok().map(str::to_owned);
        if text("general.architecture").as_deref() != Some("qwen4exp") && is_gguf_lora(&g) {
            return Err(bad(format!("{}: a LoRA for {}, not Qwen3.8-Flash-Next (qwen4exp)", path.display(), text("general.architecture").unwrap_or_default())));
        }
        let pairs = gguf_pairs(path, &g, |stem, a, b, rank, k, n| hf_pairs(stem, a, b, rank, k, n, heads))?;
        let fingerprint = file_fingerprint(b"gguf-flash-next-lora-v1", path)?;
        Ok(Self { index: None, config: Config { rank: 0, scale: 1.0 }, pairs, used: Default::default(), fingerprint })
    }

    /// A llama.cpp LoRA (the `.gguf` file, or a folder holding just it) for a GGUF model of `arch`: its tensors are
    /// named and ordered as the model's are, so each is kept under its tensor's name (`blk.3.ssm_out`).
    pub fn open_for_gguf(path: &Path, arch: &str) -> Result<Self> {
        let Some(path) = gguf_lora(path) else {
            return Err(bad(format!("{}: a GGUF model takes a llama.cpp LoRA (a .gguf file); convert a PEFT folder with llama.cpp's convert_lora_to_gguf.py", path.display())));
        };
        let g = gguf::GgufFile::open(&path).map_err(|e| bad(format!("opening {}: {e}", path.display())))?;
        let of = g.get_str("general.architecture").unwrap_or_default();
        if of != arch && is_gguf_lora(&g) {
            return Err(bad(format!("{}: a LoRA for {of}, and the model is {arch}", path.display())));
        }
        let pairs = gguf_pairs(&path, &g, |stem, a, b, _, _, _| Ok(vec![(stem.to_string(), a.to_vec(), b.to_vec())]))?;
        let fingerprint = file_fingerprint(b"gguf-native-lora-v1", &path)?;
        Ok(Self { index: None, config: Config { rank: 0, scale: 1.0 }, pairs, used: Default::default(), fingerprint })
    }

    pub fn len(&self) -> usize {
        self.pairs.len()
    }
    pub fn finish(&self) -> Result<()> {
        let used = self.used.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(name) = self.pairs.keys().find(|n| !used.contains(*n)) {
            return Err(bad(format!("unconsumed/unsupported target {name}")));
        }
        Ok(())
    }
    /// The adapter's A and B for `name` (`n x k`), channel-mapped and scaled: A
    /// `[rank, k]`, B `[n, rank]`.
    fn part(
        &self,
        name: &str,
        k: usize,
        n: usize,
        input: Option<&[u32]>,
        output: Option<&[u32]>,
    ) -> Result<Option<(Vec<f32>, Vec<f32>, usize)>> {
        let Some(pair) = self.pairs.get(name) else {
            return Ok(None);
        };
        let (a, b, r, scale) = match pair {
            Pair::Keys(an, bn) => {
                let index = self.index.as_ref().expect("a PEFT adapter's file");
                let r = self.config.rank;
                for (key, shape) in [(an, [r, k]), (bn, [n, r])] {
                    let info = index.info(key)?;
                    if info.shape != shape || !matches!(info.dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16) {
                        return Err(bad(format!(
                            "{key}: expected floating tensor {shape:?}, got {:?}",
                            info.shape
                        )));
                    }
                }
                let a = index.read_f32(an)?;
                let b = index.read_f32(bn)?;
                if a.iter().chain(&b).any(|v| !v.is_finite()) {
                    return Err(bad("nonfinite adapter weights"));
                }
                (a, b, r, self.config.scale)
            }
            Pair::Loaded { a, b, rank, scale } => {
                if a.len() != rank * k || b.len() != n * rank {
                    return Err(bad(format!("{name}: expected {n} x {k}, got {} x {}", b.len() / rank, a.len() / rank)));
                }
                (a.clone(), b.clone(), *rank, *scale)
            }
        };
        let (a, b) = map_tensors(a, b, r, k, n, input, output, scale)?;
        self.used.lock().unwrap_or_else(|e| e.into_inner()).insert(name.into());
        Ok(Some((a, b, r)))
    }
    fn tensors(
        &self,
        name: &str,
        k: usize,
        n: usize,
        input: Option<&[u32]>,
        output: Option<&[u32]>,
    ) -> Result<Option<(Tensor, Tensor)>> {
        Ok(self.part(name, k, n, input, output)?.map(|(a, b, r)| (Tensor::from_vec(a, vec![r, k]), Tensor::from_vec(b, vec![n, r]))))
    }
    pub fn wrap(
        &self,
        name: &str,
        base: Weight,
        backend: Arc<dyn Backend>,
        input: Option<&[u32]>,
        output: Option<&[u32]>,
    ) -> Result<Weight> {
        let (n, k) = (base.shape()[0], base.shape()[1]);
        let Some((a, b, rank)) = self.part(name, k, n, input, output)? else {
            return Ok(base);
        };
        Ok(adapted(base, a, b, rank, backend))
    }
    pub fn merge_dense(
        &self,
        name: &str,
        mut base: Tensor,
        backend: &dyn Backend,
        output: Option<&[u32]>,
    ) -> Result<Tensor> {
        let (n, k) = (base.dim(0), base.dim(1));
        let Some((a, b)) = self.tensors(name, k, n, None, output)? else {
            return Ok(base);
        };
        let r = a.dim(0);
        let mut at = vec![0.0; k * r];
        for i in 0..k {
            for j in 0..r {
                at[i * r + j] = a.data()[j * k + i];
            }
        }
        let delta = backend.linear(
            &backend.to_device(b),
            &backend.to_device(Tensor::from_vec(at, vec![k, r])),
        );
        backend.add_inplace(&mut base, &delta);
        Ok(base)
    }
}

/// Whether the GGUF at `path` is a LoRA adapter, and so no model itself.
pub(crate) fn is_gguf_adapter(path: &Path) -> bool {
    gguf::GgufFile::open(path).is_ok_and(|g| is_gguf_lora(&g))
}

/// Whether a GGUF is a LoRA adapter.
fn is_gguf_lora(g: &gguf::GgufFile) -> bool {
    g.get_str("general.type").ok() == Some("adapter") && g.get_str("adapter.type").ok() == Some("lora")
}

/// A GGUF LoRA's pairs, each named and ordered by `named` (the tensor's stem, its A and B, rank, k and n).
fn gguf_pairs(path: &Path, g: &gguf::GgufFile, named: impl Fn(&str, &[f32], &[f32], usize, usize, usize) -> Result<Vec<(String, Vec<f32>, Vec<f32>)>>) -> Result<BTreeMap<String, Pair>> {
    if !is_gguf_lora(g) {
        return Err(bad(format!("{}: not a GGUF LoRA adapter", path.display())));
    }
    let alpha = g.get_f32("adapter.lora.alpha").unwrap_or(0.0);
    let read = |name: &str| -> Result<Tensor> {
        let info = g.tensor_by_name(name).ok_or_else(|| bad(format!("{name} is missing its pair")))?;
        let t = crate::llm::loader::load_tensor_f32(g, info).map_err(|e| bad(format!("{name}: {e}")))?;
        if t.data().iter().any(|v| !v.is_finite()) {
            return Err(bad("nonfinite adapter weights"));
        }
        Ok(t)
    };
    let mut pairs = BTreeMap::new();
    for info in g.tensors() {
        let Some(stem) = info.name.strip_suffix(".weight.lora_a") else {
            if info.name.ends_with(".weight.lora_b") { continue; }
            return Err(bad(format!("unsupported tensor {}", info.name)));
        };
        let a = read(&info.name)?;
        let b = read(&format!("{stem}.weight.lora_b"))?;
        if a.shape().len() < 2 || b.shape().len() < 2 {
            return Err(bad(format!("{stem}: A {:?} and B {:?} are not matrices", a.shape(), b.shape())));
        }
        // A is [.., rank, k] and B [.., n, rank]; llama.cpp scales by alpha / rank.
        let (rank, k) = (a.dim(a.shape().len() - 2), a.dim(a.shape().len() - 1));
        let n = b.dim(b.shape().len() - 2);
        if rank == 0 || k == 0 || n == 0 || b.dim(b.shape().len() - 1) != rank || a.numel() / (rank * k) != b.numel() / (n * rank) {
            return Err(bad(format!("{stem}: A {:?} and B {:?} do not pair", a.shape(), b.shape())));
        }
        let scale = if alpha != 0.0 { alpha / rank as f32 } else { 1.0 };
        for (name, a, b) in named(stem, a.data(), b.data(), rank, k, n)? {
            pairs.insert(name, Pair::Loaded { a, b, rank, scale });
        }
    }
    if pairs.is_empty() {
        return Err(bad(format!("{}: no LoRA tensors", path.display())));
    }
    Ok(pairs)
}

/// The contents of the file at `path`, hashed after `kind`: replacing an adapter in place must not bring back states
/// another one made.
fn file_fingerprint(kind: &[u8], path: &Path) -> Result<u64> {
    let mut fingerprint = crate::engines::disk::fnv(kind, 0);
    let mut file = std::fs::File::open(path)?;
    let mut buf = vec![0; 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            return Ok(fingerprint);
        }
        for &b in &buf[..n] {
            fingerprint = (fingerprint ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

/// A dense GGUF model's weight `w`, made of the file's tensors `names` one after the other down its rows
/// (`qwen35::Adapting`), with what `adapters` add to them: beside a packed weight on a GPU as an update its chain runs,
/// and into the small fused projection of two tensors (the delta net's beta and alpha), whose values are then f32.
pub(crate) fn adapt_gguf(adapters: &[Adapter], names: &[&str], w: Weight, backend: &Arc<dyn Backend>) -> Result<Weight> {
    let (n, k) = (w.shape()[0], w.shape()[1]);
    let rows = n / names.len().max(1);
    let parts: Vec<Part<'_>> = names.iter().enumerate().map(|(i, name)| Part { name: (*name).into(), offset: i * rows, rows, output: None }).collect();
    let Some((a, b, rank)) = stacked(adapters, &parts, k, n, None)? else { return Ok(w) };
    if names.len() > 1 {
        let mut values = vec![0f32; n * k];
        match &w {
            Weight::Quant(q) => ggml_quants::dequantize(q.dtype(), q.bytes(), &mut values).map_err(|e| bad(format!("{}: {e}", names.join(" and "))))?,
            Weight::Dense(t) => values.copy_from_slice(t.to_host().data()),
            _ => return Err(bad(format!("{}: a weight that takes no update", names.join(" and ")))),
        }
        for (row, out) in values.chunks_exact_mut(k).enumerate() {
            for (r, &scale) in b[row * rank..(row + 1) * rank].iter().enumerate() {
                out.iter_mut().zip(&a[r * k..(r + 1) * k]).for_each(|(v, a)| *v += scale * a);
            }
        }
        return Ok(Weight::Dense(Tensor::from_vec(values, vec![n, k])));
    }
    // (on a GPU the weight goes there first: an update beside it joins the chain's runs; one it has no room for is
    // the host's, and its update an operation of its own)
    #[cfg(feature = "webgpu")]
    if let (Weight::Quant(q), Some(gpu)) = (&w, backend.as_any().downcast_ref::<ggml_rs_wgpu::WgpuBackend>()) {
        if !backend.streams_weights() {
            if let Ok(packed) = gpu.quant_linear(q.clone()) {
                return Ok(adapted(Weight::Packed(packed), a, b, rank, Arc::clone(backend)));
            }
        }
    }
    Ok(adapted(w.to_device(backend.as_ref()), a, b, rank, Arc::clone(backend)))
}

/// A GGUF LoRA path: the `.gguf` file, or a folder with one and no PEFT config.
fn gguf_lora(path: &Path) -> Option<std::path::PathBuf> {
    if path.is_file() {
        return path.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf")).then(|| path.to_path_buf());
    }
    if !path.is_dir() || path.join("adapter_config.json").exists() {
        return None;
    }
    let files: Vec<_> = std::fs::read_dir(path).ok()?.filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf"))).collect();
    (files.len() == 1).then(|| files[0].clone())
}

/// A llama.cpp LoRA tensor pair (`stem`, e.g. `blk.3.ssm_out`) as Hugging Face pairs: its
/// name, and llama.cpp's value-head reorder undone (it stores Gated DeltaNet value heads
/// tiled, `[v0 of every key head, v1 of every key head, ..]`, where Hugging Face groups them by
/// key head). Stacked expert pairs split per expert, fused gate/up into both.
fn hf_pairs(stem: &str, a: &[f32], b: &[f32], rank: usize, k: usize, n: usize, heads: &VHeads) -> Result<Vec<(String, Vec<f32>, Vec<f32>)>> {
    let unsupported = || bad(format!("unsupported tensor {stem}"));
    if stem == "output" {
        return Ok(vec![("lm_head".into(), a.to_vec(), b.to_vec())]);
    }
    let rest = stem.strip_prefix("blk.").ok_or_else(unsupported)?;
    let (layer, what) = rest.split_once('.').ok_or_else(unsupported)?;
    let layer: usize = layer.parse().map_err(|_| unsupported())?;
    let p = format!("model.language_model.layers.{layer}");
    // Hugging Face order of llama.cpp's tiled value heads: its row (or column) blocks of
    // `width`, from Hugging Face head g = key head * per + j at llama.cpp head j * k_heads + key head.
    let per = heads.v_heads / heads.k_heads.max(1);
    let untile = |values: &[f32], width: usize, stride: usize, count: usize, at: usize| -> Vec<f32> {
        // `count` lines of `stride` values; the heads are the `v_heads * width` positions from `at`.
        let mut out = values.to_vec();
        for line in 0..count {
            for g in 0..heads.v_heads {
                let t = (g % per) * heads.k_heads + g / per;
                for d in 0..width {
                    out[line * stride + at + g * width + d] = values[line * stride + at + t * width + d];
                }
            }
        }
        out
    };
    // Rows of B (one line of `rank` per row: rows are lines) from row `at`, heads `width` rows each.
    let rows = |b: &[f32], width: usize, at: usize| -> Vec<f32> {
        let mut out = b.to_vec();
        for g in 0..heads.v_heads {
            let t = (g % per) * heads.k_heads + g / per;
            for d in 0..width {
                let (dst, src) = ((at + g * width + d) * rank, (at + t * width + d) * rank);
                out[dst..dst + rank].copy_from_slice(&b[src..src + rank]);
            }
        }
        out
    };
    let one = |name: &str, a: Vec<f32>, b: Vec<f32>| Ok(vec![(format!("{p}.{name}"), a, b)]);
    match what {
        "attn_q" => one("self_attn.q_proj", a.to_vec(), b.to_vec()),
        "attn_k" => one("self_attn.k_proj", a.to_vec(), b.to_vec()),
        "attn_v" => one("self_attn.v_proj", a.to_vec(), b.to_vec()),
        "attn_output" => one("self_attn.o_proj", a.to_vec(), b.to_vec()),
        "indexer.q_proj" => one("self_attn.indexer.index_q_proj", a.to_vec(), b.to_vec()),
        "indexer.k_proj" => one("self_attn.indexer.index_k_proj", a.to_vec(), b.to_vec()),
        // Q and K rows first, then the value heads.
        "attn_qkv" => one("linear_attn.in_proj_qkv", a.to_vec(), rows(b, heads.v_dim, 2 * heads.k_heads * heads.k_dim)),
        "attn_gate" => one("linear_attn.in_proj_z", a.to_vec(), rows(b, heads.v_dim, 0)),
        "ssm_beta" => one("linear_attn.in_proj_b", a.to_vec(), rows(b, 1, 0)),
        "ssm_alpha" => one("linear_attn.in_proj_a", a.to_vec(), rows(b, 1, 0)),
        // The output projection reads the value heads: A's columns.
        "ssm_out" => one("linear_attn.out_proj", untile(a, heads.v_dim, k, rank, 0), b.to_vec()),
        "ffn_gate_inp" => one("mlp.gate", a.to_vec(), b.to_vec()),
        "ffn_gate_inp_shexp" => one("mlp.shared_expert_gate", a.to_vec(), b.to_vec()),
        "ffn_gate_shexp" => one("mlp.shared_expert.gate_proj", a.to_vec(), b.to_vec()),
        "ffn_up_shexp" => one("mlp.shared_expert.up_proj", a.to_vec(), b.to_vec()),
        "ffn_down_shexp" => one("mlp.shared_expert.down_proj", a.to_vec(), b.to_vec()),
        "ple_key" => one("ple.key_proj", a.to_vec(), b.to_vec()),
        "ple_value" => one("ple.value_proj", a.to_vec(), b.to_vec()),
        "ffn_gate_exps" | "ffn_up_exps" | "ffn_down_exps" | "ffn_gate_up_exps" => {
            let experts = a.len() / (rank * k);
            let mut out = Vec::new();
            for e in 0..experts {
                let ae = a[e * rank * k..(e + 1) * rank * k].to_vec();
                let be = &b[e * n * rank..(e + 1) * n * rank];
                let name = |m: &str| format!("{p}.mlp.experts.{e}.{m}");
                match what {
                    "ffn_gate_exps" => out.push((name("gate_proj"), ae, be.to_vec())),
                    "ffn_up_exps" => out.push((name("up_proj"), ae, be.to_vec())),
                    "ffn_down_exps" => out.push((name("down_proj"), ae, be.to_vec())),
                    _ => {
                        // Gate rows, then up rows.
                        let half = n / 2 * rank;
                        out.push((name("gate_proj"), ae.clone(), be[..half].to_vec()));
                        out.push((name("up_proj"), ae, be[half..].to_vec()));
                    }
                }
            }
            Ok(out)
        }
        _ => Err(unsupported()),
    }
}

fn map_tensors(
    a: Vec<f32>,
    b: Vec<f32>,
    r: usize,
    k: usize,
    n: usize,
    input: Option<&[u32]>,
    output: Option<&[u32]>,
    scale: f32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    for (map, len) in [(input, k), (output, n)] {
        if let Some(map) = map {
            let mut seen = vec![false; len];
            if map.len() != len
                || map
                    .iter()
                    .any(|&i| i as usize >= len || std::mem::replace(&mut seen[i as usize], true))
            {
                return Err(bad("invalid channel permutation"));
            }
        }
    }
    // EXL3 input map: original HF channel -> runtime channel. Its output map
    // is the opposite direction. Apply both to the unquantized LoRA branch.
    let mut mapped_a = vec![0.0; a.len()];
    for row in 0..r {
        for col in 0..k {
            let dst = input.map_or(col, |m| m[col] as usize);
            mapped_a[row * k + dst] = a[row * k + col];
        }
    }
    let mut mapped_b = vec![0.0; b.len()];
    for row in 0..n {
        let src = output.map_or(row, |m| m[row] as usize);
        for col in 0..r {
            mapped_b[row * r + col] = b[src * r + col] * scale;
        }
    }
    if mapped_b.iter().any(|v| !v.is_finite()) {
        return Err(bad("scaled adapter overflows FP32"));
    }
    Ok((mapped_a, mapped_b))
}

struct LoraLinear {
    base: Weight,
    a: Tensor,
    b: Tensor,
    backend: Arc<dyn Backend>,
}
impl std::fmt::Debug for LoraLinear {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoraLinear")
            .field("shape", &self.base.shape())
            .field("rank", &self.a.dim(0))
            .finish()
    }
}
impl PackedLinear for LoraLinear {
    fn shape(&self) -> &[usize] {
        self.base.shape()
    }
    fn nbytes(&self) -> usize {
        (match &self.base {
            Weight::Packed(w) => w.nbytes(),
            Weight::Quant(w) => w.nbytes(),
            Weight::Dense(t) => t.numel() * 4,
            Weight::TiedEmbed(t) => t.numel() * 4,
        }) + (self.a.numel() + self.b.numel()) * 4
    }
    fn linear(&self, x: &Tensor) -> Tensor {
        let mut y = self.base.linear(self.backend.as_ref(), x);
        self.backend.add_lora(&mut y, x, &self.a, &self.b);
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ggml_rs::CpuBackend;
    use std::sync::atomic::{AtomicU64, Ordering};
    const NAME: &str = "model.language_model.layers.0.mlp.gate_proj";
    const CONFIG: &str = r#"{"peft_type":"LORA","base_model_name_or_path":"Qwen/Qwen3.8-27B","r":2,"lora_alpha":8,"use_rslora":false}"#;
    struct Temp(std::path::PathBuf);
    impl Temp {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let p = std::env::temp_dir().join(format!(
                "oaiy-lora-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn fixture(dir: &Path, bf16: bool) -> (Vec<f32>, Vec<f32>) {
        let a: Vec<_> = (0..6).map(|i| (i as f32 - 3.0) * 0.125).collect();
        let b: Vec<_> = (0..8).map(|i| (i as f32 - 4.0) * 0.25).collect();
        let mut bytes = vec![];
        let mut fields = vec![];
        for (suffix, shape, values) in [("lora_A", [2, 3], &a), ("lora_B", [4, 2], &b)] {
            let start = bytes.len();
            for v in values {
                if bf16 {
                    bytes.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes())
                } else {
                    bytes.extend_from_slice(&v.to_le_bytes())
                }
            }
            fields.push(format!("\"base_model.model.{NAME}.{suffix}.weight\":{{\"dtype\":\"{}\",\"shape\":[{},{}],\"data_offsets\":[{start},{}]}}",if bf16 {"BF16"} else {"F32"},shape[0],shape[1],bytes.len()));
        }
        let header = format!("{{{}}}", fields.join(","));
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&bytes);
        std::fs::write(dir.join("adapter_config.json"), CONFIG).unwrap();
        std::fs::write(dir.join("adapter_model.safetensors"), file).unwrap();
        (a, b)
    }
    /// A tiny dense Qwen3.5 GGUF (three delta-net layers and a full-attention one), and a llama.cpp LoRA of every
    /// projection of its layers, rank 3: the model's projections Q8_0 (`added` none), or their values with the
    /// adapter's sum added to them, f32. The names, as the GGUFs of the 9B and its adapters have them.
    fn tiny_qwen35(dir: &Path, name: &str, added: Option<f32>) -> std::path::PathBuf {
        use crate::engines::minicpm5::tests::{det_weights, quantize_q8_0, MiniGguf};
        let (vocab, d, ff, n_h, n_kv, hd, nk, nv, dk) = (24usize, 64usize, 96usize, 4usize, 2usize, 16usize, 2usize, 4usize, 16usize);
        let mut g = MiniGguf::new();
        g.str("general.architecture", "qwen35");
        for (k, v) in [
            ("block_count", 4),
            ("context_length", 64),
            ("embedding_length", d),
            ("feed_forward_length", ff),
            ("attention.head_count", n_h),
            ("attention.head_count_kv", n_kv),
            ("attention.key_length", hd),
            ("attention.value_length", hd),
            ("rope.dimension_count", hd / 4 * 4),
            ("full_attention_interval", 4),
            ("ssm.conv_kernel", 4),
            ("ssm.state_size", dk),
            ("ssm.group_count", nk),
            ("ssm.time_step_rank", nv),
            ("ssm.inner_size", nv * dk),
        ] {
            g.u32(&format!("qwen35.{k}"), v as u32);
        }
        g.f32("qwen35.rope.freq_base", 1e7);
        g.f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6);
        g.str("tokenizer.ggml.model", "gpt2");
        g.str("tokenizer.ggml.pre", "qwen35");
        g.str_arr("tokenizer.ggml.tokens", (0..vocab).map(|i| format!("t{i}")).collect());
        g.i32_arr("tokenizer.ggml.token_type", vec![1; vocab]);
        g.u32("tokenizer.ggml.eos_token_id", 1);
        let near_one = |seed: u64, n: usize| det_weights(seed, n, 0.1).into_iter().map(|v| 1.0 + v).collect::<Vec<_>>();
        g.q8_0_tensor("token_embd.weight", vec![d as u64, vocab as u64], det_weights(1, vocab * d, 0.3));
        g.q8_0_tensor("output.weight", vec![d as u64, vocab as u64], det_weights(2, vocab * d, 0.3));
        g.f32_tensor("output_norm.weight", vec![d as u64], near_one(3, d));
        let mut lora = MiniGguf::new();
        lora.str("general.architecture", "qwen35");
        lora.str("general.type", "adapter");
        lora.str("adapter.type", "lora");
        lora.f32("adapter.lora.alpha", 6.0);
        let rank = 3usize;
        let mut seed = 100u64;
        for i in 0..4 {
            let attention = i == 3;
            for norm in ["attn_norm", "post_attention_norm"] {
                seed += 1;
                g.f32_tensor(&format!("blk.{i}.{norm}.weight"), vec![d as u64], near_one(seed, d));
            }
            let ch = 2 * nk * dk + nv * dk;
            let mut projections = vec![("ffn_gate", d, ff), ("ffn_up", d, ff), ("ffn_down", ff, d)];
            if attention {
                projections.extend([("attn_q", d, 2 * n_h * hd), ("attn_k", d, n_kv * hd), ("attn_v", d, n_kv * hd), ("attn_output", n_h * hd, d)]);
                g.f32_tensor(&format!("blk.{i}.attn_q_norm.weight"), vec![hd as u64], near_one(seed + 1000, hd));
                g.f32_tensor(&format!("blk.{i}.attn_k_norm.weight"), vec![hd as u64], near_one(seed + 2000, hd));
            } else {
                projections.extend([("attn_qkv", d, ch), ("attn_gate", d, nv * dk), ("ssm_alpha", d, nv), ("ssm_beta", d, nv), ("ssm_out", nv * dk, d)]);
                g.f32_tensor(&format!("blk.{i}.ssm_conv1d.weight"), vec![4, ch as u64], det_weights(seed + 3000, 4 * ch, 0.5));
                g.f32_tensor(&format!("blk.{i}.ssm_a"), vec![nv as u64], det_weights(seed + 4000, nv, 1.0));
                g.f32_tensor(&format!("blk.{i}.ssm_dt.bias"), vec![nv as u64], det_weights(seed + 5000, nv, 1.0));
                g.f32_tensor(&format!("blk.{i}.ssm_norm.weight"), vec![dk as u64], near_one(seed + 6000, dk));
            }
            for (what, k, n) in projections {
                seed += 1;
                let values = det_weights(seed, n * k, 0.25);
                let (a, b) = (det_weights(seed + 7000, rank * k, 0.2), det_weights(seed + 8000, n * rank, 0.2));
                let (name, shape) = (format!("blk.{i}.{what}.weight"), vec![k as u64, n as u64]);
                match added {
                    None => g.q8_0_tensor(&name, shape, values),
                    Some(strength) => {
                        // (the base as Q8_0 holds it, so the sum is all that differs)
                        let mut merged = vec![0f32; n * k];
                        ggml_quants::dequantize(ggml_quants::GgmlType::Q8_0, &quantize_q8_0(&values), &mut merged).unwrap();
                        for (at, v) in merged.iter_mut().enumerate() {
                            let (row, col) = (at / k, at % k);
                            *v += strength * (6.0 / rank as f32) * (0..rank).map(|r| b[row * rank + r] * a[r * k + col]).sum::<f32>();
                        }
                        g.f32_tensor(&name, shape, merged);
                    }
                }
                lora.f32_tensor(&format!("blk.{i}.{what}.weight.lora_a"), vec![k as u64, rank as u64], a);
                lora.f32_tensor(&format!("blk.{i}.{what}.weight.lora_b"), vec![rank as u64, n as u64], b);
            }
        }
        let path = dir.join(name);
        g.write_to(&path);
        lora.write_to(&dir.join("adapter.gguf"));
        path
    }

    /// The last logits of a five-token prompt, then of two tokens one at a time.
    fn logits(m: &crate::llm::Qwen35Model, backend: &Arc<dyn Backend>) -> Vec<Vec<f32>> {
        let mut kv = crate::llm::KvCache::new(backend.as_ref(), 4, 32, 2, 16);
        [&[2u32, 7, 11, 5, 19][..], &[3], &[8]].iter().map(|t| {
            let out = m.forward(t, &mut kv).unwrap().to_host();
            out.data()[out.numel() - 24..].to_vec()
        }).collect()
    }

    /// A llama.cpp LoRA beside a dense Qwen3.5 GGUF's quantized projections is the model with the adapter's sum in its
    /// weights, at its strength; and without it the model answers differently. On the host, and on a GPU where there is
    /// one (its chain's runs).
    #[test]
    fn a_gguf_lora_beside_a_dense_qwen35_is_the_model_with_its_sum_in_the_weights() {
        let dir = Temp::new();
        let base = gguf::GgufFile::open(&tiny_qwen35(&dir.0, "base.gguf", None)).unwrap();
        let cpu: Arc<dyn Backend> = Arc::new(CpuBackend::new());
        let apart = |x: &[Vec<f32>], y: &[Vec<f32>]| x.iter().flatten().zip(y.iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let plain = logits(&crate::llm::Qwen35Model::from_gguf(&base, Arc::clone(&cpu)).unwrap(), &cpu);
        let size = plain.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
        let mut backends = vec![("the host", Arc::clone(&cpu))];
        #[cfg(feature = "webgpu")]
        if let Ok(b) = ggml_rs_wgpu::WgpuBackend::new(Some(1 << 30)) {
            backends.push(("a GPU", Arc::new(b)));
        }
        for strength in [1.0f32, 0.5] {
            let merged = gguf::GgufFile::open(&tiny_qwen35(&dir.0, "merged.gguf", Some(strength))).unwrap();
            let want = logits(&crate::llm::Qwen35Model::from_gguf(&merged, Arc::clone(&cpu)).unwrap(), &cpu);
            assert!(apart(&plain, &want) > size * 0.2, "the adapter changes the answer: {} of {size}", apart(&plain, &want));
            for (what, backend) in &backends {
                let adapters = [Adapter::open_for_gguf(&dir.0.join("adapter.gguf"), "qwen35").unwrap().with_strength(strength)];
                let adapting = |names: &[&str], w: Weight| adapt_gguf(&adapters, names, w, backend).map_err(|e| crate::llm::LlamaError::Config(e.to_string()));
                let m = crate::llm::Qwen35Model::from_gguf_adapted(&base, Arc::clone(backend), None, Some(&adapting)).unwrap();
                adapters[0].finish().unwrap();
                // (the delta nets' eight projections three times, the attention layer's seven)
                assert_eq!(adapters[0].len(), 31);
                let got = logits(&m, backend);
                // (a GPU's kernels round a Q8_0 matrix's inputs to int8, which alone puts this model of noise 3% off the
                // host's without an adapter; with OAIY_NO_Q8=1 they do not, and what is left, 5e-4, is the adapter's
                // two matrices held as f16)
                let most = size * if *what != "a GPU" { 1e-4 } else if std::env::var_os("OAIY_NO_Q8").is_some() { 1e-3 } else { 0.12 };
                assert!(apart(&got, &want) < most, "{what}, strength {strength}: {} of {size} apart", apart(&got, &want));
                if *what == "a GPU" {
                    assert!(m.chain.runs.load(std::sync::atomic::Ordering::Relaxed) > 0, "the model with an adapter runs in chains");
                }
            }
        }
    }

    /// An adapter for another family, one that is no adapter, one naming a projection the model has not, and a PEFT
    /// folder for a GGUF are each refused by what is wrong with them.
    #[test]
    fn a_gguf_lora_that_does_not_fit_its_model_is_refused() {
        use crate::engines::minicpm5::tests::MiniGguf;
        let dir = Temp::new();
        let base = tiny_qwen35(&dir.0, "base.gguf", None);
        let refused = |path: &Path, arch: &str| Adapter::open_for_gguf(path, arch).err().unwrap().to_string();
        assert!(refused(&dir.0.join("adapter.gguf"), "qwen3").contains("a LoRA for qwen35, and the model is qwen3"));
        assert!(refused(&base, "qwen35").contains("not a GGUF LoRA adapter"));
        assert!(refused(&dir.0, "qwen35").contains("convert_lora_to_gguf.py"), "a folder of two GGUFs is no adapter");
        let mut odd = MiniGguf::new();
        odd.str("general.architecture", "qwen35");
        odd.str("general.type", "adapter");
        odd.str("adapter.type", "lora");
        odd.f32_tensor("output.weight.lora_a", vec![64, 2], vec![0.1; 128]);
        odd.f32_tensor("output.weight.lora_b", vec![2, 24], vec![0.1; 48]);
        let path = dir.0.join("head.gguf");
        odd.write_to(&path);
        let adapters = [Adapter::open_for_gguf(&path, "qwen35").unwrap()];
        let cpu: Arc<dyn Backend> = Arc::new(CpuBackend::new());
        let adapting = |names: &[&str], w: Weight| adapt_gguf(&adapters, names, w, &cpu).map_err(|e| crate::llm::LlamaError::Config(e.to_string()));
        crate::llm::Qwen35Model::from_gguf_adapted(&gguf::GgufFile::open(&base).unwrap(), Arc::clone(&cpu), None, Some(&adapting)).unwrap();
        assert!(adapters[0].finish().unwrap_err().to_string().contains("output"));
    }

    #[test]
    fn missing_adapter_files_report_the_exact_path() {
        let dir = Temp::new();
        let error = Adapter::open(&dir.0).err().unwrap().to_string();
        assert!(error.contains(&dir.0.join("adapter_config.json").display().to_string()));
        std::fs::write(dir.0.join("adapter_config.json"), CONFIG).unwrap();
        let error = Adapter::open(&dir.0).err().unwrap().to_string();
        assert!(error.contains(&dir.0.join("adapter_model.safetensors").display().to_string()));
    }

    #[test]
    fn a_strength_scales_the_adapter_and_keys_the_prompt_cache() {
        let dir = Temp::new();
        fixture(&dir.0, false);
        let plain = Adapter::open(&dir.0).unwrap();
        let (scale, fingerprint) = (plain.config.scale, plain.fingerprint);
        let same = Adapter::open(&dir.0).unwrap().with_strength(1.0);
        assert_eq!((same.config.scale, same.fingerprint), (scale, fingerprint));
        let half = Adapter::open(&dir.0).unwrap().with_strength(0.5);
        assert_eq!(half.config.scale, scale * 0.5);
        assert_ne!(half.fingerprint, fingerprint);
    }

    #[test]
    fn scaling_and_unsupported_variants() {
        let c = Json::parse(CONFIG.as_bytes()).unwrap();
        assert_eq!(Config::parse(&c).unwrap().scale, 4.0);
        let c = Json::parse(CONFIG.replace("false", "true").as_bytes()).unwrap();
        assert!((Config::parse(&c).unwrap().scale - 8.0 / 2f32.sqrt()).abs() < 1e-6);
        for extra in [
            r#""use_dora":true"#,
            r#""fan_in_fan_out":true"#,
            r#""bias":"all""#,
            r#""modules_to_save":["lm_head"]"#,
            r#""rank_pattern":{"q_proj":4}"#,
        ] {
            let c = format!("{},{} }}", CONFIG.trim_end_matches('}'), extra);
            assert!(
                Config::parse(&Json::parse(c.as_bytes()).unwrap()).is_err(),
                "{extra}"
            );
        }
        for config in [
            CONFIG.replace("Qwen3.8-27B", "Qwen3.5-27B"),
            CONFIG.replace("\"r\":2", "\"r\":0"),
            CONFIG.replace("\"r\":2", "\"r\":1.5"),
        ] {
            assert!(Config::parse(&Json::parse(config.as_bytes()).unwrap()).is_err());
        }
    }
    fn compare(backend: Arc<dyn Backend>) {
        for bf16 in [false, true] {
            let dir = Temp::new();
            let (a, b) = fixture(&dir.0, bf16);
            let adapter = Adapter::open(&dir.0).unwrap();
            assert!(adapter.finish().is_err());
            let im = [2, 0, 1];
            let om = [1, 3, 0, 2];
            let weights: Vec<_> = (0..12).map(|i| i as f32 * 0.125).collect();
            let base =
                Weight::Dense(backend.to_device(Tensor::from_vec(weights.clone(), vec![4, 3])));
            let wrapped = adapter
                .wrap(NAME, base, backend.clone(), Some(&im), Some(&om))
                .unwrap();
            adapter.finish().unwrap();
            for seq in [1, 4] {
                let x: Vec<_> = (0..seq * 3).map(|i| (i as f32 - 2.0) * 0.25).collect();
                let got = wrapped
                    .linear(
                        backend.as_ref(),
                        &backend.to_device(Tensor::from_vec(x.clone(), vec![seq, 3])),
                    )
                    .to_host();
                for t in 0..seq {
                    for row in 0..4 {
                        let mut want = 0.0;
                        for col in 0..3 {
                            want += x[t * 3 + col] * weights[row * 3 + col];
                        }
                        // Independent HF-coordinate equation, with a deliberately
                        // non-self-inverse permutation to catch direction errors.
                        for j in 0..2 {
                            for col in 0..3 {
                                want += 4.0
                                    * b[om[row] as usize * 2 + j]
                                    * a[j * 3 + col]
                                    * x[t * 3 + im[col] as usize];
                            }
                        }
                        assert!((got.data()[t * 4 + row] - want).abs() < 1e-5);
                    }
                }
            }
            let base = backend.to_device(Tensor::from_vec(weights.clone(), vec![4, 3]));
            let merged = adapter
                .merge_dense(NAME, base, backend.as_ref(), Some(&om))
                .unwrap()
                .to_host();
            for row in 0..4 {
                for col in 0..3 {
                    let want = weights[row * 3 + col]
                        + (0..2)
                            .map(|j| 4.0 * b[om[row] as usize * 2 + j] * a[j * 3 + col])
                            .sum::<f32>();
                    assert!((merged.data()[row * 3 + col] - want).abs() < 1e-5);
                }
            }
        }
    }
    /// llama.cpp's `_reorder_v_heads`: blocks of `width` along the lines' `at..` span, from
    /// Hugging Face (grouped by key head) to tiled order.
    fn tile(values: &[f32], lines: usize, stride: usize, at: usize, h: &VHeads, width: usize) -> Vec<f32> {
        let per = h.v_heads / h.k_heads;
        let mut out = values.to_vec();
        for line in 0..lines {
            for k in 0..h.k_heads {
                for j in 0..per {
                    for d in 0..width {
                        out[line * stride + at + ((j * h.k_heads + k) * width) + d] = values[line * stride + at + ((k * per + j) * width) + d];
                    }
                }
            }
        }
        out
    }

    #[test]
    fn gguf_value_heads_come_back_to_hugging_face_order() {
        let h = VHeads { k_heads: 2, v_heads: 6, k_dim: 2, v_dim: 3 };
        let rank = 2;
        let v = h.v_heads * h.v_dim;
        let values = |n: usize| (0..n).map(|i| i as f32).collect::<Vec<f32>>();
        // out_proj: A's columns are the value heads.
        let (a, b) = (values(rank * v), values(4 * rank));
        let got = hf_pairs("blk.5.ssm_out", &tile(&a, rank, v, 0, &h, h.v_dim), &b, rank, v, 4, &h).unwrap();
        assert_eq!(got[0].0, "model.language_model.layers.5.linear_attn.out_proj");
        assert_eq!((&got[0].1, &got[0].2), (&a, &b));
        // in_proj_qkv: B's rows past Q and K are the value heads.
        let n = 2 * h.k_heads * h.k_dim + v;
        let (a, b) = (values(rank * 4), values(n * rank));
        // Each row is a line of `rank`: tile rows, i.e. lines of one, `rank` apart.
        let tiled: Vec<f32> = {
            let mut t = b.clone();
            let at = 2 * h.k_heads * h.k_dim;
            let per = h.v_heads / h.k_heads;
            for k in 0..h.k_heads { for j in 0..per { for d in 0..h.v_dim {
                let (dst, src) = ((at + (j * h.k_heads + k) * h.v_dim + d) * rank, (at + (k * per + j) * h.v_dim + d) * rank);
                t[dst..dst + rank].copy_from_slice(&b[src..src + rank]);
            } } }
            t
        };
        let got = hf_pairs("blk.0.attn_qkv", &a, &tiled, rank, 4, n, &h).unwrap();
        assert_eq!(got[0].0, "model.language_model.layers.0.linear_attn.in_proj_qkv");
        assert_eq!(got[0].2, b);
        // Stacked experts split per expert; fused gate/up into both.
        let (a, b) = (values(3 * rank * 4), values(3 * 6 * rank));
        let got = hf_pairs("blk.2.ffn_gate_up_exps", &a, &b, rank, 4, 6, &h).unwrap();
        assert_eq!(got.len(), 6);
        assert_eq!(got[2].0, "model.language_model.layers.2.mlp.experts.1.gate_proj");
        assert_eq!(got[3].2, b[6 * rank + 3 * rank..2 * 6 * rank].to_vec());
        assert!(hf_pairs("blk.0.hc_attn_down", &a, &b, rank, 4, 6, &h).is_err());
    }

    #[test]
    fn parts_stack_into_one_pair() {
        let dir = Temp::new();
        let (a, b) = fixture(&dir.0, false);
        let adapter = Adapter::open(&dir.0).unwrap();
        // The fixture's 4 x 3 matrix as rows 2..6 of a 7-row one.
        let parts = [Part { name: NAME.into(), offset: 2, rows: 4, output: None }];
        let (sa, sb, rank) = stacked(std::slice::from_ref(&adapter), &parts, 3, 7, None).unwrap().unwrap();
        assert_eq!((rank, sa), (2, a));
        for row in 0..7 {
            for j in 0..2 {
                let want = if (2..6).contains(&row) { 4.0 * b[(row - 2) * 2 + j] } else { 0.0 };
                assert_eq!(sb[row * 2 + j], want);
            }
        }
        adapter.finish().unwrap();
    }

    #[test]
    fn adapter_math_and_channel_maps_match_dense_equation() {
        compare(Arc::new(CpuBackend::new()));
    }
    #[test]
    fn shape_errors_and_cache_identity_are_explicit() {
        let dir = Temp::new();
        fixture(&dir.0, false);
        let adapter = Adapter::open(&dir.0).unwrap();
        let base = Weight::Dense(Tensor::zeros(vec![4, 4]));
        assert!(adapter
            .wrap(NAME, base, Arc::new(CpuBackend::new()), None, None)
            .is_err());
        let before = adapter.fingerprint;
        std::fs::write(
            dir.0.join("adapter_config.json"),
            CONFIG.replace("alpha\":8", "alpha\":4"),
        )
        .unwrap();
        let changed = Adapter::open(&dir.0).unwrap();
        assert_ne!(before, changed.fingerprint);
        let p = dir.0.join("adapter_model.safetensors");
        let mut bytes = std::fs::read(&p).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        std::fs::write(p, bytes).unwrap();
        assert_ne!(
            changed.fingerprint,
            Adapter::open(&dir.0).unwrap().fingerprint
        );
        assert!(map_tensors(
            vec![0.0; 6],
            vec![0.0; 8],
            2,
            3,
            4,
            Some(&[0, 0, 1]),
            None,
            1.0
        )
        .is_err());
    }
}
