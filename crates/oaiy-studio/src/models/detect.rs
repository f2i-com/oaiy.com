//! Work out what a model file or folder is, from its own headers.
//!
//! Nothing is loaded: a GGUF's metadata key/values and first tensor names, a
//! safetensors JSON header (with its `__metadata__`), or a folder's layout
//! (`model_index.json`, `config.json`, shard indexes) decide it. The result
//! names the role (an LLM, an image model, a video model, or a component one of
//! those needs) and a ready configuration entry, so the UI can add a picked file
//! to the right section -- and therefore the right endpoint -- in one step.

use super::neutrino;
use crate::util::str_or;
use oaiy_engine::json::Json;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

/// Largest safetensors header read (real ones are a few MB).
const MAX_HEADER: u64 = 128 << 20;

/// NAF's release weights and Real-ESRGAN x4plus's, the PyTorch files OAIY reads
/// (with its own reader, which never runs code from the file).
pub(crate) const NAF_FILE: &str = "naf_release.pth";
pub(crate) const ESRGAN_FILE: &str = "realesrgan_x4plus.pth";

/// YuNet's face detector as OpenCV Zoo publishes it: the age check's (with MiVOLO v2), read from the file as it is.
pub(crate) const YUNET_FILE: &str = "face_detection_yunet_2023mar.onnx";

/// Is this one of the PyTorch files OAIY reads (by name, any case)?
pub(crate) fn readable_pth(name: &str) -> bool {
    name.eq_ignore_ascii_case(NAF_FILE) || name.eq_ignore_ascii_case(ESRGAN_FILE)
}

#[derive(Clone, Debug, PartialEq)]
pub enum Role {
    /// A language model served by the LLM supervisor (including Fermion).
    Llm,
    /// A text-to-image model; `architecture` is qwen-image or sdxl.
    Image { architecture: &'static str },
    /// A text/image-to-video model of an LTX or MiniMax-H3 family.
    Video { family: &'static str },
    /// A part another model needs: `vision_projector`, `adapter`, `text_encoder`,
    /// `video_text_encoder`, `vae`, `tokenizer`, `clip_tokenizer`, `image_base`;
    /// or a model of a section of its own (`sound_model`, `music_model`,
    /// `model3d`) and its parts (`model3d_dino`, `model3d_naf`, and the optional
    /// `model3d_matte` and `model3d_upscaler`).
    Component { kind: &'static str },
}

#[derive(Clone, Debug)]
pub struct Detected {
    pub role: Role,
    pub format: &'static str,
    /// A human summary ("Qwen3.5 GGUF (qwen35)").
    pub summary: String,
    /// Configuration fields the file fills (path keys and defaults).
    pub fields: Vec<(String, Json)>,
    /// Fields the entry still needs before it can run.
    pub missing: Vec<String>,
    /// A GGUF language model's `general.architecture` ("qwen35", "llama"): which the
    /// engine loads and which reads tool calls is the engine's to say, so a caller can
    /// tell a file it cannot run before it is added.
    pub architecture: Option<String>,
    /// A GGUF language model's tensor types ("Q4_K", "Q6_K", "F32"), every tensor's,
    /// for the same: the engine decodes some quantizations and not others.
    pub tensor_types: Vec<String>,
    /// A GGUF language model's experts per MoE layer (`{arch}.expert_count`), when it has them.
    pub experts: Option<i64>,
}

impl Detected {
    pub fn kind(&self) -> &'static str {
        match self.role {
            Role::Llm => "llm",
            Role::Image { .. } => "image",
            Role::Video { .. } => "video",
            Role::Component { kind } => kind,
        }
    }

    pub fn to_json(&self) -> Json {
        Json::obj([
            ("kind", Json::str(self.kind())),
            ("section", Json::str(match self.role {
                Role::Llm => "llm",
                Role::Image { .. } => "image",
                Role::Video { .. } => "video",
                Role::Component { .. } => "component",
            })),
            ("format", Json::str(self.format)),
            ("summary", Json::str(&self.summary)),
            ("fields", Json::Obj(self.fields.clone())),
            ("missing", Json::Arr(self.missing.iter().map(Json::str).collect())),
            ("architecture", self.architecture.as_deref().map_or(Json::Null, Json::str)),
            ("tensorTypes", Json::Arr(self.tensor_types.iter().map(Json::str).collect())),
            ("experts", self.experts.map_or(Json::Null, Json::Int)),
        ])
    }
}

fn detected(role: Role, format: &'static str, summary: String, fields: Vec<(&str, Json)>) -> Detected {
    Detected { role, format, summary, fields: fields.into_iter().map(|(k, v)| (k.to_string(), v)).collect(), missing: Vec::new(), architecture: None, tensor_types: Vec::new(), experts: None }
}

/// `d`, a Qwen3-VL language model's GGUF (`qwen3vl`, `qwen2vl` or `qwen25vl`), as Qwen Image's text encoder: what the
/// person asked for in adding it to a Qwen Image model. Qwen Image 2.1's encoder is Qwen3-VL 8B Instruct as Qwen
/// released it (its tensors the same bytes), so a GGUF of that model named as a chat model's is the encoder too (Qwen's
/// own `Qwen3VL-8B-Instruct-Q4_K_M.gguf`); a file not named for Qwen Image is otherwise a chat model. None for anything
/// else.
pub(crate) fn as_qwen_image_encoder(d: &Detected, path: &Path) -> Option<Detected> {
    if d.role != Role::Llm || d.format != "gguf" || !matches!(d.architecture.as_deref(), Some("qwen3vl" | "qwen2vl" | "qwen25vl")) {
        return None;
    }
    Some(detected(Role::Component { kind: "text_encoder" }, "gguf", format!("Qwen3-VL text encoder for Qwen Image, quantized GGUF ({})", stem(path)), vec![("text_encoder", path_json(path))]))
}

/// `d`, a Qwen3.5 language model's GGUF 4,096 wide (Qwen3.5-9B's: `qwen35`, 32 blocks), as MOSS-Image's text encoder:
/// what the person asked for in adding it to a MOSS-Image model. None for anything else.
pub(crate) fn as_moss_encoder(d: &Detected, path: &Path) -> Option<Detected> {
    if d.role != Role::Llm || d.format != "gguf" || d.architecture.as_deref() != Some("qwen35") {
        return None;
    }
    let g = read_gguf(path, 0).ok()?;
    let int = |k: &str| g.kv.iter().find(|(key, _)| key == k).and_then(|(_, v)| v.as_i64());
    if int("qwen35.embedding_length") != Some(4096) || int("qwen35.block_count") != Some(32) {
        return None;
    }
    Some(detected(Role::Component { kind: "moss_text_encoder" }, "gguf", format!("Qwen3.5-9B text encoder for MOSS-Image, quantized GGUF ({})", stem(path)), vec![("text_encoder", path_json(path))]))
}

/// A path as configuration text. On Windows a path picked with `/` keeps `/`
/// throughout, rather than gaining `\` where folders were joined onto it.
pub(crate) fn path_json(p: &Path) -> Json {
    let s = p.to_string_lossy();
    if cfg!(windows) && s.contains('/') {
        return Json::str(s.replace('\\', "/"));
    }
    Json::str(s)
}

/// A path as a person typed or pasted it. Windows' "Copy as path" puts it in quotes, which no file's name holds there:
/// with them a model that is there was refused as a name Windows does not allow.
pub(crate) fn given_path(raw: &str) -> PathBuf {
    let raw = raw.trim();
    let bare = ['"', '\''].iter().find_map(|q| raw.strip_prefix(*q)?.strip_suffix(*q)).unwrap_or(raw);
    PathBuf::from(bare.trim())
}

/// What `path` is. Errors name why a file is not recognised.
pub fn detect(path: &Path) -> Result<Detected, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if meta.is_dir() {
        if let Some(file) = neutrino::in_folder(path) {
            return fermion(&file);
        }
        return directory(path);
    }
    let name = path.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    let ext = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    match ext.as_str() {
        "weights" => fermion(path),
        "gguf" => gguf_file(path),
        "safetensors" => safetensors_file(path),
        "json" if name == "tokenizer.json" => tokenizer_file(path),
        "json" if name.ends_with(".safetensors.index.json") || name == "model_index.json" || name == "config.json" || name == "pipeline.json" => {
            path.parent().map_or(Err("no folder".into()), directory)
        }
        "exe" | "" if name.contains("ffmpeg") => Ok(detected(Role::Component { kind: "ffmpeg" }, "program", "FFmpeg (writes the video container)".into(), vec![("ffmpeg", path_json(path))])),
        // NAF's and Real-ESRGAN's weights are PyTorch files, read without unpickling code.
        "pth" if name == NAF_FILE => Ok(naf(path)),
        "pth" if name == ESRGAN_FILE => Ok(esrgan(path)),
        "onnx" if name == YUNET_FILE => Ok(yunet(path)),
        "bin" | "pt" | "pth" | "ckpt" => Err(format!(
            "{name}: pickled PyTorch weights are not supported (they can run code when loaded); use the .safetensors or .gguf release"
        )),
        _ => Err(format!("{name}: not a model format OAIY reads (GGUF, safetensors, Neutrino-2 weights, a tokenizer.json, or a model folder)")),
    }
}

fn fermion(path: &Path) -> Result<Detected, String> {
    neutrino::validate(path)?;
    let mut d = detected(Role::Llm, "fermion", "Neutrino-2 language model. Powered by Neutrino, Fermion Research".into(), vec![("path", path_json(path))]);
    d.architecture = Some("neutrino2".into());
    Ok(d)
}

// ---------------------------------------------------------------- GGUF

struct Gguf {
    kv: Vec<(String, Json)>,
    /// The first tensors' names (as many as were asked for).
    tensors: Vec<String>,
    /// Every tensor's type, by its GGML id, once each.
    types: std::collections::BTreeSet<u32>,
    /// Shape of `model.embed_tokens.weight` (GGUF dim order `[hidden, vocab]`) when present.
    embed_dims: Option<Vec<u64>>,
}

/// A GGML tensor type's name, as llama.cpp names it.
fn ggml_type(t: u32) -> String {
    let name = match t {
        0 => "F32", 1 => "F16", 2 => "Q4_0", 3 => "Q4_1", 6 => "Q5_0", 7 => "Q5_1", 8 => "Q8_0", 9 => "Q8_1",
        10 => "Q2_K", 11 => "Q3_K", 12 => "Q4_K", 13 => "Q5_K", 14 => "Q6_K", 15 => "Q8_K",
        16 => "IQ2_XXS", 17 => "IQ2_XS", 18 => "IQ3_XXS", 19 => "IQ1_S", 20 => "IQ4_NL", 21 => "IQ3_S", 22 => "IQ2_S",
        23 => "IQ4_XS", 24 => "I8", 25 => "I16", 26 => "I32", 27 => "I64", 28 => "F64", 29 => "IQ1_M", 30 => "BF16",
        34 => "TQ1_0", 35 => "TQ2_0", 39 => "MXFP4", 42 => "Q2_0",
        other => return format!("type {other}"),
    };
    name.to_string()
}

/// The metadata key/values (strings and numbers; arrays summarised as their
/// length) and the first `max_tensors` tensor names.
fn read_gguf(path: &Path, max_tensors: usize) -> Result<Gguf, String> {
    let bad = |m: &str| format!("{}: {m}", path.display());
    let mut r = BufReader::with_capacity(1 << 20, File::open(path).map_err(|e| bad(&e.to_string()))?);
    let mut b4 = [0u8; 4];
    let mut b8 = [0u8; 8];
    let mut u32_ = |r: &mut BufReader<File>| -> Result<u32, String> { r.read_exact(&mut b4).map_err(|_| bad("truncated"))?; Ok(u32::from_le_bytes(b4)) };
    let mut u64_ = |r: &mut BufReader<File>| -> Result<u64, String> { r.read_exact(&mut b8).map_err(|_| bad("truncated"))?; Ok(u64::from_le_bytes(b8)) };
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(|_| bad("truncated"))?;
    if &magic != b"GGUF" {
        return Err(bad("not a GGUF file"));
    }
    let version = u32_(&mut r)?;
    if !(2..=3).contains(&version) {
        return Err(bad(&format!("GGUF version {version} is not supported")));
    }
    let (n_tensors, n_kv) = (u64_(&mut r)?, u64_(&mut r)?);
    if n_kv > 1 << 20 || n_tensors > 1 << 24 {
        return Err(bad("implausible GGUF header"));
    }
    fn string(r: &mut BufReader<File>, keep: bool) -> Result<String, String> {
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b8).map_err(|_| "truncated string".to_string())?;
        let n = u64::from_le_bytes(b8);
        if n > 1 << 24 {
            return Err("implausible string".into());
        }
        if !keep {
            r.seek_relative(n as i64).map_err(|e| e.to_string())?;
            return Ok(String::new());
        }
        let mut s = vec![0; n as usize];
        r.read_exact(&mut s).map_err(|_| "truncated string".to_string())?;
        Ok(String::from_utf8_lossy(&s).into_owned())
    }
    fn size(t: u32) -> Option<i64> {
        Some(match t {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            _ => return None,
        })
    }
    fn scalar(r: &mut BufReader<File>, t: u32) -> Result<Json, String> {
        let n = size(t).ok_or("unknown GGUF value type")? as usize;
        let mut b = [0u8; 8];
        r.read_exact(&mut b[..n]).map_err(|_| "truncated value".to_string())?;
        Ok(match t {
            0 => Json::Int(b[0] as i64),
            1 => Json::Int(b[0] as i8 as i64),
            2 => Json::Int(u16::from_le_bytes([b[0], b[1]]) as i64),
            3 => Json::Int(i16::from_le_bytes([b[0], b[1]]) as i64),
            4 => Json::Int(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i64),
            5 => Json::Int(i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i64),
            6 => Json::Num(f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64),
            7 => Json::Bool(b[0] != 0),
            10 => Json::Int(u64::from_le_bytes(b) as i64),
            11 => Json::Int(i64::from_le_bytes(b)),
            _ => Json::Num(f64::from_le_bytes(b)),
        })
    }
    let mut kv = Vec::new();
    for _ in 0..n_kv {
        let key = string(&mut r, true).map_err(|e| bad(&e))?;
        let t = u32_(&mut r)?;
        let value = match t {
            8 => Json::str(string(&mut r, true).map_err(|e| bad(&e))?),
            9 => {
                let item = u32_(&mut r)?;
                let n = u64_(&mut r)?;
                if item == 8 {
                    for _ in 0..n {
                        string(&mut r, false).map_err(|e| bad(&e))?;
                    }
                } else {
                    let s = size(item).ok_or_else(|| bad("nested GGUF arrays are not expected in metadata"))?;
                    let skip = i64::try_from(n).ok().and_then(|n| n.checked_mul(s)).ok_or_else(|| bad("implausible GGUF array"))?;
                    r.seek_relative(skip).map_err(|e| bad(&e.to_string()))?;
                }
                Json::obj([("array_len", Json::Int(n as i64))])
            }
            t => scalar(&mut r, t).map_err(|e| bad(&e))?,
        };
        kv.push((key, value));
    }
    // Every tensor's type (its header is a few dozen bytes); the first ones' names.
    let mut tensors = Vec::new();
    let mut types = std::collections::BTreeSet::new();
    let mut embed_dims = None;
    for i in 0..n_tensors {
        let name = string(&mut r, (i as usize) < max_tensors).map_err(|e| bad(&e))?;
        let dims = u32_(&mut r)?;
        if dims > 8 {
            return Err(bad("implausible tensor"));
        }
        if name == "model.embed_tokens.weight" {
            let mut d = Vec::with_capacity(dims as usize);
            for _ in 0..dims {
                d.push(u64_(&mut r)?);
            }
            embed_dims = Some(d);
        } else {
            r.seek_relative(8 * dims as i64).map_err(|e| bad(&e.to_string()))?;
        }
        if (i as usize) < max_tensors {
            tensors.push(name);
        }
        types.insert(u32_(&mut r)?);
        r.seek_relative(8).map_err(|e| bad(&e.to_string()))?;
    }
    Ok(Gguf { kv, tensors, types, embed_dims })
}

/// The one LoRA adapter published with the language model at `path` (Ajax's: a base file, its adapter and its projector,
/// the base not the model without the other): a GGUF adapter beside it, the only one there, for the same architecture
/// and named as it is to the first dash. With it, the folder's projector where it has one.
fn attach_llm_adapter(path: &Path, arch: &str, d: &mut Detected) {
    let first = |p: &Path| stem(p).to_ascii_lowercase().split(['-', '_', '.']).next().unwrap_or("").to_string();
    let beside: Vec<PathBuf> = path.parent().and_then(|dir| std::fs::read_dir(dir).ok()).into_iter().flatten().flatten().map(|e| e.path())
        .filter(|p| p != path && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) && !stem(p).contains("-of-")).collect();
    // (a folder with a library's worth of models is not one model's: its headers are not all read for this)
    if beside.len() > 24 {
        return;
    }
    let projector = |p: &Path| stem(p).to_ascii_lowercase().contains("mmproj");
    let mut adapters = beside.iter().filter(|p| !projector(p) && first(p) == first(path) && gguf_adapter_for(p).is_some_and(|a| a == arch));
    let (Some(adapter), None) = (adapters.next(), adapters.next()) else { return };
    d.fields.push(("lora".into(), path_json(adapter)));
    d.summary.push_str("; with its LoRA adapter beside it");
    let mut projectors = beside.iter().filter(|p| projector(p));
    if let (Some(p), None) = (projectors.next(), projectors.next()) {
        d.fields.push(("vision_projector".into(), path_json(p)));
    }
}

/// The architecture the GGUF LoRA adapter at `path` was made for; None where it is no adapter.
fn gguf_adapter_for(path: &Path) -> Option<String> {
    let g = read_gguf(path, 0).ok()?;
    let get = |k: &str| g.kv.iter().find(|(key, _)| key == k).and_then(|(_, v)| v.as_str());
    (get("general.type") == Some("adapter")).then(|| get("general.architecture").unwrap_or("").to_string())
}

/// Look up sibling companion files next to a MiniMax-H3 GGUF or safetensors transformer
/// (including `../MiniMax-H3/` for the shared Qwen3-VL-32B text encoder).
fn attach_h3_siblings(path: &Path, is_video: bool, d: &mut Detected) {
    let Some(dir) = path.parent() else { return };
    let parent = dir.parent();
    let has_field = |d: &Detected, k: &str| d.fields.iter().any(|(fk, _)| fk == k);
    let set_part = |d: &mut Detected, k: &str, p: &Path| {
        if !has_field(d, k) {
            d.fields.push((k.into(), path_json(p)));
            d.missing.retain(|m| m != k);
        }
    };
    let find_matching = |dirs: &[PathBuf], pred: &dyn Fn(&str) -> bool| -> Option<PathBuf> {
        for base in dirs {
            let Ok(rd) = std::fs::read_dir(base) else { continue };
            let mut hits: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| pred(&n.to_ascii_lowercase()))
                })
                .collect();
            hits.sort();
            if let Some(hit) = hits.into_iter().next() {
                return Some(hit);
            }
        }
        None
    };
    let mut te_dirs = vec![dir.to_path_buf(), dir.join("text_encoders")];
    if let Some(p) = parent {
        te_dirs.push(p.to_path_buf());
        te_dirs.push(p.join("MiniMax-H3"));
        te_dirs.push(p.join("text_encoders"));
    }
    if let Some(te) = find_matching(&te_dirs, &|n| {
        (n.contains("qwen3vl") || n.contains("qwen3_vl") || n.contains("qwen3-vl"))
            && n.contains("minimax")
            && (n.ends_with(".gguf") || n.ends_with(".safetensors"))
    }) {
        set_part(d, "text_encoder", &te);
    } else if dir.join("text_encoder").is_dir() && has_ext(&dir.join("text_encoder"), "safetensors") {
        set_part(d, "text_encoder", &dir.join("text_encoder"));
    }
    let vae_dirs = vec![dir.join("vae"), dir.to_path_buf(), dir.join("video_vae")];
    if is_video {
        if let Some(v) = find_matching(&vae_dirs, &|n| n.contains("video_vae") && n.ends_with(".safetensors")) {
            set_part(d, "vae", &v);
        }
        let av_dirs = vec![dir.join("vae"), dir.join("audio_vae"), dir.to_path_buf()];
        if let Some(av) = find_matching(&av_dirs, &|n| n.contains("audio_vae") && n.ends_with(".safetensors")) {
            set_part(d, "audio_vae", &av);
        }
    } else {
        if let Some(v) = find_matching(&vae_dirs, &|n| n.contains("image_vae") && n.ends_with(".safetensors")) {
            set_part(d, "vae", &v);
        }
        let pdd = dir.join("pdd_fused_heads.safetensors");
        if pdd.is_file() {
            set_part(d, "pdd_heads", &pdd);
        }
    }
    for rel in [
        "processor/tokenizer.json",
        "tokenizer/tokenizer.json",
        "tokenizer.json",
        "FL2VA/processor/tokenizer.json",
        "Ref2VA/processor/tokenizer.json",
    ] {
        let tok = dir.join(rel);
        if tok.is_file() {
            set_part(d, "tokenizer", &tok);
            break;
        }
    }
}

fn gguf_file(path: &Path) -> Result<Detected, String> {
    let g = read_gguf(path, 2048)?;
    let get = |k: &str| g.kv.iter().find(|(key, _)| key == k).and_then(|(_, v)| v.as_str()).unwrap_or("").to_string();
    let arch = get("general.architecture");
    let name = get("general.name");
    let label = if name.is_empty() { stem(path) } else { name };
    if arch == "clip" || get("general.type") == "mmproj" {
        return Ok(detected(Role::Component { kind: "vision_projector" }, "gguf",
            format!("Vision projector for an LLM ({label})"), vec![("vision_projector", path_json(path))]));
    }
    // A language model's LoRA (llama.cpp's `convert_lora_to_gguf.py`): it says the architecture it was made for, as its
    // model's file does, and was taken for a model of its own.
    if get("general.type") == "adapter" {
        let mut d = detected(Role::Component { kind: "llm_adapter" }, "gguf",
            format!("LoRA adapter for a language model ({arch}): {}", stem(path)), vec![("lora", path_json(path))]);
        d.architecture = Some(arch);
        return Ok(d);
    }
    // One of the files MiniCPM-o hears and speaks with (its folder's audio, tts and token2wav-gguf): the language model
    // they lie beside is what is added, and the engine reads them with it. (Its speech decoder is a llama, which any
    // other llama's GGUF was taken for.)
    let speech_part = matches!(arch.as_str(), "minicpmo-projector" | "upsample_encoder_v2" | "flow_extra" | "flow_matching" | "causal_hift" | "t2w_prompt_cache")
        || (arch == "whisper" || arch == "llama") && g.tensors.iter().any(|t| t == "emb_code.0.weight" || t.starts_with("audio_projector."));
    if speech_part {
        return match path.parent().and_then(Path::parent).and_then(|folder| first_with_ext(folder, "gguf")).filter(|model| speaks(model)) {
            Some(model) => gguf_file(&model),
            None => Err(format!("{}: a part of a MiniCPM-o model's hearing or speech: add the model's own GGUF, with its audio, tts and token2wav-gguf folders beside it", path.display())),
        };
    }
    let image_tensors = g.tensors.iter().any(|t| t.contains("img_in.") || t.contains("transformer_blocks.0.img_mlp"));
    // A file's own name is all that tells Qwen Image's checkpoints apart: Turbo (2.1's, distilled to 8 steps at CFG 1,
    // taking no adapter) and the text encoder made for it, which is a Qwen3-VL as a chat model's GGUF is.
    let file = stem(path).to_ascii_lowercase();
    let for_qwen_image = file.contains("qwen-image") || file.contains("qwen_image");
    // (the first Qwen-Image, its 2512 release too: a dual-stream transformer 3,072 wide, `qwen_image`; the worker makes
    // pictures with Qwen Image 2.1's single-stream one, `qwen_image21`, alone, and took the other for it, to fail at
    // its first picture)
    if arch == "qwen_image" || g.tensors.iter().any(|t| t.starts_with("transformer_blocks.0.attn.add_k_proj")) {
        return Err(format!("{}: the first Qwen-Image's transformer ({label}), which OAIY does not make pictures with: it makes them with Qwen Image 2.1's", path.display()));
    }
    let has_t = |needle: &str| g.tensors.iter().any(|t| t == needle || t.ends_with(&format!(".{needle}")));
    let has_t_prefix = |prefix: &str| g.tensors.iter().any(|t| t.starts_with(prefix));
    // Ideogram 4.6 dev GGUF (`leejet/Ideogram-4.6-dev-GGUF`, etc.): identified by its 4.6
    // reference projection + reference indicator + 13-layer LLM conditioning norm.
    if has_t("ref_latent_proj.weight") && has_t("reference_latent_indicator.weight") && has_t("llm_cond_norm.weight") {
        let mut d = detected(
            Role::Image { architecture: "ideogram-4.6" },
            "gguf",
            format!("Ideogram 4.6 dev transformer, quantized GGUF; 12-step CFG-free pictures & up to 16-reference editing ({label})"),
            vec![("architecture", Json::str("ideogram-4.6")), ("transformer", path_json(path)), ("steps", Json::Int(12)), ("cfg", Json::Num(1.0))],
        );
        d.missing.extend(["text_encoder", "vae"].into_iter().map(String::from));
        return Ok(d);
    }
    // MiniMax-H3 / MiniMax-H3-Image GGUFs: Unsloth writes `general.architecture = "hyvid"` on image
    // checkpoints and empty KV metadata on video checkpoints and truncated 50-layer Qwen3-VL-32B encoders,
    // so classify strictly by tensor names rather than `general.architecture`.
    if has_t("video_patch_proj.weight") && has_t("rope.inv_freq") {
        let is_video = has_t("audio_patch_proj.weight");
        if is_video {
            let variant = if file.contains("ref2va") { "Ref2VA" } else if file.contains("fl2va") { "FL2VA" } else { "joint video+audio" };
            let mut d = detected(
                Role::Video { family: "minimax-h3" },
                "gguf",
                format!("MiniMax-H3 {variant} transformer, quantized GGUF; 24 fps video + native 32 kHz stereo audio ({label})"),
                vec![("family", Json::str("minimax-h3")), ("transformer", path_json(path))],
            );
            d.missing.extend(["text_encoder", "vae"].into_iter().map(String::from));
            attach_h3_siblings(path, true, &mut d);
            return Ok(d);
        }
        let mut d = detected(
            Role::Image { architecture: "minimax-h3-image" },
            "gguf",
            format!("MiniMax-H3-Image transformer, quantized GGUF; 6-step PDD pictures & up to 16-reference editing ({label})"),
            vec![("architecture", Json::str("minimax-h3-image")), ("transformer", path_json(path)), ("steps", Json::Int(6)), ("cfg", Json::Num(1.0))],
        );
        d.missing.extend(["text_encoder", "vae"].into_iter().map(String::from));
        attach_h3_siblings(path, false, &mut d);
        return Ok(d);
    }
    // Truncated 50-layer Qwen3-VL-32B text (+ vision) encoder for MiniMax-H3 & MiniMax-H3-Image.
    let is_h3_qwen3vl_32b = has_t("model.embed_tokens.weight")
        && has_t_prefix("model.layers.49.")
        && !has_t_prefix("model.layers.50.")
        && g.embed_dims.as_deref().is_none_or(|d| d == [5120, 151936] || d == [151936, 5120]);
    if is_h3_qwen3vl_32b || (file.contains("minimax") && file.contains("qwen3vl")) {
        return Ok(detected(
            Role::Component { kind: "minimax_h3_text_encoder" },
            "gguf",
            format!("Qwen3-VL-32B text & vision encoder for MiniMax-H3, quantized GGUF ({label})"),
            vec![("text_encoder", path_json(path))],
        ));
    }
    // MOSS-Image's transformer (realrebelai's GGUFs of MOSS-Image-SFT and -Base)
    if arch == "moss_image" {
        let mut d = detected(Role::Image { architecture: "moss-image" }, "gguf",
            format!("MOSS-Image transformer, quantized GGUF; pictures from text, tags or JSON layouts (Apache-2.0) ({label})"),
            vec![("architecture", Json::str("moss-image")), ("transformer", path_json(path))]);
        d.missing.extend(["text_encoder", "vae"].into_iter().map(String::from));
        return Ok(d);
    }
    if arch.starts_with("qwen_image") || image_tensors {
        let distilled = file.contains("turbo");
        let mut fields = vec![("architecture", Json::str("qwen-image")), ("transformer", path_json(path)), ("weights", Json::str("gguf"))];
        if distilled {
            fields.push(("distilled", Json::Bool(true)));
        }
        let mut d = detected(Role::Image { architecture: "qwen-image" }, "gguf",
            format!("Qwen Image transformer{}, quantized GGUF{}", if distilled { " (Turbo: 8 steps)" } else { "" }, if arch.is_empty() { String::new() } else { format!(" ({arch})") }), fields);
        d.missing.push("base".into());
        return Ok(d);
    }
    if for_qwen_image && (arch == "qwen3vl" || arch == "qwen2vl" || arch == "qwen25vl") {
        return Ok(detected(Role::Component { kind: "text_encoder" }, "gguf",
            format!("Qwen3-VL text encoder for Qwen Image, quantized GGUF ({label})"), vec![("text_encoder", path_json(path))]));
    }
    if arch.is_empty() {
        return Err(format!("{}: GGUF without general.architecture", path.display()));
    }
    if arch == "music3-lm" {
        return Ok(detected(Role::Component { kind: "music_lm" }, "gguf",
            format!("MiniMax Music 3 language model, {} ({label})", get("music3.quant")), vec![("language_model", path_json(path))]));
    }
    let itself = if speaks(path) { "; it hears and speaks itself, in live conversations" } else { "" };
    let mut d = detected(Role::Llm, "gguf", format!("{label} — GGUF LLM ({arch}){itself}"), vec![("path", path_json(path))]);
    attach_llm_adapter(path, &arch, &mut d);
    d.experts = g.kv.iter().find(|(k, _)| *k == format!("{arch}.expert_count")).and_then(|(_, v)| v.as_i64()).filter(|n| *n > 0);
    d.tensor_types = g.types.iter().map(|t| ggml_type(*t)).collect();
    d.architecture = Some(arch);
    Ok(d)
}

// ---------------------------------------------------------- safetensors

/// A safetensors header: tensor names with their shapes, and `__metadata__`.
struct Header {
    tensors: Vec<(String, Vec<i64>)>,
    metadata: Json,
}

fn read_header(path: &Path) -> Result<Header, String> {
    let bad = |m: &str| format!("{}: {m}", path.display());
    let mut f = File::open(path).map_err(|e| bad(&e.to_string()))?;
    let mut b8 = [0u8; 8];
    f.read_exact(&mut b8).map_err(|_| bad("truncated"))?;
    let n = u64::from_le_bytes(b8);
    if n == 0 || n > MAX_HEADER {
        return Err(bad("not a safetensors file (bad header length)"));
    }
    let mut header = vec![0; n as usize];
    f.read_exact(&mut header).map_err(|_| bad("truncated header"))?;
    let j = Json::parse(&header).map_err(|e| bad(&format!("header: {e}")))?;
    let mut tensors = Vec::new();
    let mut metadata = Json::Obj(Vec::new());
    for (k, v) in j.members() {
        if k == "__metadata__" {
            metadata = v.clone();
        } else {
            let shape = v.get("shape").and_then(Json::as_array).map(|s| s.iter().filter_map(Json::as_i64).collect()).unwrap_or_default();
            tensors.push((k.to_string(), shape));
        }
    }
    Ok(Header { tensors, metadata })
}

fn has(h: &Header, needle: &str) -> bool {
    h.tensors.iter().any(|(k, _)| k.contains(needle))
}

fn shape_of<'a>(h: &'a Header, suffix: &str) -> Option<&'a [i64]> {
    h.tensors.iter().find(|(k, _)| k.ends_with(suffix)).map(|(_, s)| s.as_slice())
}

/// LTX 2.x metadata: `model_version` and the embedded architecture config.
fn ltx_family(h: &Header) -> Option<&'static str> {
    let version = h.metadata.get("model_version").and_then(Json::as_str)?;
    if version.starts_with("2.5.") {
        Some("ltx-2.5")
    } else if version.starts_with("2.3.") {
        Some("ltx-2.3")
    } else {
        None
    }
}

fn safetensors_file(path: &Path) -> Result<Detected, String> {
    let h = read_header(path)?;
    // A Qwen3-TTS weight file stands for its folder (config, tokenizer, codec).
    if has(&h, "talker.codec_head.") {
        if let Some(dir) = path.parent() {
            return directory(dir);
        }
    }
    // An Inkling-2, Qwen4-MoE / Flash-Next, or Unlimited-SVG safetensors weight shard stands for its checkpoint folder.
    if let Some(dir) = path.parent() {
        if let Some(cfg) = std::fs::read(dir.join("config.json")).ok().and_then(|b| Json::parse(&b).ok()) {
            let mt = str_or(&cfg, "model_type", "");
            let arch_unlimited = cfg.get("architectures").and_then(Json::as_array).is_some_and(|a| {
                a.iter()
                    .filter_map(Json::as_str)
                    .any(|s| matches!(s, "UnlimitedSVGForCausalLM" | "DeepseekOCRForCausalLM"))
            });
            let use_mla = cfg
                .get("language_config")
                .unwrap_or(&cfg)
                .get("use_mla")
                .and_then(Json::as_bool)
                .unwrap_or(false);
            if matches!(mt, "qwen4_moe" | "qwen4_moe_text" | "qwen4_exp" | "qwen4_exp_text")
                || ((arch_unlimited || mt == "unlimited_svg") && !use_mla)
            {
                return directory(dir);
            }
        }
        // A Ming-Image component shard inside mllm/, connector/, mlp/, transformer/, or vae/ stands for the root folder.
        let is_ming_sub = dir
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| matches!(n, "mllm" | "connector" | "mlp" | "transformer" | "vae"));
        if is_ming_sub {
            if let Some(root) = dir.parent() {
                if let Some(cfg) = std::fs::read(root.join("config.json")).ok().and_then(|b| Json::parse(&b).ok()) {
                    if str_or(&cfg, "model_type", "") == "bailingmm_moe_v2_lite" {
                        return directory(root);
                    }
                }
            }
        }
        if (has(&h, "model.llm.attn_res.")
            || (has(&h, "attn_res.") && (has(&h, "attn_sconv.") || has(&h, "middle_cycle_")))
            || has(&h, "attn_hyper_connection.")
            || has(&h, "ple_embedding.ngram_embedding."))
            && dir.join("config.json").is_file()
        {
            return directory(dir);
        }
    }
    // MiVOLO v2's weights, the age check's age model.
    if has(&h, "mivolo.model.head.weight") && path.file_name().is_some_and(|n| n == "model.safetensors") {
        return mivolo(path.parent().unwrap_or(Path::new(".")));
    }
    classify_header(&h, path, "safetensors")
}

fn classify_header(h: &Header, path: &Path, format: &'static str) -> Result<Detected, String> {
    let p = path_json(path);
    let label = stem(path);
    let spec = h.metadata.get("modelspec.architecture").and_then(Json::as_str).unwrap_or("");
    let config = h.metadata.get("config").and_then(Json::as_str).unwrap_or("");
    // (before the LoRAs: its folder's factors are a kohya LoRA's)
    if let Some(d) = moss_distillation(h, path, format) {
        return Ok(d);
    }
    if has(h, ".lora_A.") || has(h, ".lora_down.") || h.metadata.get("lora_adapter_metadata").is_some() {
        if h.metadata.get("ss_base_model_version").and_then(Json::as_str) == Some("flux2_klein_4b") {
            return Ok(detected(Role::Component { kind: "klein_lora" }, format,
                format!("FLUX.2 Klein 4B style LoRA ({label})"), vec![("loras", Json::Arr(vec![p]))]));
        }
        // FLUX 3 Image Klein's: its blocks by kind (BFL's `content_mode_blocks`/`txt_mode_blocks`, diffusers'
        // `mode_blocks`), its shared blocks' own projections (BFL's `single_blocks.N.q_proj`, diffusers'
        // `single_transformer_blocks.N.ff.linear_in`), or ai-toolkit's word for it
        let flux3 = has(h, "mode_blocks.")
            || h.tensors.iter().any(|(k, _)| (k.contains("single_blocks.") && k.contains(".q_proj.")) || (k.contains("single_transformer_blocks.") && k.contains(".ff.linear_in.")))
            || h.metadata.get("ss_base_model_version").and_then(Json::as_str).is_some_and(|v| v.starts_with("flux3"));
        if flux3 {
            return Ok(detected(Role::Component { kind: "flux3_lora" }, format,
                format!("FLUX 3 Image Klein LoRA ({label})"), vec![("loras", Json::Arr(vec![p]))]));
        }
        let minimax_h3_lora = has(h, "token_refiner.blocks.")
            || has(h, "token_refiner.refiner_blocks.")
            || has(h, "adaln_proj.linear.lora_")
            || has(h, "adaln_proj.linear.diff_b")
            || h.metadata
                .get("base_model")
                .and_then(Json::as_str)
                .is_some_and(|v| v.to_ascii_lowercase().contains("minimax-h3"));
        if minimax_h3_lora {
            let entry = Json::obj([("path", p), ("strength", Json::Num(1.0))]);
            return Ok(detected(
                Role::Component { kind: "minimax_h3_lora" },
                format,
                format!("MiniMax-H3 LoRA adapter ({label}); attach to a MiniMax-H3 video or image model"),
                vec![("loras", Json::Arr(vec![entry]))],
            ));
        }
        return Ok(detected(Role::Component { kind: "adapter" }, format,
            format!("LoRA adapter ({label}); attach it to a Qwen Image model as its turbo adapter"), vec![("adapter", p)]));
    }
    // FLUX 3 Image Klein (BFL's model.safetensors, or ComfyUI's file of it): the picture's, its references' and the
    // text's own blocks, then 28 shared; the distilled checkpoint a flow map (it embeds the time a step goes to)
    if shape_of(h, "emb_in.image.weight") == Some(&[3072, 128]) && shape_of(h, "txt_in.weight") == Some(&[3072, 20480]) && has(h, "single_blocks.27.q_proj.weight") {
        let what = if has(h, "ref_time_in.in_layer.weight") { "distilled, 16 steps" } else { "base, 50 steps with guidance" };
        let mut d = detected(Role::Image { architecture: "flux3-klein" }, format,
            format!("FLUX 3 Image Klein transformer, {what}; pictures and edits of up to 10 references (FLUX Kommunity License: non-commercial use; see its terms) ({label})"),
            vec![("architecture", Json::str("flux3-klein")), ("transformer", p)]);
        d.missing.extend(["text_encoder", "vae"].into_iter().map(String::from));
        return Ok(d);
    }
    // (a shard of a folder of them stands for its folder)
    let folder_of_shards = || if label.contains("-of-") { path.parent().map_or(p.clone(), path_json) } else { p.clone() };
    // Ideogram 4.6 dev transformer (ComfyUI fused BF16/INT8/W4A8 safetensors or Diffusers split shards).
    if has(h, "ref_latent_proj.weight") && has(h, "reference_latent_indicator.weight") && has(h, "llm_cond_norm.weight") {
        let mut d = detected(
            Role::Image { architecture: "ideogram-4.6" },
            format,
            format!("Ideogram 4.6 dev transformer; 12-step CFG-free pictures & up to 16-reference editing ({label})"),
            vec![("architecture", Json::str("ideogram-4.6")), ("transformer", folder_of_shards()), ("steps", Json::Int(12)), ("cfg", Json::Num(1.0))],
        );
        d.missing.extend(["text_encoder", "vae"].into_iter().map(String::from));
        return Ok(d);
    }
    // MiniMax-H3 / MiniMax-H3-Image safetensors (single file or sharded folder) and dedicated VAEs / PDD heads.
    if (has(h, "video_patch_proj.weight") && (has(h, "rope.inv_freq") || has(h, "token_refiner.blocks.")))
        || (has(h, "blocks.0.adaln_proj.") && has(h, "adaln_t_table"))
    {
        let is_video = has(h, "audio_patch_proj.weight") || has(h, "final_layer.audio_out.weight");
        let tr = folder_of_shards();
        if is_video {
            let mut d = detected(
                Role::Video { family: "minimax-h3" },
                format,
                format!("MiniMax-H3 video+audio transformer; 24 fps video + native 32 kHz stereo audio ({label})"),
                vec![("family", Json::str("minimax-h3")), ("transformer", tr)],
            );
            d.missing.extend(["text_encoder", "vae"].into_iter().map(String::from));
            attach_h3_siblings(path, true, &mut d);
            return Ok(d);
        }
        let mut d = detected(
            Role::Image { architecture: "minimax-h3-image" },
            format,
            format!("MiniMax-H3-Image transformer; 6-step PDD pictures & up to 16-reference editing ({label})"),
            vec![("architecture", Json::str("minimax-h3-image")), ("transformer", tr), ("steps", Json::Int(6)), ("cfg", Json::Num(1.0))],
        );
        d.missing.extend(["text_encoder", "vae"].into_iter().map(String::from));
        attach_h3_siblings(path, false, &mut d);
        return Ok(d);
    }
    if has(h, "decoder.transformer_blocks.0.scale1")
        && shape_of(h, "decoder.x_embedder.weight").and_then(|s| s.get(1).copied()) == Some(24)
    {
        if let Some(out_dim) = shape_of(h, "decoder.proj_out.weight").and_then(|s| s.first().copied()) {
            if out_dim == 3072 {
                return Ok(detected(
                    Role::Component { kind: "minimax_h3_video_vae" },
                    format,
                    format!("MiniMax-H3 video ViT VAE ({label})"),
                    vec![("vae", p)],
                ));
            }
            if out_dim == 768 {
                return Ok(detected(
                    Role::Component { kind: "minimax_h3_image_vae" },
                    format,
                    format!("MiniMax-H3-Image ViT VAE ({label})"),
                    vec![("vae", p)],
                ));
            }
        }
    }
    if has(h, "dec_in_proj.weight") && shape_of(h, "latents_mean") == Some(&[32]) {
        return Ok(detected(
            Role::Component { kind: "minimax_h3_audio_vae" },
            format,
            format!("MiniMax-H3 BigVGAN audio VAE, 32 kHz stereo ({label})"),
            vec![("audio_vae", p)],
        ));
    }
    if h.tensors.len() <= 16
        && has(h, "final_layer.video_out.weight")
        && !has(h, "blocks.0.")
        && shape_of(h, "final_layer.video_out.weight").and_then(|s| s.first().copied()) == Some(576)
    {
        return Ok(detected(
            Role::Component { kind: "minimax_h3_pdd_heads" },
            format,
            format!("MiniMax-H3-Image PDD fused heads ({label})"),
            vec![("pdd_heads", p)],
        ));
    }
    // MOSS-Image's transformer (ComfyUI's file of it, or a shard of diffusers' folder): picture and text tokens in one
    // stream, every block modulated by the one shared modulation
    if shape_of(h, "video_embedder.weight") == Some(&[3072, 128]) && shape_of(h, "text_embedder.proj.weight") == Some(&[3072, 4096]) && has(h, "shared_block_modulation.") {
        let mut d = detected(Role::Image { architecture: "moss-image" }, format,
            format!("MOSS-Image transformer; pictures from text, tags or JSON layouts (Apache-2.0) ({label})"),
            vec![("architecture", Json::str("moss-image")), ("transformer", folder_of_shards())]);
        d.missing.extend(["text_encoder", "vae"].into_iter().map(String::from));
        return Ok(d);
    }
    // Qwen3.5-9B (its 248,320 tokens 4,096 wide): MOSS-Image's text encoder
    if shape_of(h, "embed_tokens.weight") == Some(&[248320, 4096]) {
        return Ok(detected(Role::Component { kind: "moss_text_encoder" }, format, format!("Qwen3.5-9B text encoder for MOSS-Image ({label})"), vec![("text_encoder", folder_of_shards())]));
    }
    // MOSS-Image's own VAE: FLUX.2's, its decoder the smaller one (384 wide where FLUX.2's is 512)
    if shape_of(h, "bn.running_mean") == Some(&[128]) && shape_of(h, "decoder.conv_in.weight") == Some(&[384, 32, 3, 3]) {
        return Ok(detected(Role::Component { kind: "moss_vae" }, format, format!("FLUX.2 VAE with MOSS-Image's small decoder ({label})"), vec![("vae", p)]));
    }
    if shape_of(h, "img_in.weight") == Some(&[3072, 128]) && shape_of(h, "txt_in.weight") == Some(&[3072, 7680])
        && has(h, "double_blocks.4.img_attn.qkv.weight") && has(h, "single_blocks.19.linear1.weight") {
        let mut d = detected(Role::Image { architecture: "flux2-klein-4b" }, format, format!("FLUX.2 Klein 4B transformer ({label}); select base variant explicitly for base weights"),
            vec![("architecture", Json::str("flux2-klein-4b")), ("transformer", p), ("variant", Json::str("distilled")), ("steps", Json::Int(4)), ("cfg", Json::Num(1.0))]);
        d.missing.extend(["text_encoder", "vae", "tokenizer"].into_iter().map(String::from));
        return Ok(d);
    }
    if shape_of(h, "embed_tokens.weight") == Some(&[151936, 2560]) && shape_of(h, "layers.0.self_attn.q_proj.weight") == Some(&[4096, 2560]) {
        return Ok(detected(Role::Component { kind: "klein_text_encoder" }, format, format!("Qwen3-4B text conditioner for Klein ({label})"), vec![("text_encoder", p)]));
    }
    if shape_of(h, "bn.running_mean") == Some(&[128]) && shape_of(h, "decoder.conv_in.weight") == Some(&[512, 32, 3, 3]) {
        return Ok(detected(Role::Component { kind: "flux2_vae" }, format, format!("FLUX.2 VAE ({label})"), vec![("vae", p)]));
    }
    if spec.contains("stable-diffusion-xl") || (has(h, "conditioner.embedders.1.model.") && has(h, "model.diffusion_model.input_blocks.")) {
        let mut d = detected(Role::Image { architecture: "sdxl" }, format, format!("SDXL checkpoint ({label})"),
            vec![("architecture", Json::str("sdxl")), ("checkpoint", p), ("steps", Json::Int(20)), ("cfg", Json::Num(4.0))]);
        d.missing.push("tokenizer".into());
        return Ok(d);
    }
    if let Some(family) = ltx_family(h) {
        // Parts of an LTX release that the worker has no use for.
        if config.contains("\"audio_vae\"") || has(h, "audio_vae.decoder.") {
            // The vocoder must come with its bandwidth extension (48 kHz output).
            if has(h, "vocoder.bwe_generator.") {
                return Ok(detected(Role::Component { kind: "audio_vae" }, format,
                    format!("LTX {} audio VAE and vocoder ({label}); gives LTX clips a soundtrack", &family[4..]), vec![("audio_vae", p)]));
            }
            return Err(format!("{label}: an LTX audio VAE without the bandwidth-extension vocoder OAIY needs"));
        }
        // (LTX 2.5's own VAE: a diffusion decoder, which the worker runs on WebGPU)
        if config.contains("CausalDiffusionVAE") || has(h, "decoder.diff_blocks.") {
            return Ok(detected(Role::Component { kind: "vae" }, format, format!("LTX {} video VAE, a diffusion decoder (on WebGPU) ({label})", &family[4..]), vec![("vae", p)]));
        }
        if config.contains("upsampler") || config.contains("upscaler") {
            return Err(format!("{label}: LTX latent upscaler; OAIY renders at the requested size in one pass"));
        }
        let transformer = config.contains("\"transformer\"") || has(h, "transformer_blocks.");
        let vae = config.contains("\"vae\"") || has(h, "decoder.conv_in.");
        if transformer {
            // LTX 2.3 releases (and their fine-tunes) carry the VAE in the same file.
            let mut fields = vec![("family", Json::str(family)), ("transformer", p.clone())];
            if vae {
                fields.push(("vae", p.clone()));
            }
            // LTX 2.3 releases (and their fine-tunes) also carry the audio VAE and vocoder.
            if has(h, "audio_vae.decoder.") && has(h, "vocoder.bwe_generator.") {
                fields.push(("audio_vae", p));
            }
            let title = format!("LTX {}", &family[4..]);
            let mut d = detected(Role::Video { family }, format, format!("{title} video transformer ({label})"), fields);
            if !vae {
                d.missing.push("vae".into());
            }
            d.missing.push("text_encoder".into());
            if family != "ltx-2.5" {
                d.missing.push("tokenizer".into());
            }
            return Ok(d);
        }
        if vae {
            return Ok(detected(Role::Component { kind: "vae" }, format, format!("LTX {} video VAE ({label})", &family[4..]), vec![("vae", p)]));
        }
    }
    if has(h, "img_in.") && has(h, "transformer_blocks.") {
        let mut d = detected(Role::Image { architecture: "qwen-image" }, format, format!("Qwen Image transformer ({label})"),
            vec![("architecture", Json::str("qwen-image")), ("safetensors_transformer", p), ("weights", Json::str("safetensors"))]);
        d.missing.push("base".into());
        return Ok(d);
    }
    // Gemma 4 for LTX 2.5: its config in the metadata, or (in re-quantized
    // copies that drop it) the embedded tokenizer and LTX projection.
    if h.metadata.get("gemma_config").is_some() || (has(h, "tokenizer_json") && has(h, "text_embedding_projection.video_aggregate_embed.")) {
        return Ok(detected(Role::Component { kind: "video_text_encoder" }, format,
            format!("Gemma text encoder for LTX 2.5 ({label})"), vec![("text_encoder", p)]));
    }
    if has(h, "layers.0.self_attn.q_proj") || has(h, "layers.0.mlp.down_proj") {
        // Text encoders are decoder LLMs; the vocabulary tells which one.
        let vocab = shape_of(h, "embed_tokens.weight").and_then(|s| s.first().copied()).unwrap_or(0);
        if vocab >= 256_000 {
            return Ok(detected(Role::Component { kind: "video_text_encoder" }, format,
                format!("Gemma 3 text encoder for LTX 2.3 ({label})"), vec![("text_encoder", p)]));
        }
        if (150_000..160_000).contains(&vocab) {
            return Ok(detected(Role::Component { kind: "text_encoder" }, format,
                format!("Qwen3-VL text encoder for Qwen Image ({label})"), vec![("text_encoder", p)]));
        }
        return Err(format!("{label}: a single-file decoder LLM; serve language models as GGUF (or an EXL3/DeepSeek folder)"));
    }
    if has(h, "decoder.conv_in.") && has(h, "encoder.conv_in.") {
        return Ok(detected(Role::Component { kind: "vae" }, format, format!("VAE ({label})"), vec![("vae", p)]));
    }
    Err(format!("{label}: safetensors with {} tensors, but not a layout OAIY recognises", h.tensors.len()))
}

fn tokenizer_file(path: &Path) -> Result<Detected, String> {
    let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
    let mut head = vec![0; meta.len().min(4 << 20) as usize];
    File::open(path).and_then(|mut f| f.read_exact(&mut head)).map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&head);
    // (Qwen3.5's has audio tokens, which Qwen3's has not)
    if text.contains("<|im_start|>") && text.contains("<|audio_start|>") {
        return Ok(detected(Role::Component { kind: "moss_tokenizer" }, "tokenizer", "Qwen3.5 tokenizer (for MOSS-Image's text encoder)".into(), vec![("tokenizer", path_json(path))]));
    }
    if text.contains("<|im_start|>") && text.contains("<|endoftext|>") {
        return Ok(detected(Role::Component { kind: "klein_tokenizer" }, "tokenizer", "Qwen tokenizer (for Klein's Qwen3-4B conditioner)".into(), vec![("tokenizer", path_json(path))]));
    }
    if text.contains("<|startoftext|>") {
        return Ok(detected(Role::Component { kind: "clip_tokenizer" }, "tokenizer", "CLIP tokenizer (for SDXL)".into(), vec![("tokenizer", path_json(path))]));
    }
    if text.contains("<start_of_turn>") || text.contains("<start_of_image>") {
        return Ok(detected(Role::Component { kind: "tokenizer" }, "tokenizer", "Gemma 3 tokenizer (for LTX 2.3)".into(), vec![("tokenizer", path_json(path))]));
    }
    Err("tokenizer.json: neither the CLIP nor the Gemma 3 tokenizer".into())
}

// --------------------------------------------------------------- folders

fn naf(path: &Path) -> Detected {
    detected(Role::Component { kind: "model3d_naf" }, "pth", "NAF: feature upsampler for 3D models (Apache-2.0)".into(), vec![("naf", path_json(path))])
}

fn esrgan(path: &Path) -> Detected {
    detected(Role::Component { kind: "model3d_upscaler" }, "pth", "Real-ESRGAN x4plus: enlarges small pictures for 3D models (BSD-3-Clause)".into(), vec![("upscaler", path_json(path))])
}

fn yunet(path: &Path) -> Detected {
    detected(Role::Component { kind: "faceage_detector" }, "onnx", "YuNet: finds the faces for the age check (MIT)".into(), vec![("detector", path_json(path))])
}

/// MiVOLO v2 as `iitolstykh/mivolo_v2` lays it out: its `config.json` and `model.safetensors`.
fn mivolo(dir: &Path) -> Result<Detected, String> {
    let weights = dir.join("model.safetensors");
    if !weights.is_file() {
        return Err(format!("{}: a MiVOLO folder needs its model.safetensors", stem(dir)));
    }
    Ok(detected(Role::Component { kind: "faceage_model" }, "safetensors", "MiVOLO v2: a person's age from their face, for the age check (Apache-2.0)".into(), vec![("model", path_json(&weights))]))
}

/// A distillation of MOSS-Image to a few passes without guidance (data-space DMD: `moss_image::distill`): its one file
/// (each block's factors, the time embedding it replaces, its latent mix `latent_mix.Q` and `step_codes`), or one of
/// its folder's three (`lora.safetensors`, `time_embedding.safetensors`, `dataspace.safetensors`) standing for the
/// folder.
fn moss_distillation(h: &Header, path: &Path, format: &'static str) -> Option<Detected> {
    let mixes = |h: &Header| has(h, "latent_mix.Q") && has(h, "step_codes");
    let found = |at: &Path, codes: &Header| {
        let passes = shape_of(codes, "step_codes").and_then(|s| s.first().copied()).unwrap_or(0);
        Some(detected(Role::Component { kind: "moss_distill" }, format,
            format!("MOSS-Image distillation: pictures in {passes} passes without guidance (data-space DMD); add it to a MOSS-Image model ({})", stem(at)),
            vec![("distill", path_json(at)), ("steps", Json::Int(passes))]))
    };
    if mixes(h) && has(h, ".proj.ffn_down.lora_") {
        return found(path, h);
    }
    let dir = path.parent()?;
    let part = mixes(h) || has(h, "diffusion_model.layers.0.proj.ffn_up_gate.lora_down") || (has(h, "time_embedding.2.weight") && has(h, "video_head_modulation.bias") && h.tensors.len() <= 8);
    if part && MOSS_DISTILL_PARTS.iter().all(|p| dir.join(p).is_file()) {
        let codes = read_header(&dir.join(MOSS_DISTILL_PARTS[2])).ok()?;
        if mixes(&codes) {
            return found(dir, &codes);
        }
    }
    None
}

/// A MOSS-Image distillation's folder of three: its factors, the time embedding it replaces, its latent mix and codes.
const MOSS_DISTILL_PARTS: [&str; 3] = ["lora.safetensors", "time_embedding.safetensors", "dataspace.safetensors"];

fn directory(dir: &Path) -> Result<Detected, String> {
    let label = stem(dir);
    let read = |name: &str| std::fs::read(dir.join(name)).ok().and_then(|b| Json::parse(&b).ok());
    // a MOSS-Image distillation's folder: its one file, or its three
    for file in ["generator.safetensors", MOSS_DISTILL_PARTS[2]] {
        if let Some(d) = read_header(&dir.join(file)).ok().and_then(|h| moss_distillation(&h, &dir.join(file), "safetensors")) {
            return Ok(d);
        }
    }
    // BFL's FLUX 3 Image Klein release: its transformer's model.safetensors beside its text encoder and VAE
    if let Some(d) = safetensors_file(&dir.join("model.safetensors")).ok().filter(|d| matches!(d.role, Role::Image { architecture: "flux3-klein" })) {
        return Ok(d);
    }
    // Pixal3D and TRELLIS.2: their pipeline.json names the checkpoints in ckpts/.
    // Pixal3D uses `image_attn_mode: "proj"` (needs NAF); TRELLIS.2 uses full DINOv3 cross-attention (no NAF).
    if let Some(pipeline) = read("pipeline.json") {
        let name = str_or(&pipeline, "name", "");
        if name == "Trellis2ImageTo3DPipeline" || name.contains("Pixal3D") {
            if !dir.join("ckpts").is_dir() {
                return Err(format!("{label}: a 3D model folder needs its ckpts/ folder"));
            }
            let ss_rel = pipeline
                .get("args")
                .and_then(|a| a.get("models"))
                .and_then(|m| m.get("sparse_structure_flow_model"))
                .and_then(Json::as_str);
            let ss_cfg = ss_rel
                .and_then(|rel| std::fs::read(dir.join(rel).with_extension("json")).ok())
                .and_then(|b| Json::parse(&b).ok());
            let is_trellis2 = ss_cfg
                .as_ref()
                .and_then(|j| j.get("args"))
                .is_some_and(|a| a.get("image_attn_mode").and_then(Json::as_str) != Some("proj"));
            if is_trellis2 {
                let mut d = detected(
                    Role::Component { kind: "model3d" },
                    "safetensors",
                    "TRELLIS.2: 3D models from a picture (MIT)".into(),
                    vec![("path", path_json(dir)), ("architecture", Json::str("trellis2"))],
                );
                d.missing = vec!["dino".into()];
                return Ok(d);
            }
            let mut d = detected(Role::Component { kind: "model3d" }, "safetensors", "Pixal3D: 3D models from a picture (MIT)".into(), vec![("path", path_json(dir))]);
            d.missing = vec!["dino".into(), "naf".into()];
            return Ok(d);
        }
    }
    // A NAF folder holds its release weights (and its license); so does a Real-ESRGAN one.
    if dir.join(NAF_FILE).is_file() {
        return Ok(naf(&dir.join(NAF_FILE)));
    }
    if let Some(weights) = std::fs::read_dir(dir).ok().and_then(|rd| rd.flatten().map(|e| e.path()).find(|p| p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(ESRGAN_FILE)))) {
        return Ok(esrgan(&weights));
    }
    // YuNet's folder holds its one network (and its license).
    if dir.join(YUNET_FILE).is_file() {
        return Ok(yunet(&dir.join(YUNET_FILE)));
    }
    if let Some(index) = read("model_index.json") {
        let class = str_or(&index, "_class_name", "");
        if class.starts_with("QwenImage") {
            let transformer = dir.join("transformer");
            if !(transformer.is_dir() && has_ext(&transformer, "safetensors")) {
                // Encoder, VAE and processor without transformer weights: the base
                // a GGUF or single-file transformer runs on.
                return Ok(detected(Role::Component { kind: "image_base" }, "diffusers",
                    format!("Qwen Image base folder ({class}) without transformer weights"), vec![("base", path_json(dir))]));
            }
            let fields = vec![
                ("architecture", Json::str("qwen-image")),
                ("base", path_json(dir)),
                ("safetensors_transformer", path_json(&transformer)),
                ("weights", Json::str("safetensors")),
            ];
            return Ok(detected(Role::Image { architecture: "qwen-image" }, "diffusers", format!("Qwen Image pipeline folder ({class})"), fields));
        }
        // MOSS-SoundEffect: the whole pipeline in one folder.
        if class == "MossSoundEffectPipeline" {
            for part in ["text_encoder", "tokenizer", "transformer", "vae"] {
                if !dir.join(part).is_dir() {
                    return Err(format!("{label}: a MOSS-SoundEffect folder needs its {part}/ folder"));
                }
            }
            return Ok(detected(Role::Component { kind: "sound_model" }, "diffusers", format!("MOSS-SoundEffect: sound effects from a description ({label})"), vec![("path", path_json(dir))]));
        }
        if class == "MiniMaxH3ImagePipeline" {
            let mut d = detected(
                Role::Image { architecture: "minimax-h3-image" },
                "diffusers",
                format!("MiniMax-H3-Image pipeline folder; 6-step PDD pictures & up to 16-reference editing ({label})"),
                vec![("architecture", Json::str("minimax-h3-image")), ("steps", Json::Int(6)), ("cfg", Json::Num(1.0))],
            );
            let tr_dir = dir.join("transformer");
            let vae_dir = dir.join("vae");
            let te_dir = dir.join("text_encoder");
            let tok = dir.join("processor").join("tokenizer.json");
            let pdd = dir.join("pdd_fused_heads.safetensors");
            if tr_dir.is_dir() && has_ext(&tr_dir, "safetensors") {
                d.fields.push(("transformer".into(), path_json(&tr_dir)));
            } else if let Some(g) = first_with_ext(dir, "gguf") {
                d.fields.push(("transformer".into(), path_json(&g)));
            } else {
                d.missing.push("transformer".into());
            }
            if vae_dir.is_dir() && has_ext(&vae_dir, "safetensors") {
                let target = first_with_ext(&vae_dir, "safetensors").unwrap_or(vae_dir);
                d.fields.push(("vae".into(), path_json(&target)));
            } else {
                d.missing.push("vae".into());
            }
            if te_dir.is_dir() && has_ext(&te_dir, "safetensors") {
                d.fields.push(("text_encoder".into(), path_json(&te_dir)));
            } else {
                d.missing.push("text_encoder".into());
            }
            if tok.is_file() {
                d.fields.push(("tokenizer".into(), path_json(&tok)));
            }
            if pdd.is_file() {
                d.fields.push(("pdd_heads".into(), path_json(&pdd)));
            }
            attach_h3_siblings(&dir.join("model_index.json"), false, &mut d);
            return Ok(d);
        }
        if class == "MiniMaxH3Pipeline" {
            let mut d = detected(
                Role::Video { family: "minimax-h3" },
                "diffusers",
                format!("MiniMax-H3 pipeline folder; 24 fps video + native 32 kHz stereo audio ({label})"),
                vec![("family", Json::str("minimax-h3"))],
            );
            let tr_dir = dir.join("transformer");
            let vae_dir = dir.join("video_vae");
            let av_dir = dir.join("audio_vae");
            let te_dir = dir.join("text_encoder");
            let tok = dir.join("processor").join("tokenizer.json");
            if tr_dir.is_dir() && has_ext(&tr_dir, "safetensors") {
                d.fields.push(("transformer".into(), path_json(&tr_dir)));
            } else {
                d.missing.push("transformer".into());
            }
            if vae_dir.is_dir() && has_ext(&vae_dir, "safetensors") {
                let target = first_with_ext(&vae_dir, "safetensors").unwrap_or(vae_dir);
                d.fields.push(("vae".into(), path_json(&target)));
            } else {
                d.missing.push("vae".into());
            }
            if av_dir.is_dir() && has_ext(&av_dir, "safetensors") {
                let target = first_with_ext(&av_dir, "safetensors").unwrap_or(av_dir);
                d.fields.push(("audio_vae".into(), path_json(&target)));
            }
            if te_dir.is_dir() && has_ext(&te_dir, "safetensors") {
                d.fields.push(("text_encoder".into(), path_json(&te_dir)));
            } else {
                d.missing.push("text_encoder".into());
            }
            if tok.is_file() {
                d.fields.push(("tokenizer".into(), path_json(&tok)));
            }
            attach_h3_siblings(&dir.join("model_index.json"), true, &mut d);
            return Ok(d);
        }
        // Ideogram 4.6 dev diffusers folder (`Ideogram46Pipeline`): transformer, Qwen3-VL-8B text_encoder, Flux.2 vae, tokenizer.
        if class == "Ideogram46Pipeline" {
            let transformer = dir.join("transformer");
            if !(transformer.is_dir() && has_ext(&transformer, "safetensors")) {
                return Err(format!("{label}: an Ideogram 4.6 folder needs its transformer/ weights"));
            }
            let mut d = detected(
                Role::Image { architecture: "ideogram-4.6" },
                "diffusers",
                format!("Ideogram 4.6 dev pipeline folder; 12-step CFG-free pictures & up to 16-reference editing ({label})"),
                vec![("architecture", Json::str("ideogram-4.6")), ("transformer", path_json(&transformer)), ("steps", Json::Int(12)), ("cfg", Json::Num(1.0))],
            );
            let vae_file = dir.join("vae").join("diffusion_pytorch_model.safetensors");
            let vae_dir = dir.join("vae");
            let tok = dir.join("tokenizer").join("tokenizer.json");
            let te = dir.join("text_encoder");
            if vae_file.is_file() {
                d.fields.push(("vae".into(), path_json(&vae_file)));
            } else if vae_dir.is_dir() && has_ext(&vae_dir, "safetensors") {
                d.fields.push(("vae".into(), path_json(&vae_dir)));
            } else {
                d.missing.push("vae".into());
            }
            if te.is_dir() && has_ext(&te, "safetensors") {
                d.fields.push(("text_encoder".into(), path_json(&te)));
            } else {
                d.missing.push("text_encoder".into());
            }
            if tok.is_file() {
                d.fields.push(("tokenizer".into(), path_json(&tok)));
            }
            return Ok(d);
        }
        // MOSS-Image (OpenMOSS's MOSS-Image-SFT or -Base): its transformer, VAE and tokenizer, and its text encoder
        // (Qwen3.5-9B) where the folder holds it
        if class == "MOSSImagePipeline" {
            let transformer = dir.join("transformer");
            if !(transformer.is_dir() && has_ext(&transformer, "safetensors")) {
                return Err(format!("{label}: a MOSS-Image folder needs its transformer/ weights"));
            }
            let mut d = detected(Role::Image { architecture: "moss-image" }, "diffusers",
                format!("MOSS-Image pipeline folder; pictures from text, tags or JSON layouts (Apache-2.0) ({label})"),
                vec![("architecture", Json::str("moss-image")), ("transformer", path_json(&transformer))]);
            let (vae, tokenizer, text_encoder) = (dir.join("vae").join("diffusion_pytorch_model.safetensors"), dir.join("tokenizer").join("tokenizer.json"), dir.join("text_encoder"));
            for (key, part, there) in [("vae", &vae, vae.is_file()), ("tokenizer", &tokenizer, tokenizer.is_file()), ("text_encoder", &text_encoder, text_encoder.is_dir() && has_ext(&text_encoder, "safetensors"))] {
                if there {
                    d.fields.push((key.into(), path_json(part)));
                } else if key != "tokenizer" {
                    d.missing.push(key.into());
                }
            }
            return Ok(d);
        }
        return Err(format!("{label}: diffusers pipeline {class:?} is not one OAIY runs"));
    }
    // An LTX 2.5 release laid out as ComfyUI folders. Each part is the first
    // file in its folder that is that part (a folder may also hold an audio
    // VAE, upscalers or GGUF variants OAIY does not use).
    if dir.join("diffusion_models").is_dir() && dir.join("text_encoders").is_dir() {
        let first = |sub: &str| first_with_ext(&dir.join(sub), "safetensors");
        let part = |sub: &str, kind: &'static str| {
            let mut files: Vec<PathBuf> = std::fs::read_dir(dir.join(sub)).ok()?.flatten().map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))).collect();
            files.sort();
            files.into_iter().find(|p| safetensors_file(p).is_ok_and(|d| d.role == Role::Component { kind }))
        };
        if let Some(t) = first("diffusion_models") {
            let mut d = safetensors_file(&t)?;
            if let Role::Video { .. } = d.role {
                for (sub, key, kind) in [("text_encoders", "text_encoder", "video_text_encoder"), ("vae", "vae", "vae"), ("vae", "audio_vae", "audio_vae")] {
                    if let Some(p) = part(sub, kind) {
                        d.fields.retain(|(k, _)| k != key);
                        d.fields.push((key.into(), path_json(&p)));
                        d.missing.retain(|m| m != key);
                    }
                }
                d.summary = format!("{} (folder)", d.summary);
                return Ok(d);
            }
        }
    }
    if let Some(config) = read("config.json") {
        let class_name = str_or(&config, "_class_name", "");
        if class_name == "Ideogram46Transformer2DModel" && has_ext(dir, "safetensors") {
            let mut d = detected(
                Role::Image { architecture: "ideogram-4.6" },
                "diffusers",
                format!("Ideogram 4.6 dev transformer folder; 12-step CFG-free pictures & up to 16-reference editing ({label})"),
                vec![("architecture", Json::str("ideogram-4.6")), ("transformer", path_json(dir)), ("steps", Json::Int(12)), ("cfg", Json::Num(1.0))],
            );
            d.missing.extend(["text_encoder", "vae"].into_iter().map(String::from));
            return Ok(d);
        }
        let quant = config.get("quantization_config").map(|q| str_or(q, "quant_method", "")).unwrap_or("");
        let arch = config.get("architectures").and_then(|a| a.at(0)).and_then(Json::as_str).unwrap_or("").to_string();
        let model_type = str_or(&config, "model_type", "");
        // MiVOLO v2: the age check's age model.
        if arch == "MiVOLOForImageClassification" || model_type == "mivolo" {
            return mivolo(dir);
        }
        // BiRefNet: cuts the object out of a picture for Pixal3D. Its own weights
        // are MIT; RMBG-2.0 (the same network) is for non-commercial use only.
        if arch == "BiRefNet" {
            if !dir.join("model.safetensors").is_file() {
                return Err(format!("{label}: a BiRefNet folder needs its model.safetensors"));
            }
            let rmbg = str_or(&config, "_name_or_path", "").to_ascii_lowercase().contains("rmbg");
            let licence = if rmbg { "RMBG-2.0 weights: non-commercial use only" } else { "MIT" };
            return Ok(detected(Role::Component { kind: "model3d_matte" }, "safetensors", format!("BiRefNet: cuts objects out of pictures for 3D models ({licence})"), vec![("matte", path_json(dir))]));
        }
        // Baidu Unlimited-SVG / DeepSeek-OCR (`deepseek_vl_v2` with `use_mla: false` + DeepEncoder).
        let is_unlimited_svg = (config
            .get("architectures")
            .and_then(Json::as_array)
            .is_some_and(|a| {
                a.iter()
                    .filter_map(Json::as_str)
                    .any(|s| matches!(s, "UnlimitedSVGForCausalLM" | "DeepseekOCRForCausalLM"))
            })
            || model_type == "unlimited_svg")
            && !config
                .get("language_config")
                .unwrap_or(&config)
                .get("use_mla")
                .and_then(Json::as_bool)
                .unwrap_or(false);
        if is_unlimited_svg {
            if !has_ext(dir, "safetensors") {
                return Err(format!("{label}: an Unlimited-SVG checkpoint folder needs its .safetensors weights"));
            }
            let fields = vec![("path", path_json(dir)), ("vision_projector", path_json(dir))];
            let mut d = detected(
                Role::Llm,
                "checkpoint",
                format!("{label} — Unlimited-SVG safetensors checkpoint (image-to-SVG, built-in DeepEncoder)"),
                fields,
            );
            d.architecture = Some("unlimited_svg".into());
            return Ok(d);
        }
        if quant == "exl3" || arch.starts_with("Deepseek") || model_type.starts_with("deepseek") {
            let mut fields = vec![("path", path_json(dir))];
            // A Qwen EXL3 folder that kept its vision tower (config, preprocessor and
            // model.visual.* weights) is its own vision projector.
            if quant == "exl3" && config.get("vision_config").is_some() && dir.join("preprocessor_config.json").is_file() {
                fields.push(("vision_projector", path_json(dir)));
            }
            return Ok(detected(Role::Llm, "checkpoint", format!("{label} — {} checkpoint folder ({arch})", if quant == "exl3" { "EXL3" } else { "safetensors" }), fields));
        }
        // Qwen4-MoE / Qwen3.8-Flash-Next native safetensors checkpoint (base BF16/F16/F32 or FP8).
        if (matches!(model_type, "qwen4_moe" | "qwen4_moe_text" | "qwen4_exp" | "qwen4_exp_text")
            || arch.starts_with("Qwen4Moe")
            || arch.starts_with("Qwen4Exp"))
            && matches!(quant, "" | "fp8")
        {
            if !has_ext(dir, "safetensors") {
                return Err(format!("{label}: a Qwen4 checkpoint folder needs its .safetensors weights"));
            }
            let mut fields = vec![("path", path_json(dir))];
            if config.get("vision_config").is_some() && dir.join("preprocessor_config.json").is_file() {
                fields.push(("vision_projector", path_json(dir)));
            }
            let tag = if quant == "fp8" { "FP8 safetensors" } else { "safetensors" };
            let mut d = detected(
                Role::Llm,
                "checkpoint",
                format!("{label} — Qwen4 {tag} checkpoint ({model_type})"),
                fields,
            );
            d.architecture = Some(if model_type.is_empty() { "qwen4_moe".into() } else { model_type.into() });
            return Ok(d);
        }
        // Thinking Machines Lab Inkling-2 / Inkling-2-Mini native safetensors checkpoint.
        if matches!(model_type, "inkling2" | "inkling2_loop")
            || arch.starts_with("Inkling2")
        {
            if !has_ext(dir, "safetensors") {
                return Err(format!("{label}: an Inkling-2 checkpoint folder needs its .safetensors weights"));
            }
            let mut fields = vec![("path", path_json(dir))];
            if config.get("vision_config").is_some() {
                fields.push(("vision_projector", path_json(dir)));
            }
            let mut d = detected(
                Role::Llm,
                "checkpoint",
                format!("{label} — Inkling-2 safetensors checkpoint ({model_type})"),
                fields,
            );
            d.architecture = Some(if model_type.is_empty() { "inkling2_loop".into() } else { model_type.into() });
            return Ok(d);
        }
        // Ming-Image (e.g. inclusionAI/Ming-Image-0.2-Design): self-contained design image generation/editing folder.
        if model_type == "bailingmm_moe_v2_lite" {
            for part in ["mllm", "connector", "mlp", "transformer", "vae", "scheduler"] {
                if !dir.join(part).is_dir() {
                    return Err(format!("{label}: a Ming-Image folder needs its {part}/ folder"));
                }
            }
            if dir.join("byt5").exists() {
                return Err(format!("{label}: Ming-Image checkpoints with byt5/ are not supported"));
            }
            if let Some(tr_cfg) = std::fs::read(dir.join("transformer").join("config.json"))
                .ok()
                .and_then(|b| Json::parse(&b).ok())
            {
                let pad_mode = tr_cfg.get("alignment_padding_mode").and_then(Json::as_str);
                let multi_frame = tr_cfg.get("multi_frame_output").and_then(Json::as_bool);
                if pad_mode.is_some_and(|m| m != "zero_masked") || multi_frame == Some(true) {
                    return Err(format!(
                        "{label}: unsupported Ming-Image variant (only generation_edit checkpoints with zero_masked padding and multi_frame_output=false are supported)"
                    ));
                }
            }
            return Ok(detected(
                Role::Image { architecture: "ming-image" },
                "safetensors",
                format!("Ming-Image: visual design generation and editing with native RGBA output (MIT) ({label})"),
                vec![
                    ("architecture", Json::str("ming-image")),
                    ("base", path_json(dir)),
                    ("steps", Json::Int(12)),
                    ("cfg", Json::Num(1.0)),
                ],
            ));
        }
        // MiniMax Music 3: the whole pipeline in one folder.
        if model_type == "minimax_music3" {
            for part in ["language_model", "rvq_depth_decoder", "condition_encoder", "transformer", "vocoder", "tokenizer"] {
                if !dir.join(part).is_dir() {
                    return Err(format!("{label}: a MiniMax Music 3 folder needs its {part}/ folder"));
                }
            }
            return Ok(detected(Role::Component { kind: "music_model" }, "safetensors", format!("MiniMax Music 3: songs from lyrics and a description ({label})"), vec![("path", path_json(dir))]));
        }
        // Breeze TTS 2: described and saved voices from one folder.
        if model_type == "breeze" {
            if !dir.join("audio_tokenizer").join("model.safetensors").is_file() {
                return Err(format!("{label}: a Breeze TTS 2 folder needs its audio_tokenizer/ folder"));
            }
            return Ok(detected(Role::Component { kind: "speech_breeze" }, "safetensors", format!("Breeze TTS 2: speaks in described and saved voices; research and non-commercial use only ({label})"), vec![("breeze", path_json(dir))]));
        }
        // Qwen3-TTS: VoiceDesign speaks in voices described in words; Base
        // speaks in saved voices. One speech model pairs the two.
        if model_type == "qwen3_tts" {
            let (kind, field, what) = match str_or(&config, "tts_model_type", "") {
                "voice_design" => ("speech_design", "design", "VoiceDesign: speaks in any voice you describe"),
                "base" => ("speech_base", "base", "Base: speaks in saved voices"),
                other => return Err(format!("{label}: Qwen3-TTS {other} models are not supported; use VoiceDesign or Base")),
            };
            if !dir.join("speech_tokenizer").join("model.safetensors").is_file() {
                return Err(format!("{label}: a Qwen3-TTS folder needs its speech_tokenizer/ folder"));
            }
            return Ok(detected(Role::Component { kind }, "safetensors", format!("Qwen3-TTS {what} ({label})"), vec![(field, path_json(dir))]));
        }
        // DINOv3: the image encoder Pixal3D reads pictures with (ViT-L/16 only).
        if model_type == "dinov3_vit" {
            let (width, patch) = (config.get("hidden_size").and_then(Json::as_i64).unwrap_or(0), config.get("patch_size").and_then(Json::as_i64).unwrap_or(0));
            if (width, patch) != (1024, 16) {
                return Err(format!("{label}: DINOv3 with width {width} and patch {patch}; 3D models need DINOv3 ViT-L/16 (dinov3-vitl16)"));
            }
            // The names oaiy-media loads it from.
            if !["model.safetensors", "pytorch_model.safetensors"].iter().any(|f| dir.join(f).is_file()) {
                return Err(format!("{label}: a DINOv3 folder needs its model.safetensors"));
            }
            return Ok(detected(Role::Component { kind: "model3d_dino" }, "safetensors", "DINOv3 ViT-L/16: the image encoder 3D models need (Meta's DINOv3 License)".into(), vec![("dino", path_json(dir))]));
        }
        // MOSS-Image's transformer alone (its folder in MOSS-Image's)
        if str_or(&config, "_class_name", "") == "MOSSImageTransformer" && has_ext(dir, "safetensors") {
            let mut d = detected(Role::Image { architecture: "moss-image" }, "diffusers",
                format!("MOSS-Image transformer; pictures from text, tags or JSON layouts (Apache-2.0) ({label})"),
                vec![("architecture", Json::str("moss-image")), ("transformer", path_json(dir))]);
            d.missing.extend(["text_encoder", "vae"].into_iter().map(String::from));
            return Ok(d);
        }
        // Qwen3.5-9B (4,096 wide): MOSS-Image's text encoder (its own text_encoder folder, or Qwen's release)
        let width = config.get("text_config").unwrap_or(&config).get("hidden_size").and_then(Json::as_i64);
        if model_type.starts_with("qwen3_5") && !model_type.contains("moe") && width == Some(4096) && has_ext(dir, "safetensors") {
            return Ok(detected(Role::Component { kind: "moss_text_encoder" }, "safetensors", format!("Qwen3.5-9B text encoder for MOSS-Image ({label})"), vec![("text_encoder", path_json(dir))]));
        }
        // Qwen3-VL text encoder (8B/4B)
        // (the 4B, 2,560 wide, is FLUX 3 Image Klein's; Qwen Image's is the 8B)
        if model_type == "qwen3_vl" && has_ext(dir, "safetensors") && config.get("text_config").and_then(|t| t.get("hidden_size")).and_then(Json::as_i64) == Some(2560) {
            if !dir.join("tokenizer.json").is_file() {
                return Err(format!("{label}: a Qwen3-VL-4B folder needs its tokenizer.json"));
            }
            return Ok(detected(Role::Component { kind: "flux3_text_encoder" }, "safetensors", format!("Qwen3-VL-4B text encoder for FLUX 3 Image Klein ({label})"), vec![("text_encoder", path_json(dir))]));
        }
        if model_type == "qwen3_vl" && has_ext(dir, "safetensors") {
            return Ok(detected(Role::Component { kind: "text_encoder" }, "safetensors", format!("Qwen3-VL text encoder folder ({label})"), vec![("text_encoder", path_json(dir))]));
        }
    }
    if let Some(g) = first_with_ext(dir, "gguf") {
        // A folder of GGUF shards (or one GGUF and its projector).
        let mut d = gguf_file(&g)?;
        if d.fields.iter().any(|(k, _)| k == "lora") {
            // (its adapter is in the folder too: the model is the file, and the folder no one file's name)
            return Ok(d);
        }
        if d.role == Role::Llm {
            d.fields = vec![("path".into(), path_json(dir))];
            if let Some(proj) = std::fs::read_dir(dir).ok().into_iter().flatten().flatten().map(|e| e.path())
                .find(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) && p.file_name().is_some_and(|n| n.to_string_lossy().to_ascii_lowercase().contains("mmproj")))
            {
                d.fields.push(("vision_projector".into(), path_json(&proj)));
            }
        }
        return Ok(d);
    }
    if let Some(s) = first_with_ext(dir, "safetensors") {
        return safetensors_file(&s);
    }
    Err(format!("{label}: no model files OAIY recognises in this folder"))
}

/// Whether the language model at `model` (its GGUF, or the folder of it) hears and speaks itself: the files it does so
/// with are beside it, as the engine looks for them (`oaiy-llm-server`'s `omni::live::Parts`).
pub fn speaks(model: &Path) -> bool {
    let folder = if model.is_dir() { model } else { model.parent().unwrap_or(Path::new(".")) };
    let has = |sub: &str, part: &str| {
        std::fs::read_dir(folder.join(sub)).ok().into_iter().flatten().flatten().any(|e| {
            let name = e.file_name().to_string_lossy().to_ascii_lowercase();
            name.ends_with(".gguf") && name.contains(part)
        })
    };
    has("audio", "audio") && has("tts", "-tts-") && folder.join("token2wav-gguf").is_dir()
}

fn has_ext(dir: &Path, ext: &str) -> bool {
    first_with_ext(dir, ext).is_some()
}

/// The first file with `ext` (sorted, so shard 1 of N comes first).
fn first_with_ext(dir: &Path, ext: &str) -> Option<PathBuf> {
    let mut files: Vec<_> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext))
            && !p.file_name().is_some_and(|n| n.to_string_lossy().to_ascii_lowercase().contains("mmproj")))
        .collect();
    files.sort();
    // (a LoRA adapter is not the model it lies beside, though its name may sort first)
    if ext == "gguf" && files.len() > 1 && files.len() <= 24 {
        if let Some(model) = files.iter().find(|p| stem(p).contains("-of-") || gguf_adapter_for(p).is_none()) {
            return Some(model.clone());
        }
    }
    files.into_iter().next()
}

fn stem(path: &Path) -> String {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    match name.rsplit_once('.') {
        Some((s, ext)) if !s.is_empty() && ext.len() <= 12 && !path.is_dir() => s.to_string(),
        _ => name,
    }
}

/// A configuration name from a file name: lowercase, `-` between words, short.
pub fn model_name(path: &Path) -> String {
    let mut out = String::new();
    for c in stem(path).chars() {
        if c.is_ascii_alphanumeric() || c == '.' {
            out.push(c.to_ascii_lowercase());
        } else if !out.ends_with('-') {
            out.push('-');
        }
    }
    let trimmed: String = out.trim_matches('-').chars().take(48).collect();
    if trimmed.is_empty() { "model".into() } else { trimmed.trim_end_matches('-').to_string() }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    struct Tmp(PathBuf);
    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn tmp(tag: &str) -> Tmp {
        let d = std::env::temp_dir().join(format!("oaiy-studio-detect-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Tmp(d)
    }

    fn safetensors(path: &Path, header: &str) {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn a_pasted_path_is_read_with_its_quotes_or_without() {
        let bare = PathBuf::from("models/a model.gguf");
        for raw in ["models/a model.gguf", "  models/a model.gguf\n", "\"models/a model.gguf\"", " \"models/a model.gguf\" ", "'models/a model.gguf'"] {
            assert_eq!(given_path(raw), bare, "{raw:?}");
        }
        // One quote alone is part of a name where a system allows it.
        assert_eq!(given_path("it's"), PathBuf::from("it's"));
        assert_eq!(given_path("\""), PathBuf::from("\""));
        // A file that is there is recognised, or refused for what it is and not for its quotes.
        let dir = tmp("quoted");
        let file = dir.0.join("weights.bin");
        std::fs::write(&file, b"x").unwrap();
        assert!(detect(&given_path(&format!("\"{}\"", file.display()))).unwrap_err().contains("pickled"));
    }

    #[test]
    fn klein_and_its_components_are_distinct_from_qwen_image_and_turbo() {
        let tensor=|name:&str,shape:&[i64]| (name.to_owned(),Json::obj([("shape",Json::Arr(shape.iter().map(|n|Json::Int(*n)).collect()))]));
        let classify=|fields:Vec<(String,Json)>| {
            let h=Header {tensors:fields.iter().map(|(n,v)|(n.clone(),v.get("shape").unwrap().as_array().unwrap().iter().map(|x|x.as_i64().unwrap()).collect())).collect(),metadata:Json::Null};
            classify_header(&h,Path::new("model.safetensors"),"safetensors").unwrap()
        };
        let d=classify(vec![tensor("img_in.weight",&[3072,128]),tensor("txt_in.weight",&[3072,7680]),tensor("double_blocks.4.img_attn.qkv.weight",&[9216,3072]),tensor("single_blocks.19.linear1.weight",&[27648,3072])]);
        assert!(matches!(d.role,Role::Image {architecture:"flux2-klein-4b"}));
        assert_eq!(classify(vec![tensor("model.embed_tokens.weight",&[151936,2560]),tensor("model.layers.0.self_attn.q_proj.weight",&[4096,2560])]).kind(),"klein_text_encoder");
        assert_eq!(classify(vec![tensor("bn.running_mean",&[128]),tensor("decoder.conv_in.weight",&[512,32,3,3])]).kind(),"flux2_vae");
        // FLUX 3 Image Klein's (ComfyUI's file prefixes its names): distilled where it embeds a step's target time
        let flux3=|more:Vec<(String,Json)>| classify([tensor("model.diffusion_model.emb_in.image.weight",&[3072,128]),tensor("model.diffusion_model.txt_in.weight",&[3072,20480]),tensor("model.diffusion_model.single_blocks.27.q_proj.weight",&[3072,3072])].into_iter().chain(more).collect());
        let (distilled,base)=(flux3(vec![tensor("model.diffusion_model.ref_time_in.in_layer.weight",&[3072,256])]),flux3(vec![]));
        assert!(matches!(distilled.role,Role::Image {architecture:"flux3-klein"}) && matches!(base.role,Role::Image {architecture:"flux3-klein"}));
        assert!(distilled.summary.contains("distilled") && base.summary.contains("base"), "{} / {}", distilled.summary, base.summary);
        assert_eq!(distilled.missing,["text_encoder","vae"]);
        let h=Header {tensors:vec![("diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight".into(),vec![32,3072])],metadata:Json::obj([("ss_base_model_version",Json::str("flux2_klein_4b"))])};
        let d=classify_header(&h,Path::new("style.safetensors"),"safetensors").unwrap();
        assert_eq!(d.kind(),"klein_lora");
        assert!(!d.fields.iter().any(|(k,_)|k=="adapter"));
        // FLUX 3 Image Klein's LoRAs: BFL's names (as ComfyUI and ai-toolkit keep them), diffusers', or only its shared blocks
        for (name,meta) in [("diffusion_model.content_mode_blocks.image.0.q_proj.lora_A.weight",Json::Null),("transformer.mode_blocks.image.0.attn.to_q.lora_A.weight",Json::Null),
            ("transformer.single_transformer_blocks.3.ff.linear_in.lora_A.weight",Json::Null),("single_blocks.3.q_proj.lora_down.weight",Json::Null),
            ("diffusion_model.something.lora_A.weight",Json::obj([("ss_base_model_version",Json::str("flux3"))]))] {
            let h=Header {tensors:vec![(name.into(),vec![16,3072])],metadata:meta};
            let d=classify_header(&h,Path::new("tarot.safetensors"),"safetensors").unwrap();
            assert_eq!(d.kind(),"flux3_lora","{name}");
            assert!(d.fields.iter().any(|(k,_)|k=="loras"));
        }
        // (FLUX.2's diffusers names are not FLUX 3's)
        let h=Header {tensors:vec![("transformer.single_transformer_blocks.0.attn.to_qkv_mlp_proj.lora_A.weight".into(),vec![16,3072])],metadata:Json::Null};
        assert_eq!(classify_header(&h,Path::new("other.safetensors"),"safetensors").unwrap().kind(),"adapter");
    }

    /// A Qwen3-VL folder is FLUX 3 Image Klein's text encoder where it is the 4B (2,560 wide), Qwen Image's where not.
    #[test]
    fn qwen3_vl_4b_is_flux3s_text_encoder() {
        let d = tmp("qwen3vl");
        for (width, kind) in [(2560, "flux3_text_encoder"), (4096, "text_encoder")] {
            let dir = d.0.join(format!("qwen3vl-{width}"));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("config.json"), format!(r#"{{"model_type":"qwen3_vl","text_config":{{"hidden_size":{width}}}}}"#)).unwrap();
            std::fs::write(dir.join("tokenizer.json"), "{}").unwrap();
            safetensors(&dir.join("model.safetensors"), r#"{"model.language_model.norm.weight":{"dtype":"BF16","shape":[8],"data_offsets":[0,16]}}"#);
            assert_eq!(detect(&dir).unwrap().kind(), kind);
        }
    }

    pub fn gguf(path: &Path, kv: &[(&str, &str)], tensors: &[&str]) {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend((kv.len() as u64 + 1).to_le_bytes());
        let s = |b: &mut Vec<u8>, s: &str| {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes());
        };
        for (k, v) in kv {
            s(&mut b, k);
            b.extend(8u32.to_le_bytes());
            s(&mut b, v);
        }
        // An array of strings, as a tokenizer vocabulary is stored: skipped.
        s(&mut b, "tokenizer.ggml.tokens");
        b.extend(9u32.to_le_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        s(&mut b, "a");
        s(&mut b, "b");
        for t in tensors {
            s(&mut b, t);
            b.extend(2u32.to_le_bytes());
            b.extend([0u8; 16 + 12]);
        }
        std::fs::write(path, b).unwrap();
    }

    #[test]
    fn gguf_llms_projectors_and_image_transformers_are_told_apart() {
        let d = tmp("gguf");
        let llm = d.0.join("Qwen3-8B-Q4_K_M.gguf");
        gguf(&llm, &[("general.architecture", "qwen3"), ("general.name", "Qwen3 8B")], &["token_embd.weight"]);
        let r = detect(&llm).unwrap();
        assert_eq!(r.role, Role::Llm);
        assert!(r.summary.contains("qwen3"));
        // Its architecture and tensor types, for a caller deciding whether the engine runs it.
        assert_eq!(r.architecture.as_deref(), Some("qwen3"));
        assert_eq!(r.to_json().get("architecture").and_then(Json::as_str), Some("qwen3"));
        assert_eq!(r.tensor_types, vec!["F32".to_string()], "the test writer's tensors are type 0");
        assert_eq!(r.experts, None);
        let proj = d.0.join("mmproj-F16.gguf");
        gguf(&proj, &[("general.architecture", "clip"), ("general.type", "mmproj")], &[]);
        assert_eq!(detect(&proj).unwrap().kind(), "vision_projector");
        assert_eq!(detect(&proj).unwrap().to_json().get("architecture"), Some(&Json::Null));
        let first = d.0.join("qwen-image-2512-Q6_K.gguf");
        gguf(&first, &[("general.architecture", "qwen_image")], &["img_in.weight", "transformer_blocks.0.attn.add_k_proj.weight"]);
        assert!(detect(&first).unwrap_err().contains("Qwen Image 2.1"), "the first Qwen-Image is not taken for 2.1");
        let image = d.0.join("qwen-image-Q4.gguf");
        gguf(&image, &[("general.architecture", "qwen_image21")], &["img_in.weight"]);
        let r = detect(&image).unwrap();
        assert_eq!(r.role, Role::Image { architecture: "qwen-image" });
        assert_eq!(r.missing, vec!["base".to_string()]);
        // Qwen Image 2.1 Turbo (AtomicChat's GGUFs): the distilled checkpoint, and its text encoder, a Qwen3-VL whose
        // file says what it is for (another Qwen3-VL GGUF is a chat model).
        let turbo = d.0.join("Qwen-Image-2.1-Turbo-AD-Q4_K.gguf");
        gguf(&turbo, &[], &["model.diffusion_model.img_in.weight"]);
        let r = detect(&turbo).unwrap();
        assert_eq!(r.role, Role::Image { architecture: "qwen-image" });
        assert!(r.fields.iter().any(|(k, v)| k == "distilled" && *v == Json::Bool(true)), "{:?}", r.fields);
        assert!(r.summary.contains("Turbo"), "{}", r.summary);
        assert!(!detect(&image).unwrap().fields.iter().any(|(k, _)| k == "distilled"));
        let encoder = d.0.join("Qwen-Image-2.1-Turbo-TextEncoder-Q4_K.gguf");
        gguf(&encoder, &[("general.architecture", "qwen3vl")], &["token_embd.weight"]);
        assert_eq!(detect(&encoder).unwrap().kind(), "text_encoder");
        let chat = d.0.join("Qwen3-VL-8B-Instruct-Q4_K_M.gguf");
        gguf(&chat, &[("general.architecture", "qwen3vl")], &["token_embd.weight"]);
        assert_eq!(detect(&chat).unwrap().role, Role::Llm);
        for f in [&turbo, &encoder, &chat] {
            std::fs::remove_file(f).unwrap();
        }
        // A model published as a base and a LoRA of its own: the adapter is no model, and the base (picked as its file or
        // as the folder, where the adapter sorts first) comes with it and with the projector.
        let set = tmp("gguf-set");
        let (base, lora, eyes) = (set.0.join("kite-base-Q4_K_M.gguf"), set.0.join("kite-adapter-f32.gguf"), set.0.join("mmproj-kite-f16.gguf"));
        gguf(&base, &[("general.architecture", "qwen35")], &["token_embd.weight"]);
        gguf(&lora, &[("general.architecture", "qwen35"), ("general.type", "adapter"), ("adapter.type", "lora")], &["blk.0.attn_gate.weight.lora_a"]);
        gguf(&eyes, &[("general.architecture", "clip")], &[]);
        assert_eq!((detect(&lora).unwrap().kind(), detect(&lora).unwrap().architecture.as_deref()), ("llm_adapter", Some("qwen35")));
        for picked in [&base, &set.0] {
            let r = detect(picked).unwrap();
            let at = |k: &str| r.fields.iter().find(|(f, _)| f == k).and_then(|(_, v)| v.as_str()).unwrap_or("").to_string();
            assert_eq!(r.role, Role::Llm);
            assert!(at("path").ends_with("kite-base-Q4_K_M.gguf") && at("lora").ends_with("kite-adapter-f32.gguf") && at("vision_projector").ends_with("mmproj-kite-f16.gguf"), "{:?}", r.fields);
        }
        // Another model's file in the folder is given neither.
        let other = set.0.join("Qwen3.5-9B-Q4_K_M.gguf");
        gguf(&other, &[("general.architecture", "qwen35")], &["token_embd.weight"]);
        assert!(!detect(&other).unwrap().fields.iter().any(|(k, _)| k == "lora"));
        // The folder holding the LLM (and its projector) is the LLM, projector attached.
        std::fs::remove_file(&image).unwrap();
        let folder = detect(&d.0).unwrap();
        assert_eq!(folder.role, Role::Llm);
        assert!(folder.fields.iter().any(|(k, _)| k == "vision_projector"));
        assert_eq!(model_name(&llm), "qwen3-8b-q4-k-m");
    }

    #[test]
    fn safetensors_headers_decide_the_role() {
        let d = tmp("st");
        let cases = [
            ("sdxl.safetensors", r#"{"__metadata__":{"modelspec.architecture":"stable-diffusion-xl-v1-base"},"model.diffusion_model.input_blocks.0.0.weight":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}"#, "image"),
            ("ltx.safetensors", r#"{"__metadata__":{"model_version":"2.3.0","config":"{\"transformer\":{},\"vae\":{}}"},"transformer_blocks.0.x":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#, "video"),
            ("vae.safetensors", r#"{"__metadata__":{"model_version":"2.5.0","config":"{\"vae\":{}}"},"decoder.conv_in.conv.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#, "vae"),
            ("lora.safetensors", r#"{"transformer.img_in.lora_A.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#, "adapter"),
            ("qwen.safetensors", r#"{"img_in.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"transformer_blocks.0.attn.to_q.weight":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]}}"#, "image"),
            ("te.safetensors", r#"{"model.embed_tokens.weight":{"dtype":"BF16","shape":[151936,4096],"data_offsets":[0,2]},"model.layers.0.self_attn.q_proj.weight":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]}}"#, "text_encoder"),
            ("gemma.safetensors", r#"{"model.embed_tokens.weight":{"dtype":"BF16","shape":[262208,3840],"data_offsets":[0,2]},"model.layers.0.mlp.down_proj.weight":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]}}"#, "video_text_encoder"),
        ];
        for (name, header, kind) in cases {
            let p = d.0.join(name);
            safetensors(&p, header);
            assert_eq!(detect(&p).unwrap().kind(), kind, "{name}");
        }
        let ltx = detect(&d.0.join("ltx.safetensors")).unwrap();
        assert_eq!(ltx.role, Role::Video { family: "ltx-2.3" });
        assert!(ltx.fields.iter().any(|(k, _)| k == "vae"));
        assert!(ltx.missing.contains(&"tokenizer".to_string()));
        assert!(!ltx.fields.iter().any(|(k, _)| k == "audio_vae"), "no audio parts, no audio VAE");
        // An LTX 2.3 release with its audio VAE and vocoder is its own audio VAE too.
        let av = d.0.join("ltx-av.safetensors");
        safetensors(&av, r#"{"__metadata__":{"model_version":"2.3.0","config":"{\"transformer\":{},\"vae\":{}}"},"transformer_blocks.0.x":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"audio_vae.decoder.conv_in.conv.bias":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]},"vocoder.bwe_generator.conv_pre.weight":{"dtype":"BF16","shape":[1],"data_offsets":[4,6]}}"#);
        let r = detect(&av).unwrap();
        assert!(r.fields.iter().any(|(k, v)| k == "audio_vae" && v.as_str().is_some_and(|s| s.ends_with("ltx-av.safetensors"))));
        let bin = d.0.join("model.bin");
        std::fs::write(&bin, b"x").unwrap();
        assert!(detect(&bin).unwrap_err().contains("pickled"));
        std::fs::write(d.0.join("junk.safetensors"), b"\xff\xff\xff\xff\xff\xff\xff\xff").unwrap();
        assert!(detect(&d.0.join("junk.safetensors")).is_err());
    }

    #[test]
    fn folders_and_tokenizers_are_recognised() {
        let d = tmp("dirs");
        let pipeline = d.0.join("Qwen-Image");
        std::fs::create_dir_all(pipeline.join("transformer")).unwrap();
        std::fs::write(pipeline.join("model_index.json"), r#"{"_class_name":"QwenImage21Pipeline"}"#).unwrap();
        assert_eq!(detect(&pipeline).unwrap().kind(), "image_base");
        safetensors(&pipeline.join("transformer").join("a.safetensors"), "{}");
        let r = detect(&pipeline).unwrap();
        assert_eq!(r.role, Role::Image { architecture: "qwen-image" });
        assert!(r.fields.iter().any(|(k, _)| k == "safetensors_transformer"));
        let exl3 = d.0.join("orca");
        std::fs::create_dir_all(&exl3).unwrap();
        std::fs::write(exl3.join("config.json"), r#"{"quantization_config":{"quant_method":"exl3"},"architectures":["Qwen3ForCausalLM"]}"#).unwrap();
        assert_eq!(detect(&exl3).unwrap().role, Role::Llm);
        assert!(!detect(&exl3).unwrap().fields.iter().any(|(k, _)| k == "vision_projector"));
        std::fs::write(exl3.join("config.json"), r#"{"quantization_config":{"quant_method":"exl3"},"architectures":["Qwen3_5ForConditionalGeneration"],"vision_config":{}}"#).unwrap();
        std::fs::write(exl3.join("preprocessor_config.json"), "{}").unwrap();
        assert!(detect(&exl3).unwrap().fields.iter().any(|(k, _)| k == "vision_projector"));
        let tok = d.0.join("tokenizer.json");
        std::fs::write(&tok, r#"{"added_tokens":[{"content":"<|startoftext|>"}]}"#).unwrap();
        assert_eq!(detect(&tok).unwrap().kind(), "clip_tokenizer");
    }

    #[test]
    fn pixal3d_its_image_encoder_and_naf_are_recognised() {
        let d = tmp("3d");
        let field = |r: &Detected, k: &str| r.fields.iter().find(|(f, _)| f == k).and_then(|(_, v)| v.as_str().map(String::from));
        // Pixal3D: pipeline.json and its checkpoints; the pipeline.json itself stands for the folder.
        let pixal = d.0.join("Pixal3D");
        std::fs::create_dir_all(&pixal).unwrap();
        std::fs::write(pixal.join("pipeline.json"), r#"{"name":"Trellis2ImageTo3DPipeline","args":{"models":{}}}"#).unwrap();
        assert!(detect(&pixal).unwrap_err().contains("ckpts"));
        std::fs::create_dir_all(pixal.join("ckpts")).unwrap();
        for p in [pixal.clone(), pixal.join("pipeline.json")] {
            let r = detect(&p).unwrap();
            assert_eq!(r.kind(), "model3d");
            assert!(r.summary.starts_with("Pixal3D"), "{}", r.summary);
            assert!(field(&r, "path").unwrap().ends_with("Pixal3D"));
            assert_eq!(r.missing, vec!["dino".to_string(), "naf".to_string()]);
        }
        std::fs::write(pixal.join("pipeline.json"), r#"{"name":"SomeOtherPipeline"}"#).unwrap();
        assert!(detect(&pixal).is_err());
        // DINOv3 ViT-L/16, as transformers lays it out; other sizes are refused.
        let dino = d.0.join("dinov3-vitl16");
        std::fs::create_dir_all(&dino).unwrap();
        std::fs::write(dino.join("config.json"), r#"{"architectures":["DINOv3ViTModel"],"model_type":"dinov3_vit","hidden_size":1024,"patch_size":16}"#).unwrap();
        safetensors(&dino.join("model.safetensors"), r#"{"embeddings.patch_embeddings.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#);
        let r = detect(&dino).unwrap();
        assert_eq!(r.kind(), "model3d_dino");
        assert!(field(&r, "dino").unwrap().ends_with("dinov3-vitl16"));
        assert_eq!(detect(&dino.join("config.json")).unwrap().kind(), "model3d_dino");
        std::fs::rename(dino.join("model.safetensors"), dino.join("weights.safetensors")).unwrap();
        assert!(detect(&dino).unwrap_err().contains("model.safetensors"), "the worker loads model.safetensors only");
        std::fs::rename(dino.join("weights.safetensors"), dino.join("model.safetensors")).unwrap();
        std::fs::write(dino.join("config.json"), r#"{"model_type":"dinov3_vit","hidden_size":384,"patch_size":16}"#).unwrap();
        assert!(detect(&dino).unwrap_err().contains("ViT-L/16"));
        // NAF: its release weights, or the folder holding them. Other .pth files stay refused.
        let naf = d.0.join("NAF");
        std::fs::create_dir_all(&naf).unwrap();
        std::fs::write(naf.join("naf_release.pth"), b"PK\x03\x04").unwrap();
        for p in [naf.join("naf_release.pth"), naf.clone()] {
            let r = detect(&p).unwrap();
            assert_eq!(r.kind(), "model3d_naf");
            assert!(field(&r, "naf").unwrap().ends_with("naf_release.pth"));
        }
        std::fs::write(naf.join("other.pth"), b"PK\x03\x04").unwrap();
        assert!(detect(&naf.join("other.pth")).unwrap_err().contains("pickled"));
        // BiRefNet (its own weights MIT; RMBG-2.0's said to be non-commercial), and Real-ESRGAN's weights.
        let birefnet = d.0.join("BiRefNet");
        std::fs::create_dir_all(&birefnet).unwrap();
        std::fs::write(birefnet.join("config.json"), r#"{"_name_or_path":"ZhengPeng7/BiRefNet","architectures":["BiRefNet"]}"#).unwrap();
        assert!(detect(&birefnet).unwrap_err().contains("model.safetensors"));
        safetensors(&birefnet.join("model.safetensors"), r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#);
        let r = detect(&birefnet).unwrap();
        assert_eq!((r.kind(), r.summary.contains("(MIT)")), ("model3d_matte", true));
        assert!(field(&r, "matte").unwrap().ends_with("BiRefNet"));
        std::fs::write(birefnet.join("config.json"), r#"{"_name_or_path":"briaai/RMBG-2.0","architectures":["BiRefNet"]}"#).unwrap();
        assert!(detect(&birefnet).unwrap().summary.contains("non-commercial"));
        let esrgan = d.0.join("Real-ESRGAN");
        std::fs::create_dir_all(&esrgan).unwrap();
        std::fs::write(esrgan.join("RealESRGAN_x4plus.pth"), b"PK\x03\x04").unwrap();
        for p in [esrgan.join("RealESRGAN_x4plus.pth"), esrgan.clone()] {
            let r = detect(&p).unwrap();
            assert_eq!(r.kind(), "model3d_upscaler");
            assert!(field(&r, "upscaler").unwrap().ends_with("RealESRGAN_x4plus.pth"));
        }
    }

    #[test]
    fn a_quantized_ltx_release_folder_picks_the_parts_oaiy_runs() {
        let d = tmp("ltx-folder");
        let root = d.0.join("LTX-2.5-finetune");
        for sub in ["diffusion_models", "text_encoders", "vae"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        let t = |name: &str, dtype: &str| format!(r#""{name}":{{"dtype":"{dtype}","shape":[1],"data_offsets":[0,1]}}"#);
        // A bare-named fp8 transformer with its scales.
        safetensors(&root.join("diffusion_models").join("ltx25-fp8_scaled.safetensors"), &format!(
            r#"{{"__metadata__":{{"model_version":"2.5.0","config":"{{\"transformer\":{{}}}}"}},{},{}}}"#,
            t("transformer_blocks.0.attn1.to_q.weight", "F8_E4M3"), t("transformer_blocks.0.attn1.to_q.weight_scale", "F32")));
        // An int8 Gemma 4 without its gemma_config, known by tokenizer and projection.
        let gemma = root.join("text_encoders").join("gemma4-int8.safetensors");
        safetensors(&gemma, &format!("{{{},{},{}}}", t("tokenizer_json", "U8"), t("text_embedding_projection.video_aggregate_embed.weight", "I8"), t("model.layers.0.mlp.down_proj.weight", "I8")));
        assert_eq!(detect(&gemma).unwrap().kind(), "video_text_encoder");
        // Sorted first in vae/: the audio VAE, then the release's own video VAE (its diffusion decoder).
        let audio = root.join("vae").join("a_audio_vae.safetensors");
        safetensors(&audio, &format!(r#"{{"__metadata__":{{"model_version":"2.5.0","config":"{{\"audio_vae\":{{}}}}"}},{},{}}}"#,
            t("audio_vae.decoder.conv_in.conv.bias", "BF16"), t("vocoder.bwe_generator.conv_pre.weight", "BF16")));
        assert_eq!(detect(&audio).unwrap().kind(), "audio_vae");
        let diffusion = root.join("vae").join("b_video_vae.safetensors");
        safetensors(&diffusion, &format!(r#"{{"__metadata__":{{"model_version":"2.5.0","config":"{{\"vae\":{{\"_class_name\":\"CausalDiffusionVAE\"}}}}"}},{},{}}}"#, t("decoder.conv_in.weight", "BF16"), t("decoder.diff_blocks.0.x", "BF16")));
        let d = detect(&diffusion).unwrap();
        assert!(d.kind() == "vae" && d.summary.contains("diffusion decoder"), "{}", d.summary);
        let r = detect(&root).unwrap();
        assert_eq!(r.role, Role::Video { family: "ltx-2.5" });
        let field = |k: &str| r.fields.iter().find(|(f, _)| f == k).map(|(_, v)| v.as_str().unwrap_or("").to_string());
        assert!(field("text_encoder").unwrap().ends_with("gemma4-int8.safetensors"));
        assert!(field("audio_vae").unwrap().ends_with("a_audio_vae.safetensors"));
        assert!(field("vae").unwrap().ends_with("b_video_vae.safetensors"), "the release's own video VAE");
        assert!(r.missing.is_empty(), "{:?}", r.missing);
    }

    #[test]
    fn the_age_checks_two_files_are_recognised() {
        let d = tmp("faceage");
        let value = |r: &Detected, key: &str| r.fields.iter().find(|(k, _)| k == key).and_then(|(_, v)| v.as_str()).unwrap_or("").to_string();
        // MiVOLO v2 as iitolstykh/mivolo_v2 lays it out: its folder, or its weights.
        let mivolo = d.0.join("MiVOLO-v2");
        std::fs::create_dir_all(&mivolo).unwrap();
        std::fs::write(mivolo.join("config.json"), r#"{"architectures":["MiVOLOForImageClassification"],"model_type":"mivolo"}"#).unwrap();
        assert!(detect(&mivolo).unwrap_err().contains("model.safetensors"));
        safetensors(&mivolo.join("model.safetensors"), r#"{"mivolo.model.head.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#);
        for p in [mivolo.clone(), mivolo.join("model.safetensors"), mivolo.join("config.json")] {
            let r = detect(&p).unwrap();
            assert_eq!(r.kind(), "faceage_model");
            assert!(value(&r, "model").ends_with("model.safetensors"));
        }
        // YuNet: its one network, or the folder holding it; no other ONNX file is taken.
        let yunet = d.0.join("YuNet");
        std::fs::create_dir_all(&yunet).unwrap();
        std::fs::write(yunet.join(YUNET_FILE), b"\x08\x06").unwrap();
        for p in [yunet.join(YUNET_FILE), yunet.clone()] {
            let r = detect(&p).unwrap();
            assert_eq!(r.kind(), "faceage_detector");
            assert!(value(&r, "detector").ends_with(YUNET_FILE));
        }
        std::fs::write(d.0.join("other.onnx"), b"\x08\x06").unwrap();
        assert!(detect(&d.0.join("other.onnx")).is_err());
    }

    #[test]
    fn minicpm_o_is_one_model_whichever_of_its_files_is_picked() {
        let d = tmp("minicpmo");
        let dir = d.0.join("MiniCPM-o-5_5-gguf");
        for sub in ["audio", "tts", "token2wav-gguf"] {
            std::fs::create_dir_all(dir.join(sub)).unwrap();
        }
        let model = dir.join("MiniCPM-o-5_5-Q4_K_M.gguf");
        gguf(&model, &[("general.architecture", "qwen35moe"), ("general.name", "Model")], &["token_embd.weight"]);
        let hearing = dir.join("audio/MiniCPM-o-5_5-audio-F16.gguf");
        gguf(&hearing, &[("general.architecture", "whisper")], &["encoder.conv1.weight", "audio_projector.linear1.weight"]);
        // Without all it speaks with, it is a language model like any other, and a part of it is not a model.
        assert!(!speaks(&model));
        assert!(detect(&hearing).unwrap_err().contains("a part of a MiniCPM-o model"));

        let talker = dir.join("tts/MiniCPM-o-5_5-tts-F16.gguf");
        gguf(&talker, &[("general.architecture", "llama")], &["emb_code.0.weight", "blk.0.attn_q.weight"]);
        let vocoder = dir.join("token2wav-gguf/causal_hift.gguf");
        gguf(&vocoder, &[("general.architecture", "causal_hift")], &[]);
        assert!(speaks(&model) && speaks(&dir));
        for picked in [&model, &dir, &hearing, &talker, &vocoder] {
            let r = detect(picked).unwrap();
            assert_eq!(r.role, Role::Llm, "{}", picked.display());
            assert_eq!(r.architecture.as_deref(), Some("qwen35moe"), "{}", picked.display());
            assert!(r.summary.contains("hears and speaks"), "{}", r.summary);
        }
        // Any other llama is still itself.
        let llama = d.0.join("llama.gguf");
        gguf(&llama, &[("general.architecture", "llama")], &["token_embd.weight"]);
        assert_eq!(detect(&llama).unwrap().architecture.as_deref(), Some("llama"));
        assert!(!speaks(&llama));
    }

    #[test]
    fn inkling2_gguf_and_safetensors_checkpoints_are_recognised() {
        let d = tmp("inkling2");
        let field = |r: &Detected, k: &str| r.fields.iter().find(|(f, _)| f == k).and_then(|(_, v)| v.as_str()).unwrap_or("").to_string();
        // GGUF + companion mmproj in a folder
        let gdir = d.0.join("Inkling-2-Mini-GGUF");
        std::fs::create_dir_all(&gdir).unwrap();
        let gfile = gdir.join("Inkling-2-Mini-IQ4_NL.gguf");
        gguf(&gfile, &[("general.architecture", "inkling2_loop"), ("general.name", "Inkling 2 Mini")], &["token_embd.weight"]);
        let mfile = gdir.join("mmproj-Inkling-2-Mini-Q8_0.gguf");
        gguf(&mfile, &[("general.architecture", "clip"), ("general.type", "mmproj")], &[]);
        let r = detect(&gfile).unwrap();
        assert_eq!(r.role, Role::Llm);
        assert_eq!(r.architecture.as_deref(), Some("inkling2_loop"));
        let rf = detect(&gdir).unwrap();
        assert_eq!(rf.role, Role::Llm);
        assert!(field(&rf, "vision_projector").ends_with("mmproj-Inkling-2-Mini-Q8_0.gguf"));

        // Native Hugging Face safetensors folder (and picking config.json or shard file directly)
        let sdir = d.0.join("Inkling-2-Mini");
        std::fs::create_dir_all(&sdir).unwrap();
        std::fs::write(
            sdir.join("config.json"),
            r#"{"architectures":["Inkling2ForConditionalGeneration"],"model_type":"inkling2_loop","vision_config":{"depth":24}}"#,
        ).unwrap();
        assert!(detect(&sdir).unwrap_err().contains(".safetensors"));
        let shard = sdir.join("model-00001-of-00001.safetensors");
        safetensors(&shard, r#"{"model.llm.attn_res.attn_queries.0":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"model.llm.layers.0.attn_sconv.weight":{"dtype":"BF16","shape":[1],"data_offsets":[4,6]}}"#);
        for p in [sdir.clone(), sdir.join("config.json"), shard] {
            let r = detect(&p).unwrap();
            assert_eq!(r.role, Role::Llm);
            assert_eq!(r.format, "checkpoint");
            assert_eq!(r.architecture.as_deref(), Some("inkling2_loop"));
            assert!(field(&r, "path").ends_with("Inkling-2-Mini"));
            assert!(field(&r, "vision_projector").ends_with("Inkling-2-Mini"));
        }
    }

    #[test]
    fn trellis2_folder_is_recognised_without_requiring_naf() {
        let d = tmp("trellis2");
        let root = d.0.join("TRELLIS.2-4B");
        std::fs::create_dir_all(root.join("ckpts")).unwrap();
        std::fs::write(
            root.join("pipeline.json"),
            r#"{"name":"Trellis2ImageTo3DPipeline","args":{"models":{"sparse_structure_flow_model":"ckpts/ss_flow_img_dit_1_3B_64_bf16"}}}"#,
        )
        .unwrap();
        std::fs::write(
            root.join("ckpts").join("ss_flow_img_dit_1_3B_64_bf16.json"),
            r#"{"name":"SparseStructureFlowModel","args":{"pe_mode":"rope","share_mod":true,"model_channels":1536}}"#,
        )
        .unwrap();
        let r = detect(&root).unwrap();
        assert_eq!(r.kind(), "model3d");
        let field = |k: &str| r.fields.iter().find(|(f, _)| f == k).and_then(|(_, v)| v.as_str()).unwrap_or("").to_string();
        assert_eq!(field("architecture"), "trellis2");
        assert_eq!(r.missing, vec!["dino".to_string()]);
    }

    #[test]
    fn qwen4_moe_gguf_bf16_and_fp8_checkpoints_are_recognised() {
        let d = tmp("qwen4-moe");
        let field = |r: &Detected, k: &str| r.fields.iter().find(|(f, _)| f == k).and_then(|(_, v)| v.as_str()).unwrap_or("").to_string();

        // GGUF file (qwen4exp architecture).
        let gfile = d.0.join("Qwen4-35B-A3B-33G.gguf");
        gguf(&gfile, &[("general.architecture", "qwen4exp"), ("general.name", "Qwen4 35B A3B")], &["token_embd.weight"]);
        let rg = detect(&gfile).unwrap();
        assert_eq!(rg.role, Role::Llm);
        assert_eq!(rg.format, "gguf");
        assert_eq!(rg.architecture.as_deref(), Some("qwen4exp"));

        // Base BF16 Hugging Face checkpoint folder (with vision tower + preprocessor_config.json).
        let bf16 = d.0.join("Qwen4-35B-A3B");
        std::fs::create_dir_all(&bf16).unwrap();
        std::fs::write(
            bf16.join("config.json"),
            r#"{"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text","num_experts":256},"vision_config":{"depth":27}}"#,
        )
        .unwrap();
        std::fs::write(bf16.join("preprocessor_config.json"), r#"{"patch_size":16}"#).unwrap();
        let shard = bf16.join("model-00001-of-00033.safetensors");
        safetensors(
            &shard,
            r#"{"model.language_model.layers.0.attn_hyper_connection.norm.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#,
        );
        for p in [bf16.clone(), bf16.join("config.json"), shard] {
            let r = detect(&p).unwrap();
            assert_eq!(r.role, Role::Llm);
            assert_eq!(r.format, "checkpoint");
            assert_eq!(r.architecture.as_deref(), Some("qwen4_moe"));
            assert!(field(&r, "path").ends_with("Qwen4-35B-A3B"));
            assert!(field(&r, "vision_projector").ends_with("Qwen4-35B-A3B"));
        }

        // FP8 checkpoint folder without preprocessor_config.json + PLE shard redirect.
        let fp8 = d.0.join("Qwen4-35B-A3B-FP8");
        std::fs::create_dir_all(&fp8).unwrap();
        std::fs::write(
            fp8.join("config.json"),
            r#"{"model_type":"qwen4_moe","quantization_config":{"quant_method":"fp8"},"text_config":{"model_type":"qwen4_moe_text","num_experts":256},"vision_config":{"depth":27}}"#,
        )
        .unwrap();
        let ple_shard = fp8.join("model-00020-of-00025.safetensors");
        safetensors(
            &ple_shard,
            r#"{"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":{"dtype":"F8_E4M3","shape":[1,1],"data_offsets":[0,1]}}"#,
        );
        for p in [fp8.clone(), ple_shard] {
            let r = detect(&p).unwrap();
            assert_eq!(r.role, Role::Llm);
            assert_eq!(r.format, "checkpoint");
            assert_eq!(r.architecture.as_deref(), Some("qwen4_moe"));
            assert!(field(&r, "path").ends_with("Qwen4-35B-A3B-FP8"));
            assert!(field(&r, "vision_projector").is_empty(), "vision requires preprocessor_config.json");
        }

        // Pure expert shard without attn_hyper_connection or ple_embedding still redirects via sibling config.json.
        let exp_shard = bf16.join("model-00010-of-00033.safetensors");
        safetensors(
            &exp_shard,
            r#"{"model.language_model.layers.5.mlp.experts.gate_up_proj":{"dtype":"BF16","shape":[1,2,1],"data_offsets":[0,4]}}"#,
        );
        let re = detect(&exp_shard).unwrap();
        assert_eq!(re.role, Role::Llm);
        assert_eq!(re.format, "checkpoint");
        assert!(field(&re, "path").ends_with("Qwen4-35B-A3B"));
    }

    #[test]
    fn unlimited_svg_folder_and_shard_are_recognised() {
        let d = tmp("unlimited-svg");
        let dir = d.0.join("Unlimited-SVG");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"architectures":["UnlimitedSVGForCausalLM","DeepseekOCRForCausalLM"],"model_type":"deepseek_vl_v2","language_config":{"use_mla":false,"hidden_size":1280}}"#,
        )
        .unwrap();
        assert!(detect(&dir).unwrap_err().contains(".safetensors"));
        let shard = dir.join("model-00001-of-000001.safetensors");
        safetensors(
            &shard,
            r#"{"model.embed_tokens.weight":{"dtype":"BF16","shape":[129280,1280],"data_offsets":[0,4]}}"#,
        );
        let field = |r: &Detected, k: &str| r.fields.iter().find(|(f, _)| f == k).and_then(|(_, v)| v.as_str()).unwrap_or("").to_string();
        for p in [dir.clone(), dir.join("config.json"), shard] {
            let r = detect(&p).unwrap();
            assert_eq!(r.role, Role::Llm);
            assert_eq!(r.format, "checkpoint");
            assert_eq!(r.architecture.as_deref(), Some("unlimited_svg"));
            assert!(field(&r, "path").ends_with("Unlimited-SVG"));
            assert!(field(&r, "vision_projector").ends_with("Unlimited-SVG"));
        }
    }

    #[test]
    fn ming_image_folder_and_component_shard_are_recognised() {
        let d = tmp("ming-image");
        let dir = d.0.join("Ming-Image-0.2-Design");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"architectures":["BailingMM2NativeForConditionalGeneration"],"model_type":"bailingmm_moe_v2_lite"}"#,
        )
        .unwrap();
        assert!(detect(&dir).unwrap_err().contains("mllm/"));
        for sub in ["mllm", "connector", "mlp", "transformer", "vae", "scheduler"] {
            std::fs::create_dir_all(dir.join(sub)).unwrap();
        }
        let shard = dir.join("transformer").join("diffusion_pytorch_model-00001-of-00005.safetensors");
        safetensors(
            &shard,
            r#"{"all_x_embedder.2-1.weight":{"dtype":"BF16","shape":[3840,64],"data_offsets":[0,4]}}"#,
        );
        let field = |r: &Detected, k: &str| r.fields.iter().find(|(f, _)| f == k).and_then(|(_, v)| v.as_str()).unwrap_or("").to_string();
        for p in [dir.clone(), dir.join("config.json"), shard] {
            let r = detect(&p).unwrap();
            assert_eq!(r.role, Role::Image { architecture: "ming-image" });
            assert_eq!(r.format, "safetensors");
            assert!(r.missing.is_empty());
            assert!(field(&r, "base").ends_with("Ming-Image-0.2-Design"));
        }
        // Unrelated sibling subfolder inside a Ming root does NOT hijack detection as ming-image.
        let other = dir.join("extras").join("unrelated.safetensors");
        std::fs::create_dir_all(other.parent().unwrap()).unwrap();
        safetensors(&other, r#"{"foo.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#);
        assert!(detect(&other).is_err());
        // Layer-decompose variant (multi_frame_output=true) is rejected at detection time.
        std::fs::write(
            dir.join("transformer").join("config.json"),
            r#"{"alignment_padding_mode":"learned","multi_frame_output":true}"#,
        )
        .unwrap();
        assert!(detect(&dir).unwrap_err().contains("generation_edit"));
        std::fs::write(
            dir.join("transformer").join("config.json"),
            r#"{"alignment_padding_mode":"zero_masked","multi_frame_output":false}"#,
        )
        .unwrap();
        assert!(detect(&dir).is_ok());
        // byt5/ checkpoints are rejected at detection time.
        std::fs::create_dir_all(dir.join("byt5")).unwrap();
        assert!(detect(&dir).unwrap_err().contains("byt5"));
    }

    #[test]
    fn minimax_h3_gguf_safetensors_and_diffusers_detection() {
        let write_gguf = |path: &Path, arch: Option<&str>, tensors: &[(&str, &[u64])]| {
            let mut b = Vec::new();
            b.extend_from_slice(b"GGUF");
            b.extend_from_slice(&3u32.to_le_bytes());
            b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
            b.extend_from_slice(&(if arch.is_some() { 1u64 } else { 0u64 }).to_le_bytes());
            let push_s = |b: &mut Vec<u8>, s: &str| {
                b.extend_from_slice(&(s.len() as u64).to_le_bytes());
                b.extend_from_slice(s.as_bytes());
            };
            if let Some(a) = arch {
                push_s(&mut b, "general.architecture");
                b.extend_from_slice(&8u32.to_le_bytes());
                push_s(&mut b, a);
            }
            for (name, dims) in tensors {
                push_s(&mut b, name);
                b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for &d in *dims {
                    b.extend_from_slice(&d.to_le_bytes());
                }
                b.extend_from_slice(&0u32.to_le_bytes());
                b.extend_from_slice(&0u64.to_le_bytes());
            }
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b).unwrap();
        };
        let d = tmp("minimax-h3");
        let vid_dir = d.0.join("MiniMax-H3");
        let img_dir = d.0.join("MiniMax-H3-Image");
        std::fs::create_dir_all(vid_dir.join("vae")).unwrap();
        std::fs::create_dir_all(vid_dir.join("FL2VA/processor")).unwrap();
        std::fs::create_dir_all(img_dir.join("vae")).unwrap();
        std::fs::create_dir_all(img_dir.join("processor")).unwrap();
        std::fs::write(vid_dir.join("FL2VA/processor/tokenizer.json"), "{}").unwrap();
        std::fs::write(img_dir.join("processor/tokenizer.json"), "{}").unwrap();

        let te = vid_dir.join("qwen3vl_32b_minimax_h3-Q4_K_M.gguf");
        write_gguf(&te, None, &[
            ("model.embed_tokens.weight", &[5120, 151936]),
            ("model.layers.49.mlp.down_proj.weight", &[5120, 25600]),
        ]);
        let r_te = detect(&te).unwrap();
        assert_eq!(r_te.role, Role::Component { kind: "minimax_h3_text_encoder" });

        let iv = img_dir.join("vae/minimax_h3_image_vae_fp16.safetensors");
        safetensors(&iv, r#"{"decoder.transformer_blocks.0.scale1":{"dtype":"F16","shape":[1024],"data_offsets":[0,2]},"decoder.x_embedder.weight":{"dtype":"F16","shape":[1024,24],"data_offsets":[2,4]},"decoder.proj_out.weight":{"dtype":"F16","shape":[768,1024],"data_offsets":[4,6]}}"#);
        assert_eq!(detect(&iv).unwrap().role, Role::Component { kind: "minimax_h3_image_vae" });

        let vv = vid_dir.join("vae/minimax_h3_video_vae_fp16.safetensors");
        safetensors(&vv, r#"{"decoder.transformer_blocks.0.scale1":{"dtype":"F16","shape":[2048],"data_offsets":[0,2]},"decoder.x_embedder.weight":{"dtype":"F16","shape":[2048,24],"data_offsets":[2,4]},"decoder.proj_out.weight":{"dtype":"F16","shape":[3072,2048],"data_offsets":[4,6]}}"#);
        assert_eq!(detect(&vv).unwrap().role, Role::Component { kind: "minimax_h3_video_vae" });

        let av = vid_dir.join("vae/minimax_h3_audio_vae_fp32.safetensors");
        safetensors(&av, r#"{"decoder.dec_in_proj.weight":{"dtype":"F32","shape":[2048,32,1],"data_offsets":[0,4]},"latents_mean":{"dtype":"F32","shape":[32],"data_offsets":[4,8]}}"#);
        assert_eq!(detect(&av).unwrap().role, Role::Component { kind: "minimax_h3_audio_vae" });

        // Image GGUF uses Unsloth's `general.architecture = "hyvid"` and puts `video_patch_proj.weight` after >64 tensors.
        let mut pad: Vec<String> = (0..70).map(|i| format!("blocks.{i}.norm1.weight")).collect();
        pad.push("rope.inv_freq".into());
        pad.push("video_patch_proj.weight".into());
        let refs_img: Vec<(&str, &[u64])> = pad.iter().map(|s| (s.as_str(), &[8u64][..])).collect();
        let img_g = img_dir.join("minimax_h3_image_pruned-Q4_K_M.gguf");
        write_gguf(&img_g, Some("hyvid"), &refs_img);
        let r_img = detect(&img_g).unwrap();
        assert_eq!(r_img.role, Role::Image { architecture: "minimax-h3-image" });
        assert!(r_img.missing.is_empty(), "expected auto-paired sibling TE & image VAE, missing: {:?}", r_img.missing);

        // Video GGUF has empty KV metadata (`nkv = 0`) and includes `audio_patch_proj.weight`.
        let mut vpad = pad.clone();
        vpad.push("audio_patch_proj.weight".into());
        let refs_vid: Vec<(&str, &[u64])> = vpad.iter().map(|s| (s.as_str(), &[8u64][..])).collect();
        let vid_g = vid_dir.join("minimax_h3_fl2va_pruned-Q4_K.gguf");
        write_gguf(&vid_g, None, &refs_vid);
        let r_vid = detect(&vid_g).unwrap();
        assert_eq!(r_vid.role, Role::Video { family: "minimax-h3" });
        assert!(r_vid.missing.is_empty(), "expected auto-paired TE & video VAE, missing: {:?}", r_vid.missing);
        assert!(r_vid.fields.iter().any(|(k, _)| k == "audio_vae"));
    }

    #[test]
    fn detects_ideogram_4_6_gguf_safetensors_and_diffusers_folder() {
        let d = tmp("ideogram46");
        // 1. GGUF checkpoint (leejet/Ideogram-4.6-dev-GGUF style)
        let gpath = d.0.join("ideogram_4.6-Q4_K_M.gguf");
        gguf(&gpath, &[("general.architecture", "ideogram4")], &[
            "layers.0.attention.qkv.weight",
            "llm_cond_norm.weight",
            "ref_latent_proj.weight",
            "reference_latent_indicator.weight",
        ]);
        let rg = detect(&gpath).unwrap();
        assert_eq!(rg.role, Role::Image { architecture: "ideogram-4.6" });
        assert_eq!(rg.missing, ["text_encoder", "vae"]);

        // 2. Single-file ComfyUI safetensors (BF16/INT8/W4A8)
        let spath = d.0.join("ideogram46_dev_int8_convrot.safetensors");
        safetensors(&spath, r#"{"llm_cond_norm.weight":{"dtype":"BF16","shape":[53248],"data_offsets":[0,2]},"ref_latent_proj.weight":{"dtype":"BF16","shape":[4608,512],"data_offsets":[2,4]},"reference_latent_indicator.weight":{"dtype":"BF16","shape":[2,4608],"data_offsets":[4,6]}}"#);
        let rs = detect(&spath).unwrap();
        assert_eq!(rs.role, Role::Image { architecture: "ideogram-4.6" });
        assert_eq!(rs.missing, ["text_encoder", "vae"]);

        // 3. Diffusers pipeline folder (`Ideogram46Pipeline`)
        let pipe = d.0.join("Ideogram-4.6-dev");
        for sub in ["transformer", "text_encoder", "vae", "tokenizer"] {
            std::fs::create_dir_all(pipe.join(sub)).unwrap();
        }
        std::fs::write(pipe.join("model_index.json"), r#"{"_class_name":"Ideogram46Pipeline"}"#).unwrap();
        std::fs::write(pipe.join("transformer/config.json"), r#"{"_class_name":"Ideogram46Transformer2DModel"}"#).unwrap();
        safetensors(&pipe.join("transformer/diffusion_pytorch_model-00001-of-00008.safetensors"), r#"{"layers.0.attention.to_q.weight":{"dtype":"BF16","shape":[4608,4608],"data_offsets":[0,2]}}"#);
        safetensors(&pipe.join("text_encoder/model-00001-of-00004.safetensors"), r#"{"model.language_model.embed_tokens.weight":{"dtype":"BF16","shape":[151936,4096],"data_offsets":[0,2]}}"#);
        safetensors(&pipe.join("vae/diffusion_pytorch_model.safetensors"), r#"{"bn.running_mean":{"dtype":"F32","shape":[128],"data_offsets":[0,4]}}"#);
        std::fs::write(pipe.join("tokenizer/tokenizer.json"), "{}").unwrap();
        let rp = detect(&pipe).unwrap();
        assert_eq!(rp.role, Role::Image { architecture: "ideogram-4.6" });
        assert!(rp.missing.is_empty(), "missing: {:?}", rp.missing);
        assert!(rp.fields.iter().any(|(k, _)| k == "tokenizer"));
        let rt = detect(&pipe.join("transformer")).unwrap();
        assert_eq!(rt.role, Role::Image { architecture: "ideogram-4.6" });
    }
}
