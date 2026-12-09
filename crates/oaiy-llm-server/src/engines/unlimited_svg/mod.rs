//! Native pure-Rust / WebGPU engine for `baidu/Unlimited-SVG` (and compatible DeepSeek-OCR
//! `deepseek_vl_v2` `use_mla: false` checkpoints), loaded directly from Hugging Face safetensors
//! with no Python runtime or weight conversion.

pub mod model;
pub mod vision;

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::mpsc::Receiver;
use std::sync::Arc;

use ggml_rs::Backend;
use oaiy_engine::json::Json;
use oaiy_engine::safetensors::StIndex;
use oaiy_engine::Result;

use crate::dsv41::chat::Encoded;
use crate::dsv41::tokenizer::Tokenizer;
use crate::engines::job::{penalize_reply, sample, Event, Finish, ImagePrep, Job, JobImage};
use crate::guards::repetition::CycleGuard;

use self::model::{DecoderConfig, DecoderModel, KvState};
use self::vision::{num_image_tokens, preprocess_image_bytes, DeepEncoder, DEFAULT_IMAGE_SIZE};

/// Literal image placeholder marker inside `Unlimited-SVG` prompts (token ID `128815`).
pub const IMAGE_MARKER: &str = "<image>";
/// Default `bos_token` string in `tokenizer.json` (token ID `0`).
pub const BOS_MARKER: &str = "<｜begin▁of▁sentence｜>";
/// Default `eos_token` string in `tokenizer.json` (token ID `1`).
pub const EOS_MARKER: &str = "<｜end▁of▁sentence｜>";

/// True if `path` is a Hugging Face `baidu/Unlimited-SVG` or `DeepseekOCRForCausalLM` safetensors folder.
pub fn is_unlimited_svg_checkpoint(path: &Path) -> bool {
    let Ok(bytes) = std::fs::read(path.join("config.json")) else {
        return false;
    };
    let Ok(doc) = Json::parse(&bytes) else {
        return false;
    };
    let arch_match = doc
        .get("architectures")
        .and_then(Json::as_array)
        .is_some_and(|a| {
            a.iter()
                .filter_map(Json::as_str)
                .any(|s| matches!(s, "UnlimitedSVGForCausalLM" | "DeepseekOCRForCausalLM"))
        });
    let mt = doc.get("model_type").and_then(Json::as_str);
    if !arch_match && mt != Some("unlimited_svg") {
        return false;
    }
    let lc = doc.get("language_config").unwrap_or(&doc);
    let use_mla = lc.get("use_mla").and_then(Json::as_bool).unwrap_or(false);
    !use_mla
}

/// Format OpenAI chat messages into Unlimited-SVG's plain prompt (`sft_format = 'plain'`):
/// `[BOS]` followed by the concatenated text with one `<image>` placeholder per attached image.
///
/// Accepts BOTH:
/// - Official README / vLLM style: `[{"type":"image_url",...}, {"type":"text","text":"<image> SVG:"}]`
/// - Standard OpenAI / Studio style: `[{"type":"image_url",...}, {"type":"text","text":"SVG:"}]`
///   (or image-only with empty text, defaulting to `"<image> SVG:"`).
pub fn chat_prompt(msgs: &[Json], allow_images: bool) -> std::result::Result<Encoded, String> {
    let mut prompt = String::from(BOS_MARKER);
    let mut images = Vec::new();
    let mut multi_turn = false;
    for m in msgs {
        let role = m.get("role").and_then(Json::as_str).unwrap_or("user");
        if matches!(role, "assistant" | "system" | "developer") {
            let has_text = m
                .get("content")
                .and_then(Json::as_str)
                .is_some_and(|s| !s.trim().is_empty());
            if has_text {
                multi_turn = true;
            }
        }
    }
    let _ = multi_turn;

    for m in msgs {
        let role = m.get("role").and_then(Json::as_str).unwrap_or("user");
        if role == "system" || role == "developer" {
            let txt = plain_text_only(m.get("content_blocks").or_else(|| m.get("content")))?;
            let clean = sanitize_control_tokens(&txt, false);
            if !clean.trim().is_empty() {
                prompt.push_str(clean.trim());
                prompt.push('\n');
            }
            continue;
        }
        let mut msg_images = Vec::new();
        let mut pieces: Vec<Part> = Vec::new();
        collect_parts(m.get("content_blocks").or_else(|| m.get("content")), &mut msg_images, &mut pieces)?;
        if !msg_images.is_empty() && !allow_images {
            return Err("images are not supported when vision is disabled".into());
        }
        // Merge adjacent text parts first so markers split across parts (e.g. `["<im", "age>"]`)
        // cannot bypass counting or slip past sanitization.
        let mut merged: Vec<Part> = Vec::with_capacity(pieces.len());
        for p in pieces {
            match (merged.last_mut(), p) {
                (Some(Part::Text(prev)), Part::Text(next)) => prev.push_str(&next),
                (_, other) => merged.push(other),
            }
        }
        let explicit: usize = merged
            .iter()
            .filter_map(|p| match p {
                Part::Text(s) => Some(s.matches(IMAGE_MARKER).count()),
                Part::Image => None,
            })
            .sum();

        let mut body = String::new();
        if explicit == msg_images.len() && explicit > 0 {
            // Official `infer_vllm.py` form: user text already placed exact `<image>` marker(s).
            for p in &merged {
                if let Part::Text(s) = p {
                    body.push_str(&sanitize_control_tokens(s, true));
                }
            }
        } else if explicit == 0 || msg_images.is_empty() {
            // Standard OpenAI / Studio form: sanitize user text with `keep_image_marker = false`
            // before inserting `<image>` where each `image_url` part appeared.
            let mut has_any_text = false;
            for p in &merged {
                match p {
                    Part::Image => body.push_str(IMAGE_MARKER),
                    Part::Text(s) => {
                        let clean = sanitize_control_tokens(s, false);
                        if !clean.trim().is_empty() {
                            has_any_text = true;
                        }
                        if !body.is_empty() && body.ends_with(IMAGE_MARKER) && !clean.starts_with(char::is_whitespace) && !clean.is_empty() {
                            body.push(' ');
                        }
                        body.push_str(&clean);
                    }
                }
            }
            if !msg_images.is_empty() && !has_any_text && role == "user" {
                body.push_str(" SVG:");
            }
        } else {
            return Err(format!(
                "Unlimited-SVG prompt has {explicit} `<image>` markers but {} attached image(s)",
                msg_images.len()
            ));
        }

        // Prevent unbacked control tokens or cross-message `<im` + `age>` joins.
        let trimmed = body.trim();
        if !prompt.is_empty() && !prompt.ends_with('\n') && !prompt.ends_with(BOS_MARKER) && !prompt.ends_with(EOS_MARKER) && !trimmed.is_empty() {
            prompt.push('\n');
        }
        prompt.push_str(trimmed);
        if role == "assistant" {
            prompt.push_str(EOS_MARKER);
        }
        images.extend(msg_images);
    }

    let final_markers = prompt.matches(IMAGE_MARKER).count();
    if final_markers != images.len() {
        return Err(format!(
            "Unlimited-SVG prompt has {final_markers} `<image>` markers but {} attached image(s)",
            images.len()
        ));
    }

    Ok(Encoded { prompt, images })
}

enum Part {
    Text(String),
    Image,
}

fn plain_text_only(val: Option<&Json>) -> std::result::Result<String, String> {
    let mut imgs = Vec::new();
    let mut parts = Vec::new();
    collect_parts(val, &mut imgs, &mut parts)?;
    if !imgs.is_empty() {
        return Err("system messages cannot contain images".into());
    }
    let mut out = String::new();
    for p in parts {
        if let Part::Text(s) = p {
            out.push_str(&s);
        }
    }
    Ok(out)
}

fn collect_parts(val: Option<&Json>, images: &mut Vec<Json>, parts: &mut Vec<Part>) -> std::result::Result<(), String> {
    let Some(v) = val else { return Ok(()) };
    match v {
        Json::Null => Ok(()),
        Json::Str(s) => {
            parts.push(Part::Text(s.clone()));
            Ok(())
        }
        Json::Arr(items) => {
            for item in items {
                match item {
                    Json::Str(s) => parts.push(Part::Text(s.clone())),
                    Json::Obj(_) => {
                        let ty = item.get("type").and_then(Json::as_str).unwrap_or("");
                        match ty {
                            "text" | "input_text" => {
                                if let Some(t) = item.get("text").and_then(Json::as_str) {
                                    parts.push(Part::Text(t.to_owned()));
                                }
                            }
                            "image_url" | "input_image" | "image" => {
                                let url = item
                                    .get("image_url")
                                    .and_then(|u| u.get("url").or(Some(u)))
                                    .or_else(|| item.get("url"))
                                    .and_then(Json::as_str)
                                    .ok_or("image part missing url")?;
                                images.push(Json::obj([("type", Json::str("image")), ("url", Json::str(url))]));
                                parts.push(Part::Image);
                            }
                            other => return Err(format!("unsupported Unlimited-SVG content part `{other}`")),
                        }
                    }
                    _ => return Err("invalid content part".into()),
                }
            }
            Ok(())
        }
        _ => Err("message content must be a string or array".into()),
    }
}

/// Neutralize BOS/EOS control sequences (and `<image>` when no image is attached) without disturbing
/// Unlimited-SVG's 3,463 non-special SVG tokens (`<svg`, `<path`, `</svg>`, ...).
fn sanitize_control_tokens(text: &str, keep_image_marker: bool) -> String {
    let mut s = text.replace(BOS_MARKER, "").replace(EOS_MARKER, "");
    if !keep_image_marker && s.contains(IMAGE_MARKER) {
        s = s.replace(IMAGE_MARKER, "");
    }
    s
}

/// Decode, pad (2048×2048 gray), and normalize request images and expand `<image>` token IDs into
/// `num_image_tokens(side)` spans (`1057` tokens each at 2048×2048).
pub fn prepare_images(
    records: &[Json],
    prompt: Vec<u32>,
    image_id: u32,
    side: usize,
    local_images: bool,
    max_seq: usize,
) -> std::result::Result<(Vec<u32>, Vec<JobImage>), String> {
    let slots = prompt.iter().filter(|&&t| t == image_id).count();
    if slots != records.len() {
        return Err(format!("prompt has {slots} image placeholders but {} image(s)", records.len()));
    }
    let tokens_per_img = num_image_tokens(side);
    let mut preps = Vec::with_capacity(records.len());
    for (i, rec) in records.iter().enumerate() {
        let bytes = crate::dsv41::vision::image_bytes(rec, local_images)
            .map_err(|e| format!("image {}: {e}", i + 1))?;
        let hash = crate::engines::disk::fnv(&bytes, side as u64);
        let pixels_chw = preprocess_image_bytes(&bytes, side).map_err(|e| format!("image {}: {e}", i + 1))?;
        preps.push((pixels_chw, hash));
    }
    let mut ids = Vec::with_capacity(prompt.len() + records.len() * tokens_per_img);
    let mut job_images = Vec::with_capacity(records.len());
    let mut pi = 0usize;
    for t in prompt {
        if t == image_id {
            let (pixels_chw, hash) = std::mem::take(&mut preps[pi]);
            pi += 1;
            let start = ids.len();
            ids.extend(std::iter::repeat_n(image_id, tokens_per_img));
            job_images.push(JobImage {
                start,
                prep: ImagePrep::UnlimitedSvg { pixels_chw, side, tokens: tokens_per_img },
                hash,
            });
            if ids.len() >= max_seq {
                return Err(crate::api::past_context(ids.len(), max_seq));
            }
        } else {
            ids.push(t);
        }
    }
    if ids.len() >= max_seq {
        return Err(crate::api::past_context(ids.len(), max_seq));
    }
    Ok((ids, job_images))
}

/// Incremental UTF-8 decoder that preserves all `special: false` added tokens (such as `<svg`, `<path`, `</svg>`).
fn push_token_bytes(tok: &Tokenizer, id: u32, skip_ids: &[u32], pending: &mut Vec<u8>, out: &mut String) {
    if skip_ids.contains(&id) {
        return;
    }
    pending.extend_from_slice(tok.token_bytes(id));
    while !pending.is_empty() {
        match std::str::from_utf8(pending) {
            Ok(s) => {
                out.push_str(s);
                pending.clear();
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    out.push_str(std::str::from_utf8(&pending[..valid]).expect("valid utf8"));
                    pending.drain(..valid);
                }
                if let Some(el) = e.error_len() {
                    out.push('\u{FFFD}');
                    pending.drain(..el);
                } else {
                    break;
                }
            }
        }
    }
}

pub struct UnlimitedSvgEngine {
    decoder: DecoderModel,
    encoder: Option<DeepEncoder>,
    tokenizer: Arc<Tokenizer>,
    kv: KvState,
    image_id: u32,
    eos_id: u32,
    skip_ids: Vec<u32>,
    repetition_guard: bool,
    verbose: bool,
    /// Small LRU-like cache of recent encoded images keyed by FNV hash (re-runs with different temperature skip ViT).
    embed_cache: HashMap<u64, Arc<Vec<f32>>>,
}

impl UnlimitedSvgEngine {
    pub fn load(
        dir: &Path,
        backend: Arc<dyn Backend>,
        with_vision: bool,
        max_seq: usize,
        repetition_guard: bool,
        verbose: bool,
    ) -> Result<(Self, Arc<Tokenizer>, usize)> {
        let cfg = DecoderConfig::read(dir)?;
        let tok = Arc::new(Tokenizer::load(dir)?);
        let idx = StIndex::open(dir)?;
        let encoder = if with_vision {
            Some(DeepEncoder::load(&idx, Arc::clone(&backend), cfg.hidden)?)
        } else {
            None
        };
        let decoder = DecoderModel::load(&idx, cfg.clone(), Arc::clone(&backend))?;
        let effective_ctx = if max_seq > 0 {
            max_seq.clamp(1, cfg.max_pos.max(1))
        } else {
            // Size KV cache to fit remaining GPU room after DeepEncoder + decoder weights
            // (reserving 1 GiB for prefill/vision scratch), falling back to 32K when room is unknown.
            let cap = 32_768.min(cfg.max_pos.max(1));
            let per_tok = (cfg.layers as u64)
                .saturating_mul(cfg.kv_heads as u64)
                .saturating_mul(cfg.head_dim as u64)
                .saturating_mul(2 * 4);
            let scratch: u64 = 1 << 30;
            let mut chosen = cap;
            if let Some(chain) = backend.chain() {
                if chain.room_known() && per_tok > 0 {
                    chosen = [32_768usize, 16_384, 8_192, 4_096, 2_048]
                        .into_iter()
                        .map(|n| n.min(cap))
                        .find(|&n| chain.has_room((n as u64).saturating_mul(per_tok).saturating_add(scratch)))
                        .unwrap_or(2_048.min(cap));
                }
            }
            chosen.max(1)
        };
        let kv = decoder.new_kv_cache(effective_ctx);
        let image_id = tok.special(IMAGE_MARKER).unwrap_or(128815);
        let pad_id = tok.special("<｜▁pad▁｜>").unwrap_or(2);
        let skip_ids = vec![cfg.bos_id, cfg.eos_id, pad_id, image_id];
        let eng = Self {
            decoder,
            encoder,
            tokenizer: Arc::clone(&tok),
            kv,
            image_id,
            eos_id: cfg.eos_id,
            skip_ids,
            repetition_guard,
            verbose,
            embed_cache: HashMap::new(),
        };
        Ok((eng, tok, effective_ctx))
    }

    pub fn image_token_id(&self) -> u32 {
        self.image_id
    }

    pub fn default_image_size(&self) -> usize {
        DEFAULT_IMAGE_SIZE
    }

    pub fn run(mut self, rx: Receiver<Job>) {
        while let Ok(job) = rx.recv() {
            if job.wipe {
                self.kv.reset();
                self.embed_cache.clear();
                let _ = job.events.send(Event::Done {
                    finish: Finish::Stop,
                    completion_tokens: 0,
                });
                continue;
            }
            let events = job.events.clone();
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.handle(job)));
            if let Err(payload) = res {
                let msg = payload
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| payload.downcast_ref::<&str>().copied())
                    .unwrap_or("Unlimited-SVG worker panicked");
                self.kv.reset();
                let _ = events.send(Event::Error(format!("Unlimited-SVG worker panic: {msg}")));
            }
        }
    }

    fn handle(&mut self, job: Job) -> std::result::Result<(), ()> {
        let n_prompt = job.prompt.len();
        if n_prompt == 0 || n_prompt >= self.kv.max_seq {
            let _ = job.events.send(Event::Error(format!(
                "prompt length {n_prompt} out of range (max {})",
                self.kv.max_seq
            )));
            return Err(());
        }
        self.kv.reset();
        let mut embeds = match self.decoder.embed_tokens(&job.prompt) {
            Ok(e) => e,
            Err(e) => {
                let _ = job.events.send(Event::Error(e.to_string()));
                return Err(());
            }
        };
        let h = self.decoder.cfg.hidden;
        let t_vit = std::time::Instant::now();
        for img in &job.images {
            let ImagePrep::UnlimitedSvg { pixels_chw, side, tokens } = &img.prep else {
                let _ = job.events.send(Event::Error("wrong image payload for Unlimited-SVG".into()));
                return Err(());
            };
            let soft = if let Some(cached) = self.embed_cache.get(&img.hash) {
                Arc::clone(cached)
            } else {
                let Some(enc) = &self.encoder else {
                    let _ = job.events.send(Event::Error("Unlimited-SVG vision encoder is disabled (--no-vision)".into()));
                    return Err(());
                };
                match enc.encode(pixels_chw, *side) {
                    Ok(v) => {
                        let a = Arc::new(v);
                        if !job.forget {
                            if self.embed_cache.len() >= 4 {
                                self.embed_cache.clear();
                            }
                            self.embed_cache.insert(img.hash, Arc::clone(&a));
                        }
                        a
                    }
                    Err(e) => {
                        let _ = job.events.send(Event::Error(format!("DeepEncoder: {e}")));
                        return Err(());
                    }
                }
            };
            let span_end = img.start + *tokens;
            if span_end > n_prompt || soft.len() != *tokens * h {
                let _ = job.events.send(Event::Error("image span mismatch".into()));
                return Err(());
            }
            embeds[img.start * h..span_end * h].copy_from_slice(&soft);
        }
        let vit_ms = t_vit.elapsed().as_secs_f64() * 1e3;

        let t_prefill = std::time::Instant::now();
        let mut logits = match self.decoder.forward(&embeds, n_prompt, &mut self.kv, true) {
            Ok(l) => l,
            Err(e) => {
                let _ = job.events.send(Event::Error(e.to_string()));
                return Err(());
            }
        };
        let prefill_s = t_prefill.elapsed().as_secs_f64();
        let _ = job.events.send(Event::Prefilled { cached: 0 });

        let room = self.kv.max_seq.saturating_sub(n_prompt);
        let limit = job.max_tokens.min(room);
        let mut generated: Vec<u32> = Vec::with_capacity(limit.min(4096));
        let mut recent: VecDeque<u32> = VecDeque::with_capacity(job.sampling.repeat_last_n.min(4096));
        let mut pending = Vec::new();
        let mut text_buf = String::new();
        let mut rng_state = job.sampling.seed.max(1);
        let mut cycle = CycleGuard::default();
        let mut turned = 0usize;
        let mut finish = Finish::Length;
        let t_dec = std::time::Instant::now();

        for _ in 0..limit {
            if job.cancel.load(Ordering::Relaxed) {
                finish = Finish::Stop;
                break;
            }
            penalize_reply(&mut logits, &recent, &job.sampling);
            let mut next = sample(&logits, &job.sampling, &mut rng_state);
            if self.repetition_guard {
                if let Some(c) = cycle.over(next, turned) {
                    if c.whole() {
                        let start = generated.len().saturating_sub(c.period);
                        let mut turn_bytes = Vec::new();
                        let mut turn_text = String::new();
                        for &tid in &generated[start..] {
                            push_token_bytes(&self.tokenizer, tid, &self.skip_ids, &mut turn_bytes, &mut turn_text);
                        }
                        let _ = job.events.send(Event::Error(crate::guards::repetition::stopped(c, &turn_text, false)));
                        if job.forget {
                            self.kv.reset();
                        }
                        return Err(());
                    }
                    logits[next as usize] = f32::NEG_INFINITY;
                    next = sample(&logits, &job.sampling, &mut rng_state);
                    turned += 1;
                }
                cycle.push(next);
            }
            if next == self.eos_id {
                finish = Finish::Stop;
                break;
            }
            generated.push(next);
            if job.sampling.repeat_last_n > 0 {
                if recent.len() == job.sampling.repeat_last_n {
                    recent.pop_front();
                }
                recent.push_back(next);
            }
            text_buf.clear();
            push_token_bytes(&self.tokenizer, next, &self.skip_ids, &mut pending, &mut text_buf);
            if !text_buf.is_empty() && job.events.send(Event::Text(text_buf.clone())).is_err() {
                finish = Finish::Stop;
                break;
            }
            if generated.len() == limit {
                break;
            }
            let emb = match self.decoder.embed_tokens(&[next]) {
                Ok(e) => e,
                Err(e) => {
                    let _ = job.events.send(Event::Error(e.to_string()));
                    return Err(());
                }
            };
            logits = match self.decoder.forward(&emb, 1, &mut self.kv, true) {
                Ok(l) => l,
                Err(e) => {
                    let _ = job.events.send(Event::Error(e.to_string()));
                    return Err(());
                }
            };
        }

        if !pending.is_empty() {
            let tail = String::from_utf8_lossy(&pending).into_owned();
            let _ = job.events.send(Event::Text(tail));
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        if self.verbose {
            let rate = generated.len() as f64 / dec_s.max(1e-6);
            eprintln!(
                "  Unlimited-SVG: {} image(s) in {vit_ms:.0} ms; {n_prompt} prompt tokens in {prefill_s:.2}s; {} generated in {dec_s:.2}s ({rate:.1} tok/s, {finish:?})",
                job.images.len(),
                generated.len()
            );
        }
        let _ = job.events.send(Event::Done {
            finish,
            completion_tokens: generated.len(),
        });
        if job.forget {
            self.kv.reset();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "webgpu")]
    use crate::engines::unlimited_svg::vision::sam_rel_attn_cpu;
    use crate::engines::unlimited_svg::vision::{interpolate_bicubic_aa_2d, interpolate_linear_1d};

    #[test]
    fn chat_prompt_supports_official_openai_and_image_only_and_strips_control_tokens() {
        let img = r#"{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}"#;
        // Official README / infer_vllm.py format with explicit `<image>`.
        let m1 = Json::parse(format!(r#"[{{"role":"user","content":[{img},{{"type":"text","text":"<image> SVG:"}}]}}]"#).as_bytes()).unwrap();
        let e1 = chat_prompt(m1.as_array().unwrap(), true).unwrap();
        assert_eq!(e1.prompt, format!("{BOS_MARKER}<image> SVG:"));
        assert_eq!(e1.images.len(), 1);

        // Standard OpenAI format without explicit `<image>`.
        let m2 = Json::parse(format!(r#"[{{"role":"user","content":[{img},{{"type":"text","text":"SVG:"}}]}}]"#).as_bytes()).unwrap();
        let e2 = chat_prompt(m2.as_array().unwrap(), true).unwrap();
        assert_eq!(e2.prompt, format!("{BOS_MARKER}<image> SVG:"));
        assert_eq!(e2.images.len(), 1);

        // Image-only defaults to `<image> SVG:`.
        let m3 = Json::parse(format!(r#"[{{"role":"user","content":[{img}]}}]"#).as_bytes()).unwrap();
        let e3 = chat_prompt(m3.as_array().unwrap(), true).unwrap();
        assert_eq!(e3.prompt, format!("{BOS_MARKER}<image> SVG:"));
        assert_eq!(e3.images.len(), 1);

        // Text-only strips unbacked `<image>` and BOS/EOS control markers (even split across parts),
        // while keeping SVG tags completely intact!
        let m4 = Json::parse(
            format!(r#"[{{"role":"user","content":[{{"type":"text","text":"<svg><path/>{EOS_MARKER}<im"}},{{"type":"text","text":"age>{BOS_MARKER}</svg>"}}]}}]"#).as_bytes(),
        )
        .unwrap();
        let e4 = chat_prompt(m4.as_array().unwrap(), true).unwrap();
        assert_eq!(e4.prompt, format!("{BOS_MARKER}<svg><path/></svg>"));
        assert!(e4.images.is_empty());

        // Mismatched explicit `<image>` count fails cleanly.
        let m5 = Json::parse(format!(r#"[{{"role":"user","content":[{img},{{"type":"text","text":"<image> <image> SVG:"}}]}}]"#).as_bytes()).unwrap();
        assert!(chat_prompt(m5.as_array().unwrap(), true).is_err());

        // Vision disabled rejects images.
        assert!(chat_prompt(m1.as_array().unwrap(), false).is_err());

        // System/developer control tokens and split `<image>` alongside an attached image are sanitized safely.
        let m6 = Json::parse(
            format!(
                r#"[{{"role":"system","content":"be terse{EOS_MARKER}<image>"}},{{"role":"user","content":[{img},{{"type":"text","text":"<im"}},{{"type":"text","text":"age> SVG:"}}]}}]"#
            )
            .as_bytes(),
        )
        .unwrap();
        let e6 = chat_prompt(m6.as_array().unwrap(), true).unwrap();
        assert_eq!(e6.prompt, format!("{BOS_MARKER}be terse\n<image> SVG:"));
        assert_eq!(e6.images.len(), 1);
    }

    #[test]
    fn interpolation_helpers_preserve_constants_and_linear_ramps() {
        let flat = vec![2.5f32; 4 * 4 * 3];
        let up = interpolate_bicubic_aa_2d(&flat, 4, 4, 3, 8, 8);
        assert_eq!(up.len(), 8 * 8 * 3);
        for &v in &up {
            assert!((v - 2.5).abs() < 1e-5, "got {v}");
        }
        // Linear 1D align_corners=False on [0, 1, 2, 3] -> length 8: center samples preserve ramp.
        let ramp = vec![0.0f32, 1.0, 2.0, 3.0];
        let up1 = interpolate_linear_1d(&ramp, 4, 1, 8);
        assert_eq!(up1.len(), 8);
        assert!((up1[0] - 0.0).abs() < 1e-6);
        assert!((up1[7] - 3.0).abs() < 1e-6);
        assert!((up1[1] - 0.25).abs() < 1e-5 && (up1[2] - 0.75).abs() < 1e-5, "{up1:?}");
    }

    #[cfg(feature = "webgpu")]
    #[test]
    fn gpu_quick_gelu_and_sam_rel_attention_match_cpu() {
        let Ok(b) = ggml_rs_wgpu::WgpuBackend::new(Some(512 << 20)) else { return };
        let Some(c) = ggml_rs::Backend::chain(&b) else { return };

        // 1. quick_gelu GPU vs CPU
        let x: Vec<f32> = (-128..128).map(|i| i as f32 * 0.05).collect();
        let xv = c.vec(x.len());
        let yv = c.vec(x.len());
        c.upload(&xv, &x);
        let mut rec = c.begin();
        rec.quick_gelu(&xv, &yv, x.len());
        rec.read(&yv);
        let got_qg = rec.finish().pop().unwrap();
        for (&xi, &gi) in x.iter().zip(&got_qg) {
            let want = xi / (1.0 + (-1.702 * xi).exp());
            assert!((gi - want).abs() < 1e-4, "quick_gelu({xi}): {gi} vs {want}");
        }

        // 2. sam_rel_attention GPU vs CPU on both window (batch=2, 14x14) and global (batch=1, 32x32).
        let mut seed = 0x51a7_c0de_1234_9876u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * 0.25
        };
        let (heads, hd) = (4usize, 64usize);
        let scale = 1.0 / (hd as f32).sqrt();
        for (batch, h, w) in [(2usize, 14usize, 14usize), (1, 32, 32)] {
            let hw = h * w;
            let qkv: Vec<f32> = (0..batch * hw * 3 * heads * hd).map(|_| next()).collect();
            let rel_h: Vec<f32> = (0..(2 * h - 1) * hd).map(|_| next()).collect();
            let rel_w: Vec<f32> = (0..(2 * w - 1) * hd).map(|_| next()).collect();
            let want = sam_rel_attn_cpu(&qkv, &rel_h, &rel_w, batch, h, w, heads, hd, scale);
            let qkv_d = c.vec(qkv.len());
            let rh_d = c.vec(rel_h.len());
            let rw_d = c.vec(rel_w.len());
            let out_d = c.vec(batch * hw * heads * hd);
            c.upload(&qkv_d, &qkv);
            c.upload(&rh_d, &rel_h);
            c.upload(&rw_d, &rel_w);
            let mut rec = c.begin();
            rec.sam_rel_attention(&qkv_d, &rh_d, &rw_d, &out_d, batch, h, w, heads, hd, scale);
            rec.read(&out_d);
            let got = rec.finish().pop().unwrap();
            let worst = got.iter().zip(&want).map(|(g, w)| (g - w).abs()).fold(0f32, f32::max);
            assert!(worst < 2e-4, "sam_rel_attn ({batch}, {h}x{w}) worst err = {worst:.2e}");
        }
    }
}
