//! BPE / SPM tokenizer fed by GGUF metadata.
//!
//! Two encoders are supported:
//!   * **GPT2 / Llama-3 / Qwen / Gemma** (`tokenizer.ggml.model = "gpt2"`):
//!     byte-level BPE with merges loaded from the GGUF.
//!   * **SentencePiece** (`tokenizer.ggml.model = "llama"`, Gemma 4's `"gemma4"`):
//!     llama.cpp's encoder — special tokens split out first, then pairs of
//!     symbols merged by score (see [`spm`]).
//!
//! Decoding is straightforward in both: look up token strings, concatenate,
//! and (for byte-level) reverse the byte→Unicode mapping.
//!
//! Limitations vs. upstream tokenizers (called out so you don't get surprised):
//!   - Pretokenizer regex (Llama-3's pattern) is **not** implemented; we feed
//!     the whole prompt to BPE in one go, which yields slightly different
//!     tokens for inputs that contain digits, punctuation runs, or unusual
//!     whitespace. For typical English prompts the output is identical or
//!     nearly so. To be safe, validate against `transformers` or `tiktoken`
//!     for a given vocab before shipping production text.
//!   - Special-token handling is minimal — BOS/EOS are honored, but
//!     instruction-tuned models with `<|im_start|>` / `<|begin_of_text|>` etc.
//!     are *not* injected automatically. The caller wires those in.

#![deny(rust_2018_idioms)]

pub mod bpe;
pub mod byte_encoder;
pub mod error;
pub mod literal;
pub mod pretokenizer;
pub mod spm;

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use gguf::value::Array;
use gguf::GgufFile;

pub use error::{Result, TokenizerError};

/// Which encoder family to use. Determined by `tokenizer.ggml.model`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizerModel {
    /// Byte-level BPE (Llama 3, Qwen, Gemma, GPT-2 family).
    Gpt2,
    /// SentencePiece BPE (Llama 1/2). Uses scores for tie-breaking.
    Llama,
    /// WordPiece (BERT-style). Not yet supported for encoding; decode-only.
    Bert,
    /// RWKV. Not yet supported.
    Rwkv,
    /// Unknown / custom.
    Other(Arc<str>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PreTokenizer {
    Llama3,
    Qwen3,
    /// Qwen4 uses Qwen3.5's regex without NFC normalization (matches tiktoken / `normalizer: null`).
    Qwen4,
    Gpt4o,
    /// MiniCPM5 isolates 1-3 digit runs before Llama-3 pretokenization (`normalizer: null`).
    MiniCpm5,
}

#[derive(Debug, Clone)]
pub struct Tokenizer {
    pre: PreTokenizer,
    // a piece that is a token whole is that token, merges or no (Hugging Face's `ignore_merges`, as
    // LFM2's and Inkling-2's tokenizers have it).
    ignore_merges: bool,
    model: TokenizerModel,

    /// Token strings, indexed by token id.
    tokens: Vec<String>,

    /// Reverse lookup: token string -> token id.
    token_to_id: HashMap<String, u32>,

    /// SentencePiece scores (one per token), if present: the SPM encoder merges
    /// the pair whose piece scores highest first.
    scores: Option<Vec<f32>>,

    /// Whether SPM text after a special token (or at the start) takes a leading
    /// space: `tokenizer.ggml.add_space_prefix`, true when absent (llama.cpp's
    /// default for SentencePiece); Gemma's GGUFs say false.
    add_space_prefix: bool,

    /// Whether that space opens the text alone, never after a special token: `tokenizer.ggml.metaspace.prepend_scheme`
    /// `"first"`, a Hugging Face Metaspace's (Nanbeige's): `<|im_start|>system` is `system`, not `▁system`, and a line
    /// after `<|im_end|>` takes no `▁` (llama.cpp's way, the default, puts one after each special token).
    space_first_only: bool,

    /// Whether the SPM encoder merges by merge rank rather than by score:
    /// Gemma 4 (`"gemma4"`), whose pieces all score the same and whose merges
    /// carry the order.
    spm_by_merge_rank: bool,

    /// Token type per id (1=normal, 2=unknown, 3=control, 4=user-defined,
    /// 5=unused, 6=byte). Used for special-token detection (TODO).
    #[allow(dead_code)]
    token_types: Option<Vec<i32>>,

    /// BPE merges, keyed by `(left, right)` -> rank (lower = applied first).
    merges_rank: HashMap<(String, String), u32>,

    bos: Option<u32>,
    eos: Option<u32>,
    unk: Option<u32>,
    pad: Option<u32>,

    /// Pre-computed list of "special" token strings + ids — anything with
    /// `token_type` 3 (CONTROL) or 4 (USER_DEFINED). The encoder substitutes
    /// these by literal-string match before running BPE merges, so e.g.
    /// `<|im_end|>` resolves to its single token id rather than getting
    /// chopped into `<`, `|`, `im`, `_end`, `|`, `>`.
    ///
    /// Sorted by length descending — see [`Tokenizer::special_tokens`].
    special_tokens: Vec<(String, u32)>,

    /// The spellings a message's text may not write ([`Tokenizer::literal`]), and those tokens by id. Control tokens:
    /// a USER_DEFINED token is written to be matched in text, as llama.cpp's `parse_special = false` keeps matching it
    /// (Gemma's newlines and HTML tags, Qwen3's `<think>`), but for one that is a chat marker ([`chat_marker`]).
    control: literal::Spellings,
    control_ids: Vec<bool>,
}

/// Whether an added token is a chat marker, whatever its type says: the test llama.cpp's converter makes for tokens
/// marked "not special" that ought to be (`<|…|>`, `<｜…｜>`), each side alone for Gemma 4's `<|turn>` and `<turn|>`, and
/// Gemma's own two. A vocabulary's turn markers are what a stranger's text must not spell, and a converter or a
/// checkpoint that left one USER_DEFINED must not leave the door open.
fn chat_marker(s: &str) -> bool {
    s.starts_with("<|") || s.ends_with("|>") || s.starts_with("<｜") || s.ends_with("｜>") || matches!(s, "<start_of_turn>" | "<end_of_turn>")
}

/// The [`Tokenizer`] fields for the `control` tokens among `n` ids.
fn control_tokens<'a>(n: usize, control: impl Iterator<Item = (&'a str, u32)>) -> (literal::Spellings, Vec<bool>) {
    let (mut spellings, mut ids) = (literal::Spellings::default(), vec![false; n]);
    for (s, id) in control {
        spellings.insert(s);
        ids[id as usize] = true;
    }
    (spellings, ids)
}

impl Tokenizer {
    /// construct the same byte BPE from a HF checkpoint.
    pub fn from_qwen3_bpe_parts(tokens: Vec<String>, merges: Vec<(String,String)>,
        special_ids: Vec<u32>, eos: u32) -> Result<Self> {
        if eos as usize >= tokens.len() || special_ids.iter().any(|&i|i as usize>=tokens.len()) {
            return Err(TokenizerError::MissingMetadata("valid special token IDs"));
        }
        let token_to_id=tokens.iter().enumerate().map(|(i,t)|(t.clone(),i as u32)).collect();
        let merges_rank=merges.into_iter().enumerate().map(|(i,m)|(m,i as u32)).collect();
        let mut special_tokens:Vec<_>=special_ids.into_iter().map(|i|(tokens[i as usize].clone(),i)).filter(|t|!t.0.is_empty()).collect();
        special_tokens.sort_by(|a,b|b.0.len().cmp(&a.0.len()));
        // (a checkpoint's added tokens are all here, `special` or not, so their spelling is all there is to go on)
        let (control,control_ids)=control_tokens(tokens.len(),special_tokens.iter().filter(|t|chat_marker(&t.0)).map(|t|(t.0.as_str(),t.1)));
        Ok(Self{pre:PreTokenizer::Qwen3,ignore_merges:false,model:TokenizerModel::Gpt2,tokens,token_to_id,scores:None,add_space_prefix:false,space_first_only:false,spm_by_merge_rank:false,token_types:None,
            merges_rank,bos:None,eos:Some(eos),unk:None,pad:None,special_tokens,control,control_ids})
    }

    /// Construct a Qwen4 byte-level BPE tokenizer from HF `tokenizer.json` parts
    /// (Qwen3.5 regex, no NFC normalizer, and `ignore_merges` as shipped in Qwen4's tiktoken vocab).
    pub fn from_qwen4_bpe_parts(
        tokens: Vec<String>,
        merges: Vec<(String, String)>,
        special_ids: Vec<u32>,
        eos: u32,
        pad: Option<u32>,
        ignore_merges: bool,
    ) -> Result<Self> {
        if eos as usize >= tokens.len()
            || pad.is_some_and(|p| p as usize >= tokens.len())
            || special_ids.iter().any(|&i| i as usize >= tokens.len())
        {
            return Err(TokenizerError::MissingMetadata("valid special token IDs"));
        }
        let mut tok = Self::from_qwen3_bpe_parts(tokens, merges, special_ids, eos)?;
        tok.pre = PreTokenizer::Qwen4;
        tok.ignore_merges = ignore_merges;
        tok.pad = pad;
        let qwen4_delims: Vec<u32> = tok
            .special_tokens
            .iter()
            .filter(|(s, _)| matches!(s.as_str(), "<think>" | "</think>" | "<tool_call>" | "</tool_call>"))
            .map(|(_, id)| *id)
            .collect();
        tok.mark_control_ids(&qwen4_delims);
        Ok(tok)
    }

    /// Mark additional token IDs (e.g. Hugging Face `added_tokens` flagged `"special": true`)
    /// as control tokens so [`Self::literal`] breaks user-supplied spellings of them.
    pub fn mark_control_ids(&mut self, ids: &[u32]) {
        for &id in ids {
            if let Some(s) = self.tokens.get(id as usize) {
                if !s.is_empty() && !self.control_ids[id as usize] {
                    self.control.insert(s);
                    self.control_ids[id as usize] = true;
                }
            }
        }
    }

    /// Construct a GPT-4o / Inkling-2 (`o200k_base`) byte-level BPE tokenizer from HF `tokenizer.json` parts.
    pub fn from_gpt4o_bpe_parts(
        tokens: Vec<String>,
        merges: Vec<(String, String)>,
        special_ids: Vec<u32>,
        eos: u32,
        pad: Option<u32>,
    ) -> Result<Self> {
        if eos as usize >= tokens.len()
            || pad.is_some_and(|p| p as usize >= tokens.len())
            || special_ids.iter().any(|&i| i as usize >= tokens.len())
        {
            return Err(TokenizerError::MissingMetadata("valid special token IDs"));
        }
        let token_to_id = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let merges_rank = merges.into_iter().enumerate().map(|(i, m)| (m, i as u32)).collect();
        let mut special_tokens: Vec<_> = special_ids
            .into_iter()
            .map(|i| (tokens[i as usize].clone(), i))
            .filter(|t| !t.0.is_empty())
            .collect();
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let (control, control_ids) = control_tokens(
            tokens.len(),
            special_tokens
                .iter()
                .filter(|t| chat_marker(&t.0))
                .map(|t| (t.0.as_str(), t.1)),
        );
        Ok(Self {
            pre: PreTokenizer::Gpt4o,
            ignore_merges: true,
            model: TokenizerModel::Gpt2,
            tokens,
            token_to_id,
            scores: None,
            add_space_prefix: false,
            space_first_only: false,
            spm_by_merge_rank: false,
            token_types: None,
            merges_rank,
            bos: None,
            eos: Some(eos),
            unk: None,
            pad,
            special_tokens,
            control,
            control_ids,
        })
    }
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let model_name = gguf.get_str("tokenizer.ggml.model").unwrap_or("llama");
        let model = match model_name {
            "gpt2" => TokenizerModel::Gpt2,
            // "llama" is the SentencePiece-based llama.cpp identifier; "gemma4"
            // ships with both scores (all equal) and merges (BPE in
            // SentencePiece's alphabet): the SPM path takes it, merging by rank
            // (`spm_by_merge_rank`).
            "llama" | "gemma4" => TokenizerModel::Llama,
            "bert" => TokenizerModel::Bert,
            "rwkv" => TokenizerModel::Rwkv,
            other => TokenizerModel::Other(other.into()),
        };

        let tokens = match gguf.get("tokenizer.ggml.tokens")?.as_array() {
            Some(Array::String(v)) => v.clone(),
            _ => return Err(TokenizerError::MissingMetadata("tokenizer.ggml.tokens (string array)")),
        };

        let scores = match gguf.metadata().get("tokenizer.ggml.scores").and_then(|v| v.as_array()) {
            Some(Array::F32(v)) => Some(v.clone()),
            _ => None,
        };

        let token_types = match gguf.metadata().get("tokenizer.ggml.token_type").and_then(|v| v.as_array()) {
            Some(Array::I32(v)) => Some(v.clone()),
            _ => None,
        };

        let merges = match gguf.metadata().get("tokenizer.ggml.merges").and_then(|v| v.as_array()) {
            Some(Array::String(v)) => v.clone(),
            _ => Vec::new(),
        };

        let mut merges_rank = HashMap::with_capacity(merges.len());
        for (rank, m) in merges.iter().enumerate() {
            // Each merge is "left right" — split on first space.
            let mut split = m.splitn(2, ' ');
            let l = split.next().unwrap_or("");
            let r = split.next().unwrap_or("");
            if l.is_empty() || r.is_empty() { continue; }
            merges_rank.insert((l.to_string(), r.to_string()), rank as u32);
        }

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
        }

        let bos = gguf.get_u64("tokenizer.ggml.bos_token_id").ok().map(|v| v as u32);
        let eos = gguf.get_u64("tokenizer.ggml.eos_token_id").ok().map(|v| v as u32);
        let unk = gguf.get_u64("tokenizer.ggml.unknown_token_id").ok().map(|v| v as u32);
        let pad = gguf.get_u64("tokenizer.ggml.padding_token_id").ok().map(|v| v as u32);
        let add_space_prefix = gguf.get_bool("tokenizer.ggml.add_space_prefix").unwrap_or(true);
        let space_first_only = gguf.get_str("tokenizer.ggml.metaspace.prepend_scheme").is_ok_and(|s| s == "first");
        let spm_by_merge_rank = model_name == "gemma4" && !merges_rank.is_empty();

        // Build the special-token table: any token with type 3 (CONTROL) or 4
        // (USER_DEFINED). These need literal-string matching before BPE so multi-
        // char markers like `<|im_end|>` aren't shredded by byte-level BPE.
        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        if let Some(types) = &token_types {
            for (i, &t) in types.iter().enumerate() {
                if (t == 3 || t == 4) && i < tokens.len() {
                    let s = &tokens[i];
                    if !s.is_empty() {
                        special_tokens.push((s.clone(), i as u32));
                    }
                }
            }
        }
        // Longest-first so prefix-matching the wrong (shorter) token doesn't
        // win when a longer special is also a prefix.
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let (control, control_ids) = control_tokens(
            tokens.len(),
            special_tokens
                .iter()
                .filter(|(s, id)| token_types.as_ref().is_some_and(|t| t[*id as usize] == 3) || chat_marker(s))
                .map(|(s, id)| (s.as_str(), *id)),
        );

        // Select pretokenizer from `tokenizer.ggml.pre`: Qwen2/3.5 use NFC + single digits,
        // Qwen4 uses the same regex without NFC + `ignore_merges`, Inkling-2 / GPT-4o use
        // `o200k_base` with `ignore_merges`, others default to Llama-3.
        let pre_name = gguf.get_str("tokenizer.ggml.pre").ok();
        let pre = if model == TokenizerModel::Gpt2 {
            match pre_name {
                Some("qwen2" | "qwen35") => PreTokenizer::Qwen3,
                Some("qwen4") => PreTokenizer::Qwen4,
                Some("inkling2" | "gpt-4o" | "gpt4o") => PreTokenizer::Gpt4o,
                Some("minicpm5") => PreTokenizer::MiniCpm5,
                _ => PreTokenizer::Llama3,
            }
        } else {
            PreTokenizer::Llama3
        };
        let ignore_merges = model == TokenizerModel::Gpt2
            && matches!(pre_name, Some("lfm2" | "qwen4" | "inkling2" | "gpt-4o" | "gpt4o"));
        Ok(Self {
            pre,
            ignore_merges,
            model,
            tokens,
            token_to_id,
            scores,
            add_space_prefix,
            space_first_only,
            spm_by_merge_rank,
            token_types,
            merges_rank,
            bos,
            eos,
            unk,
            pad,
            special_tokens,
            control,
            control_ids,
        })
    }

    pub fn model(&self) -> &TokenizerModel { &self.model }
    pub fn vocab_size(&self) -> usize { self.tokens.len() }
    pub fn bos(&self) -> Option<u32> { self.bos }
    pub fn eos(&self) -> Option<u32> { self.eos }
    pub fn unk(&self) -> Option<u32> { self.unk }
    pub fn pad(&self) -> Option<u32> { self.pad }

    pub fn token(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// Reverse lookup: token literal -> id. Useful for finding special tokens
    /// like `<|im_end|>` / `<end_of_turn>` to use as stop signals during chat
    /// generation.
    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.token_to_id.get(s).copied()
    }

    /// `text` as a message's words inside a prompt: what it spells of this vocabulary's control tokens stays text when
    /// the prompt is encoded, and reads as what was written ([`literal`]). `keep` is a spelling to leave whole.
    pub fn literal<'a>(&self, text: &'a str, keep: Option<&str>) -> Cow<'a, str> {
        literal::mark(text, keep, |bytes| self.control.opens(bytes))
    }

    /// Encode `text` into token ids. If `add_bos` and a BOS token is defined,
    /// it's prepended. Special tokens are matched wherever they are spelled;
    /// text from anyone but the caller goes through [`Self::literal`] first.
    pub fn encode(&self, text: &str, add_bos: bool) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        if add_bos {
            if let Some(b) = self.bos { ids.push(b); }
        }
        match self.model {
            TokenizerModel::Gpt2 => bpe::encode(self, text, &mut ids)?,
            TokenizerModel::Llama => spm::encode(self, text, &mut ids)?,
            TokenizerModel::Bert | TokenizerModel::Rwkv | TokenizerModel::Other(_) => {
                return Err(TokenizerError::UnsupportedEncoder(format!("{:?}", self.model)));
            }
        }
        Ok(ids)
    }

    /// Decode token ids back into text. Best-effort: unknown ids are skipped.
    pub fn decode(&self, ids: &[u32]) -> String {
        match self.model {
            TokenizerModel::Gpt2 => bpe::decode(self, ids),
            TokenizerModel::Llama => spm::decode(self, ids),
            TokenizerModel::Bert | TokenizerModel::Rwkv | TokenizerModel::Other(_) => {
                ids.iter().filter_map(|&id| self.token(id)).collect()
            }
        }
    }

    /// Incrementally decode a single token into `out`, holding any incomplete trailing UTF-8
    /// multi-byte sequence in `pending` until subsequent tokens complete it. Calling this for
    /// each token in `ids` followed by [`Self::flush_incremental`] yields the exact same string
    /// as [`Self::decode`] in O(1) amortized time per token instead of O(N²).
    pub fn decode_token_incremental(&self, id: u32, pending: &mut Vec<u8>, out: &mut String) {
        let Some(s) = self.token(id) else { return };
        match self.model {
            TokenizerModel::Gpt2 => {
                byte_encoder::push_visible_bytes(s, pending);
                drain_valid_utf8(pending, out);
            }
            TokenizerModel::Llama => {
                if let Some(byte) = spm::parse_byte_fallback(s) {
                    pending.push(byte);
                    drain_valid_utf8(pending, out);
                    return;
                }
                Self::flush_incremental(pending, out);
                if let Some(types) = self.token_types() {
                    if let Some(&ty) = types.get(id as usize) {
                        if matches!(ty, 2 | 3 | 5) {
                            return;
                        }
                        if ty == 4 {
                            out.push_str(s);
                            return;
                        }
                    }
                }
                out.push_str(&s.replace(spm::SPM_SPACE_STR, " "));
            }
            TokenizerModel::Bert | TokenizerModel::Rwkv | TokenizerModel::Other(_) => {
                Self::flush_incremental(pending, out);
                out.push_str(s);
            }
        }
    }

    /// Flush any incomplete UTF-8 bytes held in `pending` at end-of-stream (matching
    /// `String::from_utf8_lossy`).
    pub fn flush_incremental(pending: &mut Vec<u8>, out: &mut String) {
        if !pending.is_empty() {
            out.push_str(&String::from_utf8_lossy(pending));
            pending.clear();
        }
    }

    pub(crate) fn id_of(&self, s: &str) -> Option<u32> {
        self.token_to_id.get(s).copied()
    }

    /// Whether `id` is a token plain text never gives: [`Self::literal`]'s, for the encoders' merging, which must not
    /// put back together a piece by piece what the specials pass let through. (A spelling that is not marked never gets
    /// that far: it was cut out as a special.)
    pub(crate) fn is_control(&self, id: u32) -> bool {
        self.control_ids.get(id as usize).copied().unwrap_or(false)
    }

    /// Special tokens (CONTROL/USER_DEFINED), sorted longest-first.
    /// Used by encoders to substitute multi-char markers before BPE/SPM.
    pub(crate) fn special_tokens(&self) -> &[(String, u32)] {
        &self.special_tokens
    }

    pub(crate) fn merges_rank(&self) -> &HashMap<(String, String), u32> {
        &self.merges_rank
    }

    pub(crate) fn scores(&self) -> Option<&[f32]> {
        self.scores.as_deref()
    }

    pub(crate) fn add_space_prefix(&self) -> bool {
        self.add_space_prefix
    }

    pub(crate) fn space_first_only(&self) -> bool {
        self.space_first_only
    }

    pub(crate) fn spm_by_merge_rank(&self) -> bool {
        self.spm_by_merge_rank
    }

    #[allow(dead_code)]
    pub(crate) fn token_types(&self) -> Option<&[i32]> {
        self.token_types.as_deref()
    }
}

/// Drain every complete UTF-8 prefix and truly-invalid byte sequence from `pending` into `out`,
/// keeping only an incomplete trailing multi-byte sequence (1..3 bytes) for the next token.
fn drain_valid_utf8(pending: &mut Vec<u8>, out: &mut String) {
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
                    out.push_str(std::str::from_utf8(&pending[..valid]).expect("valid utf8 prefix"));
                    pending.drain(..valid);
                }
                if let Some(err_len) = e.error_len() {
                    out.push('\u{FFFD}');
                    pending.drain(..err_len);
                } else {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod incremental_decode_tests {
    use super::*;

    #[test]
    fn incremental_bpe_matches_full_decode_across_split_utf8_and_invalid_bytes() {
        let emoji = "🚀".as_bytes(); // 4 bytes: F0 9F 9A 80
        let tokens = vec![
            byte_encoder::bytes_to_visible(b"Hello "),
            byte_encoder::bytes_to_visible(&emoji[..2]),
            byte_encoder::bytes_to_visible(&emoji[2..]),
            byte_encoder::bytes_to_visible(&[0xFF]),
            byte_encoder::bytes_to_visible(b" world"),
            byte_encoder::bytes_to_visible(&[0xF0, 0x9F]), // incomplete at EOF
            "<|im_end|>".to_string(),
        ];
        let tok = Tokenizer::from_qwen3_bpe_parts(tokens, vec![], vec![6], 6).unwrap();
        let ids = [0u32, 1, 2, 3, 4, 5];
        let mut pending = Vec::new();
        let mut inc = String::new();
        for &id in &ids {
            tok.decode_token_incremental(id, &mut pending, &mut inc);
        }
        // Before flush, incomplete trailing sequence [0xF0, 0x9F] is held back (no spurious FFFD).
        assert_eq!(inc, "Hello 🚀\u{FFFD} world");
        Tokenizer::flush_incremental(&mut pending, &mut inc);
        assert_eq!(inc, tok.decode(&ids));
    }

    #[test]
    fn qwen4_bpe_preserves_nfd_applies_ignore_merges_and_splits_digits() {
        // Decomposed "e\u{0301}" (bytes: 0x65, 0xCC, 0x81) vs precomposed "é" (0xC3, 0xA9).
        let mut tokens: Vec<String> = (0u8..=255).map(|b| byte_encoder::bytes_to_visible(&[b])).collect();
        let precomposed = tokens.len() as u32;
        tokens.push(byte_encoder::bytes_to_visible("é".as_bytes()));
        let whole_word = tokens.len() as u32;
        tokens.push(byte_encoder::bytes_to_visible(b"hello"));
        let im_end = tokens.len() as u32;
        tokens.push("<|im_end|>".to_string());
        let endoftext = tokens.len() as u32;
        tokens.push("<|endoftext|>".to_string());

        let q4 = Tokenizer::from_qwen4_bpe_parts(
            tokens.clone(),
            vec![],
            vec![im_end, endoftext],
            im_end,
            Some(endoftext),
            true,
        )
        .unwrap();
        assert_eq!(q4.eos(), Some(im_end));
        assert_eq!(q4.pad(), Some(endoftext));
        // Qwen4 has normalizer=null: decomposed e + combining acute is NOT folded into precomposed é.
        let nfd_ids = q4.encode("e\u{0301}", false).unwrap();
        assert_eq!(nfd_ids, vec![0x65, 0xCC, 0x81]);
        assert!(!nfd_ids.contains(&precomposed));
        // ignore_merges=true hits whole pretoken directly even with empty merges.
        assert_eq!(q4.encode("hello", false).unwrap(), vec![whole_word]);
        // Digits split individually and special tokens match literally.
        assert_eq!(q4.encode("42<|im_end|>", false).unwrap(), vec![b'4' as u32, b'2' as u32, im_end]);

        // Contrast with Qwen3 (NFC normalizer + no ignore_merges).
        let q3 = Tokenizer::from_qwen3_bpe_parts(tokens, vec![], vec![im_end, endoftext], im_end).unwrap();
        assert_eq!(q3.encode("e\u{0301}", false).unwrap(), vec![0xC3, 0xA9]);
        assert_eq!(q3.encode("hello", false).unwrap(), b"hello".iter().map(|&b| b as u32).collect::<Vec<_>>());
    }
}
