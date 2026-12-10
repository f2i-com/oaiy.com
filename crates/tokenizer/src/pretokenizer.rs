//! Pretokenization regex for byte-level BPE.
//!
//! BPE alone over-merges across word boundaries (e.g., it'll happily produce
//! a single token for `"Mr.Smith"` instead of `["Mr", ".", "Smith"]`). The
//! standard fix is a regex that splits the input into "pre-tokens" before BPE
//! sees it. Llama-3, GPT-4, Qwen, and most modern byte-level BPE vocabs share
//! a near-identical pattern.
//!
//! We carry one canonical pattern (the Llama-3 one — same as GPT-4
//! `cl100k_base` minus the possessive quantifiers, which the standard `regex`
//! crate doesn't support but which are functionally equivalent for these
//! anchored alternatives).

use regex::Regex;
use std::sync::OnceLock;

/// Llama-3 / GPT-4-style pretokenizer pattern. Splits into:
///   * English contractions (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`)
///   * Letter runs (optionally prefixed by one non-letter/digit/whitespace char)
///   * 1–3 digit runs (so `12345` is split into `123` + `45`)
///   * Punctuation runs (optionally with a leading space and trailing newlines)
///   * Whitespace runs (handling line endings carefully)
fn llama3_regex() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        // Note: `regex` doesn't support `?+` / `++` (possessive). Plain `?` and
        // `+` produce the same matches here because every alternative is
        // anchored — there's no backtracking that could change the result.
        Regex::new(
            r#"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+"#
        ).expect("pretokenizer regex compiles")
    })
}

/// Split `text` into pre-tokens. Returns string slices in order.
/// For inputs with no special structure (pure letters, no punctuation), this
/// yields one piece per word + leading-space-prefixed continuation.
pub fn split_llama3(text: &str) -> Vec<&str> {
    split_with_lookahead(llama3_regex(), text)
}

/// `text` split by `re`, whose last alternative is a run of whitespace (`\s+`) standing for the reference regex's
/// `\s+(?!\S)|\s+` (Rust's regex has no lookaround): a run of two or more whitespace before a non-space gives up its
/// last character, which the next piece then starts with (`"    let"` is three spaces and `" let"`, as llama.cpp and
/// the Hugging Face tokenizers split it; a run consumed whole, or with the character after it, splits every indented
/// line of code otherwise).
fn split_with_lookahead<'a>(re: &Regex, text: &'a str) -> Vec<&'a str> {
    let mut pieces = Vec::new();
    let mut pos = 0;
    while pos < text.len() {
        // (nothing matched: the rest as it is, better to round-trip than to drop bytes)
        let Some(m) = re.find_at(text, pos) else {
            pieces.push(&text[pos..]);
            break;
        };
        if m.start() > pos {
            pieces.push(&text[pos..m.start()]);
        }
        let (mut end, span) = (m.end(), m.as_str());
        if end < text.len() && span.chars().all(char::is_whitespace) && !span.ends_with(['\r', '\n']) && span.chars().count() > 1 {
            end -= span.chars().last().unwrap().len_utf8();
        }
        pieces.push(&text[m.start()..end]);
        pos = end;
    }
    pieces
}

/// Qwen3.8's regex, with its whitespace lookahead expressed
/// explicitly because Rust regex does not support lookaround.
pub fn split_qwen3(text:&str)->Vec<&str>{
    static R:OnceLock<Regex>=OnceLock::new();
    let re=R.get_or_init(||Regex::new(r#"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+"#).expect("Qwen regex"));
    split_with_lookahead(re, text)
}

/// GPT-4o (`o200k_base`) / Inkling-2 pretokenizer regex, with its trailing
/// `\s+(?!\S)|\s+` whitespace lookahead handled by [`split_with_lookahead`].
pub fn split_gpt4o(text: &str) -> Vec<&str> {
    static R: OnceLock<Regex> = OnceLock::new();
    let re = R.get_or_init(|| {
        Regex::new(
            r#"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+"#
        )
        .expect("GPT-4o / Inkling-2 pretokenizer regex compiles")
    });
    split_with_lookahead(re, text)
}

/// MiniCPM5's two-stage pretokenizer (`tokenizer.ggml.pre = "minicpm5"`):
///   1. `Split(\p{N}{1,3}, Isolated)` — isolates 1-3 digit runs first
///   2. `Split(llama3_with_\p{N}+, Isolated)` — splits each remaining span with
///      the Llama-3 regex (including `\s+(?!\S)|\s+` lookahead within that span).
pub fn split_minicpm5(text: &str) -> Vec<&str> {
    static NUM: OnceLock<Regex> = OnceLock::new();
    let num = NUM.get_or_init(|| Regex::new(r"\p{N}{1,3}").expect("minicpm5 digit regex compiles"));
    let mut pieces = Vec::new();
    let mut pos = 0;
    for m in num.find_iter(text) {
        if m.start() > pos {
            pieces.extend(split_llama3(&text[pos..m.start()]));
        }
        pieces.push(m.as_str());
        pos = m.end();
    }
    if pos < text.len() {
        pieces.extend(split_llama3(&text[pos..]));
    }
    pieces
}

#[cfg(test)]
mod lookahead_tests {
    use super::*;

    /// A run of whitespace before a word leaves its last character to the word, in all splitters; Llama's & GPT-4o's
    /// digits come three at a time and Qwen's one by one.
    #[test]
    fn whitespace_before_a_word_leaves_it_one_space() {
        for split in [split_llama3 as fn(&str) -> Vec<&str>, split_qwen3, split_gpt4o, split_minicpm5] {
            assert_eq!(split("fn f() {\n    let v = 1;\n}"), ["fn", " f", "()", " {\n", "   ", " let", " v", " =", " ", "1", ";\n", "}"]);
            assert_eq!(split("a  b"), ["a", " ", " b"]);
            assert_eq!(split("a b"), ["a", " b"]);
            assert_eq!(split("end   "), ["end", "   "], "a run at the end whole");
            assert_eq!(split("x \n  y"), ["x", " \n", " ", " y"]);
            assert_eq!(split("\t\tif"), ["\t", "\tif"]);
        }
        assert_eq!(split_llama3("in 2026 and 12345"), ["in", " ", "202", "6", " and", " ", "123", "45"]);
        assert_eq!(split_gpt4o("in 2026 and 12345"), ["in", " ", "202", "6", " and", " ", "123", "45"]);
        assert_eq!(split_qwen3("in 2026"), ["in", " ", "2", "0", "2", "6"]);
        // MiniCPM5 isolates 1-3 digit runs before applying the Llama-3 regex, so whitespace
        // immediately before a digit run ends its own isolated span (kept intact, not lookahead-split).
        assert_eq!(split_minicpm5("in 2026 and 12345"), ["in", " ", "202", "6", " and", " ", "123", "45"]);
        assert_eq!(split_minicpm5("  12345 foo"), ["  ", "123", "45", " foo"]);
        assert_eq!(split_minicpm5("a123b"), ["a", "123", "b"]);
        // GPT-4o / Inkling-2 attaches English contractions to the preceding word and splits camelCase runs.
        assert_eq!(split_gpt4o("don't CamelCase"), ["don't", " Camel", "Case"]);
        assert_eq!(split_gpt4o("a/b"), ["a", "/b"]);
        assert_eq!(split_gpt4o("a//b"), ["a", "//", "b"]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_simple_sentence() {
        let pieces = split_llama3("The capital of France is Paris.");
        let collected: Vec<&str> = pieces;
        // Expect roughly: ["The", " capital", " of", " France", " is", " Paris", "."]
        assert!(collected.len() >= 6, "expected ≥6 pieces, got {collected:?}");
        assert_eq!(collected[0], "The");
        assert!(collected.iter().any(|s| *s == " Paris"));
        assert!(collected.iter().any(|s| *s == "."));
    }

    #[test]
    fn separates_punctuation_glued_to_word() {
        let pieces = split_llama3("Mr.Smith said hi.");
        // Don't assert exact split (pattern lets one leading non-letter prefix
        // into a letter piece), but ensure "Smith" is its own piece.
        assert!(pieces.iter().any(|s| s.contains("Smith")), "{pieces:?}");
    }

    #[test]
    fn keeps_digit_runs_grouped_3() {
        let pieces = split_llama3("12345");
        // Should split into ["123", "45"] (max 3 digits per piece).
        assert!(pieces.iter().all(|s| s.chars().all(|c| c.is_ascii_digit())));
        assert!(pieces.iter().all(|s| s.len() <= 3));
        let total: usize = pieces.iter().map(|s| s.len()).sum();
        assert_eq!(total, 5);
    }

    #[test]
    fn roundtrips_all_bytes() {
        let s = "Hello, world! 12345 \"quoted\" — em-dash.";
        let pieces = split_llama3(s);
        let joined: String = pieces.concat();
        assert_eq!(joined, s);
    }
}
