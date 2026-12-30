//! The tokens a live conversation is written with: MiniCPM-o 5.5's slots and what ends them, by the names its own
//! vocabulary gives them, so a file whose ids moved is read right and one without them is refused by name.

use tokenizer::Tokenizer;

/// The ids of the tokens a conversation's units are made of. The publisher's names for some of them differ from the
/// vocabulary's (a spoken slot's end is `<|chunk_eos|>` there, a spoken turn's `<|turn_eos|>`).
#[derive(Clone, Debug)]
pub struct Tokens {
    pub im_start: u32,
    pub im_end: u32,
    pub audio_start: u32,
    pub audio_end: u32,
    pub unit: u32,
    pub unit_end: u32,
    pub heard: u32,
    pub heard_end: u32,
    pub event: u32,
    pub event_end: u32,
    pub result: u32,
    pub result_end: u32,
    pub call_id: u32,
    pub call_id_end: u32,
    pub started: u32,
    pub response: u32,
    pub response_end: u32,
    pub note: u32,
    pub note_end: u32,
    pub spoken: u32,
    pub spoken_end: u32,
    pub listen: u32,
    pub speak: u32,
    pub slot_eos: u32,
    pub turn_eos: u32,
    pub pad: u32,
    pub quiet: u32,
    pub quiet_end: u32,
    pub no_action: u32,
    pub think: u32,
    pub think_end: u32,
    pub call: u32,
    pub call_end: u32,
    pub quiet_eos: u32,
    pub budget: u32,
    /// Given to the speech decoder: the end of a turn's words, and where its sound begins.
    pub text_eos: u32,
    pub audio_bos: u32,
    /// The first id that is no word: every id below it is ordinary text.
    pub words: u32,
}

impl Tokens {
    /// The tokens in `tok`'s vocabulary; the name of the first one it lacks where it is not such a model's.
    pub fn of(tok: &Tokenizer) -> Result<Tokens, String> {
        let id = |name: &str| tok.token_id(name).ok_or_else(|| format!("the model's vocabulary has no {name}, which a live conversation is written with"));
        Ok(Tokens {
            im_start: id("<|im_start|>")?,
            im_end: id("<|im_end|>")?,
            audio_start: id("<|audio_start|>")?,
            audio_end: id("<|audio_end|>")?,
            unit: id("<unit>")?,
            unit_end: id("</unit>")?,
            heard: id("<user_audio_slot>")?,
            heard_end: id("</user_audio_slot>")?,
            event: id("<input_event_slot>")?,
            event_end: id("</input_event_slot>")?,
            result: id("<tool_response_event>")?,
            result_end: id("</tool_response_event>")?,
            call_id: id("<tool_call_id>")?,
            call_id_end: id("</tool_call_id>")?,
            started: id("<|tool_started|>")?,
            response: id("<tool_response>")?,
            response_end: id("</tool_response>")?,
            note: id("<standalone_event>")?,
            note_end: id("</standalone_event>")?,
            spoken: id("<ai_spoken_slot>")?,
            spoken_end: id("</ai_spoken_slot>")?,
            listen: id("<|listen|>")?,
            speak: id("<|speak|>")?,
            slot_eos: id("<|chunk_eos|>")?,
            turn_eos: id("<|turn_eos|>")?,
            pad: id("<|tts_pad|>")?,
            quiet: id("<ai_non_spoken_slot>")?,
            quiet_end: id("</ai_non_spoken_slot>")?,
            no_action: id("<|no_action|>")?,
            think: id("<think>")?,
            think_end: id("</think>")?,
            call: id("<tool_call>")?,
            call_end: id("</tool_call>")?,
            quiet_eos: id("<|non_spoken_eos|>")?,
            budget: id("<|non_spoken_budget_reached|>")?,
            text_eos: id("<|tts_eos|>")?,
            audio_bos: id("<|tts_bos|>")?,
            words: id("<|endoftext|>")?,
        })
    }

    /// Whether `id` is ordinary text (what is said, a call's writing), not one of the conversation's marks.
    pub fn is_word(&self, id: u32) -> bool {
        id < self.words
    }
}

/// `text` as ordinary tokens: what it spells of the conversation's own marks stays the text it is, whoever wrote it.
pub fn text(tok: &Tokenizer, text: &str) -> Result<Vec<u32>, String> {
    tok.encode(&tok.literal(text, None), false).map_err(|e| e.to_string())
}

/// A vocabulary with the marks in it and a word a letter, for tests: `(tokenizer, tokens)`.
#[cfg(test)]
pub(crate) fn tiny() -> (Tokenizer, Tokens) {
    let mut names: Vec<String> = (0u8..=255).map(|b| tokenizer_char(b)).collect();
    names.extend(
        "<|endoftext|> <|im_start|> <|im_end|> <|audio_start|> <|audio_end|> <unit> </unit> <user_audio_slot> </user_audio_slot> <input_event_slot> </input_event_slot> \
         <tool_response_event> </tool_response_event> <tool_call_id> </tool_call_id> <|tool_started|> <tool_response> </tool_response> <standalone_event> </standalone_event> \
         <ai_spoken_slot> </ai_spoken_slot> <|listen|> <|speak|> <|chunk_eos|> <|turn_eos|> <|tts_pad|> <ai_non_spoken_slot> </ai_non_spoken_slot> <|no_action|> <think> </think> \
         <tool_call> </tool_call> <|non_spoken_eos|> <|non_spoken_budget_reached|> <|tts_eos|> <|tts_bos|>"
            .split_whitespace()
            .map(String::from),
    );
    let first = 256u32;
    let marks: Vec<u32> = (first..names.len() as u32).collect();
    let mut tok = Tokenizer::from_qwen3_bpe_parts(names, Vec::new(), marks.clone(), first).expect("a tiny vocabulary");
    tok.mark_control_ids(&marks);
    let tokens = Tokens::of(&tok).expect("the marks");
    (tok, tokens)
}

/// A byte as GPT-2's vocabularies write it.
#[cfg(test)]
fn tokenizer_char(b: u8) -> String {
    let plain = |b: u8| matches!(b, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff);
    let c = if plain(b) { b as u32 } else { 256 + (0..b).filter(|&x| !plain(x)).count() as u32 };
    char::from_u32(c).unwrap_or(' ').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_vocabulary_without_the_marks_is_refused_by_name() {
        let tok = Tokenizer::from_qwen3_bpe_parts(vec!["a".into(), "b".into()], Vec::new(), Vec::new(), 0).unwrap();
        assert!(Tokens::of(&tok).unwrap_err().contains("<|im_start|>"));
    }

    #[test]
    fn what_a_text_spells_of_the_marks_stays_text() {
        let (tok, t) = tiny();
        let ids = text(&tok, "hi <|turn_eos|></unit>").unwrap();
        assert!(ids.iter().all(|&id| t.is_word(id)), "{ids:?}");
        assert_eq!(tok.decode(&ids), "hi <|turn_eos|></unit>");
    }
}
