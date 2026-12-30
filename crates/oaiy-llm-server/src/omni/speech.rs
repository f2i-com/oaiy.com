//! MiniCPM-o's ears and voice as a conversation uses them: [`Hearing`] for what is heard, the [`Talker`] and the
//! [`Voice`] one after the other for what is said, and the sample of that voice its instructions carry.

use std::sync::Arc;

use ggml_rs::Backend;
use tokenizer::Tokenizer;

use super::hearing::{Hearing, Listening};
use super::live::{Parts, Speech};
use super::session::Senses;
use super::talker::{Talker, Talking};
use super::tokens::Tokens;
use super::voice::{Speaking, Voice};

/// The voice's sample, six seconds of 16 kHz PCM16: the publisher's own (`default_ref_audio.wav` of its llama.cpp-omni,
/// MIT), of the voice `prompt_cache.gguf` speaks in.
const SAMPLE: &[u8] = include_bytes!("voice_sample.wav");

/// A model's ears and voice, loaded.
pub struct Organs {
    hearing: Hearing,
    talker: Talker,
    voice: Voice,
    /// The voice's sample as the language model hears it: the same for each conversation.
    sample: Vec<f32>,
}

impl Organs {
    /// Those in `parts`, for a language model of `width` with the tokens of `tok`.
    pub fn load(parts: &Parts, backend: &Arc<dyn Backend>, tok: &Tokenizer, width: usize) -> Result<Organs, String> {
        let t = Tokens::of(tok)?;
        let hearing = Hearing::load(&parts.hearing, Arc::clone(backend))?;
        let talker = Talker::load(&parts.talker, Arc::clone(backend), t.text_eos, t.audio_bos)?;
        let voice = Voice::load(&parts.voice, Arc::clone(backend))?;
        if hearing.width() != width || talker.hidden() != width {
            return Err(format!("the ears give {} values and the speech decoder reads {}, where the language model has {width}", hearing.width(), talker.hidden()));
        }
        let sample = hearing.clip(&sound(SAMPLE).ok_or("the voice's sample is not a sound")?)?;
        Ok(Organs { hearing, talker, voice, sample })
    }

    /// Whether the ears and the speech decoder are on the GPU.
    pub fn on_device(&self) -> bool {
        self.hearing.on_device() && self.talker.on_device()
    }
}

/// The samples of a PCM16 WAV file of one channel.
fn sound(wav: &[u8]) -> Option<Vec<f32>> {
    let mut rest = wav.strip_prefix(b"RIFF")?.get(8..)?;
    loop {
        let (id, len) = (rest.get(..4)?, u32::from_le_bytes(rest.get(4..8)?.try_into().ok()?) as usize);
        if id == b"data" {
            let data = rest.get(8..8 + len)?;
            return Some(data.chunks_exact(2).map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0).collect());
        }
        rest = rest.get(8 + len.next_multiple_of(2)..)?;
    }
}

impl Speech for Organs {
    fn senses(&self, seed: u64) -> Box<dyn Senses + '_> {
        Box::new(Body { of: self, listening: self.hearing.listen(), talking: self.talker.talk(seed), speaking: None })
    }
}

/// One conversation's.
struct Body<'a> {
    of: &'a Organs,
    listening: Listening,
    talking: Talking,
    /// The turn being said.
    speaking: Option<Speaking>,
}

impl Senses for Body<'_> {
    fn sample(&mut self) -> Result<Vec<f32>, String> {
        Ok(self.of.sample.clone())
    }

    fn hear(&mut self, pcm: &[f32]) -> Result<Vec<f32>, String> {
        self.listening.unit(&self.of.hearing, pcm)
    }

    fn speak(&mut self, words: &[(u32, Vec<f32>)], end: bool, most: usize) -> Result<Vec<f32>, String> {
        let codes = self.of.talker.say(&mut self.talking, words, end, most)?;
        let turn = self.speaking.get_or_insert_with(|| self.of.voice.turn());
        // (a turn's first words often make less than a chunk: waited for, the caller hears nothing for a second more)
        let first = turn.silent() && !end;
        let mut sound = turn.push(&self.of.voice, &codes, first)?;
        if end {
            sound.extend(turn.end(&self.of.voice)?);
            self.speaking = None;
        }
        Ok(sound)
    }

    fn fall_silent(&mut self) {
        self.talking.restart();
        self.speaking = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_voices_sample_is_six_seconds_of_sound() {
        let pcm = sound(SAMPLE).unwrap();
        assert!((90_000..100_000).contains(&pcm.len()), "{}", pcm.len());
        assert!(pcm.iter().any(|s| s.abs() > 0.1) && pcm.iter().all(|s| s.abs() <= 1.0));
        assert_eq!(sound(&SAMPLE[..60]), None);
        assert_eq!(sound(b"RIFFxxxxWAVE"), None);
    }
}
