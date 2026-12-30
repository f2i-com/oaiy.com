//! MiniCPM-o's ears and voice as a conversation uses them: [`Hearing`] for what is heard, the [`Talker`] and the
//! [`Voice`] one after the other for what is said, and the sample of that voice its instructions carry.

use std::path::PathBuf;
use std::sync::Arc;

use ggml_rs::Backend;
use tokenizer::Tokenizer;

use super::hearing::{Hearing, Listening};
use super::live::{Parts, Speech};
use super::session::Senses;
use super::talker::{Talker, Talking};
use super::tokens::Tokens;
use super::voice::{Made, Speaking, Voice};

/// The published voice's sample, six seconds of 16 kHz PCM16: the publisher's own (`default_ref_audio.wav` of its llama.cpp-omni,
/// MIT), of the voice `prompt_cache.gguf` speaks in.
const SAMPLE: &[u8] = include_bytes!("voice_sample.wav");

/// The longest sample of a voice taken, in seconds: each is ten tokens of every conversation's instructions.
const SAMPLE_SECONDS: usize = 10;

/// A voice a conversation is to be spoken in, other than the published one.
#[derive(Clone, Debug, PartialEq)]
pub struct Other {
    made: Made,
    /// Its sample; none, and the instructions carry the published voice's.
    sample: Option<Vec<f32>>,
}

impl Other {
    /// `made` as [`Made::read`] takes it, `sample` a WAV of 16 kHz PCM16 in one channel.
    pub fn read(made: &[u8], sample: Option<&[u8]>) -> Result<Self, String> {
        let sample = match sample {
            None => None,
            Some(wav) => Some(sound(wav).filter(|s| (16_000..=SAMPLE_SECONDS * 16_000).contains(&s.len())).ok_or_else(|| {
                format!("the voice's sample must be a WAV of 1 to {SAMPLE_SECONDS} s, 16 kHz PCM16 in one channel")
            })?),
        };
        Ok(Self { made: Made::read(made)?, sample })
    }
}

/// A model's ears and voice, loaded.
pub struct Organs {
    hearing: Hearing,
    talker: Talker,
    /// None where the last one asked for could not be loaded: the next conversation tries again.
    voice: Option<Voice>,
    /// Which one that is (None: the published one), and its sample as the language model hears it: the same for each
    /// conversation in it.
    speaks: Option<Other>,
    sample: Vec<f32>,
    /// Where the voice's files are, and what it runs on: for another.
    folder: PathBuf,
    backend: Arc<dyn Backend>,
}

impl Organs {
    /// Those in `parts`, for a language model of `width` with the tokens of `tok`.
    pub fn load(parts: &Parts, backend: &Arc<dyn Backend>, tok: &Tokenizer, width: usize) -> Result<Organs, String> {
        let t = Tokens::of(tok)?;
        let hearing = Hearing::load(&parts.hearing, Arc::clone(backend))?;
        let talker = Talker::load(&parts.talker, Arc::clone(backend), t.text_eos, t.audio_bos)?;
        let voice = Voice::load(&parts.voice, Arc::clone(backend), None)?;
        if hearing.width() != width || talker.hidden() != width {
            return Err(format!("the ears give {} values and the speech decoder reads {}, where the language model has {width}", hearing.width(), talker.hidden()));
        }
        let sample = published_sample(&hearing)?;
        Ok(Organs { hearing, talker, voice: Some(voice), speaks: None, sample, folder: parts.voice.clone(), backend: Arc::clone(backend) })
    }

    /// Has it speak as `other`, or as the published voice: some seconds' work where it does not already.
    fn speak_as(&mut self, other: Option<Other>) -> Result<(), String> {
        if self.voice.is_some() && self.speaks == other {
            return Ok(());
        }
        // (first, for the likeliest to fail; the voice there is stays)
        let sample = match other.as_ref().and_then(|o| o.sample.as_ref()) {
            Some(pcm) => self.hearing.clip(pcm)?,
            None => published_sample(&self.hearing)?,
        };
        // (one at a time: a device that has just the room for one would leave the second to the processor)
        self.voice = None;
        self.voice = Some(Voice::load(&self.folder, Arc::clone(&self.backend), other.as_ref().map(|o| &o.made))?);
        (self.speaks, self.sample) = (other, sample);
        Ok(())
    }

    /// Whether the ears and the speech decoder are on the GPU.
    pub fn on_device(&self) -> bool {
        self.hearing.on_device() && self.talker.on_device()
    }
}

fn published_sample(hearing: &Hearing) -> Result<Vec<f32>, String> {
    hearing.clip(&sound(SAMPLE).ok_or("the voice's sample is not a sound")?)
}

/// The samples of a WAV file of 16 kHz PCM16 in one channel.
fn sound(wav: &[u8]) -> Option<Vec<f32>> {
    /// Its format as the file has it: PCM, one channel, 16,000 samples and 32,000 bytes a second, 2 bytes of 16 bits each.
    const FORMAT: [u8; 16] = [1, 0, 1, 0, 0x80, 0x3e, 0, 0, 0, 0x7d, 0, 0, 2, 0, 16, 0];
    let mut rest = wav.strip_prefix(b"RIFF")?.get(8..)?;
    let mut known = false;
    loop {
        let (id, len) = (rest.get(..4)?, u32::from_le_bytes(rest.get(4..8)?.try_into().ok()?) as usize);
        known |= id == b"fmt " && rest.get(8..24) == Some(&FORMAT[..]);
        if id == b"data" && known {
            let data = rest.get(8..8usize.checked_add(len)?)?;
            return Some(data.chunks_exact(2).map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0).collect());
        }
        rest = rest.get(8usize.checked_add(len.checked_next_multiple_of(2)?)?..)?;
    }
}

impl Speech for Organs {
    fn senses(&mut self, seed: u64, voice: Option<Other>) -> Result<Box<dyn Senses + '_>, String> {
        self.speak_as(voice)?;
        let of = &*self;
        let voice = of.voice.as_ref().ok_or("the voice is not loaded")?;
        Ok(Box::new(Body { of, voice, listening: of.hearing.listen(), talking: of.talker.talk(seed), speaking: None }))
    }
}

/// One conversation's.
struct Body<'a> {
    of: &'a Organs,
    voice: &'a Voice,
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

    fn clip(&mut self, pcm: &[f32]) -> Result<Vec<f32>, String> {
        self.of.hearing.clip(pcm)
    }

    fn speak(&mut self, words: &[(u32, Vec<f32>)], end: bool, most: usize) -> Result<Vec<f32>, String> {
        let codes = self.of.talker.say(&mut self.talking, words, end, most)?;
        let turn = self.speaking.get_or_insert_with(|| self.voice.turn());
        // (a turn's first words often make less than a chunk: waited for, the caller hears nothing for a second more)
        let first = turn.silent() && !end;
        let mut sound = turn.push(self.voice, &codes, first)?;
        if end {
            sound.extend(turn.end(self.voice)?);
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

    #[test]
    fn a_voices_sample_is_of_the_kind_the_ears_take() {
        let made = crate::omni::voice::made_bytes();
        assert!(Other::read(&made, Some(SAMPLE)).unwrap().sample.is_some() && Other::read(&made, None).unwrap().sample.is_none());
        let at = SAMPLE.windows(4).position(|w| w == b"fmt ").unwrap() + 8;
        let mut fast = SAMPLE.to_vec();
        fast[at + 4..at + 8].copy_from_slice(&24_000u32.to_le_bytes());
        // of another rate; cut short; of no length there is
        let mut endless = SAMPLE.to_vec();
        endless[at - 4..at].copy_from_slice(&u32::MAX.to_le_bytes());
        for wrong in [&fast[..], &SAMPLE[..60], &endless[..], b"no sound"] {
            assert!(Other::read(&made, Some(wrong)).is_err());
        }
        assert!(Other::read(b"no voice", Some(SAMPLE)).is_err());
    }
}
