//! MiniCPM-o's voice: the talker's audio tokens (25 a second) to 24 kHz sound.
//!
//! Three networks, one after another, all of them streaming: an upsampling conformer ([`encoder`]), a flow-matching
//! diffusion transformer that makes a mel spectrogram in five steps ([`flow`]), and a causal HiFT vocoder ([`vocoder`]).
//! They are read in place from the publisher's `token2wav-gguf` folder, whose `prompt_cache.gguf` is the published voice:
//! the caches the networks have after hearing a recording of it, which every turn starts from. Another voice ([`Made`]) is
//! a recording the networks hear here. They run on the CPU, or on the backend's device ([`chain`]).
//!
//! Ported from the publisher's MIT-licensed C++ (`tools/omni/token2wav` of the MiniCPM-o llama.cpp fork, its O5 path) and
//! Python (`utils.py` of the model's repository, for when a turn's tokens are spoken); the design is CosyVoice's and
//! Step-Audio's (Apache-2.0). One thing of theirs is left to the caller: they put silence before a turn's first sound
//! (0.16 s in the C++; as much as fills a second in the Python).

mod chain;
mod encoder;
mod flow;
mod layers;
mod made;
mod noise;
#[cfg(test)]
mod tests;
mod vocoder;

/// The bytes of a voice, such as they are, for the tests of those who read one.
#[cfg(test)]
pub(crate) fn made_bytes() -> Vec<u8> {
    made::tests::written(&[1.0; 192], &[7; 25], &[0; 25 * ROWS * 80])
}

use std::path::Path;
use std::sync::Arc;

use ggml_rs::Backend;

use encoder::Reach;
use layers::File;
pub use made::Made;
use noise::Stream;

/// Samples of sound a second.
const RATE: u32 = 24_000;
/// Tokens a full chunk speaks, and the tokens after them it has to have heard.
const CHUNK: usize = 25;
const LOOKAHEAD: usize = 3;
/// Spectrogram rows a token lasts.
const ROWS: usize = 2;
/// The newest spectrogram rows the networks look back over, behind the voice's recording's own.
const HISTORY: usize = 100;
/// The token of silence, and how many of them a turn starts with: its first sound would else begin in mid-air.
const SILENCE: u32 = 4218;
const SILENT_START: usize = 3;
/// Spectrogram rows of that start held flat at the chunk's quietest.
const FLAT_ROWS: usize = 2;
/// Tokens there must be for a flush to speak them, and tokens a turn has at least.
const FLUSH_FROM: usize = 10;
const SHORTEST: usize = 8;
/// Half the width (samples: 30 ms) of the dip in the sound where the silent start ends and the words begin.
const DIP: f64 = 720.0;
/// Every turn's noise, so that the same tokens are the same sound.
const SEED: u64 = 21;

/// The voice: its networks' weights, and what they have heard of it, which every turn starts with.
pub struct Voice {
    networks: Networks,
    vocoder: vocoder::Vocoder,
    vocabulary: usize,
}

enum Networks {
    Device(Box<chain::Device>),
    Cpu { encoder: encoder::Encoder, flow: flow::Flow, start: (encoder::Memory, flow::Memory) },
}

/// One spoken turn. To interrupt it, drop it.
pub struct Speaking {
    /// Tokens not yet spoken, or kept for the next chunk to lean on.
    waiting: Vec<u32>,
    spoke: bool,
    ended: bool,
    /// Rows of the spectrogram, and samples, so far.
    rows: u64,
    samples: u64,
    seed: u64,
    networks: Turn,
    vocoder: vocoder::Memory,
}

enum Turn {
    Device(chain::Memory),
    Cpu { encoder: encoder::Memory, flow: flow::Memory },
}

impl Voice {
    /// The voice of `folder` (the publisher's `token2wav-gguf`: `encoder`, `flow_extra`, `flow_matching`, `causal_hift`
    /// and `prompt_cache`, each a `.gguf`), on `backend`'s device where it runs chains and has the room, else on the CPU
    /// (always with `OAIY_NO_CHAIN` set). It speaks as `made`, or as the folder's own voice.
    pub fn load(folder: &Path, backend: Arc<dyn Backend>, made: Option<&Made>) -> Result<Self, String> {
        let open = |name: &str| File::open(folder, name);
        let (extra, prompt) = (open("flow_extra.gguf")?, open("prompt_cache.gguf")?);
        let (hift, matching, conformer) = (open("causal_hift.gguf")?, open("flow_matching.gguf")?, open("encoder.gguf")?);
        let vocoder = vocoder::Vocoder::load(&hift)?;
        let (steps, published) = flow::Flow::published_voice(&matching, &prompt)?;
        let mut flow = flow::Flow::load(&matching, &extra, steps, made.map_or(&published, |made| &made.speaker))?;
        if flow.mels != vocoder.mels {
            return Err(format!("the flow makes {} mels a row and the vocoder hears {}", flow.mels, vocoder.mels));
        }
        let tokens = made.map_or_else(|| encoder::Encoder::published_tokens(&prompt), |made| Ok(made.tokens.len()))?;
        let encoder = encoder::Encoder::load(&conformer, &extra, Reach::speaking(tokens), flow.mels)?;
        let start = match made {
            None => (encoder.published(&prompt)?, flow.published(&prompt)?),
            Some(made) => hear(made, &encoder::Encoder::load(&conformer, &extra, Reach::hearing(tokens), flow.mels)?, &mut flow)?,
        };
        let vocabulary = encoder.vocabulary;
        if std::env::var_os("OAIY_NO_CHAIN").is_none() {
            let weights = hift.bytes + matching.bytes + conformer.bytes;
            if let Some(device) = chain::Device::of(backend, &encoder, &flow, &start, &vocoder, weights) {
                return Ok(Self { networks: Networks::Device(Box::new(device)), vocoder: vocoder.without_network(), vocabulary });
            }
        }
        Ok(Self { networks: Networks::Cpu { encoder, flow, start }, vocoder, vocabulary })
    }

    /// Samples of sound a second.
    pub fn rate(&self) -> u32 {
        RATE
    }

    /// Tokens the talker can say: `0..vocabulary()`.
    pub fn vocabulary(&self) -> usize {
        self.vocabulary
    }

    /// Whether the networks run on a device, or on the CPU.
    pub fn on_device(&self) -> bool {
        matches!(self.networks, Networks::Device(_))
    }

    /// A new spoken turn, in the default voice. On a device turns share one memory of some 300 MB, one after another: two
    /// spoken at once have two while both last.
    pub fn turn(&self) -> Speaking {
        self.turn_with(SEED)
    }

    /// [`Self::turn`] with other noise: the same words, said a little differently.
    pub fn turn_with(&self, seed: u64) -> Speaking {
        let networks = match &self.networks {
            Networks::Device(device) => Turn::Device(device.turn()),
            Networks::Cpu { start: (encoder, flow), .. } => Turn::Cpu { encoder: encoder.clone(), flow: flow.clone() },
        };
        Speaking {
            waiting: vec![SILENCE; SILENT_START],
            spoke: false,
            ended: false,
            rows: 0,
            samples: 0,
            seed,
            networks,
            vocoder: vocoder::Memory::default(),
        }
    }
}

/// What a turn starts with in the voice `made`: the networks' memories once they have heard its recording.
fn hear(made: &Made, encoder: &encoder::Encoder, flow: &mut flow::Flow) -> Result<(encoder::Memory, flow::Memory), String> {
    if made.mels() != flow.mels {
        return Err(format!("the voice's recording has {} mels a row, where the flow makes {}", made.mels(), flow.mels));
    }
    if let Some(token) = made.tokens.iter().find(|&&t| t as usize >= encoder.vocabulary) {
        return Err(format!("the voice's recording has the token {token}, where there are {}", encoder.vocabulary));
    }
    // (its first tokens again behind its last stand for what followed: the publisher's way)
    let tokens = [&made.tokens[..], &made.tokens[..LOOKAHEAD]].concat();
    let mut heard = encoder.deaf();
    let lead = encoder.run(&tokens, false, &mut heard);
    let noise = noise::normal(!SEED, Stream::Flow, 0, made.mel.len());
    Ok((heard, flow.hear(&lead, &made.mel, noise)))
}

impl Speaking {
    /// Whether nothing of the turn has been spoken yet.
    pub fn silent(&self) -> bool {
        !self.spoke
    }

    /// More audio tokens; the sound that is settled now. `flush`: what can be spoken is spoken now, though a chunk is
    /// not full (the first words of a turn, or the last tokens of a unit), all but the last three tokens, which wait for
    /// what follows them. After an error the turn is over: drop it.
    pub fn push(&mut self, voice: &Voice, tokens: &[u32], flush: bool) -> Result<Vec<f32>, String> {
        if self.ended {
            return Err("the turn has ended".into());
        }
        if let Some(token) = tokens.iter().find(|&&t| t as usize >= voice.vocabulary()) {
            return Err(format!("{token} is not an audio token: there are {}", voice.vocabulary()));
        }
        self.waiting.extend_from_slice(tokens);
        let mut sound = Vec::new();
        while self.waiting.len() >= if flush { FLUSH_FROM } else { CHUNK + LOOKAHEAD } {
            let heard = self.waiting.len().min(CHUNK + LOOKAHEAD);
            let chunk = self.waiting[..heard].to_vec();
            sound.extend(self.speak(voice, &chunk, false)?);
            self.waiting.drain(..heard - LOOKAHEAD);
            self.spoke = true;
        }
        Ok(sound)
    }

    /// The turn's end: the rest of its sound.
    pub fn end(&mut self, voice: &Voice) -> Result<Vec<f32>, String> {
        let mut sound = self.push(voice, &[], false)?;
        let mut chunk = std::mem::take(&mut self.waiting);
        if !self.spoke {
            // a word or two alone would be cut off by the networks' edges
            chunk.resize(chunk.len().max(SHORTEST), SILENCE);
        }
        self.ended = true;
        sound.extend(self.speak(voice, &chunk, true)?);
        Ok(sound)
    }

    fn speak(&mut self, voice: &Voice, tokens: &[u32], last: bool) -> Result<Vec<f32>, String> {
        let mels = voice.vocoder.mels;
        let rows = ROWS * (tokens.len() - if last { 0 } else { LOOKAHEAD });
        let mut mel = Vec::new();
        if rows > 0 {
            let noise = noise::normal(self.seed, Stream::Flow, self.rows * mels as u64, rows * mels);
            mel = match (&voice.networks, &mut self.networks) {
                (Networks::Device(device), Turn::Device(memory)) => device.mel(tokens, last, &noise, memory)?,
                (Networks::Cpu { encoder, flow, .. }, Turn::Cpu { encoder: heard, flow: kept }) => {
                    flow.run(&encoder.run(tokens, last, heard), noise, kept)
                }
                _ => return Err("the turn is another voice's".into()),
            };
            if self.rows == 0 {
                flatten(&mut mel, mels);
            }
            self.rows += rows as u64;
        }
        let seed = self.seed;
        let breath = move |from: u64, len: usize| noise::even(seed, Stream::Breath, from, len);
        let Some(window) = voice.vocoder.listen(&mel, last, &breath, &mut self.vocoder) else { return Ok(Vec::new()) };
        let spectrum = match &voice.networks {
            Networks::Device(device) => device.network(&voice.vocoder, &window)?,
            Networks::Cpu { .. } => voice.vocoder.network(&window),
        };
        let mut sound = voice.vocoder.sound(&window, &spectrum);
        dip(&mut sound, self.samples);
        self.samples += sound.len() as u64;
        if sound.iter().any(|v| !v.is_finite()) {
            return Err("the voice's networks gave no sound".into());
        }
        Ok(sound)
    }
}

/// The first rows of a turn's spectrogram at each channel's least of the chunk: silence, whatever the network made of
/// starting there.
fn flatten(mel: &mut [f32], mels: usize) {
    for c in 0..mels {
        let least = mel.iter().skip(c).step_by(mels).copied().fold(f32::INFINITY, f32::min);
        mel.iter_mut().skip(c).step_by(mels).take(FLAT_ROWS).for_each(|v| *v = least);
    }
}

/// The dip where the silent start ends, for sound that begins at the turn's sample `from`.
fn dip(sound: &mut [f32], from: u64) {
    let centre = (SILENT_START * ROWS * vocoder::ROW) as f64;
    for (i, v) in sound.iter_mut().enumerate() {
        let away = ((from + i as u64) as f64 - centre).abs() / DIP;
        if away < 1.0 {
            *v = (*v as f64 * (0.5 - 0.5 * (std::f64::consts::PI * away).cos())) as f32;
        }
    }
}
