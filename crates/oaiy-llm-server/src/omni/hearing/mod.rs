//! MiniCPM-o's hearing: 16 kHz sound to rows of the language model's width, ten a second. The log-mel frames of the
//! sound ([`mel`]), Whisper medium's encoder and a projector ([`encoder`], on the CPU; [`chain`], on a device), each five
//! rows averaged into one. The weights are the publisher's audio GGUF's.
//!
//! Two ways of hearing, as the publisher's Python has them (`encode_audio_chunk` and `encode_audio_streaming` of
//! MiniCPM-o 5.5's `utils.py`, Apache-2.0, the streaming with FcDuplex's settings; the C++ of llama.cpp-omni, MIT, which
//! reads the same file, was compared):
//!
//! - [`Hearing::clip`], a whole sound (the voice sample in the system prompt): each 30 seconds by themselves, a second's
//!   rows seeing their own second and those before it.
//! - [`Listening::unit`], a live conversation a second at a time: each second's rows see the seconds before it through
//!   the keys and values kept of them. The positions run out after 29 seconds, and the memory then starts anew.

use std::path::Path;
use std::sync::Arc;

use ggml_rs::{Backend, DeviceChain};
use gguf::GgufFile;

use chain::Tower;
use encoder::{convolved, Encoder, Stretch};
use mel::{Filters, Stream, EXTRA, HOP, LONGEST, UNIT};

mod chain;
mod encoder;
mod mel;
#[cfg(test)]
mod tests;

/// Encoder rows of a second, which see each other and those before them (the model's `audio_chunk_length`, 1.0, at 50
/// rows a second: in its config, not in the GGUF).
const ROWS: usize = UNIT / 2;

/// The hearing's weights, on the CPU or the device.
pub struct Hearing {
    filters: Filters,
    encoder: Encoder,
    backend: Arc<dyn Backend>,
    device: Option<Tower>,
    /// This one's, that its conversations hold too: their memory is its own encoder's.
    mark: Arc<()>,
}

/// What has been heard, where the encoder runs.
enum Memory {
    Host(encoder::Memory),
    Device(chain::Memory),
}

/// One conversation's state.
pub struct Listening {
    stream: Stream,
    memory: Memory,
    mark: Arc<()>,
}

impl Memory {
    fn rows(&self) -> usize {
        match self {
            Memory::Host(m) => m.rows,
            Memory::Device(m) => m.rows,
        }
    }

    /// Nothing heard: the room kept.
    fn clear(&mut self) {
        match self {
            Memory::Host(m) => m.clear(),
            Memory::Device(m) => m.rows = 0,
        }
    }
}

impl Hearing {
    /// The audio GGUF at `path`, on `backend`'s device where it chains ([`Backend::chain`]; not with `OAIY_NO_CHAIN`
    /// set) and has a way to hold every weight, else on the CPU.
    pub fn load(path: &Path, backend: Arc<dyn Backend>) -> Result<Self, String> {
        let named = |e: String| format!("{}: {e}", path.display());
        let file = GgufFile::open(path).map_err(|e| named(e.to_string()))?;
        let (encoder, filters) = Encoder::load(&file).map_err(named)?;
        let chained = std::env::var_os("OAIY_NO_CHAIN").is_none();
        let device = backend.chain().filter(|_| chained).and_then(|chain| Tower::of(&encoder, chain));
        Ok(Hearing { filters, encoder, backend, device, mark: Arc::new(()) })
    }

    /// A row's values: the language model's width.
    pub fn width(&self) -> usize {
        self.encoder.down.n
    }

    /// Whether it runs on the backend's device.
    pub fn on_device(&self) -> bool {
        self.device.is_some()
    }

    /// A whole sound, 16 kHz mono: `[rows, width]`, a row each 100 ms of each 30 seconds (what is left at an end
    /// short of one gives none).
    pub fn clip(&self, pcm: &[f32]) -> Result<Vec<f32>, String> {
        if pcm.is_empty() {
            return Ok(Vec::new());
        }
        let n = self.width();
        let mels = self.filters.mels;
        let pcm: Vec<f32> = pcm.iter().map(|s| if s.is_finite() { *s } else { 0.0 }).collect();
        // (the pieces are a batch to the publisher's code, each with zeros after it to the first one's length, and the
        // rows of its last second see those of them in that second)
        let padded = pcm.len().min(LONGEST).div_ceil(HOP);
        let mut memory = self.memory(convolved(padded));
        let mut out = Vec::new();
        for piece in pcm.chunks(LONGEST) {
            let mut mel = mel::clip(&self.filters, piece);
            let frames = mel.len() / mels;
            mel.resize(padded * mels, 0.0);
            memory.clear();
            // (and no row sees one numbered past its piece's frames, twice as many as its rows: the publisher's mask
            // counts frames)
            let end = convolved(frames).next_multiple_of(ROWS).min(convolved(padded)).min(frames);
            let mut rows = Vec::with_capacity(end * n);
            for from in (0..end).step_by(ROWS) {
                let to = (from + ROWS).min(end);
                let lead = if from == 0 { 0 } else { EXTRA / 2 };
                let heard = 2 * (from - lead)..(2 * to + EXTRA).min(padded);
                let s = Stretch { mel: &mel[heard.start * mels..heard.end * mels], lead, rows: to - from };
                rows.extend(self.stretch(&s, &mut memory)?);
            }
            rows.truncate(convolved(frames) * n);
            self.pool(&rows, &mut out);
        }
        Ok(out)
    }

    /// A conversation, nothing heard yet.
    pub fn listen(&self) -> Listening {
        Listening { stream: Stream::default(), memory: self.memory(self.encoder.positions), mark: Arc::clone(&self.mark) }
    }

    fn chained(&self) -> Option<(&Tower, &dyn DeviceChain)> {
        self.device.as_ref().zip(self.backend.chain())
    }

    fn memory(&self, room: usize) -> Memory {
        match self.chained() {
            Some((tower, chain)) => Memory::Device(tower.memory(chain, room)),
            None => Memory::Host(self.encoder.memory(room)),
        }
    }

    /// A stretch's rows after what `memory` holds, in the language model's width.
    fn stretch(&self, s: &Stretch<'_>, memory: &mut Memory) -> Result<Vec<f32>, String> {
        match (memory, self.chained()) {
            (Memory::Host(m), _) => Ok(self.encoder.project(&self.encoder.states(s, m)?)),
            (Memory::Device(m), Some((tower, chain))) => tower.run(chain, s, m, false),
            (Memory::Device(_), None) => Err("what was heard is on a device that is gone".into()),
        }
    }

    /// Each whole run of the file's `audio_pool_step` rows' mean, added to `out`.
    fn pool(&self, rows: &[f32], out: &mut Vec<f32>) {
        let (n, step) = (self.width(), self.encoder.pool);
        for run in rows.chunks_exact(step * n) {
            let from = out.len();
            out.resize(from + n, 0.0);
            for row in run.chunks_exact(n) {
                out[from..].iter_mut().zip(row).for_each(|(o, v)| *o += v);
            }
            out[from..].iter_mut().for_each(|v| *v /= step as f32);
        }
    }
}

impl Listening {
    /// The next of the conversation's sound, 16 kHz mono: a unit is 16,000 samples of it, and its rows `[10, width]`.
    ///
    /// Sound of any other length is kept until there is a unit of it: the rows are those of every unit it completes,
    /// none (an empty vector) or ten each. The very first sound is a unit at once, silence before it if it is shorter
    /// (the publisher's way: a conversation's first unit has 35 ms more than the others, so there is always some).
    pub fn unit(&mut self, hearing: &Hearing, pcm: &[f32]) -> Result<Vec<f32>, String> {
        if !Arc::ptr_eq(&self.mark, &hearing.mark) {
            return Err("this conversation was begun with another hearing".into());
        }
        self.stream.push(pcm);
        let mut out = Vec::new();
        while let Some(unit) = self.stream.unit(&hearing.filters) {
            let frames = unit.mel.len() / hearing.filters.mels;
            // (the publisher counts the rows its convolutions make, the extra ones too, and stops one short)
            if self.memory.rows() + convolved(frames) >= hearing.encoder.positions {
                self.memory.clear();
            }
            let lead = if unit.first { 0 } else { EXTRA / 2 };
            let rows = hearing.stretch(&Stretch { mel: &unit.mel, lead, rows: ROWS }, &mut self.memory)?;
            hearing.pool(&rows, &mut out);
        }
        Ok(out)
    }
}
