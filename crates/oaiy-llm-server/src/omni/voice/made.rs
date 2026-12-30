//! A voice other than the published one: what the networks are to have heard of it, as little as says it (some 50 KB),
//! read from bytes a client sends. The caches they have after hearing it (200 MB) are worked out here.
//!
//! The bytes, little-endian: [`MARK`], then how many tokens, mel channels and speaker values there are and a zero (u16
//! each); the speaker's vector (f32); the tokens (u16); and the mel (f16), [`ROWS`] rows a token.

use ggml_rs::tensor::f16_bits_to_f32;

use super::ROWS;

const MARK: &[u8; 8] = b"OAIYVOX1";
/// The tokens a recording may have, 25 a second: under a second says too little of a voice, and each second is 35 MB of
/// the device's memory for as long as the voice is there.
const TOKENS: std::ops::RangeInclusive<usize> = 25..=250;
/// The most mel channels, or values of a speaker, there may be: several times what the networks take.
const MOST: usize = 1024;

/// A recording of someone speaking, as the publisher's tools hear it.
#[derive(Clone, Debug, PartialEq)]
pub struct Made {
    /// Who speaks (CAM++'s vector).
    pub(super) speaker: Vec<f32>,
    /// What is said (S3's tokens), and its spectrogram (`[2 rows a token, mels]`).
    pub(super) tokens: Vec<u32>,
    pub(super) mel: Vec<f32>,
}

impl Made {
    pub fn read(bytes: &[u8]) -> Result<Self, String> {
        let rest = bytes.strip_prefix(MARK).ok_or("this is not a voice")?;
        let count = |i: usize| rest.get(2 * i..2 * i + 2).map(|b| usize::from(u16::from_le_bytes([b[0], b[1]])));
        let (Some(tokens), Some(mels), Some(speaker), Some(0)) = (count(0), count(1), count(2), count(3)) else {
            return Err("the voice is cut short, or of a kind this program does not know".into());
        };
        if !TOKENS.contains(&tokens) {
            return Err(format!("the voice's recording is {} s long, where {} to {} s are taken", tokens as f32 / 25.0, TOKENS.start() / 25, TOKENS.end() / 25));
        }
        if !(1..=MOST).contains(&mels) || !(1..=MOST).contains(&speaker) {
            return Err(format!("the voice has {mels} mel channels and {speaker} values of its speaker"));
        }
        let rest = &rest[8..];
        if rest.len() != 4 * speaker + 2 * tokens + 2 * ROWS * tokens * mels {
            return Err("the voice is cut short, or longer than it says".into());
        }
        let (who, rest) = rest.split_at(4 * speaker);
        let (said, mel) = rest.split_at(2 * tokens);
        let halves = |b: &[u8]| -> Vec<u16> { b.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect() };
        let this = Self {
            speaker: who.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
            tokens: halves(said).into_iter().map(u32::from).collect(),
            mel: halves(mel).into_iter().map(f16_bits_to_f32).collect(),
        };
        // (a log mel lies between -12 and 3, and a speaker's values near 1: far from it, the networks give no sound)
        if this.speaker.iter().chain(&this.mel).any(|v| !v.is_finite() || v.abs() > 100.0) {
            return Err("the voice has values no recording has".into());
        }
        Ok(this)
    }

    pub(super) fn mels(&self) -> usize {
        self.mel.len() / (ROWS * self.tokens.len())
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// The bytes [`Made::read`] reads.
    pub fn written(speaker: &[f32], tokens: &[u16], mel_bits: &[u16]) -> Vec<u8> {
        let mels = mel_bits.len() / (ROWS * tokens.len());
        let counts = [tokens.len() as u16, mels as u16, speaker.len() as u16, 0];
        let halves = |v: &[u16]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        [&MARK[..], &halves(&counts), &speaker.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), &halves(tokens), &halves(mel_bits)].concat()
    }

    #[test]
    fn a_voice_is_read_and_what_is_none_refused() {
        let good = written(&[0.5, -1.0, 2.0], &[7; 25], &[0x3c00; 25 * ROWS * 4]);
        let voice = Made::read(&good).unwrap();
        assert_eq!((voice.speaker.as_slice(), voice.tokens.len(), voice.mels(), voice.mel[199]), (&[0.5, -1.0, 2.0][..], 25, 4, 1.0));
        for len in [0, 7, 8, 12, 15, 16, 30, good.len() - 1] {
            assert!(Made::read(&good[..len]).is_err(), "{len}");
        }
        assert!(Made::read(&[&good[..], &[0]].concat()).is_err());
        let refused = |speaker: &[f32], tokens: usize, mel: u16| Made::read(&written(speaker, &vec![7; tokens], &vec![mel; tokens * ROWS * 4])).is_err();
        assert!(!refused(&[1.0], 250, 0));
        // too short, too long, no number, too large, and no speaker at all
        assert!(refused(&[1.0], 24, 0) && refused(&[1.0], 251, 0) && refused(&[f32::NAN], 25, 0) && refused(&[1.0], 25, 0x7c00));
        assert!(refused(&[1e6], 25, 0) && refused(&[], 25, 0));
    }
}
