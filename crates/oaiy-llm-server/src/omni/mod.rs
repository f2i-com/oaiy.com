//! Models that hear and speak themselves: MiniCPM-o 5.5, whose language model takes a caller's sound as it comes and
//! answers in its own voice, a second at a time, with no speech-to-text before it and no text-to-speech after.
//!
//! [`hearing`] turns the caller's sound into the language model's input rows, [`voice`] the talker's audio tokens into
//! sound. Each is one of the publisher's GGUF files (a folder's `audio/` and `token2wav-gguf/`), read in place.

pub mod hearing;
pub mod live;
pub(crate) mod protocol;
pub(crate) mod sampling;
pub(crate) mod session;
pub mod speech;
pub mod talker;
pub(crate) mod tokens;
pub mod voice;
pub(crate) mod wire;
