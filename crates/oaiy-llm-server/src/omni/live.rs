//! A live conversation as the engine that has the model holds it: the seconds come in on a channel, what the model does
//! goes back as it does it. The engine answers nothing else until it is over, for its model holds one conversation at a
//! time and has a second for each second of this one.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use tokenizer::Tokenizer;

use super::session::{Brief, Did, Senses, Session, Unit, Words};
use super::speech::Other;

/// How long the engine waits for a conversation's next second before it takes it for over: a client that went away
/// without a word would keep the model from everyone else.
pub const ABANDONED: Duration = Duration::from_secs(20);

/// A conversation asked of the engine.
pub struct Live {
    pub brief: Brief,
    /// The voice it is spoken in; None, the model's own.
    pub voice: Option<Other>,
    /// Its seconds, one after another. Closed, it is over.
    pub seconds: Receiver<Unit>,
    /// What comes of it. Nobody there to be told, it is over.
    pub told: Sender<Told>,
    /// Let go of when the conversation is over: what keeps the model from being asked anything else meanwhile.
    pub holds: Box<dyn Send>,
}

pub enum Told {
    /// It has read its instructions, and takes its first second.
    Opened,
    Did(Did),
    /// A second is dealt with: how long that took, and the positions the conversation holds of the model's context.
    Done { took: Duration, held: usize },
    /// The conversation is over, for this.
    Failed(String),
}

/// A model's ears and voice, which each conversation has a state of its own in.
pub trait Speech: Send {
    /// `voice`: another than the model's own.
    fn senses(&mut self, seed: u64, voice: Option<Other>) -> Result<Box<dyn Senses + '_>, String>;
}

/// `live` held to its end: until its client lets go of it, or leaves it for [`ABANDONED`].
pub fn hold(live: Live, tok: &Tokenizer, words: &mut dyn Words, senses: &mut dyn Senses) {
    let Live { brief, seconds, told, holds: _holds, voice: _ } = live;
    let failed = |e: String| {
        let _ = told.send(Told::Failed(e));
    };
    let mut session = match Session::open(tok, brief, words, senses) {
        Ok(session) => session,
        Err(e) => return failed(e),
    };
    if told.send(Told::Opened).is_err() {
        return;
    }
    loop {
        let unit = match seconds.recv_timeout(ABANDONED) {
            Ok(unit) => unit,
            Err(RecvTimeoutError::Timeout) => return failed(format!("nothing came for {} seconds", ABANDONED.as_secs())),
            Err(RecvTimeoutError::Disconnected) => return,
        };
        let began = Instant::now();
        let done = session.unit(words, senses, unit, &mut |did| {
            let _ = told.send(Told::Did(did));
        });
        if let Err(e) = done {
            return failed(e);
        }
        if told.send(Told::Done { took: began.elapsed(), held: words.held() }).is_err() {
            return;
        }
    }
}

/// The files beside a language model that let it hear and speak, as its publisher lays them out: `audio/`, `tts/` and
/// `token2wav-gguf/` in its folder.
#[derive(Clone, Debug, PartialEq)]
pub struct Parts {
    pub hearing: PathBuf,
    pub talker: PathBuf,
    pub voice: PathBuf,
}

impl Parts {
    /// Those of the model file `model`; None where one is missing.
    pub fn beside(model: &Path) -> Option<Parts> {
        let folder = model.parent()?;
        let gguf = |sub: &str, part: &str| {
            let mut found: Vec<PathBuf> = std::fs::read_dir(folder.join(sub))
                .ok()?
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.file_name().is_some_and(|n| {
                    let n = n.to_string_lossy().to_ascii_lowercase();
                    n.ends_with(".gguf") && n.contains(part)
                }))
                .collect();
            found.sort();
            found.into_iter().next()
        };
        let voice = folder.join("token2wav-gguf");
        Some(Parts { hearing: gguf("audio", "audio")?, talker: gguf("tts", "-tts-")?, voice: voice.is_dir().then_some(voice)? })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_models_parts_are_found_beside_it_or_not_at_all() {
        let dir = std::env::temp_dir().join(format!("oaiy-omni-parts-{}", std::process::id()));
        let model = dir.join("MiniCPM-o-5_5-Q4_K_M.gguf");
        for sub in ["audio", "tts", "token2wav-gguf"] {
            std::fs::create_dir_all(dir.join(sub)).unwrap();
        }
        std::fs::write(dir.join("audio/MiniCPM-o-5_5-audio-F16.gguf"), b"").unwrap();
        std::fs::write(dir.join("tts/MiniCPM-o-5_5-projector-F16.gguf"), b"").unwrap();
        let without = Parts::beside(&model);
        std::fs::write(dir.join("tts/MiniCPM-o-5_5-tts-F16.gguf"), b"").unwrap();
        let with = Parts::beside(&model);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(without, None);
        assert!(with.unwrap().talker.ends_with("MiniCPM-o-5_5-tts-F16.gguf"));
        assert_eq!(Parts::beside(&model), None);
    }
}
