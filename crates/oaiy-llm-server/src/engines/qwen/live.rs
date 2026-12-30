//! A live conversation on this engine ([`crate::omni`]): a Qwen3.5-MoE model that hears and speaks itself holds it in the
//! cache its chats have, which is wiped before it and after it.

use ggml_rs::Tensor;

use super::{Hybrid, QwenEngine, PREFILL_CHUNK};
use crate::llm::{KvCache, Model};
use crate::omni::live::{hold, Live, Speech, Told};
use crate::omni::session::Words;

/// The engine's model and cache as a conversation reads them.
struct Reader<'a> {
    model: &'a Hybrid,
    kv: &'a mut KvCache,
}

impl Words for Reader<'_> {
    fn rows(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        #[cfg(test)]
        if let Hybrid::Fake(f) = self.model {
            // (the fake reads tokens, not rows: a row says which it is)
            return Ok(tokens.iter().flat_map(|&t| std::iter::once(t as f32).chain(std::iter::repeat_n(0.0, f.width - 1))).collect());
        }
        Ok(self.model.embed(tokens)?.data().to_vec())
    }

    fn width(&self) -> usize {
        self.model.width()
    }

    fn read(&mut self, rows: &[f32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let width = self.model.width();
        let n = rows.len() / width;
        if n == 0 || self.kv.len + n > self.kv.max_len {
            return Err(format!("{n} rows after {} do not go into a context of {}", self.kv.len, self.kv.max_len));
        }
        #[cfg(test)]
        if let Hybrid::Fake(f) = self.model {
            let tokens: Vec<u32> = rows.chunks(width).map(|r| r[0] as u32).collect();
            return Ok((f.forward(&tokens, self.kv)?.data().to_vec(), vec![0.0; width]));
        }
        let Hybrid::Qwen35(Model::Qwen35(m)) = self.model else { return Err("this model holds no live conversations".into()) };
        let last = (n - 1) / PREFILL_CHUNK * PREFILL_CHUNK;
        let part = |from: usize, to: usize| Tensor::from_vec(rows[from * width..to * width].to_vec(), vec![to - from, width]);
        for from in (0..last).step_by(PREFILL_CHUNK) {
            m.forward_embeds(&part(from, from + PREFILL_CHUNK), PREFILL_CHUNK, self.kv).map_err(|e| e.to_string())?;
        }
        let (logits, hidden) = m.forward_embeds_hidden(&part(last, n), n - last, self.kv).map_err(|e| e.to_string())?;
        Ok((logits.data().to_vec(), hidden))
    }

    fn held(&self) -> usize {
        self.kv.len
    }

    fn most(&self) -> usize {
        self.kv.max_len
    }

    fn forget(&mut self) {
        self.kv.reset();
    }
}

impl QwenEngine {
    /// Its model's ears and voice, where it has them: it then holds live conversations.
    pub fn speech(mut self, speech: Option<Box<dyn Speech>>) -> Self {
        self.speech = speech;
        self
    }

    /// `live` from its first second to its last. Nothing of it is kept, on the disk or in memory.
    pub(super) fn converse(&mut self, live: Live) {
        self.forget_state();
        let QwenEngine { model, kv, speech, .. } = self;
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let Some(speech) = speech else {
                let _ = live.told.send(Told::Failed("this model neither hears nor speaks".into()));
                return;
            };
            let tok = match model.tokenizer() {
                Ok(tok) => tok,
                Err(e) => {
                    let _ = live.told.send(Told::Failed(e));
                    return;
                }
            };
            let mut senses = speech.senses(live.brief.seed);
            hold(live, tok, &mut Reader { model, kv }, senses.as_mut());
        }));
        self.forget_state();
        if ran.is_err() {
            // (its client finds the channel closed)
            self.model.let_go_of_spare(true);
            if self.log {
                eprintln!("  Qwen: a live conversation failed");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc::{channel, Receiver, Sender};
    use std::sync::Arc;

    use super::super::real::FakeModel;
    use super::*;
    use crate::engines::job::{Event, Job};
    use crate::omni::sampling::Drawn;
    use crate::omni::session::{Brief, Did, Senses, Unit};
    use crate::omni::tokens::tiny;

    struct Deaf;
    impl Speech for Deaf {
        fn senses(&self, _: u64) -> Box<dyn Senses + '_> {
            Box::new(Deaf)
        }
    }
    impl Senses for Deaf {
        fn sample(&mut self) -> Result<Vec<f32>, String> {
            Ok(vec![65.0, 0.0, 0.0, 0.0])
        }
        fn hear(&mut self, pcm: &[f32]) -> Result<Vec<f32>, String> {
            // (a word of the prompt that makes the fake model fail, where the test asks for it)
            Ok([if pcm[0] > 0.5 { 7.0 } else { 65.0 }, 0.0, 0.0, 0.0].repeat(10))
        }
        fn speak(&mut self, _: &[(u32, Vec<f32>)], _: bool, _: usize) -> Result<Vec<f32>, String> {
            Ok(vec![0.0; 240])
        }
        fn fall_silent(&mut self) {}
    }

    /// Set when what holds the model for the call is let go of.
    struct Free(Arc<AtomicBool>);
    impl Drop for Free {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    fn engine(speech: bool) -> (Sender<Job>, std::thread::JoinHandle<()>) {
        let (tok, t) = tiny();
        // (its likeliest token is always "listen", and it has a logit for every mark)
        let model = FakeModel { tok, stuck: Some((vec![t.listen], t.audio_bos)), ..FakeModel::new(Some(7), Arc::new(AtomicUsize::new(0))) };
        let engine = QwenEngine::new(Hybrid::Fake(Box::new(model)), None, 65536, false).speech(speech.then(|| Box::new(Deaf) as Box<dyn Speech>));
        let (tx, rx) = channel();
        (tx, std::thread::spawn(move || engine.run(rx)))
    }

    fn call(jobs: &Sender<Job>) -> (Sender<Unit>, Receiver<Told>, Arc<AtomicBool>) {
        let ((seconds, rx), (told, tells), free) = (channel(), channel(), Arc::new(AtomicBool::new(false)));
        let brief = Brief { task: "Be kind.".into(), tools: Vec::new(), drawn: Drawn::default(), speak_over: 0.3, seed: 1 };
        let live = Live { brief, seconds: rx, told, holds: Box::new(Free(free.clone())) };
        jobs.send(Job { live: Some(Box::new(live.into())), ..Job::none(channel().0) }).unwrap();
        (seconds, tells, free)
    }

    fn second(seconds: &Sender<Unit>, tells: &Receiver<Told>, loud: f32) -> Vec<Told> {
        seconds.send(Unit { pcm: vec![loud; 16_000], ..Unit::default() }).unwrap();
        let mut told = Vec::new();
        for t in tells.iter() {
            let last = matches!(t, Told::Done { .. } | Told::Failed(_));
            told.push(t);
            if last {
                break;
            }
        }
        told
    }

    fn chat(jobs: &Sender<Job>) -> Vec<Event> {
        let (events, rx) = channel();
        jobs.send(Job { prompt: vec![65; 30], max_tokens: 3, ..Job::none(events) }).unwrap();
        rx.iter().collect()
    }

    fn answered(events: &[Event]) -> bool {
        events.iter().any(|e| matches!(e, Event::Done { completion_tokens: 3, .. }))
    }

    #[test]
    fn a_call_holds_the_engine_until_it_is_let_go_and_leaves_nothing() {
        let (jobs, engine) = engine(true);
        assert!(answered(&chat(&jobs)));
        let (seconds, tells, free) = call(&jobs);
        assert!(matches!(tells.recv(), Ok(Told::Opened)));
        let mut held = Vec::new();
        for _ in 0..3 {
            let told = second(&seconds, &tells, 0.0);
            assert!(matches!(told[0], Told::Did(Did::Listened(_))));
            let Some(Told::Done { held: h, .. }) = told.last() else { panic!("a second with no end") };
            held.push(*h);
        }
        assert!(held[0] < held[1] && held[2] - held[1] == held[1] - held[0]);
        assert!(!free.load(Ordering::SeqCst));
        drop(seconds);
        // the next request finds the model free, and nothing of the call in its cache
        let events = chat(&jobs);
        assert!(answered(&events) && free.load(Ordering::SeqCst));
        assert!(events.iter().any(|e| matches!(e, Event::Prefilled { cached: 0 })));
        drop(jobs);
        engine.join().unwrap();
    }

    #[test]
    fn a_call_nobody_listens_to_any_more_is_over() {
        let (jobs, engine) = engine(true);
        let (seconds, tells, free) = call(&jobs);
        assert!(matches!(tells.recv(), Ok(Told::Opened)));
        drop(tells);
        seconds.send(Unit { pcm: vec![0.0; 16_000], ..Unit::default() }).unwrap();
        assert!(answered(&chat(&jobs)) && free.load(Ordering::SeqCst));
        drop(jobs);
        engine.join().unwrap();
    }

    #[test]
    fn a_call_that_fails_is_over_and_the_engine_goes_on() {
        let (jobs, engine) = engine(true);
        let (seconds, tells, free) = call(&jobs);
        assert!(matches!(tells.recv(), Ok(Told::Opened)));
        assert!(second(&seconds, &tells, 1.0).iter().all(|t| !matches!(t, Told::Done { .. })), "the model failed in it");
        assert!(answered(&chat(&jobs)) && free.load(Ordering::SeqCst));
        assert!(seconds.send(Unit::default()).is_err() && tells.recv().is_err());
        drop(jobs);
        engine.join().unwrap();
    }

    #[test]
    fn a_model_without_ears_says_so() {
        let (jobs, engine) = engine(false);
        let (_seconds, tells, _) = call(&jobs);
        assert!(matches!(tells.recv(), Ok(Told::Failed(why)) if why.contains("neither hears nor speaks")));
        assert!(answered(&chat(&jobs)));
        drop(jobs);
        engine.join().unwrap();
    }
}
