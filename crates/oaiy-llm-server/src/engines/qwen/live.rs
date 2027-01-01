//! A live conversation on this engine ([`crate::omni`]): a Qwen3.5-MoE model that hears and speaks itself holds it in the
//! cache its chats have, which is wiped before it and after it.

use ggml_rs::Tensor;

use super::cache::RecurrentSnapshot;
use super::{Hybrid, QwenEngine, PREFILL_CHUNK};
use crate::llm::{KvCache, Model};
use crate::omni::live::{hold, Live, Speech, Told};
use crate::omni::session::Words;

/// The engine's model and cache as a conversation reads them.
struct Reader<'a> {
    model: &'a Hybrid,
    kv: &'a mut KvCache,
    /// The place to go back to: its position, and what a later run changes of the state there.
    marked: Option<(usize, RecurrentSnapshot)>,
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
        self.marked = None;
    }

    fn mark(&mut self) {
        let backend = match self.model {
            Hybrid::Qwen35(Model::Qwen35(m)) => Some(&m.backend),
            _ => None,
        };
        self.marked = Some((self.kv.len, RecurrentSnapshot::capture_later(self.kv, backend)));
    }

    fn back(&mut self) -> Result<(), String> {
        let (at, state) = self.marked.take().ok_or("no place is marked to go back to")?;
        match self.model {
            Hybrid::Qwen35(Model::Qwen35(m)) => state.restore(self.kv, at, &m.attention_layers, m.ssm_cfg, m.backend.as_ref()),
            _ => state.restore_slots(self.kv, at),
        }
    }
}

impl QwenEngine {
    /// Its model's ears and voice, where it has them: it then holds live conversations.
    pub fn speech(mut self, speech: Option<Box<dyn Speech>>) -> Self {
        self.speech = speech;
        self
    }

    /// `live` from its first second to its last. Nothing of it is kept, on the disk or in memory.
    pub(super) fn converse(&mut self, mut live: Live) {
        // (nobody waits for it any more: it leaves the chats' cache as it is)
        let Some(holds) = live.holds.take() else { return };
        self.forget_state();
        let QwenEngine { model, kv, speech, .. } = self;
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _holds = holds;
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
            let mut senses = match speech.senses(live.brief.seed, live.voice.take()) {
                Ok(senses) => senses,
                Err(e) => {
                    let _ = live.told.send(Told::Failed(e));
                    return;
                }
            };
            hold(live, tok, &mut Reader { model, kv, marked: None }, senses.as_mut());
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
    use std::time::{Duration, Instant};

    use oaiy_engine::json::Json;

    use super::super::real::FakeModel;
    use super::*;
    use crate::engines::job::{Event, Job};
    use crate::omni::sampling::Drawn;
    use crate::omni::live::{Given, Holds, Write};
    use crate::omni::session::{Brief, Did, Senses, Unit, Writing};
    use crate::omni::speech::Other;
    use crate::omni::tokens::tiny;

    struct Deaf;
    impl Speech for Deaf {
        fn senses(&mut self, _: u64, _: Option<Other>) -> Result<Box<dyn Senses + '_>, String> {
            Ok(Box::new(Deaf))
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
        fn clip(&mut self, pcm: &[f32]) -> Result<Vec<f32>, String> {
            self.hear(pcm)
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

    fn call(jobs: &Sender<Job>) -> (Sender<Given>, Receiver<Told>, Arc<AtomicBool>) {
        let ((seconds, rx), (told, tells), free) = (channel(), channel(), Arc::new(AtomicBool::new(false)));
        let brief = Brief { task: "Be kind.".into(), tools: Vec::new(), drawn: Drawn::default(), speak_over: 0.3, seed: 1 };
        let live = Live { brief, voice: None, seconds: rx, told, holds: Holds::new(Free(free.clone())) };
        jobs.send(Job { live: Some(Box::new(live.into())), ..Job::none(channel().0) }).unwrap();
        (seconds, tells, free)
    }

    fn second(seconds: &Sender<Given>, tells: &Receiver<Told>, loud: f32) -> Vec<Told> {
        seconds.send(Given::Second(Unit { pcm: vec![loud; 16_000], ..Unit::default() })).unwrap();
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
    fn what_was_said_is_written_while_no_second_waits_and_the_call_goes_on() {
        let (jobs, engine) = engine(true);
        let (seconds, tells, _) = call(&jobs);
        assert!(matches!(tells.recv(), Ok(Told::Opened)));
        let held = |told: &[Told]| told.iter().find_map(|t| if let Told::Done { held, .. } = t { Some(*held) } else { None }).unwrap();
        let first = held(&second(&seconds, &tells, 0.0));
        let ask = |by: Duration| {
            let (wrote, written) = channel();
            let write = Write { writing: Writing::of(vec![0.0; 16_000]), by: Instant::now() + by, wrote };
            seconds.send(Given::Write(write)).unwrap();
            written
        };
        // (the fake's likeliest token is a mark: it has nothing to write, and ends at once)
        assert_eq!(ask(Duration::from_secs(60)).recv().unwrap().as_deref(), Ok(""));
        // (nobody wants this one any more)
        assert!(ask(Duration::ZERO).recv().is_err());
        let next = held(&second(&seconds, &tells, 0.0));
        let after = held(&second(&seconds, &tells, 0.0));
        assert_eq!(next - first, after - next);
        drop(seconds);
        drop(jobs);
        engine.join().unwrap();
    }

    #[test]
    fn a_call_nobody_listens_to_any_more_is_over() {
        let (jobs, engine) = engine(true);
        let (seconds, tells, free) = call(&jobs);
        assert!(matches!(tells.recv(), Ok(Told::Opened)));
        drop(tells);
        seconds.send(Given::Second(Unit { pcm: vec![0.0; 16_000], ..Unit::default() })).unwrap();
        assert!(answered(&chat(&jobs)) && free.load(Ordering::SeqCst));
        drop(jobs);
        engine.join().unwrap();
    }

    /// A call waits behind a long reply, and its caller is answered by something else meanwhile: it is not begun when its
    /// turn comes, and the next chat finds the cache as the last one left it.
    #[test]
    fn a_call_taken_back_before_its_turn_is_passed_over() {
        let (jobs, engine) = engine(true);
        let cached = |events: &[Event]| events.iter().find_map(|e| if let Event::Prefilled { cached } = e { Some(*cached) } else { None });
        assert!(answered(&chat(&jobs)));
        let again = cached(&chat(&jobs));
        assert!(again.is_some_and(|n| n > 0), "{again:?}");
        let ((_seconds, rx), (told, tells), free) = (channel(), channel(), Arc::new(AtomicBool::new(false)));
        let brief = Brief { task: "Be kind.".into(), tools: Vec::new(), drawn: Drawn::default(), speak_over: 0.3, seed: 1 };
        let holds = Holds::new(Free(free.clone()));
        let live = Live { brief, voice: None, seconds: rx, told, holds: holds.clone() };
        drop(holds.take());
        assert!(free.load(Ordering::SeqCst), "the model is free from then on");
        jobs.send(Job { live: Some(Box::new(live.into())), ..Job::none(channel().0) }).unwrap();
        assert_eq!(cached(&chat(&jobs)), again);
        assert!(tells.try_recv().is_err(), "it did not begin");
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
        assert!(seconds.send(Given::Second(Unit::default())).is_err() && tells.recv().is_err());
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

    /// The real model on the CPU, asked aloud (`OAIY_MINICPMO`: its folder): `OAIY_MINICPMO_ASK`, a recorded question
    /// (16 kHz PCM16 mono), and `OAIY_MINICPMO_ASK_HOURS`, one about a shop's opening hours, which it has a tool for;
    /// `OAIY_MINICPMO_CALL`, a whole call as JSON (`{instructions, tools, greeting, answers: {tool: text}, sound: a WAV}`), to be
    /// read over rather than checked. It prints what it says and how long each second took. `OAIY_MINICPMO_SAID`: where its voice is written, a WAV each.
    #[test]
    fn the_real_model_answers_a_recorded_question() {
        let Ok(folder) = std::env::var("OAIY_MINICPMO") else { return };
        let sound = |wav: String| std::fs::read(wav).unwrap()[44..].chunks_exact(2).map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0).collect::<Vec<f32>>();
        let asked = |name: &str| std::env::var(name).ok().map(sound);
        let (question, hours) = (asked("OAIY_MINICPMO_ASK"), asked("OAIY_MINICPMO_ASK_HOURS"));
        let whole = std::env::var("OAIY_MINICPMO_CALL").ok().map(|p| Json::parse(&std::fs::read(p).unwrap()).unwrap());
        if question.is_none() && hours.is_none() && whole.is_none() {
            return;
        }
        let path = std::path::Path::new(&folder).join("MiniCPM-o-5_5-Q4_K_M.gguf");
        let backend: Arc<dyn ggml_rs::Backend> = Arc::new(ggml_rs::CpuBackend::new());
        let began = std::time::Instant::now();
        let experts = |_: usize, e: crate::llm::ExpertBlocks| -> crate::llm::Result<Box<dyn ggml_rs::exl3::Experts>> {
            let data = ggml_rs_wgpu::quant::moe::QuantExpertsData { hidden: e.hidden, ff: e.ff, experts: e.experts, gate: e.gate, up: e.up, down: e.down, shared: e.shared, routing: e.routing };
            ggml_rs_wgpu::quant::moe::quant_experts_cpu(data).map_err(crate::llm::LlamaError::Config)
        };
        let model = Model::Qwen35(crate::llm::Qwen35Model::from_gguf_with(&gguf::GgufFile::open(&path).unwrap(), Arc::clone(&backend), Some(&experts)).unwrap());
        let tok = model.tokenizer().clone();
        let organs = crate::omni::speech::Organs::load(&crate::omni::live::Parts::beside(&path).unwrap(), &backend, &tok, model.config().embedding_dim).unwrap();
        eprintln!("loaded in {:.1} s", began.elapsed().as_secs_f64());
        let e = QwenEngine::new(model, None, 16_384, false).speech(Some(Box::new(organs)));
        let (jobs, rx) = channel();
        let engine = std::thread::spawn(move || e.run(rx));
        if let Some(pcm) = question {
            let (said, calls) = asked_aloud(&jobs, "You are a helpful assistant.", &Json::Arr(Vec::new()), "", &|_| String::new(), &pcm, "question");
            assert!(said.trim().len() > 3 && calls == 0);
        }
        if let Some(pcm) = hours {
            let tools = r#"[{"type":"function","function":{"name":"opening_hours","description":"The shop's opening hours on a day of the week","parameters":{"type":"object","properties":{"day":{"type":"string","description":"The day of the week"}},"required":["day"]}}}]"#;
            let tools = Json::parse(tools.as_bytes()).unwrap();
            let answer = |_: &str| r#"{"open":"nine in the morning","close":"one in the afternoon"}"#.to_string();
            let (said, calls) = asked_aloud(&jobs, "You answer the phone for Green Lawns, a garden shop. Look up the opening hours whenever a caller asks about them.", &tools, "", &answer, &pcm, "hours");
            assert!(calls == 1 && said.to_lowercase().contains("nine"), "{calls} calls, {said:?}");
        }
        if let Some(call) = whole {
            let text = |key: &str| call.get(key).and_then(Json::as_str).unwrap_or("").to_string();
            let answer = |tool: &str| call.get("answers").and_then(|a| a.get(tool)).and_then(Json::as_str).unwrap_or("There is nothing about that.").to_string();
            asked_aloud(&jobs, &text("instructions"), call.get("tools").unwrap(), &text("greeting"), &answer, &sound(text("sound")), "call");
        }
        drop(jobs);
        engine.join().unwrap();
    }

    /// A conversation in which `greeting` is to be said, `pcm` is heard and then nothing: what the model says, and the calls
    /// it makes, each answered by `answer`.
    fn asked_aloud(jobs: &Sender<Job>, task: &str, tools: &Json, greeting: &str, answer: &dyn Fn(&str) -> String, pcm: &[f32], name: &str) -> (String, usize) {
        let ((seconds, given), (told, tells)) = (channel(), channel());
        let tools = crate::omni::wire::declared(tools.as_array().unwrap()).unwrap();
        let brief = Brief { task: task.into(), tools, drawn: Drawn::default(), speak_over: 0.3, seed: 1 };
        jobs.send(Job { live: Some(Box::new(Live { brief, voice: None, seconds: given, told, holds: Holds::new(()) }.into())), ..Job::none(channel().0) }).unwrap();
        let began = std::time::Instant::now();
        match tells.recv().unwrap() {
            Told::Opened => eprintln!("its instructions read in {:.1} s", began.elapsed().as_secs_f64()),
            Told::Failed(e) => panic!("{e}"),
            _ => panic!("not opened"),
        }
        let asked = pcm.len().div_ceil(16_000);
        let (mut said, mut sound, mut calls, mut results) = (String::new(), Vec::<f32>::new(), 0, Vec::new());
        // (a few seconds are enough to answer in; after them it has not)
        for n in 0..asked + 12 {
            let mut second = pcm.get(n * 16_000..).map(|p| p[..p.len().min(16_000)].to_vec()).unwrap_or_default();
            second.resize(16_000, 0.0);
            let say = if n == 0 { vec![greeting.to_string()] } else { Vec::new() };
            seconds.send(Given::Second(Unit { pcm: second, results: std::mem::take(&mut results), say, ..Unit::default() })).unwrap();
            let (mut line, mut over) = (String::new(), false);
            loop {
                match tells.recv().unwrap() {
                    Told::Did(Did::Listened(p)) => line += &format!("listens ({p:.3})"),
                    Told::Did(Did::Spoke(p)) => line += &format!("speaks ({p:.3}) "),
                    Told::Did(Did::Words(w)) => {
                        line += &w;
                        said += &w;
                    }
                    Told::Did(Did::Sound(s)) => {
                        line += &format!(" [{} ms]", s.len() / 24);
                        sound.extend(s);
                    }
                    Told::Did(Did::TurnOver { .. }) => over = true,
                    Told::Did(Did::Call { id, name, arguments }) => {
                        line += &format!(" calls {name} {}", arguments.to_json());
                        calls += 1;
                        results.push((id, answer(&name)));
                    }
                    Told::Did(d) => line += &format!(" {d:?}"),
                    Told::Done { took, held } => {
                        eprintln!("second {:2}: {:5.2} s, {held} held: {line}", n + 1, took.as_secs_f64());
                        break;
                    }
                    Told::Failed(e) => panic!("{e}"),
                    Told::Opened => {}
                }
            }
            // (after a call, what it said may be that it is looking)
            if over && n + 1 >= asked && calls == 0 {
                break;
            }
        }
        if let Ok(to) = std::env::var("OAIY_MINICPMO_SAID") {
            let mut wav = Vec::from(&b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\xc0\x5d\0\0\x80\xbb\0\0\x02\0\x10\0data"[..]);
            wav.extend((sound.len() as u32 * 2).to_le_bytes());
            wav.extend(sound.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()));
            let whole = wav.len() as u32 - 8;
            wav[4..8].copy_from_slice(&whole.to_le_bytes());
            std::fs::write(format!("{to}-{name}.wav"), wav).unwrap();
        }
        let loud = (sound.iter().map(|s| s * s).sum::<f32>() / sound.len().max(1) as f32).sqrt();
        eprintln!("{name}: said {said:?}, {:.1} s of sound, {loud:.3} loud", sound.len() as f32 / 24_000.0);
        assert!(sound.len() > 12_000 && loud > 0.005);
        (said, calls)
    }
}
