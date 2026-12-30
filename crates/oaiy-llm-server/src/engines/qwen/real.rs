//! TEST ONLY (review branch): the REAL `QwenEngine::run` / `generate` driven on the CPU, with a fake
//! `Hybrid` whose cache is a pure function of the token sequence and whose logits depend on every row
//! and every recurrent tensor the cache holds. So a restore that is off by a row, a slot, a tensor, or a
//! cache that is wrongly claimed changes what the engine answers, and the cache logic that is under
//! test is the code in `generate`, not a copy of it.
use crate::engines::job::{Event, Job, Sampling};
use crate::engines::qwen::{Hybrid, QwenEngine};
use crate::engines::qwen::park::fixtures::{kv_like_flash, ROWS};
use ggml_rs::Tensor;
use crate::llm::KvCache;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::Arc;
use tokenizer::Tokenizer;

pub(crate) const IM: u32 = 1;
pub(crate) const END: u32 = 2;
/// Prompt tokens that make the fake model arm or disarm a failing restore.
pub(crate) const ARM: u32 = 77_778;
pub(crate) const DISARM: u32 = 77_779;
const FIRST: u32 = 4;
const WORDS: u32 = 100;
/// Its `<think>`: after its words, so their ids are as they were, and past its logits, so it never writes one (a prompt
/// that ends with it opens the reply's thought, as a thinking template's does).
pub(crate) const THINK: u32 = FIRST + WORDS;
/// A tool call's opening, and a call opened inside itself (`f(`): after `<think>`, so the ids before are as they were,
/// and written only where a stuck model's run or lead names them.
pub(crate) const CALL: u32 = THINK + 1;
pub(crate) const NEST: u32 = THINK + 2;

pub(crate) struct FakeModel {
    pub tok: Tokenizer,
    pub width: usize,
    /// A token that makes `forward` panic (a CUDA failure in the middle of a request).
    pub panic_on: Option<u32>,
    /// Tokens run through the model (prefill and decode).
    pub forwarded: Arc<AtomicUsize>,
    /// A model stuck in a run: whatever it has read, its likeliest next token is the next of these in turn, and its
    /// next likeliest the other one (the end of the reply, or a word after which it goes back to its run).
    pub stuck: Option<(Vec<u32>, u32)>,
    /// What a stuck model writes first, before its run: from the cache's length given (a prompt's), these in turn.
    pub lead: Option<(usize, Vec<u32>)>,
    /// Its conversations set aside whole, as a dense Llama's are, rather than parked.
    pub aside: bool,
    /// The rows its "GPU" has room for: a run that would hold more fails as a card of wgpu's own does when its copy
    /// of the cache cannot grow ("wgpu error: Out of Memory").
    pub room: Option<usize>,
}

impl FakeModel {
    pub fn new(panic_on: Option<u32>, forwarded: Arc<AtomicUsize>) -> Self {
        let mut tokens = vec!["<pad>".to_string(), "<|im_start|>".into(), "<|im_end|>".into(), "</think>".into()];
        for i in FIRST..FIRST + WORDS { tokens.push(format!("{i}.")); }
        tokens.push("<think>".into());
        tokens.push("<tool_call>".into());
        tokens.push("f(".into());
        let tok = Tokenizer::from_qwen3_bpe_parts(tokens, vec![], vec![1, 2, 3, THINK], END).unwrap();
        FakeModel { tok, width: 4, panic_on, forwarded, stuck: None, lead: None, aside: false, room: None }
    }

    fn mix(t: u32, pos: u32, salt: u32, j: u32) -> f32 {
        let mut h = ((t as u64) << 32) ^ (pos as u64);
        h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (((salt as u64) << 8) | j as u64);
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 29;
        (h % 2000) as f32 / 16.0 - 62.5
    }

    pub fn forward(&self, tokens: &[u32], kv: &mut KvCache) -> Result<Tensor, String> {
        if self.panic_on.is_some_and(|p| tokens.contains(&p)) { panic!("injected: the device failed in the middle of a request"); }
        if self.room.is_some_and(|rows| kv.len + tokens.len() > rows) { panic!("wgpu error: Out of Memory"); }
        // Arm or disarm the failure of the next restore (park's fixture) on this, the engine's, thread.
        if tokens.contains(&ARM) { crate::engines::qwen::park::fixtures::INJECT_PANIC.with(|f| f.set(true)); }
        if tokens.contains(&DISARM) { crate::engines::qwen::park::fixtures::INJECT_PANIC.with(|f| f.set(false)); }
        self.forwarded.fetch_add(tokens.len(), Ordering::Relaxed);
        for &t in tokens {
            let pos = kv.len as u32;
            for (slot, heads, dim) in ROWS {
                let k: Vec<f32> = (0..heads * dim).map(|j| Self::mix(t, pos, slot as u32, j as u32)).collect();
                let v: Vec<f32> = k.iter().map(|x| -x * 0.5).collect();
                let backend = kv.layer_backends[slot].clone();
                kv.append(backend.as_ref(), slot, &Tensor::from_vec(k, vec![1, heads, dim]), &Tensor::from_vec(v, vec![1, heads, dim]));
            }
            kv.commit(1);
            let fold = |old: Option<Tensor>, shape: Vec<usize>, salt: u32| -> Tensor {
                let mut data = old.map_or_else(|| vec![0.0; shape.iter().product()], |o| o.data().to_vec());
                for (j, x) in data.iter_mut().enumerate() { *x = *x * 0.75 + Self::mix(t, 0, salt, j as u32); }
                Tensor::from_vec(data, shape)
            };
            kv.ssm_state[1] = Some(fold(kv.ssm_state[1].take(), vec![2, 3, 3], 11));
            kv.ssm_conv[1] = Some(fold(kv.ssm_conv[1].take(), vec![3, 7], 12));
            kv.ssm_state[3] = Some(fold(kv.ssm_state[3].take(), vec![2], 13));
            kv.ssm_conv[3] = Some(fold(kv.ssm_conv[3].take(), vec![4, 5], 14));
        }
        // The next word depends on everything the cache holds.
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut eat = |bits: u32| { h = (h ^ bits as u64).wrapping_mul(0x0000_0100_0000_01b3); };
        eat(kv.len as u32);
        for (slot, heads, dim) in ROWS {
            let n = kv.len * heads * dim;
            for x in &kv.k[slot].data()[..n] { eat(x.to_bits()); }
            for x in &kv.v[slot].data()[..n] { eat(x.to_bits()); }
        }
        for t in kv.ssm_state.iter().chain(&kv.ssm_conv).flatten() { for x in t.data() { eat(x.to_bits()); } }
        // (`<think>` and the tokens after it have a row only where a stuck model's run or lead names them: a model that
        // opens its own thought, or a call; every other model never writes one)
        let named = self.stuck.iter().flat_map(|(run, other)| run.iter().chain([other])).chain(self.lead.iter().flat_map(|(_, lead)| lead)).copied().max();
        let rows = ((FIRST + WORDS) as usize).max(named.map_or(0, |t| t as usize + 1));
        let mut logits = vec![0.0f32; rows];
        match &self.stuck {
            Some((run, other)) => {
                logits[run[kv.len % run.len()] as usize] = 10.0;
                logits[*other as usize] = 5.0;
            }
            None => logits[(FIRST as u64 + h % WORDS as u64) as usize] = 1.0,
        }
        if let Some((from, lead)) = &self.lead {
            if let Some(&first) = kv.len.checked_sub(*from).and_then(|at| lead.get(at)) {
                logits[first as usize] = 20.0;
            }
        }
        Ok(Tensor::from_vec(logits, vec![rows]))
    }
}

pub(crate) fn new_kv(max: usize) -> KvCache { kv_like_flash(max) }

/// What one request came back with.
#[derive(Debug, Clone, Default)]
pub(crate) struct Reply {
    pub words: Vec<u32>,
    /// What it wrote of tool calls (the engine holds them back from its text), as the previews of them said.
    pub calls: String,
    /// Its text as the engine streamed it (`words` read from it up to the first that is not a word).
    pub text: String,
    /// (cached tokens, source, common) as the engine reported them.
    pub reuse: Option<(usize, &'static str, usize)>,
    pub error: Option<String>,
    pub done: bool,
}

pub(crate) struct Engine {
    tx: Option<Sender<Job>>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// Tokens run through the model (prefill and decode), for a test that wants to count them.
    #[allow(dead_code)]
    pub forwarded: Arc<AtomicUsize>,
}

impl Engine {
    /// `budget` bytes of stash (0: parking off).
    pub fn start(budget: usize, panic_on: Option<u32>) -> Self {
        Self::start_with(budget, panic_on, None, true)
    }

    /// An engine whose model sets a displaced conversation aside whole, as a dense Llama's does.
    pub fn start_aside() -> Self {
        let forwarded = Arc::new(AtomicUsize::new(0));
        let model = FakeModel { aside: true, ..FakeModel::new(None, forwarded.clone()) };
        let engine = QwenEngine::new(Hybrid::Fake(Box::new(model)), None, 65536, false);
        let (tx, rx) = channel();
        let thread = std::thread::spawn(move || engine.run(rx));
        Engine { tx: Some(tx), thread: Some(thread), forwarded }
    }

    /// An engine whose model's "GPU" has room for `rows` rows of its cache, no more.
    pub fn start_with_room(rows: usize) -> Self {
        let forwarded = Arc::new(AtomicUsize::new(0));
        let model = FakeModel { room: Some(rows), ..FakeModel::new(None, forwarded.clone()) };
        let engine = QwenEngine::new(Hybrid::Fake(Box::new(model)), None, 65536, false).park_up_to(0);
        let (tx, rx) = channel();
        let thread = std::thread::spawn(move || engine.run(rx));
        Engine { tx: Some(tx), thread: Some(thread), forwarded }
    }

    /// An engine whose model is stuck in `run` (its next likeliest token `other`), with the guard on such runs or not.
    pub fn start_stuck(run: &[u32], other: u32, guard: bool) -> Self {
        Self::start_with(0, None, Some((run.to_vec(), other)), guard)
    }

    /// One whose model writes `lead` first (its reply's, after a prompt of `prompt` tokens), then is stuck in `run`.
    pub fn start_stuck_after(prompt: usize, lead: &[u32], run: &[u32], other: u32) -> Self {
        let forwarded = Arc::new(AtomicUsize::new(0));
        let model = FakeModel { stuck: Some((run.to_vec(), other)), lead: Some((prompt, lead.to_vec())), ..FakeModel::new(None, forwarded.clone()) };
        let engine = QwenEngine::new(Hybrid::Fake(Box::new(model)), None, 65536, false).park_up_to(0).repetition_guard(true);
        let (tx, rx) = channel();
        let thread = std::thread::spawn(move || engine.run(rx));
        Engine { tx: Some(tx), thread: Some(thread), forwarded }
    }

    fn start_with(budget: usize, panic_on: Option<u32>, stuck: Option<(Vec<u32>, u32)>, guard: bool) -> Self {
        let forwarded = Arc::new(AtomicUsize::new(0));
        let model = FakeModel { stuck, ..FakeModel::new(panic_on, forwarded.clone()) };
        let engine = QwenEngine::new(Hybrid::Fake(Box::new(model)), None, 65536, false).park_up_to(budget).repetition_guard(guard);
        let (tx, rx) = channel();
        let thread = std::thread::spawn(move || engine.run(rx));
        Engine { tx: Some(tx), thread: Some(thread), forwarded }
    }

    fn send(&self, prompt: Vec<u32>, forget: bool, session: Option<&str>, wipe: bool, cancel: bool, max_tokens: usize) -> Reply {
        self.send_with(vec![], prompt, forget, session, wipe, cancel, max_tokens)
    }

    #[allow(clippy::too_many_arguments)]
    fn send_with(&self, tools: Vec<oaiy_engine::json::Json>, prompt: Vec<u32>, forget: bool, session: Option<&str>, wipe: bool, cancel: bool, max_tokens: usize) -> Reply {
        let (events, rx) = channel();
        let job = Job {
            tools, tool_precision: false, observer_context: String::new(), prompt, images: vec![], max_tokens, think_budget: None, think_closing: vec![],
            sampling: Sampling { temperature: 0.0, reasoning_repeat_penalty: 1.0, reasoning_repeat_last_n: 0, repeat_penalty: 1.0, repeat_last_n: 0,
                presence_penalty: 0.0, frequency_penalty: 0.0, top_p: 1.0, top_k: 0, seed: 1 },
            cancel: Arc::new(std::sync::atomic::AtomicBool::new(cancel)), events, forget, session: session.map(str::to_owned), wipe, live: None,
        };
        self.tx.as_ref().unwrap().send(job).unwrap();
        let mut reply = Reply::default();
        let mut text = String::new();
        // The engine drops the job (and so the sender) when it is done with it: the loop ends.
        for event in rx {
            match event {
                Event::CacheReuse { cached, source, common } => reply.reuse = Some((cached, source, common)),
                Event::Text(t) => text.push_str(&t),
                Event::ToolPreview { text, .. } => reply.calls.push_str(&text),
                Event::Error(e) => reply.error = Some(e),
                Event::Done { .. } => reply.done = true,
                _ => {}
            }
        }
        // (a stuck model's `f(` is no word: read up to it)
        reply.words = text.split('.').filter(|w| !w.is_empty()).map_while(|w| w.parse().ok()).collect();
        reply.text = text;
        reply
    }

    pub fn ask(&self, prompt: &[u32], max_tokens: usize) -> Reply { self.send(prompt.to_vec(), false, None, false, false, max_tokens) }
    /// As `ask`, for a request that declares `tools`: the engine holds a call back from the reply's text and previews it.
    /// (A request that declares none is a text-protocol caller's: what the model writes of a call stays in its text.)
    pub fn ask_with_tools(&self, tools: Vec<oaiy_engine::json::Json>, prompt: &[u32], max_tokens: usize) -> Reply { self.send_with(tools, prompt.to_vec(), false, None, false, false, max_tokens) }
    pub fn ask_private(&self, prompt: &[u32], session: Option<&str>, max_tokens: usize) -> Reply { self.send(prompt.to_vec(), true, session, false, false, max_tokens) }
    pub fn ask_cancelled(&self, prompt: &[u32]) -> Reply { self.send(prompt.to_vec(), false, None, false, true, 4) }
    pub fn wipe(&self, session: &str) { self.send(vec![9], true, Some(session), true, false, 1); }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(t) = self.thread.take() { let _ = t.join(); }
    }
}

/// A conversation: the 520-token preamble every conversation starts with, 300 tokens of its own, then
/// messages that begin at message boundaries.
pub(crate) struct Chat { pub id: u32, pub shared_system: bool, pub messages: Vec<Vec<u32>> }

impl Chat {
    pub fn new(id: u32, first: usize) -> Self { Chat { id, shared_system: false, messages: vec![Self::message(id, 1, first)] } }
    pub fn sharing(id: u32, first: usize) -> Self { Chat { shared_system: true, ..Self::new(id, first) } }
    fn message(id: u32, turn: u32, n: usize) -> Vec<u32> {
        std::iter::once(IM).chain((1..n as u32).map(|i| 1_000 + ((id << 20) + (turn << 16) + i) % 90_000)).collect()
    }
    /// The assistant's turn as a later prompt renders it, and the user's next message.
    pub fn answered(&mut self, reply: &[u32], extra: Option<u32>, next: usize) {
        let mut turn = vec![IM, 2];
        turn.extend(extra);
        turn.extend(reply);
        turn.push(3);
        self.messages.push(turn);
        let n = self.messages.len() as u32;
        self.messages.push(Self::message(self.id, n, next));
    }
    pub fn prompt(&self) -> Vec<u32> {
        let mut p: Vec<u32> = std::iter::once(IM).chain(5..524).collect();
        let own = if self.shared_system { 0 } else { self.id };
        p.extend((0..300).map(|i| 1_000 + ((own << 20) + (1 << 19) + i) % 90_000));
        for m in &self.messages { p.extend(m); }
        p.extend([IM, 2]);
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAX: usize = 8;
    const BIG: usize = 1 << 40;

    /// The prompt for the conversation's next turn, rendered as the engine's own reply would be (the
    /// reply's tokens, then the end of the turn).
    fn next_turn(chat: &mut Chat, reply: &Reply, next: usize) -> Vec<u32> {
        chat.answered(&reply.words, None, next);
        chat.prompt()
    }

    /// The same conversations on an engine that sets nothing aside: what the answers must be.
    fn without_parking(script: &dyn Fn(&Engine) -> Vec<Reply>) -> Vec<Reply> {
        script(&Engine::start(0, None))
    }

    fn two_conversations(e: &Engine) -> Vec<Reply> {
        let (mut a, mut b) = (Chat::new(10, 3_000), Chat::new(20, 1_500));
        let mut out = Vec::new();
        for round in 0..3 {
            for chat in [&mut a, &mut b] {
                let prompt = chat.prompt();
                let reply = e.ask(&prompt, MAX);
                if round < 2 { chat.answered(&reply.words, None, 200); }
                out.push(reply);
            }
        }
        out
    }

    /// A model stuck writing the same five tokens (a tool call's list, the same item again and again): the engine
    /// has it pick another token once the run is past its limit, and the reply ends where the model's other choice
    /// ends it, as a list closes. Left alone it wrote to the reply's last token.
    #[test]
    fn a_reply_stuck_in_a_run_is_turned_from_it_and_ends() {
        let run = [10, 11, 12, 13, 14];
        let prompt: Vec<u32> = std::iter::once(IM).chain(20..40).collect();
        let left = Engine::start_stuck(&run, END, false).ask(&prompt, 3_000);
        assert_eq!((left.words.len(), left.done, left.error.is_none()), (3_000, true, true), "unguarded: to the reply's limit");
        let turned = Engine::start_stuck(&run, END, true).ask(&prompt, 3_000);
        assert!(turned.done && turned.error.is_none(), "{:?}", turned.error);
        // (its limit of 512 tokens, and a turn of the run more: these words have no comma to be turned at)
        let limit = crate::guards::repetition::CycleGuard::limit(run.len());
        assert_eq!(turned.words.len(), limit + run.len() - 1);
        assert!(turned.words.iter().all(|w| run.contains(w)), "what it wrote before is its own");
    }

    /// One that goes back to its run each time it is turned is stopped, saying why.
    #[test]
    fn a_reply_that_goes_back_to_its_run_is_stopped() {
        let run = [10, 11, 12, 13, 14];
        let prompt: Vec<u32> = std::iter::once(IM).chain(20..40).collect();
        let reply = Engine::start_stuck(&run, 50, true).ask(&prompt, 20_000);
        let error = reply.error.expect("stopped");
        assert!(error.contains(crate::guards::repetition::CODE) && error.contains("repeating the same 5 tokens"), "{error}");
        assert_eq!(reply.words.iter().filter(|&&w| w == 50).count(), 3, "turned three times first");
        // (each turn halves the next run's limit: stopped within twice the first, where 20,000 were asked for)
        let limit = crate::guards::repetition::CycleGuard::limit(run.len());
        assert!(reply.words.len() < 2 * limit + 4 * run.len(), "{} words", reply.words.len());
        // and the engine answers the next request (the state the stopped one left is not taken for a whole one)
        let e = Engine::start_stuck(&run, 50, true);
        assert!(e.ask(&prompt, 20_000).error.is_some());
        let again = e.ask(&prompt, 40);
        assert_eq!((again.words.len(), again.error), (40, None));
    }

    /// A model that writes a long block again whole (a file's second copy in the call that writes it; its words of many
    /// kinds, no shorter run among them): stopped in the third copy, saying why, and not turned (another word there
    /// would leave the copy in the file). Left alone it wrote to the reply's last token.
    #[test]
    fn a_reply_that_writes_a_long_block_again_is_stopped_in_its_third_copy() {
        let mut x = 7u32;
        let block: Vec<u32> = (0..1100)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                FIRST + x % WORDS
            })
            .collect();
        let prompt: Vec<u32> = std::iter::once(IM).chain(20..40).collect();
        let left = Engine::start_stuck(&block, END, false).ask(&prompt, 3_000);
        assert_eq!((left.words.len(), left.done, left.error.is_none()), (3_000, true, true), "unguarded: to the reply's limit");
        let reply = Engine::start_stuck(&block, END, true).ask(&prompt, 3_000);
        let error = reply.error.expect("stopped");
        assert!(error.contains(crate::guards::repetition::CODE) && error.contains("repeating the same 1100 tokens"), "{error}");
        assert_eq!(reply.words.len(), 2 * 1100 + crate::guards::repetition::CycleGuard::INTO - 1, "its two copies and the third's first words");
    }

    /// A model that writes a call inside itself again and again in a tool call's arguments (a 33B with its thinking off
    /// wrote `dirs.indexOf(` 513 times into a file, was turned at the run's limit, closed the call and saved the file
    /// so): stopped at 32 turns of the run (`CycleGuard::nested`; 128 tokens of a one-token turn), not turned, saying
    /// what it repeated and that it was in a call. Outside a call the same run is turned from, as a run is.
    #[test]
    fn a_reply_nesting_a_call_in_itself_in_a_tool_call_is_stopped_saying_what_it_wrote() {
        let prompt: Vec<u32> = std::iter::once(IM).chain(20..40).collect();
        // (the request declares a tool: the engine holds the call back from the text and previews it)
        let tools = || vec![oaiy_engine::json::Json::parse(br#"{"function":{"name":"f","parameters":{"type":"object","properties":{}}}}"#).unwrap()];
        let reply = Engine::start_stuck_after(prompt.len(), &[CALL], &[NEST], END).ask_with_tools(tools(), &prompt, 3_000);
        assert_eq!(reply.error.as_deref(), Some("generation_repetition: the reply went on repeating the same token (\"f(\", 128 times: 128 tokens) in a tool call and was stopped"));
        assert_eq!(reply.calls, format!("<tool_call>{}", "f(".repeat(127)), "the call as written, up to the run's 128th");
        // a request that declares no tools is a text-protocol caller's: stopped the same, and the call it wrote is its text
        let text = Engine::start_stuck_after(prompt.len(), &[CALL], &[NEST], END).ask(&prompt, 3_000);
        assert_eq!(text.error, reply.error);
        assert_eq!((text.calls.as_str(), text.text), ("", format!("<tool_call>{}", "f(".repeat(127))), "the call as written, in the text");
        // a turn of three tokens, whose limit (128) is no multiple of it: quoted as the run began, not as it was cut
        let three = Engine::start_stuck_after(prompt.len(), &[CALL], &[NEST, FIRST, FIRST + 1], END).ask(&prompt, 3_000);
        assert_eq!(three.error.as_deref(), Some("generation_repetition: the reply went on repeating the same 3 tokens (\"4.5.f(\", 42 times: 128 tokens) in a tool call and was stopped"));
        // outside a call: turned from a turn past its limit (where the other token ends the reply), as a run is
        let turned = Engine::start_stuck(&[NEST], END, true).ask(&prompt, 3_000);
        assert!(turned.done && turned.error.is_none(), "{:?}", turned.error);
        assert_eq!(turned.text, "f(".repeat(128));
        // and left alone, it writes to the reply's limit
        let left = Engine::start_stuck(&[NEST], END, false).ask(&prompt, 500);
        assert_eq!(left.text, "f(".repeat(500));
    }

    #[test]
    fn the_real_engine_brings_a_conversation_back_from_ram_and_answers_as_it_would_have() {
        let want = without_parking(&two_conversations);
        let e = Engine::start(BIG, None);
        let got = two_conversations(&e);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.words, w.words, "request {i}: what the engine answers must not depend on the stash");
            assert!(g.error.is_none() && g.done);
        }
        // Round 0 reads everything (the first conversation is parked as the second displaces it); rounds 1 and 2 are swap-ins.
        let sources: Vec<_> = got.iter().map(|r| r.reuse.unwrap().1).collect();
        assert_eq!(sources, ["none", "none", "ram", "ram", "ram", "ram"], "{got:?}");
        assert!(want.iter().all(|r| r.reuse.unwrap().1 != "ram"));
        // Only what is new is read: the end of the reply, the next message, the header.
        for r in &got[2..] { assert!(r.reuse.unwrap().0 > 1_000, "{r:?}"); }
    }

    /// A dense Llama's conversation that another displaces is set aside whole and comes back when it goes on (the
    /// other then set aside in its place), as two conversations taking turns are (an agent and its sub-agent): what
    /// the engine answers is what it answers reading each again, and only what is new is read.
    #[test]
    fn a_conversation_set_aside_whole_comes_back_and_answers_as_it_would_have() {
        let want = without_parking(&two_conversations);
        let e = Engine::start_aside();
        let got = two_conversations(&e);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.words, w.words, "request {i}: what the engine answers must not depend on what it set aside");
            assert!(g.error.is_none() && g.done);
        }
        let sources: Vec<_> = got.iter().map(|r| r.reuse.unwrap().1).collect();
        assert_eq!(sources, ["none", "none", "aside", "aside", "aside", "aside"], "{got:?}");
        for r in &got[2..] { assert!(r.reuse.unwrap().0 > 1_000, "{r:?}"); }
    }

    /// An incognito session's conversation set aside goes with the session: a request of another session, or none,
    /// finds nothing of it.
    #[test]
    fn an_incognito_sessions_conversation_set_aside_goes_with_it() {
        let e = Engine::start_aside();
        let (a, b) = (Chat::new(10, 3_000), Chat::new(20, 1_500));
        e.ask_private(&a.prompt(), Some("s"), 4);
        e.ask_private(&b.prompt(), Some("s"), 4);
        // (the session's own: its first conversation comes back)
        assert_eq!(e.ask_private(&a.prompt(), Some("s"), 4).reuse.unwrap().1, "aside");
        // another request: the session is wiped, the one it set aside with it
        let other = e.ask(&b.prompt(), 4);
        assert_eq!(other.reuse.unwrap().0, 0, "{other:?}");
        assert_eq!(e.ask(&a.prompt(), 4).reuse.unwrap().0, 0);
    }

    /// An incognito request (with or without a session) never reuses a non-incognito conversation
    /// that was set aside, and clears it so a subsequent normal request starts clean.
    #[test]
    fn an_incognito_request_never_reuses_a_public_aside_conversation() {
        for session in [None, Some("s")] {
            let e = Engine::start_aside();
            let (a, b) = (Chat::new(10, 3_000), Chat::new(20, 1_500));
            e.ask(&a.prompt(), 4);
            e.ask(&b.prompt(), 4); // sets public `a` aside
            let priv_a = e.ask_private(&a.prompt(), session, 4);
            assert_eq!((priv_a.reuse.unwrap().0, priv_a.reuse.unwrap().1), (0, "none"), "session={session:?}: {priv_a:?}");
            // And after returning to normal traffic, public `a` is gone too.
            let pub_a = e.ask(&a.prompt(), 4);
            assert_eq!((pub_a.reuse.unwrap().0, pub_a.reuse.unwrap().1), (0, "none"), "session={session:?}: {pub_a:?}");
        }
    }

    #[test]
    fn shared_system_prompt_ending_at_a_boundary_is_set_aside_as_a_copy_in_the_real_engine() {
        let script = |e: &Engine| {
            let (mut a, mut b) = (Chat::sharing(10, 3_000), Chat::sharing(20, 1_500));
            let mut out = Vec::new();
            for round in 0..3 {
                for chat in [&mut a, &mut b] {
                    let r = e.ask(&chat.prompt(), MAX);
                    if round < 2 { chat.answered(&r.words, None, 200); }
                    out.push(r);
                }
            }
            out
        };
        let want = without_parking(&script);
        let e = Engine::start(BIG, None);
        let got = script(&e);
        for (g, w) in got.iter().zip(&want) { assert_eq!(g.words, w.words); }
        let sources: Vec<_> = got.iter().map(|r| r.reuse.unwrap().1).collect();
        assert_eq!(sources, ["none", "checkpoint", "ram", "ram", "ram", "ram"], "{got:?}");
    }

    #[test]
    fn an_incognito_request_takes_nothing_from_the_stash_and_empties_it() {
        let e = Engine::start(BIG, None);
        let (mut a, mut b) = (Chat::new(10, 3_000), Chat::new(20, 1_500));
        let ra = e.ask(&a.prompt(), MAX);
        let rb = e.ask(&b.prompt(), MAX);
        assert_eq!((ra.reuse.unwrap().1, rb.reuse.unwrap().1), ("none", "none"));
        let next_a = next_turn(&mut a, &ra, 200);
        // The incognito request that continues A gets nothing from the stash...
        let p = e.ask_private(&next_a, None, MAX);
        assert_eq!((p.reuse.unwrap().0, p.reuse.unwrap().1), (0, "none"), "{p:?}");
        // ...and the engine holds nothing afterwards: A is read from nothing.
        let again = e.ask(&next_a, MAX);
        assert_eq!(again.reuse.unwrap().1, "none", "{again:?}");
        assert_eq!(again.words, p.words);
        let _ = (&mut b, rb);
    }

    #[test]
    fn a_private_session_is_never_set_aside_nor_restored_into_a_normal_request() {
        let e = Engine::start(BIG, None);
        let mut p = Chat::new(30, 3_000);
        let r1 = e.ask_private(&p.prompt(), Some("s"), MAX);
        let p2 = next_turn(&mut p, &r1, 200);
        // The session continues from its own state in memory...
        let r2 = e.ask_private(&p2, Some("s"), MAX);
        assert_eq!(r2.reuse.unwrap().1, "memory", "{r2:?}");
        // ...a big normal request displaces it (and wipes it: nothing of it is set aside)...
        let big = Chat::new(40, 3_000);
        e.ask(&big.prompt(), MAX);
        // ...so that neither the session nor anyone sending its prompt finds it again.
        let p3 = next_turn(&mut p, &r2, 200);
        let n = e.ask(&p3, MAX);
        assert_eq!(n.reuse.unwrap().1, "none", "{n:?}");
    }

    #[test]
    fn a_request_the_device_fails_on_leaves_the_stash_and_the_next_requests_sound() {
        const BOOM: u32 = 77_777;
        let e = Engine::start(BIG, Some(BOOM));
        let (mut a, b) = (Chat::new(10, 3_000), Chat::new(20, 1_500));
        let ra = e.ask(&a.prompt(), MAX);
        e.ask(&b.prompt(), MAX);
        // A is set aside. A request that dies in the middle of its prefill...
        let mut poison = Chat::new(50, 2_000);
        poison.messages[0][1_500] = BOOM;
        let dead = e.ask(&poison.prompt(), MAX);
        assert!(dead.error.is_some() && !dead.done, "{dead:?}");
        // ...does not take the stash with it: A comes back from RAM.
        let next_a = next_turn(&mut a, &ra, 200);
        let back = e.ask(&next_a, MAX);
        assert_eq!(back.reuse.unwrap().1, "ram", "{back:?}");
        let cold = Engine::start(0, None).ask(&next_a, MAX);
        assert_eq!(back.words, cold.words);
    }

    #[test]
    fn a_prompt_the_gpus_have_no_room_for_is_answered_as_past_the_context_and_the_engine_goes_on() {
        // A card of wgpu's own says it has no room through its error handler ("wgpu error: Out of Memory"): that was not
        // read as no room, so the request was not asked again, and it failed as "native Qwen inference failed", which
        // ended OAIY's Agent's run (Nanbeige 4.3 33B over two RTX 5090s, a conversation past 32,768 tokens).
        let e = Engine::start_with_room(32_768);
        let prompt = Chat::new(30, 40_000).prompt();
        let refused = e.ask(&prompt, MAX);
        let said = refused.error.expect("refused");
        assert!(said.starts_with(crate::api::NO_ROOM), "{said}");
        // what it needed, and as the window the room its copy had before it had to grow (a power of two), in the words
        // OAIY's Agent reads a window from
        assert!(said.contains(&format!("at {} positions", prompt.len() + 1)), "{said}");
        assert!(said.contains("maximum context length is 32768 tokens"), "{said}");
        // asked once more from the start first (what the model keeps on its cards let go): its prompt read twice
        assert!(e.forwarded.load(Ordering::Relaxed) >= 2 * 31_000, "{}", e.forwarded.load(Ordering::Relaxed));
        // and the engine goes on: a conversation within the room is answered
        let next = e.ask(&Chat::new(31, 2_000).prompt(), MAX);
        assert!(next.done && next.error.is_none(), "{next:?}");
    }

    #[test]
    fn a_reply_that_outgrows_the_gpus_room_is_answered_as_past_the_context() {
        // The prompt fits, and the reply passes the room partway: no word is taken back, the request is not asked again
        // (its words were sent), and it ends past the context, the window the room before it had to grow.
        let e = Engine::start_with_room(32_768);
        let mut chat = Chat::new(40, 31_000);
        while chat.prompt().len() < 32_740 {
            chat.messages[0].push(1_234);
        }
        let reply = e.ask(&chat.prompt(), 200);
        assert!(!reply.done && !reply.words.is_empty(), "{reply:?}");
        let said = reply.error.expect("stopped partway");
        assert!(said.starts_with(crate::api::NO_ROOM) && said.contains("maximum context length is 32768 tokens"), "{said}");
    }

    #[test]
    fn a_cancelled_request_leaves_a_state_that_is_sound() {
        let e = Engine::start(BIG, None);
        let (mut a, b) = (Chat::new(10, 3_000), Chat::new(20, 1_500));
        let ra = e.ask(&a.prompt(), MAX);
        e.ask(&b.prompt(), MAX);
        let next_a = next_turn(&mut a, &ra, 200);
        // A's request is cancelled before it starts: it may swap A in and stop.
        e.ask_cancelled(&next_a);
        let back = e.ask(&next_a, MAX);
        let cold = Engine::start(0, None).ask(&next_a, MAX);
        assert_eq!(back.words, cold.words);
        assert_ne!(back.reuse.unwrap().1, "none", "{back:?}");
    }

    #[test]
    fn a_parked_conversation_keeps_its_checkpoints_so_a_rerendered_reply_resumes_from_one() {
        // The runner's A1 is set aside as B1 displaces it; its next prompt renders the last reply with
        // something more in it, so it can only resume from a checkpoint of A1: the checkpoints must have
        // gone into the stash with it (the order of park_displaced and the checkpoint retain in generate).
        let e = Engine::start(BIG, None);
        let (mut a, b) = (Chat::new(10, 3_000), Chat::new(20, 1_500));
        let a1 = a.prompt();
        let r1 = e.ask(&a1, MAX);
        e.ask(&b.prompt(), MAX);
        a.answered(&r1.words, Some(9), 200);
        let r2 = e.ask(&a.prompt(), MAX);
        let (cached, source, _) = r2.reuse.unwrap();
        assert_eq!((source, cached), ("ram", a1.len() - 1), "{r2:?}");
    }

    #[test]
    fn a_restore_the_device_refuses_falls_back_to_reading_the_prompt_in_the_real_engine() {
        let e = Engine::start(BIG, None);
        let (mut a, b) = (Chat::new(10, 3_000), Chat::new(20, 1_500));
        let ra = e.ask(&a.prompt(), MAX);
        let rb = e.ask(&b.prompt(), MAX);
        let next_a = { a.answered(&ra.words, None, 200); a.prompt() };
        // The tiny request sets B aside as it displaces it, and arms the failure of the next restore.
        e.ask(&[IM, ARM], 1);
        let failed = e.ask(&next_a, MAX);
        assert_eq!(failed.reuse.unwrap().1, "none", "the restore failed, the prompt is read: {failed:?}");
        e.ask(&[IM, DISARM], 1);
        assert_eq!(failed.words, Engine::start(0, None).ask(&next_a, MAX).words);
        // B is still in the stash, and comes back.
        let mut b2 = Chat::new(20, 1_500);
        b2.answered(&rb.words, None, 200);
        let back = e.ask(&b2.prompt(), MAX);
        assert_eq!(back.reuse.unwrap().1, "ram", "{back:?}");
        assert_eq!(back.words, Engine::start(0, None).ask(&b2.prompt(), MAX).words);
    }

    #[test]
    fn the_end_of_a_private_session_wipes_what_the_engine_held_of_it() {
        let e = Engine::start(BIG, None);
        let mut p = Chat::new(30, 3_000);
        let r1 = e.ask_private(&p.prompt(), Some("s"), MAX);
        let p2 = next_turn(&mut p, &r1, 200);
        e.wipe("s");
        let r2 = e.ask_private(&p2, Some("s"), MAX);
        assert_eq!(r2.reuse.unwrap().1, "none", "the session's state went with the session: {r2:?}");
    }

    fn fuzz_seeds(default: u64) -> u64 { std::env::var("PARK_FUZZ_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(default) }

    /// A small deterministic generator.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17;
            (self.0 >> 11) % n
        }
    }

    /// Random requests over a few conversations (continued, re-rendered, retried, edited, tiny, incognito,
    /// wiped, cancelled, failing): what the engine answers must be what an engine that sets nothing aside
    /// answers, whatever the stash held and whatever it did.
    fn random_script(seed: u64, steps: usize, e: &Engine, log: &mut Vec<String>, boom: u32) -> Vec<Vec<u32>> {
        let mut rng = Rng(seed * 0x9E37_79B9 + 1);
        let sizes = [2_800usize, 1_300, 2_100, 1_700];
        let mut chats: Vec<Chat> = (0..4).map(|i| if i % 2 == 0 { Chat::new(10 + i as u32, sizes[i]) } else { Chat::sharing(10 + i as u32, sizes[i]) }).collect();
        let mut last: Vec<Option<Reply>> = vec![None; 4];
        let mut answers = Vec::new();
        for step in 0..steps {
            let c = rng.next(4) as usize;
            let what = rng.next(100);
            let chat = &mut chats[c];
            let (prompt, kind) = match (what, last[c].clone()) {
                (0..=44, Some(r)) => { chat.answered(&r.words, None, 150 + rng.next(300) as usize); (chat.prompt(), "continue") }
                (45..=54, Some(r)) => { chat.answered(&r.words, Some(9), 150 + rng.next(300) as usize); (chat.prompt(), "rerender") }
                (55..=62, Some(_)) => (chat.prompt(), "retry"),
                (63..=70, Some(_)) => {
                    // edit a message somewhere in the middle
                    let m = rng.next(chat.messages.len() as u64) as usize;
                    let at = 1 + rng.next(chat.messages[m].len() as u64 - 1) as usize;
                    chat.messages[m][at] = 2_000 + rng.next(1_000) as u32;
                    (chat.prompt(), "edit")
                }
                (71..=78, _) => ((0..300 + rng.next(600) as u32).map(|i| if i == 0 { IM } else { 50_000 + i }).collect(), "tiny"),
                (79..=84, _) => (chat.prompt(), "private"),
                (85..=87, _) => (chat.prompt(), "private-session"),
                (88..=89, _) => (vec![], "wipe"),
                (90..=92, _) => (chat.prompt(), "cancelled"),
                (93..=94, _) => { let mut p = chat.prompt(); let n = p.len(); p[n / 2] = boom; (p, "boom") }
                _ => (chat.prompt(), "again"),
            };
            let reply = match kind {
                "private" => e.ask_private(&prompt, None, MAX),
                "private-session" => e.ask_private(&prompt, Some("s1"), MAX),
                "wipe" => { e.wipe("s1"); Reply::default() }
                "cancelled" => e.ask_cancelled(&prompt),
                _ => e.ask(&prompt, MAX),
            };
            log.push(format!("{step}: chat {c} {kind} len {} -> {:?} err={:?}", prompt.len(), reply.reuse, reply.error));
            if kind == "boom" || kind == "wipe" || kind == "cancelled" { answers.push(vec![reply.error.is_some() as u32, reply.done as u32]); continue; }
            if reply.error.is_none() && reply.done { last[c] = Some(reply.clone()); }
            answers.push(reply.words);
        }
        answers
    }

    #[test]
    fn what_the_real_engine_answers_does_not_depend_on_what_it_set_aside() {
        const BOOM: u32 = 77_777;
        let mut sources = std::collections::BTreeMap::<&str, usize>::new();
        for seed in 1..=fuzz_seeds(24) {
            let (mut plain_log, mut log) = (Vec::new(), Vec::new());
            let plain = random_script(seed, 70, &Engine::start(0, Some(BOOM)), &mut plain_log, BOOM);
            let e = Engine::start(BIG, Some(BOOM));
            let parked = random_script(seed, 70, &e, &mut log, BOOM);
            for (i, (p, q)) in plain.iter().zip(&parked).enumerate() {
                assert_eq!(p, q, "seed {seed} step {i}\nplain:  {}\nparked: {}\n{}", plain_log[i], log[i], log.join("\n"));
            }
            for l in &log { if let Some(s) = l.split("-> Some((").nth(1) { let src = s.split('"').nth(1).unwrap_or("?"); *sources.entry(match src { "ram" => "ram", "memory" => "memory", "checkpoint" => "checkpoint", _ => "none" }).or_default() += 1; } }
        }
        eprintln!("sources over the random scripts: {sources:?}");
        assert!(sources["ram"] > 20, "{sources:?}: the scripts never exercised the stash");
    }

    #[test]
    fn a_small_budget_evicts_without_changing_any_answer() {
        const BOOM: u32 = 77_777;
        for seed in 1..=fuzz_seeds(8) {
            let (mut plain_log, mut log) = (Vec::new(), Vec::new());
            let plain = random_script(seed, 70, &Engine::start(0, Some(BOOM)), &mut plain_log, BOOM);
            // Room for about two of the conversations (each is 1.5-3k tokens, 3-4 MB in the fake's small cache).
            let tight = random_script(seed, 70, &Engine::start(300_000, Some(BOOM)), &mut log, BOOM);
            assert_eq!(plain, tight, "seed {seed}\n{}", log.join("\n"));
        }
    }
}
