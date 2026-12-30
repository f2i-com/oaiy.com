//! A live conversation, a second at a time: what was heard in it goes in, and what the model makes of it comes out: it
//! goes on listening, or speaks (its words, and their sound), and beside either it may call a tool. MiniCPM-o 5.5's
//! duplex protocol with tools, as its publisher's `FcDuplex` runs it, over a language model ([`Words`]) and the model's
//! ears and voice ([`Senses`]).
//!
//! What this adds to it: a line the application wants said in its own words (a greeting) is given to the model as though
//! it had chosen them, at the pace speech has, so it knows what it said; and a conversation that outgrows the context goes
//! on with its instructions and its last minutes, where it would have ended.

use std::collections::VecDeque;

use oaiy_engine::json::Json;
use tokenizer::Tokenizer;

use super::protocol::{Slots, Sym};
use super::sampling::{likeliest, likeliest_of_all, pick, speaks, Drawn};
use super::talker::UNIT_CODES;
use super::tokens::{text, Tokens};
use super::wire::{self, Event};

/// The samples of a unit: a second at 16 kHz.
pub const UNIT_SAMPLES: usize = 16_000;

/// The tokens a unit's spoken slot takes at most, its first (speak) among them.
const SPOKEN_MOST: usize = 24;
/// The tokens the quiet slot takes in a unit, of one that speaks and one that listens: a unit has to be done in its
/// second. A call longer than that goes on in the next.
const QUIET_SPEAKING: usize = 25;
const QUIET_LISTENING: usize = 45;
/// A call written past this many tokens is not one that ends.
const CALL_MOST: usize = 4096;
/// The positions a unit may take, events and all but a long result: what has to be left before one begins.
const UNIT_ROOM: usize = 1024;

/// The language model under a conversation, which holds what it has read.
pub trait Words {
    /// `tokens`' input rows, `[tokens, width]`.
    fn rows(&self, tokens: &[u32]) -> Result<Vec<f32>, String>;
    fn width(&self) -> usize;
    /// Read `rows` on: the last one's logits, and the state the model was in after it (its output norm's).
    fn read(&mut self, rows: &[f32]) -> Result<(Vec<f32>, Vec<f32>), String>;
    /// The positions read so far, and the most there may be.
    fn held(&self) -> usize;
    fn most(&self) -> usize;
    /// Everything read forgotten.
    fn forget(&mut self);
    /// This place kept: [`Words::back`] goes back to it.
    fn mark(&mut self);
    /// Everything read since the last [`Words::mark`] forgotten, as though it had never been read.
    fn back(&mut self) -> Result<(), String>;
}

/// The model's ears and voice, with the state a conversation leaves in them.
pub trait Senses {
    /// The voice it is to speak in, as input rows for its instructions.
    fn sample(&mut self) -> Result<Vec<f32>, String>;
    /// A unit's sound (16 kHz) as input rows.
    fn hear(&mut self, pcm: &[f32]) -> Result<Vec<f32>, String>;
    /// A sound by itself (16 kHz), of no unit: what was heard in the conversation is left as it is.
    fn clip(&mut self, pcm: &[f32]) -> Result<Vec<f32>, String>;
    /// The sound (24 kHz) of a unit's words, each with the state after it; `end`: the turn is over with them. `most`: the
    /// audio tokens it may take.
    fn speak(&mut self, words: &[(u32, Vec<f32>)], end: bool, most: usize) -> Result<Vec<f32>, String>;
    /// The turn dropped where it is: the next words are a new turn's.
    fn fall_silent(&mut self);
}

/// What a conversation is to be.
#[derive(Clone, Debug)]
pub struct Brief {
    /// Who the model is, and what it is there to do.
    pub task: String,
    /// The tools it may call, as [`wire::declared`] gives them.
    pub tools: Vec<Json>,
    pub drawn: Drawn,
    /// How sure it has to be to speak, of 0 to 1. Its publisher's is 0.3: it listens some 55 seconds for each it begins
    /// to speak in, and was not taught to make up for that.
    pub speak_over: f32,
    pub seed: u64,
}

/// A second of a conversation.
#[derive(Clone, Debug, Default)]
pub struct Unit {
    /// What was heard, 16 kHz.
    pub pcm: Vec<f32>,
    /// What calls gave: a call's id and its result.
    pub results: Vec<(String, String)>,
    /// What the application tells the model, of no call.
    pub notes: Vec<String>,
    /// Lines to be said in these words, one after another, each a turn of its own once the one going on is over.
    pub say: Vec<String>,
    /// Stop speaking now, and leave out the lines given before that are not said yet.
    pub hush: bool,
}

/// Something that was said, to be written down by the model: the record of a call in the words of the one that heard it.
/// The conversation does not know of it.
pub struct Writing {
    pcm: Vec<f32>,
    /// The sound as the model reads it, once it has been heard.
    heard: Option<Vec<f32>>,
    /// What is written of it so far: a second of the conversation comes first, and it goes on after it.
    written: Vec<u32>,
}

impl Writing {
    /// `pcm`: 16 kHz, 30 seconds of it at most are read as one.
    pub fn of(pcm: Vec<f32>) -> Self {
        Self { pcm, heard: None, written: Vec::new() }
    }

    /// The most tokens there may be of it: speech is some four a second, and more than twice that is a model that repeats
    /// itself.
    fn most(&self) -> usize {
        24 + 10 * self.pcm.len().div_ceil(UNIT_SAMPLES)
    }
}

/// What the model did.
#[derive(Clone, Debug, PartialEq)]
pub enum Did {
    /// It listened, or spoke; how likely it held it to be that it should speak.
    Listened(f32),
    Spoke(f32),
    /// The next of the lines it was given ([`Unit::say`]) begins: what it says up to the end of this turn is that line.
    Line,
    /// More of what it is saying.
    Words(String),
    /// Their sound, 24 kHz.
    Sound(Vec<f32>),
    /// It has said what it had to say. `hushed`: it was stopped.
    TurnOver { hushed: bool },
    /// A tool it wants called. Its result goes into a later unit's [`Unit::results`].
    Call { id: String, name: String, arguments: Json },
    /// A call that could not be read; the model has been told so.
    Unread { id: String, error: String },
}

/// A piece of a unit as it was read: what a conversation that has outgrown its context is read again from.
enum Piece {
    Tokens(Vec<u32>),
    Rows(Vec<f32>),
}

pub struct Session<'a> {
    tok: &'a Tokenizer,
    t: Tokens,
    brief: Brief,
    /// The instructions: before the voice's sample, the sample, after it.
    system: Vec<Piece>,
    slots: Slots,
    /// Rows written that the model has not read yet: it reads them with the next ones it has to answer.
    waiting: Vec<f32>,
    /// The last units, as they were read, with the rows each took.
    units: VecDeque<(usize, Vec<Piece>)>,
    unit: Vec<Piece>,
    events: Vec<Event>,
    /// Lines to be said, and the one being said.
    lines: VecDeque<VecDeque<u32>>,
    line: Option<VecDeque<u32>>,
    said: Vec<u32>,
    /// The bytes of a character not whole yet.
    partial: Vec<u8>,
    call: Vec<u32>,
    calls: Vec<String>,
    made: usize,
}

impl<'a> Session<'a> {
    /// A conversation as `brief` has it: its instructions read, the first unit next.
    pub fn open(tok: &'a Tokenizer, brief: Brief, words: &mut dyn Words, senses: &mut dyn Senses) -> Result<Session<'a>, String> {
        let t = Tokens::of(tok)?;
        let mut before = vec![t.im_start];
        before.extend(text(tok, "system\n")?);
        before.extend(text(tok, wire::DUPLEX)?);
        before.push(t.audio_start);
        let mut after = vec![t.audio_end];
        after.extend(wire::system(tok, &brief.task, &brief.tools)?);
        after.push(t.im_end);
        let system = vec![Piece::Tokens(before), Piece::Rows(senses.sample()?), Piece::Tokens(after)];
        let mut s = Session {
            tok,
            t,
            brief,
            system,
            slots: Slots::new(false),
            waiting: Vec::new(),
            units: VecDeque::new(),
            unit: Vec::new(),
            events: Vec::new(),
            lines: VecDeque::new(),
            line: None,
            said: Vec::new(),
            partial: Vec::new(),
            call: Vec::new(),
            calls: Vec::new(),
            made: 0,
        };
        words.forget();
        s.instruct(words)?;
        let rows = s.waiting.len() / words.width().max(1);
        if rows + 4 * UNIT_ROOM > words.most() {
            return Err(format!("the instructions are {rows} tokens, and the model's context is {} here", words.most()));
        }
        s.read(words)?;
        Ok(s)
    }

    /// One second: `out` is told what the model does as it does it.
    pub fn unit(&mut self, words: &mut dyn Words, senses: &mut dyn Senses, unit: Unit, out: &mut dyn FnMut(Did)) -> Result<(), String> {
        let t = self.t.clone();
        if unit.hush {
            self.lines.clear();
        }
        for line in unit.say.iter().map(|l| l.trim()).filter(|l| !l.is_empty()) {
            self.lines.push_back(text(self.tok, line)?.into());
        }
        for (id, content) in unit.results {
            // (a result of no call of its own, or a second one of a call, would be read as one it never made)
            if let Some(at) = self.calls.iter().position(|c| *c == id) {
                self.calls.remove(at);
                self.events.push(Event::Result { id, content });
            }
        }
        self.events.extend(unit.notes.into_iter().filter(|n| !n.trim().is_empty()).map(Event::Note));
        let events = wire::events(self.tok, &t, &std::mem::take(&mut self.events))?;
        let heard = senses.hear(&unit.pcm)?;
        self.make_room(words, events.len())?;

        self.put(words, &[t.unit, t.heard])?;
        self.put_rows(heard);
        self.put(words, &[t.heard_end])?;
        self.put(words, &events)?;
        self.put(words, &[t.spoken])?;
        let spoke = self.spoken(words, senses, unit.hush, out)?;
        self.put(words, &[t.spoken_end, t.quiet])?;
        self.quiet(words, if spoke { QUIET_SPEAKING } else { QUIET_LISTENING }, out)?;
        self.put(words, &[t.quiet_end, t.unit_end])?;
        let rows = self.unit.iter().map(|p| p.rows(words.width())).sum();
        self.units.push_back((rows, std::mem::take(&mut self.unit)));
        Ok(())
    }

    /// `writing` written down, or as much of it as there is time for before `wanted` (asked after each word: a second
    /// waits): what was said, once it is all there. The conversation is left as it was.
    pub fn write(&mut self, words: &mut dyn Words, senses: &mut dyn Senses, writing: &mut Writing, wanted: &mut dyn FnMut() -> bool) -> Result<Option<String>, String> {
        let t = self.t.clone();
        if writing.heard.is_none() {
            writing.heard = Some(senses.clip(&writing.pcm)?);
        }
        let heard = writing.heard.as_deref().unwrap_or_default();
        if heard.is_empty() {
            // (too short a sound for the model to hear: nothing was said in it)
            return Ok(Some(String::new()));
        }
        // (the rows the conversation has not read are read here too, and stay unread for it)
        let mut rows = self.waiting.clone();
        let (before, after) = wire::written(self.tok, &t)?;
        rows.extend(words.rows(&before)?);
        rows.extend_from_slice(heard);
        rows.extend(words.rows(&after)?);
        if !writing.written.is_empty() {
            rows.extend(words.rows(&writing.written)?);
        }
        let most = writing.most();
        if words.held() + rows.len() / words.width().max(1) + most > words.most() {
            return Err("the conversation leaves no room to write in".into());
        }
        words.mark();
        let wrote = (|| loop {
            let (logits, _) = words.read(&rows)?;
            let id = likeliest_of_all(&logits);
            if !t.is_word(id) {
                return Ok(true);
            }
            writing.written.push(id);
            if writing.written.len() >= most {
                return Err("what the model wrote has no end".to_owned());
            }
            if wanted() {
                return Ok(false);
            }
            rows = words.rows(&[id])?;
        })();
        words.back()?;
        Ok(wrote?.then(|| wire::read_back(&self.tok.decode(&writing.written))))
    }

    /// The unit's spoken slot: whether it spoke in it.
    fn spoken(&mut self, words: &mut dyn Words, senses: &mut dyn Senses, hush: bool, out: &mut dyn FnMut(Did)) -> Result<bool, String> {
        let t = self.t.clone();
        let (mut logits, _) = self.read(words)?;
        let sure = speaks(&logits, &t);
        self.slots.begin_spoken();
        let going_on = self.slots.turn_open();
        if !going_on {
            self.line = self.lines.pop_front();
        }
        if !going_on && self.line.is_none() && (hush || sure <= self.brief.speak_over) {
            self.slots.spoke(Sym::Listen);
            self.put(words, &[t.listen])?;
            out(Did::Listened(sure));
            return Ok(false);
        }
        self.slots.spoke(Sym::Speak);
        self.put(words, &[t.speak])?;
        out(Did::Spoke(sure));
        if !going_on && self.line.is_some() {
            out(Did::Line);
        }
        if hush && going_on {
            // (the turn is over for the model too: it reads that it stopped, not that it said the rest)
            self.slots.spoke(Sym::TurnEnd);
            self.put(words, &[t.turn_eos, t.slot_eos])?;
            self.slots.cut_spoken();
            self.line = None;
            self.partial.clear();
            senses.fall_silent();
            out(Did::TurnOver { hushed: true });
            return Ok(true);
        }
        let scripted = self.line.is_some();
        let (mut spoken, mut over, mut long) = (Vec::new(), false, 0.0f32);
        (logits, _) = self.read(words)?;
        for _ in 1..SPOKEN_MOST {
            let id = match &mut self.line {
                // a line's next word, while this second has room for it
                Some(line) => match line.front().copied() {
                    None => t.turn_eos,
                    Some(_) if long >= 1.0 => t.slot_eos,
                    Some(id) => {
                        line.pop_front();
                        long += seconds(&self.tok.decode(&[id]));
                        id
                    }
                },
                None => match self.slots.spoken().only().and_then(|s| s.id(&t)) {
                    Some(id) => id,
                    None => pick(&logits, self.slots.spoken(), &t, &self.brief.drawn, &self.said, &mut self.brief.seed),
                },
            };
            let sym = Sym::of(&t, id).ok_or("the model wrote a mark that has no place in its speech")?;
            self.slots.spoke(sym);
            self.put(words, &[id])?;
            if sym == Sym::SlotEnd {
                break;
            }
            let state;
            (logits, state) = self.read(words)?;
            spoken.push((id, state));
            if sym == Sym::Word {
                self.said.push(id);
                let mut said = String::new();
                self.tok.decode_token_incremental(id, &mut self.partial, &mut said);
                if !said.is_empty() {
                    out(Did::Words(said));
                }
            }
            if sym == Sym::TurnEnd {
                over = true;
                break;
            }
        }
        if !self.slots.spoken_done() {
            // (its turn over, or its words at their most for a unit: the slot's end is the session's to write)
            self.put(words, &[t.slot_eos])?;
            self.slots.cut_spoken();
        }
        if self.said.len() > 4 * self.brief.drawn.repeat_last.max(256) {
            self.said.drain(..self.said.len() - self.brief.drawn.repeat_last.max(256));
        }
        if over {
            let mut said = String::new();
            Tokenizer::flush_incremental(&mut self.partial, &mut said);
            if !said.is_empty() {
                out(Did::Words(said));
            }
            self.line = None;
        }
        if !spoken.is_empty() {
            // (a line's last words may take longer than their second: what the model writes itself it paces itself)
            let most = if scripted && over { 2 * UNIT_CODES } else { UNIT_CODES };
            let sound = senses.speak(&spoken, over, most)?;
            if !sound.is_empty() {
                out(Did::Sound(sound));
            }
        }
        if over {
            out(Did::TurnOver { hushed: false });
        }
        Ok(true)
    }

    /// The unit's quiet slot, `budget` tokens of it.
    fn quiet(&mut self, words: &mut dyn Words, budget: usize, out: &mut dyn FnMut(Did)) -> Result<(), String> {
        let t = self.t.clone();
        self.slots.begin_quiet();
        let (mut logits, _) = self.read(words)?;
        for left in (0..budget).rev() {
            let allowed = self.slots.quiet();
            let id = match allowed.only().and_then(|s| s.id(&t)) {
                Some(id) => id,
                None if self.call.len() >= CALL_MOST && allowed.has(Sym::CallEnd) => t.call_end,
                None => likeliest(&logits, allowed, &t),
            };
            let sym = Sym::of(&t, id).ok_or("the model wrote a mark that has no place beside its speech")?;
            self.slots.quieted(sym);
            self.put(words, &[id])?;
            match sym {
                Sym::Call => self.call.clear(),
                Sym::Word => self.call.push(id),
                Sym::CallEnd => self.called(out),
                _ => {}
            }
            if self.slots.quiet_done() {
                return Ok(());
            }
            if left > 0 {
                (logits, _) = self.read(words)?;
            }
        }
        self.put(words, &[t.budget])?;
        self.slots.cut_quiet();
        Ok(())
    }

    /// The call just written: given to the application, or its fault told to the model.
    fn called(&mut self, out: &mut dyn FnMut(Did)) {
        self.made += 1;
        let id = format!("fc_call_{:06}", self.made);
        let written = self.tok.decode(&std::mem::take(&mut self.call));
        self.events.push(Event::Started { id: id.clone() });
        match wire::call(&written, &self.brief.tools) {
            Ok((name, arguments)) => {
                self.calls.push(id.clone());
                out(Did::Call { id, name, arguments });
            }
            Err(error) => {
                self.events.push(Event::Result { id: id.clone(), content: format!("The tool call could not be read, so it was not made: {error}") });
                out(Did::Unread { id, error });
            }
        }
    }

    /// The instructions written, for the model to read.
    fn instruct(&mut self, words: &dyn Words) -> Result<(), String> {
        for p in &self.system {
            match p {
                Piece::Tokens(ids) => self.waiting.extend(words.rows(ids)?),
                Piece::Rows(rows) => self.waiting.extend_from_slice(rows),
            }
        }
        Ok(())
    }

    /// Room for a unit with `events` tokens of events: a conversation that has none left reads its instructions and its
    /// last units again, a quarter of the context of them, and has forgotten what was before.
    fn make_room(&mut self, words: &mut dyn Words, events: usize) -> Result<(), String> {
        let width = words.width().max(1);
        let quarter = words.most() / 4;
        if events > quarter {
            return Err(format!("{events} tokens of events are more than the model's context of {} takes", words.most()));
        }
        // (units past that are never read again)
        let mut kept: usize = self.units.iter().map(|u| u.0).sum();
        while kept > quarter {
            kept -= self.units.pop_front().map_or(kept, |u| u.0);
        }
        if words.held() + self.waiting.len() / width + events + UNIT_ROOM <= words.most() {
            return Ok(());
        }
        words.forget();
        self.waiting.clear();
        self.instruct(words)?;
        for (_, unit) in &self.units {
            for p in unit {
                match p {
                    Piece::Tokens(ids) => self.waiting.extend(words.rows(ids)?),
                    Piece::Rows(rows) => self.waiting.extend_from_slice(rows),
                }
            }
        }
        Ok(())
    }

    fn put(&mut self, words: &dyn Words, ids: &[u32]) -> Result<(), String> {
        if ids.is_empty() {
            return Ok(());
        }
        self.waiting.extend(words.rows(ids)?);
        match self.unit.last_mut() {
            Some(Piece::Tokens(last)) => last.extend_from_slice(ids),
            _ => self.unit.push(Piece::Tokens(ids.to_vec())),
        }
        Ok(())
    }

    fn put_rows(&mut self, rows: Vec<f32>) {
        self.waiting.extend_from_slice(&rows);
        self.unit.push(Piece::Rows(rows));
    }

    /// What is written and not read, read: the logits and the state after it.
    fn read(&mut self, words: &mut dyn Words) -> Result<(Vec<f32>, Vec<f32>), String> {
        let read = words.read(&self.waiting)?;
        self.waiting.clear();
        Ok(read)
    }
}

impl Piece {
    fn rows(&self, width: usize) -> usize {
        match self {
            Piece::Tokens(ids) => ids.len(),
            Piece::Rows(rows) => rows.len() / width.max(1),
        }
    }
}

/// Roughly how long `text` takes to say, in seconds: 14 letters of an alphabet, 4 characters of Chinese or Japanese or
/// three digits a second, and a breath at a stop. The words of a line are given to the speech decoder at the pace it
/// speaks them: a second of sound a unit, so words far ahead of it are cut off with the turn.
fn seconds(text: &str) -> f32 {
    text.chars()
        .map(|c| match c {
            '0'..='9' => 0.3,
            '.' | '!' | '?' | ',' | ';' | ':' | '。' | '，' | '！' | '？' | '、' => 0.2,
            '\u{2e80}'..='\u{9fff}' | '\u{ac00}'..='\u{d7af}' | '\u{f900}'..='\u{faff}' => 0.25,
            _ => 1.0 / 14.0,
        })
        .sum()
}

#[cfg(test)]
mod tests;
