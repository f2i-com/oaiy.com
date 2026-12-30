//! Which tokens may come next in a live conversation, and what each one changes: the state machine of MiniCPM-o 5.5's
//! duplex protocol with tools (its publisher's `fc_protocol.py`, the "revised" padding rule), for the two slots the
//! model writes in each unit of a second: the spoken one, whose words become sound, and the quiet one beside it, where it
//! calls tools. Everything around the slots is written by the session itself and needs no state here.
//!
//! The model's choice at each step is taken among these tokens only. Left free, one odd token (a listen in the middle of a
//! sentence, words outside a call) puts a conversation out of step for good, as every later unit is read after it.

use super::tokens::Tokens;

/// What a token is to the protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Sym {
    /// Ordinary text: any of the vocabulary's words.
    Word,
    Listen,
    Speak,
    /// This unit's speech ends here; the turn goes on in the next.
    SlotEnd,
    /// The turn is over: it has said what it had to say.
    TurnEnd,
    /// Nothing more to write in this unit while the sound catches up with the words.
    Pad,
    NoAction,
    Think,
    ThinkEnd,
    Call,
    CallEnd,
    QuietEnd,
}

const MARKS: [Sym; 11] = [Sym::Listen, Sym::Speak, Sym::SlotEnd, Sym::TurnEnd, Sym::Pad, Sym::NoAction, Sym::Think, Sym::ThinkEnd, Sym::Call, Sym::CallEnd, Sym::QuietEnd];

impl Sym {
    /// `id` as the protocol sees it; None for a mark the model never writes in a slot.
    pub fn of(t: &Tokens, id: u32) -> Option<Sym> {
        if t.is_word(id) {
            return Some(Sym::Word);
        }
        MARKS.into_iter().find(|s| s.id(t) == Some(id))
    }

    /// Its token; none for a word, which is any of many.
    pub fn id(self, t: &Tokens) -> Option<u32> {
        Some(match self {
            Sym::Word => return None,
            Sym::Listen => t.listen,
            Sym::Speak => t.speak,
            Sym::SlotEnd => t.slot_eos,
            Sym::TurnEnd => t.turn_eos,
            Sym::Pad => t.pad,
            Sym::NoAction => t.no_action,
            Sym::Think => t.think,
            Sym::ThinkEnd => t.think_end,
            Sym::Call => t.call,
            Sym::CallEnd => t.call_end,
            Sym::QuietEnd => t.quiet_eos,
        })
    }
}

/// The symbols a step may choose from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Allowed(u16);

impl Allowed {
    fn of(syms: &[Sym]) -> Allowed {
        Allowed(syms.iter().fold(0, |m, &s| m | 1 << s as u16))
    }

    pub fn has(self, s: Sym) -> bool {
        self.0 >> s as u16 & 1 == 1
    }

    /// Without `s`.
    fn less(self, s: Sym) -> Allowed {
        Allowed(self.0 & !(1 << s as u16))
    }

    pub fn words(self) -> bool {
        self.has(Sym::Word)
    }

    /// The marks among them, by token.
    pub fn marks(self, t: &Tokens) -> impl Iterator<Item = u32> + '_ {
        MARKS.into_iter().filter(move |&s| self.has(s)).filter_map(move |s| s.id(t))
    }

    /// The one symbol there is, where there is one and it is a mark: nothing for the model to choose.
    pub fn only(self) -> Option<Sym> {
        if self.0.count_ones() != 1 || self.words() {
            return None;
        }
        MARKS.into_iter().find(|&s| self.has(s))
    }
}

/// What the quiet slot is in the middle of, which may go on over several units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Open {
    Thought,
    Call,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Spoken {
    First,
    /// Speaking, with no word written in this unit yet.
    NoWord,
    Words,
    AfterTurn,
    AfterPad,
    Done,
}

/// A conversation's place in the protocol, over its units.
#[derive(Clone, Debug)]
pub struct Slots {
    /// Whether a thought may be opened in the quiet slot. The model is told not to think there, as its budget is what
    /// a call is written in.
    thinks: bool,
    turn: bool,
    turn_at_start: bool,
    spoken: Spoken,
    open: Option<Open>,
    /// Text written in what is open: a call may not be closed with nothing in it.
    written: usize,
    /// The unit before ran out of budget just as a call closed: it owes the slot's end.
    owes: bool,
    quiet_first: bool,
    quiet_done: bool,
}

impl Slots {
    pub fn new(thinks: bool) -> Slots {
        Slots { thinks, turn: false, turn_at_start: false, spoken: Spoken::Done, open: None, written: 0, owes: false, quiet_first: true, quiet_done: true }
    }

    /// Whether a spoken turn is open: the next unit goes on speaking.
    pub fn turn_open(&self) -> bool {
        self.turn
    }

    /// What the quiet slot is in the middle of.
    pub fn open(&self) -> Option<Open> {
        self.open
    }

    pub fn begin_spoken(&mut self) {
        self.spoken = Spoken::First;
        self.turn_at_start = self.turn;
    }

    pub fn spoken_done(&self) -> bool {
        self.spoken == Spoken::Done
    }

    pub fn spoken(&self) -> Allowed {
        match self.spoken {
            Spoken::First if self.turn => Allowed::of(&[Sym::Speak]),
            Spoken::First => Allowed::of(&[Sym::Listen, Sym::Speak]),
            // (a turn opened in this unit has to say something in it, or end)
            Spoken::NoWord if self.turn_at_start => Allowed::of(&[Sym::Word, Sym::TurnEnd, Sym::Pad]),
            Spoken::NoWord => Allowed::of(&[Sym::Word, Sym::TurnEnd]),
            Spoken::Words => Allowed::of(&[Sym::Word, Sym::TurnEnd, Sym::SlotEnd]),
            Spoken::AfterTurn | Spoken::AfterPad => Allowed::of(&[Sym::SlotEnd]),
            Spoken::Done => Allowed(0),
        }
    }

    /// `s`, one of [`Self::spoken`], written.
    pub fn spoke(&mut self, s: Sym) {
        debug_assert!(self.spoken().has(s), "{s:?} at {self:?}");
        match s {
            Sym::Listen | Sym::SlotEnd => self.spoken = Spoken::Done,
            Sym::Speak => {
                self.turn = true;
                self.spoken = Spoken::NoWord;
            }
            Sym::Word => self.spoken = Spoken::Words,
            Sym::TurnEnd => {
                self.turn = false;
                self.spoken = Spoken::AfterTurn;
            }
            Sym::Pad => self.spoken = Spoken::AfterPad,
            _ => {}
        }
    }

    /// The spoken slot closed by the session: its words are at their most for a unit.
    pub fn cut_spoken(&mut self) {
        self.spoken = Spoken::Done;
    }

    pub fn begin_quiet(&mut self) {
        self.quiet_first = true;
        self.quiet_done = false;
    }

    pub fn quiet_done(&self) -> bool {
        self.quiet_done
    }

    pub fn quiet(&self) -> Allowed {
        let allowed = match self.open {
            Some(Open::Call) if self.written == 0 => Allowed::of(&[Sym::Word]),
            Some(Open::Call) => Allowed::of(&[Sym::Word, Sym::CallEnd]),
            Some(Open::Thought) => Allowed::of(&[Sym::Word, Sym::ThinkEnd]),
            None if self.quiet_first && !self.owes => Allowed::of(&[Sym::NoAction, Sym::Think, Sym::Call]),
            None => Allowed::of(&[Sym::QuietEnd, Sym::Think, Sym::Call]),
        };
        if self.thinks {
            allowed
        } else {
            allowed.less(Sym::Think)
        }
    }

    /// `s`, one of [`Self::quiet`], written.
    pub fn quieted(&mut self, s: Sym) {
        debug_assert!(self.quiet().has(s), "{s:?} at {self:?}");
        self.quiet_first = false;
        match s {
            Sym::NoAction | Sym::QuietEnd => {
                (self.open, self.written, self.owes) = (None, 0, false);
                self.quiet_done = true;
            }
            Sym::Think | Sym::Call => {
                self.open = Some(if s == Sym::Call { Open::Call } else { Open::Thought });
                (self.written, self.owes) = (0, false);
            }
            Sym::ThinkEnd | Sym::CallEnd => (self.open, self.written, self.owes) = (None, 0, false),
            Sym::Word => self.written += 1,
            _ => {}
        }
    }

    /// The quiet slot closed by the session, its budget spent: what is open goes on in the next unit.
    pub fn cut_quiet(&mut self) {
        self.owes = self.open.is_none();
        if self.open.is_none() {
            self.written = 0;
        }
        self.quiet_done = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn syms(a: Allowed) -> Vec<Sym> {
        std::iter::once(Sym::Word).chain(MARKS).filter(|&s| a.has(s)).collect()
    }

    #[test]
    fn a_turn_is_opened_goes_on_over_units_and_is_ended_once() {
        let mut s = Slots::new(false);
        s.begin_spoken();
        assert_eq!(syms(s.spoken()), [Sym::Listen, Sym::Speak]);
        s.spoke(Sym::Speak);
        // a turn's first unit may not be padding
        assert_eq!(syms(s.spoken()), [Sym::Word, Sym::TurnEnd]);
        s.spoke(Sym::Word);
        assert_eq!(syms(s.spoken()), [Sym::Word, Sym::SlotEnd, Sym::TurnEnd]);
        s.spoke(Sym::SlotEnd);
        assert!(s.spoken_done() && s.turn_open());
        // the next unit has no choice but to go on
        s.begin_spoken();
        assert_eq!(s.spoken().only(), Some(Sym::Speak));
        s.spoke(Sym::Speak);
        assert_eq!(syms(s.spoken()), [Sym::Word, Sym::TurnEnd, Sym::Pad]);
        s.spoke(Sym::Pad);
        assert_eq!(s.spoken().only(), Some(Sym::SlotEnd));
        s.spoke(Sym::SlotEnd);
        s.begin_spoken();
        s.spoke(Sym::Speak);
        s.spoke(Sym::TurnEnd);
        assert_eq!(s.spoken().only(), Some(Sym::SlotEnd));
        s.spoke(Sym::SlotEnd);
        assert!(!s.turn_open());
        s.begin_spoken();
        assert!(s.spoken().has(Sym::Listen));
        s.spoke(Sym::Listen);
        assert!(s.spoken_done());
    }

    #[test]
    fn a_call_is_written_over_several_units_and_never_left_empty() {
        let mut s = Slots::new(false);
        s.begin_quiet();
        assert_eq!(syms(s.quiet()), [Sym::NoAction, Sym::Call], "no thought is opened where it is told not to");
        s.quieted(Sym::Call);
        assert_eq!(syms(s.quiet()), [Sym::Word]);
        s.quieted(Sym::Word);
        assert_eq!(syms(s.quiet()), [Sym::Word, Sym::CallEnd]);
        s.cut_quiet();
        assert!(s.quiet_done());
        assert_eq!(s.open(), Some(Open::Call));
        s.begin_quiet();
        assert_eq!(syms(s.quiet()), [Sym::Word, Sym::CallEnd]);
        s.quieted(Sym::CallEnd);
        assert_eq!(syms(s.quiet()), [Sym::Call, Sym::QuietEnd]);
        // cut off right after a call: the next unit owes the slot's end, and may open another call
        s.cut_quiet();
        s.begin_quiet();
        assert_eq!(syms(s.quiet()), [Sym::Call, Sym::QuietEnd]);
        s.quieted(Sym::QuietEnd);
        assert!(s.quiet_done());
        s.begin_quiet();
        assert_eq!(syms(s.quiet()), [Sym::NoAction, Sym::Call]);
    }

    #[test]
    fn thoughts_are_allowed_only_where_asked_for() {
        let mut s = Slots::new(true);
        s.begin_quiet();
        assert!(s.quiet().has(Sym::Think));
        s.quieted(Sym::Think);
        assert_eq!(syms(s.quiet()), [Sym::Word, Sym::ThinkEnd]);
    }

    #[test]
    fn each_mark_is_its_own_token() {
        let (_, t) = super::super::tokens::tiny();
        for s in MARKS {
            assert_eq!(Sym::of(&t, s.id(&t).unwrap()), Some(s));
        }
        assert_eq!(Sym::of(&t, 65), Some(Sym::Word));
        assert_eq!(Sym::of(&t, t.unit), None);
        assert_eq!(Allowed::of(&[Sym::Listen, Sym::Speak]).marks(&t).collect::<Vec<_>>(), [t.listen, t.speak]);
    }
}
