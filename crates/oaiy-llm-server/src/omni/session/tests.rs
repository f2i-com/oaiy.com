use super::super::tokens::tiny;
use super::*;

/// A language model that writes what it is told to: `plan` holds the tokens it wants next, in order, each time it is
/// asked with nothing better to say it listens and does nothing. Its rows hold their token's id, so what it read can be
/// told.
struct Plan {
    t: Tokens,
    plan: VecDeque<u32>,
    read: Vec<u32>,
    most: usize,
    forgot: usize,
    asked: usize,
    marked: usize,
}

const WIDTH: usize = 2;
const HEARD: u32 = 100_000;

impl Plan {
    fn new(t: &Tokens, plan: &[u32]) -> Plan {
        Plan { t: t.clone(), plan: plan.iter().copied().collect(), read: Vec::new(), most: 100_000, forgot: 0, asked: 0, marked: 0 }
    }

    fn units(&self) -> Vec<Vec<u32>> {
        let from = self.read.iter().position(|&i| i == self.t.unit).unwrap_or(self.read.len());
        self.read[from..].split_inclusive(|&i| i == self.t.unit_end).map(|u| u.to_vec()).collect()
    }
}

impl Words for Plan {
    fn rows(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        Ok(tokens.iter().flat_map(|&t| [t as f32, 0.0]).collect())
    }
    fn width(&self) -> usize {
        WIDTH
    }
    fn read(&mut self, rows: &[f32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        assert!(!rows.is_empty(), "the model asked with nothing to read");
        self.asked += 1;
        self.read.extend(rows.chunks(WIDTH).map(|r| r[0] as u32));
        let last = *self.read.last().unwrap();
        let mut logits = vec![0.0f32; self.t.audio_bos as usize + 1];
        // (what a slot opens with is asked about whatever the plan is; within one the plan's next token)
        logits[self.t.listen as usize] = 5.0;
        logits[self.t.no_action as usize] = 5.0;
        logits[self.t.quiet_eos as usize] = 4.0;
        if last == self.t.spoken || last == self.t.quiet {
            let speech = [self.t.speak, self.t.listen];
            if self.plan.front().is_some_and(|p| speech.contains(p) == (last == self.t.spoken)) {
                logits[self.plan.pop_front().unwrap() as usize] = 50.0;
            }
        } else if let Some(p) = self.plan.pop_front() {
            logits[p as usize] = 50.0;
        }
        Ok((logits, vec![last as f32; 3]))
    }
    fn held(&self) -> usize {
        self.read.len()
    }
    fn most(&self) -> usize {
        self.most
    }
    fn forget(&mut self) {
        self.read.clear();
        self.forgot += 1;
    }
    fn mark(&mut self) {
        self.marked = self.read.len();
    }
    fn back(&mut self) -> Result<(), String> {
        self.read.truncate(self.marked);
        Ok(())
    }
}

#[derive(Default)]
struct Sense {
    spoken: Vec<(Vec<u32>, bool, usize)>,
    hushed: usize,
}

impl Senses for Sense {
    fn sample(&mut self) -> Result<Vec<f32>, String> {
        Ok(vec![HEARD as f32 + 1.0, 0.0])
    }
    fn hear(&mut self, pcm: &[f32]) -> Result<Vec<f32>, String> {
        assert_eq!(pcm.len(), UNIT_SAMPLES);
        Ok([HEARD as f32, 0.0].repeat(10))
    }
    fn clip(&mut self, pcm: &[f32]) -> Result<Vec<f32>, String> {
        Ok([HEARD as f32 + 2.0, 0.0].repeat(pcm.len() / 1600))
    }
    fn speak(&mut self, words: &[(u32, Vec<f32>)], end: bool, most: usize) -> Result<Vec<f32>, String> {
        // each word comes with the state after that very word
        assert!(words.iter().all(|(id, state)| state[0] == *id as f32));
        self.spoken.push((words.iter().map(|w| w.0).collect(), end, most));
        Ok(vec![0.1; 10])
    }
    fn fall_silent(&mut self) {
        self.hushed += 1;
    }
}

fn brief(tools: &str) -> Brief {
    let tools = wire::declared(Json::parse(tools.as_bytes()).unwrap().as_array().unwrap()).unwrap();
    Brief { task: "Be kind.".into(), tools, drawn: Drawn::default(), speak_over: 0.3, seed: 1 }
}

fn second() -> Unit {
    Unit { pcm: vec![0.0; UNIT_SAMPLES], ..Unit::default() }
}

fn run(s: &mut Session, m: &mut Plan, e: &mut Sense, u: Unit) -> Vec<Did> {
    let mut did = Vec::new();
    s.unit(m, e, u, &mut |d| did.push(d)).unwrap();
    did
}

fn ids(tok: &Tokenizer, s: &str) -> Vec<u32> {
    text(tok, s).unwrap()
}

fn words(did: &[Did]) -> String {
    did.iter().filter_map(|d| if let Did::Words(w) = d { Some(w.as_str()) } else { None }).collect()
}

#[test]
fn a_second_of_listening_is_read_in_two_goes_and_written_as_the_model_was_taught() {
    let (tok, t) = tiny();
    let (mut m, mut e) = (Plan::new(&t, &[]), Sense::default());
    let mut s = Session::open(&tok, brief("[]"), &mut m, &mut e).unwrap();
    // the instructions: the system turn, the voice's sample in it, the task after it
    let system = m.read.clone();
    assert_eq!((system[0], *system.last().unwrap()), (t.im_start, t.im_end));
    let at = system.iter().position(|&i| i == t.audio_start).unwrap();
    assert_eq!(system[at + 1..at + 3], [HEARD + 1, t.audio_end]);
    assert_eq!(tok.decode(&system[1..at]), format!("system\n{}", wire::DUPLEX));
    assert_eq!(tok.decode(&system[at + 3..system.len() - 1]), "Be kind.");

    let asked = m.asked;
    let did = run(&mut s, &mut m, &mut e, second());
    assert!(matches!(did[..], [Did::Listened(p)] if p < 0.3), "{did:?}");
    assert_eq!(m.asked - asked, 2);
    run(&mut s, &mut m, &mut e, second());
    let mut unit = vec![t.unit, t.heard];
    unit.extend([HEARD; 10]);
    unit.extend([t.heard_end, t.spoken, t.listen, t.spoken_end, t.quiet, t.no_action, t.quiet_end, t.unit_end]);
    assert_eq!(m.units()[0], unit);
    assert!(e.spoken.is_empty());
}

#[test]
fn a_turn_is_spoken_over_units_with_its_words_and_their_states() {
    let (tok, t) = tiny();
    let mut plan = vec![t.speak];
    plan.extend(ids(&tok, "Hi "));
    plan.extend([t.slot_eos, t.no_action]);
    // (the second unit: no choice of speaking, more words, the turn's end)
    let mut m = Plan::new(&t, &plan);
    let mut e = Sense::default();
    let mut s = Session::open(&tok, brief("[]"), &mut m, &mut e).unwrap();
    m.plan = plan.into();
    let did = run(&mut s, &mut m, &mut e, second());
    assert!(matches!(did[0], Did::Spoke(p) if p > 0.9));
    assert_eq!(words(&did), "Hi ");
    assert!(matches!(did.last(), Some(Did::Sound(_))));
    assert_eq!(e.spoken[0], (ids(&tok, "Hi "), false, UNIT_CODES));

    m.plan = ids(&tok, "you").into_iter().chain([t.turn_eos]).collect();
    let did = run(&mut s, &mut m, &mut e, second());
    assert_eq!(words(&did), "you");
    assert_eq!(did.last(), Some(&Did::TurnOver { hushed: false }));
    // the turn's end goes to the voice with its state too
    let mut last = ids(&tok, "you");
    last.push(t.turn_eos);
    assert_eq!(e.spoken[1], (last, true, UNIT_CODES));
    let did = run(&mut s, &mut m, &mut e, second());
    assert!(matches!(did[..], [Did::Listened(_)]));
    let second_unit = &m.units()[1];
    let at = second_unit.iter().position(|&i| i == t.spoken).unwrap();
    assert_eq!(second_unit[at..at + 2], [t.spoken, t.speak]);
    assert!(second_unit.windows(3).any(|w| w == [t.turn_eos, t.slot_eos, t.spoken_end]));
}

#[test]
fn speech_with_no_end_is_cut_at_a_units_most() {
    let (tok, t) = tiny();
    let mut m = Plan::new(&t, &[]);
    let mut e = Sense::default();
    let mut s = Session::open(&tok, brief("[]"), &mut m, &mut e).unwrap();
    m.plan = std::iter::once(t.speak).chain(std::iter::repeat_n(65, 100)).collect();
    run(&mut s, &mut m, &mut e, second());
    assert_eq!(e.spoken[0].0.len(), SPOKEN_MOST - 1);
    m.plan.clear();
    m.plan.extend([t.turn_eos]);
    run(&mut s, &mut m, &mut e, second());
    assert!(m.units()[0].windows(2).any(|w| w == [t.slot_eos, t.spoken_end]));
}

const TOOL: &str = r#"[{"type":"function","function":{"name":"book","description":"Book","parameters":{"type":"object","properties":{"people":{"type":"integer"}}}}}]"#;

#[test]
fn a_call_is_written_over_units_given_out_and_answered() {
    let (tok, t) = tiny();
    let mut m = Plan::new(&t, &[]);
    let mut e = Sense::default();
    let mut s = Session::open(&tok, brief(TOOL), &mut m, &mut e).unwrap();
    m.plan = std::iter::once(t.call).chain(ids(&tok, "<function name=\"book\"><param name=\"people\">4</param></function>")).chain([t.call_end]).collect();
    let mut did = Vec::new();
    let mut units = 0;
    while did.is_empty() {
        did = run(&mut s, &mut m, &mut e, second()).into_iter().filter(|d| !matches!(d, Did::Listened(_))).collect();
        units += 1;
        assert!(units < 5);
    }
    assert_eq!(units, 2, "a call longer than a unit's budget goes on in the next");
    let Did::Call { id, name, arguments } = &did[0] else { panic!("{did:?}") };
    assert_eq!((name.as_str(), arguments.to_json().as_str()), ("book", "{\"people\":4}"));
    assert!(m.units()[0].contains(&t.budget));
    // the next unit says the call is under way; its result comes when there is one, once, and no other call's
    let result = Unit { results: vec![(id.clone(), "done".into()), (id.clone(), "again".into()), ("nobody".into(), "x".into())], ..second() };
    run(&mut s, &mut m, &mut e, second());
    run(&mut s, &mut m, &mut e, result);
    run(&mut s, &mut m, &mut e, second());
    let units = m.units();
    assert!(units[2].contains(&t.started) && !units[2].contains(&t.response));
    assert_eq!(units[3].iter().filter(|&&i| i == t.response).count(), 1);
    assert!(tok.decode(&units[3].iter().copied().filter(|&i| t.is_word(i)).collect::<Vec<_>>()).ends_with("done"));
    assert!(!units[4].contains(&t.event));
}

#[test]
fn a_call_that_cannot_be_read_is_told_to_the_model_and_not_made() {
    let (tok, t) = tiny();
    let mut m = Plan::new(&t, &[]);
    let mut e = Sense::default();
    let mut s = Session::open(&tok, brief(TOOL), &mut m, &mut e).unwrap();
    m.plan = std::iter::once(t.call).chain(ids(&tok, "book it")).chain([t.call_end]).collect();
    let did = run(&mut s, &mut m, &mut e, second());
    assert!(matches!(&did[1], Did::Unread { .. }), "{did:?}");
    run(&mut s, &mut m, &mut e, second());
    run(&mut s, &mut m, &mut e, second());
    assert!(m.units()[1].contains(&t.response));
}

#[test]
fn a_line_is_said_in_its_own_words_at_the_pace_of_speech() {
    let (tok, t) = tiny();
    let mut m = Plan::new(&t, &[]);
    let mut e = Sense::default();
    let mut s = Session::open(&tok, brief("[]"), &mut m, &mut e).unwrap();
    let line = "Hello, this is the bakery. How may I help?";
    let mut said = String::new();
    let mut units = 0;
    let mut u = Unit { say: vec![line.into(), " ".into(), "Bye.".into()], ..second() };
    loop {
        let did = run(&mut s, &mut m, &mut e, std::mem::replace(&mut u, second()));
        assert!(matches!(did[0], Did::Spoke(_)));
        said += &words(&did);
        units += 1;
        if did.contains(&Did::TurnOver { hushed: false }) {
            break;
        }
    }
    assert_eq!(said, line);
    assert!((3..=5).contains(&units), "{units} units for three seconds of speech");
    assert_eq!(e.spoken.iter().filter(|s| s.1).count(), 1);
    // the next line is a turn of its own, and then it listens again
    let did = run(&mut s, &mut m, &mut e, second());
    assert_eq!(words(&did), "Bye.");
    assert!(matches!(run(&mut s, &mut m, &mut e, second())[..], [Did::Listened(_)]));
}

#[test]
fn hushing_ends_the_turn_and_drops_the_lines() {
    let (tok, t) = tiny();
    let mut m = Plan::new(&t, &[]);
    let mut e = Sense::default();
    let mut s = Session::open(&tok, brief("[]"), &mut m, &mut e).unwrap();
    run(&mut s, &mut m, &mut e, Unit { say: vec!["A rather long line that takes more than one second to say.".into(), "Another.".into()], ..second() });
    let did = run(&mut s, &mut m, &mut e, Unit { hush: true, ..second() });
    assert_eq!(did.last(), Some(&Did::TurnOver { hushed: true }));
    assert!(!did.contains(&Did::Line), "{did:?}");
    assert_eq!((e.hushed, e.spoken.len()), (1, 1));
    assert!(matches!(run(&mut s, &mut m, &mut e, second())[..], [Did::Listened(_)]));
    // with nothing being said it only listens
    let did = run(&mut s, &mut m, &mut e, Unit { hush: true, ..second() });
    assert!(matches!(did[..], [Did::Listened(_)]));
}

#[test]
fn a_line_given_with_a_hush_is_said_after_it() {
    let (tok, t) = tiny();
    let mut m = Plan::new(&t, &[]);
    let mut e = Sense::default();
    let mut s = Session::open(&tok, brief("[]"), &mut m, &mut e).unwrap();
    let did = run(&mut s, &mut m, &mut e, Unit { say: vec!["A rather long line that takes more than one second to say.".into(), "Another.".into()], ..second() });
    assert_eq!(did.iter().filter(|d| **d == Did::Line).count(), 1);
    let did = run(&mut s, &mut m, &mut e, Unit { hush: true, say: vec!["One moment.".into()], ..second() });
    assert_eq!(did.last(), Some(&Did::TurnOver { hushed: true }));
    let did = run(&mut s, &mut m, &mut e, second());
    assert_eq!((&did[1], words(&did).as_str()), (&Did::Line, "One moment."));
    // (with nothing being said there is nothing to stop, and it is said at once)
    let did = run(&mut s, &mut m, &mut e, Unit { hush: true, say: vec!["Hello.".into()], ..second() });
    assert_eq!((&did[1], words(&did).as_str(), did.last()), (&Did::Line, "Hello.", Some(&Did::TurnOver { hushed: false })));
}

#[test]
fn a_conversation_past_its_context_goes_on_with_its_last_units() {
    let (tok, t) = tiny();
    let mut m = Plan::new(&t, &[]);
    let mut e = Sense::default();
    m.most = 8000;
    let mut s = Session::open(&tok, brief("[]"), &mut m, &mut e).unwrap();
    let system = m.read.clone();
    let mut most = 0;
    for _ in 0..600 {
        run(&mut s, &mut m, &mut e, second());
        most = most.max(m.read.len());
    }
    assert!(m.forgot > 1 && most <= 8000, "{} times, {most} at most", m.forgot);
    assert_eq!(m.read[..system.len()], system[..]);
    assert!(m.units().iter().rev().skip(1).all(|u| u[0] == t.unit && u[u.len() - 1] == t.unit_end));
    assert!(s.units.iter().map(|u| u.0).sum::<usize>() <= 2000 + 40);
    // instructions with no room for a conversation after them are refused, not begun
    m.most = system.len() + 100;
    assert!(Session::open(&tok, brief("[]"), &mut m, &mut e).err().unwrap().contains("instructions"));
}

#[test]
fn a_seconds_words_are_a_second_of_speech() {
    assert!((0.9..1.6).contains(&seconds("How may I help?")));
    assert!((0.9..1.3).contains(&seconds("你好吗啊")));
    assert!(seconds("0412 555 010") > 2.5);
}

/// What was said is written down by the model that heard it, in the time there is, and the conversation goes on as though
/// it had not been.
#[test]
fn what_was_said_is_written_down_beside_the_conversation() {
    let (tok, t) = tiny();
    let hello = ids(&tok, "Yes, one pm.");
    let talk = |between: &mut dyn FnMut(&mut Session, &mut Plan, &mut Sense)| {
        let (mut m, mut e) = (Plan::new(&t, &[]), Sense::default());
        let mut s = Session::open(&tok, brief("[]"), &mut m, &mut e).unwrap();
        run(&mut s, &mut m, &mut e, second());
        between(&mut s, &mut m, &mut e);
        run(&mut s, &mut m, &mut e, second());
        m.read
    };
    let alone = talk(&mut |_, _, _| {});
    let beside = talk(&mut |s, m, e| {
        let held = m.held();
        m.plan = hello.iter().copied().chain([t.im_end]).collect();
        let mut writing = Writing::of(vec![0.0; 2 * UNIT_SAMPLES]);
        // (a second comes after its third word: the rest once that is dealt with)
        let mut left = 3;
        let mut wanted = || {
            left -= 1;
            left == 0
        };
        assert_eq!(s.write(m, e, &mut writing, &mut wanted).unwrap(), None);
        assert_eq!((writing.written.as_slice(), m.held()), (&hello[..3], held));
        assert_eq!(s.write(m, e, &mut writing, &mut || false).unwrap().as_deref(), Some("Yes, one pm."));
        assert_eq!(m.held(), held);
        // nothing to hear, a model that never stops, and no room: none of them is a transcript, and nothing is left behind
        assert_eq!(s.write(m, e, &mut Writing::of(vec![0.0; 100]), &mut || false).unwrap().as_deref(), Some(""));
        m.plan = std::iter::repeat_n(hello[0], 100).collect();
        assert!(s.write(m, e, &mut Writing::of(vec![0.0; UNIT_SAMPLES]), &mut || false).unwrap_err().contains("no end"));
        m.plan.clear();
        let most = std::mem::replace(&mut m.most, held + 20);
        assert!(s.write(m, e, &mut Writing::of(vec![0.0; UNIT_SAMPLES]), &mut || false).unwrap_err().contains("no room"));
        m.most = most;
        assert_eq!(m.held(), held);
    });
    assert_eq!(alone, beside);
}
