//! Whose turn it is. This computer's own models answer one call at a time (they share its memory), and a provider's few at
//! once; when more wait, the run that was served longest ago goes next, so that one busy app cannot keep another waiting. The
//! calls of one run go in the order they came. A model can also be taken by something that stands in no lane, such as a phone
//! call, and nobody knows for how long: the one that found that out keeps its place at the head and steps aside ([`Aside`]).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use tokio::sync::oneshot;

/// What one that waits is told.
pub(super) enum Word {
    Turn(Turn),
    /// The model it waits for is taken by something else than the calls here, and there is another it can go to.
    Taken,
}

/// Who takes a place.
#[derive(Clone)]
pub(super) struct Seeker {
    pub run: String,
    /// When it came, by the queue's own count.
    pub came: u64,
    /// Whose model it is for: a computer's lane is that of every program there.
    pub of: String,
    /// Whether there is another model it can go to.
    pub other: bool,
}

/// A call that waits, and what it is told its turn with.
struct Waiting {
    who: Seeker,
    /// It had its turn, and stepped aside: it goes before all others.
    back: bool,
    go: oneshot::Sender<Word>,
}

#[derive(Default)]
struct Lane {
    busy: usize,
    at_once: usize,
    /// Whose model is taken by something else, for as long as the one that found out is [`Aside`].
    taken: Option<String>,
    waiting: Vec<Waiting>,
    /// When each run was last served, by this lane's own count of turns.
    served: HashMap<String, u64>,
    turns: u64,
}

impl Lane {
    fn serve(&mut self, run: &str) {
        self.turns += 1;
        self.served.insert(run.to_string(), self.turns);
    }
    fn is_taken(&self, who: &Seeker) -> bool {
        self.taken.as_ref() == Some(&who.of)
    }
    /// The next to go: of those waiting whose model is not taken, the first of the run that was served longest ago.
    fn next(&mut self) -> Option<oneshot::Sender<Word>> {
        // (whoever stopped waiting is passed over here: each would hand its turn back, one inside the other)
        self.waiting.retain(|w| !w.go.is_closed());
        let order = |w: &Waiting| (!w.back, self.served.get(&w.who.run).copied().unwrap_or(0), w.who.came);
        let at = (0..self.waiting.len()).filter(|&i| self.waiting[i].back || !self.is_taken(&self.waiting[i].who)).min_by_key(|&i| order(&self.waiting[i]))?;
        let next = self.waiting.remove(at);
        if !next.back {
            self.serve(&next.who.run);
        }
        Some(next.go)
    }
}

#[derive(Clone, Default)]
pub(super) struct Lanes(Arc<Mutex<HashMap<String, Lane>>>);

/// A turn in a lane: the next begins when it is dropped.
pub(super) struct Turn {
    lanes: Lanes,
    lane: String,
}

/// A place in a lane, from the moment it is taken: a turn, or the wait for one. Dropped, it is given up.
pub(super) enum Place {
    Has(Turn),
    Waits(oneshot::Receiver<Word>),
    /// None: [`Word::Taken`].
    Taken,
}

impl Place {
    /// Its turn, once it has come, or that it is to go elsewhere.
    pub async fn word(self) -> Option<Word> {
        match self {
            Place::Has(turn) => Some(Word::Turn(turn)),
            Place::Waits(word) => word.await.ok(),
            Place::Taken => Some(Word::Taken),
        }
    }
}

impl Lanes {
    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, Lane>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Take a place in `lane`, which takes `at_once` calls.
    pub fn stand(&self, lane: &str, at_once: usize, who: Seeker) -> Place {
        let mut lanes = self.lock();
        let own = lanes.entry(lane.to_string()).or_default();
        own.at_once = at_once;
        match own.is_taken(&who) {
            true if who.other => return Place::Taken,
            // (nobody who may go waits while there is a turn to be had: `hand_out`)
            false if own.busy < at_once => {
                own.busy += 1;
                own.serve(&who.run);
                return Place::Has(Turn { lanes: self.clone(), lane: lane.to_string() });
            }
            _ => {}
        }
        let (go, waits) = oneshot::channel();
        own.waiting.push(Waiting { who, back: false, go });
        Place::Waits(waits)
    }

    /// Give the turns of `lane` that are free to those who wait, with the one that is `given_back` now.
    fn hand_out(&self, lane: &str, given_back: bool) {
        let mut next = Vec::new();
        {
            let mut lanes = self.lock();
            let Some(own) = lanes.get_mut(lane) else { return };
            own.busy = own.busy.saturating_sub(given_back.into());
            while own.busy < own.at_once {
                let Some(go) = own.next() else { break };
                own.busy += 1;
                next.push(go);
            }
            if own.busy == 0 && own.waiting.is_empty() && own.taken.is_none() {
                lanes.remove(lane);
            }
        }
        // Handed on outside the lock. Whoever stopped waiting gives it back by dropping it, which asks for the next.
        for go in next {
            let _ = go.send(Word::Turn(Turn { lanes: self.clone(), lane: lane.to_string() }));
        }
    }
}

impl Turn {
    /// Give the turn up for as long as something else has the model it was for, `of`'s. Those who wait for that model and can
    /// go to another are told so now, those who wait for another program's on the same computer go on, and the others keep
    /// their places behind this one.
    pub fn step_aside(self, of: &str) -> Aside {
        let aside = Aside { lanes: self.lanes.clone(), lane: self.lane.clone() };
        let told: Vec<Waiting> = {
            let mut lanes = self.lanes.lock();
            let own = lanes.entry(self.lane.clone()).or_default();
            own.taken = Some(of.to_string());
            let (told, stay) = std::mem::take(&mut own.waiting).into_iter().partition(|w| w.who.other && w.who.of == of);
            own.waiting = stay;
            told
        };
        for one in told {
            let _ = one.go.send(Word::Taken);
        }
        aside
    }
}

/// The place of one that stepped aside. Dropped, its model is for the next to ask.
pub(super) struct Aside {
    lanes: Lanes,
    lane: String,
}

impl Aside {
    /// Its turn again, as soon as whoever has it now is done.
    pub async fn back(self) -> Option<Turn> {
        let (go, waits) = oneshot::channel();
        if let Some(own) = self.lanes.lock().get_mut(&self.lane) {
            let who = Seeker { run: String::new(), came: 0, of: String::new(), other: false };
            own.waiting.push(Waiting { who, back: true, go });
        }
        self.lanes.hand_out(&self.lane, false);
        match waits.await {
            Ok(Word::Turn(turn)) => Some(turn),
            _ => None,
        }
    }
}

impl Drop for Aside {
    fn drop(&mut self) {
        if let Some(own) = self.lanes.lock().get_mut(&self.lane) {
            own.taken = None;
        }
        self.lanes.hand_out(&self.lane, false);
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        self.lanes.hand_out(&self.lane, true);
    }
}
