//! Whose turn it is. This computer's own models answer one call at a time (they share its memory), and a provider's few at
//! once; when more wait, the run that was served longest ago goes next, so that one busy app cannot keep another waiting. The
//! calls of one run go in the order they came.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use tokio::sync::oneshot;

/// A call that waits: its run, when it came (by the queue's own count), and what it is told its turn with.
struct Waiting {
    run: String,
    came: u64,
    go: oneshot::Sender<Turn>,
}

#[derive(Default)]
struct Lane {
    busy: usize,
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
    /// The next to go: of those waiting, the first of the run that was served longest ago.
    fn next(&mut self) -> Option<oneshot::Sender<Turn>> {
        // (whoever stopped waiting is passed over here: each would hand its turn back, one inside the other)
        self.waiting.retain(|w| !w.go.is_closed());
        let at = (0..self.waiting.len()).min_by_key(|&i| (self.served.get(&self.waiting[i].run).copied().unwrap_or(0), self.waiting[i].came))?;
        let next = self.waiting.remove(at);
        self.serve(&next.run);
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
    Waits(oneshot::Receiver<Turn>),
}

impl Place {
    /// Its turn, once it has come.
    pub async fn turn(self) -> Option<Turn> {
        match self {
            Place::Has(turn) => Some(turn),
            Place::Waits(turn) => turn.await.ok(),
        }
    }
}

impl Lanes {
    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, Lane>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Take a place in `lane`, which takes `at_once` calls, for one that came as the `came`th.
    pub fn stand(&self, lane: &str, at_once: usize, run: &str, came: u64) -> Place {
        let mut lanes = self.lock();
        let own = lanes.entry(lane.to_string()).or_default();
        if own.busy < at_once && own.waiting.is_empty() {
            own.busy += 1;
            own.serve(run);
            return Place::Has(Turn { lanes: self.clone(), lane: lane.to_string() });
        }
        let (go, waits) = oneshot::channel();
        own.waiting.push(Waiting { run: run.to_string(), came, go });
        Place::Waits(waits)
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        let next = {
            let mut lanes = self.lanes.lock();
            let Some(own) = lanes.get_mut(&self.lane) else { return };
            match own.next() {
                Some(go) => go,
                None => {
                    own.busy = own.busy.saturating_sub(1);
                    if own.busy == 0 {
                        lanes.remove(&self.lane);
                    }
                    return;
                }
            }
        };
        // Handed on outside the lock. Whoever stopped waiting gives it back by dropping it, which asks for the next.
        let _ = next.send(Turn { lanes: self.lanes.clone(), lane: self.lane.clone() });
    }
}
