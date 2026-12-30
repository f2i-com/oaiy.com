//! Whose turn it is. This computer's own models answer one call at a time (they share its memory), and a provider's few at
//! once; when more wait, the run that was served longest ago goes next, so that one busy app cannot keep another waiting.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use tokio::sync::oneshot;

#[derive(Default)]
struct Lane {
    busy: usize,
    waiting: VecDeque<(String, oneshot::Sender<Turn>)>,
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
        self.waiting.retain(|(_, go)| !go.is_closed());
        let at = (0..self.waiting.len()).min_by_key(|&i| self.served.get(&self.waiting[i].0).copied().unwrap_or(0))?;
        let (run, go) = self.waiting.remove(at)?;
        self.serve(&run);
        Some(go)
    }
}

#[derive(Clone, Default)]
pub(super) struct Lanes(Arc<Mutex<HashMap<String, Lane>>>);

/// A turn in a lane: the next begins when it is dropped.
pub(super) struct Turn {
    lanes: Lanes,
    lane: String,
}

impl Lanes {
    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, Lane>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Wait for a turn in `lane`, which takes `at_once` calls.
    pub async fn enter(&self, lane: &str, at_once: usize, run: &str) -> Turn {
        loop {
            let waits = {
                let mut lanes = self.lock();
                let own = lanes.entry(lane.to_string()).or_default();
                if own.busy < at_once && own.waiting.is_empty() {
                    own.busy += 1;
                    own.serve(run);
                    return Turn { lanes: self.clone(), lane: lane.to_string() };
                }
                let (go, waits) = oneshot::channel();
                own.waiting.push_back((run.to_string(), go));
                waits
            };
            // (the sender is never dropped unused, but a lane that lost it is asked again rather than waited for)
            if let Ok(turn) = waits.await {
                return turn;
            }
        }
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
