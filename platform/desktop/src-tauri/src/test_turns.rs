//! For tests that would get in each other's way.
//!
//! One that writes to the disk and waits for it, some thousand times, holds up every program on a computer whose disk is
//! slow to answer. One that asks a real engine has about a second for each answer. Side by side on GitHub's Windows
//! machines (30 ms for each write, on 31 December 2026) the second kind failed for the first: they take turns.

use std::sync::{Mutex, MutexGuard, PoisonError};

/// Where nothing listens, and nothing comes to: a port that was free a moment ago is handed to the next test that asks for
/// one, and this one is never handed out.
pub(crate) const NOBODY: &str = "127.0.0.1:1";

static TURN: Mutex<()> = Mutex::new(());

/// This test's turn, for as long as it is held. (One that failed in its turn has not spoilt it for the next.)
pub(crate) fn turn() -> MutexGuard<'static, ()> {
    TURN.lock().unwrap_or_else(PoisonError::into_inner)
}
