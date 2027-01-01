//! Threads that stay awake for the length of a model's step on the CPU.
//!
//! A step is a hundred or so matrices one after another, most of them a fraction of a millisecond shared among the
//! cores. A thread that sleeps between two of them takes longer to wake than its share takes to do: a 1B Llama said 5
//! words a second on 32 threads of rayon's pool and 21 on 4. These look for the next piece of work without sleeping, and
//! go to sleep once nothing has come for a while ([`AWAKE`]), so that between replies they cost nothing.
//!
//! How many of them: as many as make a step soonest, found by trying ([`Pace`]). On a computer with nothing else to do
//! that is every core; on one busy with something else a step waits for whichever thread was put aside, and fewer are
//! faster (8 threads' steps took 42 ms where 16's took 140).
//!
//! Only inside [`together`]; outside it [`chunks`] shares its work in rayon's pool.

use rayon::prelude::*;
use std::cell::{Cell, UnsafeCell};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// How long a thread looks for more before it sleeps: past what lies between two matrices, and between two steps.
const AWAKE: Duration = Duration::from_micros(500);

/// A value on a cache line of its own (two on the CPUs that fetch them in pairs): every thread reads these at once.
#[repr(align(128))]
struct Line<T>(T);

#[derive(Clone, Copy)]
struct Job {
    work: &'static (dyn Fn(usize) + Sync),
    pieces: usize,
    /// Pieces taken at a time.
    batch: usize,
}

/// Steps of each size in a trial, and from one trial to the next.
const TRIES: usize = 4;
const BETWEEN: usize = 256;

/// How many threads make a step soonest: each size is tried for a few steps, the best kept, and all of it done again
/// now and then, as what else the computer does changes.
struct Pace {
    /// Each size, and the soonest step of its last trial.
    sizes: Vec<(usize, Duration)>,
    steps: usize,
}

impl Pace {
    fn new(all: usize) -> Self {
        let mut sizes: Vec<(usize, Duration)> = [all, all * 3 / 4, all / 2, all / 4].iter().map(|&n| (n.max(1), Duration::MAX)).collect();
        sizes.dedup_by_key(|s| s.0);
        Self { sizes, steps: 0 }
    }

    /// The size on trial at this step, None once the trial is over.
    fn trial(&self) -> Option<usize> {
        Some(self.steps % BETWEEN / TRIES).filter(|i| *i < self.sizes.len())
    }

    fn members(&self) -> usize {
        match self.trial() {
            Some(i) => self.sizes[i].0,
            None => self.sizes.iter().min_by_key(|s| s.1).map_or(1, |s| s.0),
        }
    }

    fn took(&mut self, step: Duration) {
        if let Some(i) = self.trial() {
            let best = &mut self.sizes[i].1;
            *best = if self.steps % TRIES == 0 { step } else { step.min(*best) };
        }
        self.steps += 1;
    }
}

struct Crew {
    /// Held by the thread that leads, for its whole step: there is one job at a time.
    lead: Mutex<Pace>,
    /// Its threads, the leader counted, and how many of them this step is for.
    size: usize,
    members: AtomicUsize,
    /// The number of the job that is open, 0 while there is none.
    open: Line<AtomicUsize>,
    job: UnsafeCell<Option<Job>>,
    /// The next piece nobody has taken.
    next: Line<AtomicUsize>,
    /// Threads that may be at the job.
    inside: Line<AtomicUsize>,
    asleep: Mutex<usize>,
    sleepers: AtomicUsize,
    wake: Condvar,
    failed: AtomicBool,
}

// SAFETY: everything in it is `Sync` but `job`. The leader alone writes that, and only while `open` is 0 and nobody is
// `inside`; the others read it only between counting themselves `inside` and out again, having seen `open` at a job's
// number after they did. The leader closes a job (`open` to 0) before it waits for `inside` to come to 0, all of it
// sequentially consistent: a thread either is counted and waited for, or comes too late and sees the job closed.
unsafe impl Sync for Crew {}

thread_local! {
    /// This thread leads the crew.
    static LEADS: Cell<bool> = const { Cell::new(false) };
}

/// Threads worth having: a core's second one adds nothing to arithmetic that fills its vector units.
fn cores() -> usize {
    let n = rayon::current_num_threads();
    let two_a_core = std::fs::read_to_string("/sys/devices/system/cpu/smt/active").map_or(cfg!(all(windows, target_arch = "x86_64")), |s| s.trim() == "1");
    if two_a_core && n >= 4 { n / 2 } else { n }
}

fn crew() -> &'static Crew {
    static CREW: OnceLock<&'static Crew> = OnceLock::new();
    CREW.get_or_init(|| {
        let size = cores();
        let crew: &'static Crew = Box::leak(Box::new(Crew {
            lead: Mutex::new(Pace::new(size)),
            size,
            members: AtomicUsize::new(size),
            open: Line(AtomicUsize::new(0)),
            job: UnsafeCell::new(None),
            next: Line(AtomicUsize::new(0)),
            inside: Line(AtomicUsize::new(0)),
            asleep: Mutex::new(0),
            sleepers: AtomicUsize::new(0),
            wake: Condvar::new(),
            failed: AtomicBool::new(false),
        }));
        for i in 1..crew.size {
            // (one that cannot be made is one fewer: the leader does whatever nobody takes)
            let _ = std::thread::Builder::new().name(format!("oaiy-cpu-{i}")).spawn(move || crew.work(i));
        }
        crew
    })
}

impl Crew {
    /// The `me`-th thread's life (the leader is the 0th).
    fn work(&self, me: usize) {
        let mut last = 0;
        let mut since = Instant::now();
        loop {
            let n = self.open.0.load(SeqCst);
            if n == 0 || n == last {
                for _ in 0..32 {
                    std::hint::spin_loop();
                }
                if since.elapsed() > AWAKE {
                    self.sleep(last);
                    since = Instant::now();
                }
                continue;
            }
            last = n;
            if me >= self.members.load(SeqCst) {
                continue;
            }
            self.inside.0.fetch_add(1, SeqCst);
            if self.open.0.load(SeqCst) == n {
                // SAFETY: counted `inside` and the job still open after that: see `Crew`'s `Sync`.
                if let Some(job) = unsafe { *self.job.get() } {
                    if catch_unwind(AssertUnwindSafe(|| self.take(job))).is_err() {
                        self.failed.store(true, SeqCst);
                    }
                }
            }
            self.inside.0.fetch_sub(1, SeqCst);
            since = Instant::now();
        }
    }

    fn take(&self, job: Job) {
        loop {
            let from = self.next.0.fetch_add(job.batch, SeqCst);
            if from >= job.pieces {
                return;
            }
            (from..(from + job.batch).min(job.pieces)).for_each(job.work);
        }
    }

    fn sleep(&self, last: usize) {
        let mut asleep = self.asleep.lock().unwrap_or_else(|e| e.into_inner());
        *asleep += 1;
        self.sleepers.store(*asleep, SeqCst);
        // (counted first and then looked: a leader that opens a job either sees the count or is seen here)
        let n = self.open.0.load(SeqCst);
        if n == 0 || n == last {
            asleep = self.wake.wait(asleep).unwrap_or_else(|e| e.into_inner());
        }
        *asleep -= 1;
        self.sleepers.store(*asleep, SeqCst);
    }

    /// `work(0)` to `work(pieces - 1)`, on every thread; all of it is done when this returns. The leader's alone to call.
    fn share(&self, pieces: usize, work: &(dyn Fn(usize) + Sync)) {
        /// Closes the job and waits for whoever is at it, also where the leader's own piece panics.
        struct Close<'a>(&'a Crew);
        impl Drop for Close<'_> {
            fn drop(&mut self) {
                self.0.open.0.store(0, SeqCst);
                let mut looks = 0u32;
                while self.0.inside.0.load(SeqCst) != 0 {
                    looks += 1;
                    // (a thread the system has put aside with a piece in its hands: let it have this core)
                    if looks % 4096 == 0 { std::thread::yield_now() } else { std::hint::spin_loop() }
                }
            }
        }
        // SAFETY: the reference outlives its use. It is given to threads counted `inside`, and this function does not
        // return, nor unwind, before the job is closed and that count is 0 (`Close`).
        let work: &'static (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(work) };
        let job = Job { work, pieces, batch: (pieces / (self.members.load(SeqCst) * 4)).max(1) };
        // SAFETY: this thread leads, no job is open, and nobody is `inside` who could read it: see `Crew`'s `Sync`.
        unsafe { *self.job.get() = Some(job) };
        self.next.0.store(0, SeqCst);
        static JOBS: AtomicUsize = AtomicUsize::new(1);
        let close = Close(self);
        self.open.0.store(JOBS.fetch_add(1, SeqCst).max(1), SeqCst);
        if self.sleepers.load(SeqCst) > 0 {
            drop(self.asleep.lock());
            self.wake.notify_all();
        }
        self.take(job);
        drop(close);
        if self.failed.swap(false, SeqCst) {
            panic!("a thread of the CPU backend panicked");
        }
    }
}

/// Run `f` with the crew awake for the work it shares out ([`chunks`]). `a_step`: `f` is one of many alike (a word of a
/// reply), which the crew finds its size by; anything else (a prompt) is for all of it. Where another thread leads
/// already (two models at once), `f` runs all the same, on rayon's pool.
pub fn together<R>(a_step: bool, f: impl FnOnce() -> R) -> R {
    if LEADS.get() {
        return f();
    }
    let crew = crew();
    let Ok(mut pace) = crew.lead.try_lock().or_else(|e| match e {
        std::sync::TryLockError::Poisoned(p) => Ok(p.into_inner()),
        std::sync::TryLockError::WouldBlock => Err(()),
    }) else {
        return f();
    };
    crew.members.store(if a_step { pace.members() } else { crew.size }, SeqCst);
    LEADS.set(true);
    let began = Instant::now();
    let done = catch_unwind(AssertUnwindSafe(f));
    LEADS.set(false);
    if a_step {
        pace.took(began.elapsed());
    }
    drop(pace);
    done.unwrap_or_else(|e| resume_unwind(e))
}

/// Threads a job is shared among here.
pub(crate) fn threads() -> usize {
    if LEADS.get() { crew().members.load(SeqCst) } else { rayon::current_num_threads() }
}

/// What is worth sharing out, in elements of an ordinary loop.
pub(crate) fn worth_it(elements: usize) -> bool {
    elements >= if LEADS.get() { 1 << 13 } else { 1 << 16 }
}

/// `f(i, chunk)` for each `size` elements of `out`, on every thread.
pub(crate) fn chunks(out: &mut [f32], size: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    if out.len() <= size {
        if !out.is_empty() {
            f(0, out);
        }
        return;
    }
    if !LEADS.get() {
        return out.par_chunks_mut(size).enumerate().for_each(|(i, c)| f(i, c));
    }
    // (each locked once, by whoever takes it: a way to hand out the pieces of one slice)
    let pieces: Vec<Mutex<&mut [f32]>> = out.chunks_mut(size).map(Mutex::new).collect();
    // (a piece that shares out work of its own does so in rayon's pool: the crew is at this one)
    LEADS.set(false);
    let done = catch_unwind(AssertUnwindSafe(|| crew().share(pieces.len(), &|i| f(i, &mut pieces[i].lock().unwrap_or_else(|e| e.into_inner())))));
    LEADS.set(true);
    done.unwrap_or_else(|e| resume_unwind(e))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill(n: usize, size: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n];
        chunks(&mut out, size, |i, c| c.iter_mut().enumerate().for_each(|(j, v)| *v += (i * size + j) as f32));
        out
    }

    /// Every element once, whatever the sizes, job after job, with and without the crew, and after it slept.
    #[test]
    fn every_piece_is_done_once_and_before_it_returns() {
        let want: Vec<f32> = (0..10_007).map(|i| i as f32).collect();
        assert_eq!(fill(10_007, 64), want);
        together(false, || {
            for round in 0..3000 {
                assert_eq!(fill(10_007, 1 + round % 900), want, "round {round}");
            }
            std::thread::sleep(AWAKE * 4);
            assert_eq!(fill(10_007, 64), want);
        });
    }

    #[test]
    fn two_leaders_and_a_piece_that_shares_out_its_own_work() {
        let want: Vec<f32> = (0..3000).map(|i| i as f32).collect();
        std::thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(|| (0..200).for_each(|_| assert_eq!(together(true, || fill(3000, 7)), want)));
            }
        });
        together(false, || {
            let mut out = vec![0.0f32; 64];
            chunks(&mut out, 1, |_, c| c[0] = fill(300, 7).iter().sum());
            assert!(out.iter().all(|&v| v == (0..300).sum::<i32>() as f32));
        });
    }

    /// It settles on the size whose steps were soonest, and looks again later, when another may be.
    #[test]
    fn the_size_is_the_one_that_was_fastest() {
        let mut pace = Pace::new(16);
        assert_eq!(pace.sizes.iter().map(|s| s.0).collect::<Vec<_>>(), [16, 12, 8, 4]);
        for fastest in [8usize, 16] {
            let mut kept = 0;
            for _ in 0..BETWEEN {
                let n = pace.members();
                kept += (n == fastest) as usize;
                pace.took(Duration::from_millis(40 + 5 * n.abs_diff(fastest) as u64));
            }
            assert_eq!(kept, BETWEEN - 3 * TRIES, "all but the trials of the other sizes");
        }
        assert_eq!(Pace::new(1).members(), 1);
        assert_eq!(Pace::new(2).sizes.iter().map(|s| s.0).collect::<Vec<_>>(), [2, 1]);
    }

    /// A panic in a piece reaches the caller, and the crew is as good as before.
    #[test]
    fn a_panic_reaches_the_caller_and_the_crew_goes_on() {
        for bad in [0usize, 63] {
            let failed = catch_unwind(|| together(false, || {
                let mut out = vec![0.0f32; 64];
                chunks(&mut out, 1, |i, _| assert_ne!(i, bad));
            }));
            assert!(failed.is_err());
            assert_eq!(together(true, || fill(100, 3)).len(), 100);
        }
    }
}
