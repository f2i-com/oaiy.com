//! For the tests: how much memory a piece of code holds at its most, counted per thread.
//!
//! A counting allocator that only counts on a thread that asked to be counted, so tests that run
//! side by side do not add to each other's numbers. It counts the bytes live at once (what is
//! allocated less what is freed) and keeps the highest.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static LIVE: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
}

pub struct Counting;

fn note(delta: isize) {
    // A thread that is being torn down cannot be asked: it is not being counted.
    let _ = COUNTING.try_with(|counting| {
        if counting.get() {
            let _ = LIVE.try_with(|live| {
                let now = live.get() + delta;
                live.set(now);
                let _ = PEAK.try_with(|peak| {
                    if now > peak.get() {
                        peak.set(now);
                    }
                });
            });
        }
    });
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            note(layout.size() as isize);
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            note(layout.size() as isize);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        note(-(layout.size() as isize));
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new = unsafe { System.realloc(ptr, layout, new_size) };
        if !new.is_null() {
            note(new_size as isize - layout.size() as isize);
        }
        new
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// This thread's own CPU time (user + kernel), excluding time spent preempted by other threads.
#[cfg(unix)]
fn thread_cpu_time() -> Option<std::time::Duration> {
    // SAFETY: `libc::timespec` is a plain C struct where all-zero bits are valid.
    let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
    // SAFETY: `ts` is valid writable storage and `CLOCK_THREAD_CPUTIME_ID` is a standard POSIX clock id.
    if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) } != 0 {
        return None;
    }
    if ts.tv_sec < 0 || ts.tv_nsec < 0 {
        return None;
    }
    Some(std::time::Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32))
}

/// This thread's own CPU time (user + kernel), excluding time spent preempted by other threads.
#[cfg(windows)]
fn thread_cpu_time() -> Option<std::time::Duration> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: `GetCurrentThread()` returns a valid pseudo-handle and all four `FILETIME` pointers are valid writable storage.
    let ok = unsafe { GetThreadTimes(GetCurrentThread(), &mut created, &mut exited, &mut kernel, &mut user) };
    if ok == 0 {
        return None;
    }
    let ticks = |ft: FILETIME| ((ft.dwHighDateTime as u64) << 32) | (ft.dwLowDateTime as u64);
    let total_100ns = ticks(kernel).saturating_add(ticks(user));
    Some(std::time::Duration::new(total_100ns / 10_000_000, ((total_100ns % 10_000_000) * 100) as u32))
}

#[cfg(not(any(unix, windows)))]
fn thread_cpu_time() -> Option<std::time::Duration> {
    None
}

/// Run `work` on this thread and say, with its result, the most memory it held at once (in bytes), how
/// long it took on the wall clock, and how much CPU time this thread itself spent.
pub fn measured_cpu<T>(work: impl FnOnce() -> T) -> (T, usize, std::time::Duration, Option<std::time::Duration>) {
    LIVE.with(|l| l.set(0));
    PEAK.with(|p| p.set(0));
    COUNTING.with(|c| c.set(true));
    let cpu_start = thread_cpu_time();
    let started = std::time::Instant::now();
    let result = work();
    let elapsed = started.elapsed();
    let cpu_elapsed = cpu_start.zip(thread_cpu_time()).map(|(a, b)| b.saturating_sub(a));
    COUNTING.with(|c| c.set(false));
    let peak = PEAK.with(|p| p.get()).max(0) as usize;
    (result, peak, elapsed, cpu_elapsed)
}

/// Run `work` on this thread and say, with its result, the most memory it held at once (in bytes) and how
/// long it took.
pub fn measured<T>(work: impl FnOnce() -> T) -> (T, usize, std::time::Duration) {
    let (result, peak, elapsed, _) = measured_cpu(work);
    (result, peak, elapsed)
}

#[test]
fn thread_cpu_time_ignores_sleeping_and_counts_work() {
    let ((), _, wall, cpu) = measured_cpu(|| std::thread::sleep(std::time::Duration::from_millis(120)));
    let cpu = cpu.expect("platform exposes per-thread CPU time");
    assert!(wall >= std::time::Duration::from_millis(100), "wall={wall:?}");
    assert!(cpu < std::time::Duration::from_millis(60), "sleep should not burn thread CPU: cpu={cpu:?}, wall={wall:?}");

    let (sum, _, _, cpu_work) = measured_cpu(|| {
        let start = std::time::Instant::now();
        let mut acc: u64 = 1;
        // Spin past at least a couple of OS scheduler ticks (15.6 ms on Windows) even on fast CPUs.
        while start.elapsed() < std::time::Duration::from_millis(50) {
            for i in 0..50_000u64 {
                acc = std::hint::black_box(acc.wrapping_add(i.wrapping_mul(31)));
            }
        }
        acc
    });
    assert!(sum != 0);
    let cpu_work = cpu_work.expect("platform exposes per-thread CPU time");
    assert!(!cpu_work.is_zero(), "CPU work should advance thread CPU clock");
}

#[test]
fn what_is_held_at_once_is_counted_and_what_was_freed_is_not() {
    let ((), peak, _) = measured(|| {
        let big = vec![1u8; 8 << 20];
        assert_eq!(big.len(), 8 << 20);
        drop(big);
        let small = vec![1u8; 1 << 20];
        assert_eq!(small.len(), 1 << 20);
    });
    assert!((8 << 20..9 << 20).contains(&peak), "the 8 MiB held once is the peak, not 9 MiB added up: {peak}");
    let ((), none, _) = measured(|| {});
    assert!(none < 1 << 16, "{none}");
}
