//! What the game's threads run when: every job of the engine's workers, its beginning, its end, and where it gives way to others and waits. For a look at what a frame waits for:
//! the control command `jobtrace <ms> <name>` notes so many milliseconds and writes jobtrace-<name>.txt to the run's folder (local-data/scripts/newr/jobs.py reads it). Off, a hook costs one look at a flag.
//!
//! A line: microseconds, thread, what happened (R a job is taken up, its record and function; E it is over; S this thread goes from one fiber to another, and what that one was called by; M a
//! step of the frame: 1 begun, 2 through on the main thread, 3 handed to the render thread, 4 over there, 5 shown), two numbers, the game's return addresses.

use std::cell::UnsafeCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::time::{Duration, Instant};

static ON: AtomicBool = AtomicBool::new(false);
static AT: AtomicUsize = AtomicUsize::new(0);
const ROOM: usize = 1 << 19;
const DEEP: usize = 10;

#[derive(Clone, Copy)]
struct Event {
    t: u64,
    thread: u32,
    kind: u8,
    a: u64,
    b: u64,
    callers: [u64; DEEP],
}
struct Notes(Box<[UnsafeCell<Event>]>);
// SAFETY: each entry is written by the one thread that got its number, and read once nothing is noted any more.
unsafe impl Sync for Notes {}
static NOTES: OnceLock<Notes> = OnceLock::new();

#[inline]
pub fn on() -> bool {
    ON.load(Relaxed)
}

#[cold]
fn note(kind: u8, a: u64, b: u64, callers: [u64; DEEP]) {
    let Some(n) = NOTES.get() else { return };
    let i = AT.fetch_add(1, Relaxed);
    if let Some(e) = n.0.get(i) {
        // SAFETY: see `Notes`.
        unsafe { *e.get() = Event { t: core::arch::x86_64::_rdtsc(), thread: windows_sys::Win32::System::Threading::GetCurrentThreadId(), kind, a, b, callers } };
    }
}

/// What the job at `job` calls, from the program's beginning; `u64::MAX`: it gave way before, and goes on.
pub fn called(job: u64) -> u64 {
    // SAFETY: the engine's own record of a job it is about to run.
    let r = |a: u64| unsafe { std::ptr::read_volatile(a as *const u64) };
    if r(job + 0x158) != 0 {
        return u64::MAX;
    }
    let (this, f) = if r(job + 8) | r(job + 0x10) != 0 { (r(job + 8).wrapping_add(r(job + 0x18)), r(job + 0x10)) } else { (r(job + 0x48).wrapping_add(r(job + 0x58)), r(job + 0x50)) };
    // (An odd one is a place in the object's table of functions.)
    let f = if f & 1 != 0 && this != 0 { r(r(this).wrapping_add(f - 1)) } else { f }.wrapping_sub(crate::own::base());
    // (Mostly a step in between that calls what its object names: `mov rax,rdi; mov rdi,rsi; jmp [rax+18h]`.)
    if f == PASS { r(this + 0x18).wrapping_sub(crate::own::base()) } else { f }
}
const PASS: u64 = 0xa19200;

/// A worker takes up the job at `job` (eboot+0x83b570).
#[inline]
pub fn run(job: u64) {
    if on() {
        note(b'R', job, called(job), [0; DEEP]);
    }
    if WHOSE.load(Relaxed) {
        whose(called(job));
    }
}

/// Whether the jobs are told apart by the stack they run on (for `sample`), and which function each stack's job calls: the stack's end, the function.
pub static WHOSE: AtomicBool = AtomicBool::new(false);
static STACKS: [[std::sync::atomic::AtomicU64; 2]; 2048] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 2048];
/// For the main and the render thread, which are no jobs.
pub const MAIN: u64 = 1;
pub const RENDER: u64 = 2;

#[cold]
pub fn whose(f: u64) {
    let top = crate::hle::libs::fiber::stack_hi();
    if f == u64::MAX || top == 0 {
        return;
    }
    let from = (top >> 8) as usize;
    for k in 0..64 {
        let s = &STACKS[(from + k * 7) % STACKS.len()];
        let t = s[0].load(Acquire);
        if t == top || t == 0 && s[0].compare_exchange(0, top, AcqRel, Acquire).is_ok() {
            // (The main and the render thread keep their name.)
            if !matches!(s[1].load(Relaxed), MAIN | RENDER) || f < 3 {
                s[1].store(f, Relaxed);
            }
            return;
        }
    }
}
/// What runs on the stack that ends at `top`.
pub fn on_stack(top: u64) -> Option<u64> {
    let from = (top >> 8) as usize;
    (0..64).map(|k| &STACKS[(from + k * 7) % STACKS.len()]).find(|s| s[0].load(Acquire) == top).map(|s| s[1].load(Relaxed))
}

/// eboot+0x83c488: a job is over (r14: its record).
pub extern "sysv64" fn end(regs: *const u64, _: u32) {
    if on() {
        // SAFETY: the registers the hook hands over.
        note(b'E', unsafe { *regs.add(14) }, 0, [0; DEEP]);
    }
}

/// This thread goes from fiber `from` to fiber `to`.
#[inline]
pub fn switch(from: u64, to: u64) {
    if on() {
        note(b'S', from, to, callers());
    }
}

/// A step of the frame.
#[inline]
pub fn step(which: u64, frame: u64) {
    if on() {
        note(b'M', which, frame, [0; DEEP]);
    }
}

/// The game's return addresses on the stack this call of ours came from, the newest first.
pub fn callers() -> [u64; DEEP] {
    let mut out = [0; DEEP];
    let base = crate::own::base();
    let words = crate::hle::libs::fiber::own_stack_words(1024);
    // (The program's code: its first 0x1e80000 bytes.)
    let mut l = words.into_iter().filter(|&a| a > base + 8 && a < base + 0x1e8_0000).filter(|&a| {
        // SAFETY: the game's code, mapped as long as it runs.
        let b = unsafe { std::slice::from_raw_parts((a - 7) as *const u8, 7) };
        b[2] == 0xE8 || (b[1] == 0xFF && b[2] == 0x15) || (b[5] == 0xFF && b[6] & 0x38 == 0x10) || (b[4] == 0xFF && b[5] & 0xF8 == 0x50)
    });
    out.iter_mut().for_each(|o| *o = l.next().map_or(0, |a| a - base));
    out
}

/// Notes `ms` milliseconds and writes them to the run's folder as `name`.
pub fn begin(ms: u64, name: &str) {
    if on() {
        return;
    }
    NOTES.get_or_init(|| Notes((0..ROOM).map(|_| UnsafeCell::new(Event { t: 0, thread: 0, kind: 0, a: 0, b: 0, callers: [0; DEEP] })).collect()));
    let name = name.to_string();
    let _ = std::thread::Builder::new().name("job-trace".into()).spawn(move || {
        // SAFETY: every x86-64 processor has it.
        let ticks = || unsafe { core::arch::x86_64::_rdtsc() };
        AT.store(0, SeqCst);
        let (from, t0) = (ticks(), Instant::now());
        ON.store(true, SeqCst);
        std::thread::sleep(Duration::from_millis(ms));
        ON.store(false, SeqCst);
        let per = (ticks() - from) as f64 / t0.elapsed().as_secs_f64() / 1e6;
        std::thread::sleep(Duration::from_millis(20));
        let n = AT.load(SeqCst);
        let mut s = String::new();
        for e in NOTES.get().unwrap().0.iter().take(n) {
            // SAFETY: nothing is noted any more (above).
            let e = unsafe { *e.get() };
            use std::fmt::Write;
            let _ = write!(s, "{:.2} {} {} {:x} {:x}", e.t.saturating_sub(from) as f64 / per, e.thread, e.kind as char, e.a, e.b);
            e.callers.iter().take_while(|&&c| c != 0).for_each(|c| drop(write!(s, " {c:x}")));
            s.push('\n');
        }
        if let Some(d) = crate::run_dir() {
            let _ = std::fs::write(d.join(format!("jobtrace-{name}.txt")), s);
            crate::info!("jobtrace {name}: {n} notes of {ms} ms{}", if n > ROOM { ", the last of them lost" } else { "" });
        }
    });
}
