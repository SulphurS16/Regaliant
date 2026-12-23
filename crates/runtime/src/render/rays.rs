//! The rays the card casts into the level for the processor (where the feet stand: `GpuCollisionManager`), read only once the card has answered.
//!
//! A frame's rays are cast by its narrow step ("Collision Narrowphase", 0xa2e610), which leaves the hits and how many there are in the frame's one of two slots, then
//! writes a label (the frame's scene block +0x1a0). The next frame's render job reads the slot (0xa2f910) and asks for nothing: only the card waits for that label, and
//! on the console it is done by then. Here it may be late. The counts and hits are those of two frames before then, and a hit names what it met by its places in that
//! frame's lists, while the lists are this one's: hardly to be seen in the same level, and past the lists' ends when another one was just loaded (world 3-2, runs
//! 20261223-135811 and -140120; the first renderer met it there on 2026-10-12). So the reader waits for the label. The other places that read the card's answers without
//! asking take a finished frame's or a number alone (WAITS.md 3.2).

use std::sync::atomic::{AtomicU64, Ordering::*};
use std::time::{Duration, Instant};

/// What the narrow step does first (its processor's part), and its call; the reader, and its.
const NARROW: (u32, u32) = (0xa2e6f0, 0xa2e693);
const READER: (u32, u32) = (0xa2f910, 0xa17e75);

/// By slot: the label of the frame whose rays it has (0: none).
static LABELS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Slots read, those that had to be waited for, how long in all and at most (us), given up.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Longer than any card takes from one frame's end to the next one's rays: then the frame goes on without them.
const PATIENCE: Duration = Duration::from_millis(250);

/// The manager's slot that is filled (`next`) or read now: its number, its address, how many rays it has.
///
/// # Safety
/// `job` is what the engine gives the two functions.
unsafe fn slot(job: u64, next: bool) -> Option<(usize, u64, usize)> {
    // SAFETY: the engine's own way to it (0xa1d4c0, 0xa1d690).
    unsafe {
        let read = |a: u64| (a as *const u64).read();
        let manager = read(read(job + 0x18) + 0xc8);
        if manager == 0 {
            return None;
        }
        let frame = ((manager + 0x260) as *const u32).read();
        if !next && frame <= 1 {
            return None;
        }
        let k = if next { frame & 1 } else { !frame & 1 } as usize;
        let at = manager + 0x80 + 0xf0 * k as u64;
        let rays = read(at + 8).wrapping_sub(read(at)) / 16;
        (1..=64).contains(&rays).then_some((k, at, rays as usize))
    }
}

fn game(at: u32, a: u64, job: u64) {
    // SAFETY: the engine's function at its place in the module, with what it was to be called with.
    let f: extern "sysv64" fn(u64, u64) = unsafe { std::mem::transmute(crate::own::base() + at as u64) };
    f(a, job)
}

extern "sysv64" fn narrow(a: u64, job: u64) {
    // SAFETY: as the engine calls it.
    if let Some((k, ..)) = unsafe { slot(job, true) } {
        // SAFETY: the job's pointer to its frame's scene block.
        let block = unsafe { ((job + 0x118) as *const u64).read() };
        LABELS[k].store(if block == 0 { 0 } else { block + 0x1a0 }, Release);
    }
    game(NARROW.0, a, job)
}

extern "sysv64" fn reader(a: u64, job: u64) {
    // SAFETY: as the engine calls it.
    if let Some((k, at, rays)) = unsafe { slot(job, false) } {
        COUNTS[0].fetch_add(1, Relaxed);
        let label = LABELS[k].swap(0, AcqRel);
        // SAFETY: a word of the frame's block, which stays until that frame has ended on the card.
        let there = || label != 0 && unsafe { (label as *const u32).read_volatile() } == 1;
        if !there() {
            let t = Instant::now();
            let mut n = 0u32;
            while !there() && label != 0 && t.elapsed() < PATIENCE {
                n += 1;
                match n {
                    0..200 => std::hint::spin_loop(),
                    200..2000 => std::thread::yield_now(),
                    _ => std::thread::sleep(Duration::from_millis(1)),
                }
            }
            let us = t.elapsed().as_micros() as u64;
            COUNTS[1].fetch_add(1, Relaxed);
            COUNTS[2].fetch_add(us, Relaxed);
            COUNTS[3].fetch_max(us, Relaxed);
            if !there() {
                // (Nothing was hit then: what the counts say is another frame's.)
                if COUNTS[4].fetch_add(1, Relaxed).is_power_of_two() {
                    crate::warn!("render: rays: the card's answer to {rays} of them didn't come ({}): taken as none", if label == 0 { "their step wasn't seen" } else { "waited for" });
                }
                // SAFETY: the slot's own counts, one for each ray (the reader's own way to them: 0x909940).
                unsafe {
                    let counts = (((at + 0xc8) as *const u64).read() & 0xFFFF_FFFF_FFFF) as *mut u32;
                    if crate::mem::readable(counts as u64, 4 * rays as u64) {
                        (0..rays).for_each(|i| counts.add(i).write_volatile(0));
                    }
                }
            }
        }
        std::sync::atomic::fence(Acquire);
    }
    game(READER.0, a, job)
}

/// The calls answered here. `DS_RENDER_RAYS=0`: none, to compare.
pub fn calls() -> Vec<crate::own::Call> {
    if !super::on() || std::env::var("DS_RENDER_RAYS").is_ok_and(|v| v.trim() == "0") {
        return Vec::new();
    }
    let call = |(of, at): (u32, u32), name, ours: extern "sysv64" fn(u64, u64)| crate::own::Call { at, of, name, ours: ours as usize };
    vec![call(NARROW, "the card's rays, cast", narrow), call(READER, "the card's rays, read", reader)]
}

pub fn status() -> String {
    let n = |k: usize| COUNTS[k].load(Relaxed);
    if n(0) == 0 {
        return String::new();
    }
    format!("    render: rays: read {} times, waited for {} times ({:.0} us each, {} at most), {} times without the card's answer\n", n(0), n(1), n(2) as f64 / n(1).max(1) as f64, n(3), n(4))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A made-up manager with rays in both slots, in frame `frame`.
    #[test]
    fn the_slot_that_is_filled_and_the_one_that_is_read() {
        let mut manager = [0u64; 0x270 / 8];
        let mut job = [0u64; 0x130 / 8];
        let mut view = [0u64; 0xd0 / 8];
        let at = manager.as_ptr() as u64;
        (view[0xc8 / 8], job[0x18 / 8]) = (at, view.as_ptr() as u64);
        for k in 0..2 {
            // (Three rays in the first, five in the second.)
            (manager[(0x80 + 0xf0 * k) / 8], manager[(0x88 + 0xf0 * k) / 8]) = (0x1000, 0x1000 + 16 * (3 + 2 * k as u64));
        }
        let job = job.as_ptr() as u64;
        let mut set = |frame: u64| manager[0x260 / 8] = frame;
        set(1);
        // SAFETY: made up as the engine's are.
        unsafe {
            assert_eq!(slot(job, true).map(|s| (s.0, s.1 - at, s.2)), Some((1, 0x170, 5)));
            assert_eq!(slot(job, false), None, "nothing was cast before the first frame");
        }
        set(6);
        // SAFETY: as above.
        unsafe {
            assert_eq!(slot(job, true).map(|s| (s.0, s.1 - at, s.2)), Some((0, 0x80, 3)));
            assert_eq!(slot(job, false).map(|s| (s.0, s.1 - at, s.2)), Some((1, 0x170, 5)));
        }
    }
}
