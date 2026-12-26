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
/// Whose they are: the manager, which of its frames; in which frame of the game's they were cast.
static CAST: [[AtomicU64; 3]; 2] = [const { [const { AtomicU64::new(0) }; 3] }; 2];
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

/// The manager and the number of its frame.
///
/// # Safety
/// As `slot`, which found it.
unsafe fn of(job: u64) -> (u64, u64) {
    // SAFETY: the engine's own way to it.
    unsafe {
        let read = |a: u64| (a as *const u64).read();
        let manager = read(read(job + 0x18) + 0xc8);
        (manager, ((manager + 0x260) as *const u32).read() as u64)
    }
}
/// Slots that held the rays of an older frame.
static OLD: AtomicU64 = AtomicU64::new(0);

fn game(at: u32, a: u64, job: u64) {
    // SAFETY: the engine's function at its place in the module, with what it was to be called with.
    let f: extern "sysv64" fn(u64, u64) = unsafe { std::mem::transmute(crate::own::base() + at as u64) };
    f(a, job)
}

/// `DS_LATE_CARD=<of a hundred>:<milliseconds>` (tests): so many of the narrow steps go on that much later, as if the card had taken so long with what they waited for.
fn late() {
    static V: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    static N: AtomicU64 = AtomicU64::new(0);
    let v = *V.get_or_init(|| std::env::var("DS_LATE_CARD").ok().and_then(|v| v.split_once(':').and_then(|(a, b)| Some((a.trim().parse().ok()?, b.trim().parse().ok()?)))).unwrap_or((0, 0)));
    if v.0 != 0 && N.fetch_add(1, Relaxed).wrapping_mul(61) % 100 < v.0 {
        std::thread::sleep(Duration::from_millis(v.1));
    }
}

crate::own::own! {
    broad(also): 0xa2e160, fn(u64, u64), broad;
}
/// `DS_PAIRS_CHECK=1` (tests): whether the card's answer of the first half of this work ("Collision Broadphase": which of the scenes' boxes each ray meets, how many at +0x8000 of what the step has at
/// +0x28, the pairs behind it) is there when the second half is told so (the scene block's label at +0x180 is 1). In place of the number stands `NONE` from the moment the first half is recorded.
fn checked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_PAIRS_CHECK").is_ok_and(|v| v.trim() == "1"))
}
const NONE: u32 = 0xFFFF_FF77;
/// First halves; those whose label was 1 before the card was asked; second halves that found the answer; those that didn't, though the label said so.
static PAIRS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Where the number of pairs lies, and the label.
///
/// # Safety
/// As the engine calls the two steps.
unsafe fn pairs(step: u64, job: u64) -> Option<(*mut u32, *const u64)> {
    // SAFETY: the engine's own way to both (0xa2e6f0, 0xa2e610).
    unsafe {
        let at = ((step + 0x28) as *const u64).read() & 0xFFFF_FFFF_FFFF;
        let block = ((job + 0x118) as *const u64).read();
        (at != 0 && block != 0 && crate::mem::readable(at + 0x8000, 4)).then_some(((at + 0x8000) as *mut u32, (block + 0x180) as *const u64))
    }
}

extern "sysv64" fn broad(step: u64, job: u64) {
    if agc::build::NULL.load(Relaxed) {
        // (`rendernull`: the card answers nothing, and what stands there is of another frame. Its pairs name places in lists that may have changed: a run crashed on it, 2026-12-26.)
        // SAFETY: as the engine calls it.
        if let Some((n, _)) = unsafe { pairs(step, job) } {
            unsafe { n.write_volatile(0) };
        }
    }
    if checked() {
        // SAFETY: as the engine calls it; the last frame's second half is through with the number.
        if let Some((n, label)) = unsafe { pairs(step, job) } {
            unsafe {
                PAIRS[0].fetch_add(1, Relaxed);
                let was = label.read_volatile();
                if was != 0 && PAIRS[1].fetch_add(1, Relaxed) < 8 {
                    crate::warn!("render: rays: the label at {label:?} of the card's first half is {was:#x} before it is asked");
                }
                n.write_volatile(NONE);
            }
        }
    }
    if let Some(f) = own::broad() {
        f(step, job);
    }
}

extern "sysv64" fn narrow(a: u64, job: u64) {
    if agc::build::NULL.load(Relaxed) {
        // (Switched on since the first half: its work was never sent.)
        // SAFETY: as the engine calls it.
        if let Some((n, _)) = unsafe { pairs(a, job) } {
            unsafe { n.write_volatile(0) };
        }
    }
    if checked() {
        // SAFETY: as the engine calls it.
        if let Some((n, label)) = unsafe { pairs(a, job) } {
            let (found, said) = unsafe { (n.read_volatile(), label.read_volatile()) };
            if found == NONE {
                let k = PAIRS[3].fetch_add(1, Relaxed);
                let t = Instant::now();
                // SAFETY: as above.
                while unsafe { n.read_volatile() } == NONE && t.elapsed() < PATIENCE {
                    std::thread::sleep(Duration::from_micros(200));
                }
                if k < 20 || k.is_power_of_two() {
                    crate::warn!("render: rays: the label at {label:?} says {said:#x}, and the card's answer isn't there: it came {} us later ({:#x})", t.elapsed().as_micros(), unsafe { n.read_volatile() });
                }
            } else {
                PAIRS[2].fetch_add(1, Relaxed);
            }
        }
    }
    late();
    // SAFETY: as the engine calls it.
    if let Some((k, ..)) = unsafe { slot(job, true) } {
        // SAFETY: the job's pointer to its frame's scene block; the manager `slot` went by.
        let (block, whose) = unsafe { (((job + 0x118) as *const u64).read(), of(job)) };
        for (c, v) in CAST[k].iter().zip([whose.0, whose.1, crate::attacks::now()]) {
            c.store(v, Relaxed);
        }
        LABELS[k].store(if block == 0 { 0 } else { block + 0x1a0 }, Release);
    }
    game(NARROW.0, a, job)
}

extern "sysv64" fn reader(a: u64, job: u64) {
    // SAFETY: as the engine calls it.
    if let Some((k, at, rays)) = unsafe { slot(job, false) } {
        COUNTS[0].fetch_add(1, Relaxed);
        let mut label = LABELS[k].swap(0, AcqRel);
        // SAFETY: the manager `slot` went by.
        let whose = unsafe { of(job) };
        let [manager, frame, when] = CAST[k].each_ref().map(|c| c.load(Relaxed));
        let since = crate::attacks::now().wrapping_sub(when);
        // (**Rays of the frame before, or none**: as a place begins, what stands here is the last place's. Its frame has ended and its label's memory is another's, so nothing comes any more, and until
        // 2026-12-26 the first frames of a place waited for it in vain, a quarter of a second each. A hit names what it met by its places in lists that are gone, so nobody may have it either.)
        if label != 0 && ((manager, frame + 1) != whose || since > 2) {
            OLD.fetch_add(1, Relaxed);
            label = 0;
        }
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
                    crate::warn!("render: rays: the card's answer to {rays} of them didn't come ({}, cast {since} frames ago, frame {frame} of {manager:#x}, now {} of {:#x}): taken as none", if label == 0 { "not the frame before's" } else { "waited for" }, whose.1, whose.0);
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
    if std::env::var("DS_RENDER_RAYS").is_ok_and(|v| v.trim() == "0") {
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
    let mut s = format!("    render: rays: read {} times, waited for {} times ({:.0} us each, {} at most), {} times without the card's answer ({} of an older frame's)\n", n(0), n(1), n(2) as f64 / n(1).max(1) as f64, n(3), n(4), OLD.load(Relaxed));
    if checked() {
        let p = |k: usize| PAIRS[k].load(Relaxed);
        s += &format!("    render: rays: {} first halves, {} with their label set before; {} second halves with the card's answer, {} told of it too early\n", p(0), p(1), p(2), p(3));
    }
    s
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
