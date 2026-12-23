//! At which size the engine draws its particles: its own choice (`particleResolution`, `particleDistortionResolution`: high, low, or by their time), with the card's real times.
//!
//! By time (the engine's default) it notes the card's clock before and after the particles, and before the next frame's it compares: longer than their share of the
//! frame, and they are drawn at half the size (0xa92400; the bits 1 and 2 of the job's +0x144). Until 2026-12-23 those notes said when the work was *recorded*: on a PC with much to do the
//! engine went to and fro between the two, up to every other frame. Now the builder notes the card's own clock at the two stamps (`agc::build::Host::stamp`), and the rule is
//! carried out here: by the middle one of the last times, and with a while between two changes, for each of them shows.
//!
//! The engine waits here for the last frame's particles to be drawn, only to read those stamps. The last known times do as well: no wait.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};

/// The engine's function and its call.
const CHOICE: (u32, u32) = (0xa92400, 0xa0f960);
/// The display object: its rate is at +0x28.
const DISPLAY: u64 = 0x2f0a988;

/// Where the two stamps are written (0: not seen yet), the first one's time, the last nine times of the particles in microseconds, how many there were.
static AT: AtomicU64 = AtomicU64::new(0);
static BEGAN: AtomicU64 = AtomicU64::new(0);
static TIMES: [AtomicU32; 9] = [const { AtomicU32::new(0) }; 9];
static COUNT: AtomicU64 = AtomicU64::new(0);

/// Whether this stamp's time is wanted, and which it is.
pub fn stamp(addr: u64) -> Option<u32> {
    let at = AT.load(Relaxed);
    if at == 0 {
        return None;
    }
    match addr.wrapping_sub(at) {
        0 => Some(0),
        0x20 => Some(1),
        _ => None,
    }
}

/// The card got to it, by its own clock in nanoseconds.
pub fn stamped(which: u32, ns: u64) {
    if which == 0 {
        BEGAN.store(ns, Relaxed);
        return;
    }
    let began = BEGAN.swap(0, Relaxed);
    if began != 0 && ns >= began {
        let n = COUNT.fetch_add(1, Relaxed);
        TIMES[n as usize % TIMES.len()].store(((ns - began) / 1000).min(u32::MAX as u64) as u32, Relaxed);
    }
}

/// The middle one of the last times, in milliseconds; None: too few yet.
fn time() -> Option<f32> {
    if COUNT.load(Relaxed) < TIMES.len() as u64 {
        return None;
    }
    let mut l: [u32; 9] = std::array::from_fn(|k| TIMES[k].load(Relaxed));
    l.sort_unstable();
    Some(l[4] as f32 / 1e3)
}

/// One of the two choices: whether they are small now, and for how many frames in a row the times have said otherwise.
struct Choice {
    small: AtomicBool,
    other: AtomicU32,
    /// Frames since it changed.
    since: AtomicU32,
    changes: AtomicU64,
}

/// Frames the times have to say so before it changes, and how long it stays at least.
const SURE: u32 = 20;
const STAY: u32 = 180;

impl Choice {
    const fn new() -> Choice {
        Choice { small: AtomicBool::new(false), other: AtomicU32::new(0), since: AtomicU32::new(STAY), changes: AtomicU64::new(0) }
    }

    /// `mode`: the engine's variable; `full`: their time allows full size, `some`: they take more than small ones may before they are to be large again.
    fn small(&self, mode: i32, took: Option<f32>, allowed: f32, again: f32) -> bool {
        let was = self.small.load(Relaxed);
        let now = match (mode, took) {
            (0, _) => false,
            (1, _) => true,
            // (By time: none known yet, full size.)
            (_, None) => false,
            (_, Some(t)) => {
                let since = self.since.fetch_add(1, Relaxed).saturating_add(1);
                let want = t > if was { allowed * again } else { allowed };
                let n = if want == was { 0 } else { self.other.load(Relaxed) + 1 };
                self.other.store(n, Relaxed);
                if n >= SURE && since >= STAY { want } else { was }
            }
        };
        if now != was {
            self.small.store(now, Relaxed);
            self.other.store(0, Relaxed);
            self.since.store(0, Relaxed);
            self.changes.fetch_add(1, Relaxed);
        }
        now
    }
}

/// The particles, and what they bend of the picture behind them.
static CHOICES: [Choice; 2] = [Choice::new(), Choice::new()];

extern "sysv64" fn choose(_renderer: u64, job: u64, manager: u64, whole: u8) {
    // SAFETY: the engine's own objects, as its function reads them.
    unsafe {
        let word = |a: u64| (a as *const u64).read();
        let float = |a: u64| (a as *const f32).read();
        if word(manager + 0x15710) == 0 {
            return;
        }
        AT.store(word(manager + 0x15718), Relaxed);
        let (view, set) = (word(job + 0x20), word(job + 0x68));
        // Their share of a frame, in milliseconds, for the display's rate.
        let rate = float(word(crate::own::base() + DISPLAY) + 0x28);
        let share = 30.0 / rate * float(view + 0x240);
        let mode = |off: u64| ((set + off) as *const i32).read();
        let took = time().filter(|_| share > 0.0 && share.is_finite());
        let again = Some(float(set + 0x8d4)).filter(|f| (0.05..=1.0).contains(f)).unwrap_or(0.5);
        let small = [
            CHOICES[0].small(mode(0x8c8), took, share, again),
            CHOICES[1].small(mode(0x8cc), took, share * float(set + 0x8d0), again),
        ];
        // (A picture that is to be whole, the photo mode's: always full size where the time decides.)
        let bit = |k: usize| small[k] && (whole == 0 || mode(0x8c8 + 4 * k as u64) == 1);
        let at = (job + 0x144) as *mut u8;
        at.write(at.read() & !6 | (bit(0) as u8) << 1 | (bit(1) as u8) << 2);
    }
}

/// The call answered here. `DS_RENDER_PARTICLES=0`: the engine's own, to compare.
pub fn calls() -> Vec<crate::own::Call> {
    if !super::on() || std::env::var("DS_RENDER_PARTICLES").is_ok_and(|v| v.trim() == "0") {
        return Vec::new();
    }
    let ours: extern "sysv64" fn(u64, u64, u64, u8) = choose;
    vec![crate::own::Call { at: CHOICE.1, of: CHOICE.0, name: "the particles' size", ours: ours as usize }]
}

pub fn status() -> String {
    let Some(t) = time() else { return String::new() };
    let of = |c: &Choice| format!("{} ({} changes)", if c.small.load(Relaxed) { "half" } else { "full" }, c.changes.load(Relaxed));
    format!("    render: particles: {t:.2} ms of the card a frame, drawn at {} size, what they bend at {}\n", of(&CHOICES[0]), of(&CHOICES[1]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_size_changes_seldom() {
        let c = Choice::new();
        let run = |n: usize, mode: i32, t: &dyn Fn(usize) -> f32| (0..n).map(|k| c.small(mode, Some(t(k)), 2.0, 0.5)).collect::<Vec<_>>();
        // Times to and fro around their share: nothing changes.
        assert!(run(500, 2, &|k| if k % 2 == 0 { 3.0 } else { 1.0 }).iter().all(|s| !s));
        // Too long for good: small after a while, and then until they take less than half.
        let l = run(100, 2, &|_| 2.5);
        assert_eq!(l.iter().position(|s| *s), Some(SURE as usize - 1));
        assert!(run(400, 2, &|_| 1.4).iter().all(|s| *s), "small ones take less: no reason to go back");
        assert_eq!(run(100, 2, &|_| 0.8).iter().position(|s| !*s), Some(SURE as usize - 1));
        // Not again right after a change.
        assert_eq!(run(400, 2, &|_| 9.0).iter().position(|s| *s), Some((STAY - (100 - SURE)) as usize - 1));
        // Set to one of the two it is that at once.
        assert_eq!((run(1, 0, &|_| 9.0), run(1, 1, &|_| 0.1), run(1, 0, &|_| 9.0)), (vec![false], vec![true], vec![false]));
    }

    #[test]
    fn stamps_become_times() {
        AT.store(0x9000, Relaxed);
        assert_eq!([0x9000, 0x9020, 0x9008, 0x100].map(stamp), [Some(0), Some(1), None, None]);
        assert_eq!(time(), None);
        for k in 0..9u64 {
            stamped(0, 1_000_000 * k + 1);
            // (One frame took ten times as long: another program was on the card.)
            stamped(1, 1_000_000 * k + 1 + if k == 4 { 3_000_000 } else { 300_000 });
        }
        // (An end without a beginning says nothing.)
        stamped(1, 99_000_000);
        assert_eq!(time(), Some(0.3));
        AT.store(0, Relaxed);
    }
}
