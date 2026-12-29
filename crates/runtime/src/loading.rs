//! Whether the game loads a place at the moment. It takes its loading in steps, some each frame, so a frame limit makes it longer: while a place loads, frames come as fast as
//! they can, and the player's limit holds again once it is there. (The idea is another port's of the owner's, 2026-12-24.)

use crate::own::{base, rd};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// The levels' keeper, and where it says what it is at: 0 nothing, else a level is on its way (what the game's own `waitForLevelLoading` asks first, 0x486c30).
const LEVELS: u64 = 0x27F_0498;
const BUSY: u64 = 0x7F4;

static ON: AtomicBool = AtomicBool::new(false);
/// (`loadinglimit 1` in the control file: the limit holds while loading too, to compare.)
pub static KEEP: AtomicBool = AtomicBool::new(false);
/// Places loaded so far, and the milliseconds they took.
static DONE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A place is on its way, and frames needn't wait for the limit.
pub fn on() -> bool {
    ON.load(Relaxed) && !KEEP.load(Relaxed)
}

/// A place is on its way.
pub fn busy() -> bool {
    ON.load(Relaxed)
}

/// When the last place was there.
static THERE: parking_lot::Mutex<Option<Instant>> = parking_lot::Mutex::new(None);
/// Whether the player has been in a place for so long.
pub fn settled(long: std::time::Duration) -> bool {
    !busy() && THERE.lock().is_some_and(|t| t.elapsed() >= long)
}

/// Looked at once a frame, by the game's own thread that steps it.
pub fn frame() {
    static SINCE: parking_lot::Mutex<Option<(Instant, u32, [u64; 9])>> = parking_lot::Mutex::new(None);
    let files = || std::array::from_fn(|i| crate::hle::libs::ampr::STATS[i].load(Relaxed));
    if base() == 0 {
        return;
    }
    crate::render::textures::shown();
    // SAFETY: the game's own places, read as it reads them itself.
    let busy = unsafe {
        let l: u64 = rd(base() + LEVELS);
        l > 0x10000 && rd::<i32>(l + BUSY) != 0
    };
    let mut g = SINCE.lock();
    if let Some((_, n, _)) = g.as_mut() {
        *n += 1;
    }
    if busy == ON.swap(busy, Relaxed) {
        return;
    }
    crate::render::place(busy);
    if busy {
        *g = Some((Instant::now(), 0, files()));
    } else if let Some((since, n, was)) = g.take() {
        let ms = since.elapsed().as_millis() as u64;
        *THERE.lock() = Some(Instant::now());
        DONE[0].fetch_add(1, Relaxed);
        DONE[1].fetch_add(ms, Relaxed);
        let now: [u64; 9] = files();
        let d = |i: usize| now[i].wrapping_sub(was[i]) as f64;
        let each = d(0).max(1.0);
        crate::info!(
            "loading: a place was there after {:.2} s, {n} frames{}; {} files' parts read, {:.0} MiB, some read under way for {:.2} s of it, {:.2} s in reads all together; {:.1} in line before each, done {:.2} ms after it was asked for, the game's threads waited {:.2} s for them",
            ms as f32 / 1e3,
            if KEEP.load(Relaxed) { ", the limit held" } else { "" },
            d(1) as u64,
            d(2) / 1048576.0,
            d(8) / 1e9,
            d(3) / 1e9,
            d(4) / each,
            d(5) / 1e6 / each,
            d(6) / 1e9
        );
    }
    drop(g);
    // (The limit steps aside, or holds again.)
    crate::pcsettings::limit(busy && !KEEP.load(Relaxed));
}

pub fn status() -> String {
    let [n, ms] = [0, 1].map(|i| DONE[i].load(Relaxed));
    if n == 0 { String::new() } else { format!("    places loaded: {n}, {:.1} s each{}\n", ms as f64 / n as f64 / 1e3, if ON.load(Relaxed) { ", one on its way" } else { "" }) }
}
