//! Whether the game loads a place at the moment. It takes its loading in steps, some each frame, so a frame limit makes it longer: while a place loads, frames come as fast as
//! they can, and the player's limit holds again once it is there. (The idea is another port of the owner's, by way of another port, 2026-12-24.)

use crate::own::{base, rd};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// The levels' keeper, and where it says what it is at: 0 nothing, else a level is on its way (what the game's own `waitForLevelLoading` asks first, 0x486c30).
const LEVELS: u64 = 0x27F_0498;
const BUSY: u64 = 0x7F4;

static ON: AtomicBool = AtomicBool::new(false);
/// While a place loads the loader may have more on its way than the console's (`faster <resources> <MiB> <a frame>`: to compare; 0: as the game has it): how many resources at a time, how many MiB of
/// them, how many characters' and objects' resources are made in a frame.
pub static FASTER: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// The most the loading thread has read and not yet made, in bytes: what it took from `res_maxLoadingMemoryMiB` (30) when it began (0x8ab340).
const AHEAD: u64 = 0x2EF_9D88;
static AHEAD_OWN: AtomicU64 = AtomicU64::new(0);

/// The loader's limits for a place that loads, or as the game has them.
fn limits(busy: bool) {
    use crate::pcsettings::convar::want;
    let [n, mib, each] = std::array::from_fn(|i| if busy { FASTER[i].load(Relaxed) } else { 0 });
    want("res_maxResourcesToLoadSimaltaneously", (n > 0).then_some(n as u32));
    want("cp11_characters_maxNumChrResCreationsPerFrame", (each > 0).then_some(each as u32));
    want("cp11_objects_maxNumObjResCreationsPerFrame", (each > 0).then_some(each as u32));
    // SAFETY: a number of the game's own, which its loading thread looks at while it works.
    unsafe {
        let p = (base() + AHEAD) as *mut u64;
        let now = p.read_volatile();
        if AHEAD_OWN.load(Relaxed) == 0 && now == 30 << 20 {
            AHEAD_OWN.store(now, Relaxed);
        }
        let own = AHEAD_OWN.load(Relaxed);
        if own != 0 {
            p.write_volatile(if mib > 0 { mib << 20 } else { own });
        }
    }
}

/// (`loadinglimit 1` in the control file: the limit holds while loading too, to compare.)
pub static KEEP: AtomicBool = AtomicBool::new(false);
/// Places loaded so far, and the milliseconds they took.
static DONE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A place is on its way, and frames needn't wait for the limit.
pub fn on() -> bool {
    ON.load(Relaxed) && !KEEP.load(Relaxed)
}

/// Looked at once a frame, by the game's own thread that steps it.
pub fn frame() {
    static SINCE: parking_lot::Mutex<Option<(Instant, u32, [u64; 9])>> = parking_lot::Mutex::new(None);
    let files = || std::array::from_fn(|i| crate::hle::libs::ampr::STATS[i].load(Relaxed));
    if base() == 0 {
        return;
    }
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
    if busy {
        *g = Some((Instant::now(), 0, files()));
    } else if let Some((since, n, was)) = g.take() {
        let ms = since.elapsed().as_millis() as u64;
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
    limits(busy);
    // (The limit steps aside, or holds again.)
    crate::pcsettings::limit(busy && !KEEP.load(Relaxed));
}

pub fn status() -> String {
    let [n, ms] = [0, 1].map(|i| DONE[i].load(Relaxed));
    if n == 0 { String::new() } else { format!("    places loaded: {n}, {:.1} s each{}\n", ms as f64 / n as f64 / 1e3, if ON.load(Relaxed) { ", one on its way" } else { "" }) }
}
