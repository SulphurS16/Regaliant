//! How much of the card's memory the engine's textures may take.
//!
//! The engine loads its textures' larger levels as the picture needs them (the card tells it which it read) and keeps to a budget it reads anew at every round,
//! `texturePoolSizeMiBs`: 8 GiB, on the PS5 where all memory is one. Over it, it lets go of what no picture needs any more, then of what matters least (0xac9ea0). A
//! PC's card has memory of its own, often less than that, shared with other programs, and the system says at any time how much of it a program may have. So the
//! budget is what that leaves for textures: the engine itself then keeps the ones that matter, instead of every one losing its largest level (as the renderer before did).
//!
//! **The budget alone isn't enough on a small card** (`Fewer`): what is in sight the engine keeps whatever the budget says, 3.7 GB in 1-1 where 1.5 were given. An RX 6600 was 300 MB over its 8 GB with that, and the game
//! fell from 40 to 13 frames a second, as the system moved memory to and fro (a player's report, 0.3.3, whose `DS_RENDER_DROP=1` showed the way). So a card with less than 12 GB makes its textures without their largest level
//! where the player asks for little, and wherever the program has more than it may for some seconds.
//!
//! Texture Detail: Automatic is this, Full leaves the engine its own 8 GiB as far as the card has them (`whole`), Reduced is at most `REDUCED`.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};

const MIB: u64 = 1 << 20;
/// The engine's own budget, the least it gets, and the most with Texture Detail at Reduced, in MiB.
const FULL: u64 = 8192;
const LEAST: u64 = 512;
const REDUCED: u64 = 1536;
/// What is in sight at once and near it: with less, detail is lost.
pub const NEEDED: u64 = 1536;
/// The engine's keeper of its textures (a pointer to it), and what they take together now, in bytes, as it counts them.
const KEEPER: u64 = 0x2f6a138;
const HELD: u64 = 0x286048;

static CHOICE: AtomicU32 = AtomicU32::new(0);
/// The budget as given last, in MiB (0: none given), when, how often.
static GIVEN: AtomicU64 = AtomicU64::new(0);
static CHANGES: AtomicU64 = AtomicU64::new(0);
/// What was last seen: textures, all of this program's, what the system lets it have, in MiB.
static SEEN: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The player's Texture Detail (0 automatic, 1 full, 2 reduced), in effect at once.
pub fn choose(option: u32) {
    if CHOICE.swap(option, Relaxed) != option {
        look(true);
    }
}

/// What the engine's textures take now, by its own count.
fn held() -> Option<u64> {
    let base = crate::own::base();
    let read = |a: u64| crate::mem::readable(a, 8).then(|| unsafe { (a as *const u64).read_volatile() });
    let k = read((base != 0).then_some(base + KEEPER)?).filter(|&k| k != 0)?;
    read(k + HELD).filter(|&n| n < 64 << 30)
}

/// The budget for textures of `held` where the program has `used` of the `budget` the system lets it have, all in MiB.
///
/// The engine fills it with whatever it has seen, so the card would always be as full as this allows. 16 of 100 stay free: for what comes and goes (targets of another resolution, an upscaler, uploads), for buffers a
/// look at something else needs at once (`heat`), and because the driver takes up to 45 ms for a block on a card that is nearly full, where we can't keep any ready (`gpu`'s `full`). Only where textures would have
/// less than `NEEDED` they may have half of that. (A twelfth of the budget for all until 2026-12-28. It hardly ever came to that, as a fault held them short, `pixels::leaves`.)
fn share(held: u64, used: u64, budget: u64) -> u64 {
    let left = |spare: u64| budget.saturating_sub(spare).saturating_sub(used.saturating_sub(held));
    left(budget * 16 / 100).max(left((budget / 12).max(384)).min(NEEDED)).clamp(LEAST, FULL)
}

/// The same with Texture Detail at Full: the engine's own 8 GiB, or all the rest leaves but the smaller part. (Until 0.3.2 it was 8 GiB on every card. One with 8 GB in all, or 12 at 4K, was filled far beyond what it has: the
/// system moves memory to and fro then, and the game crawls. It gets worse wherever more is needed for a while, as in the menus, whose pages take some 700 MiB more at 4K.)
fn whole(held: u64, used: u64, budget: u64) -> u64 {
    budget.saturating_sub((budget / 12).max(384)).saturating_sub(used.saturating_sub(held)).clamp(LEAST, FULL)
}

/// The next budget after `now`, where `want` would be right: less at once, more only where it is worth the engine's trouble.
fn next(now: u64, want: u64) -> u64 {
    let far = want + 64 < now || want >= now + 256 || want == FULL;
    if far { want } else { now }
}

/// How many of their largest levels the textures from files do without on a small card.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Fewer {
    drop: u32,
    /// Looks in a row at which the program had more of the card's memory than it may.
    over: u32,
}
/// So many looks, a second apart, before there is less; and the most that goes.
const LOOKS: u32 = 4;
const MOST: u32 = 2;

impl Fewer {
    /// `least`: what the player's choice leaves out anyway; `used`, `budget`: in MiB. More comes back only where a place begins (`begins`): the engine loads its textures anew there, and nothing goes to and fro in play.
    fn next(self, least: u32, used: u64, budget: u64, begins: bool) -> Fewer {
        let drop = if begins { least } else { self.drop.max(least) };
        let over = if used > budget - budget / 50 { self.over + 1 } else { 0 };
        if over >= LOOKS && drop < MOST { Fewer { drop: drop + 1, over: 0 } } else { Fewer { drop, over } }
    }
}

/// `option`: the player's Texture Detail.
fn fewer(option: u32, used: u64, budget: u64) {
    static NOW: parking_lot::Mutex<Fewer> = parking_lot::Mutex::new(Fewer { drop: 0, over: 0 });
    // (`DS_RENDER_DROP`: a test's own.)
    static TOLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let small = super::gpu().is_some_and(super::little);
    if !small || *TOLD.get_or_init(|| std::env::var_os("DS_RENDER_DROP").is_some()) {
        return;
    }
    let mut g = NOW.lock();
    let was = *g;
    *g = was.next((option == 2) as u32, used, budget, crate::loading::on());
    let (drop, why) = (g.drop, if g.drop > was.drop && option != 2 { ", the card's memory was full" } else { "" });
    // (None was ever asked for: the first look sets what the player's choice says.)
    if let Some(im) = super::images().filter(|im| im.without.load(Relaxed) != drop) {
        im.without.store(drop, Relaxed);
        crate::info!("render: textures from files go without their {drop} largest levels from now on{why} ({used} MiB of {budget} in use)");
        let _ = std::thread::Builder::new().name("render-lessen".into()).spawn(move || {
            crate::log::set_thread_name("render-lessen");
            let n = im.lessen(drop);
            crate::info!("render: {n} textures gave up their largest levels");
        });
    }
}

fn look(at_once: bool) {
    let option = CHOICE.load(Relaxed);
    let now = GIVEN.load(Relaxed);
    let most = if option == 2 { REDUCED } else { FULL };
    // (What rests goes to the next textures: it is none that others have.)
    let seen = super::gpu().and_then(|g| g.memory_share().map(|(used, may)| (used.saturating_sub(g.memory_resting()), may))).zip(held());
    let want = match seen {
        Some(((used, budget), held)) => {
            let v = [held, used, budget].map(|b| b / MIB);
            SEEN.iter().zip(v).for_each(|(s, v)| s.store(v, Relaxed));
            fewer(option, v[1], v[2]);
            (if option == 1 { whole } else { share })(v[0], v[1], v[2]).min(most)
        }
        // (The device doesn't say: by its size, a third of it for everything else.)
        None => super::gpu().map_or(FULL, |g| g.caps.video_memory / MIB * 2 / 3).clamp(LEAST, most),
    };
    let n = if now == 0 || at_once { want } else { next(now, want) };
    if n != now {
        GIVEN.store(n, Relaxed);
        CHANGES.fetch_add(1, Relaxed);
        crate::pcsettings::convar::want("texturePoolSizeMiBs", (n != FULL).then_some(n as u32));
    }
}

/// Once a frame shown.
pub fn tick() {
    static LAST: parking_lot::Mutex<Option<std::time::Instant>> = parking_lot::Mutex::new(None);
    let mut l = LAST.lock();
    if l.is_none_or(|t| t.elapsed().as_millis() >= 1000) {
        *l = Some(std::time::Instant::now());
        drop(l);
        look(false);
        // (Where the card is nearly full, textures move together and whole blocks go back: a few times a second, on a thread of its own.)
        static TIDY: std::sync::Once = std::sync::Once::new();
        TIDY.call_once(|| {
            let _ = std::thread::Builder::new().name("render-tidy".into()).spawn(|| {
                crate::log::set_thread_name("render-tidy");
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(200));
                    if let Some(im) = super::images() {
                        im.settle(std::time::Duration::from_secs(1));
                        im.tidy();
                    }
                }
            });
        });
        // (`DS_MEMORY_SAID=1`: whenever what the driver has of its own goes up or down by much.)
        static SAID: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *SAID.get_or_init(|| std::env::var("DS_MEMORY_SAID").is_ok_and(|v| v.trim() == "1")) {
            beside();
        }
    }
}

fn beside() {
    static WAS: AtomicU64 = AtomicU64::new(0);
    let Some(g) = super::gpu() else { return };
    let (n, was) = (g.memory_beside() / MIB, WAS.load(Relaxed));
    if n.abs_diff(was) >= 40 {
        WAS.store(n, Relaxed);
        crate::info!("render: the memory: the driver's own part goes from {was} to {n} MiB; {}", super::programs_line());
    }
}

/// The budget as given last, in MiB (0: none given yet).
pub fn given() -> u64 {
    GIVEN.load(Relaxed)
}

pub fn status() -> String {
    let [held, used, budget] = SEEN.each_ref().map(|s| s.load(Relaxed));
    format!("    render: the engine's textures: {held} MiB, may take {} ({} changes); this program has {used} MiB of the card's memory, the system lets it have {budget}\n", GIVEN.load(Relaxed), CHANGES.load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_small_card_gives_up_levels_when_it_is_full() {
        let at = |f: Fewer, n: u32, used: u64| (0..n).fold(f, |f, _| f.next(0, used, 7000, false));
        assert_eq!(at(Fewer::default(), 20, 6500).drop, 0);
        assert_eq!(at(Fewer::default(), LOOKS - 1, 7300).drop, 0);
        let less = at(Fewer::default(), LOOKS, 7300);
        assert_eq!(less.drop, 1);
        // Room again changes nothing in play, the next place begins with all of them, and what the player asked for holds always.
        assert_eq!(at(less, 50, 4000).drop, 1);
        assert_eq!(less.next(0, 4000, 7000, true).drop, 0);
        assert_eq!(Fewer::default().next(1, 4000, 7000, false).drop, 1);
        assert_eq!(at(less, 50, 7300).drop, MOST);
    }

    #[test]
    fn textures_get_what_the_rest_leaves() {
        // (A card of 24 GB: the engine's own budget. One of 8 GB with 4 GB in use for the rest: what is left but the spare part; with 5 GB, what is needed out of that.)
        assert_eq!(share(5000, 9000, 22000), FULL);
        assert_eq!(share(5000, 9000, 7200), 7200 - 1152 - 4000);
        assert_eq!(share(5000, 10000, 7200), NEEDED);
        // (One of 6 GB: as much as the rest leaves with the smaller part free.)
        assert_eq!(share(1500, 5500, 5700), 5700 - 475 - 4000);
        // (All of it with Texture Detail at Full, where the card has it; else what there is, never more.)
        assert_eq!((whole(5000, 9000, 22000), whole(5000, 9000, 7200), whole(5000, 11000, 11000)), (FULL, 7200 - 600 - 4000, 11000 - 916 - 6000));
        // (Nothing left: the least.)
        assert_eq!(share(1000, 5000, 4000), LEAST);
    }

    #[test]
    fn it_settles() {
        // (The rest stays as it is, the textures follow the budget: after one step it holds.)
        let (rest, budget) = (3500, 7000);
        let mut now = FULL;
        let mut changes = 0;
        for k in 0..20 {
            let held = now.min(5000) + 20 * (k % 3);
            let n = next(now, share(held, rest + held, budget));
            changes += (n != now) as u32;
            now = n;
        }
        assert!(changes == 1 && now < 3000, "{changes} {now}");
    }
}
