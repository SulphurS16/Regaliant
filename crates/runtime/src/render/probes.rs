//! **The light probes' room follows the place** (docs/native/AGC.md 43), where the card has little memory.
//!
//! The engine keeps its light probes in two arrays of 360 slices, 256 probes a slice (`GIStorage`, "ProbeStorage": a picture of 16x16 texels and depths of 24x24 for each), 281 MiB: room for the 92,160
//! a place may have at most (eboot+0x9a21e0). Every part of a world brings a tree with its own (`GITreeManager::UpdateTree`, 0x9bb7a0), and what is in at once are 24,000 to 60,000 where a place begins.
//!
//! The card hands out the probes' numbers itself, from a stack of the free ones that begins as 0, 1, 2 and so on (`giubertree_pruneprobes` puts them back on it). So no number is ever higher than the most
//! probes that were in at once, and the trees' own counts, known before a tree goes in, say how many that can be. The slices those need get memory then (`agc::images::Tex::bring`), the others never do.

use crate::hle::libs::fiber::with_room;
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Probes of a slice, and those the engine keeps for itself.
const A_SLICE: u32 = 256;
const FIRST: u32 = 2;
/// How long a tree that went still counts: the card lets its probes go some frames later.
const GOES: Duration = Duration::from_secs(1);

/// The arrays' own textures (the engine's objects).
static ARRAYS: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// The trees that are in, by the manager's numbers: their probes, and when they went.
static TREES: Mutex<BTreeMap<u32, (u32, Option<Instant>)>> = Mutex::new(BTreeMap::new());
/// The tree going in just now.
static NOW: AtomicU32 = AtomicU32::new(u32::MAX);
/// The most probes there can have been at once so far; how many the engine counted last, and the most of that.
static MOST: AtomicU32 = AtomicU32::new(0);
static COUNTED: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

/// `DS_RENDER_PROBES=1`: whatever the card has, `0`: all of the room at once, as the engine asks for it.
static WANTED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();

/// Whether a texture the engine makes is one of the arrays and gets its memory by slices.
pub fn is_ours(name: &str) -> bool {
    name == "ProbeStorage" && WANTED.get_or_init(|| std::env::var("DS_RENDER_PROBES").ok().map(|v| v.trim() != "0")).unwrap_or_else(|| super::gpu().and_then(|g| g.memory_share()).is_some_and(|m| m.1 < super::buffers::LITTLE))
}

/// One of the arrays was made at the engine's object `t`: the slices the trees that are in need, at once.
pub fn made(t: u64) {
    let mut g = ARRAYS.lock();
    g.retain(|&x| x != t);
    g.push(t);
    drop(g);
    bring(MOST.load(Relaxed));
}

pub fn gone(t: u64) {
    ARRAYS.lock().retain(|&x| x != t);
}

/// Memory for the slices of `n` probes.
fn bring(n: u32) {
    let slices = (n + FIRST).div_ceil(A_SLICE);
    for t in ARRAYS.lock().iter() {
        if let Some(Err(e)) = super::textures::of(*t).map(|x| x.bring(0, slices.min(x.layers))) {
            crate::error!("render: probes: no memory for {slices} slices: {e}");
        }
    }
}

/// A tree of `n` probes is about to go in.
fn comes(n: u32) {
    let mut g = TREES.lock();
    g.retain(|_, t| t.1.is_none_or(|at| at.elapsed() < GOES));
    g.insert(NOW.load(Relaxed), (n, None));
    let all: u32 = g.values().map(|t| t.0).sum();
    crate::info!("render: probes: a tree of {n} comes, {all} with the {} others; {} in by the engine's count", g.len() - 1, COUNTED[0].load(Relaxed));
    drop(g);
    if all > MOST.fetch_max(all, Relaxed) {
        bring(all);
    }
}

extern "sysv64" fn tree_in(manager: u64, job: u64, index: u32) -> u64 {
    let Some(game) = own::tree_in() else { return 0 };
    NOW.store(index, Relaxed);
    game(manager, job, index)
}

extern "sysv64" fn tree_out(manager: u64, job: u64, index: u32, how: u32) -> u64 {
    let Some(game) = own::tree_out() else { return 0 };
    let r = game(manager, job, index, how);
    if r & 0xFF != 0 && let Some(t) = TREES.lock().get_mut(&index) {
        t.1 = Some(Instant::now());
    }
    r
}

/// The probes of the tree going in, handed to the card (`tree_in` calls it).
extern "sysv64" fn tree_probes(tree: u64, job: u64, n: u32, from: u64, to: u64) {
    let Some(game) = own::tree_probes() else { return };
    with_room(|| comes(n));
    game(tree, job, n, from, to)
}

/// The engine reads back how many cells and probes there are, once a frame.
extern "sysv64" fn counted(gi: u64, job: u64) {
    let Some(game) = own::counted() else { return };
    game(gi, job);
    // SAFETY: readable memory of the game's.
    let rd = |a: u64| crate::mem::readable(a, 4).then(|| unsafe { std::ptr::read_unaligned(a as *const u32) });
    // (Three buffers in turns, as the function itself picks one: the numbers lie there from two frames ago. A buffer's address is in its first 48 bits.)
    let Some(turn) = rd(gi + 0x70).filter(|&n| n > 3) else { return };
    let buffer = gi + 0x168 + (turn % 3) as u64 * 0x28;
    let at = rd(buffer).zip(rd(buffer + 4)).map(|(lo, hi)| (hi as u64 & 0xFFFF) << 32 | lo as u64).filter(|&a| a != 0);
    if let Some(n) = at.and_then(|a| rd(a + 4)) {
        COUNTED[0].store(n, Relaxed);
        if n > COUNTED[1].fetch_max(n, Relaxed) && n > MOST.load(Relaxed) + FIRST {
            crate::error!("render: probes: {n} are in, more than the {} their trees say", MOST.load(Relaxed));
        }
    }
}

pub fn status() -> String {
    let there: Vec<String> = ARRAYS.lock().iter().filter_map(|&t| super::textures::of(t)).map(|x| format!("{} of {}", x.slices_there().unwrap_or(x.layers as usize), x.layers)).collect();
    let g = TREES.lock();
    format!(
        "    render: light probes: {} in by the engine's count, {} at the most; {} by their {} trees, {} at the most; slices with memory: {}\n",
        COUNTED[0].load(Relaxed),
        COUNTED[1].load(Relaxed),
        g.values().filter(|t| t.1.is_none()).map(|t| t.0).sum::<u32>(),
        g.values().filter(|t| t.1.is_none()).count(),
        MOST.load(Relaxed),
        there.join(", ")
    )
}

crate::own::own! {
    tree_in (also): 0x9bc5c0, fn(u64, u64, u32) -> u64, tree_in;
    tree_out (also): 0x9bc4a0, fn(u64, u64, u32, u32) -> u64, tree_out;
    tree_probes (also): 0x9c8150, fn(u64, u64, u32, u64, u64), tree_probes;
    counted (also): 0x9a3880, fn(u64, u64), counted;
}
