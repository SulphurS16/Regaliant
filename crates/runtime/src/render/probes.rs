//! **The light probes' room follows the place** (docs/native/AGC.md 43), where the card has very little memory, 4 or 6 GB. (On all below 12 GB until 2026-12-28. Where many probes came at once that took the
//! processor 20 ms in the middle of play, and a place as large as 1-1 has nearly all of it in the end.)
//!
//! The engine keeps its light probes in two arrays of 360 slices, 256 probes a slice (`GIStorage`, "ProbeStorage": a picture of 16x16 texels and depths of 24x24 for each), 281 MiB: room for the 92,160
//! a place may have at most (eboot+0x9a21e0). Every part of a world brings a tree with its own (`GITreeManager::UpdateTree`, 0x9bb7a0), and what is in at once are 24,000 to 60,000 where a place begins.
//!
//! A table has the pictures once more, 2 KiB a probe, 180 MiB (made at 0x9b6b30).
//!
//! The card hands out the probes' numbers itself, from a stack of the free ones that begins as 0, 1, 2 and so on (`giubertree_pruneprobes` puts them back on it). So no number is ever higher than the most
//! probes that were in at once, and the trees' own counts, known before a tree goes in, say how many that can be. The slices those need get memory then (`agc::images::Tex::bring`), and as much of the table
//! (`agc::space::Space::grow`), the others never do.

use crate::hle::libs::fiber::with_room;
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Probes of a slice, and those the engine keeps for itself.
const A_SLICE: u32 = 256;
const FIRST: u32 = 2;
/// How long a tree that went still counts: the card lets its probes go some frames later. And how long one that came may not be in the engine's count yet, in time and in counts.
const GOES: Duration = Duration::from_secs(1);
const FRESH: (Duration, u32) = (Duration::from_millis(1500), 8);

/// Who makes the table, and what it has for a probe.
const MAKER: u64 = 0x9b6b30;
const A_PROBE: u64 = 2048;

/// The arrays' own textures (the engine's objects), and where the table lies.
static ARRAYS: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static TABLE: AtomicU64 = AtomicU64::new(0);
/// The trees that are in, by the manager's numbers.
static TREES: Mutex<BTreeMap<u32, Tree>> = Mutex::new(BTreeMap::new());
struct Tree {
    probes: u32,
    /// When it came, and how many counts there had been.
    came: (Instant, u32),
    went: Option<Instant>,
}
/// The tree going in just now.
static NOW: AtomicU32 = AtomicU32::new(u32::MAX);
/// The most probes there can have been at once so far; how many the engine counted last, and the most of that.
static MOST: AtomicU32 = AtomicU32::new(0);
static COUNTED: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
/// How often it counted, and when it did last.
static COUNTS: AtomicU32 = AtomicU32::new(0);
static LAST: Mutex<Option<Instant>> = Mutex::new(None);

/// `DS_RENDER_PROBES=1`: whatever the card has, `0`: all of the room at once, as the engine asks for it.
static WANTED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();

/// Whether a texture the engine makes is one of the arrays and gets its memory by slices.
pub fn is_ours(name: &str) -> bool {
    name == "ProbeStorage" && wanted()
}

/// Whether a buffer of `size` bytes made at `maker` is the table and gets its memory bit by bit.
pub fn is_table(maker: u64, size: u64) -> bool {
    maker == MAKER && size >= 64 << 20 && wanted()
}

/// The table was made, with next to no memory: what the trees that are in need, at once.
pub fn table_made(at: u64) {
    TABLE.store(at, Relaxed);
    bring(MOST.load(Relaxed));
}

pub fn table_gone(at: u64) {
    let _ = TABLE.compare_exchange(at, 0, Relaxed, Relaxed);
}

fn wanted() -> bool {
    WANTED.get_or_init(|| std::env::var("DS_RENDER_PROBES").ok().map(|v| v.trim() != "0")).unwrap_or_else(super::small_card)
}

/// One of the arrays was made at the engine's object `t`: the slices the trees that are in need, at once. (The storage it begins with has room for two probes and all of its memory.)
pub fn made(t: u64) {
    if super::textures::of(t).is_none_or(|x| x.slices_there().is_none()) {
        return;
    }
    let mut g = ARRAYS.lock();
    g.retain(|&x| x != t);
    g.push(t);
    drop(g);
    bring(MOST.load(Relaxed));
}

pub fn gone(t: u64) {
    ARRAYS.lock().retain(|&x| x != t);
}

/// Memory for the slices of `n` probes, and for as much of the table.
fn bring(n: u32) {
    let slices = (n + FIRST).div_ceil(A_SLICE);
    let table = TABLE.load(Relaxed);
    if table != 0 && let Some(Err(e)) = super::space().map(|s| s.grow(table, slices as u64 * A_SLICE as u64 * A_PROBE, true)) {
        crate::error!("render: probes: no memory for {slices} slices of the table: {e}");
    }
    for t in ARRAYS.lock().iter() {
        if let Some(Err(e)) = super::textures::of(*t).map(|x| x.bring(0, slices.min(x.layers))) {
            crate::error!("render: probes: no memory for {slices} slices: {e}");
        }
    }
}

/// A tree of `n` probes is about to go in.
fn comes(n: u32) {
    let counts = COUNTS.load(Relaxed);
    let mut g = TREES.lock();
    g.retain(|_, t| t.went.is_none_or(|at| at.elapsed() < GOES));
    g.insert(NOW.load(Relaxed), Tree { probes: n, came: (Instant::now(), counts), went: None });
    // (All of them at the most. The engine's count, where it keeps on counting, says less: probes trees share are there once, and those that went are gone sooner. What came lately isn't in it yet.)
    let trees: u32 = g.values().map(|t| t.probes).sum();
    let fresh: u32 = g.values().filter(|t| t.came.0.elapsed() < FRESH.0 || counts.wrapping_sub(t.came.1) < FRESH.1).map(|t| t.probes).sum();
    let counted = LAST.lock().is_some_and(|at| at.elapsed() < FRESH.0 / 2).then(|| COUNTED[0].load(Relaxed) + fresh);
    let all = counted.map_or(trees, |c| c.min(trees));
    crate::info!("render: probes: a tree of {n} comes, {trees} with the {} others; {} in by the engine's count, so {all} at the most", g.len() - 1, COUNTED[0].load(Relaxed));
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
        t.went = Some(Instant::now());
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
        COUNTS.fetch_add(1, Relaxed);
        *LAST.lock() = Some(Instant::now());
        if n > COUNTED[1].fetch_max(n, Relaxed) && n > MOST.load(Relaxed) + FIRST {
            crate::error!("render: probes: {n} are in, more than the {} their trees say", MOST.load(Relaxed));
        }
    }
}

pub fn status() -> String {
    let there: Vec<String> = ARRAYS.lock().iter().filter_map(|&t| super::textures::of(t)).map(|x| format!("{} of {}", x.slices_there().unwrap_or(x.layers as usize), x.layers)).collect();
    let table = super::space().and_then(|s| s.has(TABLE.load(Relaxed))).map_or("all of it".into(), |h| format!("{} MiB", h >> 20));
    let g = TREES.lock();
    format!(
        "    render: light probes: {} in by the engine's count, {} at the most; {} by their {} trees, {} at the most; slices with memory: {}; of the table {table}\n",
        COUNTED[0].load(Relaxed),
        COUNTED[1].load(Relaxed),
        g.values().filter(|t| t.went.is_none()).map(|t| t.probes).sum::<u32>(),
        g.values().filter(|t| t.went.is_none()).count(),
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
