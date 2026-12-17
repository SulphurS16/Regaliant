//! `DS_HALF_MEMCHECK=1` (diagnosis, the memory takeover's first question): what the pages the
//! write watch finds written for the mirror are. Every take of the OS's marks by the renderer's
//! own looks (`mem::take_written`, all callers but the textures' checks) is classified page by
//! page:
//! - inside a command buffer's memory (`alloc_dw` notes each buffer object's bounds): its
//!   commands and the data the library embeds for the GPU from its top down, all of it known when
//!   the buffer is submitted;
//! - file data the engine's stream read (eboot+0x813130) put there (`half::streaming::read`);
//! - neither: written by the game's own code at run time (constants, per-frame data, its own
//!   tables), which a maker or the frame's own allocator would have to announce.
//! The unknown ones are tallied by MiB for the status report.

use parking_lot::Mutex;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_HALF_MEMCHECK").ok().as_deref() == Some("1"))
}

const PAGE: u64 = 4096;

/// The command buffers' memory: bottom -> top (the buffer objects' bounds as `alloc_dw` saw them).
static BUFFERS: Mutex<BTreeMap<u64, u64>> = Mutex::new(BTreeMap::new());
/// Pages file data landed in since a take found them.
static FILE: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
/// The sources of the engine's GPU copies from staging memory (`half::copies`): start -> end,
/// the latest per start.
static STAGING: Mutex<BTreeMap<u64, u64>> = Mutex::new(BTreeMap::new());

/// A GPU copy's source [src, src+n) (`half::copies`).
pub fn staging(src: u64, n: u64) {
    if n == 0 {
        return;
    }
    let mut g = STAGING.lock();
    let over: Vec<u64> = g.range(..src + n).filter(|e| *e.0 < src + n && src < *e.1).map(|e| *e.0).collect();
    for b in over {
        g.remove(&b);
    }
    g.insert(src, src + n);
}
/// Pages found written: in command buffers, file data, neither; takes classified; in a GPU copy's
/// staging source.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// The unknown pages by MiB.
static UNKNOWN: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);

thread_local! {
    /// This thread's last buffer noted, and the removals' count then.
    static LAST: std::cell::Cell<(u64, u64, u64)> = const { std::cell::Cell::new((0, 0, 0)) };
}

/// Buffers taken out of the map (a buffer begun over another's memory): a thread's cache of its
/// last buffer holds only while none was (the 8 MiB blocks come back at the same addresses on
/// other threads, which took this thread's last one out: the first census missed most of them).
static REMOVED: AtomicU64 = AtomicU64::new(0);

/// A command buffer's memory [bottom, top) (`hle::libs::agc::alloc_dw`).
pub fn note_buffer(bottom: u64, top: u64) {
    if bottom == 0 || top <= bottom {
        return;
    }
    let removed = REMOVED.load(Relaxed);
    if LAST.with(|l| l.get() == (bottom, top, removed)) {
        return;
    }
    let mut g = BUFFERS.lock();
    if g.get(&bottom) != Some(&top) {
        // (A buffer begun anew over another's memory replaces the ones it overlaps.)
        let over: Vec<u64> = g.range(..top).filter(|e| *e.0 < top && bottom < *e.1).map(|e| *e.0).collect();
        if !over.is_empty() {
            REMOVED.fetch_add(1, Relaxed);
        }
        for b in over {
            g.remove(&b);
        }
        g.insert(bottom, top);
    }
    LAST.with(|l| l.set((bottom, top, REMOVED.load(Relaxed))));
}

/// File data landed in [dest, dest+n) (the engine's stream read).
pub fn file_data(dest: u64, n: u64) {
    if n == 0 {
        return;
    }
    let mut g = FILE.lock();
    let g = g.get_or_insert_with(Default::default);
    for p in (dest & !(PAGE - 1)..dest + n).step_by(PAGE as usize) {
        g.insert(p);
    }
}

/// Pages a take of the renderer's looks found written (`mem::take_written`).
pub fn taken(pages: &[u64]) {
    if pages.is_empty() {
        return;
    }
    COUNTS[3].fetch_add(1, Relaxed);
    let buffers = BUFFERS.lock();
    let staging = STAGING.lock();
    let mut file = FILE.lock();
    let file = file.get_or_insert_with(Default::default);
    let mut unknown = UNKNOWN.lock();
    let unknown = unknown.get_or_insert_with(Default::default);
    for &p in pages {
        if buffers.range(..=p).next_back().is_some_and(|(_, &t)| p < t) {
            COUNTS[0].fetch_add(1, Relaxed);
        } else if staging.range(..=p).next_back().is_some_and(|(_, &t)| p < t) {
            COUNTS[4].fetch_add(1, Relaxed);
        } else if file.remove(&p) {
            COUNTS[1].fetch_add(1, Relaxed);
        } else {
            COUNTS[2].fetch_add(1, Relaxed);
            let n = unknown.entry(p >> 20).or_insert(0);
            *n += 1;
            // (`DS_WRITE_PROBE`: a MiB found written this often names its next writer.)
            if *n == 20_000 {
                crate::probe::arm(p & !0xF_FFFF, 1 << 20, &format!("the hot MiB {:#x} of the memory check", p & !0xF_FFFF));
            }
        }
    }
}

/// The `n` MiBs with the most unknown written pages (their addresses).
pub fn hot_mibs(n: usize) -> Vec<u64> {
    let g = UNKNOWN.lock();
    let Some(m) = g.as_ref() else { return Vec::new() };
    let mut v: Vec<(u64, u64)> = m.iter().map(|(&mib, &c)| (c, mib)).collect();
    v.sort_unstable_by(|a, b| b.cmp(a));
    v.iter().take(n).map(|&(_, mib)| mib << 20).collect()
}

/// For the status report.
pub fn status() -> String {
    if !on() {
        return String::new();
    }
    let c = |i: usize| COUNTS[i].load(Relaxed);
    let top = UNKNOWN.lock().as_ref().map(|m| {
        let mut v: Vec<(u64, u64)> = m.iter().map(|(&mib, &n)| (n, mib)).collect();
        v.sort_unstable_by(|a, b| b.cmp(a));
        v.iter().take(16).map(|(n, mib)| format!("{:#x}: {n}", mib << 20)).collect::<Vec<_>>().join(", ")
    });
    let total = (c(0) + c(1) + c(2) + c(4)).max(1);
    format!(
        "    half: memory check: {} takes of the renderer's looks found {} pages written: in command buffers {} ({:.1}%), the sources of the engine's GPU copies {} ({:.1}%), file data {} ({:.1}%), neither {} ({:.1}%); {} command buffers known; the unknown pages most by MiB: {}\n",
        c(3),
        c(0) + c(1) + c(2) + c(4),
        c(0),
        100.0 * c(0) as f64 / total as f64,
        c(4),
        100.0 * c(4) as f64 / total as f64,
        c(1),
        100.0 * c(1) as f64 / total as f64,
        c(2),
        100.0 * c(2) as f64 / total as f64,
        BUFFERS.lock().len(),
        top.unwrap_or_default()
    )
}
