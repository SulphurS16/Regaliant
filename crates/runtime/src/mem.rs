//! The game's memory.
//!
//! The addresses the game uses (16 GiB to 8 TiB) are reserved once in this process, so that its pointers are ours. A map says what the
//! game has mapped where, and a second one models the PS5's "direct memory" (its physical ranges). What is mapped are views of two
//! pagefile sections (`sections`): physical pages keep their contents while unmapped and show them wherever they are mapped next, two
//! mappings of the same pages share them, and each mapping has a second view for the card.

use parking_lot::Mutex;
use std::collections::BTreeMap;
use windows_sys::Win32::System::Memory::*;

pub const GUEST_BASE: u64 = 0x4_0000_0000; // 16 GiB
pub const GUEST_END: u64 = 0x800_0000_0000; // 8 TiB (the title reserves ~1 TiB for virtual textures)
pub const MODULE_BASE: u64 = 0x8_0000_0000; // the main module
pub const MODULE_END: u64 = 0x10_0000_0000;
pub const MMAP_BASE: u64 = 0x10_0000_0000; // default search start for guest mappings
pub const INTERNAL_BASE: u64 = 0x4_0000_0000; // runtime-owned guest-visible memory
pub const PAGE: u64 = 0x4000; // PS5 page size
/// Direct memory available to the title: PS5 game memory of 13.5 GiB minus the
/// default 1 GiB flexible budget.
pub const DMEM_SIZE: u64 = 12800 << 20;

pub const PROT_CPU_READ: u32 = 0x1;
pub const PROT_CPU_WRITE: u32 = 0x2;
pub const PROT_CPU_EXEC: u32 = 0x4;
pub const PROT_GPU_READ: u32 = 0x10;
pub const PROT_GPU_WRITE: u32 = 0x20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmaKind {
    Reserved,
    Direct,
    Flexible,
    Module,
    Internal,
}

#[derive(Clone, Debug)]
pub struct Vma {
    pub start: u64,
    pub size: u64,
    pub kind: VmaKind,
    pub prot: u32,
    pub phys: u64,
    pub mtype: i32,
    pub name: String,
    /// Section-backed memory (`sections`): the alias slots holding alias
    /// views of its pages that it references (bit per slot: the slot its
    /// mapping took, and slots `bridge_aliases` added) and, for memory other
    /// than direct, its offset in the anonymous section.
    pub slots: u8,
    pub off: u64,
    /// The flip it was mapped at (diagnostics; its pieces keep it).
    pub born: u64,
}
/// The anonymous section's size (`sections`): flexible memory, modules and
/// runtime-owned guest memory.
const ANON_SIZE: u64 = 4 << 30;

impl Vma {
    pub fn end(&self) -> u64 {
        self.start + self.size
    }

    /// Whether a search through the game's data looks here: readable, and not memory that only stands behind the card's
    /// images and buffers (`sections::map_loose`; a look there would only bring it to life, or a buffer back from the card).
    pub fn searched(&self) -> bool {
        self.kind != VmaKind::Reserved && self.prot & PROT_CPU_READ != 0 && self.slots & crate::sections::LOOSE == 0
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DmemBlock {
    pub size: u64,
    pub mtype: i32,
}

pub struct MemState {
    pub vmas: BTreeMap<u64, Vma>,
    pub dmem: BTreeMap<u64, DmemBlock>,
    pub flexible_used: u64,
    internal_cursor: u64,
}

/// Incremented whenever guest mappings or their protections change (inside
/// the MEM lock): per-thread caches of readable ranges are valid for one
/// value (`readable_span`).
pub static MAP_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The latest mapping changes: (generation it made, start, end), oldest first. A thread's cached readable runs that no change since its
/// generation touched stay valid: the texture streaming remaps 64 KiB pieces many times a second.
static CHANGES: parking_lot::RwLock<std::collections::VecDeque<(u64, u64, u64)>> = parking_lot::RwLock::new(std::collections::VecDeque::new());
const CHANGES_KEEP: usize = 256;

/// Notes a mapping change of [start, end) (inside the MEM lock).
fn bump_gen(start: u64, end: u64) {
    let mut c = CHANGES.write();
    let generation = MAP_GEN.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
    if c.len() >= CHANGES_KEEP {
        c.pop_front();
    }
    c.push_back((generation, start, end));
}

/// Brings a thread's cached runs from generation `from` to `to`: drops the
/// runs a change in between touched; false when the changes are not all
/// known any more (the caller empties the cache).
fn revalidate(runs: &mut Vec<(u64, u64, bool)>, from: u64, to: u64) -> bool {
    if from == u64::MAX {
        return false;
    }
    // (Read by every recording thread after each change: shared, and only
    // the entries after `from`, newest first: generations rise along it.)
    let c = CHANGES.read();
    if c.front().is_none_or(|&(g, _, _)| g > from + 1) {
        return false;
    }
    for &(g, s, e) in c.iter().rev() {
        if g <= from {
            break;
        }
        if g <= to {
            runs.retain(|&(rs, re, _)| e <= rs || re <= s);
        }
    }
    true
}

/// Cached runs per thread, all cleared when full.
const READABLE_RUNS: usize = 64;

/// The runs the threads' misses found (`readable_span`), shared: [start, end) and readability, sorted and disjoint, for one MAP_GEN value
/// (carried over changes by `revalidate`, as the threads' own are). Written under the MEM lock; read without it, as a thread's own cache is.
static SHARED_RUNS: parking_lot::RwLock<(u64, Vec<(u64, u64, bool)>)> = parking_lot::RwLock::new((u64::MAX, Vec::new()));
const SHARED_RUNS_MAX: usize = 4096;

/// The shared run holding `a` if it is current for generation `generation`.
fn shared_run(a: u64, generation: u64) -> Option<(u64, u64, bool)> {
    let sh = SHARED_RUNS.read();
    if sh.0 != generation {
        return None;
    }
    let i = sh.1.partition_point(|r| r.0 <= a);
    i.checked_sub(1).map(|i| sh.1[i]).filter(|r| a < r.1)
}

/// Adds a run found under the MEM lock (`generation`: MAP_GEN read there).
fn share_run(run: (u64, u64, bool), generation: u64) {
    let mut sh = SHARED_RUNS.write();
    if sh.0 != generation {
        let from = sh.0;
        if !revalidate(&mut sh.1, from, generation) {
            sh.1.clear();
        }
        sh.0 = generation;
    }
    let (start, end, _) = run;
    sh.1.retain(|r| r.1 <= start || end <= r.0);
    if sh.1.len() >= SHARED_RUNS_MAX {
        sh.1.clear();
    }
    let i = sh.1.partition_point(|r| r.0 < start);
    sh.1.insert(i, run);
}

// ---------------------------------------------------------------------------
// Readability of guest memory per 64 KiB granule (R2): kept under the MEM
// lock at every change of the mapping table (`MemState::rg_update`) and read
// without it (`rg_readable`). A granule's `ok` bit: it lies in one usable
// mapping (not reserved, some protection: `readable_span`'s rule); `mixed`:
// part of it is usable, or several mappings share it. Nearly every mapping is 64 KiB aligned, so the
// recording threads' readability checks need no lock, cache or walk of the
// table; mixed granules go the earlier way.
// ---------------------------------------------------------------------------

const RG_SHIFT: u32 = 16;
const RG_GRAN: u64 = 1 << RG_SHIFT;
const RG_LEAF_SHIFT: u32 = 30;
const RG_LEAF_GRANULES: usize = 1 << (RG_LEAF_SHIFT - RG_SHIFT);
const RG_LEAF_WORDS: usize = RG_LEAF_GRANULES / 64;
const RG_LEAVES: usize = (GUEST_END >> RG_LEAF_SHIFT) as usize;

struct RgLeaf {
    ok: [std::sync::atomic::AtomicU64; RG_LEAF_WORDS],
    mixed: [std::sync::atomic::AtomicU64; RG_LEAF_WORDS],
}

static RG: [std::sync::atomic::AtomicPtr<RgLeaf>; RG_LEAVES] = [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; RG_LEAVES];

/// Sets granules [g0, g1) to (`ok`, `mixed`) (under the MEM lock). Leaves are
/// made only to hold set bits: a missing leaf reads as nothing usable.
fn rg_set_range(g0: u64, g1: u64, ok: bool, mixed: bool) {
    use std::sync::atomic::Ordering;
    let per = RG_LEAF_GRANULES as u64;
    let mut g = g0;
    while g < g1 {
        let li = (g / per) as usize;
        let lend = ((g / per + 1) * per).min(g1);
        if li >= RG_LEAVES {
            return;
        }
        let mut p = RG[li].load(Ordering::Acquire);
        if p.is_null() {
            if !ok && !mixed {
                g = lend;
                continue;
            }
            let leaf = Box::new(RgLeaf { ok: [const { std::sync::atomic::AtomicU64::new(0) }; RG_LEAF_WORDS], mixed: [const { std::sync::atomic::AtomicU64::new(0) }; RG_LEAF_WORDS] });
            p = Box::into_raw(leaf);
            RG[li].store(p, Ordering::Release);
        }
        let leaf = unsafe { &*p };
        let mut i = (g % per) as usize;
        let iend = (lend - (g / per) * per) as usize;
        while i < iend {
            let w = i / 64;
            let b0 = i % 64;
            let n = (iend - i).min(64 - b0);
            let m = if n == 64 { u64::MAX } else { ((1u64 << n) - 1) << b0 };
            if ok {
                leaf.ok[w].fetch_or(m, Ordering::AcqRel);
            } else {
                leaf.ok[w].fetch_and(!m, Ordering::AcqRel);
            }
            if mixed {
                leaf.mixed[w].fetch_or(m, Ordering::AcqRel);
            } else {
                leaf.mixed[w].fetch_and(!m, Ordering::AcqRel);
            }
            i += n;
        }
        g = lend;
    }
}

/// Usable granules over [start, end) made mixed at once (before an
/// unmapping or a protection change: readers go the earlier way, through the
/// table's lock, until the update after the change sets what holds then; a
/// change that fails between leaves them so).
fn rg_clear(start: u64, end: u64) {
    use std::sync::atomic::Ordering;
    if end <= start {
        return;
    }
    let per = RG_LEAF_GRANULES as u64;
    let (g0, g1) = (start >> RG_SHIFT, end.saturating_add(RG_GRAN - 1) >> RG_SHIFT);
    let mut g = g0;
    while g < g1 {
        let li = (g / per) as usize;
        let lend = ((g / per + 1) * per).min(g1);
        if li >= RG_LEAVES {
            return;
        }
        let p = RG[li].load(Ordering::Acquire);
        if !p.is_null() {
            let leaf = unsafe { &*p };
            let mut i = (g % per) as usize;
            let iend = (lend - (g / per) * per) as usize;
            while i < iend {
                let w = i / 64;
                let b0 = i % 64;
                let n = (iend - i).min(64 - b0);
                let m = if n == 64 { u64::MAX } else { ((1u64 << n) - 1) << b0 };
                let ok = leaf.ok[w].load(Ordering::Acquire) & m;
                if ok != 0 {
                    leaf.mixed[w].fetch_or(ok, Ordering::AcqRel);
                    leaf.ok[w].fetch_and(!ok, Ordering::AcqRel);
                }
                i += n;
            }
        }
        g = lend;
    }
}

/// Whether guest [a, a + len) is accessible by the readability map: Some
/// when it decides (every granule usable, or one with nothing usable), None
/// when a granule is mixed or the range lies outside the guest span (then
/// `readable_span` decides).
#[inline]
pub fn rg_readable(a: u64, len: u64) -> Option<bool> {
    use std::sync::atomic::Ordering;
    let end = a.checked_add(len.max(1))?;
    if a < GUEST_BASE || end > GUEST_END {
        return None;
    }
    let (g0, g1) = (a >> RG_SHIFT, (end - 1) >> RG_SHIFT);
    let mut mixed = false;
    let per = RG_LEAF_GRANULES as u64;
    let mut g = g0;
    while g <= g1 {
        let p = RG[(g / per) as usize].load(Ordering::Acquire);
        if p.is_null() {
            return Some(false);
        }
        let leaf = unsafe { &*p };
        let i = (g % per) as usize;
        let (w, b) = (i / 64, 1u64 << (i % 64));
        if leaf.ok[w].load(Ordering::Acquire) & b == 0 {
            if leaf.mixed[w].load(Ordering::Acquire) & b == 0 {
                return Some(false);
            }
            mixed = true;
        }
        g += 1;
    }
    if mixed {
        None
    } else {
        Some(true)
    }
}

impl MemState {
    /// The readability map's granules over [start, end) made again from the
    /// table (under the MEM lock, after a change).
    fn rg_update(&self, start: u64, end: u64) {
        if end <= start {
            return;
        }
        let usable = |v: &Vma| v.kind != VmaKind::Reserved && v.prot != 0;
        let g1 = end.saturating_add(RG_GRAN - 1) >> RG_SHIFT;
        let mut g = start >> RG_SHIFT;
        while g < g1 {
            let gs = g << RG_SHIFT;
            let ge = gs + RG_GRAN;
            match self.find(gs) {
                // Granules wholly inside one mapping: by its kind.
                Some(v) if v.end() >= ge => {
                    let last = (v.end() >> RG_SHIFT).min(g1).max(g + 1);
                    rg_set_range(g, last, usable(v), false);
                    g = last;
                    continue;
                }
                // Granules wholly inside a gap: nothing usable.
                None => {
                    let next = self.vmas.range(gs..).next().map(|(&k, _)| k).unwrap_or(u64::MAX);
                    if next >= ge {
                        let last = (next >> RG_SHIFT).min(g1).max(g + 1);
                        rg_set_range(g, last, false, false);
                        g = last;
                        continue;
                    }
                }
                _ => {}
            }
            // A granule shared by several mappings or a gap: mixed when any
            // piece is usable.
            let (mut any_ok, mut any_bad) = (false, false);
            let mut p = gs;
            while p < ge {
                match self.find(p) {
                    Some(v) => {
                        if usable(v) {
                            any_ok = true;
                        } else {
                            any_bad = true;
                        }
                        p = v.end();
                    }
                    None => {
                        any_bad = true;
                        p = self.vmas.range(p..).next().map(|(&k, _)| k).unwrap_or(ge).max(p + 1);
                    }
                }
            }
            let _ = any_bad;
            rg_set_range(g, g + 1, false, any_ok);
            g += 1;
        }
    }
}

thread_local! {
    /// This thread's recently confirmed runs: [start, end) and whether they
    /// are readable (unmapped gaps are kept too: descriptors of unbound
    /// resources point there again and again), sorted by start and
    /// disjoint; valid for one MAP_GEN value (`revalidate` carries them
    /// over changes elsewhere).
    static READABLE: std::cell::RefCell<(u64, Vec<(u64, u64, bool)>)> = const { std::cell::RefCell::new((u64::MAX, Vec::new())) };
}

/// The run of adjacent accessible mappings containing `a` as [start, end)
/// (at most 64 mappings either side), from a per-thread cache when the
/// mappings have not changed since (the mapping table's lock is shared with the game's threads).
pub fn readable_span(a: u64) -> Option<(u64, u64)> {
    let (s, e, ok) = span_at(a);
    ok.then_some((s, e))
}

/// The run of adjacent mappings like the one at `a` (accessible, or else that mapping or the gap
/// between two alone) as [start, end), and whether it is accessible (`readable_span`).
pub fn span_at(a: u64) -> (u64, u64, bool) {
    let generation = MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
    let hit = READABLE.with(|c| {
        let mut c = c.borrow_mut();
        if c.0 != generation {
            let from = c.0;
            if !revalidate(&mut c.1, from, generation) {
                c.1.clear();
            }
            c.0 = generation;
        }
        let i = c.1.partition_point(|r| r.0 <= a);
        i.checked_sub(1).map(|i| c.1[i]).filter(|r| a < r.1)
    });
    if let Some(run) = hit {
        return run;
    }
    let found = shared_run(a, generation);
    let (start, end, ok) = found.unwrap_or_else(|| {
        let st = MEM.lock();
        // (Unchanged while the lock is held: changes bump it inside.)
        let now = MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
        let usable = |v: &Vma| v.kind != VmaKind::Reserved && v.prot != 0;
        let run = match st.find(a) {
            Some(v) if usable(v) => {
                let (mut start, mut end) = (v.start, v.end());
                for _ in 0..64 {
                    match st.vmas.range(..start).next_back().map(|(_, p)| p).filter(|p| p.end() == start && usable(p)) {
                        Some(p) => start = p.start,
                        None => break,
                    }
                }
                for _ in 0..64 {
                    match st.vmas.get(&end).filter(|p| usable(p)) {
                        Some(p) => end = p.end(),
                        None => break,
                    }
                }
                (start, end, true)
            }
            // Reserved or inaccessible: that mapping.
            Some(v) => (v.start, v.end(), false),
            // Between mappings: the gap.
            None => {
                let lo = st.vmas.range(..=a).next_back().map(|(_, p)| p.end()).filter(|&e| e <= a).unwrap_or(a);
                let hi = st.vmas.range(a..).next().map(|(&k, _)| k).filter(|&k| k > a).unwrap_or(a + 1);
                (lo, hi, false)
            }
        };
        share_run(run, now);
        run
    });
    READABLE.with(|c| {
        let mut c = c.borrow_mut();
        if c.0 != generation {
            c.0 = generation;
            c.1.clear();
        }
        // Newer runs replace the ones they overlap.
        c.1.retain(|r| r.1 <= start || end <= r.0);
        let mut i = c.1.partition_point(|r| r.0 < start);
        if c.1.len() >= READABLE_RUNS {
            c.1.clear();
            i = 0;
        }
        c.1.insert(i, (start, end, ok));
    });
    (start, end, ok)
}

/// Whether guest [a, a+len) is accessible (`readable_span`, else `mapped`).
pub fn readable(a: u64, len: u64) -> bool {
    // (The map's "readable" stands; any other answer goes the table's way, which waits for a change in progress.)
    if rg_readable(a, len) == Some(true) {
        return true;
    }
    let end = a.saturating_add(len.max(1));
    match readable_span(a) {
        Some((_, e)) if end <= e => true,
        Some(_) => mapped(a, len),
        None => false,
    }
}

/// Whether guest [a, a+len) is covered by accessible mappings (from the
/// mapping table: VirtualQuery walks page tables and is very slow on the
/// title's multi-GiB mappings).
pub fn mapped(a: u64, len: u64) -> bool {
    let st = MEM.lock();
    let end = a.saturating_add(len.max(1));
    let mut p = a;
    while p < end {
        match st.find(p) {
            Some(v) if v.kind != VmaKind::Reserved && v.prot != 0 => p = v.end(),
            _ => return false,
        }
    }
    true
}

/// Whether the mapping table holds [a, a+len) in mappings whose host pages
/// are committed and readable (`win_prot` not PAGE_NOACCESS): what
/// `os_readable` asks the operating system, from the table (bulk readers
/// under `GUEST_READERS` use it from before the lock: `table_view_held`).
pub fn host_readable(a: u64, len: u64) -> bool {
    use windows_sys::Win32::System::Memory::PAGE_NOACCESS;
    let st = MEM.lock();
    let end = a.saturating_add(len.max(1));
    let mut p = a;
    while p < end {
        match st.find(p) {
            Some(v) if v.kind != VmaKind::Reserved && win_prot(v.prot) != PAGE_NOACCESS => p = v.end(),
            _ => return false,
        }
    }
    true
}

pub static MEM: Mutex<MemState> = Mutex::new(MemState {
    vmas: BTreeMap::new(),
    dmem: BTreeMap::new(),
    flexible_used: 0,
    internal_cursor: INTERNAL_BASE,
});

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemError {
    NoSpace,
    Invalid,
    Busy,
    HostFailure(u32),
}

pub fn align_up(v: u64, a: u64) -> u64 {
    if a <= 1 { v } else { (v + a - 1) & !(a - 1) }
}
pub fn align_down(v: u64, a: u64) -> u64 {
    if a <= 1 { v } else { v & !(a - 1) }
}

pub fn win_prot(prot: u32) -> u32 {
    let cpu = prot & 7;
    let gpu_rw = prot & (PROT_GPU_READ | PROT_GPU_WRITE) != 0;
    let exec = cpu & PROT_CPU_EXEC != 0;
    let write = cpu & PROT_CPU_WRITE != 0 || gpu_rw;
    let read = cpu != 0 || gpu_rw;
    match (read, write, exec) {
        (_, true, true) => PAGE_EXECUTE_READWRITE,
        (_, false, true) => PAGE_EXECUTE_READ,
        (_, true, false) => PAGE_READWRITE,
        (true, false, false) => PAGE_READONLY,
        (false, false, false) => PAGE_NOACCESS,
    }
}

fn last_error() -> u32 {
    unsafe { windows_sys::Win32::Foundation::GetLastError() }
}

static RESERVED_EARLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether environment variable `name` (ASCII) equals `value`, read without
/// allocating (the heap may not be set up yet).
pub fn env_is(name: &str, value: &str) -> bool {
    use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
    let mut n = [0u16; 64];
    if name.len() >= n.len() {
        return false;
    }
    for (d, c) in n.iter_mut().zip(name.bytes()) {
        *d = c as u16;
    }
    let mut buf = [0u16; 64];
    let len = unsafe { GetEnvironmentVariableW(n.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) } as usize;
    len == value.len() && buf[..len].iter().zip(value.bytes()).all(|(&a, b)| a == b as u16)
}

/// Reserves the whole guest range once, allocating nothing: called by
/// `reserve_guest_range` at the start of `main` and by the first heap
/// allocation should one come earlier (`heap`).
pub fn reserve_guest_range_early() {
    if RESERVED_EARLY.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    // (Something taking part of the range while the process starts may let go of it soon, e.g.
    // a module another program puts into every process, in its own setup: the first call tries
    // again for up to a second (issue #15, 2026-11-25: a player's every shader preparation ended
    // at status 10). Here, at the first allocation and before the heap is chosen: a retry after
    // it would meet the heap's own memory, mimalloc's segments are hinted into 2-6 TiB (the
    // review of 2026-11-25). Sleeping allocates nothing.)
    static TRIED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let tries = if TRIED.swap(true, std::sync::atomic::Ordering::AcqRel) { 1 } else { 11 };
    for i in 0..tries {
        if i > 0 {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        reserve_guest_range_once();
        if RESERVED_EARLY.load(std::sync::atomic::Ordering::Acquire) {
            sim_hook();
            cuda_guard_start();
            return;
        }
    }
}

/// CUDA's window (FINDINGS.md 2026-12-01 "CUDA's window"): NVIDIA's driver starts CUDA inside
/// vkCreateDevice when VK_NVX_binary_import is on (DLSS needs it, so every start on an NVIDIA card
/// with DLSS installed), and CUDA takes a block of at least 4 GiB on a 4 GiB boundary at or above
/// 8 GiB, or the driver ends the process inside vkCreateDevice. The guest range takes 16 GiB to
/// 8 TiB, and the process's other memory fills the address space bottom-up (the heap's segments,
/// hinted into the guest range, land low too), so only [8, 12) and [12, 16) GiB can hold that
/// block, and on a player's laptop both were taken by the device's creation (every start ended
/// there, with RivaTuner's layer on the stack). The window is reserved at the start beside the
/// guest range, so nothing else of the process lands in it, and opened only around the calls that
/// start CUDA (`with_cuda_window`), until CUDA's block is there. With it a spare of up to 2 GiB
/// below 8 GiB: the driver reserves ~1 GiB bottom-up inside vkCreateDevice before CUDA's block,
/// which went into the window when nothing below 8 GiB was free (`DS_SIM_LOW_VA=16`: CUDA then
/// took [12, 16) GiB); released with the window, the spare takes it instead.
const CUDA_LO: u64 = 0x2_0000_0000; // 8 GiB
const CUDA_HI: u64 = GUEST_BASE; // 16 GiB
const CUDA_BLOCK: u64 = 0x1_0000_0000; // 4 GiB
const CUDA_SPARE: u64 = 0x8000_0000; // 2 GiB
/// The guard's pieces (base, size), kept without allocating: the window's free runs, then the
/// spare.
const CUDA_PIECES: usize = 16;
static CUDA_GUARD: [std::sync::atomic::AtomicU64; 2 * CUDA_PIECES] = [const { std::sync::atomic::AtomicU64::new(0) }; 2 * CUDA_PIECES];
static CUDA_GUARD_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// The guard was made at the start (the bytes it held then: `CUDA_AT_START`).
static CUDA_MADE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static CUDA_AT_START: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// CUDA's block is there: the window is the process's like any other memory from then on.
static CUDA_DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `DS_SIM_HOOK=1` (tests): something where RivaTuner's DLL lies in every program it looks at, before anything of ours: `RTSSHooks64.dll` can only be loaded at 6 GiB, which cuts what is free below 8 GiB in two.
fn sim_hook() {
    if env_is("DS_SIM_HOOK", "1") {
        // SAFETY: a reservation of its own; where something is already it changes nothing.
        unsafe { VirtualAlloc(0x1_8000_0000u64 as _, 0x26_f000, MEM_RESERVE, PAGE_NOACCESS) };
    }
}

/// What lies below the guest range and in the first 2 GiB of what is free above it, in pieces of 32 MiB or more, each with what it is; free stretches too.
pub fn low_map() -> String {
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let mut out = String::new();
    let (mut a, mut free) = (0x1_0000u64, 0u64);
    while a < GUEST_BASE {
        // SAFETY: plain query.
        let mut i: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(a as _, &mut i, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let (start, mut end) = (i.BaseAddress as u64, i.BaseAddress as u64 + i.RegionSize as u64);
        if i.State == MEM_FREE {
            free += end.min(GUEST_BASE) - start;
        } else {
            // (All of one allocation as one.)
            loop {
                let mut n: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                if unsafe { VirtualQuery(end as _, &mut n, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 || n.State == MEM_FREE || n.AllocationBase != i.AllocationBase {
                    break;
                }
                end = n.BaseAddress as u64 + n.RegionSize as u64;
            }
        }
        if end - start >= 32 << 20 || i.State != MEM_FREE && i.Type == MEM_IMAGE {
            let what = match (i.State == MEM_FREE, i.Type) {
                (true, _) => "free".to_string(),
                (_, MEM_IMAGE) => format!("module{}", file_there(start, i.Type)),
                (_, MEM_MAPPED) => "mapped".to_string(),
                _ => "taken".to_string(),
            };
            out += &format!(" {:.3}+{:.3} {what};", gib(start), gib(end - start));
        }
        a = end.max(a + 0x1000);
    }
    format!("{:.2} GiB free below 16;{out}", gib(free))
}

/// The guard, once, beside the guest range (`reserve_guest_range_early`). Allocates nothing.
fn cuda_guard_start() {
    if CUDA_MADE.swap(true, std::sync::atomic::Ordering::AcqRel) {
        return;
    }
    CUDA_AT_START.store(cuda_guard_make(), std::sync::atomic::Ordering::Relaxed);
}

/// Reserves the window's free runs and the spare (at most `CUDA_PIECES` pieces): the window's
/// bytes held. Allocates nothing.
fn cuda_guard_make() -> u64 {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    let query = |a: u64| {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        (unsafe { VirtualQuery(a as _, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } != 0).then(|| (info.BaseAddress as u64, info.BaseAddress as u64 + info.RegionSize as u64, info.State == MEM_FREE))
    };
    let mut n = CUDA_GUARD_N.load(Relaxed);
    let keep = |s: u64, len: u64, n: &mut usize| {
        if *n < CUDA_PIECES && len > 0 && !unsafe { VirtualAlloc(s as _, len as usize, MEM_RESERVE, PAGE_NOACCESS) }.is_null() {
            CUDA_GUARD[2 * *n].store(s, Relaxed);
            CUDA_GUARD[2 * *n + 1].store(len, Relaxed);
            *n += 1;
            return len;
        }
        0
    };
    let mut total = 0;
    let mut a = CUDA_LO;
    while a < CUDA_HI {
        let Some((start, end, free)) = query(a) else { break };
        if free {
            // (Free runs start and end on the 64 KiB allocation granularity.)
            let (s, e) = (start.max(CUDA_LO), end.min(CUDA_HI));
            total += keep(s, e - s, &mut n);
        }
        a = end.max(a + 0x1_0000);
    }
    // The spare: the top of the largest free run in [4, 8) GiB, up to `CUDA_SPARE` of it (the low
    // 4 GiB left alone: some software needs addresses there).
    let (mut best, mut top) = (0u64, 0u64);
    let mut a = 0x1_0000_0000;
    while a < CUDA_LO {
        let Some((start, end, free)) = query(a) else { break };
        let (s, e) = (start.max(0x1_0000_0000), end.min(CUDA_LO));
        if free && e - s > best {
            (best, top) = (e - s, e);
        }
        a = end.max(a + 0x1_0000);
    }
    let len = best.min(CUDA_SPARE);
    keep(top - len, len, &mut n);
    CUDA_GUARD_N.store(n, Release);
    total
}

/// Releases the guard's pieces.
fn cuda_guard_drop() {
    use std::sync::atomic::Ordering::{AcqRel, Relaxed};
    let n = CUDA_GUARD_N.swap(0, AcqRel);
    for i in 0..n {
        unsafe { VirtualFree(CUDA_GUARD[2 * i].load(Relaxed) as _, 0, MEM_RELEASE) };
    }
}

/// CUDA's block once it is there: a reservation of 4 GiB or more starting on a 4 GiB boundary of
/// the window (its base and size; asked while the guard's own pieces are released).
fn cuda_block() -> Option<(u64, u64)> {
    let query = |a: u64| {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        (unsafe { VirtualQuery(a as _, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } != 0).then_some(info)
    };
    let mut b = CUDA_LO;
    while b < CUDA_HI {
        if let Some(info) = query(b).filter(|i| i.State != MEM_FREE && i.AllocationBase as u64 == b) {
            // (Its size: its regions' together, parts of it may be committed.)
            let mut end = info.BaseAddress as u64 + info.RegionSize as u64;
            while let Some(i) = query(end).filter(|i| i.State != MEM_FREE && i.AllocationBase as u64 == b) {
                end = i.BaseAddress as u64 + i.RegionSize as u64;
            }
            if end - b >= CUDA_BLOCK {
                return Some((b, end - b));
            }
        }
        b += CUDA_BLOCK;
    }
    None
}

/// Runs `f`, a call that may start CUDA (the game's vkCreateDevice with DLSS's extensions; NGX's
/// start on a driver that would start CUDA later), with CUDA's window free (`CUDA_LO`), and keeps
/// the window again afterwards unless CUDA's block is there by then. Once it is, a plain call.
pub fn with_cuda_window<R>(why: &str, f: impl FnOnce() -> R) -> R {
    use std::sync::atomic::Ordering::{Acquire, Release};
    static LOCK: Mutex<()> = Mutex::new(());
    let _l = LOCK.lock();
    if CUDA_DONE.load(Acquire) || !CUDA_MADE.load(Acquire) {
        return f();
    }
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let (below, _, _) = free_in(0x1_0000, CUDA_LO);
    let spare = {
        use std::sync::atomic::Ordering::Relaxed;
        let n = CUDA_GUARD_N.load(Relaxed);
        (0..n).map(|i| (CUDA_GUARD[2 * i].load(Relaxed), CUDA_GUARD[2 * i + 1].load(Relaxed))).find(|&(s, _)| s < CUDA_LO).map_or(0, |(_, len)| len)
    };
    if env_is("DS_VA_MAP", "1") {
        crate::info!("va: before: {}", low_map());
    }
    cuda_guard_drop();
    let r = f();
    if env_is("DS_VA_MAP", "1") {
        crate::info!("va: after: {}", low_map());
    }
    match cuda_block() {
        Some((b, n)) => {
            CUDA_DONE.store(true, Release);
            crate::info!(
                "address space: CUDA's block {b:#x}+{:.2} GiB made in {why} (its 8-16 GiB window kept free since the start; below 8 GiB {:.2} GiB free then and a spare of {:.2} GiB for the call's own memory)",
                gib(n),
                gib(below),
                gib(spare)
            );
        }
        None => {
            let back = cuda_guard_make();
            crate::debug!("address space: no CUDA block after {why}: its window kept again ({:.2} GiB)", gib(back));
        }
    }
    r
}

/// The address space at the start (`note_address_space`): CUDA's window's guard.
fn cuda_note() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    if !CUDA_MADE.load(Relaxed) {
        return String::new();
    }
    let held = CUDA_AT_START.load(Relaxed);
    format!(
        "; the 8-16 GiB window CUDA needs (DLSS) kept free until the GPU starts it: {:.2} GiB of it{}",
        held as f64 / (1u64 << 30) as f64,
        if held == CUDA_HI - CUDA_LO { "" } else { " (the rest held before the start)" }
    )
}

/// Whether the guest range is reserved (`reserve_guest_range_early`): the heap uses Windows'
/// own when it is not, so a failed start's report names only what really holds the range.
pub fn guest_range_reserved() -> bool {
    RESERVED_EARLY.load(std::sync::atomic::Ordering::Acquire)
}

/// One attempt at the whole range (`reserve_guest_range_early`). Where other memory of this process sits in it already, around that
/// (`sections::holes`).
fn reserve_guest_range_once() {
    let size = GUEST_END - GUEST_BASE;
    // (`DS_SIM_OCCUPIED`, a test: part of the range taken first, as another program's module or Windows' own threads' stacks took part of
    // it on players' PCs (issue #15): `1` 64 KiB at 16.25 GiB, `0x<address>` 64 KiB there, both worked around; `big` 8 GiB, more than is
    // left out: the start ends with status 10, naming the region.)
    let sim = if env_is("DS_SIM_OCCUPIED", "1") {
        Some((GUEST_BASE + 0x1000_0000, 0x1_0000u64))
    } else if env_is("DS_SIM_OCCUPIED", "big") {
        Some((GUEST_BASE + 0x1000_0000, 8u64 << 30))
    } else {
        env_hex("DS_SIM_OCCUPIED").filter(|a| (GUEST_BASE..GUEST_END - 0x1_0000).contains(a)).map(|a| (a & !0xFFFF, 0x1_0000u64))
    };
    static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if let Some((a, n)) = sim.filter(|_| !ONCE.swap(true, std::sync::atomic::Ordering::AcqRel)) {
        unsafe { VirtualAlloc(a as _, n as usize, MEM_RESERVE, PAGE_NOACCESS) };
        sim_module();
    }
    if crate::sections::reserve(GUEST_BASE, size, DMEM_SIZE, ANON_SIZE, MODULE_BASE..MODULE_BASE + MODULE_SPAN).is_ok() {
        RESERVED_EARLY.store(true, std::sync::atomic::Ordering::Release);
    }
}

/// The main module's fixed place (`MODULE_BASE`, its image and trampolines): held by something else, the start fails, naming it.
const MODULE_SPAN: u64 = 256 << 20;
/// The map's name for a part of the range left out (`map` never replaces one).
const HOST_HOLE_NAME: &str = "held by the host at the start";

/// The parts of the range other memory of this process held at the start, once the log exists: logged with what sat in them, and entered
/// in the map as taken, so no mapping is placed there.
pub fn note_host_holes() {
    let (holes, held) = crate::sections::holes();
    if holes.is_empty() {
        return;
    }
    let held: Vec<String> = held
        .iter()
        .map(|&(b, z, t)| {
            let kind = match t {
                MEM_IMAGE => "a module",
                MEM_MAPPED => "a mapped file",
                _ => "private memory",
            };
            format!("{b:#x}+{z:#x} {kind}{}", file_there(b, t))
        })
        .collect();
    let list: Vec<String> = holes.iter().map(|&(s, z)| format!("{s:#x}+{z:#x}")).collect();
    crate::info!("mem: the game's addresses are reserved around what other memory of this process held at the start: left out {}; held there: {}", list.join(", "), held.join("; "));
    let mut st = MEM.lock();
    for &(s, z) in &holes {
        st.vmas.insert(s, Vma { start: s, size: z, kind: VmaKind::Reserved, prot: 0, phys: 0, mtype: 0, name: HOST_HOLE_NAME.to_string(), slots: 0, off: 0, born: 0 });
    }
}

/// The file behind memory of type `t` at `b` (it names the program that put it there), after a space; nothing for private memory.
fn file_there(b: u64, t: u32) -> String {
    let mut name = [0u16; 512];
    let len = if t == MEM_IMAGE || t == MEM_MAPPED {
        unsafe { windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW(windows_sys::Win32::System::Threading::GetCurrentProcess(), b as _, name.as_mut_ptr(), name.len() as u32) as usize }
    } else {
        0
    };
    if len > 0 { format!(" {}", users_folder_hidden(&crate::log::redact(&String::from_utf16_lossy(&name[..len.min(name.len())])))) } else { String::new() }
}

/// `DS_SIM_LOW_VA=<GiB>` (a test, 1-64): that much address space reserved bottom-up in 64 MiB
/// pieces right after the guest range, as the process's own growth before its Vulkan device takes
/// it on some PCs (the heap's segments, hinted into the guest range, land low; other modules and
/// drivers add theirs): on a player's laptop the 8-16 GiB window CUDA needs was full by the
/// device's creation, and NVIDIA's driver ended the process inside vkCreateDevice (FINDINGS.md
/// 2026-12-01 "CUDA's window"). [GiB asked, bytes placed below 16 GiB, bytes placed above.]
static SIM_LOW_VA: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// `DS_SIM_LOW_VA` (`SIM_LOW_VA`). Allocates nothing.
fn sim_low_va() {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(gib) = env_u32("DS_SIM_LOW_VA").filter(|g| (1..=64).contains(g)) else { return };
    let want = (gib as u64) << 30;
    let piece = 64u64 << 20;
    let (mut low, mut high) = (0u64, 0u64);
    while low + high < want {
        let p = unsafe { VirtualAlloc(std::ptr::null(), piece as usize, MEM_RESERVE, PAGE_NOACCESS) };
        if p.is_null() {
            break;
        }
        if (p as u64) < GUEST_BASE {
            low += piece;
        } else {
            high += piece;
        }
    }
    SIM_LOW_VA[0].store(gib as u64, Relaxed);
    SIM_LOW_VA[1].store(low, Relaxed);
    SIM_LOW_VA[2].store(high, Relaxed);
}

/// Free address space in [lo, hi): (bytes, the largest run's size and base).
fn free_in(lo: u64, hi: u64) -> (u64, u64, u64) {
    let (mut total, mut big, mut at) = (0u64, 0u64, 0u64);
    let mut a = lo;
    while a < hi {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(a as _, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let (start, end) = (info.BaseAddress as u64, info.BaseAddress as u64 + info.RegionSize as u64);
        if info.State == MEM_FREE {
            let (s, e) = (start.max(lo), end.min(hi));
            total += e - s;
            if e - s > big {
                (big, at) = (e - s, s);
            }
        }
        a = end.max(a + 0x1_0000);
    }
    (total, big, at)
}

/// The address space below the guest range, once the log exists (with `DS_SIM_LOW_VA`'s pieces).
pub fn note_address_space() {
    use std::sync::atomic::Ordering::Relaxed;
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let (low, big, at) = free_in(0x1_0000, GUEST_BASE);
    let sim = SIM_LOW_VA[0].load(Relaxed);
    let sim = if sim == 0 {
        String::new()
    } else {
        format!(" (`DS_SIM_LOW_VA={sim}`: {:.2} GiB taken below 16 GiB, {:.2} GiB above the guest range)", gib(SIM_LOW_VA[1].load(Relaxed)), gib(SIM_LOW_VA[2].load(Relaxed)))
    };
    crate::info!("address space: {:.2} GiB free below 16 GiB, the largest run {:.2} GiB at {at:#x}{sim}{}", gib(low), gib(big), cuda_note());
}

/// The process's committed memory by area (issue #38: players ran out of commit with 40-44 GB of it
/// the game's, and the log said nothing of where it went): Windows' private usage and working set,
/// then the committed pages by kind and place: private ones inside the guest range, below it and
/// above it (the heap's segments, the drivers' and the port's own allocations), mapped sections and
/// modules. A line every two minutes (`start_commit_census`) and in the end's summary.
pub fn commit_census() -> String {
    use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let t0 = std::time::Instant::now();
    let (mut guest, mut low, mut high, mut mapped, mut image, mut regions) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    // (Outside the guest range, the write-combined part: the graphics driver's, which grew with
    // the video memory in the census of 2026-12-06: told apart so each census says it.)
    let mut wc = 0u64;
    // (`DS_MEM_TOP=1`, diagnosis: the largest committed allocations outside the guest range, by
    // their allocation base: (committed bytes, regions, the protections seen).)
    let top_wanted = env_is("DS_MEM_TOP", "1");
    let mut by_base: std::collections::HashMap<u64, (u64, u32, u32)> = std::collections::HashMap::new();
    let mut a: u64 = 0x1_0000;
    let top: u64 = 0x7FFF_FFFE_0000;
    while a < top {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(a as _, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let (start, size) = (info.BaseAddress as u64, info.RegionSize as u64);
        regions += 1;
        if info.State == MEM_COMMIT {
            if top_wanted && !(GUEST_BASE..GUEST_END).contains(&start) && info.Type != MEM_IMAGE {
                let e = by_base.entry(info.AllocationBase as u64).or_insert((0, 0, 0));
                e.0 += size;
                e.1 += 1;
                e.2 |= info.Protect;
            }
            if info.Type == MEM_PRIVATE && !(GUEST_BASE..GUEST_END).contains(&start) && info.Protect & 0x400 != 0 {
                wc += size;
            }
            match info.Type {
                MEM_PRIVATE if (GUEST_BASE..GUEST_END).contains(&start) => guest += size,
                MEM_PRIVATE if start < GUEST_BASE => low += size,
                MEM_PRIVATE => high += size,
                MEM_MAPPED => mapped += size,
                _ => image += size,
            }
        }
        a = (start + size).max(a + 0x1000);
    }
    let mut c: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
    c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut c as *mut PROCESS_MEMORY_COUNTERS_EX as *mut PROCESS_MEMORY_COUNTERS, c.cb) } != 0;
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let top = if top_wanted {
        let mut v: Vec<(u64, (u64, u32, u32))> = by_base.into_iter().collect();
        v.sort_by(|a, b| b.1.0.cmp(&a.1.0));
        let n = v.len();
        let shown: Vec<String> = v.iter().take(16).map(|(b, (c, r, p))| format!("{b:#x} {:.0} MiB ({r} regions, protect {p:#x})", *c as f64 / (1u64 << 20) as f64)).collect();
        let small: u64 = v.iter().filter(|(_, (c, _, _))| *c < (16 << 20)).map(|(_, (c, _, _))| *c).sum();
        format!("; largest of {n} allocations outside the guest range: {}; those under 16 MiB {:.2} GiB together", shown.join(", "), gib(small))
    } else {
        String::new()
    };
    format!(
        "memory: private commit {:.2} GiB, working set {:.2} GiB (Windows); committed: guest range {:.2} GiB, below it {:.2}, above it {:.2} (write-combined {:.2} of those two), mapped sections {:.2}, modules {:.2} ({regions} regions, {} ms){top}",
        if ok { gib(c.PrivateUsage as u64) } else { f64::NAN },
        if ok { gib(c.WorkingSetSize as u64) } else { f64::NAN },
        gib(guest),
        gib(low),
        gib(high),
        gib(wc),
        gib(mapped),
        gib(image),
        t0.elapsed().as_millis()
    )
}

/// How many bytes of [start, start + size), whole pages, lie in the PC's memory as this process sees it.
pub fn resident(start: u64, size: u64) -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{PSAPI_WORKING_SET_EX_INFORMATION, QueryWorkingSetEx};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut n = 0u64;
    let mut l: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = Vec::with_capacity(1 << 16);
    let mut at = start;
    while at < start + size {
        l.clear();
        while at < start + size && l.len() < 1 << 16 {
            // SAFETY: plain data, all zeros is a value of it.
            let mut p: PSAPI_WORKING_SET_EX_INFORMATION = unsafe { std::mem::zeroed() };
            p.VirtualAddress = at as *mut _;
            l.push(p);
            at += 0x1000;
        }
        // SAFETY: the list is as long as said.
        if unsafe { QueryWorkingSetEx(GetCurrentProcess(), l.as_mut_ptr() as *mut _, (l.len() * std::mem::size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32) } != 0 {
            // SAFETY: the flags are a number in every form of the union.
            n += l.iter().filter(|p| unsafe { p.VirtualAttributes.Flags } & 1 != 0).count() as u64;
        }
    }
    n << 12
}

/// The game's areas by name: how many MiB each has mapped, and how many of them lie in the PC's memory now. With `after`, the program's pages are put out of its working set first and counted again that
/// many seconds later: what the game (and the port) really touches meanwhile. (`dsport-control: areas [seconds]`.)
pub fn areas(after: Option<u64>) -> String {
    use windows_sys::Win32::System::ProcessStatus::EmptyWorkingSet;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let all: Vec<(u64, u64, String)> = MEM.lock().vmas.values().filter(|v| v.kind != VmaKind::Reserved && v.prot != 0).map(|v| (v.start, v.size, format!("{:?} {}", v.kind, v.name))).collect();
    let count = || -> std::collections::BTreeMap<String, (u64, u64)> {
        let mut m = std::collections::BTreeMap::new();
        for (start, size, name) in &all {
            let e: &mut (u64, u64) = m.entry(name.clone()).or_default();
            e.0 += size;
            e.1 += resident(*start, *size);
        }
        m
    };
    let now = count();
    // (Pages that hold nothing but zeros: nobody has used them yet.)
    let mut empty = std::collections::BTreeMap::<String, u64>::new();
    let mut each: Vec<(u64, u64, u64, u64)> = Vec::new();
    for (start, size, name) in all.iter().filter(|x| x.2.starts_with("Direct") || x.2.starts_with("Flexible")) {
        let mut at = *start;
        let (mut none, mut whole) = (0u64, 0u64);
        while at < start + size {
            let n = (start + size - at).min(1 << 20);
            if resident(at, n) == n {
                // SAFETY: there just now; the game may write there meanwhile, and only whether anything stands there is asked.
                let w = unsafe { std::slice::from_raw_parts(at as *const u64, n as usize / 8) };
                let zeros = w.chunks(512).filter(|p| p.iter().all(|&x| x == 0)).count() as u64 * 0x1000;
                *empty.entry(name.clone()).or_default() += zeros;
                (none, whole) = (none + zeros, whole + if zeros == n { n } else { 0 });
            }
            at += n;
        }
        each.push((*start, *size, none, whole));
    }
    // (The mappings with the most of them, and how much of that comes in whole MiB.)
    each.sort_by_key(|x| std::cmp::Reverse(x.2));
    let l: Vec<String> = each.iter().take(14).map(|(a, n, z, w)| format!("{a:#x}+{} MiB: {} ({})", n >> 20, z >> 20, w >> 20)).collect();
    crate::info!("the game's areas, zeros: {} mappings, {} MiB in whole ones: {}", each.len(), each.iter().map(|x| x.3).sum::<u64>() >> 20, l.join(", "));
    let then = after.map(|s| {
        // SAFETY: takes no pointers; the pages come back as they are touched.
        unsafe { EmptyWorkingSet(GetCurrentProcess()) };
        std::thread::sleep(std::time::Duration::from_secs(s));
        count()
    });
    let mut l: Vec<_> = now.iter().collect();
    l.sort_by_key(|(_, v)| std::cmp::Reverse(v.0));
    let sum = |m: &std::collections::BTreeMap<String, (u64, u64)>| (m.values().map(|v| v.0).sum::<u64>() >> 20, m.values().map(|v| v.1).sum::<u64>() >> 20);
    let mut s = format!("the game's areas: {} MiB mapped, {} in the PC's memory", sum(&now).0, sum(&now).1);
    if let (Some(t), Some(n)) = (&then, after) {
        s += &format!(", {} touched within {n} s", sum(t).1);
    }
    for (name, v) in l.iter().filter(|(_, v)| v.0 >= 4 << 20) {
        s += &format!("\n  {:6} MiB, {:6} there", v.0 >> 20, v.1 >> 20);
        if let Some(t) = &then {
            s += &format!(", {:6} touched", t.get(*name).map_or(0, |v| v.1) >> 20);
        }
        if let Some(n) = empty.get(*name) {
            s += &format!(", {:6} of zeros", n >> 20);
        }
        s += &format!("  {name}");
    }
    s
}

/// `commit_census` every two minutes (a thread of its own; nothing else waits for it).
pub fn start_commit_census() {
    let _ = std::thread::Builder::new().name("mem-census".into()).spawn(|| loop {
        std::thread::sleep(std::time::Duration::from_secs(120));
        crate::info!("{}", commit_census());
    });
}

/// `DS_SIM_MODULE=<dll path>` (a test, with `DS_SIM_OCCUPIED=1`): that module loaded before the
/// reservation, as a tool another program puts into every process would be, for the failed
/// start's list of such modules (`foreign_modules`). Read without allocating (the heap may not be
/// set up yet).
fn sim_module() {
    use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
    use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;
    const NAME: [u16; 14] = {
        let b = b"DS_SIM_MODULE\0";
        let mut a = [0u16; 14];
        let mut i = 0;
        while i < a.len() {
            a[i] = b[i] as u16;
            i += 1;
        }
        a
    };
    let mut buf = [0u16; 520];
    let len = unsafe { GetEnvironmentVariableW(NAME.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if len > 0 && len < buf.len() {
        unsafe { LoadLibraryW(buf.as_ptr()) };
    }
}

/// Environment variable `name` (ASCII) as a decimal number, read without
/// allocating (`env_is`).
fn env_u32(name: &str) -> Option<u32> {
    use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
    let mut n = [0u16; 64];
    if name.len() >= n.len() {
        return None;
    }
    for (d, c) in n.iter_mut().zip(name.bytes()) {
        *d = c as u16;
    }
    let mut buf = [0u16; 16];
    let len = unsafe { GetEnvironmentVariableW(n.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if len == 0 || len >= buf.len() {
        return None;
    }
    let mut v = 0u32;
    for &c in &buf[..len] {
        let d = (c as u32).checked_sub('0' as u32).filter(|d| *d < 10)?;
        v = v.checked_mul(10)?.checked_add(d)?;
    }
    Some(v)
}

/// Environment variable `name` (ASCII) as a hexadecimal number (`0x` first), read without
/// allocating (`env_is`).
fn env_hex(name: &str) -> Option<u64> {
    use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
    let mut n = [0u16; 64];
    if name.len() >= n.len() {
        return None;
    }
    for (d, c) in n.iter_mut().zip(name.bytes()) {
        *d = c as u16;
    }
    let mut buf = [0u16; 24];
    let len = unsafe { GetEnvironmentVariableW(n.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if len < 3 || len >= buf.len() || buf[0] != '0' as u16 || (buf[1] | 0x20) != 'x' as u16 {
        return None;
    }
    let mut v = 0u64;
    for &c in &buf[2..len] {
        let d = (c as u8 as char).to_digit(16).filter(|_| c < 128)? as u64;
        v = v.checked_mul(16)?.checked_add(d)?;
    }
    Some(v)
}

/// Reserves the whole guest range (`reserve_guest_range_early`). Must run
/// before anything else allocates widely.
pub fn reserve_guest_range() -> Result<(), String> {
    // (Tried again for up to a second at the first allocation: `reserve_guest_range_early`.)
    reserve_guest_range_early();
    if RESERVED_EARLY.load(std::sync::atomic::Ordering::Acquire) {
        sim_low_va();
    } else {
        let err = last_error();
        // Find what occupies the range for a useful diagnostic: each region's kind and, for a
        // module or a mapped file, its file (it names the program that put it there).
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let mut addr = GUEST_BASE;
        let mut busy = Vec::new();
        let mut private = false;
        while addr < GUEST_END {
            let n = unsafe { VirtualQuery(addr as _, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
            if n == 0 {
                break;
            }
            if info.State != MEM_FREE && info.Type != MEM_IMAGE && info.Type != MEM_MAPPED {
                private = true;
            }
            if info.State != MEM_FREE && busy.len() < 16 {
                let kind = match info.Type {
                    MEM_IMAGE => "a module",
                    MEM_MAPPED => "a mapped file",
                    _ => "private memory",
                };
                busy.push(format!("{:#x}+{:#x} {kind}{}", info.BaseAddress as u64, info.RegionSize, file_there(info.BaseAddress as u64, info.Type)));
            }
            addr = info.BaseAddress as u64 + info.RegionSize as u64;
        }
        // (Private memory names no owner: the modules other programs put into this process
        // before it reserved the range are its likely owners, issue #15. Listed only then: a
        // module or mapped file names its own, and a bystander listed beside it would be blamed;
        // the review of 2026-11-25 evening.)
        let others = if private { foreign_modules() } else { Vec::new() };
        let others = if others.is_empty() { String::new() } else { format!("; private memory names no owner, other programs' modules loaded then: {}", others.join(", ")) };
        return Err(format!("reserving guest range failed (error {err}); occupied: {}{others}", busy.join("; ")));
    }
    Ok(())
}

/// The modules loaded in this process that are neither Windows' own (under its folder) nor this
/// program's (its folder): on a failed start, the likely owners of private memory in the guest
/// range, such as a tool another program puts into every process (issue #15). At most 16.
fn foreign_modules() -> Vec<String> {
    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::ProcessStatus::{K32EnumProcessModules, K32GetModuleFileNameExW};
    use windows_sys::Win32::System::SystemInformation::GetSystemWindowsDirectoryW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let proc = unsafe { GetCurrentProcess() };
    // (The program itself, by its handle: its folder may be a drive's root, which the folder test
    // below leaves out, or unknown.)
    let exe = unsafe { GetModuleHandleW(std::ptr::null()) };
    let mut mods: [HMODULE; 512] = [std::ptr::null_mut(); 512];
    let mut needed = 0u32;
    if unsafe { K32EnumProcessModules(proc, mods.as_mut_ptr(), std::mem::size_of_val(&mods) as u32, &mut needed) } == 0 {
        return Vec::new();
    }
    let n = (needed as usize / std::mem::size_of::<HMODULE>()).min(mods.len());
    let mut wdir = [0u16; 260];
    let wl = unsafe { GetSystemWindowsDirectoryW(wdir.as_mut_ptr(), wdir.len() as u32) } as usize;
    let windows = if wl > 0 && wl < wdir.len() { format!("{}\\", String::from_utf16_lossy(&wdir[..wl]).trim_end_matches('\\').to_ascii_lowercase()) } else { String::new() };
    // (The program's folder, unless it is a drive's root: then every module on that drive would
    // be left out; the review of 2026-11-25 evening.)
    let own = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| format!("{}\\", d.to_string_lossy().trim_end_matches('\\').to_ascii_lowercase()))).filter(|d| d.len() > 3);
    let mut out = Vec::new();
    for &m in &mods[..n] {
        if m == exe {
            continue;
        }
        let mut name = [0u16; 512];
        let len = unsafe { K32GetModuleFileNameExW(proc, m, name.as_mut_ptr(), name.len() as u32) } as usize;
        if len == 0 || len >= name.len() {
            continue;
        }
        let path = String::from_utf16_lossy(&name[..len]);
        let low = path.to_ascii_lowercase();
        if (!windows.is_empty() && low.starts_with(&windows)) || own.as_deref().is_some_and(|d| low.starts_with(d)) {
            continue;
        }
        out.push(users_folder_hidden(&crate::log::redact(&path)));
        if out.len() == 16 {
            break;
        }
    }
    out
}

/// `path` with the folder after `\Users\` shown as `<user>`: a mapped file's name comes as a
/// device path (`\Device\HarddiskVolumeN\...`), which the log's own rule for the profile folder
/// does not meet (the review of 2026-11-25).
fn users_folder_hidden(path: &str) -> String {
    let low = path.to_ascii_lowercase();
    let Some(i) = low.find("\\users\\") else { return path.to_string() };
    let start = i + "\\users\\".len();
    let end = path[start..].find('\\').map_or(path.len(), |j| start + j);
    format!("{}<user>{}", &path[..start], &path[end..])
}

/// Bulk readers of guest memory on our threads (texture uploads) hold this
/// shared while they check that pages are mapped and read them; decommits and
/// protection changes take it exclusively. A title thread unmapped a layer of
/// a streamed texture array during a level load while a queue thread
/// detiled it (fatal access violation, run 20261012-082109). Holders must not
/// take `MEM` (decommits hold it while they wait here): they check pages with
/// `os_readable`, or with the mapping table before taking this and
/// `table_view_held` after.
pub static GUEST_READERS: parking_lot::RwLock<()> = parking_lot::RwLock::new(());

/// Whether a view of the mapping table taken at generation `g0` (`MAP_GEN`
/// read before the table checks) still holds now that `GUEST_READERS` is
/// held: no mapping or protection change since. Unmaps and protection
/// changes move the generation before they change pages, and wait for the
/// readers, so ranges the table showed readable stay readable while the
/// lock is held. (`VirtualQuery` sizes its region by walking page tables:
/// thousands of checks per streamed texture array cost 0.5-0.6 s.)
pub fn table_view_held(g0: u64) -> bool {
    MAP_GEN.load(std::sync::atomic::Ordering::SeqCst) == g0
}

/// The bytes at `a`, copied by the system: false where they can't be read. For a few of them the quickest answer there is (some microseconds, none of our locks): asked what a page is (`os_readable`),
/// Windows looks through all of the area around it first, 5 to 14 ms in the engine's large ones.
pub fn copied(a: u64, to: &mut [u8]) -> bool {
    use windows_sys::Win32::System::{Diagnostics::Debug::ReadProcessMemory, Threading::GetCurrentProcess};
    // SAFETY: this program's own memory, copied by the system, which stops where nothing is mapped; `to` is ours.
    a >= 0x1000 && unsafe { ReadProcessMemory(GetCurrentProcess(), a as *const _, to.as_mut_ptr() as *mut _, to.len(), std::ptr::null_mut()) } != 0
}

/// Whether every page of [a, a+len) is committed and readable now (operating
/// system query; takes none of our locks).
pub fn os_readable(a: u64, len: u64) -> bool {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    let end = a.saturating_add(len.max(1));
    let mut p = a;
    while p < end {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(p as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            return false;
        }
        if mbi.State != MEM_COMMIT || mbi.Protect == 0 || mbi.Protect & PAGE_GUARD != 0 {
            return false;
        }
        let next = mbi.BaseAddress as u64 + mbi.RegionSize as u64;
        if next <= p {
            return false;
        }
        if mbi.Protect & PAGE_NOACCESS != 0 {
            return false;
        }
        p = next;
    }
    true
}

/// The system's own accesses of the game's memory that failed and were tried again (`kernel_io`): calls, tries, calls that failed for good.
static KERNEL_IO: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Runs `op`, one access of guest [base, base+len) by the system itself (a file read into it or written from it). Such accesses come to no
/// fault handler of ours: a page that isn't accessible for a moment (a view being split, `sections::wait_split`) fails them with error 998
/// or 1784 instead, and the game sees a failed read (the 8-1 load of tour 20261015-151613 never ended). They are run again after the split,
/// a few times.
pub fn kernel_io<T>(what: &dyn Fn() -> String, base: u64, len: u64, mut op: impl FnMut() -> std::io::Result<T>) -> std::io::Result<T> {
    use std::sync::atomic::Ordering::Relaxed;
    // (What lies there by the port's own arrangement is put there first, and again before every other try: it may have been taken back meanwhile, as a buffer that is only lent is.)
    let there = || {
        crate::render::buffers::system(base, len);
        crate::filemap::system(base, len);
        crate::sections::loose_here(base, len);
    };
    there();
    const TRIES: u32 = 8;
    let mut tries = 0;
    loop {
        let r = op();
        match &r {
            Err(e) if matches!(e.raw_os_error(), Some(998 | 1784)) && tries < TRIES => {
                if tries == 0 && KERNEL_IO[0].fetch_add(1, Relaxed) < 32 {
                    crate::warn!("{}: {e}; retrying ({})", what(), describe_host(base, len));
                }
                tries += 1;
                KERNEL_IO[1].fetch_add(1, Relaxed);
                crate::sections::wait_split_range(base, base.saturating_add(len));
                std::thread::sleep(std::time::Duration::from_millis(1 << tries.min(5)));
                there();
                continue;
            }
            Err(e) if tries > 0 => {
                KERNEL_IO[2].fetch_add(1, Relaxed);
                crate::warn!("{}: still failing after {tries} retries: {e} ({})", what(), describe_host(base, len));
            }
            Ok(_) if tries > 0 && KERNEL_IO[0].load(Relaxed) <= 32 => crate::info!("{}: succeeded on retry {tries}", what()),
            _ => {}
        }
        return r;
    }
}

/// What guest [base, base+len) looks like now (diagnostics): its mappings,
/// the operating system's regions and the last view split.
pub fn describe_host(base: u64, len: u64) -> String {
    let end = base.saturating_add(len.max(1));
    let mut out = format!("{base:#x}+{len:#x}:");
    match MEM.try_lock_for(std::time::Duration::from_millis(20)) {
        Some(st) => {
            for v in st.overlapping(base, end).iter().take(4) {
                out += &format!(" mapping {:#x}+{:#x} {:?} prot {:#x} '{}';", v.start, v.size, v.kind, v.prot, v.name);
            }
        }
        None => out += " (mappings busy);",
    }
    let mut p = base;
    let mut n = 0;
    while p < end && n < 6 {
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(p as _, &mut m, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            out += " (no region)";
            break;
        }
        out += &format!(" region {:#x}+{:#x} state {:#x} protect {:#x} type {:#x};", m.BaseAddress as u64, m.RegionSize, m.State, m.Protect, m.Type);
        p = m.BaseAddress as u64 + m.RegionSize as u64;
        n += 1;
    }
    out += &format!(" {}", crate::sections::split_line());
    out
}

/// Protects guest [addr, addr+size) as the game asks.
fn host_protect(addr: u64, size: u64, prot: u32) -> Result<(), MemError> {
    let t = std::time::Instant::now();
    let mut old = 0u32;
    let _readers_out = GUEST_READERS.write();
    // SAFETY: the game's own memory.
    let ok = unsafe { VirtualProtect(addr as _, size as usize, win_prot(prot), &mut old) } != 0;
    crate::host::hitch::note_since(crate::host::hitch::Kind::Memory, t, || "a protection change".into());
    if ok { Ok(()) } else { Err(MemError::HostFailure(last_error())) }
}

/// A recent unmap or protection removal (`note_unmap`): its guest range,
/// when (ms since the first note, flip), the thread and its guest frames.
struct UnmapNote {
    start: u64,
    end: u64,
    op: &'static str,
    ms: u64,
    flip: u64,
    thread: String,
    /// Guest return addresses (`exception::current_guest_returns`).
    frames: Vec<u64>,
}

/// The last UNMAP_NOTES unmaps and protection removals (a separate lock:
/// fault reports read it while the memory map's lock may be held).
static UNMAPS: Mutex<std::collections::VecDeque<UnmapNote>> = Mutex::new(std::collections::VecDeque::new());
const UNMAP_NOTES: usize = 8192;
/// The notes' clock (`UnmapNote::ms` counts from it).
static UNMAP_T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

/// `DS_UNMAP_FRAMES=0` (boot): unmap notes without the unmapping thread's
/// guest frames.
fn unmap_frames() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !env_is("DS_UNMAP_FRAMES", "0"))
}

/// Notes an unmap (or a protection change to no access) for fault reports
/// (`unmaps_covering`): the title's level changes free memory that jobs
/// still read in a share of loads (FINDINGS.md 2026-10-19).
fn note_unmap(st: &MemState, op: &'static str, start: u64, end: u64) {
    let ms = UNMAP_T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    let n = UnmapNote {
        start,
        end,
        op,
        ms,
        flip: crate::host::FRAMES.load(std::sync::atomic::Ordering::Relaxed),
        thread: crate::log::thread_name(),
        // Guest frames checked against the memory map (the caller holds
        // it), not by an operating-system query per frame: that took ~10 ms
        // per unmap while a level streamed in (11.5 s of a 20 s window at
        // 1-1, the frame rate a third of normal; FINDINGS.md 2026-10-19).
        frames: if unmap_frames() {
            crate::exception::current_guest_returns(6, &|a| st.find(a).is_some_and(|v| v.kind != VmaKind::Reserved && v.prot != 0))
        } else {
            Vec::new()
        },
    };
    // The first notes with frames, once (the walk works where it matters).
    static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if !n.frames.is_empty() && SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3 {
        let v: Vec<String> = n.frames.iter().map(|&a| crate::exception::describe_guest(a)).collect();
        crate::info!("mem: unmap note {op} {start:#x}..{end:#x} by {}: {}", n.thread, v.join(" <- "));
    }
    let mut g = UNMAPS.lock();
    if g.len() >= UNMAP_NOTES {
        g.pop_front();
    }
    g.push_back(n);
}

/// The noted unmaps covering `addr`, newest first (at most four): fault
/// reports of reads from memory the title freed. Empty while the notes are
/// being written.
pub fn unmaps_covering(addr: u64) -> Vec<String> {
    let Some(g) = UNMAPS.try_lock() else { return vec!["(notes busy)".into()] };
    let now = g.back().map_or(0, |n| n.ms);
    g.iter()
        .rev()
        .filter(|n| n.start <= addr && addr < n.end)
        .take(4)
        .map(|n| {
            let frames = if n.frames.is_empty() {
                String::new()
            } else {
                let v: Vec<String> = n.frames.iter().map(|&a| crate::exception::describe_guest(a)).collect();
                format!(": {}", v.join(" <- "))
            };
            format!("{} {:#x}..{:#x} at flip {} ({} ms before the last note) by {}{frames}", n.op, n.start, n.end, n.flip, now.saturating_sub(n.ms), n.thread)
        })
        .collect()
}

/// `DS_TRACE_MAP=<hex lo>-<hex hi>`: logs every map, unmap and protection
/// change that touches [lo, hi), with the calling thread's guest frames.
fn trace_map(op: &str, start: u64, end: u64, detail: std::fmt::Arguments) {
    static RANGE: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    let r = RANGE.get_or_init(|| {
        let v = std::env::var("DS_TRACE_MAP").ok()?;
        let (lo, hi) = v.split_once('-')?;
        let h = |x: &str| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok();
        Some((h(lo)?, h(hi)?))
    });
    if let Some((lo, hi)) = *r {
        if start < hi && lo < end {
            crate::info!("mem trace: {op} {start:#x}..{end:#x} {detail} [{}]: {}", crate::log::thread_name(), crate::exception::current_guest_frames(8).join(" <- "));
        }
    }
}

/// Maps the views of a new mapping (`sections`): the guest view and its
/// alias. Returns (alias slots, as `Vma::slots`; anonymous-section offset).
fn section_commit(addr: u64, size: u64, kind: VmaKind, prot: u32, phys: u64) -> Result<(u8, u64), MemError> {
    use crate::sections::{self as sec, Sec};
    let t = std::time::Instant::now();
    // (Private memory for two kinds: what only stands behind the card's images, there where it
    // is written; and what the card has a copy of, whose written pages have to be known.)
    if kind == VmaKind::Direct {
        use crate::render::memory::{asked_for, twin, For};
        let own = match asked_for(size) {
            For::Any => None,
            For::Images => Some(sec::map_loose(addr, size).map(|_| sec::LOOSE)),
            For::Frames => Some(sec::map_watched(addr, size).and_then(|_| {
                if twin(addr, size) { Ok(sec::WATCHED) } else { sec::unmap_loose(addr, size).and_then(|_| Err("no copy".into())) }
            })),
        };
        match own {
            Some(Ok(slots)) => {
                return Ok((slots, 0));
            }
            Some(Err(e)) => crate::warn!("mem: {addr:#x}+{size:#x}: {e}: mapped as other memory"),
            None => {}
        }
    }
    let (which, off) = if kind == VmaKind::Direct { (Sec::Dmem, phys) } else { (Sec::Anon, sec::anon_alloc(size).ok_or(MemError::NoSpace)?) };
    if let Err(e) = sec::map_new_view(addr, size, which, off, win_prot(prot)) {
        crate::warn!("mem: {e}");
        if which == Sec::Anon {
            sec::anon_free(off, size);
        }
        return Err(MemError::HostFailure(0));
    }
    let slots = match sec::map_alias(addr, size, which, off) {
        Ok(s) => {
            // (The renderer imports it now, before the game has its address.)
            crate::render::memory::mapped(addr, size, s, kind, prot);
            1u8 << s
        }
        Err(e) => {
            crate::warn!("mem: {e} (the card can't have it)");
            0
        }
    };
    crate::host::hitch::note_since(crate::host::hitch::Kind::Memory, t, || format!("{size:#x} bytes mapped"));
    Ok((slots, if which == Sec::Anon { off } else { 0 }))
}

/// Unmaps the views of mapping `v` (`sections`): its guest view now, its
/// alias once nothing maps through it and no GPU import may use it.
fn section_release(v: &Vma) {
    let t = std::time::Instant::now();
    // (The renderer's page table first: the card's reads there give zeros from now on.)
    crate::render::memory::unmapped(v.start, v.size);
    {
        let _readers_out = GUEST_READERS.write();
        let r = if v.slots & (crate::sections::LOOSE | crate::sections::WATCHED) != 0 { crate::sections::unmap_loose(v.start, v.size) } else { crate::sections::unmap_view(v.start) };
        if let Err(e) = r {
            crate::warn!("mem: {e}");
        }
    }
    for slot in 0..crate::sections::ALIAS_SLOTS as u8 {
        if v.slots & (1 << slot) != 0 {
            crate::sections::alias_unref(v.start, v.size, slot, crate::render::memory::imported);
        }
    }
    if v.kind != VmaKind::Direct {
        crate::sections::anon_free(v.off, v.size);
    }
    crate::host::hitch::note_since(crate::host::hitch::Kind::Memory, t, || format!("{:#x} bytes given back", v.size));
}

/// Splits the guest view of mapping `v` at `at` (`sections`): views cannot
/// be unmapped in part, so it is unmapped and mapped again as two views of
/// the same section pages (contents kept). Faults of other threads inside it
/// meanwhile wait (`sections::wait_split`).
fn section_split(v: &Vma, at: u64, why: usize) {
    use crate::sections::{self as sec, Sec};
    let (which, off) = if v.kind == VmaKind::Direct { (Sec::Dmem, v.phys) } else { (Sec::Anon, v.off) };
    let _readers_out = GUEST_READERS.write();
    sec::split_begin(v.start, v.end(), why);
    let lo = at - v.start;
    if v.slots & sec::WATCHED != 0 {
        // (A block of the frame allocators: none is taken apart while it is one, and it goes back to the engine as shared
        // memory, `render::memory`. Should one be all the same: two of them, with what was in it.)
        let r = watched_split(v, at);
        sec::split_end();
        match r {
            Ok(()) => crate::warn!("mem: the watched memory {:#x}+{:#x} taken apart at {at:#x}", v.start, v.size),
            Err(e) => crate::error!("mem: the watched memory {:#x}+{:#x} can't be split at {at:#x}: {e}", v.start, v.size),
        }
        return;
    }
    if v.slots & sec::LOOSE != 0 {
        // (Private memory: two pieces, empty: its images hold what was in it.)
        let r = sec::unmap_loose(v.start, v.size).and_then(|_| sec::map_loose(v.start, lo)).and_then(|_| sec::map_loose(at, v.end() - at));
        sec::split_end();
        if let Err(e) = r {
            crate::error!("mem: splitting the private memory {:#x}+{:#x} at {at:#x}: {e}", v.start, v.size);
        }
        return;
    }
    let r = sec::unmap_view(v.start)
        .and_then(|_| sec::map_view(v.start, lo, which, off, win_prot(v.prot)))
        .and_then(|_| sec::map_view(at, v.end() - at, which, off + lo, win_prot(v.prot)));
    sec::split_end();
    if let Err(e) = r {
        crate::error!("mem: splitting the view {:#x}+{:#x} at {at:#x}: {e}", v.start, v.size);
    }
}

/// Watched memory `v` as two of its kind, each with a copy on the card, what was in it kept.
pub(crate) fn watched_split(v: &Vma, at: u64) -> Result<(), String> {
    use crate::sections as sec;
    // SAFETY: this mapping's own memory, there whole; who else would write it now waits (`split_begin`).
    let was = unsafe { std::slice::from_raw_parts(v.start as *const u8, v.size as usize) }.to_vec();
    crate::render::memory::unmapped(v.start, v.size);
    sec::unmap_loose(v.start, v.size)?;
    for (a, n) in [(v.start, at - v.start), (at, v.end() - at)] {
        sec::map_watched(a, n)?;
        // SAFETY: made just now, as large as that.
        unsafe { std::ptr::copy_nonoverlapping(was.as_ptr().add((a - v.start) as usize), a as *mut u8, n as usize) };
        // (No card in the tests.)
        if crate::render::space().is_some() && !crate::render::memory::twin(a, n) {
            return Err(format!("no copy on the card for {a:#x}+{n:#x}"));
        }
    }
    Ok(())
}

impl MemState {
    /// Finds a free, aligned range of `size` bytes at or above `hint`.
    pub fn find_free(&self, hint: u64, size: u64, align: u64, limit: u64) -> Option<u64> {
        let align = align.max(PAGE);
        let mut cand = align_up(hint, align);
        for (_, v) in self.vmas.range(..) {
            if v.end() <= cand {
                continue;
            }
            if v.start >= cand + size {
                break;
            }
            cand = align_up(v.end(), align);
        }
        if cand + size <= limit { Some(cand) } else { None }
    }

    pub fn find(&self, addr: u64) -> Option<&Vma> {
        self.vmas.range(..=addr).next_back().map(|(_, v)| v).filter(|v| addr < v.end())
    }

    /// Ensures a VMA boundary exists at `addr`.
    fn split_at(&mut self, addr: u64, why: usize) {
        let Some(v) = self.vmas.range(..addr).next_back().map(|(_, v)| v.clone()) else { return };
        if addr > v.start && addr < v.end() {
            if v.kind != VmaKind::Reserved {
                section_split(&v, addr, why);
            }
            let mut lo = v.clone();
            lo.size = addr - v.start;
            let mut hi = v;
            hi.size = hi.end() - addr;
            if hi.kind == VmaKind::Direct {
                hi.phys += lo.size;
            } else {
                hi.off += lo.size;
            }
            hi.start = addr;
            self.vmas.insert(lo.start, lo);
            self.vmas.insert(hi.start, hi);
        }
    }

    fn overlapping(&self, start: u64, end: u64) -> Vec<Vma> {
        let mut out = Vec::new();
        if let Some((_, v)) = self.vmas.range(..start).next_back() {
            if v.end() > start {
                out.push(v.clone());
            }
        }
        for (_, v) in self.vmas.range(start..end) {
            out.push(v.clone());
        }
        out
    }

    /// Removes mappings in [start, end), decommitting host pages. Reserved ranges
    /// are left reserved only if `keep_reserved`.
    pub fn unmap_range(&mut self, start: u64, end: u64) {
        self.unmap_range_for(start, end, crate::sections::SPLIT_UNMAP);
    }

    /// `unmap_range`; `why` names the cause of view splits (diagnostics).
    fn unmap_range_for(&mut self, start: u64, end: u64, why: usize) {
        trace_map("unmap", start, end, format_args!(""));
        note_unmap(self, "unmap", start, end);
        rg_clear(start, end);
        bump_gen(start, end);
        self.split_at(start, why);
        self.split_at(end, why);
        let keys: Vec<u64> = self.vmas.range(start..end).map(|(k, _)| *k).collect();
        for k in keys {
            let v = self.vmas.remove(&k).unwrap();
            if v.kind != VmaKind::Reserved {
                section_release(&v);
            }
            if v.kind == VmaKind::Flexible {
                self.flexible_used = self.flexible_used.saturating_sub(v.size);
            }
        }
        self.rg_update(start, end);
    }

    /// Maps [addr, addr+size). For fixed mappings any existing mapping there is replaced.
    #[allow(clippy::too_many_arguments)]
    pub fn map(
        &mut self,
        addr: u64,
        size: u64,
        kind: VmaKind,
        prot: u32,
        phys: u64,
        mtype: i32,
        name: &str,
    ) -> Result<u64, MemError> {
        if addr < GUEST_BASE || addr + size > GUEST_END || size == 0 {
            return Err(MemError::Invalid);
        }
        let existing = self.overlapping(addr, addr + size);
        // (What other memory of the process held at the start is never mapped over.)
        if existing.iter().any(|v| v.kind == VmaKind::Reserved && v.name == HOST_HOLE_NAME) {
            return Err(MemError::Busy);
        }
        if !existing.is_empty() {
            self.unmap_range_for(addr, addr + size, crate::sections::SPLIT_MAP_OVER);
        }
        let (mut slots, mut off) = (0u8, 0);
        if kind != VmaKind::Reserved {
            (slots, off) = section_commit(addr, size, kind, prot, phys)?;
        }
        if kind == VmaKind::Direct {
            // Diagnostics: physical memory mapped without an allocation
            // (with sections it shows whatever those pages hold).
            let covered: u64 = self.dmem.range(..phys + size).filter(|(s, b)| **s + b.size > phys).map(|(s, b)| (s + b.size).min(phys + size) - (*s).max(phys)).sum();
            if covered < size {
                static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                    crate::warn!("mem: direct {addr:#x}+{size:#x} maps phys {phys:#x} of which {:#x} bytes are not allocated '{name}'", size - covered);
                }
            }
        }
        if kind == VmaKind::Flexible {
            self.flexible_used += size;
        }
        self.vmas.insert(addr, Vma { start: addr, size, kind, prot, phys, mtype, name: name.to_string(), slots, off, born: crate::host::FRAMES.load(std::sync::atomic::Ordering::Relaxed) });
        self.rg_update(addr, addr + size);
        bump_gen(addr, addr + size);
        trace_map("map", addr, addr + size, format_args!("{kind:?} prot {prot:#x} phys {phys:#x} '{name}'"));
        Ok(addr)
    }

    pub fn protect(&mut self, start: u64, end: u64, prot: u32) -> Result<(), MemError> {
        trace_map("protect", start, end, format_args!("prot {prot:#x}"));
        if prot & 7 == 0 {
            note_unmap(self, "protect none", start, end);
        }
        self.split_at(start, crate::sections::SPLIT_PROTECT);
        self.split_at(end, crate::sections::SPLIT_PROTECT);
        rg_clear(start, end);
        // Before the pages change too: a bulk reader that checked the table
        // before taking `GUEST_READERS` sees the generation move
        // (`table_view_held`).
        bump_gen(start, end);
        let keys: Vec<u64> = self.vmas.range(start..end).map(|(k, _)| *k).collect();
        for k in keys {
            let v = self.vmas.get_mut(&k).unwrap();
            if v.kind == VmaKind::Reserved {
                continue;
            }
            v.prot = prot;
            host_protect(v.start, v.size, prot)?;
        }
        self.rg_update(start, end);
        bump_gen(start, end);
        Ok(())
    }

    pub fn dmem_allocate(&mut self, search_start: u64, search_end: u64, len: u64, align: u64, mtype: i32) -> Option<u64> {
        let align = align.max(PAGE);
        let end_limit = search_end.min(DMEM_SIZE);
        let mut cand = align_up(search_start, align);
        for (&s, b) in self.dmem.iter() {
            if s + b.size <= cand {
                continue;
            }
            if s >= cand + len {
                break;
            }
            cand = align_up(s + b.size, align);
        }
        if cand + len > end_limit {
            return None;
        }
        self.dmem.insert(cand, DmemBlock { size: len, mtype });
        crate::sections::dmem_allocated(cand, len);
        Some(cand)
    }

    pub fn dmem_release(&mut self, start: u64, len: u64) {
        let end = start + len;
        let keys: Vec<u64> = self.dmem.range(..end).filter(|(s, b)| **s + b.size > start).map(|(s, _)| *s).collect();
        for s in keys {
            let b = self.dmem.remove(&s).unwrap();
            if s < start {
                self.dmem.insert(s, DmemBlock { size: start - s, mtype: b.mtype });
            }
            if s + b.size > end {
                self.dmem.insert(end, DmemBlock { size: s + b.size - end, mtype: b.mtype });
            }
        }
        // Unmap any virtual mappings of the released physical range.
        let vas: Vec<(u64, u64)> = self
            .vmas
            .values()
            .filter(|v| v.kind == VmaKind::Direct && v.phys < end && start < v.phys + v.size)
            .map(|v| {
                let s = v.start + start.saturating_sub(v.phys);
                let e = v.start + (end.min(v.phys + v.size) - v.phys);
                (s, e)
            })
            .collect();
        for (s, e) in vas {
            self.unmap_range(s, e);
        }
    }

    /// Largest free direct-memory block within [start, end).
    pub fn dmem_largest_free(&self, start: u64, end: u64) -> (u64, u64) {
        let end = end.min(DMEM_SIZE);
        let mut best = (0u64, 0u64);
        let mut cursor = start;
        for (&s, b) in self.dmem.iter() {
            if s + b.size <= cursor {
                continue;
            }
            if s > cursor && s.min(end) > cursor {
                let len = s.min(end) - cursor;
                if len > best.1 {
                    best = (cursor, len);
                }
            }
            cursor = cursor.max(s + b.size);
            if cursor >= end {
                break;
            }
        }
        if end > cursor && end - cursor > best.1 {
            best = (cursor, end - cursor);
        }
        best
    }

    /// Allocates runtime-owned guest-visible memory (stub code, HLE data objects).
    pub fn alloc_internal(&mut self, size: u64, prot: u32, name: &str) -> Result<u64, MemError> {
        let size = align_up(size, PAGE);
        let addr = self.find_free(self.internal_cursor, size, PAGE, MODULE_BASE).ok_or(MemError::NoSpace)?;
        self.map(addr, size, VmaKind::Internal, prot, 0, 0, name)?;
        self.internal_cursor = addr + size;
        Ok(addr)
    }

    /// Address space of the port's own inside [from, to), whole 64 KiB: the first free there. With `loose` memory is there
    /// as soon as something touches it (`sections::map_loose`); without, only while it is lent (`sections::Loan`).
    pub fn alloc_addresses(&mut self, from: u64, to: u64, size: u64, loose: bool, name: &str) -> Result<u64, MemError> {
        const GRAIN: u64 = 64 << 10;
        let size = align_up(size, GRAIN);
        let addr = self.find_free(from, size, GRAIN, to).ok_or(MemError::NoSpace)?;
        if loose {
            if let Err(e) = crate::sections::map_loose(addr, size) {
                crate::warn!("mem: {e}");
                return Err(MemError::HostFailure(0));
            }
        }
        let prot = PROT_CPU_READ | PROT_CPU_WRITE | PROT_GPU_READ | PROT_GPU_WRITE;
        self.vmas.insert(addr, Vma { start: addr, size, kind: VmaKind::Internal, prot, phys: 0, mtype: 0, name: name.to_string(), slots: crate::sections::LOOSE, off: 0, born: crate::host::FRAMES.load(std::sync::atomic::Ordering::Relaxed) });
        self.rg_update(addr, addr + size);
        bump_gen(addr, addr + size);
        Ok(addr)
    }

    /// Those addresses are free again (`alloc_addresses` without `loose`: nothing lies behind them).
    pub fn free_addresses(&mut self, addr: u64, size: u64) {
        if self.vmas.get(&addr).is_some_and(|v| v.size == size && v.kind == VmaKind::Internal) {
            self.vmas.remove(&addr);
            self.rg_update(addr, addr + size);
            bump_gen(addr, addr + size);
        }
    }
}

/// Simple bump allocator over internal guest memory for small HLE-owned objects.
pub struct GuestArena {
    cur: u64,
    end: u64,
}

pub static ARENA: Mutex<GuestArena> = Mutex::new(GuestArena { cur: 0, end: 0 });

pub fn arena_alloc(size: u64, align: u64) -> u64 {
    let mut a = ARENA.lock();
    let mut p = align_up(a.cur, align.max(8));
    if a.cur == 0 || p + size > a.end {
        let chunk = align_up(size.max(1 << 20), PAGE);
        let base = MEM
            .lock()
            .alloc_internal(chunk, PROT_CPU_READ | PROT_CPU_WRITE, "hle-arena")
            .expect("internal arena exhausted");
        a.cur = base;
        a.end = base + chunk;
        p = align_up(a.cur, align.max(8));
    }
    a.cur = p + size;
    p
}

/// Copies a NUL-terminated string into the guest arena and returns its address.
pub fn arena_cstr(s: &str) -> u64 {
    let p = arena_alloc(s.len() as u64 + 1, 1);
    unsafe {
        std::ptr::copy_nonoverlapping(s.as_ptr(), p as *mut u8, s.len());
        *((p + s.len() as u64) as *mut u8) = 0;
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cached readable runs survive mapping changes that do not touch them.
    #[test]
    fn readable_runs_survive_unrelated_changes() {
        let g0 = MAP_GEN.load(std::sync::atomic::Ordering::SeqCst);
        let mut runs = vec![(0x1_0000, 0x2_0000, true), (0x5_0000, 0x6_0000, false)];
        bump_gen(0x2_0000, 0x3_0000); // adjacent to the first run
        bump_gen(0x5_8000, 0x5_9000); // inside the second
        let g1 = MAP_GEN.load(std::sync::atomic::Ordering::SeqCst);
        assert!(revalidate(&mut runs, g0, g1));
        assert_eq!(runs, vec![(0x1_0000, 0x2_0000, true)]);
        assert!(!revalidate(&mut runs, u64::MAX, g1), "a cache never filled");
        for _ in 0..CHANGES_KEEP + 1 {
            bump_gen(0x9_0000, 0x9_1000);
        }
        let g2 = MAP_GEN.load(std::sync::atomic::Ordering::SeqCst);
        assert!(!revalidate(&mut runs, g1, g2), "changes no longer all known");
    }
}
