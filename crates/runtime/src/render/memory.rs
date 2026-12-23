//! The game's GPU memory handed to the card (`agc::space`), from the kernel stand-in's mappings
//! (`mem`, `sections`).
//!
//! A new mapping of direct memory the card may use (protection with GPU access) is imported at once,
//! inside the call that maps it: the system's second view of its pages (the alias view `sections`
//! makes for every mapping, never protected) is new and untouched then, and the game gets the address
//! only after. The page table follows the mappings; an import follows its alias view, released once
//! no mapping shows it, and the alias view stays until the device has let the import go
//! (`imported`, asked by `sections::alias_unref` and `retry_deferred`).

use crate::sections::alias_of;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Mappings imported, refused (not direct memory, no GPU access, outside the table's span) and
/// failed; alias views released.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Mappings that stand behind images only (`images_only`), and their bytes.
static BEHIND: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// What a mapping being made is for, by who asks for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum For {
    /// Anything: shared with the card.
    Any,
    /// It stands behind the engine's images as long as it is mapped and is read and written by nothing else: the two pools
    /// of its render targets (asked for at eboot+0x91c82e and 0x91c965, 1.6 GiB). The images are ours, so the card gets
    /// none of it (what it gets is held in the PC's memory whole), and the process has it only where something writes
    /// (`sections::map_loose`). Its textures' own memory never comes here (`pixels`).
    Images,
    /// The frame allocators' blocks (asked for at 0x7ff170, three of 120 MiB): each frame's constants, descriptors and
    /// lists, filled anew by the processor and read by the card's programs over and over, which out of the PC's memory
    /// took 25 of 121 ms of two frames' work in the courtyard (`frame --own`, 2026-12-22). The card has a copy that
    /// follows (`twin`). What programs write there (particles) lies in pages of its own and stays with the card.
    Frames,
}

/// `DS_RENDER_IMPORT_ALL=1`: always any, to compare.
pub fn asked_for(size: u64) -> For {
    let base = crate::own::base();
    if size < 64 << 20 || !super::on() || import_all() || base == 0 {
        return For::Any;
    }
    // (The memory map's lock is held here: the system's own word on what can be read.)
    for a in crate::exception::current_guest_returns(12, &crate::exception::readable) {
        match a.wrapping_sub(base) {
            0x91c82e | 0x91c965 => {
                BEHIND[0].fetch_add(1, Relaxed);
                BEHIND[1].fetch_add(size, Relaxed);
                return For::Images;
            }
            0x7ff170 => return For::Frames,
            _ => {}
        }
    }
    For::Any
}

/// The card gets a copy of [guest, guest + size), memory of `sections::map_watched`, that follows it. False: it has nothing
/// there.
pub fn twin(guest: u64, size: u64) -> bool {
    let Some(sp) = super::space() else { return false };
    // SAFETY: mapped just now, nothing has its address yet; it stays while `imported` says so (never unmapped by the engine,
    // `unmapped` else).
    match unsafe { sp.twin(guest, guest, size) } {
        Ok(()) => {
            crate::info!("render: memory: {guest:#x}+{size:#x}: the frame allocators', with a copy on the card");
            true
        }
        Err(e) => {
            crate::warn!("render: memory: no copy on the card for the frame allocators' {guest:#x}+{size:#x}: {e}");
            false
        }
    }
}

/// `DS_RENDER_IMPORT_ALL=1`: every mapping the card may use is given to it, whoever asked for it.
pub fn import_all() -> bool {
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ALL.get_or_init(|| std::env::var("DS_RENDER_IMPORT_ALL").is_ok_and(|v| v.trim() == "1"))
}

/// The pixels in game memory [a, a + n) are in the card's image now (a file's texture, `textures`): memory behind images
/// is given back.
pub fn uploaded(a: u64, n: u64) {
    crate::sections::loose_done(a, n);
}

/// `DS_MAP_CHAINS=1` (diagnosis): who asked for the mappings imported, by the game's call chain: how many, their bytes,
/// how many are mapped now and their bytes, one of their addresses. Whose memory holds nothing but images needs no import.
/// (By return addresses, named only when told: named at each mapping, a start took minutes.)
static CHAINS: parking_lot::Mutex<Option<std::collections::HashMap<Chain, [u64; 5]>>> = parking_lot::Mutex::new(None);
type Chain = [u64; 12];
/// The mappings of `CHAINS`: address -> (size, chain).
static WHOSE: parking_lot::Mutex<std::collections::BTreeMap<u64, (u64, Chain)>> = parking_lot::Mutex::new(std::collections::BTreeMap::new());

fn chains() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_MAP_CHAINS").is_ok_and(|v| v.trim() == "1"))
}

fn note(guest: u64, size: u64) {
    // (The memory map's lock is held here, as in `asked_for`.)
    let l = crate::exception::current_guest_returns(12, &crate::exception::readable);
    let chain: Chain = std::array::from_fn(|k| l.get(k).copied().unwrap_or(0));
    let mut g = CHAINS.lock();
    let e = g.get_or_insert_with(Default::default).entry(chain).or_insert([0, 0, 0, 0, guest]);
    e[0] += 1;
    e[1] += size;
    e[2] += 1;
    e[3] += size;
    WHOSE.lock().insert(guest, (size, chain));
}

fn named(c: &Chain) -> String {
    c.iter().filter(|&&a| a != 0).map(|&a| crate::exception::describe(a)).collect::<Vec<_>>().join(" <- ")
}

fn note_gone(guest: u64, size: u64) {
    let mut w = WHOSE.lock();
    let l: Vec<u64> = w.range(guest..guest + size).map(|x| *x.0).collect();
    let mut g = CHAINS.lock();
    for a in l {
        if let Some((n, c)) = w.remove(&a) {
            if let Some(e) = g.as_mut().and_then(|g| g.get_mut(&c)) {
                e[2] = e[2].saturating_sub(1);
                e[3] = e[3].saturating_sub(n);
            }
        }
    }
}

/// `tables` (control command): the next draws' tables, by who made the memory they lie in: the heap's allocation where it was
/// kept (`DS_HALF_ALLOCS=1`), else the mapping (`DS_MAP_CHAINS=1`).
pub fn tables(draws: i64) {
    use agc::build::{LOOK, SEEN};
    SEEN.lock().clear();
    LOOK.store(draws, Relaxed);
    std::thread::spawn(move || {
        for _ in 0..100 {
            std::thread::sleep(std::time::Duration::from_millis(100));
            if LOOK.load(Relaxed) <= 0 {
                break;
            }
        }
        let seen = std::mem::take(&mut *SEEN.lock());
        let mut by: std::collections::BTreeMap<String, (u32, u32, std::collections::BTreeSet<u64>, u64)> = Default::default();
        for (a, n) in seen {
            let who = if super::buffers::is_ours(a) {
                "the card's own memory".into()
            } else if let Some((b, s, c)) = crate::half::allocs::holding(a) {
                format!("allocation {b:#x}+{s:#x} by {c}")
            } else if let Some((b, (s, c))) = WHOSE.lock().range(..=a).next_back().filter(|x| a < x.0 + x.1 .0).map(|(b, x)| (*b, x.clone())) {
                format!("mapping {b:#x}+{s:#x} by {}", named(&c))
            } else {
                format!("nobody known, the MiB {:#x}", a >> 20 << 20)
            };
            let e = by.entry(who).or_insert((0, 0, Default::default(), a));
            e.0 += n;
            e.1 += 1;
            e.2.insert(a >> 16);
        }
        let mut l: Vec<_> = by.into_iter().collect();
        l.sort_by_key(|x| std::cmp::Reverse(x.1 .0));
        crate::info!("render: tables of {draws} draws, {} makers:", l.len());
        for (who, (n, places, windows, a)) in l.iter().take(60) {
            crate::info!("render: tables: read by {n}, {places} places of 256 bytes in {} windows, one at {a:#x}: {who}", windows.len());
        }
    });
}

/// A new mapping [guest, guest + size), its alias view in `slot` (`mem::section_commit`): imported and
/// entered in the page table when the card may use it (direct or flexible memory with GPU access:
/// the compute queues' command buffers and labels lie in flexible memory).
pub fn mapped(guest: u64, size: u64, slot: u8, kind: crate::mem::VmaKind, prot: u32) {
    use crate::mem::VmaKind;
    let Some(sp) = super::space() else { return };
    let gpu_access = prot & (crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE) != 0;
    if !gpu_access {
        return;
    }
    if !matches!(kind, VmaKind::Direct | VmaKind::Flexible) || guest < rdna::translate::PT_BASE || guest + size > rdna::translate::PT_END {
        let n = COUNTS[1].fetch_add(1, Relaxed);
        if n < 16 {
            crate::warn!("render: memory: {kind:?} memory {guest:#x}+{size:#x} (prot {prot:#x}) the card may use is not imported (outside the page table's span, or not direct or flexible memory)");
        }
        return;
    }
    if chains() {
        note(guest, size);
    }
    let direct = kind == VmaKind::Direct;
    let host = alias_of(guest, slot);
    let t = std::time::Instant::now();
    // SAFETY: the alias view was mapped just now and nothing has its address yet; it stays while
    // `imported` says so.
    match unsafe { sp.import(host, size) } {
        Ok(()) => {
            if !sp.map(guest, host, size) {
                crate::error!("render: memory: {guest:#x}+{size:#x} imported but not entered in the page table");
            }
            let n = COUNTS[0].fetch_add(1, Relaxed);
            if n < 64 || size >= 64 << 20 || !direct {
                crate::info!("render: memory: {} memory {guest:#x}+{size:#x} (prot {prot:#x}) imported in {:.1} ms", if direct { "direct" } else { "flexible" }, t.elapsed().as_secs_f64() * 1e3);
            }
        }
        Err(e) => {
            COUNTS[2].fetch_add(1, Relaxed);
            crate::error!("render: memory: {kind:?} memory {guest:#x}+{size:#x} could not be imported: {e}");
        }
    }
}

/// [guest, guest + size) is unmapped (`mem::section_release`, each piece): its entries cleared, the
/// images of textures there forgotten.
pub fn unmapped(guest: u64, size: u64) {
    if chains() {
        note_gone(guest, size);
    }
    if let Some(sp) = super::space() {
        sp.unmap(guest, size);
        sp.untwin(guest, size);
    }
    if let Some(im) = super::images() {
        im.forget(guest, size);
    }
}

/// The alias view of guest [guest, ..) in `slot` has no mapping left (`sections::alias_unref`): its
/// import goes once nothing holds it.
pub fn alias_done(slot: u8, guest: u64) {
    if let Some(sp) = super::space() {
        sp.release(alias_of(guest, slot));
        COUNTS[3].fetch_add(1, Relaxed);
    }
}

/// Whether the alias view of guest [guest, guest + size) in `slot` may still be imported.
pub fn imported(slot: u8, guest: u64, size: u64) -> bool {
    super::space().is_some_and(|sp| sp.imported(alias_of(guest, slot), size))
}

pub fn status() -> String {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    let l = |i: usize| crate::sections::LOOSE_COUNTS[i].load(Relaxed);
    let mut s = format!(
        "    render: memory: {} mappings imported, {} out of the table's reach, {} failed; {} alias views released; {} behind images only ({} MiB): {} MiB given back after their upload, {} times touched later (last at {:#x})\n",
        c(0), c(1), c(2), c(3), BEHIND[0].load(Relaxed), BEHIND[1].load(Relaxed) >> 20, l(2) >> 20, l(0), l(1)
    );
    if let Some(sp) = super::space() {
        let c = |i: usize| sp.sent[i].load(Relaxed);
        if c(2) > 0 {
            s += &format!("    render: memory: the frame allocators' copies on the card: {} MiB in {} stretches sent before {} submissions, {:.0} us each to find and record\n", c(1) >> 20, c(0), c(2), c(3) as f64 / c(2) as f64);
        }
    }
    if let Some(g) = CHAINS.lock().as_ref() {
        let mut l: Vec<_> = g.iter().collect();
        l.sort_by_key(|x| std::cmp::Reverse(x.1[3]));
        // (Every mapping with its chain's place in the list below: beside what a kept frame's work needs, `frame --needs`.)
        if let Some(d) = crate::run_dir() {
            let at: std::collections::HashMap<&Chain, usize> = l.iter().enumerate().map(|(k, x)| (x.0, k)).collect();
            let t: String = WHOSE.lock().iter().map(|(a, (n, c))| format!("{a:x} {n:x} {}\n", at.get(c).map_or(-1, |&k| k as i64))).collect();
            let _ = std::fs::write(d.join("maps.txt"), t);
        }
        for (who, e) in l.iter().take(60) {
            s += &format!("    render: memory: mapped for {}: {} now ({:.1} MiB), {} in all ({:.1} MiB), one at {:#x}\n", named(who), e[2], e[3] as f64 / 1048576.0, e[0], e[1] as f64 / 1048576.0, e[4]);
        }
    }
    s
}
