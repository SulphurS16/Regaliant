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

/// Whether the mapping being made is memory that stands behind the engine's images as long as it is mapped and is read and
/// written by nothing else: the two pools of its render targets (asked for at eboot+0x91c82e and 0x91c965: Some(false),
/// nothing comes into them), and what its functions that make textures (0x8fe750 to 0x901600) commit inside a texture's
/// own reserved range, through 0x7f9f70 (streamed parts, slices of arrays: Some(true), a file's pixels come at
/// once). **Not what they take from its heap** (0x7f9cf0): a block given up is cut up for file buffers and meshes without
/// being mapped again (2026-12-22: file reads into a 21 MiB block a texture had left).
///
/// The images are ours, so the card gets none of it (what it gets is held in the PC's memory whole), and the process
/// has it only where something writes (`sections::map_loose`), a file's pixels until they are uploaded: in the
/// courtyard 1.6 GiB of pools and some 0.8 of parts. No buffer of a frame lies there. `DS_RENDER_IMPORT_ALL=1` treats
/// it as any other memory, to compare.
pub fn images_only(size: u64) -> Option<bool> {
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !super::on() || *ALL.get_or_init(|| std::env::var("DS_RENDER_IMPORT_ALL").is_ok_and(|v| v.trim() == "1")) {
        return None;
    }
    let base = crate::own::base();
    if base == 0 {
        return None;
    }
    // (The memory map's lock is held here: the system's own word on what can be read.)
    let l: Vec<u64> = crate::exception::current_guest_returns(12, &crate::exception::readable).into_iter().map(|a| a.wrapping_sub(base)).collect();
    let r = if size >= 64 << 20 && l.iter().any(|a| matches!(a, 0x91c82e | 0x91c965)) {
        Some(false)
    } else {
        l.windows(2).any(|w| w[0] == 0x7fa1b6 && (0x8fe750..0x901600).contains(&w[1])).then_some(true)
    };
    if r.is_some() {
        BEHIND[0].fetch_add(1, Relaxed);
        BEHIND[1].fetch_add(size, Relaxed);
    }
    r
}

/// The pixels in game memory [a, a + n) are in the card's image now (a file's texture, `textures`): memory behind images
/// is given back.
pub fn uploaded(a: u64, n: u64) {
    crate::sections::loose_done(a, n);
}

/// `DS_MAP_CHAINS=1` (diagnosis): who asked for the mappings imported, by the game's call chain: how many, their bytes,
/// how many are mapped now and their bytes, one of their addresses. Whose memory holds nothing but images needs no import.
static CHAINS: parking_lot::Mutex<Option<std::collections::HashMap<String, [u64; 5]>>> = parking_lot::Mutex::new(None);
/// The mappings of `CHAINS`: address -> (size, chain).
static WHOSE: parking_lot::Mutex<std::collections::BTreeMap<u64, (u64, String)>> = parking_lot::Mutex::new(std::collections::BTreeMap::new());

fn chains() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_MAP_CHAINS").is_ok_and(|v| v.trim() == "1"))
}

fn note(guest: u64, size: u64) {
    let chain = crate::exception::current_guest_frames(12).join(" <- ");
    let mut g = CHAINS.lock();
    let e = g.get_or_insert_with(Default::default).entry(chain.clone()).or_insert([0, 0, 0, 0, guest]);
    e[0] += 1;
    e[1] += size;
    e[2] += 1;
    e[3] += size;
    WHOSE.lock().insert(guest, (size, chain));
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
    if let Some(g) = CHAINS.lock().as_ref() {
        let mut l: Vec<_> = g.iter().collect();
        l.sort_by_key(|x| std::cmp::Reverse(x.1[3]));
        for (who, e) in l.iter().take(60) {
            s += &format!("    render: memory: mapped for {who}: {} now ({:.1} MiB), {} in all ({:.1} MiB), one at {:#x}\n", e[2], e[3] as f64 / 1048576.0, e[0], e[1] as f64 / 1048576.0, e[4]);
        }
    }
    s
}
