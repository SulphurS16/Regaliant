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
    format!("    render: memory: {} mappings imported, {} out of the table's reach, {} failed; {} alias views released\n", c(0), c(1), c(2), c(3))
}
