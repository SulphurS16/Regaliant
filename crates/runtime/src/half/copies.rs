//! The engine's GPU copies from staging memory (eboot+0x914e10: a compute context, the
//! destination and its dwords, the source and its dwords; 5 callers): a small dispatch copies the
//! source into the destination. The renderer's "update dynamic GPU data" job (eboot+0xaabf80)
//! fills a fresh block each frame with one CPU copy of the frame's material parameters and records
//! this GPU copy from it: by the memory check (run 20261217-172006) the most of what the mirror's
//! watching finds. Through the table with a thunk, observing: each copy's source counted, and
//! classified for the memory check (`memcheck::staging`), the place the memory takeover will
//! announce it to the mirror instead.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Copies recorded, their sources' bytes.
static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

extern "sysv64" fn copy(ctx: u64, dst: u64, dst_dwords: i32, src: u64, src_dwords: u32) {
    let Some(game) = own::copy() else { return };
    game(ctx, dst, dst_dwords, src, src_dwords);
    COUNTS[0].fetch_add(1, Relaxed);
    COUNTS[1].fetch_add(4 * src_dwords as u64, Relaxed);
    if super::memcheck::on() && src != 0 {
        super::memcheck::staging(src, 4 * src_dwords as u64);
    }
}

/// For the status report.
pub fn status() -> String {
    format!("    half: the engine's GPU copies from staging memory: {} ({} MiB of sources)\n", COUNTS[0].load(Relaxed), COUNTS[1].load(Relaxed) >> 20)
}

crate::own::own! {
    copy (also): 0x914e10, fn(u64, u64, i32, u64, u32), copy;
}
