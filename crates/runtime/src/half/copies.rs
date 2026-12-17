//! The engine's GPU copies from staging memory (eboot+0x914e10: a compute context, the
//! destination and its dwords, the source and its dwords; 5 callers): a small dispatch copies the
//! source into the destination. The renderer's "update dynamic GPU data" job (eboot+0xaabf80)
//! fills a fresh block each frame with one CPU copy of the frame's material parameters and records
//! this GPU copy from it: by the memory check (run 20261217-172006) the most of what the mirror's
//! watching finds. Through the table with a thunk, observing: each copy's source counted, and
//! classified for the memory check (`memcheck::staging`), the place the memory takeover will
//! announce it to the mirror instead.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Copies recorded, their sources' bytes, those made uploads.
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `DS_HALF_COPIES=1`: the copies taken over: no dispatch, an upload of the source into the
/// destination instead (`agc_cmd::upload`), so the source is never mirrored nor read by the GPU.
pub fn native() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = super::on() && std::env::var("DS_HALF_COPIES").ok().as_deref() == Some("1");
        if on {
            crate::info!("half: the engine's GPU copies from staging memory made uploads (DS_HALF_COPIES=1)");
        }
        on
    })
}

extern "sysv64" fn copy(ctx: u64, dst: u64, dst_dwords: i32, src: u64, src_dwords: u32) {
    let Some(game) = own::copy() else { return };
    let dwords = src_dwords.min(dst_dwords.max(0) as u32);
    // (The new renderer's frame builder, `DS_HALF_DRAW=1`: the copy's bytes as recorded.)
    if src != 0 && dst != 0 {
        crate::native_rt::frame::note_copy(dst, src, 4 * dwords as u64);
    }
    // (The context is the command buffer object the library writes the copy's dispatch into.)
    if native() && ctx != 0 && src != 0 && dst != 0 && dwords != 0 && dwords <= (1 << 28) {
        crate::hle::libs::agc_cmd::upload(ctx, src, dst, 4 * dwords);
        COUNTS[2].fetch_add(1, Relaxed);
    } else {
        game(ctx, dst, dst_dwords, src, src_dwords);
    }
    COUNTS[0].fetch_add(1, Relaxed);
    COUNTS[1].fetch_add(4 * src_dwords as u64, Relaxed);
    if super::memcheck::on() && src != 0 {
        super::memcheck::staging(src, 4 * src_dwords as u64);
    }
}

/// For the status report.
pub fn status() -> String {
    let u = |i: usize| crate::native_rt::shadow::UPLOADS[i].load(Relaxed);
    let uploads = if native() { format!("; the pre-walk wrote {} uploads ({} MiB, {} cut short) as CP writes", u(0), u(2) >> 20, u(1)) } else { String::new() };
    format!("    half: the engine's GPU copies from staging memory: {} ({} MiB of sources), {} made uploads{uploads}\n", COUNTS[0].load(Relaxed), COUNTS[1].load(Relaxed) >> 20, COUNTS[2].load(Relaxed))
}

crate::own::own! {
    copy (also): 0x914e10, fn(u64, u64, i32, u64, u32), copy;
}
