//! The library's wait until the GPU has finished the work before it (eboot+0x1d18c80; its barrier
//! function, eboot+0x1d18830, calls it with an end-of-pipe event when a barrier waits for
//! everything). Four commands: a data command whose words hold a label, the label written 0, a
//! release at the end of the pipe writing it 1, a wait until it is 1; then the label's cache line
//! made visible.
//!
//! The game's own builds the four commands through the port's functions in a 1 KiB buffer on its
//! stack, copies them into the command buffer and patches the copies there. That copy was the only
//! command of the stream not written in place by the port's functions (the census, SURVEY.md),
//! so the engine's list of commands (`agc::tape`) missed them. This one writes them in place, in the
//! same order with the same arguments, through the same functions.

use crate::hle::libs::agc_cmd as cmd;

/// `cb` the command buffer object; `event` the release's event (a byte).
extern "sysv64" fn drain(cb: u64, event: u32) {
    unsafe {
        let zero = 0u32;
        let nop = cmd::sceAgcCbNop(cb, 10);
        let write = cmd::sceAgcDcbWriteData(cb, 4, 0, 0, &zero, 1, 0, 1);
        let release = cmd::sceAgcCbReleaseMem(cb, event & 0xFF, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0);
        let wait = cmd::sceAgcDcbWaitRegMem(cb, 0, 3, 0, 0, 0, 1, 0xFFFF_FFFF, 400);
        DRAINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if nop == 0 || write == 0 || release == 0 || wait == 0 {
            // (The game's own would patch addresses that aren't its commands then.)
            crate::warn!("half: the wait for the work before could not write its commands in {cb:#x} (out of command memory)");
            return;
        }
        // The label: the data command's first payload word, 8 bytes aligned.
        let label = (nop + 4 + 7) & !7;
        cmd::sceAgcWriteDataPatchSetAddressOrOffset(write, label);
        cmd::sceAgcWaitRegMemPatchAddress(wait, label);
        cmd::sceAgcQueueEndOfPipeActionPatchAddress(release, label);
        cmd::sceAgcDcbAcquireMem(cb, 1, 0, 0x9000, label, 0x20, 400);
    }
}

static DRAINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// For the status report.
pub fn status() -> String {
    format!("    half: the wait for the work before written in place {} times\n", DRAINS.load(std::sync::atomic::Ordering::Relaxed))
}

crate::own::own! {
    drain_all: 0x1d18c80, fn(u64, u32), drain;
}
