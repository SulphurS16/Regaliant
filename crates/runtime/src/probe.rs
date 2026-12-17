//! `DS_WRITE_PROBE=1` (diagnosis): who writes a guest range nobody announced. A range armed here
//! (`arm`) is made read-only; the next write into it faults, and this module's exception handler
//! (called before the runtime's own) notes the writing instruction (the title's, by its place in
//! the executable, or the port's own) and its thread, makes the range writable again and lets the
//! write go on. One note per range and writer, at most a few ranges.
//!
//! The texture check (`native_rt::watch`, `DS_HALF_TEXCHECK`) arms a texture's region the first
//! time it finds a write there no known writer announced. The host's own writes into guest memory
//! (file reads, decompression) disarm a range first (`memhooks::host_write`), since a kernel write
//! into a read-only page fails instead of faulting, and so do the native imports before they
//! import a window (`imports::worker`). A diagnosis only, never in a normal run.

use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_WRITE_PROBE").ok().as_deref() == Some("1"))
}

/// Armed ranges: (base, size, what), the protection restored at their first write.
static ARMED: Mutex<Vec<(u64, u64, String)>> = Mutex::new(Vec::new());
/// Any range armed (the handler's quick test).
static ANY: AtomicBool = AtomicBool::new(false);
/// Ranges armed so far (a cap), writers noted.
static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
const MAX_RANGES: u64 = 16;

const PAGE: u64 = 4096;

/// Arms [base, base+size) (`what` names it in the note): read-only until its next write.
#[cfg(windows)]
pub fn arm(base: u64, size: u64, what: &str) {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, VirtualProtect, VirtualQuery};
    if !on() || size == 0 || COUNTS[0].load(Relaxed) >= MAX_RANGES {
        return;
    }
    install();
    let (lo, hi) = (base & !(PAGE - 1), (base + size).next_multiple_of(PAGE));
    // (Only plain read-write memory: pages another part protects stay its.)
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    if unsafe { VirtualQuery(lo as *const _, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 || info.Protect != PAGE_READWRITE || (info.BaseAddress as u64 + info.RegionSize as u64) < hi {
        return;
    }
    let mut g = ARMED.lock();
    if g.iter().any(|r| r.0 < hi && lo < r.0 + r.1) {
        return;
    }
    let mut old = 0u32;
    if unsafe { VirtualProtect(lo as *const _, (hi - lo) as usize, PAGE_READONLY, &mut old) } != 0 {
        g.push((lo, hi - lo, what.to_string()));
        ANY.store(true, Relaxed);
        COUNTS[0].fetch_add(1, Relaxed);
        crate::info!("probe: {what} [{lo:#x}, {hi:#x}) armed: its next writer will be named");
    }
}

#[cfg(not(windows))]
pub fn arm(_base: u64, _size: u64, _what: &str) {}

/// Disarms what overlaps [base, base+len) (the host is about to write there).
#[cfg(windows)]
pub fn disarm(base: u64, len: u64) {
    if !ANY.load(Relaxed) {
        return;
    }
    let mut g = ARMED.lock();
    g.retain(|r| {
        if r.0 < base + len && base < r.0 + r.1 {
            restore(r.0, r.1);
            crate::info!("probe: {} disarmed for the host's write of [{base:#x}, +{len:#x})", r.2);
            false
        } else {
            true
        }
    });
}

#[cfg(not(windows))]
pub fn disarm(_base: u64, _len: u64) {}

#[cfg(windows)]
fn restore(base: u64, size: u64) {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let mut old = 0u32;
    unsafe { VirtualProtect(base as *const _, size as usize, PAGE_READWRITE, &mut old) };
}

#[cfg(windows)]
fn install() {
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        unsafe { AddVectoredExceptionHandler(1, Some(handler)) };
    });
}

#[cfg(windows)]
unsafe extern "system" fn handler(info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS) -> i32 {
    const CONTINUE_EXECUTION: i32 = -1;
    const CONTINUE_SEARCH: i32 = 0;
    if !ANY.load(Relaxed) {
        return CONTINUE_SEARCH;
    }
    let (rec, ctx) = unsafe { (&*(*info).ExceptionRecord, &*(*info).ContextRecord) };
    // An access violation writing (information 0 = 1) at information 1.
    if rec.ExceptionCode != 0xC000_0005u32 as i32 || rec.NumberParameters < 2 || rec.ExceptionInformation[0] != 1 {
        return CONTINUE_SEARCH;
    }
    let at = rec.ExceptionInformation[1] as u64;
    // (A plain lock: no holder of it writes guest memory, so the faulting thread holds it never;
    // a `try_lock` passed a fault on as fatal while another thread armed a range.)
    let mut g = ARMED.lock();
    let Some(k) = g.iter().position(|r| r.0 <= at && at < r.0 + r.1) else { return CONTINUE_SEARCH };
    let (base, size, what) = g.remove(k);
    if g.is_empty() {
        ANY.store(false, Relaxed);
    }
    drop(g);
    restore(base, size);
    COUNTS[1].fetch_add(1, Relaxed);
    let rip = ctx.Rip;
    let who = if (crate::mem::GUEST_BASE..crate::mem::GUEST_END).contains(&rip) { crate::exception::describe_guest(rip) } else { crate::exception::host_symbol(rip) };
    let thread = std::thread::current().name().map(str::to_string).unwrap_or_else(|| format!("host thread {}", unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }));
    crate::warn!("probe: {what} written at {at:#x} by {who} (thread {thread}); disarmed");
    CONTINUE_EXECUTION
}

/// For the status report.
pub fn status() -> String {
    if !on() {
        return String::new();
    }
    format!("    probe: {} ranges armed, {} writers named, {} still armed\n", COUNTS[0].load(Relaxed), COUNTS[1].load(Relaxed), ARMED.lock().len())
}
