//! Diagnosis (`DS_HOST_HEAP=<KiB>`, `<bytes>b`): what holds the memory of the port's own heap (`heap`). Every piece of at least so many KiB is noted with the calls that asked for it until it is given back, the smaller ones
//! are counted by their size, and every 64th of them, by where it lies, is noted as well and counts for 64. `hostheap` (control command) sums them up into hostheap.txt in the run's folder: who asked (places in the program, for an llvm-symbolizer), how many, how much.

use std::cell::Cell;
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering::Relaxed};

/// The least that is noted, in bytes; 0: nothing is counted at all.
static LEAST: AtomicUsize = AtomicUsize::new(0);
/// Bytes and pieces there now of the smaller ones, by the power of two their size is up to.
static SMALL: [[AtomicI64; 2]; 32] = [const { [const { AtomicI64::new(0) }; 2] }; 32];
type Chain = [usize; 12];
static LARGE: parking_lot::Mutex<Option<std::collections::HashMap<usize, (usize, Chain)>>> = parking_lot::Mutex::new(None);

thread_local! {
    /// This thread is noting one: what it asks for itself isn't noted.
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

/// Once the program runs (nothing before is counted: it is little).
pub fn start() {
    let of = |v: String| match v.trim().strip_suffix('b') {
        Some(b) => b.parse::<usize>().ok(),
        None => v.trim().parse::<usize>().ok().map(|n| n << 10),
    };
    let n = std::env::var("DS_HOST_HEAP").ok().and_then(of).unwrap_or(0);
    if n > 0 {
        *LARGE.lock() = Some(Default::default());
        LEAST.store(n, Relaxed);
    }
}

/// One of the smaller ones that is noted.
const EACH: usize = 64;
fn sampled(p: usize) -> bool {
    (p >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58 == 0
}

fn class(n: usize) -> usize {
    (n.max(1).next_power_of_two().trailing_zeros() as usize).min(31)
}

#[inline]
pub fn came(p: *mut u8, n: usize) {
    if LEAST.load(Relaxed) != 0 && !p.is_null() {
        noted(p as usize, n);
    }
}

#[inline]
pub fn went(p: *mut u8, n: usize) {
    if LEAST.load(Relaxed) != 0 {
        gone(p as usize, n);
    }
}

#[cold]
fn noted(p: usize, n: usize) {
    if n < LEAST.load(Relaxed) {
        SMALL[class(n)][0].fetch_add(n as i64, Relaxed);
        SMALL[class(n)][1].fetch_add(1, Relaxed);
        if !sampled(p) {
            return;
        }
    }
    if INSIDE.with(|c| c.replace(true)) {
        return;
    }
    let mut c = [std::ptr::null_mut(); 12];
    // SAFETY: as many places as it is told of.
    unsafe { windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(3, 12, c.as_mut_ptr(), std::ptr::null_mut()) };
    if let Some(m) = LARGE.lock().as_mut() {
        m.insert(p, (n, c.map(|a| a as usize)));
    }
    INSIDE.with(|c| c.set(false));
}

#[cold]
fn gone(p: usize, n: usize) {
    if n < LEAST.load(Relaxed) {
        SMALL[class(n)][0].fetch_sub(n as i64, Relaxed);
        SMALL[class(n)][1].fetch_sub(1, Relaxed);
        if !sampled(p) {
            return;
        }
    }
    if INSIDE.with(|c| c.replace(true)) {
        return;
    }
    if let Some(m) = LARGE.lock().as_mut() {
        m.remove(&p);
    }
    INSIDE.with(|c| c.set(false));
}

pub fn report() {
    let was = INSIDE.with(|c| c.replace(true));
    let all: Vec<(usize, Chain)> = LARGE.lock().as_ref().map(|m| m.values().copied().collect()).unwrap_or_default();
    INSIDE.with(|c| c.set(was));
    let mut by = std::collections::HashMap::<Chain, (usize, usize)>::new();
    let least = LEAST.load(Relaxed);
    for (n, c) in &all {
        let (e, k) = (by.entry(*c).or_default(), if *n < least { EACH } else { 1 });
        *e = (e.0 + n * k, e.1 + k);
    }
    let mut l: Vec<_> = by.into_iter().collect();
    l.sort_by_key(|x| std::cmp::Reverse(x.1.0));
    // SAFETY: the program's own module.
    let base = unsafe { windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(std::ptr::null()) } as usize;
    let small: Vec<String> = SMALL.iter().enumerate().filter(|(_, s)| s[1].load(Relaxed) > 0).map(|(k, s)| format!("# up to {} bytes: {} MiB in {}\n", 1usize << k, s[0].load(Relaxed) >> 20, s[1].load(Relaxed))).collect();
    let text = small.concat() + &l.iter().map(|(c, (n, k))| format!("{n} {k} {}\n", c.iter().take_while(|a| **a != 0).map(|a| format!("{:x}", a.wrapping_sub(base))).collect::<Vec<_>>().join(" "))).collect::<String>();
    crate::info!("hostheap: {} pieces of at least {} KiB, {} MiB; smaller ones {} MiB in {}", all.iter().filter(|x| x.0 >= least).count(), least >> 10, all.iter().map(|x| x.0).filter(|n| *n >= least).sum::<usize>() >> 20, SMALL.iter().map(|s| s[0].load(Relaxed)).sum::<i64>() >> 20, SMALL.iter().map(|s| s[1].load(Relaxed)).sum::<i64>());
    if let Some(d) = crate::run_dir() {
        let _ = std::fs::write(d.join("hostheap.txt"), text);
    }
}
