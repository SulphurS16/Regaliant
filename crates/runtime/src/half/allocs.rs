//! `DS_HALF_ALLOCS=1` (diagnosis, the memory takeover's next maker): who allocates the memory the
//! game writes every frame. The engine's allocate for every heap (eboot+0x7f9cf0: size, tag,
//! alignment, flags; the C library's `malloc` and `new` go through it too) through the table with a
//! thunk to the game's own; each allocation of `DS_HALF_ALLOCS_MIN` bytes or more (default
//! 256 KiB) is kept with its size, alignment, heap tag and the game's call chain, and the largest
//! callers by bytes and count reported. In the table only when asked: it is called millions of
//! times.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_HALF_ALLOCS").ok().as_deref() == Some("1"))
}

fn min_bytes() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_HALF_ALLOCS_MIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256 << 10))
}

/// The allocations kept: address -> (size, the call chain's key).
static KEPT: Mutex<Option<std::collections::BTreeMap<u64, (u64, u32)>>> = Mutex::new(None);
/// Call chains by key: (the chain, allocations, bytes).
static CHAINS: Mutex<Option<HashMap<String, (u32, u64, u64)>>> = Mutex::new(None);
static CALLS: AtomicU64 = AtomicU64::new(0);

extern "sysv64" fn alloc(size: u64, tag: u64, align: u32, flags: u32) -> u64 {
    let Some(game) = own::alloc() else { return 0 };
    let p = game(size, tag, align, flags);
    CALLS.fetch_add(1, Relaxed);
    if p == 0 || size < min_bytes() {
        return p;
    }
    let chain = crate::exception::current_guest_frames(6).join(" <- ");
    let key = {
        let mut g = CHAINS.lock();
        let g = g.get_or_insert_with(Default::default);
        let n = g.len() as u32;
        let e = g.entry(chain).or_insert((n, 0, 0));
        e.1 += 1;
        e.2 += size;
        e.0
    };
    KEPT.lock().get_or_insert_with(Default::default).insert(p, (size, key));
    p
}

/// The kept allocation holding `addr`: (base, size, its call chain).
pub fn holding(addr: u64) -> Option<(u64, u64, String)> {
    let (base, size, key) = {
        let g = KEPT.lock();
        let (&b, &(s, k)) = g.as_ref()?.range(..=addr).next_back()?;
        if addr >= b + s {
            return None;
        }
        (b, s, k)
    };
    let chain = CHAINS.lock().as_ref()?.iter().find(|(_, v)| v.0 == key).map(|(c, _)| c.clone())?;
    Some((base, size, chain))
}

/// For the status report: the callers by bytes, and the allocations holding the memory check's
/// hottest MiBs.
pub fn status(hot: &[u64]) -> String {
    if !on() {
        return String::new();
    }
    let mut s = String::new();
    if let Some(g) = CHAINS.lock().as_ref() {
        let mut v: Vec<(&String, &(u32, u64, u64))> = g.iter().collect();
        v.sort_by(|a, b| b.1 .2.cmp(&a.1 .2));
        s += &format!("    half: allocations: {} calls, {} of {} KiB or more by {} call chains; by bytes:\n", CALLS.load(Relaxed), v.iter().map(|e| e.1 .1).sum::<u64>(), min_bytes() >> 10, v.len());
        for (c, (_, n, b)) in v.iter().take(12) {
            s += &format!("      {} MiB in {n}: {c}\n", b >> 20);
        }
    }
    for &a in hot {
        match holding(a) {
            Some((b, n, c)) => s += &format!("      the hot MiB {a:#x} lies in the allocation {b:#x} (+{n:#x}) of {c}\n"),
            None => s += &format!("      the hot MiB {a:#x} lies in no allocation kept\n"),
        }
    }
    s
}

crate::own::own! {
    alloc (also): 0x7f9cf0, fn(u64, u64, u32, u32) -> u64, alloc;
}
