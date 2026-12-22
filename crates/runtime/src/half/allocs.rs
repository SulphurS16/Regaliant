//! The engine's allocate for every heap (eboot+0x7f9cf0: size, tag, alignment, flags; the C
//! library's `malloc` and `new` go through it too) through the table with a thunk to the game's own:
//! each block it gives out told to the frame builder, for which whatever a GPU left there is dead
//! (`native_rt::pages::given`). In the table only with the builder: it is called millions of times.
//!
//! `DS_HALF_ALLOCS=1` (diagnosis, the memory takeover's next maker): who allocates the memory the
//! game writes every frame. Each allocation of `DS_HALF_ALLOCS_MIN` bytes or more (default 256 KiB)
//! is kept with its size, alignment, heap tag and the game's call chain, and the largest callers by
//! bytes and count reported; with the frame builder also whose memory it copied to its card
//! (`copied`), the memory of the game's the CPU writes and the GPU reads.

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
/// Call chains (the game's return addresses) and their key, allocations and bytes. (Named only when they are told: named at each
/// allocation of 1 KiB or more, a start took minutes.)
static CHAINS: Mutex<Option<HashMap<Chain, (u32, u64, u64)>>> = Mutex::new(None);
type Chain = [u64; 6];

fn named(c: &Chain) -> String {
    c.iter().filter(|&&a| a != 0).map(|&a| crate::exception::describe(a)).collect::<Vec<_>>().join(" <- ")
}
static CALLS: AtomicU64 = AtomicU64::new(0);

/// Whose memory went to the frame builder's card: a call chain's key, or the MiB where no allocation
/// kept holds it; copies, bytes and one of the addresses.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Whose {
    Chain(u32),
    Mib(u64),
}
static COPIED: Mutex<Option<HashMap<Whose, (u64, u64, u64)>>> = Mutex::new(None);

/// The frame builder copied guest [a, a + n) to its card.
pub fn copied(a: u64, n: u64) {
    if !on() {
        return;
    }
    let whose = {
        let g = KEPT.lock();
        match g.as_ref().and_then(|g| g.range(..=a).next_back()) {
            Some((&b, &(s, k))) if a < b + s => Whose::Chain(k),
            _ => Whose::Mib(a >> 20),
        }
    };
    let mut g = COPIED.lock();
    let e = g.get_or_insert_with(Default::default).entry(whose).or_insert((0, 0, a));
    e.0 += 1;
    e.1 += n;
}

/// The copies' owners since the last call, by bytes; then counted anew.
pub fn copied_status(frames: u64) -> Vec<String> {
    let Some(g) = COPIED.lock().take() else { return Vec::new() };
    let mut v: Vec<_> = g.into_iter().collect();
    v.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
    let names: HashMap<u32, String> = CHAINS.lock().as_ref().map(|g| g.iter().map(|(c, e)| (e.0, named(c))).collect()).unwrap_or_default();
    v.iter()
        .take(24)
        .map(|(w, (n, b, a))| {
            let who = match w {
                Whose::Chain(k) => names.get(k).cloned().unwrap_or_default(),
                Whose::Mib(m) => format!("no allocation kept, the MiB {:#x}", m << 20),
            };
            format!("{:.1} KiB a frame in {:.1} copies (one at {a:#x}): {who}", *b as f64 / 1024.0 / frames as f64, *n as f64 / frames as f64)
        })
        .collect()
}

extern "sysv64" fn alloc(size: u64, tag: u64, align: u32, flags: u32) -> u64 {
    let Some(game) = own::alloc() else { return 0 };
    let p = game(size, tag, align, flags);
    if p != 0 {
        crate::native_rt::pages::given(p, size);
    }
    if !on() {
        return p;
    }
    CALLS.fetch_add(1, Relaxed);
    if p == 0 || size < min_bytes() {
        return p;
    }
    let l = crate::exception::current_guest_returns(6, &crate::exception::readable);
    let chain: Chain = std::array::from_fn(|k| l.get(k).copied().unwrap_or(0));
    let key = {
        let mut g = CHAINS.lock();
        let g = g.get_or_insert_with(Default::default);
        let n = g.len() as u32;
        let e = g.entry(chain).or_insert((n, 0, 0));
        e.1 += 1;
        e.2 += size;
        e.0
    };
    let mut g = KEPT.lock();
    let g = g.get_or_insert_with(Default::default);
    // (Older ones in its place are gone.)
    while let Some((&b, _)) = g.range(..p + size).next_back().filter(|(b, v)| **b + v.0 > p) {
        g.remove(&b);
    }
    g.insert(p, (size, key));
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
    let chain = CHAINS.lock().as_ref()?.iter().find(|(_, v)| v.0 == key).map(|(c, _)| named(c))?;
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
        let mut v: Vec<(&Chain, &(u32, u64, u64))> = g.iter().collect();
        v.sort_by(|a, b| b.1 .2.cmp(&a.1 .2));
        s += &format!("    half: allocations: {} calls, {} of {} KiB or more by {} call chains; by bytes:\n", CALLS.load(Relaxed), v.iter().map(|e| e.1 .1).sum::<u64>(), min_bytes() >> 10, v.len());
        for (c, (_, n, b)) in v.iter().take(12) {
            s += &format!("      {} MiB in {n}: {}\n", b >> 20, named(c));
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
