//! Diagnosis (`DS_GAME_HEAP=<KiB>`): who in the game holds its memory. Every piece of at least so many KiB the engine's heaps hand out (eboot+0x7f9cf0) is noted with the calls that asked for it, until
//! it is given back (eboot+0x7fa380). `heapwho [<seconds>]` (control command) sums them up by who asked: how much is live, how much of it lies in the PC's memory, and with a time how much of that is
//! touched meanwhile.

use crate::own::own;
use parking_lot::Mutex;
use std::collections::{BTreeMap, HashMap};

/// The calls above one, the nearest first.
type Chain = [u64; 6];

own! {
    allocate(also): 0x7f9cf0, fn(u64, u64, u32, u32) -> u64, allocate;
}

/// The engine's command buffers: the object, where its memory begins, its bytes, what is called when it is full.
static COMMANDS: Mutex<BTreeMap<u64, (u64, u64, u64)>> = Mutex::new(BTreeMap::new());
/// What they came to use, by their size and that call: how many, the most commands, the most data (which goes from the end down), the most of both, how many needed up to 2^k KiB.
type Used = (u64, u64, u64, u64, [u64; 16]);
static USED: Mutex<BTreeMap<(u64, u64), Used>> = Mutex::new(BTreeMap::new());

/// A command buffer of the engine's begins (`render::contexts`): its object, its memory, what it calls when it is full.
pub fn commands(object: u64, memory: u64, bytes: u64, full: u64) {
    if !wanted() {
        return;
    }
    static LOOKS: std::sync::Once = std::sync::Once::new();
    LOOKS.call_once(|| _ = std::thread::Builder::new().name("heapwho-commands".into()).spawn(looks));
    let mut g = COMMANDS.lock();
    if let Some(was) = g.insert(object, (memory, bytes, full.wrapping_sub(crate::own::base()))) {
        used(object, was);
    }
}

/// Adds what one has used so far, if it is still the one it was.
fn used(object: u64, (memory, bytes, full): (u64, u64, u64)) -> bool {
    if !crate::mem::readable(object, 48) {
        return false;
    }
    // SAFETY: readable just now.
    let [begin, end, up, down] = std::array::from_fn(|k| unsafe { ((object + 8 * k as u64) as *const u64).read_unaligned() });
    if begin != memory || end != memory + (bytes & !3) || up < begin || down > end || up > down {
        return false;
    }
    let (c, d) = (up - begin, end - down);
    let mut g = USED.lock();
    let u = g.entry((bytes, full)).or_default();
    (u.1, u.2, u.3) = (u.1.max(c), u.2.max(d), u.3.max(c + d));
    u.4[(((c + d) >> 10).next_power_of_two().trailing_zeros() as usize).min(15)] += 1;
    u.0 += 1;
    true
}

/// Every few milliseconds: a frame's are there for two or three frames after they were filled.
fn looks() {
    loop {
        std::thread::sleep(std::time::Duration::from_millis(4));
        let l: Vec<(u64, (u64, u64, u64))> = COMMANDS.lock().iter().map(|(a, b)| (*a, *b)).collect();
        for (a, b) in l {
            if !used(a, b) {
                COMMANDS.lock().remove(&a);
            }
        }
    }
}

fn command_buffers() -> String {
    let kib = |n: u64| n >> 10;
    USED.lock().iter().map(|(k, u)| format!("\n  {} KiB each (full: eboot+{:#x}): looked at {} times; the most commands {} KiB, data {} KiB, both {} KiB; up to 1 KiB, 2, 4 ...: {:?}", kib(k.0), k.1, u.0, kib(u.1), kib(u.2), kib(u.3), u.4)).collect()
}

/// The least that is noted, in bytes; 0: nothing is.
fn least() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_GAME_HEAP").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 10)
}

pub fn wanted() -> bool {
    least() != 0
}

/// Address -> bytes, the heap asked, who asked.
static LIVE: Mutex<BTreeMap<u64, (u64, u64, Chain)>> = Mutex::new(BTreeMap::new());

extern "sysv64" fn allocate(size: u64, tag: u64, align: u32, flags: u32) -> u64 {
    let Some(f) = own::allocate() else { return 0 };
    let at = f(size, tag, align, flags);
    if at != 0 && size >= least() {
        let l = crate::exception::current_guest_returns(6, &crate::exception::readable);
        let mut g = LIVE.lock();
        // (A frame's heap gives all of its own back at once and says nothing: what lay where this lies now is gone.)
        let gone: Vec<u64> = g.range(..at + size).rev().take_while(|x| *x.0 + x.1 .0 > at || *x.0 + (64 << 20) > at).filter(|x| *x.0 + x.1 .0 > at).map(|x| *x.0).collect();
        gone.iter().for_each(|a| _ = g.remove(a));
        g.insert(at, (size, tag, std::array::from_fn(|k| l.get(k).copied().unwrap_or(0))));
    }
    at
}

/// The engine gives one back (its heaps' free, which is `render::buffers`').
pub fn freed(at: u64) {
    if wanted() && at != 0 {
        LIVE.lock().remove(&at);
    }
}

/// The table, only where it is asked for.
pub fn hooks() -> Vec<crate::own::Replace> {
    if wanted() { table() } else { Vec::new() }
}

/// By who asked, the most first.
pub fn report(after: Option<u64>) {
    use windows_sys::Win32::System::ProcessStatus::EmptyWorkingSet;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let all: Vec<(u64, u64, u64, Chain)> = LIVE.lock().iter().map(|(a, (n, t, c))| (*a, *n, *t, *c)).collect();
    // (Whichever of its heaps: each of the engine's job threads has some of its own.)
    let all: Vec<(u64, u64, u64, Chain)> = all.into_iter().map(|(a, n, _, c)| (a, n, 0, c)).collect();
    let count = || -> HashMap<(u64, Chain), u64> {
        let mut m = HashMap::new();
        for (a, n, t, c) in &all {
            *m.entry((*t, *c)).or_insert(0) += crate::mem::resident(a & !0xFFF, (n + (a & 0xFFF)).next_multiple_of(0x1000));
        }
        m
    };
    let now = count();
    // (Piece by piece into the run's folder, with what each begins with: the game's data, never published.)
    let there: Vec<u64> = all.iter().map(|(a, n, ..)| crate::mem::resident(a & !0xFFF, (n + (a & 0xFFF)).next_multiple_of(0x1000))).collect();
    let heads: Vec<String> = all.iter().map(|(a, n, ..)| {
        let mut b = [0u8; 48];
        let n = (*n).min(48) as usize;
        if crate::mem::readable(*a, n as u64) {
            // SAFETY: readable just now; the game's to change meanwhile.
            unsafe { std::ptr::copy_nonoverlapping(*a as *const u8, b.as_mut_ptr(), n) };
        }
        b.iter().map(|&c| if (32..127).contains(&c) { c as char } else { '.' }).collect()
    }).collect();
    let then = after.map(|s| {
        // SAFETY: takes no pointers; the pages come back as they are touched.
        unsafe { EmptyWorkingSet(GetCurrentProcess()) };
        std::thread::sleep(std::time::Duration::from_secs(s));
        count()
    });
    let left: Vec<u64> = all.iter().map(|(a, n, ..)| crate::mem::resident(a & !0xFFF, (n + (a & 0xFFF)).next_multiple_of(0x1000))).collect();
    if let Some(d) = crate::run_dir() {
        let base = crate::own::base();
        // (And how many of its windows of 64 KiB the card came to, `render::needs`.)
        let needed = |a: u64, n: u64| (a >> 16..=(a + n - 1) >> 16).filter(|&w| crate::render::needs::came(w) == Some(true)).count();
        let text: String = all.iter().enumerate().map(|(k, (a, n, _, c))| format!("{a:x} {n} {} {} {:x} {:x} {:x} {} {}\n", there[k], left[k], c[0].wrapping_sub(base), c[1].wrapping_sub(base), c[2].wrapping_sub(base), needed(*a, *n), heads[k])).collect();
        let _ = std::fs::write(d.join("heapwho.txt"), text);
    }
    let mut by: HashMap<(u64, Chain), (u64, u64, u64)> = HashMap::new();
    for (a, n, t, c) in &all {
        let e = by.entry((*t, *c)).or_insert((0, 0, *a));
        (e.0, e.1) = (e.0 + n, e.1 + 1);
    }
    let mut l: Vec<_> = by.into_iter().collect();
    l.sort_by_key(|x| std::cmp::Reverse(x.1 .0));
    let base = crate::own::base();
    let mut s = format!("heapwho: {} pieces of at least {} KiB, {} MiB, {} there", all.len(), least() >> 10, all.iter().map(|x| x.1).sum::<u64>() >> 20, now.values().sum::<u64>() >> 20);
    if let (Some(t), Some(n)) = (&then, after) {
        s += &format!(", {} touched within {n} s", t.values().sum::<u64>() >> 20);
    }
    for ((tag, c), (n, k, at)) in l.iter().take(70) {
        let who: Vec<String> = c.iter().filter(|a| **a != 0).map(|a| format!("{:#x}", a.wrapping_sub(base))).collect();
        s += &format!("\n  {:7.1} MiB in {:5}, {:7.1} there", *n as f64 / 1048576.0, k, now[&(*tag, *c)] as f64 / 1048576.0);
        if let Some(t) = &then {
            s += &format!(", {:6.1} touched", t[&(*tag, *c)] as f64 / 1048576.0);
        }
        s += &format!(", one at {at:#x}: {}", who.join(" < "));
    }
    crate::info!("{s}");
    crate::info!("heapwho: the engine's command buffers, {} now:{}", COMMANDS.lock().len(), command_buffers());
}
