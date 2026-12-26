//! What the card works out for the processor in the middle of a frame: which of the static world's objects each view
//! sees (docs/native/WAITS.md, nos. 4 and 7), one bit an object, a dword a group of the program.
//!
//! The engine takes these masks' memory from its frame's heap for results (tag 0x2f64408), which the processor reads. A
//! program that writes one dword a group there sends each by itself over the bus: the shadow views' masks took the
//! card 8 of the 30 ms of a frame of the courtyard, 63 us for each of 129 small dispatches (2026-12-22). So their memory
//! is ours, with two sides: the programs write the card's own memory, and what they left comes over in one copy before the
//! label that says it is there (`agc::build`, `Space::results`).
//!
//! The two functions that record these dispatches take the memory right before (`CALLS`), and the dispatch they record next
//! says what it leaves (`leaves`, asked by the library's writer).

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::*};

/// Where it lies: behind `buffers`' addresses, inside the table's span (64 KiB pieces).
const FROM: u64 = 0x17_F000_0000;
const UPTO: u64 = 0x17_FB00_0000;
/// A ring, used round and round: some hundred frames of the courtyard.
const SIZE: u64 = agc::space::RESULTS;
/// It is given out in these pieces to be sure that a place is old enough when its turn comes again: so many flips.
const PIECE: u64 = SIZE / 16;
const REST: u64 = 4;

/// The heap's allocate (size, tag, alignment, flags), and its calls that take a mask's memory: the first of each function
/// with how many masks it takes one after another, the others.
/// - 0xa20750: a set of objects for one shadow view, two masks (its programs: 2a5524357384c21f and three like it).
/// - 0xa1f930: a set for the main view, four.
const ALLOCATE: u32 = 0x7f9cf0;
const TWO: u32 = 0xa207e3;
const FOUR: u32 = 0xa1f9ee;
const NEXT: [u32; 4] = [0xa20834, 0xa1fa3b, 0xa1fa88, 0xa1fad5];

/// Bytes given out so far, and when each piece was used last: (the round, the flip) as round << 48 | flip.
static GIVEN: AtomicU64 = AtomicU64::new(0);
static PIECES: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
/// Masks taken here, and those the game's own heap had to give.
static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

thread_local! {
    /// The next mask's place and the size of each (0: the game's own); what the next dispatch leaves.
    static AFTER: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
    static LEAVES: Cell<u32> = const { Cell::new(0) };
}

/// The memory, made at the first use; None: it can't be had.
fn base() -> Option<u64> {
    static BASE: OnceLock<Option<u64>> = OnceLock::new();
    *BASE.get_or_init(|| {
        let made = (|| {
            let at = crate::mem::MEM.lock().alloc_addresses(FROM, UPTO, SIZE, false, "results of the card's").map_err(|e| format!("{e:?}"))?;
            crate::sections::map_watched(at, SIZE)?;
            let space = super::space().ok_or("no card")?;
            // SAFETY: memory just made, ours, for good.
            unsafe { space.results(at, at) }?;
            Ok::<u64, String>(at)
        })();
        match made {
            Ok(at) => {
                crate::info!("render: results: {} MiB at {at:#x} for what the card works out for the processor", SIZE >> 20);
                Some(at)
            }
            Err(e) => {
                crate::warn!("render: results: the card writes them into the game's own memory: {e}");
                None
            }
        }
    })
}

/// `n` bytes of the ring.
fn take(n: u64) -> Option<u64> {
    let base = base()?;
    let flip = crate::host::FRAMES.load(Relaxed) + 1;
    for _ in 0..2 {
        let at = GIVEN.fetch_add(n, Relaxed);
        if at % SIZE + n > SIZE {
            // (It would lie across the end: left.)
            continue;
        }
        // (The pieces it begins and ends in: not yet, where the last round came by too lately.)
        for k in [at, at + n - 1] {
            let (now, piece) = ((k / SIZE + 1) << 48 | flip, &PIECES[(k % SIZE / PIECE) as usize]);
            let was = piece.load(Relaxed);
            if was != now {
                if was != 0 && was >> 48 != now >> 48 && (was & 0xFFFF_FFFF_FFFF) + REST > flip {
                    return None;
                }
                piece.store(now, Relaxed);
            }
        }
        return Some(base + at % SIZE);
    }
    None
}

fn first(n: u64, size: u64, tag: u64, align: u32, flags: u32) -> u64 {
    let each = size.max(1).next_multiple_of(16);
    let took = if each * n < agc::build::LEAVES_MOST { crate::hle::libs::fiber::with_room(|| take(each * n)) } else { None };
    COUNTS[took.is_none() as usize].fetch_add(n, Relaxed);
    match took {
        Some(at) => {
            AFTER.set((at + each, each));
            LEAVES.set(agc::build::leaves(at - base().unwrap_or(at), each * n));
            at
        }
        None => {
            AFTER.set((0, 0));
            game(size, tag, align, flags)
        }
    }
}

fn game(size: u64, tag: u64, align: u32, flags: u32) -> u64 {
    // SAFETY: the engine's function at its place in the module, as these calls name it.
    let f: extern "sysv64" fn(u64, u64, u32, u32) -> u64 = unsafe { std::mem::transmute(crate::own::base() + ALLOCATE as u64) };
    f(size, tag, align, flags)
}

extern "sysv64" fn two(size: u64, tag: u64, align: u32, flags: u32) -> u64 {
    first(2, size, tag, align, flags)
}
extern "sysv64" fn four(size: u64, tag: u64, align: u32, flags: u32) -> u64 {
    first(4, size, tag, align, flags)
}
extern "sysv64" fn next(size: u64, tag: u64, align: u32, flags: u32) -> u64 {
    let (at, each) = AFTER.get();
    if at == 0 {
        return game(size, tag, align, flags);
    }
    AFTER.set((at + each, each));
    at
}

/// What this thread's next dispatch leaves for the processor (`agc::tape::Op::Dispatch`), asked once.
#[inline]
pub fn leaves() -> u32 {
    if LEAVES.get() == 0 { 0 } else { LEAVES.replace(0) }
}

/// The calls answered here (`own::calls`). `DS_RENDER_RESULTS=0`: none, to compare.
pub fn calls() -> Vec<crate::own::Call> {
    if std::env::var("DS_RENDER_RESULTS").is_ok_and(|v| v.trim() == "0") {
        return Vec::new();
    }
    let call = |at: u32, ours: extern "sysv64" fn(u64, u64, u32, u32) -> u64| crate::own::Call { at, of: ALLOCATE, name: "memory of the views' masks", ours: ours as usize };
    [call(TWO, two), call(FOUR, four)].into_iter().chain(NEXT.map(|at| call(at, next))).collect()
}

pub fn status() -> String {
    let [a, b] = [0, 1].map(|i| COUNTS[i].load(Relaxed));
    if a + b == 0 {
        return String::new();
    }
    format!("    render: results: {a} masks in memory with two sides ({} MiB in all, {} rounds of it), {b} in the game's own\n", GIVEN.load(Relaxed) >> 20, GIVEN.load(Relaxed) / SIZE)
}
