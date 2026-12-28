//! The memory of the engine's textures: address space of ours instead of its heap's (docs/native/AGC.md section 15).
//!
//! An image of ours holds a texture's pixels, so the game's memory for them is used only between a file's pixels arriving and
//! their upload, and never for what the card draws into. In the engine's heaps it was kept whole all the same and given to
//! the card with everything else there: 1.7 GiB in the courtyard (2026-12-22). So the engine gets addresses for it with
//! nothing behind them until something writes there (`sections::map_loose`); `memory::uploaded` gives that back again.
//! It asks in two ways:
//! - its heap's allocate (0x7f9cf0), at three places of its texture code (`SITES`): whole textures from files, targets;
//! - its virtual memory (0x7f9f70: reserve, commit, give back), which nothing but its texture code calls (ten places):
//!   streamed textures level by level, arrays slice by slice.
//!
//! It gives both up through its delayed free (`buffers::give_up`), but for the targets that go with the picture's size: those come out of arenas of its own (`RenderTargetArenaAllocator`), emptied as a whole before
//! they are made for another size, and their textures give nothing back (`leaves`). Nothing else ever lies at these addresses. **In its own heaps it does**: a texture's memory given up there goes to whoever asks next, still mapped. Taken for "behind images
//! only" and kept from the card, some of it came back as the index buffers of a dozen plants (run 20261222-054838) and as
//! file buffers.
//!
//! **The engine still counts it**: its streaming keeps textures nobody needs any more for as long as its pages are free,
//! and the card's memory would fill up over a long session. So where it asks how much is free (0x80d540, 0x80d4d0) it
//! hears what the console would say: its pages less what its textures and the buffers of `super::buffers` take with us.
//!
//! `DS_RENDER_IMPORT_ALL=1`: the engine's heap as ever, to compare.

use super::book::{Book, REST};
use parking_lot::Mutex;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Behind the table's span: no program of the card's has anything to look for there.
const FROM: u64 = 0x18_0000_0000;
const UPTO: u64 = 0x40_0000_0000;
const GRAIN: u64 = 64 << 10;
/// Address space costs nothing: taken in large pieces.
const PIECE: u64 = 256 << 20;

/// The heap's allocate (size, tag, alignment, flags), and the calls of it that ask for a texture's pixels: whole ones from
/// files (in 0x8fe750), and `CTexture::Create`'s two ways (0x8ffed0).
const ALLOCATE: u32 = 0x7f9cf0;
const SITES: [u32; 3] = [0x8fed02, 0x9001e3, 0x9009b6];
type Allocate = extern "sysv64" fn(u64, u64, u32, u32) -> u64;

/// What the engine asks of its virtual memory.
const COMMIT: u32 = 0;
const RESERVE: u32 = 1;
const GIVE_BACK: u32 = 2;

/// A texture's memory: its size, and how much of it the engine has committed.
struct Memory {
    size: u64,
    committed: u64,
}

struct All {
    book: Book,
    live: BTreeMap<u64, Memory>,
    /// Given up: address, size, the flip from which on it can be used again.
    resting: VecDeque<(u64, u64, u64)>,
    all: u64,
}

static ALL: Mutex<All> = Mutex::new(All { book: Book::new(), live: BTreeMap::new(), resting: VecDeque::new(), all: 0 });
/// One past the last address of theirs (0: there are none).
static END: AtomicU64 = AtomicU64::new(0);
/// Bytes committed now.
static BYTES: AtomicU64 = AtomicU64::new(0);

/// What textures and the card's own buffers would take of the engine's pages now.
pub fn taken() -> u64 {
    BYTES.load(Relaxed) + super::buffers::bytes()
}

fn ours(a: u64) -> bool {
    a >= FROM && a < END.load(Relaxed)
}

/// Addresses for `size` bytes; `whole`: all of it is in use from now on, as from a heap.
fn take(size: u64, whole: bool) -> Option<u64> {
    let size = size.checked_next_multiple_of(GRAIN).filter(|&n| n > 0)?;
    let memory = || {
        let committed = if whole { size } else { 0 };
        BYTES.fetch_add(committed, Relaxed);
        Memory { size, committed }
    };
    let mut g = ALL.lock();
    let flip = crate::host::FRAMES.load(Relaxed);
    while g.resting.front().is_some_and(|x| x.2 <= flip) {
        let (at, n, _) = g.resting.pop_front()?;
        // (What was still there of it.)
        crate::sections::loose_done(at, n);
        g.book.give(at, n);
    }
    if let Some((at, _)) = g.book.take(size) {
        g.live.insert(at, memory());
        g.all += 1;
        return Some(at);
    }
    let piece = size.max(PIECE);
    let at = match crate::mem::MEM.lock().alloc_addresses(FROM, UPTO, piece, true, "the engine's textures") {
        Ok(at) => at,
        Err(e) => {
            crate::warn!("render: textures: no address space for {piece:#x} bytes of pixels ({e:?}): the heap's own memory");
            return None;
        }
    };
    END.fetch_max(at + piece, Relaxed);
    g.book.add(at, piece, false);
    let (at, _) = g.book.take(size)?;
    g.live.insert(at, memory());
    g.all += 1;
    Some(at)
}

/// The engine commits [at, at + size) of a texture's memory, or gives it back.
fn count(at: u64, size: u64, more: bool) {
    let size = size.next_multiple_of(GRAIN);
    let mut g = ALL.lock();
    let Some(m) = g.live.range_mut(..=at).next_back().filter(|x| at < x.0 + x.1.size).map(|x| x.1) else { return };
    let before = m.committed;
    m.committed = if more { (before + size).min(m.size) } else { before.saturating_sub(size) };
    BYTES.fetch_add(m.committed.wrapping_sub(before), Relaxed);
}

/// In place of the engine's allocate at `SITES`.
extern "sysv64" fn allocate(size: u64, tag: u64, align: u32, flags: u32) -> u64 {
    if align as u64 <= GRAIN {
        if let Some(at) = take(size, true) {
            return at;
        }
    }
    // SAFETY: the engine's function at its place in the module, as these calls name it.
    let game: Allocate = unsafe { std::mem::transmute(crate::own::base() + ALLOCATE as u64) };
    game(size, tag, align, flags)
}

/// The engine's virtual memory: address (0 to reserve), size, what is asked, heap, alignment, options.
extern "sysv64" fn virtual_memory(at: u64, size: u64, how: u32, heap: u64, align: u32, options: u64) -> u64 {
    match how {
        RESERVE if align as u64 <= GRAIN => {
            if let Some(at) = take(size, false) {
                return at;
            }
        }
        // (A file's pixels come right after: there now, rather than 64 KiB by 64 KiB as they are written.)
        COMMIT if ours(at) => {
            crate::sections::loose_here(at, size);
            count(at, size, true);
            return at;
        }
        GIVE_BACK if ours(at) => {
            crate::sections::loose_done(at, size);
            count(at, size, false);
            return at;
        }
        _ => {}
    }
    own::virtual_memory().map_or(0, |game| game(at, size, how, heap, align, options))
}

/// The engine's pages free, less its own reserve and with it.
extern "sysv64" fn pages_free() -> u64 {
    own::pages_free().map_or(0, |game| game().saturating_sub(taken()))
}
extern "sysv64" fn pages_free_in_all() -> u64 {
    own::pages_free_in_all().map_or(0, |game| game().saturating_sub(taken()))
}

/// The engine gives `memory` up: whether it was one of these.
pub fn gone(memory: u64) -> bool {
    if !ours(memory) {
        return false;
    }
    let mut g = ALL.lock();
    match g.live.remove(&memory) {
        Some(m) => {
            BYTES.fetch_sub(m.committed, Relaxed);
            g.resting.push_back((memory, m.size, crate::host::FRAMES.load(Relaxed) + REST));
        }
        None => crate::error!("render: textures: {memory:#x} given up, which is no texture's memory of ours"),
    }
    true
}

/// The texture `t` is destroyed. One whose memory isn't its own by the engine's books (bit 2 at +0x64: an arena's) gives none back, and there is nothing to be heard when the arena is emptied that would do: two groups
/// of targets share one, which is emptied before each of them is made, in the same change of the size, while the first is in use here all the same. With us each has addresses of its own, and they are free once the
/// texture is gone. (Until 2026-12-28 each change of the size left some 230 targets' behind, a gigabyte that counted as in use, so that textures nobody saw went early. After 150 changes no addresses were left.)
pub fn leaves(t: u64) {
    // SAFETY: readable, just asked.
    let read = |a: u64| crate::mem::readable(a, 8).then(|| unsafe { std::ptr::read_volatile(a as *const u64) }).unwrap_or(0);
    if read(t + 0x60) >> 32 & 4 == 0 {
        return;
    }
    let flip = crate::host::FRAMES.load(Relaxed) + REST;
    // (Its pixels, and what the console keeps beside them.)
    for at in [0x98, 0xa0, 0xa8, 0xb0].map(|o| read(t + o)).into_iter().filter(|&a| ours(a)) {
        let mut g = ALL.lock();
        if let Some(m) = g.live.remove(&at) {
            BYTES.fetch_sub(m.committed, Relaxed);
            g.resting.push_back((at, m.size, flip));
        }
    }
}

crate::own::own! {
    virtual_memory (also): 0x7f9f70, fn(u64, u64, u32, u64, u32, u64) -> u64, virtual_memory;
    pages_free (also): 0x80d540, fn() -> u64, pages_free;
    pages_free_in_all (also): 0x80d4d0, fn() -> u64, pages_free_in_all;
}

/// The calls answered here (`own::calls`).
pub fn calls() -> Vec<crate::own::Call> {
    if super::memory::import_all() {
        return Vec::new();
    }
    SITES.iter().map(|&at| crate::own::Call { at, of: ALLOCATE, name: "a texture's memory", ours: allocate as Allocate as usize }).collect()
}

pub fn status() -> String {
    let g = ALL.lock();
    if g.all == 0 {
        return String::new();
    }
    let mib = |n: u64| n as f64 / 1048576.0;
    format!(
        "    render: textures: {} have addresses of ours for their memory ({:.0} MiB, of which the engine uses {:.0}; nothing behind them once their pixels are in their images), {} in all\n",
        g.live.len(),
        mib(g.live.values().map(|m| m.size).sum()),
        mib(BYTES.load(Relaxed)),
        g.all
    )
}
