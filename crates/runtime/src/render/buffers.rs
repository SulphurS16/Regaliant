//! Buffers only the card uses, in the card's own memory (docs/native/PLAN.md section 3, docs/native/AGC.md section 15).
//!
//! In the PC's memory every access of the card's crosses the bus, and an atomic one waits there for its answer: the
//! courtyard's culling took 101 ms of two frames' work where it takes 28 in the card's own memory, and two programs that
//! count tiles took 17 and 6.5 ms each (`frame --own`, 2026-12-22). The engine makes every buffer with one function
//! (eboot+0x909460), whose flags say who uses it:
//! - 4 and not 1: programs of the card write it and programs of the card read it (what culling leaves, skinned
//!   vertices, particles, lists of lights, counters, arguments);
//! - none, with starting data: fixed, copied by the maker;
//! - 0x800 (the memory comes along) from the meshes' maker (`MESHES`): a mesh's streams, over the block its file was read
//!   into just before. The processor keeps that; the card gets a copy.
//!
//! These are made over addresses of ours, whole windows of the table that name the card's memory (`Space::own_new`), the
//! data put there (`Space::put`). The buffer's object says what it would have said, and the engine's delayed free
//! (0x903460), through which every buffer's memory goes, gives the address back to us. What the backend takes from the
//! card's heap itself at the start (culling's lists and counters, 112 MiB of indices the largest) comes here as well
//! (`BACKEND`).
//!
//! **The card's heap is the card's memory.** The engine has a heap shared with the processor and one for the card. What it
//! takes from the second directly comes here too (`HEAP`): the skinned vertices of characters, culling's lists and
//! counters, the data of the static world's instances, which the processor writes once, and the tables every draw reads
//! through (materials', meshes': docs/native/AGC.md section 19).
//!
//! **What the processor uses is lent to it.** Its addresses have nothing behind them otherwise. A touch faults, what the
//! card holds comes back into memory both can use (`Space::share`, a section by itself: `sections::Loan`), and the access
//! goes on there. After some quiet it goes back to the card (`tend`); touched again, the quiet asked for grows, and
//! what keeps coming back stays with the processor, as do its maker's next ones. What the processor is known to fill
//! first is lent from the start.
//!
//! **They move together** where the card's memory is nearly full (`All::tidy`). An area leaves its pieces of memory with holes everywhere: after some of them 967 of 1,658 MiB were in use (2026-12-25). What
//! lies in the emptiest piece goes into holes of the others, its addresses stay (`Space::moved`), and the piece goes back to the card.
//!
//! **The longest lists have memory only where they are used** where the card has little of it (`PARTLY`, `watch`). The engine makes them for the worst that can come: 112 MiB of indices its culling leaves,
//! 158 for what it tessellates, of which a place uses one or two. An eighth of each has memory of its own, and twice as much as soon as half of that is used; what goes beyond meanwhile isn't lost
//! (`gpu::Gpu::buffer_in_pages`).
//!
//! `DS_RENDER_OWN=0`: none of this, to compare. `DS_RENDER_OWN=check`: whether the processor changes a mesh's streams
//! after they were copied, looked at in every status report.

use super::book::{Book, REST};
use crate::hle::libs::fiber::with_room;
use crate::sections::Loan;
use agc::space::Home;
use parking_lot::Mutex;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Where they lie: addresses inside the table's span that the game's own mappings don't come near (its highest is
/// 0x14_7810_0000). Several times as many as there is memory for: a piece what lay in has moved out of keeps its own (`All::away`),
/// up to `AWAY` of them.
pub(super) const FROM: u64 = 0x15_8000_0000;
const UPTO: u64 = 0x17_F000_0000;
const AWAY: u64 = 5 << 30;
/// Each takes whole windows of the table, so that one can go back to shared memory without the others. Small ones share
/// windows with others of the same maker (4,472 of the courtyard's 5,778 hold 96 or 160 bytes).
const GRAIN: u64 = 1 << rdna::translate::WINDOW_SHIFT;
const SMALL: u64 = 32 << 10;
const SMALL_GRAIN: u64 = 256;
/// The card's memory is taken in pieces of at least this.
const PIECE: u64 = 32 << 20;

/// The maker's flags: written by the card's programs; those that change nothing here (0x10 an alignment, 0x100 a V# in
/// bytes, 0x2000 aligned to 64 KiB); the memory comes along.
const CARD_WRITES: u32 = 4;
const PLAIN: u32 = 0x10 | 0x100 | 0x2000;
const COMES_ALONG: u32 = 0x800;

/// The meshes' maker (0xaa06a0): where its call returns to.
const MESHES: u64 = 0xaa118f;

/// The heap's allocate (size, tag, alignment, flags), its short ways (0x80a520: flags 2; 0x80a4e0: size and tag alone, 8 and
/// 2) and its free, and the calls that take memory from the card's heap (tag 0x2ea0d18) by themselves:
/// - the backend's constructor (0x902630), the lists its culling writes and draws read: arguments (+0x908, +0xde0),
///   counters (+0x910), 112 MiB of indices (+0xde8). (Two more beside them, +0xdf0 and +0xdf8, the processor writes
///   every frame: left where they were.)
/// - `CRenderer::TryCreateMesh` (0x9d7fc0): a skinned mesh's vertices as they are on screen.
/// - The static world's instances (0xa22f80, 0xa234a0, 0xa23810, 0xa23ea0): bounds, matrices, how far each has faded, its
///   levels, arguments; and one block for all of a set's decals (0xadcf4d in 0xadc560: descriptors, 160 and 80 bytes each).
///   Filled by the processor right after. The card's programs write the fades every frame, in the PC's memory each word
///   by itself over the bus: 6 of 17 ms of a frame of the courtyard (2026-12-22).
/// - The materials' tables as the card has them (0xaa2270: 4 MiB, their constants and T#s), which only the engine's copy
///   programs write.
/// - A mesh's streams, 11 V# (0xb0 bytes): made with the mesh (0xaa0521, 0xaa05ed, 0xaa122e, 0xaa1696, 0xaa1c56) or with a
///   skinned one's vertices (0x9f70a0, four of them), filled right after and read by every draw.
///
/// (Not 0xb8ed1f, the programs' code, which our builder reads, nor 0xac6418, the textures' statistics.)
const ALLOCATE: u32 = 0x7f9cf0;
const ALLOCATE_SHORT: u32 = 0x80a520;
const ALLOCATE_SHORTEST: u32 = 0x80a4e0;
const HEAP: [(u32, u32); 6] = [(0x902bb4, ALLOCATE_SHORT), (0x902bef, ALLOCATE_SHORT), (0x902e3b, ALLOCATE), (0x902e6d, ALLOCATE), (0x9d8977, ALLOCATE), (0xaa2270, ALLOCATE)];
const FILLED: [u32; 11] = [0xa2304d, 0xa2312b, 0xa2352c, 0xa2354a, 0xa235e0, 0xa236a6, 0xa2373c, 0xa239b8, 0xa23ed4, 0xa23fc1, 0xadcf4d];
const STREAMS: [u32; 9] = [0xaa0521, 0xaa05ed, 0xaa122e, 0xaa1696, 0xaa1c56, 0x9f7aeb, 0x9f7ba1, 0x9f7c78, 0x9f7d4f];

/// What is lent goes back after this long without another one of its kind being taken; every time it comes again, after
/// four times as long; after so many times it stays.
const QUIET: Duration = Duration::from_secs(2);
const TIMES: u32 = 4;
/// How often that is looked after, and how much goes back at a time (the card copies it between two frames).
const TEND: Duration = Duration::from_millis(20);
const AT_ONCE: u64 = 4 << 20;
const LATER: Duration = Duration::from_secs(10);

/// Makers whose buffers the processor uses all the time, whatever their flags say: where their call returns to (as the
/// touches told, 2026-12-22, the courtyard).
/// - 0xa2df52: read back at 0xa2e731.
/// - 0x9f67dc: 32 bytes written at 0x9f6b96.
const SHARED: &[u64] = &[0xa2df52, 0x9f67dc];

/// Makers of lists that are as long as the longest there can ever be, filled from their beginning anew in every frame: the indices the static world's culling leaves, the tessellation's indices, corners and
/// work, the decals'.
const PARTLY: [u64; 5] = [0x902e72, 0xa2a464, 0xa2a432, 0xa2a4be, 0xa5449a];
/// `DS_RENDER_PART=<n>`: 0 they have all of their memory, 1 a part whatever the card has. Else where the system lets us have less than this.
const LITTLE: u64 = 10 << 30;

struct Buf {
    /// What it takes (rounded up).
    size: u64,
    /// It lies in a window of its maker's.
    small: bool,
    maker: u64,
    /// Which of the two books its place is in (`All::books`).
    book: usize,
}

/// Windows lent to the processor (a large buffer's all, or one of small ones): the memory, their place on the card, since
/// when, how often before.
struct Lent {
    loan: Loan,
    home: Home,
    since: Instant,
    before: u32,
}

/// What a maker's buffers came to: how many there are now, their bytes, how many it made in all.
#[derive(Default)]
struct Made {
    now: u64,
    bytes: u64,
    all: u64,
}

struct All {
    /// What stays as it was made, whose pieces can move (`All::tidy`); what the card writes, whose can't.
    books: [Book; 2],
    /// Each maker's windows for small ones, in either book.
    small: BTreeMap<(u64, usize), Book>,
    live: BTreeMap<u64, Buf>,
    /// Given up, and the flip from which on their places can be used again.
    resting: VecDeque<(u64, Buf, u64)>,
    makers: BTreeMap<u64, Made>,
    /// What is lent, by its first address; how often each was before; loans whose memory the card may still hold.
    lent: BTreeMap<u64, Lent>,
    before: BTreeMap<u64, u32>,
    leaving: Vec<Loan>,
    /// Makers whose buffers the processor touched: the first instruction, whether it wrote, how many touches.
    touched: BTreeMap<u64, (u64, bool, u32)>,
    /// Makers of what kept coming back, and how many of it.
    stay: BTreeMap<u64, u32>,
    /// How many went back to the card, their bytes.
    returned: (u64, u64),
    /// Pieces of the card's memory given back, their bytes.
    gone: (u64, u64),
    /// What was moved (a buffer, or a window of small ones): its address, and the places in the book whose memory it has; the same the other way round, with its size.
    lies: BTreeMap<u64, u64>,
    guests: BTreeMap<u64, (u64, u64)>,
    /// Pieces whose memory went back though their addresses still name what was moved out of them: where, how large, how many are left.
    away: BTreeMap<u64, (u64, u32)>,
    /// Their memory, until no work recorded before can read it any more.
    old: Vec<(agc::space::Place, u64)>,
    /// How much was moved, their bytes; one could not be: none are any more.
    moved: (u64, u64),
    stuck: bool,
    /// How often one waited because something wrote to it.
    busy: u64,
    /// Those with a part of their memory (`PARTLY`): address and size; what of them is being looked at, and since when.
    partly: Vec<(u64, u64)>,
    look: Option<(gpulayer::Buffer, u64, Vec<u64>)>,
    /// No more of them, why, and since when: asked again after `LATER`, an area later there may be room.
    full: Option<(String, Instant)>,
}

static ALL: Mutex<All> = Mutex::new(All {
    books: [Book::new(), Book::new()],
    small: BTreeMap::new(),
    live: BTreeMap::new(),
    resting: VecDeque::new(),
    makers: BTreeMap::new(),
    lent: BTreeMap::new(),
    before: BTreeMap::new(),
    leaving: Vec::new(),
    touched: BTreeMap::new(),
    stay: BTreeMap::new(),
    returned: (0, 0),
    gone: (0, 0),
    lies: BTreeMap::new(),
    guests: BTreeMap::new(),
    away: BTreeMap::new(),
    old: Vec::new(),
    moved: (0, 0),
    stuck: false,
    busy: 0,
    partly: Vec::new(),
    look: None,
    full: None,
});
/// One past the last address of theirs (0: there are none): asked at every fault and every free.
static END: AtomicU64 = AtomicU64::new(0);
/// Their bytes now (`pixels::taken`).
static BYTES: AtomicU64 = AtomicU64::new(0);

pub fn bytes() -> u64 {
    BYTES.load(Relaxed)
}

pub fn is_ours(a: u64) -> bool {
    ours(a)
}

fn ours(a: u64) -> bool {
    a >= FROM && a < END.load(Relaxed)
}

impl All {
    /// One past the last address from `a` on that is lent to the processor (`a` itself: nothing there).
    fn lent_upto(&self, a: u64) -> u64 {
        let mut at = a;
        while let Some((&lo, l)) = self.lent.range(..=at).next_back()
            && at < lo + l.loan.size()
        {
            at = lo + l.loan.size();
        }
        at
    }
}

/// How far from `a` on the processor has them now.
pub fn lent_upto(a: u64) -> u64 {
    ALL.lock().lent_upto(a)
}

/// What stands there, for our own threads: only while all of it is lent to the processor (their addresses have nothing behind them otherwise,
/// though the game's mappings name them all: 2026-12-23, a table read past the last lent window ended a run).
pub fn read(a: u64, out: &mut [u32]) -> bool {
    let g = ALL.lock();
    if g.lent_upto(a) < a + 4 * out.len() as u64 {
        return false;
    }
    // SAFETY: lent, and stays so while the lock is held.
    unsafe { std::ptr::copy_nonoverlapping(a as *const u32, out.as_mut_ptr(), out.len()) };
    true
}

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("DS_RENDER_OWN").is_ok_and(|v| v.trim() == "0"))
}

/// `DS_RENDER_OWN=check`: where a mesh's streams were copied from, and what lay there (a sum).
static FROM_MESH: Mutex<Option<BTreeMap<u64, (u64, u64, u64)>>> = Mutex::new(None);

fn checked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_RENDER_OWN").is_ok_and(|v| v.trim() == "check"))
}

fn sum(at: u64, size: u64) -> u64 {
    // SAFETY: readable (the callers looked), the game's to change meanwhile.
    let b = unsafe { std::slice::from_raw_parts(at as *const u8, size as usize) };
    b.chunks(8).fold(0xcbf2_9ce4_8422_2325u64, |h, c| {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        (h ^ u64::from_le_bytes(w)).wrapping_mul(0x0100_0000_01b3).rotate_left(23)
    })
}

/// `size` bytes in whole windows, and whether anything lay there before.
fn windows(book: &mut Book, space: &agc::space::Space, size: u64) -> Result<(u64, bool), String> {
    if let Some(x) = book.take(size) {
        return Ok(x);
    }
    let piece = size.max(PIECE);
    let at = crate::mem::MEM.lock().alloc_addresses(FROM, UPTO, piece, false, "the card's own buffers").map_err(|e| format!("{piece:#x} bytes of address space: {e:?}"))?;
    space.own_new(at, piece)?;
    END.fetch_max(at + piece, Relaxed);
    book.add(at, piece, false);
    book.take(size).ok_or_else(|| "a new piece without room".into())
}

impl All {
    /// A place for `size` bytes (rounded up already), holding zeros as new memory of the console's would.
    fn place(&mut self, space: &agc::space::Space, maker: u64, size: u64, small: bool, book: usize) -> Result<u64, String> {
        let (at, used) = if small {
            let own = self.small.entry((maker, book)).or_insert_with(Book::new);
            match own.take(size) {
                Some(x) => x,
                None => {
                    let (at, used) = windows(&mut self.books[book], space, GRAIN)?;
                    own.add(at, GRAIN, used);
                    own.take(size).ok_or("a new window without room")?
                }
            }
        } else {
            windows(&mut self.books[book], space, size)?
        };
        if used {
            let lo = at & !(GRAIN - 1);
            match self.lent.get(&lo).filter(|_| small) {
                // SAFETY: the loan's view of its whole window, nothing but `at`'s new owner to use that part of it.
                Some(l) => unsafe { std::ptr::write_bytes((l.loan.host() + (at - lo)) as *mut u8, 0, size as usize) },
                None => space.clear(at, size)?,
            }
        }
        Ok(at)
    }

    /// What has rested long enough can be used again.
    fn wake(&mut self) {
        let flip = crate::host::FRAMES.load(Relaxed);
        while self.resting.front().is_some_and(|x| x.2 <= flip) {
            let Some((at, b, _)) = self.resting.pop_front() else { return };
            if !b.small && self.lent.contains_key(&at) {
                // (Not back on the card yet: `tend`.)
                self.resting.push_back((at, b, flip + REST));
                return;
            }
            if b.small {
                if let Some(own) = self.small.get_mut(&(b.maker, b.book)) {
                    own.give(at, b.size);
                    // (Its windows that empty are anybody's again, but for one.)
                    let empty = own.empty(GRAIN);
                    for (w, n) in empty {
                        if !self.lent.contains_key(&w) {
                            self.free(w, n);
                        } else if let Some(own) = self.small.get_mut(&(b.maker, b.book)) {
                            own.add(w, n, true);
                        }
                    }
                }
            } else {
                self.free(at, b.size);
            }
        }
    }

    /// A list with an eighth of its memory. None: not on this card.
    fn part(&mut self, space: &agc::space::Space, size: u64) -> Option<u64> {
        let at = crate::mem::MEM.lock().alloc_addresses(FROM, UPTO, size, false, "the card's own buffers").ok()?;
        if let Err(e) = space.own_part(at, size, (size / 8).max(4 << 20)) {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| crate::info!("render: buffers: the longest lists have all of their memory: {e}"));
            crate::mem::MEM.lock().free_addresses(at, size);
            return None;
        }
        END.fetch_max(at + size, Relaxed);
        self.partly.push((at, size));
        Some(at)
    }

    /// Whether one of those is getting full: a few words from places in the second half of what it has are read back (what a longer frame left there stays, so none is missed), and where any holds something
    /// it gets twice as much.
    fn watch(&mut self, space: &agc::space::Space, gpu: &'static gpulayer::Gpu) {
        const WORDS: u64 = 1 << 10;
        const AT: [u64; 5] = [16, 20, 24, 28, 32];
        if let Some((back, n, of)) = self.look.take() {
            if gpu.finished() < n {
                self.look = Some((back, n, of));
                return;
            }
            // SAFETY: mapped, as large as was asked for, the card done with it.
            let words = unsafe { std::slice::from_raw_parts(back.ptr() as *const u32, of.len() * AT.len() * WORDS as usize / 4) };
            for (k, &at) in of.iter().enumerate() {
                let used = words.chunks(AT.len() * WORDS as usize / 4).nth(k).is_some_and(|w| w.iter().any(|&w| w != 0));
                let Some(has) = space.has(at).filter(|_| used) else { continue };
                match space.grow(at, has * 2) {
                    Ok(now) => crate::info!("render: buffers: the list at {at:#x} has {} MiB from now on, half of {} were in use", now >> 20, has >> 20),
                    Err(e) => crate::warn!("render: buffers: the list at {at:#x} can't grow: {e}"),
                }
            }
            return;
        }
        let of: Vec<(u64, u64)> = self.partly.iter().filter_map(|&(at, size)| Some((at, space.has(at).filter(|&h| h < size)?))).collect();
        if of.is_empty() {
            return;
        }
        let ask = || -> Result<(gpulayer::Buffer, u64), String> {
            let back = gpu.readback_buffer(of.len() as u64 * AT.len() as u64 * WORDS)?;
            let mut c = gpu.commands()?;
            c.buffers(gpulayer::Access::Work, gpulayer::Access::CopyFrom);
            c.barriers();
            let mut to = 0;
            for &(at, has) in &of {
                let p = space.find(at).ok_or("a list is gone")?;
                for k in AT {
                    // (The last: right behind what it has.)
                    c.copy_buffer(p.import.buffer(), (has / 32 * k) & !255, &back, to, WORDS);
                    to += WORDS;
                }
            }
            Ok((back, space.submit(vec![c.finish()], &mut |e| crate::warn!("render: buffers: {e}"))?))
        };
        match ask() {
            Ok((back, n)) => self.look = Some((back, n, of.iter().map(|x| x.0).collect())),
            Err(e) => {
                crate::warn!("render: buffers: the longest lists can't be looked at any more: {e}");
                self.partly.clear();
            }
        }
    }

    /// The place at `at` is free again: its own, or the one it was moved to.
    fn free(&mut self, at: u64, size: u64) {
        if let Some(k) = self.partly.iter().position(|x| x.0 == at) {
            self.partly.swap_remove(k);
            if let Some(space) = super::space() {
                space.unmap(at, size);
                crate::mem::MEM.lock().free_addresses(at, size);
            }
            return;
        }
        let mut give = |at: u64| self.books.iter_mut().filter(|b| b.has(at)).for_each(|b| b.give(at, size));
        let Some(hole) = self.lies.remove(&at) else { return give(at) };
        let Some(space) = super::space() else { return };
        match space.given(at, size, hole) {
            Ok(()) => give(hole),
            // (Lost for the rest of the session: nothing else may come to lie there.)
            Err(e) => return crate::error!("render: buffers: the place of {at:#x}+{size:#x} at {hole:#x} can't be used again: {e}"),
        }
        self.guests.remove(&hole);
        let Some((&piece, left)) = self.away.range_mut(..=at).next_back() else { return };
        left.1 -= 1;
        if left.1 == 0 {
            let n = left.0;
            self.away.remove(&piece);
            space.unmap(piece, n);
            crate::mem::MEM.lock().free_addresses(piece, n);
        }
    }

    /// What lies in the emptiest piece of the card's memory goes into the holes of others, and the piece back to the card: one, if there is one like that.
    fn tidy(&mut self, space: &agc::space::Space) -> bool {
        if self.away.values().map(|a| a.0).sum::<u64>() > AWAY {
            return false;
        }
        // (**Only what never changes.** A recording names indices and arguments where they lie on the card, and the programs before them in the same recording write them through the table: one recorded
        // before a move and sent after it would draw with the last frame's. It is little that this leaves: 130 MiB more where the most is in use, 2026-12-25.)
        let mut l: Vec<_> = (0..if moves() == 4 { 2 } else { 1 }).flat_map(|k| self.books[k].loose().into_iter().map(move |l| (k, l))).collect();
        if matches!(moves(), 2 | 3) {
            static TURN: AtomicU64 = AtomicU64::new(0);
            let t = TURN.fetch_add(1, Relaxed) as usize;
            let k = if moves() == 3 { t % 2 } else { 0 };
            l = self.books[k].any(t).map(|x| (k, x)).into_iter().collect();
            // (Room for it, in a piece of its own.)
            if let Ok((at, _)) = windows(&mut self.books[k], space, PIECE) {
                self.books[k].give(at, PIECE);
            }
        }
        for (k, (piece, n, used)) in l {
            // (Not while the processor has some of it.)
            if self.lent.range(piece..piece + n).next().is_some() || self.guests.range(piece..piece + n).any(|g| self.lent.contains_key(&g.1.0)) {
                continue;
            }
            // All that lies there: its address, its size, its place in the book.
            let mut all: Vec<(u64, u64, u64)> = self.live.range(piece..piece + n).filter(|x| !x.1.small).map(|(&a, b)| (a, b.size, a)).collect();
            all.extend(self.small.values().flat_map(|b| b.within(piece, n)).map(|(a, n)| (a, n, a)));
            all.extend(self.guests.range(piece..piece + n).map(|(&h, &(a, n))| (a, n, h)));
            // (Something large that was given up still rests there.)
            if all.iter().map(|x| x.1).sum::<u64>() != used {
                continue;
            }
            let Some(memory) = all.first().and_then(|x| space.find(x.0)) else { continue };
            all.sort_unstable_by_key(|x| std::cmp::Reverse(x.1));
            let mut places = Vec::with_capacity(all.len());
            for x in &all {
                match self.books[k].take_beside(x.1, piece) {
                    Some(h) => places.push(h.0),
                    None => break,
                }
            }
            if places.len() < all.len() {
                places.iter().zip(&all).for_each(|(&h, x)| self.books[k].give(h, x.1));
                continue;
            }
            let moves: Vec<(u64, u64, u64)> = all.iter().zip(&places).map(|(x, &h)| (x.0, x.1, h)).collect();
            match space.moved(&moves) {
                Ok(true) => {}
                // (Something on its way writes there at the card's own address: another time.)
                Ok(false) => {
                    places.iter().zip(&all).for_each(|(&h, x)| self.books[k].give(h, x.1));
                    self.busy += 1;
                    continue;
                }
                Err(e) => {
                    crate::error!("render: buffers: the piece at {piece:#x} could not move, and none do any more: {e}");
                    self.stuck = true;
                    return false;
                }
            }
            let mut own = Vec::new();
            for (&(a, size, was), &h) in all.iter().zip(&places) {
                self.guests.remove(&was);
                self.lies.insert(a, h);
                self.guests.insert(h, (a, size));
                self.moved = (self.moved.0 + 1, self.moved.1 + size);
                if was == a {
                    own.push((a, size));
                }
            }
            if let Err(e) = space.now() {
                crate::error!("render: buffers: what moved together could not be told to the card: {e}");
            }
            // Its addresses show nothing now but where something was that has moved.
            own.sort_unstable();
            let mut at = piece;
            for &(a, size) in own.iter().chain([&(piece + n, 0)]) {
                if a > at {
                    space.unmap(at, a - at);
                }
                at = a + size;
            }
            self.books[k].remove(piece);
            if own.is_empty() {
                crate::mem::MEM.lock().free_addresses(piece, n);
            } else {
                self.away.insert(piece, (n, own.len() as u32));
            }
            self.old.push((memory, crate::host::FRAMES.load(Relaxed) + REST));
            self.gone = (self.gone.0 + 1, self.gone.1 + n);
            return true;
        }
        false
    }

    /// Windows [lo, hi) are the processor's for a while, with `contents` what the card holds there.
    fn lend(&mut self, space: &agc::space::Space, lo: u64, hi: u64, contents: bool) -> Result<(), String> {
        if let Some(l) = self.lent.get_mut(&lo) {
            l.since = Instant::now();
            return Ok(());
        }
        // (The memory it had last time, if the card still holds it: its alias's place is taken meanwhile.)
        let host = Loan::host_of(lo);
        let mut loan = match self.leaving.iter().position(|l| l.host() == host) {
            Some(k) => self.leaving.swap_remove(k),
            None => Loan::new(lo, hi - lo)?,
        };
        if loan.size() != hi - lo {
            return Err(format!("{lo:#x}: lent before with another size"));
        }
        // SAFETY: the loan's view, which stays until the card has let go of it (`tend`).
        let home = unsafe { space.share(lo, host, hi - lo, contents, &|| true) }?;
        loan.show()?;
        let before = self.before.get(&lo).copied().unwrap_or(0);
        self.lent.insert(lo, Lent { loan, home, since: Instant::now(), before });
        Ok(())
    }

    /// Whether all of ours in [a, a + n) lies in memory the processor can use now.
    fn here(&self, a: u64, n: u64) -> bool {
        self.live.range(..a + n).rev().take_while(|x| x.0 + (*x.1).size > a || x.1.small).filter(|x| x.0 + x.1.size > a).all(|x| self.lent.contains_key(&(x.0 & !(GRAIN - 1))))
    }

    /// The loan at `lo` ends: the card has it from its next submission on, with what the processor left there.
    fn end(&mut self, space: &agc::space::Space, lo: u64) -> Result<(), String> {
        // (The static world's records, read here as well: as the processor leaves them.)
        if !self.lent.get(&lo).is_some_and(|l| super::statics::settled(lo, lo + l.loan.size())) {
            return Ok(());
        }
        let Some(mut l) = self.lent.remove(&lo) else { return Ok(()) };
        let n = l.loan.size();
        l.loan.hide()?;
        if let Err(e) = space.back(lo, n, &l.home) {
            // (Still where it was, for the card and for the processor.)
            l.loan.show()?;
            self.lent.insert(lo, l);
            return Err(e);
        }
        self.leaving.push(l.loan);
        self.returned = (self.returned.0 + 1, self.returned.1 + n);
        Ok(())
    }
}

/// How often pieces nothing lies in are given back to the card (an area's, once the next one is there).
const SWEEP: Duration = Duration::from_secs(2);

/// Looks after what is lent, and after what isn't needed any more, for as long as the game runs.
fn tend() {
    let (mut swept, mut ticks) = (Instant::now(), 0u32);
    loop {
        std::thread::sleep(TEND);
        let Some(space) = super::space() else { continue };
        let mut g = ALL.lock();
        if swept.elapsed() >= SWEEP {
            swept = Instant::now();
            g.wake();
            // (One of each kind stays, unless the card is nearly full.)
            let spare = if super::gpu().is_some_and(|g| g.tight()) { 0 } else { PIECE };
            for (at, n) in [0, 1].into_iter().flat_map(|k| g.books[k].empty(spare)).collect::<Vec<_>>() {
                space.unmap(at, n);
                crate::mem::MEM.lock().free_addresses(at, n);
                g.gone = (g.gone.0 + 1, g.gone.1 + n);
            }
        }
        if !g.stuck && (matches!(moves(), 2 | 3) || moves() != 0 && ticks % 10 == 0 && super::gpu().is_some_and(|g| g.tight())) {
            g.wake();
            g.tidy(space);
        }
        if ticks % 5 == 0 && !g.partly.is_empty() {
            if let Some(gpu) = super::gpu() {
                g.watch(space, gpu);
            }
        }
        ticks += 1;
        if !g.old.is_empty() {
            let flip = crate::host::FRAMES.load(Relaxed);
            g.old.retain(|x| x.1 > flip);
        }
        if g.lent.is_empty() && g.leaving.is_empty() {
            continue;
        }
        let now = Instant::now();
        let live = |g: &All, lo: u64, n: u64| g.live.range(lo..lo + n).next().is_some();
        let due: Vec<(u64, u64)> = g.lent.iter().filter(|&(&lo, l)| !live(&g, lo, l.loan.size()) || l.before < TIMES && now.duration_since(l.since) >= QUIET * 4u32.pow(l.before)).map(|(&lo, l)| (lo, l.loan.size())).collect();
        let mut sent = 0;
        for (lo, n) in due {
            if sent > 0 && sent + n > AT_ONCE {
                break;
            }
            sent += n;
            if let Err(e) = g.end(space, lo) {
                crate::warn!("render: buffers: {lo:#x}+{n:#x} could not go back to the card: {e}");
                break;
            }
        }
        if sent > 0 {
            if let Err(e) = space.now() {
                crate::error!("render: buffers: what went back to the card could not be told to it: {e}");
            }
        }
        space.collect();
        g.leaving.retain(|l| space.imported(l.host(), l.size()));
    }
}

fn part_on() -> bool {
    static SET: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    match *SET.get_or_init(|| std::env::var("DS_RENDER_PART").ok().and_then(|v| v.trim().parse().ok())) {
        Some(n) => n != 0,
        None => super::gpu().and_then(|g| g.memory_share()).is_some_and(|m| m.1 < LITTLE),
    }
}

/// `DS_RENDER_MOVE=<n>`: 0 they stay where they came to lie, to compare; 2 a test, whole pieces of them move all the time, one every 20 ms, into new ones where there is no room; 3 the same with what the
/// card writes, too; 4 as in play, but with that as well (how it was on 2026-12-25 while the card was lost now and then).
fn moves() -> u32 {
    static ON: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_RENDER_MOVE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1))
}

/// `DS_BUFFERS_LOG=1`: every buffer that comes and goes, into buffers.txt in the run's folder (milliseconds, + its address, size, maker, whether what it holds stays as it was made; - its address), to
/// try out without the game how they are laid (local-data/scripts/newr/bufsim.py).
fn noted(line: impl FnOnce(u128) -> String) {
    use std::io::Write;
    static TO: std::sync::LazyLock<Option<Mutex<(std::io::BufWriter<std::fs::File>, Instant)>>> = std::sync::LazyLock::new(|| {
        std::env::var_os("DS_BUFFERS_LOG")?;
        Some(Mutex::new((std::io::BufWriter::new(std::fs::File::create(crate::run_dir()?.join("buffers.txt")).ok()?), Instant::now())))
    });
    if let Some(t) = TO.as_ref() {
        let mut g = t.lock();
        let at = g.1.elapsed().as_millis();
        let _ = writeln!(g.0, "{}", line(at));
    }
}

/// Where the game's code that called us goes on, in its module.
fn caller() -> Option<u64> {
    Some(crate::exception::current_guest_returns(1, &crate::exception::readable).first()?.wrapping_sub(crate::own::base()))
}

/// Memory of the card's own for a buffer of `bytes`; `filled`: the processor writes it first. None: it is made as any other.
fn take(maker: u64, bytes: u64, filled: bool, fixed: bool) -> Option<u64> {
    static TEND: std::sync::Once = std::sync::Once::new();
    let space = super::space()?;
    if SHARED.contains(&maker) {
        return None;
    }
    TEND.call_once(|| {
        let _ = std::thread::Builder::new().name("render-buffers".into()).spawn(tend);
    });
    let small = bytes <= SMALL;
    let size = bytes.next_multiple_of(if small { SMALL_GRAIN } else { GRAIN });
    let mut g = ALL.lock();
    if g.full.as_ref().is_some_and(|f| f.1.elapsed() < LATER) || g.stay.get(&maker).is_some_and(|&n| n >= 3) {
        return None;
    }
    g.wake();
    let book = !fixed as usize;
    let part = PARTLY.contains(&maker) && size >= 12 << 20 && part_on();
    let at = match part.then(|| g.part(space, size)).flatten().map_or_else(|| g.place(space, maker, size, small, book), Ok) {
        Ok(at) => at,
        Err(e) => {
            crate::warn!("render: buffers: no more of the card's own memory for the game's buffers, the next ones are made in shared memory: {e}");
            g.full = Some((e, Instant::now()));
            return None;
        }
    };
    g.full = None;
    if filled {
        let (lo, hi) = (at & !(GRAIN - 1), (at + size).next_multiple_of(GRAIN));
        // (Not lent, it is as soon as it is written: only slower.)
        if let Err(e) = g.lend(space, lo, hi, small) {
            crate::warn!("render: buffers: {lo:#x} could not be lent for its first contents: {e}");
        }
    }
    BYTES.fetch_add(size, Relaxed);
    if size >= 8 << 20 {
        let from: Vec<String> = crate::exception::current_guest_returns(4, &crate::exception::readable).iter().map(|a| format!("{:#x}", a.wrapping_sub(crate::own::base()))).collect();
        crate::info!("render: buffers: {:.1} MiB at {at:#x} made by {}", size as f64 / 1048576.0, from.join(" from "));
    }
    g.live.insert(at, Buf { size, small, maker, book });
    noted(|t| format!("{t} + {at:x} {size:x} {maker:x} {}", fixed as u8));
    let m = g.makers.entry(maker).or_default();
    (m.now, m.bytes, m.all) = (m.now + 1, m.bytes + size, m.all + 1);
    Some(at)
}

/// The engine's buffers: object, format, stride, count, flags, starting data.
extern "sysv64" fn make(object: u64, format: u32, stride: u32, count: u32, flags: u32, data: u64) -> u64 {
    let Some(game) = own::make() else { return 0 };
    let bytes = stride.wrapping_mul(count) as u64;
    let kind = flags & !PLAIN;
    let fixed = data != 0 && matches!(kind, 0 | CARD_WRITES | COMES_ALONG);
    if on() && bytes != 0 && (fixed || kind == CARD_WRITES) {
        let maker = caller().filter(|&m| kind != COMES_ALONG || m == MESHES);
        if let Some(at) = maker.and_then(|m| with_room(|| take(m, bytes, false, fixed && kind & CARD_WRITES == 0))) {
            if fixed {
                with_room(|| put(at, data, bytes, kind == COMES_ALONG));
            }
            let r = game(object, format, stride, count, flags | COMES_ALONG, at);
            // (As the engine would have left it: its memory's address, for whoever reads or frees it, and its own flags.)
            // SAFETY: the object the engine's function has just filled in.
            unsafe {
                std::ptr::write_unaligned((object + 0x10) as *mut u64, at);
                std::ptr::write_unaligned((object + 0x18) as *mut u32, flags);
            }
            return r;
        }
    }
    game(object, format, stride, count, flags, data)
}

/// Fixed data into the card's memory at `at`; of a `mesh`: the processor keeps it too.
fn put(at: u64, data: u64, bytes: u64, mesh: bool) {
    let Some(space) = super::space() else { return };
    let r = loop {
        // (Out of another buffer of ours: lent first, not by a fault in the middle of the copy, under the locks here.)
        system(data, bytes);
        let g = ALL.lock();
        if !g.here(data, bytes) {
            continue;
        }
        let lo = at & !(GRAIN - 1);
        // SAFETY: what the engine's maker was given to copy, or to lay its buffer over; the loan's view of its whole
        // window, of which this part is `at`'s alone.
        break unsafe {
            match g.lent.get(&lo) {
                // (A small one, in a window the processor has just now.)
                Some(l) => {
                    std::ptr::copy_nonoverlapping(data as *const u8, (l.loan.host() + (at - lo)) as *mut u8, bytes as usize);
                    Ok(())
                }
                None => space.put(at, data as *const u8, bytes),
            }
        };
    };
    if let Err(e) = r {
        crate::error!("render: buffers: {bytes} bytes for {at:#x} could not be copied to the card: {e}");
    }
    if mesh && checked() {
        FROM_MESH.lock().get_or_insert_default().insert(at, (data, bytes, sum(data, bytes)));
    }
}

/// In place of the heap's allocate at `HEAP`, `FILLED` and `STREAMS`.
extern "sysv64" fn allocate(size: u64, tag: u64, align: u32, flags: u32) -> u64 {
    let filled = |m: u64| FILLED.iter().chain(&STREAMS).any(|&at| at as u64 + 5 == m);
    if let Some(at) = caller().filter(|_| size > 0).and_then(|m| with_room(|| take(m, size, filled(m), false))) {
        return at;
    }
    // SAFETY: the engine's function at its place in the module, as these calls name it.
    let game: extern "sysv64" fn(u64, u64, u32, u32) -> u64 = unsafe { std::mem::transmute(crate::own::base() + ALLOCATE as u64) };
    game(size, tag, align, flags)
}
extern "sysv64" fn allocate_short(size: u64, tag: u64, align: u32, _: u32) -> u64 {
    allocate(size, tag, align, 2)
}
extern "sysv64" fn allocate_shortest(size: u64, tag: u64, _: u32, _: u32) -> u64 {
    allocate(size, tag, 8, 2)
}

/// The calls answered here (`own::calls`).
pub fn calls() -> Vec<crate::own::Call> {
    if !on() {
        return Vec::new();
    }
    let ours = |of: u32| {
        (match of {
            ALLOCATE => allocate as extern "sysv64" fn(u64, u64, u32, u32) -> u64,
            ALLOCATE_SHORT => allocate_short,
            _ => allocate_shortest,
        }) as usize
    };
    let all = HEAP.into_iter().chain(FILLED.map(|at| (at, ALLOCATE))).chain(STREAMS.map(|at| (at, ALLOCATE_SHORTEST)));
    all.map(|(at, of)| crate::own::Call { at, of, name: "memory of the card's heap", ours: ours(of) }).collect()
}

/// Whether `memory`, which the engine frees, is ours: then it is given up here.
fn given_up(memory: u64) -> bool {
    if super::pixels::gone(memory) {
        return true;
    }
    if !ours(memory) {
        return false;
    }
    let mut g = ALL.lock();
    let Some(b) = g.live.remove(&memory) else {
        crate::error!("render: buffers: {memory:#x} given up, which is no buffer of ours");
        return true;
    };
    if let Some(m) = g.makers.get_mut(&b.maker) {
        (m.now, m.bytes) = (m.now.saturating_sub(1), m.bytes.saturating_sub(b.size));
    }
    BYTES.fetch_sub(b.size, Relaxed);
    noted(|t| format!("{t} - {memory:x}"));
    if checked() {
        FROM_MESH.lock().get_or_insert_default().remove(&memory);
    }
    if !b.small {
        g.before.remove(&memory);
    }
    g.resting.push_back((memory, b, crate::host::FRAMES.load(Relaxed) + REST));
    true
}

/// The engine's delayed free: its backend, the memory (of buffers and textures).
extern "sysv64" fn give_up(backend: u64, memory: u64) -> u64 {
    if with_room(|| given_up(memory)) { 0 } else { own::give_up().map_or(0, |game| game(backend, memory)) }
}

/// The heaps' free: the memory, how.
extern "sysv64" fn free(memory: u64, how: u32) -> u64 {
    if with_room(|| given_up(memory)) { 0 } else { own::free().map_or(0, |game| game(memory, how)) }
}

/// The processor at instruction `rip` reads or writes `addr`, where nothing is (the exception handler asks). True: it was
/// one of these buffers, and lies in memory both can use now: the access can go on.
pub fn touch(addr: u64, write: bool, rip: u64) -> bool {
    ours(addr) && shared(addr, write, rip)
}

/// The system itself is about to read or write [a, a + n) (a file read into it): no fault would come to us.
pub fn system(a: u64, n: u64) {
    if a.saturating_add(n) <= FROM || !ours(a.max(FROM)) {
        return;
    }
    let l: Vec<u64> = ALL.lock().live.range(..a + n).filter(|x| x.0 + x.1.size > a).map(|x| *x.0).collect();
    for b in l {
        shared(b, true, 0);
    }
}

/// The buffer at `addr` is lent to the processor.
fn shared(addr: u64, write: bool, rip: u64) -> bool {
    let Some(space) = super::space() else { return false };
    let mut g = ALL.lock();
    let Some((&at, b)) = g.live.range(..=addr).next_back().filter(|x| addr < x.0 + x.1.size) else { return false };
    let (size, maker) = (b.size, b.maker);
    // (Whole windows: a small one's with all that lies in it.)
    let (lo, hi) = (at & !(GRAIN - 1), (at + size).next_multiple_of(GRAIN));
    if g.lent.contains_key(&lo) {
        // (Another thread was here first.)
        return true;
    }
    let t = Instant::now();
    if let Err(e) = g.lend(space, lo, hi, true) {
        crate::error!("render: buffers: the processor touches {addr:#x}, which lies on the card (made at eboot+{maker:#x}), and it could not be lent: {e}");
        return false;
    }
    let times = {
        let x = g.before.entry(lo).or_insert(0);
        *x += 1;
        *x
    };
    if let Some(l) = g.lent.get_mut(&lo) {
        l.before = times;
    }
    if times >= TIMES {
        *g.stay.entry(maker).or_insert(0) += 1;
    }
    if write {
        super::statics::touched(lo, hi);
    }
    let n = {
        let x = g.touched.entry(maker).or_insert((rip, write, 0));
        x.2 += 1;
        x.2
    };
    drop(g);
    if n <= 3 || times >= TIMES {
        let by = if rip == 0 { "the system".into() } else { crate::exception::describe_guest(rip) };
        crate::info!("render: buffers: the processor {} {addr:#x} on the card, in {size} bytes made at eboot+{maker:#x}, by {by}: lent in {:.1} ms{}", if write { "writes" } else { "reads" }, t.elapsed().as_secs_f64() * 1e3, if times >= TIMES { ", for good" } else { "" });
    }
    true
}

crate::own::own! {
    make (also): 0x909460, fn(u64, u32, u32, u32, u32, u64) -> u64, make;
    give_up (also): 0x903460, fn(u64, u64) -> u64, give_up;
    free (also): 0x7fa380, fn(u64, u32) -> u64, free;
}

/// What `mark` leaves where nothing is.
const MARK: u32 = 0x7E57_AB1E;

/// `buffers held|mark|marked [<MiB>]` in the control file, for the engine's buffers at least that large, in windows of 64 KiB: how much of each holds anything but zeros now, and up to where; the same, with a
/// mark left in every window that holds nothing; and how many of those marks are gone since (something was written there, zeros too).
pub fn held(what: &str, least: u64) {
    let Some((space, gpu)) = super::space().zip(super::gpu()) else { return };
    let l: Vec<(u64, u64, u64)> = ALL.lock().live.iter().filter(|x| x.1.size >= least << 20).map(|(&a, b)| (a, b.size, b.maker)).collect();
    for (a, size, maker) in l {
        let read = || -> Result<Vec<(bool, bool)>, String> {
            let p = space.find(a).filter(|p| a + size <= p.guest + p.size).ok_or("not in one piece")?;
            let at = p.offset + (a - p.guest);
            let back = gpu.readback_buffer(size)?;
            let send = |f: &mut dyn FnMut(&mut gpulayer::Commands)| -> Result<(), String> {
                let mut c = gpu.commands()?;
                c.buffers(gpulayer::Access::Work, gpulayer::Access::CopyFrom);
                c.buffers(gpulayer::Access::Work, gpulayer::Access::CopyTo);
                c.barriers();
                f(&mut c);
                c.buffers(gpulayer::Access::CopyTo, gpulayer::Access::Work);
                c.barriers();
                let n = space.submit(vec![c.finish()], &mut |e| crate::warn!("render: buffers: {e}"))?;
                if gpu.wait(n) { Ok(()) } else { Err("the card stopped answering".into()) }
            };
            send(&mut |c| c.copy_buffer(p.import.buffer(), at, &back, 0, size))?;
            // SAFETY: mapped, as large, the card done with it.
            let words = unsafe { std::slice::from_raw_parts(back.ptr() as *const u32, size as usize / 4) };
            let l: Vec<(bool, bool)> = words.chunks(GRAIN as usize / 4).map(|x| (x.iter().any(|&w| w != 0 && w != MARK), x.iter().all(|&w| w == MARK))).collect();
            if what == "mark" {
                send(&mut |c| l.iter().enumerate().filter(|x| !x.1.0).for_each(|(k, _)| c.fill_buffer(p.import.buffer(), at + k as u64 * GRAIN, GRAIN, MARK)))?;
            }
            Ok(l)
        };
        let mib = |n: usize| n as f64 / 16.0;
        match read() {
            Ok(l) => {
                let to = l.iter().rposition(|x| x.0).map_or(0, |k| k + 1);
                let gone = l.iter().filter(|x| !x.1).count();
                let gone = if what == "marked" { format!("; {:.1} written to since they were marked, up to {:.1}", mib(gone), mib(l.iter().rposition(|x| !x.1).map_or(0, |k| k + 1))) } else { String::new() };
                crate::info!("render: buffers: {a:#x}, {:.1} MiB made at {maker:#x}: {:.1} MiB hold anything, up to {:.1}{gone}", size as f64 / 1048576.0, mib(l.iter().filter(|x| x.0).count()), mib(to));
            }
            Err(e) => crate::warn!("render: buffers: {a:#x} can't be read: {e}"),
        }
    }
}

pub fn status() -> String {
    let g = ALL.lock();
    if g.makers.is_empty() && g.full.is_none() {
        return String::new();
    }
    let mib = |n: u64| n as f64 / 1048576.0;
    let mut s = format!(
        "    render: buffers: {} in the card's own memory, {:.1} MiB of {:.0} MiB in {} pieces ({} given back, {:.0} MiB; {} buffers and windows moved together, {:.0} MiB, {} times one waited); {} made in all, {} resting; {} windows or groups of them lent to the processor now ({:.1} MiB), {} went back ({:.1} MiB), {} on their way{}\n",
        g.live.len(),
        mib(g.live.values().map(|b| b.size).sum()),
        mib(g.books.iter().map(Book::bytes).sum()),
        g.books.iter().map(Book::pieces).sum::<usize>(),
        g.gone.0,
        mib(g.gone.1),
        g.moved.0,
        mib(g.moved.1),
        g.busy,
        g.makers.values().map(|m| m.all).sum::<u64>(),
        g.resting.len(),
        g.lent.len(),
        mib(g.lent.values().map(|l| l.loan.size()).sum()),
        g.returned.0,
        mib(g.returned.1),
        g.leaving.len(),
        g.full.as_ref().map(|e| format!("; no more of them: {}", e.0)).unwrap_or_default()
    );
    let mut l: Vec<_> = g.makers.iter().collect();
    l.sort_by_key(|x| std::cmp::Reverse(x.1.bytes));
    let l: Vec<String> = l.iter().take(24).map(|(m, x)| format!("{m:#x} {} ({:.1} MiB, {} in all)", x.now, mib(x.bytes), x.all)).collect();
    s += &format!("    render: buffers: by where they are made: {}\n", l.join(", "));
    if let Some(l) = FROM_MESH.lock().as_ref() {
        // (Its file's block may be gone by now: only what is still readable tells.)
        let there: Vec<_> = l.iter().filter(|(_, x)| crate::mem::readable(x.0, x.1)).collect();
        let other: Vec<_> = there.iter().filter(|(_, x)| sum(x.0, x.1) != x.2).collect();
        s += &format!("    render: buffers: of {} meshes' streams copied to the card, {} still readable where they came from, {} hold something else there now (first {:x?})\n", l.len(), there.len(), other.len(), other.iter().take(4).map(|(_, x)| (x.0, x.1)).collect::<Vec<_>>());
    }
    for (m, (rip, write, n)) in &g.touched {
        s += &format!("    render: buffers: the processor came {n} times to those made at eboot+{m:#x}, first {} by {}{}\n", if *write { "writing" } else { "reading" }, crate::exception::describe_guest(*rip), g.stay.get(m).map(|n| format!("; {n} stay with it")).unwrap_or_default());
    }
    s
}
