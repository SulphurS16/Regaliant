//! Buffers only the card uses, in the card's own memory (docs/native/PLAN.md section 3, docs/native/AGC.md section 15).
//!
//! In the PC's memory every access of the card's crosses the bus, and an atomic one waits there for its answer: the
//! courtyard's culling took 101 ms of two frames' work where it takes 28 in the card's own memory, and two programs that
//! count tiles took 17 and 6.5 ms each (`frame --own`, 2026-12-22). The engine makes every buffer with one function
//! (eboot+0x909460), whose flags say who uses it:
//! - 4 and not 1: programs of the card write it and programs of the card read it (what culling leaves, skinned
//!   vertices, particles, lists of lights, counters, arguments);
//! - 0x10 alone, without data: arguments of launches and draws, which the card's programs write and the card itself reads (352 of them, 175 KiB in all: the particles', nobody else's);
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
//! what keeps coming back stays with the processor, and a maker many of whose buffers it comes to makes its next ones there (`rather_shared`). What the processor is known to fill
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
use agc::space::Import;
use crate::hle::libs::fiber::with_room;
use crate::sections::Loan;
use agc::space::Home;
use parking_lot::Mutex;
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Where they lie: addresses inside the table's span that the game's own mappings don't come near (its highest is
/// 0x14_7810_0000).
pub(super) const FROM: u64 = 0x15_8000_0000;
const UPTO: u64 = 0x17_F000_0000;
/// Each takes whole windows of the table, so that one can go back to shared memory without the others. Small ones share
/// windows with others of the same maker (4,472 of the courtyard's 5,778 hold 96 or 160 bytes).
const GRAIN: u64 = 1 << rdna::translate::WINDOW_SHIFT;
const SMALL: u64 = 32 << 10;
const SMALL_GRAIN: u64 = 256;
/// The card's memory is taken in pieces of at least this.
const PIECE: u64 = 32 << 20;
/// Addresses are reserved so many at a time.
const ADDRESSES: u64 = 256 << 20;

/// The maker's flags: written by the card's programs; those that change nothing here (0x10 an alignment, 0x100 a V# in
/// bytes, 0x2000 aligned to 64 KiB); the memory comes along.
const CARD_WRITES: u32 = 4;
/// Arguments, where nothing else is said and no data come with it. **Until 2026-12-30 they stayed in the PC's memory**, the one thing of the particles' that did: how many cards of each kind the sorted list
/// has, written across the bus by the card's second queue and read there by the first one's command processor. On an RX 6750 XT the draws of coloured cards took some of the next kind along, as many as the last
/// frame had more: heat haze over a message as green and orange squares, ripples on water as glowing discs (docs/native/AGC.md 57).
const ARGUMENTS: u32 = 0x10;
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
/// What the draws of the static world and of its decals name instead: a list of where those lie, eight bytes for each part of each thing (0xa22f80), the V# of what is drawn piece by piece (0xa23810), and the decals' records.
const LEADS: [u32; 3] = [0xa2304d, 0xa239b8, 0xadcf4d];

/// What is lent goes back after this long without another one of its kind being taken; every time it comes again, after
/// four times as long; after so many times it stays.
const QUIET: Duration = Duration::from_secs(2);
const TIMES: u32 = 4;

/// How long something taken for the `times`th time stays before it goes back.
fn lent_for(times: u32) -> Duration {
    QUIET * 4u32.pow(times.min(TIMES))
}

/// Whether a maker's next buffers are better made in the PC's memory from the start: the processor came to an eighth of all it was asked for, those made there counted as well, so that one that is left alone
/// comes back to the card. **A count alone adds up**: until 2026-12-26 three that kept coming back were enough, which three of 71,000 meshes had done after seven and a half minutes. Every later mesh lay in
/// the PC's memory from then on, and the card took two to four times as long for a frame until the game was started anew.
fn rather_shared(came: u32, asked: u64) -> bool {
    came >= 3 && came as u64 * 8 >= asked
}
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

struct Buf {
    /// What it takes (rounded up).
    size: u64,
    /// It lies in a window of its maker's.
    small: bool,
    maker: u64,
    /// `STAYS` or `WRITTEN`.
    kind: usize,
    /// A mesh's streams lie in it (`All::parts`): how many still do.
    parts: u32,
}

/// The books: memory of the card's for what stays as it was made, whose pieces can move together (`All::tidy`); for what the card writes, whose can't; and the PC's, for what the card hasn't come to for
/// long, where it has little memory (`heat`).
pub(super) const STAYS: usize = 0;
pub(super) const WRITTEN: usize = 1;
pub(super) const FAR: usize = 2;

/// Where whole windows lie, those of a large buffer or one of small ones: how many bytes, what they hold, whose they are, and their place in the book of that memory.
#[derive(Clone, Copy)]
pub(super) struct Lies {
    pub size: u64,
    pub kind: usize,
    pub maker: u64,
    pub far: bool,
    pub place: u64,
}

/// A place kept for what lies at an address, to move there: its bytes, the book.
#[derive(Clone, Copy)]
pub(super) struct Goes {
    pub at: u64,
    place: u64,
    pub size: u64,
    book: usize,
}

impl Goes {
    pub fn to(&self) -> (u64, u64) {
        (self.at, self.place)
    }
}

impl Lies {
    fn book(&self) -> usize {
        if self.far { FAR } else { self.kind }
    }
}

/// Windows lent to the processor (a large buffer's all, or one of small ones): the memory, their place on the card, since
/// when, how often before.
struct Lent {
    loan: Loan,
    home: Home,
    since: Instant,
    before: u32,
}

/// What a maker's buffers came to: how many there are now, their bytes, how many came to lie on the card in all, how many it asked for.
#[derive(Default)]
struct Made {
    now: u64,
    bytes: u64,
    all: u64,
    asked: u64,
}

pub(super) struct All {
    /// Addresses of ours nothing lies at.
    addresses: Book,
    /// Places in memory (numbers, not addresses), by its kind.
    books: [Book; 3],
    /// The memory of the books' pieces, by the first place of each, and its bytes; the number the next one begins with.
    pieces: BTreeMap<u64, (Arc<Import>, u64)>,
    next: u64,
    /// What lies in whole windows, by its address; whose each place is.
    pub lies: BTreeMap<u64, Lies>,
    whose: BTreeMap<u64, u64>,
    /// What is being copied to another place beside the frame's work (`heat`), by its address. Whatever comes to lie there meanwhile, or changes it, takes it out: the copy hasn't got that.
    pub copying: std::collections::BTreeSet<u64>,
    /// What the processor is putting there in the PC's memory just now, without the lock (`put`), by its address: it stays where it is meanwhile (`is_lent`).
    filling: Vec<u64>,
    /// `DS_BUFFERS_SPOIL`: what was given up, to be filled with rubbish at that flip.
    spoil: VecDeque<(u64, u64, u64)>,
    /// Places something has moved out of (book, place, bytes), and the flip from which on nothing recorded before reads them any more.
    left: VecDeque<(usize, u64, u64, u64)>,
    /// Each maker's windows for small ones, by what they hold.
    small: BTreeMap<(u64, usize), Book>,
    /// Buffers that lie in one stretch with others, and that stretch's address (a mesh's streams).
    parts: BTreeMap<u64, u64>,
    live: BTreeMap<u64, Buf>,
    /// Given up, and the flip from which on their places can be used again.
    resting: VecDeque<(u64, Buf, u64)>,
    makers: BTreeMap<u64, Made>,
    /// What is lent, by its first address; how often each was before, and when last; loans whose memory the card may still hold.
    lent: BTreeMap<u64, Lent>,
    before: BTreeMap<u64, (u32, Instant)>,
    leaving: Vec<Loan>,
    /// How often addresses waited for that (`held`).
    kept_back: u64,
    /// Makers whose buffers the processor touched: the first instruction, whether it wrote, how many touches.
    touched: BTreeMap<u64, (u64, bool, u32)>,
    /// How many went back to the card, their bytes.
    returned: (u64, u64),
    /// Pieces of the card's memory given back, their bytes.
    gone: (u64, u64),
    /// The memory of pieces that are empty now, until no work recorded before can read it any more.
    old: Vec<(Arc<Import>, u64)>,
    /// How much was moved, their bytes; one could not be: none are any more.
    moved: (u64, u64),
    stuck: bool,
    /// How often one waited because something wrote to it.
    busy: u64,
    /// Those with a part of their memory: address and size, and whether they are looked at (`PARTLY`; the light probes' table isn't, `probes` knows what it needs); what of them is being looked at, and since when.
    partly: Vec<(u64, u64, bool)>,
    look: Option<(gpulayer::Buffer, u64, Vec<u64>)>,
    /// No more of them, why, and since when: asked again after `LATER`, an area later there may be room.
    full: Option<(String, Instant)>,
}

pub(super) static ALL: Mutex<All> = Mutex::new(All {
    addresses: Book::new(),
    books: [Book::new(), Book::new(), Book::new()],
    pieces: BTreeMap::new(),
    next: 1 << 40,
    lies: BTreeMap::new(),
    whose: BTreeMap::new(),
    copying: std::collections::BTreeSet::new(),
    filling: Vec::new(),
    spoil: VecDeque::new(),
    left: VecDeque::new(),
    small: BTreeMap::new(),
    parts: BTreeMap::new(),
    live: BTreeMap::new(),
    resting: VecDeque::new(),
    makers: BTreeMap::new(),
    lent: BTreeMap::new(),
    before: BTreeMap::new(),
    leaving: Vec::new(),
    kept_back: 0,
    touched: BTreeMap::new(),
    returned: (0, 0),
    gone: (0, 0),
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

/// Of each maker's buffers: how many MiB there are, and how many of them lie in windows of `came` (`needs`).
pub fn came(came: &std::collections::BTreeSet<u64>) -> String {
    let g = ALL.lock();
    let mut by = BTreeMap::<u64, (u64, u64, u64, u64)>::new();
    for (&a, b) in &g.live {
        let n: u64 = (a >> 16..(a + b.size).div_ceil(1 << 16)).filter(|w| came.contains(w)).map(|w| (a + b.size).min((w + 1) << 16) - a.max(w << 16)).sum();
        let e = by.entry(b.maker).or_default();
        *e = (e.0 + b.size, e.1 + n, e.2 + 1, e.3 + (n > 0) as u64);
    }
    let mut l: Vec<_> = by.into_iter().collect();
    l.sort_by_key(|x| std::cmp::Reverse(x.1.0));
    let mib = |n: u64| n as f64 / (1 << 20) as f64;
    l.iter().take(28).map(|(k, x)| format!("{k:#x} {:.1} of {:.1} MiB ({} of {})", mib(x.1), mib(x.0), x.3, x.2)).collect::<Vec<_>>().join(", ")
}

/// How far from `a` on the processor has them now.
pub fn lent_upto(a: u64) -> u64 {
    ALL.lock().lent_upto(a)
}

/// The meshes' tables of their streams (`STREAMS`), and what leads there (`LEADS`), as the processor left them, a window of each: they went back to the card for good, and every draw's recording asks how its
/// mesh's streams are laid out. (Until 2026-12-26 nobody could read them any more two seconds after a place was there: every draw asked in vain, all recorders for one lock, and drew with the programs that
/// find out by themselves. The static world's draws did so until that evening: 130,000 times a second in 1-1's courtyard; and a new player's first place stood still for ten seconds, while the
/// programs were compiled that nobody was to need any more, `agc::programs::covered`.)
static KEPT: parking_lot::RwLock<BTreeMap<u64, Arc<Vec<u32>>>> = parking_lot::RwLock::new(BTreeMap::new());
/// Counts up whenever one of them comes, goes or is written again.
static CHANGES: AtomicU64 = AtomicU64::new(1);

/// The number `steady` gave is worth something as long as this is the same.
pub fn changes() -> u64 {
    CHANGES.load(std::sync::atomic::Ordering::Acquire)
}

/// What `read` says of `a` stays right as long as `changes` says this number. None: it may change at any time.
pub fn steady(a: u64) -> Option<u64> {
    let n = changes();
    (ours(a) && KEPT.read().contains_key(&(a & !(GRAIN - 1)))).then_some(n)
}

/// What the `n` bytes from the window at `lo` on hold is kept, or (None) isn't what it was.
fn keep(lo: u64, n: u64, words: Option<&[u32]>) {
    let mut g = KEPT.write();
    match words {
        Some(w) => w.chunks(GRAIN as usize / 4).enumerate().for_each(|(k, w)| drop(g.insert(lo + k as u64 * GRAIN, Arc::new(w.to_vec())))),
        None => {
            let there: Vec<u64> = g.range(lo..lo + n).map(|x| *x.0).collect();
            if there.is_empty() {
                return;
            }
            there.iter().for_each(|k| drop(g.remove(k)));
        }
    }
    CHANGES.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
}

/// What stands there, for our own threads: only while all of it is lent to the processor (their addresses have nothing behind them otherwise,
/// though the game's mappings name them all: 2026-12-23, a table read past the last lent window ended a run), or is one of the tables kept.
pub fn read(a: u64, out: &mut [u32]) -> bool {
    let (lo, at) = (a & !(GRAIN - 1), (a & (GRAIN - 1)) as usize / 4);
    if let Some(w) = KEPT.read().get(&lo).cloned() {
        // (One that ends in the next window: none of a mesh's does.)
        return w.get(at..at + out.len()).is_some_and(|w| {
            out.copy_from_slice(w);
            true
        });
    }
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

impl All {
    /// Addresses for `size` bytes, whole windows.
    fn address(&mut self, size: u64) -> Result<u64, String> {
        if let Some((at, _)) = self.addresses.take(size) {
            return Ok(at);
        }
        let mut m = crate::mem::MEM.lock();
        let (n, at) = [size.max(ADDRESSES), size].into_iter().find_map(|n| Some((n, m.alloc_addresses(FROM, UPTO, n, false, "the card's own buffers").ok()?))).ok_or_else(|| format!("{size:#x} bytes of address space"))?;
        drop(m);
        END.fetch_max(at + n, Relaxed);
        self.addresses.add(at, n, false);
        self.addresses.take(size).map(|x| x.0).ok_or_else(|| "new addresses without room".into())
    }

    /// A place for `size` bytes in memory of a book's, and whether anything lay there before.
    fn memory(&mut self, space: &agc::space::Space, size: u64, book: usize) -> Result<(u64, bool), String> {
        if let Some(x) = self.books[book].take(size) {
            return Ok(x);
        }
        let n = size.max(PIECE);
        let piece = space.piece(n, book == FAR)?;
        let first = self.next;
        self.next += n.next_multiple_of(1 << 30);
        self.pieces.insert(first, (piece, n));
        // (What the PC's holds is anything.)
        self.books[book].add(first, n, book == FAR);
        self.books[book].take(size).ok_or_else(|| "a new piece without room".into())
    }

    /// The memory a place lies in, and where in it.
    fn behind(&self, place: u64) -> Option<(Arc<Import>, u64)> {
        let (first, (piece, n)) = self.pieces.range(..=place).next_back()?;
        (place < first + n).then(|| (piece.clone(), place - first))
    }

    /// `rather_shared`, as things stand now.
    fn rather_shared(&self, maker: u64) -> bool {
        self.touched.get(&maker).is_some_and(|t| rather_shared(t.2, self.makers.get(&maker).map_or(0, |m| m.asked)))
    }

    /// Something is put at `at`: a copy under way of what lies there is worth nothing.
    fn changed(&mut self, at: u64) {
        if !self.copying.is_empty()
            && let Some(a) = self.lies.range(..=at).next_back().map(|x| *x.0)
        {
            self.copying.remove(&a);
        }
    }

    /// Where the processor can write what lies at address `at` in the PC's memory (`Lies::far`).
    fn within_reach(&self, at: u64) -> Option<*mut u8> {
        let (a, l) = self.lies.range(..=at).next_back().filter(|x| x.1.far && at < x.0 + x.1.size)?;
        let (piece, o) = self.behind(l.place)?;
        // SAFETY: inside the piece, which is mapped for as long as it is there.
        Some(unsafe { piece.buffer().ptr().add((o + (at - a)) as usize) })
    }

    /// Whole windows for `size` bytes, holding zeros or (true) what lay there before.
    fn whole(&mut self, space: &agc::space::Space, maker: u64, size: u64, kind: usize, far: bool) -> Result<(u64, bool), String> {
        let book = if far { FAR } else { kind };
        let (place, used) = self.memory(space, size, book)?;
        let laid = self.address(size).and_then(|at| {
            let (piece, o) = self.behind(place).ok_or("a place in no piece")?;
            space.lay(at, size, &piece, o).map(|_| at)
        });
        match laid {
            Ok(at) => {
                self.lies.insert(at, Lies { size, kind, maker, far, place });
                self.whose.insert(place, at);
                Ok((at, used))
            }
            Err(e) => {
                self.books[book].give(place, size);
                Err(e)
            }
        }
    }

    /// A place for `size` bytes (rounded up already), holding zeros as new memory of the console's would; `filled`: once it is lent (`take`).
    ///
    /// **What the processor fills first goes into a window it has already, or one with nothing in it.** To lend one that others lie in the card is asked for what it holds, and that takes as long as the frames
    /// it is at: up to 30 ms, under the lock here, while every other thread that makes a buffer stands behind it. Until 2026-12-28 a small one went into any window with room, and no worker of the engine's was
    /// left for the frame whenever a part of a level came in.
    ///
    /// `put`: so many bytes are put there next (`put`), which need no zeros before.
    fn place(&mut self, space: &agc::space::Space, maker: u64, size: u64, small: bool, kind: usize, filled: bool, put: u64) -> Result<u64, String> {
        let far = super::heat::begins_far(maker, size);
        let (at, used) = if small {
            let lent = &self.lent;
            let own = self.small.entry((maker, kind)).or_insert_with(Book::new);
            match if filled { own.take_in(size, |w, empty| empty || lent.contains_key(&w)) } else { own.take(size) } {
                Some(x) => x,
                None => {
                    let (at, used) = self.whole(space, maker, GRAIN, kind, far)?;
                    let own = self.small.entry((maker, kind)).or_insert_with(Book::new);
                    // (What it is lent with may be from another time.)
                    own.add(at, GRAIN, used || filled);
                    own.take_in(size, |w, _| w == at).ok_or("a new window without room")?
                }
            }
        } else {
            self.whole(space, maker, size, kind, far)?
        };
        self.changed(at);
        if used && !(filled && !self.lent.contains_key(&(at & !(GRAIN - 1)))) {
            let lo = at & !(GRAIN - 1);
            let k = put.next_multiple_of(4).min(size);
            let (from, n) = (at + k, size - k);
            match (self.lent.get(&lo).filter(|_| small), self.within_reach(at)) {
                _ if n == 0 => {}
                // SAFETY: the loan's view of its whole window, nothing but `at`'s new owner to use that part of it.
                (Some(l), _) => unsafe { std::ptr::write_bytes((l.loan.host() + (from - lo)) as *mut u8, 0, n as usize) },
                // SAFETY: this part of the piece is nobody else's, and the card is through with who had it before.
                (None, Some(p)) => unsafe { std::ptr::write_bytes(p.add(k as usize), 0, n as usize) },
                (None, None) => space.clear(from, n)?,
            }
        }
        Ok(at)
    }

    /// Whether the card may still hold memory that was lent at some of these addresses. **Nobody else gets them until then**: the memory of the next loan there has its place at the same addresses beside (`Loan::host_of`), and
    /// as long as the old one is there it finds none. What was being filled then faulted for good. (A buffer's rest is counted in flips, and while a place loads those come faster than the card is through. It hardly ever happened as long as every
    /// loan waited for the card itself. Found by the release's checks on 2026-12-28, a crash as 1-1 was loaded.)
    fn held(&self, at: u64, size: u64) -> bool {
        let host = Loan::host_of(at);
        self.leaving.iter().any(|l| l.host() < host + size && host < l.host() + l.size())
    }

    /// (`DS_BUFFERS_SPOIL`.)
    fn spoil(&mut self, space: &agc::space::Space) {
        let (flip, Some((_, with, _))) = (crate::host::FRAMES.load(Relaxed), spoils()) else { return };
        while let Some(&(at, size, _)) = self.spoil.front().filter(|x| x.2 <= flip) {
            self.spoil.pop_front();
            if !self.lent.contains_key(&(at & !(GRAIN - 1))) && let Err(e) = space.fill(at, size, with) {
                crate::warn!("render: buffers: {at:#x} could not be spoilt: {e}");
            }
        }
    }

    /// What has rested long enough can be used again.
    fn wake(&mut self) {
        let flip = crate::host::FRAMES.load(Relaxed);
        if !self.spoil.is_empty() && let Some(space) = super::space() {
            self.spoil(space);
        }
        while self.left.front().is_some_and(|x| x.3 <= flip) {
            let Some((book, place, size, _)) = self.left.pop_front() else { break };
            self.books[book].give(place, size);
        }
        while self.resting.front().is_some_and(|x| x.2 <= flip) {
            let Some((at, b, _)) = self.resting.pop_front() else { return };
            let held = !b.small && self.held(at, b.size);
            if !b.small && (self.lent.contains_key(&at) || held) {
                // (Not back on the card yet, or the card still holds what was lent there: `tend`.)
                self.kept_back += held as u64;
                self.resting.push_back((at, b, flip + REST));
                return;
            }
            if b.small {
                if let Some(own) = self.small.get_mut(&(b.maker, b.kind)) {
                    own.give(at, b.size);
                    // (Its windows that empty are anybody's again, but for one.)
                    let empty = own.empty(GRAIN);
                    for (w, n) in empty {
                        // (What comes to lie there next is something else.)
                        self.before.remove(&w);
                        let held = self.held(w, n);
                        self.kept_back += held as u64;
                        if !self.lent.contains_key(&w) && !held {
                            self.free(w, n);
                        } else if let Some(own) = self.small.get_mut(&(b.maker, b.kind)) {
                            own.add(w, n, true);
                        }
                    }
                }
            } else {
                self.free(at, b.size);
            }
        }
    }

    /// A list with an eighth of its memory (`looked`: `watch` gives it more; else with its first MiB). None: not on this card.
    fn part(&mut self, space: &agc::space::Space, size: u64, looked: bool) -> Option<u64> {
        let at = crate::mem::MEM.lock().alloc_addresses(FROM, UPTO, size, false, "the card's own buffers").ok()?;
        if let Err(e) = space.own_part(at, size, if looked { (size / 8).max(4 << 20) } else { 1 << 20 }) {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| crate::info!("render: buffers: the longest lists have all of their memory: {e}"));
            crate::mem::MEM.lock().free_addresses(at, size);
            return None;
        }
        END.fetch_max(at + size, Relaxed);
        self.partly.push((at, size, looked));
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
                match space.grow(at, has * 2, false) {
                    Ok(now) => crate::info!("render: buffers: the list at {at:#x} has {} MiB from now on, half of {} were in use", now >> 20, has >> 20),
                    Err(e) => crate::warn!("render: buffers: the list at {at:#x} can't grow: {e}"),
                }
            }
            return;
        }
        let of: Vec<(u64, u64)> = self.partly.iter().filter(|x| x.2).filter_map(|&(at, size, _)| Some((at, space.has(at).filter(|&h| h < size)?))).collect();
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
                self.partly.iter_mut().for_each(|x| x.2 = false);
            }
        }
    }

    /// The whole windows at `at` are nobody's any more: their addresses, and the memory behind them.
    fn free(&mut self, at: u64, size: u64) {
        let Some(space) = super::space() else { return };
        if let Some(k) = self.partly.iter().position(|x| x.0 == at) {
            self.partly.swap_remove(k);
            super::probes::table_gone(at);
            space.unmap(at, size);
            crate::mem::MEM.lock().free_addresses(at, size);
            return;
        }
        let Some(l) = self.lies.remove(&at) else { return crate::error!("render: buffers: nothing lies at {at:#x}+{size:#x}, which was given up") };
        self.whose.remove(&l.place);
        self.copying.remove(&at);
        keep(at, l.size, None);
        space.unmap(at, l.size);
        self.books[l.book()].give(l.place, l.size);
        self.addresses.give(at, l.size);
    }

    /// What lies at these addresses lies at these places of a book from the card's next submission on (`contents`: with what it holds then, else that is there already, `Space::copied`). False: not now,
    /// something writes there by the card's own address.
    pub fn shift(&mut self, space: &agc::space::Space, l: &[(u64, u64)], far: bool, contents: bool) -> Result<bool, String> {
        let mut to = Vec::with_capacity(l.len());
        for &(at, place) in l {
            let (piece, o) = self.behind(place).ok_or("a place in no piece")?;
            to.push((at, self.lies.get(&at).ok_or("nothing lies there")?.size, piece, o));
        }
        if !space.moved(&to, contents)? {
            self.busy += 1;
            return Ok(false);
        }
        let flip = crate::host::FRAMES.load(Relaxed) + REST;
        for &(at, place) in l {
            let Some(x) = self.lies.get_mut(&at) else { continue };
            let (book, was, size) = (x.book(), x.place, x.size);
            (x.far, x.place) = (far, place);
            self.whose.remove(&was);
            self.whose.insert(place, at);
            self.left.push_back((book, was, size, flip));
            self.moved = (self.moved.0 + 1, self.moved.1 + size);
        }
        if let Err(e) = space.now() {
            crate::error!("render: buffers: what moved could not be told to the card: {e}");
        }
        Ok(true)
    }

    /// Places for what lies at these addresses in the memory of another kind (`shift`). None: no room for all of them.
    pub fn places(&mut self, space: &agc::space::Space, l: &[u64], far: bool) -> Option<Vec<Goes>> {
        let mut out: Vec<Goes> = Vec::with_capacity(l.len());
        for &at in l {
            let Some(x) = self.lies.get(&at).copied() else { continue };
            let book = if far { FAR } else { x.kind };
            match self.memory(space, x.size, book) {
                Ok((place, _)) => out.push(Goes { at, place, size: x.size, book }),
                Err(e) => {
                    crate::warn!("render: buffers: no room for {:#x} bytes to move to: {e}", x.size);
                    self.not_moved(&out);
                    return None;
                }
            }
        }
        Some(out)
    }

    /// Those places aren't needed after all.
    pub fn not_moved(&mut self, l: &[Goes]) {
        l.iter().for_each(|g| self.books[g.book].give(g.place, g.size));
    }

    /// For `Space::copied`: from where to where what lies at these addresses goes.
    pub fn way(&self, l: &[Goes]) -> Vec<(Arc<Import>, u64, Arc<Import>, u64, u64)> {
        l.iter()
            .filter_map(|g| {
                let ((a, i), (b, j)) = (self.behind(self.lies.get(&g.at)?.place)?, self.behind(g.place)?);
                Some((a, i, b, j, g.size))
            })
            .collect()
    }

    /// Whether the processor has any of what lies at `at`, or is putting something there.
    pub fn is_lent(&self, at: u64) -> bool {
        self.lent.contains_key(&at) || self.filling.contains(&at)
    }

    /// Bytes free in the pieces of a book.
    pub fn room(&self, book: usize) -> u64 {
        self.books[book].room()
    }

    /// What lies in the emptiest piece of the card's memory goes into the holes of others, and the piece back to the card: one, if there is one like that.
    fn tidy(&mut self, space: &agc::space::Space) -> bool {
        // (**Only what never changes.** A recording names indices and arguments where they lie on the card, and the programs before them in the same recording write them through the table: one recorded
        // before a move and sent after it would draw with the last frame's. It is little that this leaves: 130 MiB more where the most is in use, 2026-12-25.)
        // (And only for holes worth it, a 64th of the card or where nearly all of it is taken: a piece that goes is asked for again with the next part of a level. In the PC's memory where the PC has little left.)
        let (worth, full) = super::gpu().map_or((0, true), |g| (g.memory_whole() / 64, g.full()));
        let wanted = |k: usize| if k == FAR { !super::heat::pc_has_room() } else { full || self.books[k].holes() >= worth };
        let mut l: Vec<_> = [STAYS, FAR].into_iter().chain((moves() == 4).then_some(WRITTEN)).filter(|&k| wanted(k)).flat_map(|k| self.books[k].loose().into_iter().map(move |l| (k, l))).collect();
        if matches!(moves(), 2 | 3) {
            static TURN: AtomicU64 = AtomicU64::new(0);
            let t = TURN.fetch_add(1, Relaxed) as usize;
            let k = if moves() == 3 { t % 2 } else { 0 };
            l = self.books[k].any(t).map(|x| (k, x)).into_iter().collect();
            // (Room for it, in a piece of its own.)
            if let Ok((at, _)) = self.memory(space, PIECE, k) {
                self.books[k].give(at, PIECE);
            }
        }
        for (k, (piece, n, used)) in l {
            // All that lies there: its place, its address, its size. (Not while the processor has some of it, nor while something that moved out still rests there.)
            let mut all: Vec<(u64, u64, u64)> = self.whose.range(piece..piece + n).filter_map(|(&p, &a)| Some((p, a, self.lies.get(&a)?.size))).collect();
            if all.iter().any(|x| self.is_lent(x.1)) || all.iter().map(|x| x.2).sum::<u64>() != used {
                continue;
            }
            all.sort_unstable_by_key(|x| std::cmp::Reverse(x.2));
            let mut to = Vec::with_capacity(all.len());
            for x in &all {
                // (A test, `moves` 2 and 3, has a new one made for that.)
                match self.books[k].take_in(x.2, |p, empty| p != piece && (!empty || matches!(moves(), 2 | 3))) {
                    Some(h) => to.push((x.1, h.0)),
                    None => break,
                }
            }
            let give = |me: &mut All, to: &[(u64, u64)]| to.iter().zip(&all).for_each(|(h, x)| me.books[k].give(h.1, x.2));
            if to.len() < all.len() {
                give(self, &to);
                continue;
            }
            // (What moves out of a piece rests with it, not by itself.)
            let resting = self.left.len();
            match self.shift(space, &to, k == FAR, true) {
                Ok(true) => self.left.truncate(resting),
                // (Something on its way writes there at the card's own address: another time.)
                Ok(false) => {
                    give(self, &to);
                    continue;
                }
                Err(e) => {
                    crate::error!("render: buffers: the piece at {piece:#x} could not move, and none do any more: {e}");
                    self.stuck = true;
                    return false;
                }
            }
            self.books[k].remove(piece);
            if let Some((memory, _)) = self.pieces.remove(&piece) {
                self.old.push((memory, crate::host::FRAMES.load(Relaxed) + REST));
            }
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
        let (mut loan, old) = match self.leaving.iter().position(|l| l.host() == host) {
            Some(k) => (self.leaving.swap_remove(k), true),
            None => (Loan::new(lo, hi - lo)?, false),
        };
        if loan.size() != hi - lo {
            self.leaving.push(loan);
            return Err(format!("{lo:#x}: lent before with another size"));
        }
        keep(lo, hi - lo, None);
        self.changed(lo);
        if old && !contents {
            // SAFETY: the loan's own view of all of it, nobody else's until it is shown. (Zeros all over, as new memory of the console's: parts of it nothing lay in yet count as that.)
            unsafe { std::ptr::write_bytes(host as *mut u8, 0, (hi - lo) as usize) };
        }
        // SAFETY: the loan's view, which stays until the card has let go of it (`tend`).
        let home = unsafe { space.share(lo, host, hi - lo, contents, &|| true) }?;
        loan.show()?;
        let before = self.before.get(&lo).map_or(0, |x| x.0);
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
        // SAFETY: the loan's own view, all of it there; what the engine makes of its memory now is another loan's.
        if !self.lent.get(&lo).is_some_and(|l| unsafe { super::statics::settled(lo, lo + l.loan.size(), l.loan.host() as *const u8) }) {
            return Ok(());
        }
        let Some(mut l) = self.lent.remove(&lo) else { return Ok(()) };
        let n = l.loan.size();
        if self.lies.get(&lo).is_some_and(|x| STREAMS.iter().chain(&LEADS).any(|&at| at as u64 + 5 == x.maker)) {
            // SAFETY: the loan's own view of its memory, all of it there.
            keep(lo, n, Some(unsafe { std::slice::from_raw_parts(l.loan.host() as *const u32, n as usize / 4) }));
        }
        l.loan.hide()?;
        if let Err(e) = space.back(lo, n, &l.home) {
            // (Still where it was, for the card and for the processor.)
            keep(lo, n, None);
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

/// How many pieces nothing lies in are there for what stays and for what the card writes, while a place loads: an eighth of what the card has left before it counts as nearly full. The parts of a level that come
/// in while somebody plays take those, 20 pieces and more in the first minutes of 1-1. With nearly all of the card taken none. The last: of the PC's memory, where buffers the card doesn't come to lie there.
fn spares() -> [u64; 3] {
    let Some(gpu) = super::gpu() else { return [1, 1, 0] };
    let far = if super::heat::on() && super::heat::pc_has_room() { 8 } else { 0 };
    if gpu.full() {
        return [0, 0, far];
    }
    let left = gpu.memory_share().map_or(0, |(used, may)| (may / 100 * 70).saturating_sub(used));
    let n = (left / 8 / PIECE).clamp(1, 16);
    [n, n.min(2), far]
}

/// Pieces are asked of the driver here, where nobody waits for them: that takes 2 to 35 ms, and whoever makes a buffer meanwhile would wait with the one that needed it. All `spares` while a place loads; while
/// somebody plays one, once none is left: whoever else needs the driver stands as long as that takes, the frame too. (None before the first.)
fn ahead(space: &agc::space::Space, spares: [u64; 3]) {
    for (k, n) in [STAYS, WRITTEN, FAR].into_iter().zip(spares) {
        let n = if crate::loading::busy() { n } else { n.min(1) };
        let wanted = |g: &All| g.full.is_none() && g.books[k].pieces() > 0 && g.books[k].empties(PIECE) < n;
        if !wanted(&ALL.lock()) {
            continue;
        }
        let Ok(piece) = space.piece(PIECE, k == FAR) else { return };
        let mut g = ALL.lock();
        let first = g.next;
        g.next += PIECE.next_multiple_of(1 << 30);
        g.pieces.insert(first, (piece, PIECE));
        g.books[k].add(first, PIECE, k == FAR);
    }
}

/// Looks after what is lent, and after what isn't needed any more, for as long as the game runs.
fn tend() {
    let (mut swept, mut ticks, mut spare) = (Instant::now(), 0u32, [1, 1, 0]);
    loop {
        // (What waits for a moment between two pictures is tried again within that.)
        let until = Instant::now() + TEND;
        while super::heat::waits() && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(2));
            if let Some(space) = super::space() {
                super::heat::again(&mut ALL.lock(), space);
            }
        }
        std::thread::sleep(until.saturating_duration_since(Instant::now()));
        let Some(space) = super::space() else { continue };
        // (How full the card is is a question to the driver: now and then.)
        if ticks % 25 == 0 {
            spare = spares();
        }
        ahead(space, spare);
        let mut g = ALL.lock();
        if !g.spoil.is_empty() {
            g.spoil(space);
        }
        if swept.elapsed() >= SWEEP {
            swept = Instant::now();
            g.wake();
            // (Those stay that would be asked for again, `spares`.)
            for (first, n) in [STAYS, WRITTEN, FAR].into_iter().zip(spare.map(|n| n * PIECE)).flat_map(|(k, spare)| g.books[k].empty(spare)).collect::<Vec<_>>() {
                g.pieces.remove(&first);
                g.gone = (g.gone.0 + 1, g.gone.1 + n);
            }
            let mut m = crate::mem::MEM.lock();
            g.addresses.empty(ADDRESSES).into_iter().for_each(|(at, n)| m.free_addresses(at, n));
        }
        if !g.stuck && (matches!(moves(), 2 | 3) || moves() != 0 && ticks % 10 == 0 && super::gpu().is_some_and(|g| g.tight())) {
            g.wake();
            g.tidy(space);
        }
        super::heat::tend(&mut g, space);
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
        let due: Vec<(u64, u64)> = g.lent.iter().filter(|&(&lo, l)| !live(&g, lo, l.loan.size()) || l.before < TIMES && now.duration_since(l.since) >= lent_for(l.before)).map(|(&lo, l)| (lo, l.loan.size())).collect();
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

/// `DS_RENDER_PART=<n>`: 0 the longest lists have all of their memory, 1 a part whatever the card has. Else where it has little (`render::little`).
fn part_on() -> bool {
    static SET: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    match *SET.get_or_init(|| std::env::var("DS_RENDER_PART").ok().and_then(|v| v.trim().parse().ok())) {
        Some(n) => n != 0,
        None => super::gpu().is_some_and(super::little),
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
    g.makers.entry(maker).or_default().asked += 1;
    if g.full.as_ref().is_some_and(|f| f.1.elapsed() < LATER) || g.rather_shared(maker) {
        return None;
    }
    g.wake();
    let kind = if fixed { STAYS } else { WRITTEN };
    let part = PARTLY.contains(&maker) && size >= 12 << 20 && part_on();
    let probes = super::probes::is_table(maker, size);
    let own = (part || probes).then(|| g.part(space, size, part)).flatten();
    if let Some(at) = own.filter(|_| probes) {
        super::probes::table_made(at);
    }
    let at = match own.map_or_else(|| g.place(space, maker, size, small, kind, filled, if fixed && !filled { bytes } else { 0 }), Ok) {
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
        let had = g.lent.contains_key(&lo);
        // (Nothing of anybody's lies there, and it is lent with zeros: `place`, `lend`. Not lent, it is as soon as it is written: only slower.)
        match g.lend(space, lo, hi, false) {
            Ok(()) => {}
            Err(e) => {
                crate::warn!("render: buffers: {lo:#x} could not be lent for its first contents: {e}");
                if !had && let Err(e) = space.clear(at, size) {
                    crate::error!("render: buffers: {size} bytes at {at:#x} could not be cleared: {e}");
                }
            }
        }
    }
    BYTES.fetch_add(size, Relaxed);
    if size >= 8 << 20 {
        let from: Vec<String> = crate::exception::current_guest_returns(4, &crate::exception::readable).iter().map(|a| format!("{:#x}", a.wrapping_sub(crate::own::base()))).collect();
        crate::info!("render: buffers: {:.1} MiB at {at:#x} made by {}", size as f64 / 1048576.0, from.join(" from "));
    }
    g.live.insert(at, Buf { size, small, maker, kind, parts: 0 });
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
    if kind == COMES_ALONG && fixed && bytes != 0 {
        // (One of a mesh's streams, in its place beside the others.)
        if let Some(at) = part_of(object, bytes) {
            with_room(|| put(at, data, bytes, true));
            return made(game, object, format, stride, count, flags, at);
        }
    }
    let arguments = kind == 0 && data == 0 && flags & ARGUMENTS != 0;
    if on() && bytes != 0 && (fixed || kind == CARD_WRITES || arguments) {
        let maker = caller().filter(|&m| kind != COMES_ALONG || m == MESHES);
        if let Some(at) = maker.and_then(|m| with_room(|| take(m, bytes, false, fixed && kind & CARD_WRITES == 0))) {
            if fixed {
                with_room(|| put(at, data, bytes, kind == COMES_ALONG));
            }
            if arguments {
                // (Nothing to draw and nothing to launch until a program says so: what lay there before may be anything.)
                if let Some(Err(e)) = with_room(|| super::space().map(|s| s.clear(at, bytes.next_multiple_of(4)))) {
                    crate::warn!("render: buffers: {bytes} bytes of arguments at {at:#x} could not be cleared: {e}");
                }
            }
            if arguments {
                counts_at(at, bytes);
            }
            return made(game, object, format, stride, count, flags, at);
        }
    }
    // (Out of a file shown in the game's memory, `filemap`, which the card doesn't see: a copy of the buffer's own, as the engine makes one of any other data.)
    let flags = if flags & COMES_ALONG != 0 && crate::filemap::is_ours(data) { flags & !COMES_ALONG } else { flags };
    let r = game(object, format, stride, count, flags, data);
    if arguments {
        // SAFETY: the object the engine's function has just filled in.
        counts_at(unsafe { std::ptr::read_unaligned((object + 0x10) as *const u64) }, bytes);
    }
    if says() && flags & 2 == 0 {
        // SAFETY: the object the engine's function has just filled in.
        let at = unsafe { std::ptr::read_unaligned((object + 0x10) as *const u64) };
        crate::info!("render: buffers: the engine's own at {at:#x}, {bytes} bytes: format {format:#x}, {count} of {stride} bytes, flags {flags:#x}, starting data {}, made by {:x?}", data != 0, caller());
    }
    r
}

/// Buffers with counts for draws (`ARGUMENTS`), where they lie and how long they are: the few that hold more than one launch's (20 bytes). They stay as long as the engine does.
static COUNTS: parking_lot::RwLock<Vec<(u64, u64)>> = parking_lot::RwLock::new(Vec::new());
fn counts_at(at: u64, bytes: u64) {
    if at != 0 && bytes > 32 {
        let mut g = COUNTS.write();
        g.retain(|x| x.0 != at);
        g.push((at, bytes));
    }
}
/// The one `addr` lies in (from, bytes).
pub fn counts(addr: u64) -> Option<(u64, u64)> {
    COUNTS.read().iter().find(|x| (x.0..x.0 + x.1).contains(&addr)).copied()
}

/// `DS_BUFFERS_SAY=1` (tests): the buffers that stay where the engine puts them are told, but those that get memory anew each frame.
fn says() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_BUFFERS_SAY").is_ok_and(|v| v.trim() == "1"))
}

/// The engine's object for a buffer whose memory is at `at`.
fn made(game: extern "sysv64" fn(u64, u32, u32, u32, u32, u64) -> u64, object: u64, format: u32, stride: u32, count: u32, flags: u32, at: u64) -> u64 {
    let r = game(object, format, stride, count, flags | COMES_ALONG, at);
    // (As the engine would have left it: its memory's address, for whoever reads or frees it, and its own flags.)
    // SAFETY: the object the engine's function has just filled in.
    unsafe {
        std::ptr::write_unaligned((object + 0x10) as *mut u64, at);
        std::ptr::write_unaligned((object + 0x18) as *mut u32, flags);
    }
    r
}

/// A mesh being made: its object, where its next stream goes, where its stretch ends and begins.
struct Mesh {
    object: u64,
    next: u64,
    end: u64,
    at: u64,
}

static MAKING: Mutex<Vec<Mesh>> = Mutex::new(Vec::new());

/// The meshes' maker: the object, the vertices' parts, the indices. **A mesh's streams lie side by side**, as in its file. (Each by itself until 2026-12-26: 28,181 buffers in the courtyard, whose larger
/// ones took whole windows, 1,045 MiB for 766 MiB of data.)
/// A mesh's parts: how many, then 24 bytes for each (its name, its format, where it lies, its bytes). Its indices: how wide they are (0 four bytes, 1 two), how many, where.
extern "sysv64" fn mesh(object: u64, vertices: u64, indices: u64) {
    let Some(game) = own::mesh() else { return };
    use crate::own::rd;
    // (The maker's own streams end here in its object, 11 of 40 bytes each and the indices.)
    let of = || -> Option<u64> {
        // SAFETY: what the engine is about to read itself.
        let (parts, wide, n, data) = unsafe { (rd::<u64>(vertices), rd::<u32>(indices), rd::<u32>(indices + 4) as u64, rd::<u64>(indices + 8)) };
        let mut all = if data != 0 { (n.next_multiple_of(2) * if wide == 1 { 2 } else { 4 }).next_multiple_of(16) } else { 0 }.next_multiple_of(BESIDE);
        // SAFETY: the same.
        let count = unsafe { rd::<u32>(parts) } as u64;
        for k in 0..count.min(32) {
            // SAFETY: the same.
            all += unsafe { rd::<u32>(parts + 8 + 24 * k + 0x10) as u64 }.next_multiple_of(16).next_multiple_of(BESIDE);
        }
        (count > 0 && all < 1 << 30).then_some(all)
    };
    let at = if on() && vertices != 0 && indices != 0 { of().and_then(|n| Some((with_room(|| take(MESHES, n, false, true))?, n))) } else { None };
    if let Some((at, n)) = at {
        if let Some(b) = ALL.lock().live.get_mut(&at) {
            // (One more than its streams until all of them are there.)
            b.parts = 1;
        }
        MAKING.lock().push(Mesh { object, next: at, end: at + n, at });
    }
    game(object, vertices, indices);
    if let Some((at, _)) = at {
        MAKING.lock().retain(|m| m.at != at);
        with_room(|| part_gone(at));
    }
}

/// Streams of a mesh begin at multiples of this.
const BESIDE: u64 = 64;

/// The place of a stream of the mesh whose object this buffer's is a part of.
fn part_of(object: u64, bytes: u64) -> Option<u64> {
    let mut g = MAKING.lock();
    let m = g.iter_mut().find(|m| object >= m.object && object < m.object + 0x300)?;
    let at = m.next;
    if at + bytes > m.end {
        return None;
    }
    m.next = at + bytes.next_multiple_of(BESIDE);
    let whole = m.at;
    drop(g);
    let mut g = ALL.lock();
    g.parts.insert(at, whole);
    g.live.get_mut(&whole)?.parts += 1;
    Some(at)
}

/// One stream fewer lies in the stretch at `at`; the last one gives it up.
fn part_gone(at: u64) {
    let mut g = ALL.lock();
    let Some(b) = g.live.get_mut(&at) else { return };
    b.parts = b.parts.saturating_sub(1);
    if b.parts == 0 {
        drop(g);
        given_up(at);
    }
}

/// Fixed data into the card's memory at `at`; of a `mesh`: the processor keeps it too.
fn put(at: u64, data: u64, bytes: u64, mesh: bool) {
    let Some(space) = super::space() else { return };
    // (Whether it comes out of another buffer of ours: then under the lock, so that it stays lent meanwhile.)
    let out_of_ours = data.saturating_add(bytes) > FROM && ours(data.max(FROM));
    let r = loop {
        // (Out of another buffer of ours: lent first, not by a fault in the middle of the copy, under the locks here.)
        system(data, bytes);
        let mut g = ALL.lock();
        if !g.here(data, bytes) {
            continue;
        }
        g.changed(at);
        let lo = at & !(GRAIN - 1);
        if !out_of_ours && !g.lent.contains_key(&lo) && g.within_reach(at).is_none() {
            // (Its room among what goes over next is taken under the lock: whatever is asked of this window from now on comes behind it. The copy holds nobody up.)
            let room = space.room(at, bytes);
            drop(g);
            // SAFETY: what the engine's maker was given to copy, none of ours.
            break room.map(|r| unsafe { r.fill(data as *const u8) });
        }
        // (In the PC's memory: no copy of the card's, and nothing it does yet reads there. A large one has its windows to itself: it is copied with nobody waiting, 16 ms for 19 MiB, and stays there meanwhile.)
        if !out_of_ours && bytes > SMALL && !g.lent.contains_key(&lo)
            && let (Some(p), Some(a)) = (g.within_reach(at), g.lies.range(..=at).next_back().map(|x| *x.0))
        {
            g.filling.push(a);
            drop(g);
            // SAFETY: what the engine's maker was given to copy, none of ours; the place is its buffer's alone, in a piece that stays while something lies there.
            unsafe { std::ptr::copy_nonoverlapping(data as *const u8, p, bytes as usize) };
            let mut g = ALL.lock();
            if let Some(k) = g.filling.iter().position(|x| *x == a) {
                g.filling.swap_remove(k);
            }
            break Ok(());
        }
        // SAFETY: what the engine's maker was given to copy, or to lay its buffer over; the loan's view of its whole
        // window, of which this part is `at`'s alone.
        break unsafe {
            match g.lent.get(&lo) {
                // (A small one, in a window the processor has just now.)
                Some(l) => {
                    std::ptr::copy_nonoverlapping(data as *const u8, (l.loan.host() + (at - lo)) as *mut u8, bytes as usize);
                    Ok(())
                }
                None => match g.within_reach(at) {
                    // (In the PC's memory: no copy of the card's. Nothing it does yet reads there.)
                    Some(p) => {
                        std::ptr::copy_nonoverlapping(data as *const u8, p, bytes as usize);
                        Ok(())
                    }
                    None => space.put(at, data as *const u8, bytes),
                },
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
    if super::pixels::gone(memory) || crate::filemap::gone(memory) {
        return true;
    }
    if !ours(memory) {
        return false;
    }
    let mut g = ALL.lock();
    if let Some(whole) = g.parts.remove(&memory) {
        drop(g);
        part_gone(whole);
        return true;
    }
    let Some(b) = g.live.remove(&memory) else {
        crate::error!("render: buffers: {memory:#x} given up, which is no buffer of ours");
        return true;
    };
    if let Some(m) = g.makers.get_mut(&b.maker) {
        (m.now, m.bytes) = (m.now.saturating_sub(1), m.bytes.saturating_sub(b.size));
    }
    BYTES.fetch_sub(b.size, Relaxed);
    noted(|t| format!("{t} - {memory:x}"));
    COUNTS.write().retain(|x| x.0 != memory);
    if checked() {
        FROM_MESH.lock().get_or_insert_default().remove(&memory);
    }
    if !b.small {
        g.before.remove(&memory);
    }
    let flip = crate::host::FRAMES.load(Relaxed);
    if let Some((n, ..)) = spoils().filter(|x| x.2.is_none_or(|m| m == b.maker)) {
        g.spoil.push_back((memory, b.size, flip + n));
    }
    g.resting.push_back((memory, b, flip + REST));
    true
}

/// `DS_BUFFERS_SPOIL=<flips>,<hex>[,<maker, hex>]`: a buffer that is given up holds that number everywhere so many flips later (less than `REST`): whatever still reads it then shows at once, and not once in 200 times.
fn spoils() -> Option<(u64, u32, Option<u64>)> {
    static SET: std::sync::OnceLock<Option<(u64, u32, Option<u64>)>> = std::sync::OnceLock::new();
    *SET.get_or_init(|| {
        let v = std::env::var("DS_BUFFERS_SPOIL").ok()?;
        let mut l = v.split(',').map(str::trim);
        let hex = |x: &str| u64::from_str_radix(x.trim_start_matches("0x"), 16).ok();
        Some((l.next()?.parse().ok()?, l.next().and_then(hex)? as u32, l.next().and_then(hex)))
    })
}

/// The engine's delayed free: its backend, the memory (of buffers and textures).
extern "sysv64" fn give_up(backend: u64, memory: u64) -> u64 {
    if with_room(|| given_up(memory)) { 0 } else { own::give_up().map_or(0, |game| game(backend, memory)) }
}

/// The heaps' free: the memory, how.
extern "sysv64" fn free(memory: u64, how: u32) -> u64 {
    crate::heapwho::freed(memory);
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
        let x = g.before.entry(lo).or_insert((0, t));
        // (Left alone for much longer than it was lent: it begins anew.)
        if t.duration_since(x.1) > lent_for(x.0) * 5 {
            x.0 = 0;
        }
        *x = (x.0 + 1, t);
        x.0
    };
    if let Some(l) = g.lent.get_mut(&lo) {
        l.before = times;
    }
    let n = {
        let x = g.touched.entry(maker).or_insert((rip, write, 0));
        x.2 += 1;
        x.2
    };
    drop(g);
    if write {
        // (Without the lock: who works with one of the sets may be waiting for it, at a touch of its own.)
        super::statics::touched(lo, hi);
    }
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
    mesh (also): 0xaa06a0, fn(u64, u64, u64), mesh;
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
        "    render: buffers: {} in the card's own memory, {:.1} MiB of {:.0} MiB in {} pieces ({} given back, {:.0} MiB; {} buffers and windows moved together, {:.0} MiB, {} times one waited); {} made in all, {} resting; {} windows or groups of them lent to the processor now ({:.1} MiB), {} went back ({:.1} MiB), {} on their way, {} times addresses waited for one{}\n",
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
        g.kept_back,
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
        s += &format!("    render: buffers: the processor came {n} times to those made at eboot+{m:#x}, first {} by {}{}\n", if *write { "writing" } else { "reading" }, crate::exception::describe_guest(*rip), if g.rather_shared(*m) { ", its next ones are made in the PC's memory" } else { "" });
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A maker loses its place on the card by the share of its buffers the processor comes to, never by a count that adds up over the hours.
    #[test]
    fn a_few_that_are_read_never_take_a_maker_off_the_card() {
        // (The meshes and the light probes' tables of two rounds through all places; the meshes after ten hours of that.)
        assert!(!rather_shared(281, 71_467) && !rather_shared(38, 2_421) && !rather_shared(281 * 60, 71_467 * 60));
        // (Small ones that are read every time, and what becomes of one that no longer is.)
        assert!(rather_shared(6, 6) && rather_shared(3, 24) && !rather_shared(3, 25) && !rather_shared(2, 2));
        assert_eq!([1, 2, 3].map(|n| lent_for(n).as_secs()), [8, 32, 128]);
    }
}
