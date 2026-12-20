//! The game's memory on the frame builder's card, page by page (`frame`): which pages the card
//! lacks the CPU's newest words of, and which the builder's own GPU wrote.
//!
//! A page goes to the card when a command reads it and the CPU wrote it since it last went. The
//! guest write watch tells each such write once (`ww::half_take`), looked at a MiB at a time, once a
//! submission. A page the builder's GPU never wrote goes whole. Of one it did, the words the CPU
//! wrote last go: guest memory's words there are kept as they were last looked at, and a word that
//! differs is the CPU's. With one, or a write where no result landed (below), the CPU was at work in
//! the page, and the words that do not differ go too where the GPU has not written them since the CPU
//! did, which the landings tell: the game's per-frame memory goes round, the same constants at the
//! same places each time, over what the GPU left there in between (four flashes in 1,100 frames, run
//! 20261218-194602). The landings tell it only once the current renderer is through the frame the
//! builder's GPU last wrote the page in (`committed`), as the game waits for before it writes there.
//! What goes to the card goes from the words kept, not from guest memory again: the
//! game's other threads write on meanwhile, and a word kept that the card never got would never
//! differ again where the game writes the same value each frame (a pass of the exposure's sort with
//! another pass's constants: the picture dark for seconds, every ~100 frames, run 20261218-192949).
//! Everything else on the card stays as the GPU left it, for as long as the game
//! leaves it: the game's GPU carries much from frame to frame in buffers (particles, the light
//! probes, counters of 16 bytes among the CPU's own words).
//!
//! Beside the current renderer guest memory also gets that renderer's results: gathered write-backs,
//! labels, timestamps. They are not the CPU's: the host's stores of them are noted among the words
//! kept (`landing`), and with the builder that renderer stores them all through the host (its GPU's
//! own stores through imported memory, which nothing here sees, refused: `gpu::REFUSE_IMPORTS`).
//!
//! Memory the engine gives out again (`given`, from its allocate, `half::allocs`) begins anew:
//! whatever a GPU left in it is dead, its pages the CPU's. Each job that records commands and each
//! frame's data get a fresh block, so this is what becomes of nearly all the memory both write. No
//! comparison sees a word there where the current renderer's GPU had left the very value the CPU
//! writes next (0, 1, 2, 0x10: ~3 wrong constants a frame, the exposure's sort reading another pass
//! among them, run 20261218-202909).
//!
//! Alone (`solo`) the results that land are the builder's own, and only those something reads or that
//! share a page with the CPU's words (`back`): the small ones (64 KiB or less, the current renderer's
//! old rule), the arrays and spans the game's known reads name, and every page both write in. Of
//! what does not go back one thing is not seen, once: the CPU writing again the very value guest
//! memory still has over a word the card has changed. `DS_HALF_ALONE_RETURN=check` lets everything go
//! back and counts exactly those. What the builder itself reads of guest memory (tables of images,
//! pointers, textures, labels) has to be there as well: a page that is `behind` is fetched from the
//! card first, and goes back from then on (left out, the world was nearly black, its materials'
//! tables filled by copies of the card's: run 20261219-031558).
//!
//! Alone the looks run ahead of the builder (`State::round`, a thread of its own): each time the engine
//! hands something over, every window the builder ever named is looked at, what the engine gave out
//! again begins anew, and the words the CPU wrote in the card's pages are found and laid ready for the
//! next command (`Pages::found`). The builder looks itself only at what that thread has not come to
//! yet. On the builder's thread the looks were 8 of a frame's 64 ms, the comparisons' lock, held by
//! the thread that stores the results, 5.5 (run 20261219-054141). Every window named is looked at every
//! time: looked at once a frame where nobody had written for ~9 frames, the engine's frame memory, gone
//! round after longer than that, reached the card a frame late (a frame twice as bright at the level's
//! start, run 20261219-061529), for 2 ms a frame.
//!
//! What was tried before this (2026-12-18): every 64 KiB piece a frame named hashed at its first use
//! and in each submission after, and what the builder's GPU had written taken again from guest
//! memory in the next frame (~200 of a frame's ~300 ms; the other renderer's words, another
//! frame's); then whole pages by the write watch, with a written buffer's range kept from copies in
//! its frame (~200 MB of the level's data lost at the load, the light probes' among them: a range
//! says where a program may write, not where it did), in its frame and the next (counters the game
//! leaves for longer overwritten), and the words compared without the GPU's own stores among them
//! (frames black, white or without the sun's shadows).

use super::exec::{SPAN_BASE, SPAN_END};
use parking_lot::{Mutex, MutexGuard};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

const PAGE: u64 = 4096;
/// The pages looked at together: 1 MiB.
const WINDOW: usize = 256;
/// The pages one entry of `State::gpu` stands for: 64 KiB.
const PIECE: usize = 16;
/// The windows one lock covers while they are looked at, or begin anew: 64 MiB.
const CHUNK: usize = 64;
/// Windows not due between two that are, looked at with them in one question.
const GAP: usize = 2;
/// The moments (some 44 a frame) after which a window no command named is not looked at ahead any more.
const NAMED: u32 = 150;

/// What `Pages` asks of the game's memory. Pages are numbered from the span's start.
pub trait Memory {
    /// The pages of [p0, p1) the CPU wrote since they were last asked for here, into `out`; false
    /// where nothing can tell.
    fn written(&mut self, p0: u64, p1: u64, out: &mut Vec<u64>) -> bool;
    /// The moments so far (`solo::moment`): a look begun now sees every write the CPU made before any
    /// of them. None where each submission is a moment of its own.
    fn moment(&self) -> Option<u32> {
        None
    }
    /// Where the run of pages like the one at address `a` ends, and whether they are readable.
    fn run(&mut self, a: u64) -> (u64, bool);
    /// Whether the current renderer holds page `p`: a read of it has it given back.
    fn held(&self, p: u64) -> bool;
    /// The words of pages [p0, p1) kept as they are now, where they are not kept already: each such
    /// page's to `f`.
    fn keep(&mut self, p0: u64, p1: u64, f: &mut dyn FnMut(u64, &[u32]));
    /// `keep` of many runs of pages: each page that could be read, with its words for the card; and of `bare`
    /// runs, whose words the card does not need.
    fn keep_many(&mut self, runs: &[(u64, u64)], bare: &[(u64, u64)]) -> Vec<(u64, Box<Laid>)> {
        let mut v = Vec::new();
        for &(p0, p1) in runs {
            self.keep(p0, p1, &mut |p, w| v.push((p, Laid::whole(w))));
        }
        for &(p0, p1) in bare {
            self.keep(p0, p1, &mut |_, _| ());
        }
        v
    }
    /// Whether guest address `a` lies in memory that is the card's alone once a program's written range covers
    /// a page of it whole: the engine's frame memory, given out for that one use.
    fn one_use(&self, _a: u64) -> bool {
        false
    }
    /// Whether a result landed in page `p` after landing `seq`.
    fn landed_after(&self, _p: u64, _seq: u64) -> bool {
        true
    }
    /// The frames the current renderer is through: every result of theirs is in guest memory.
    fn committed(&self) -> u32;
    /// The blocks of guest memory the engine's allocate gave out since they were last asked for
    /// (address and bytes), of those with pages of the builder's GPU's in them.
    fn given(&mut self, out: &mut Vec<(u64, u64)>);
    /// Pages [p0, p1) are kept no more.
    fn drop_kept(&mut self, p0: u64, p1: u64);
    /// Words [k0, k1) of page `p`, kept, are the CPU's from now on, whatever stands there: they go
    /// with the next look.
    fn afresh(&mut self, p: u64, k0: usize, k1: usize);
    /// The runs of words of page `p` the CPU wrote since the last look, each to `f` (the first one's
    /// number in the page), those that do not show it among them when `settled` (the current renderer
    /// is through what the GPU wrote there) and the write watch `told` of a write in the page; then
    /// kept as they are now. False for a page never kept.
    /// (`seq`: the landings done when the look that told of it was taken, `landings`.)
    fn changed(&mut self, p: u64, told: bool, settled: bool, seq: u64, f: &mut dyn FnMut(usize, &[u32])) -> bool;
    /// The landings of results done so far.
    fn landings(&self) -> u64 {
        u64::MAX
    }
    /// Pages [p0, p1) begin anew: what the GPU writes there goes back no more, till it is asked for.
    fn no_more_back(&mut self, _p0: u64, _p1: u64) {}
    /// Program `by` (0: not known) is about to write guest [a, a + n), for the first time in a frame: what of it
    /// goes back is told (before its pages are the GPU's: whoever reads a page of it meanwhile finds it known).
    fn goes_back(&mut self, _by: u64, _a: u64, _n: u64) {}
}

/// What is to go to the card before the next command.
#[derive(Default)]
pub struct Copies {
    /// Runs of guest bytes, from guest memory.
    pub runs: Vec<(u64, u64)>,
    /// Runs of words kept: the guest address, the page of `laid` they are in, the first one there and how
    /// many.
    pub kept: Vec<(u64, u32, u32, u32)>,
    laid: Vec<Box<Laid>>,
}

impl Copies {
    pub fn is_empty(&self) -> bool {
        self.runs.is_empty() && self.kept.is_empty()
    }

    pub fn clear(&mut self) {
        self.runs.clear();
        self.kept.clear();
        if !self.laid.is_empty() {
            let mut g = LAID.lock();
            g.append(&mut self.laid);
            g.truncate(4096);
        }
    }

    /// The words of a run kept.
    pub fn words(&self, k: &(u64, u32, u32, u32)) -> &[u32] {
        &self.laid[k.1 as usize].words[k.2 as usize..(k.2 + k.3) as usize]
    }

    /// The words kept taken out, the runs left.
    pub fn take_kept(&mut self) -> Copies {
        Copies { runs: Vec::new(), kept: std::mem::take(&mut self.kept), laid: std::mem::take(&mut self.laid) }
    }

    /// Guest [a, a + n) from guest memory.
    pub fn run(&mut self, a: u64, n: u64) {
        match self.runs.last_mut() {
            Some(l) if l.0 + l.1 == a => l.1 += n,
            _ => self.runs.push((a, n)),
        }
    }
}

/// Words of a page on their way to the card: the newest of each, whoever found it.
pub struct Laid {
    words: [u32; 1024],
    set: [u64; 16],
}

/// Their room, used again: ~900 a frame.
static LAID: Mutex<Vec<Box<Laid>>> = Mutex::new(Vec::new());

impl Laid {
    fn room() -> Box<Laid> {
        LAID.lock().pop().unwrap_or_else(|| Box::new(Laid { words: [0; 1024], set: [0; 16] }))
    }

    /// All words of a page.
    fn whole(w: &[u32]) -> Box<Laid> {
        Laid::whole_in(Laid::room(), w)
    }

    fn whole_in(mut l: Box<Laid>, w: &[u32]) -> Box<Laid> {
        l.words.copy_from_slice(w);
        l.set = [u64::MAX; 16];
        l
    }
}

/// What the takes did, for the log.
#[derive(Default, Clone, Copy)]
pub struct Stats {
    /// Runs of windows looked at, the windows, the pages found written.
    pub looks: u64,
    pub windows: u64,
    pub written: u64,
    /// Windows nothing could tell of.
    pub untold: u64,
    /// Bytes to copy to the card.
    pub bytes: u64,
    /// Pages of the builder's GPU's looked at word by word, those with no word of the CPU's, and the
    /// runs of words that were.
    pub own: u64,
    pub own_same: u64,
    pub own_runs: u64,
    /// Of them, those the current renderer is not through with.
    pub unsettled: u64,
    /// Pages needed while the current renderer holds them, read through it.
    pub through: u64,
    /// Blocks the engine gave out again over pages of the builder's GPU's, and those pages.
    pub blocks: u64,
    pub afresh: u64,
    /// Pages that became the builder's GPU's, their words kept; those of them nobody had written since they
    /// were given out, which the card was not given; and the CPU's writes in such pages later on.
    pub kept: u64,
    pub bare: u64,
    pub strays: u64,
}

/// What the builder and the thread that looks ahead of it share.
pub struct State {
    /// A bit a page: the card lacks the CPU's words of it (every page at first).
    need: Vec<AtomicU64>,
    /// A bit for each word of `need` that may have one set (a range of 112 MiB, which thousands of a
    /// frame's commands name, is 448 of its words and 7 of these).
    need1: Vec<AtomicU64>,
    /// A bit a page: the builder's GPU wrote in it (or may have: a written buffer covers it), its
    /// words kept. Read by the engine's threads too (`given`).
    own: Arc<Vec<AtomicU64>>,
    /// The moment each window was last looked at (the submission, beside the current renderer); 0: no
    /// command has named it yet.
    looked: Vec<AtomicU32>,
    /// The frame the builder's GPU last wrote in each piece in, plus one; and in each page.
    gpu: Vec<AtomicU32>,
    last: Vec<AtomicU32>,
    /// A bit a page: needed for words given out again alone, the write watch told of no write there.
    untold: Vec<AtomicU64>,
    /// A bit a page: the CPU may have written it since it was last given out (`unwritten`). Cleared by the
    /// engine's threads, before whoever asked for the memory has it.
    wrote: Arc<Vec<AtomicU64>>,
    /// A bit a page: the GPU's, kept, but the card was not given its words: dead ones, nobody had written them
    /// since the page was given out, and a program's range covers it whole.
    bare: Vec<AtomicU64>,
    /// Held while a chunk's windows are looked at or pages of it begin anew; the pages found.
    chunks: Vec<Mutex<Vec<u64>>>,
    /// Held while the blocks given out begin anew, and how often some did.
    blocks: Mutex<Vec<(u64, u64)>>,
    anew: AtomicU32,
    /// The words kept that go to the card before the next command (`lay`), by page: laid while the
    /// page's lock is held, so that the newest of a word stands there. Two of one word in one copy
    /// would reach the card in any order.
    ready: Mutex<std::collections::BTreeMap<u64, Box<Laid>>>,
    any: AtomicBool,
    /// The last moment a command named each window.
    named: Vec<AtomicU32>,
    /// The landings done when each window was last looked at.
    seqs: Vec<AtomicU64>,
    /// Ahead: rounds, their nanoseconds, questions to the system, windows, pages found written, the
    /// GPU's compared, those with no word of the CPU's.
    pub ahead: [AtomicU64; 7],
}

pub struct Pages {
    s: Arc<State>,
    /// Ranges of many windows (the first, the end), and the last moment none of them was due at.
    seen: crate::gpu::fx::Map<(u32, u32), u32>,
    sub: u32,
    frame: u32,
    /// The ranges `wrote` marked in this frame, and what `State::anew` was then.
    marked: HashMap<(u64, u64), u32>,
    list: Vec<(u64, u64)>,
    pub stats: Stats,
    /// With `readcheck` on: each of the GPU's pages' last take.
    pub trail: Option<HashMap<u64, Took>>,
}

/// A take of a page of the GPU's, for the log: the frame and submission, whether the current renderer
/// was through what the GPU wrote there, and the runs and bytes that went.
pub struct Took(u32, u32, bool, u64, u64);

fn bit(v: &[AtomicU64], p: u64) -> bool {
    v[(p / 64) as usize].load(Ordering::SeqCst) >> (p % 64) & 1 != 0
}

/// Each word of bits [p0, p1) with its mask.
fn words(p0: u64, p1: u64, mut f: impl FnMut(usize, u64)) {
    let mut p = p0;
    while p < p1 {
        let (w, o) = ((p / 64) as usize, p % 64);
        let n = (64 - o).min(p1 - p);
        f(w, if n == 64 { u64::MAX } else { ((1u64 << n) - 1) << o });
        p += n;
    }
}

/// Each run in [p0, p1) of pages whose bit `v(word)` has set.
fn runs(v: impl Fn(usize) -> u64, p0: u64, p1: u64, mut f: impl FnMut(u64, u64)) {
    let mut start: Option<u64> = None;
    words(p0, p1, |w, m| {
        let base = 64 * w as u64;
        let ones = v(w) & m;
        let (lo, hi) = (base + m.trailing_zeros() as u64, base + 64 - m.leading_zeros() as u64);
        if ones == 0 {
            if let Some(s) = start.take() {
                f(s, lo);
            }
            return;
        }
        if ones == m {
            start = start.or(Some(lo));
            return;
        }
        let mut at = lo;
        while at < hi {
            let rest = ones >> (at - base);
            match start {
                Some(s) => {
                    at = (at + (!rest).trailing_zeros() as u64).min(hi);
                    if at < hi {
                        f(s, at);
                        start = None;
                    }
                }
                None if rest == 0 => break,
                None => {
                    at += rest.trailing_zeros() as u64;
                    start = Some(at);
                }
            }
        }
    });
    if let Some(s) = start {
        f(s, p1);
    }
}

/// Whether one of pages [p0, p1) is the builder's GPU's.
fn any_own(own: &[AtomicU64], p0: u64, p1: u64) -> bool {
    let mut any = false;
    words(p0, p1, |w, m| any |= own[w].load(Ordering::Relaxed) & m != 0);
    any
}

impl State {
    fn of(pages: usize) -> State {
        let w = pages.div_ceil(64);
        let bits = |n: usize, v: u64| (0..n).map(|_| AtomicU64::new(v)).collect::<Vec<_>>();
        let zeros = |n: usize| (0..n).map(|_| AtomicU32::new(0)).collect::<Vec<_>>();
        let windows = pages.div_ceil(WINDOW);
        State {
            need: bits(w, u64::MAX),
            need1: bits(w.div_ceil(64), u64::MAX),
            own: Arc::new(bits(w, 0)),
            looked: zeros(windows),
            gpu: zeros(pages.div_ceil(PIECE)),
            last: zeros(pages),
            untold: bits(w, 0),
            wrote: Arc::new(bits(w, u64::MAX)),
            bare: bits(w, 0),
            chunks: (0..windows.div_ceil(CHUNK)).map(|_| Mutex::new(Vec::new())).collect(),
            blocks: Mutex::new(Vec::new()),
            anew: AtomicU32::new(0),
            ready: Default::default(),
            any: AtomicBool::new(false),
            named: zeros(windows),
            seqs: bits(windows, 0),
            ahead: Default::default(),
        }
    }

    fn pages(&self) -> u64 {
        self.need.len() as u64 * 64
    }

    /// Pages [p0, p1) needed.
    fn need_all(&self, p0: u64, p1: u64) {
        words(p0, p1, |w, m| self.need_word(w, m));
    }

    fn need_word(&self, w: usize, m: u64) {
        self.need[w].fetch_or(m, Ordering::SeqCst);
        self.need1[w / 64].fetch_or(1 << (w % 64), Ordering::SeqCst);
    }

    /// Whether one of pages [p0, p1) is needed.
    fn any_needed(&self, p0: u64, p1: u64) -> bool {
        let (w0, w1) = (p0 / 64, p1.div_ceil(64));
        let mut any = false;
        words(w0, w1, |i, m| {
            let mut l = self.need1[i].load(Ordering::Acquire) & m;
            while l != 0 && !any {
                let w = 64 * i as u64 + l.trailing_zeros() as u64;
                l &= l - 1;
                let mut v = self.need[w as usize].load(Ordering::Acquire);
                if v == 0 {
                    // (And read once more: the thread ahead sets the page's bit, then this one.)
                    self.need1[i].fetch_and(!(1 << (w % 64)), Ordering::SeqCst);
                    v = self.need[w as usize].load(Ordering::SeqCst);
                    if v == 0 {
                        continue;
                    }
                    self.need1[i].fetch_or(1 << (w % 64), Ordering::SeqCst);
                }
                let lo = if 64 * w < p0 { u64::MAX << (p0 - 64 * w) } else { u64::MAX };
                let hi = if 64 * (w + 1) > p1 { u64::MAX >> (64 * (w + 1) - p1) } else { u64::MAX };
                any = v & lo & hi != 0;
            }
        });
        any
    }

    fn is_own(&self, p: u64) -> bool {
        bit(&self.own, p)
    }

    /// Whether the builder's GPU wrote in a 64 KiB piece of guest [a, a + n) in frame `frame` (so many
    /// ended before it) or a later one seen to ahead, or in an earlier one and `kept` says the piece (its
    /// address and bytes) holds its words still.
    pub fn gpu_wrote(&self, a: u64, n: u64, frame: u32, kept: impl Fn(u64, u64) -> bool) -> bool {
        let Some((a, b)) = self.clip(a, n) else { return false };
        let size = PIECE as u64 * PAGE;
        (a / size..=(b - 1) / size).any(|g| match self.gpu[g as usize].load(Ordering::Relaxed) {
            0 => false,
            f if f > frame => true,
            _ => kept(SPAN_BASE + g * size, size),
        })
    }

    /// The bytes of the span guest [a, a + n) has, from its start.
    fn clip(&self, a: u64, n: u64) -> Option<(u64, u64)> {
        let end = SPAN_BASE + self.pages() * PAGE;
        let (a, b) = (a.max(SPAN_BASE), a.saturating_add(n).min(end));
        (n > 0 && b > a).then_some((a - SPAN_BASE, b - SPAN_BASE))
    }

    /// Words of page `p` from its word `k` on laid ready for the card.
    fn lay(&self, p: u64, k: usize, w: &[u32]) {
        let mut g = self.ready.lock();
        let l = g.entry(p).or_insert_with(|| {
            let mut l = Laid::room();
            l.set = [0; 16];
            l
        });
        l.words[k..k + w.len()].copy_from_slice(w);
        words(k as u64, (k + w.len()) as u64, |i, m| l.set[i] |= m);
        self.any.store(true, Ordering::SeqCst);
    }

    /// Whole pages laid ready for the card.
    fn lay_whole(&self, pages: Vec<(u64, Box<Laid>)>) {
        if pages.is_empty() {
            return;
        }
        let mut old = Vec::new();
        {
            let mut g = self.ready.lock();
            old.extend(pages.into_iter().filter_map(|(p, l)| g.insert(p, l)));
            self.any.store(true, Ordering::SeqCst);
        }
        LAID.lock().append(&mut old);
    }

    /// The blocks the engine gave out so far begin anew; what one thread has begun the other waits for.
    fn begin_anew(&self, mem: &mut impl Memory, stats: &mut Stats) {
        let mut list = self.blocks.lock();
        mem.given(&mut list);
        let mut any = false;
        for (a, n) in list.drain(..) {
            any |= self.begins(mem, a, n, stats);
        }
        if any {
            self.anew.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// The engine gave out guest [a, a + n): the pages in it the CPU's again, as if no GPU had
    /// written there, and of one it has a part of, that part's words. All of it goes to the card at
    /// its next use.
    fn begins(&self, mem: &mut impl Memory, a: u64, n: u64, stats: &mut Stats) -> bool {
        let Some((a, b)) = self.clip(a, n) else { return false };
        if !any_own(&self.own, a / PAGE, b.div_ceil(PAGE)) {
            return false;
        }
        stats.blocks += 1;
        let (p0, p1) = (a.div_ceil(PAGE), b / PAGE);
        // (Chunk by chunk, none looked at meanwhile: words found in a page of it would go to the card
        // after the block's own.)
        let size = (CHUNK * WINDOW) as u64;
        let mut p = p0;
        while p < p1 {
            let e = ((p / size + 1) * size).min(p1);
            let _g = self.chunks[(p / size) as usize].lock();
            runs(|w| self.own[w].load(Ordering::SeqCst), p, e, |x, y| {
                stats.afresh += y - x;
                mem.drop_kept(x, y);
                mem.no_more_back(x, y);
                self.ready.lock().retain(|&p, _| p < x || p >= y);
                words(x, y, |w, m| {
                    self.untold[w].fetch_and(!m, Ordering::SeqCst);
                    self.need_word(w, m);
                });
                self.last[x as usize..y as usize].iter().for_each(|l| l.store(0, Ordering::Relaxed));
            });
            words(p, e, |w, m| {
                self.own[w].fetch_and(!m, Ordering::SeqCst);
                self.bare[w].fetch_and(!m, Ordering::SeqCst);
            });
            p = e;
        }
        let size = PIECE as u64;
        if p1 / size > p0.div_ceil(size) {
            self.gpu[p0.div_ceil(size) as usize..(p1 / size) as usize].iter().for_each(|g| g.store(0, Ordering::Relaxed));
        }
        // (The pages at its ends, the whole ones done.)
        let (first, last) = (a / PAGE, (b - 1) / PAGE);
        for p in [first, last] {
            let (k0, k1) = (a.max(p * PAGE) - p * PAGE, b.min((p + 1) * PAGE) - p * PAGE);
            if k1 - k0 < PAGE && self.is_own(p) {
                let _g = self.chunks[p as usize / WINDOW / CHUNK].lock();
                mem.afresh(p, (k0 / 4) as usize, k1.div_ceil(4) as usize);
                if !bit(&self.need, p) {
                    self.untold[(p / 64) as usize].fetch_or(1 << (p % 64), Ordering::SeqCst);
                    self.need_all(p, p + 1);
                }
            }
            if first == last {
                break;
            }
        }
        true
    }

    /// The windows of [w0, w1) that are `due`, looked at at moment `now`: the pages the CPU wrote since
    /// the last look needed again. `ahead`: of the GPU's pages the CPU's words found at once and laid
    /// ready.
    fn look(&self, mem: &mut impl Memory, (w0, w1): (usize, usize), due: &dyn Fn(usize) -> bool, now: u32, ahead: bool, stats: &mut Stats) {
        let mut c = w0;
        while c < w1 {
            let e = ((c / CHUNK + 1) * CHUNK).min(w1);
            let mut found = self.chunks[c / CHUNK].lock();
            let mut k = c;
            while k < e {
                if !due(k) {
                    k += 1;
                    continue;
                }
                let (s, mut end) = (k, k + 1);
                while let Some(x) = (end..e.min(end + GAP + 1)).find(|&x| due(x)) {
                    end = x + 1;
                }
                k = end;
                let (p0, p1) = ((s * WINDOW) as u64, ((end * WINDOW) as u64).min(self.pages()));
                found.clear();
                stats.looks += 1;
                stats.windows += (end - s) as u64;
                let seq = mem.landings();
                if mem.written(p0, p1, &mut found) {
                    if ahead {
                        found.sort_unstable();
                        found.dedup();
                    }
                    for &p in found.iter().filter(|&&p| p >= p0 && p < p1) {
                        stats.written += 1;
                        let (w, m) = ((p / 64) as usize, 1u64 << (p % 64));
                        self.wrote[w].fetch_or(m, Ordering::SeqCst);
                        // (A word it writes there as it stood in guest memory does not show, and the card has
                        // another: said where it cannot be a result that landed.)
                        if self.bare[w].load(Ordering::SeqCst) & m != 0 && !mem.landed_after(p, self.seqs[p as usize / WINDOW].load(Ordering::SeqCst)) {
                            stats.strays += 1;
                            stray(p);
                        }
                        if self.untold[w].load(Ordering::Relaxed) & m != 0 {
                            self.untold[w].fetch_and(!m, Ordering::SeqCst);
                        }
                        // (Needed already: the builder compares it when a command names it.)
                        if ahead && self.is_own(p) && !bit(&self.need, p) {
                            stats.own += 1;
                            let settled = self.last[p as usize].load(Ordering::Relaxed) <= mem.committed();
                            let (bytes, mut n) = (&mut stats.bytes, 0);
                            if mem.changed(p, true, settled, seq, &mut |k, w| {
                                n += 1;
                                *bytes += 4 * w.len() as u64;
                                self.lay(p, k, w);
                            }) {
                                stats.own_runs += n;
                                stats.own_same += (n == 0) as u64;
                                continue;
                            }
                        }
                        self.need_word(w, m);
                    }
                } else {
                    stats.untold += (end - s) as u64;
                    words(p0, p1, |w, m| {
                        self.untold[w].fetch_and(!m, Ordering::SeqCst);
                    });
                    self.need_all(p0, p1);
                }
                // (Said last: whoever reads it finds the pages needed and the words laid. A window no
                // command has named is said of by the first that does.)
                for w in s..end {
                    self.seqs[w].store(seq, Ordering::SeqCst);
                    if !ahead || self.looked[w].load(Ordering::SeqCst) != 0 {
                        self.looked[w].fetch_max(now, Ordering::SeqCst);
                    }
                }
            }
            drop(found);
            c = e;
        }
    }

    /// The thread that looks ahead at what was asked for (`ask`: a moment, guest memory from and to), the
    /// moments so far `now`: each window not looked at since its moment.
    fn asked(&self, mem: &mut impl Memory, list: &[(u32, u64, u64)], now: u32) {
        let t = std::time::Instant::now();
        let mut stats = Stats::default();
        self.begin_anew(mem, &mut stats);
        for &(m, a, b) in list {
            let Some((x, y)) = self.clip(a, b.saturating_sub(a)) else { continue };
            let (mut w, w1) = ((x / PAGE) as usize / WINDOW, ((y - 1) / PAGE) as usize / WINDOW + 1);
            let due = |w: usize| self.looked[w].load(Ordering::SeqCst) < m;
            while w < w1 {
                if !due(w) {
                    w += 1;
                    continue;
                }
                let k = w;
                while w < w1 && due(w) {
                    // (Named: a look ahead says nothing of a window no command has.)
                    if self.looked[w].load(Ordering::Relaxed) == 0 {
                        let _ = self.looked[w].compare_exchange(0, 1, Ordering::SeqCst, Ordering::SeqCst);
                    }
                    w += 1;
                }
                self.look(mem, (k, w), &due, now, true, &mut stats);
            }
        }
        self.count(t, &stats);
    }

    fn count(&self, t: std::time::Instant, stats: &Stats) {
        for (x, y) in self.ahead.iter().zip([1, t.elapsed().as_nanos() as u64, stats.looks, stats.windows, stats.written, stats.own, stats.own_same]) {
            x.fetch_add(y, Ordering::Relaxed);
        }
    }

    /// One round of the thread that looks ahead, for all the engine has handed over by moment `now`
    /// (read before this): what it gave out begins anew, then every window the last frames' commands
    /// named is looked at. False where it stopped for what was asked for meanwhile.
    fn round(&self, mem: &mut impl Memory, now: u32) -> bool {
        let t = std::time::Instant::now();
        let mut stats = Stats::default();
        self.begin_anew(mem, &mut stats);
        let due = |w: usize| {
            let named = self.named[w].load(Ordering::Relaxed);
            named != 0 && named.saturating_add(NAMED) >= now && self.looked[w].load(Ordering::SeqCst) < now
        };
        let mut whole = true;
        for w in (0..self.looked.len()).step_by(CHUNK) {
            let e = (w + CHUNK).min(self.looked.len());
            if (w..e).any(due) {
                self.look(mem, (w, e), &due, now, true, &mut stats);
            }
            if ASKS.load(Ordering::Relaxed) {
                whole = false;
                break;
            }
        }
        self.count(t, &stats);
        whole
    }
}

impl Pages {
    pub fn new() -> Pages {
        let p = Pages::of(((SPAN_END - SPAN_BASE) / PAGE) as usize);
        let _ = OWN.set(p.s.own.clone());
        let _ = WROTE.set(p.s.wrote.clone());
        p
    }

    fn of(pages: usize) -> Pages {
        Pages { s: Arc::new(State::of(pages)), seen: Default::default(), sub: 1, frame: 0, marked: HashMap::new(), list: Vec::new(), stats: Stats::default(), trail: None }
    }

    /// For the thread that looks ahead (`look_ahead`), and its counts.
    pub fn state(&self) -> Arc<State> {
        self.s.clone()
    }

    /// A submission begins (or the CPU went on within one, a wait on it met): each window is looked
    /// at again at its next use, and what the engine gave out since begins anew. (Its commands were
    /// recorded after that: a block it gives out while the builder is at a submission is no business
    /// of that one's.)
    pub fn submission(&mut self, mem: &mut impl Memory) {
        self.moment(mem, self.sub.wrapping_add(1).max(1));
    }

    /// What is read from here on was written before moment `n`: a window looked at since is not
    /// looked at again for it. (Alone the engine is submissions ahead of the builder: one look serves
    /// all it has handed over. Looked at again for each, 40 a frame, the looks were 59 of the walk's
    /// 125 ms, run 20261219-020537.)
    pub fn moment(&mut self, mem: &mut impl Memory, n: u32) {
        self.sub = n;
        self.s.begin_anew(mem, &mut self.stats);
    }

    /// The words laid ready so far into `out`, for the card before the next command and after `out`'s
    /// runs.
    pub fn found(&mut self, out: &mut Copies) {
        if !self.s.any.load(Ordering::SeqCst) {
            return;
        }
        let pages = {
            let mut g = self.s.ready.lock();
            self.s.any.store(false, Ordering::SeqCst);
            std::mem::take(&mut *g)
        };
        for (p, l) in pages {
            let i = out.laid.len() as u32;
            runs(|w| l.set[w], 0, 1024, |x, y| out.kept.push((SPAN_BASE + p * PAGE + 4 * x, i, x as u32, (y - x) as u32)));
            out.laid.push(l);
        }
    }

    /// The frame's commands are done.
    pub fn end_frame(&mut self) {
        self.marked.clear();
        self.frame += 1;
    }

    /// Nothing on the card counts any more (the builder missed frames): all taken again.
    pub fn forget(&mut self) {
        let s = &self.s;
        s.need.iter().chain(&s.need1).for_each(|w| w.store(u64::MAX, Ordering::SeqCst));
        s.own.iter().chain(&s.untold).for_each(|w| w.store(0, Ordering::SeqCst));
        s.gpu.iter().chain(&s.last).for_each(|w| w.store(0, Ordering::SeqCst));
        self.seen.clear();
    }

    fn clip(&self, a: u64, n: u64) -> Option<(u64, u64)> {
        self.s.clip(a, n)
    }

    /// A command reads (or writes a part of) guest [a, a + n): what the card lacks of it, to copy
    /// there now, into `out`.
    pub fn want(&mut self, mem: &mut impl Memory, a: u64, n: u64, out: &mut Copies) {
        let Some((a, b)) = self.clip(a, n) else { return };
        let (p0, p1) = (a / PAGE, b.div_ceil(PAGE));
        self.looks(mem, p0, p1);
        // (Nothing needed, the common answer.)
        if self.s.any_needed(p0, p1) {
            self.take(mem, p0, p1, out);
        }
    }

    /// A command reads and writes guest [a, a + n): `want` and `wrote` in one, whose answer it gives. The
    /// pages that become the GPU's go to the card once, as their words are kept; of those that are, the
    /// CPU's words are told by when the GPU wrote there before.
    pub fn want_to_write(&mut self, mem: &mut impl Memory, by: u64, a: u64, n: u64, out: &mut Copies) -> bool {
        let mut first = false;
        self.want_to_write_all(mem, &[(by, a, n)], out, &mut |_| first = true);
        first
    }

    /// `want_to_write` of each of `list` (the program that writes or 0, address, bytes), the pages that become the GPU's taken over
    /// together (`Memory::keep_many`): `first` is told the number in the list of each range that is the
    /// frame's first there. (One after the other they were 3 to 5 ms of a courtyard frame in three sections
    /// the builder stood waiting for, 720 pages, run 20261219-234213.)
    pub fn want_to_write_all(&mut self, mem: &mut impl Memory, list: &[(u64, u64, u64)], out: &mut Copies, first: &mut dyn FnMut(usize)) {
        let (mut runs_over, mut bare): (Vec<(u64, u64)>, Vec<(u64, u64)>) = Default::default();
        let mut then: Vec<(u64, u64, bool)> = Vec::with_capacity(list.len());
        for (i, &(by, a, n)) in list.iter().enumerate() {
            let Some((x, y)) = self.clip(a, n) else { continue };
            let (p0, p1) = (x / PAGE, y.div_ceil(PAGE));
            self.looks(mem, p0, p1);
            let new = self.marks(a, n, p0, p1);
            if new {
                mem.goes_back(by, a, n);
                let whole = if mem.one_use(a) { (x.div_ceil(PAGE), y / PAGE) } else { (0, 0) };
                self.take_over(p0, p1, whole, &mut runs_over, &mut bare);
                first(i);
            }
            then.push((p0, p1, new));
        }
        if !runs_over.is_empty() || !bare.is_empty() {
            let sum = |v: &[(u64, u64)]| v.iter().map(|r| r.1 - r.0).sum::<u64>();
            let mut laid = mem.keep_many(&runs_over, &bare);
            // (Those of them written meanwhile go after all, as they stand then.)
            let late = self.written_since(mem, &bare);
            if !late.is_empty() {
                laid.append(&mut mem.keep_many(&late, &[]));
                runs_over.extend_from_slice(&late);
            }
            let pages = sum(&runs_over);
            let kept = laid.len() as u64;
            self.stats.kept += kept + sum(&bare) - sum(&late);
            self.stats.bare += sum(&bare) - sum(&late);
            self.stats.bytes += kept * PAGE;
            // (Again where nothing was mapped.)
            if kept < pages {
                let have: HashSet<u64> = laid.iter().map(|l| l.0).collect();
                for p in runs_over.iter().flat_map(|r| r.0..r.1).filter(|p| !have.contains(p)) {
                    self.s.need_all(p, p + 1);
                }
            }
            self.s.lay_whole(laid);
        }
        for (p0, p1, new) in then {
            if self.s.any_needed(p0, p1) {
                self.take(mem, p0, p1, out);
            }
            if new {
                self.written(p0, p1);
            }
        }
    }

    /// The windows of pages [p0, p1) not looked at for this moment yet looked at.
    fn looks(&mut self, mem: &mut impl Memory, p0: u64, p1: u64) {
        let (mut w, w1) = (p0 as usize / WINDOW, (p1 as usize - 1) / WINDOW + 1);
        let key = (w as u32, w1 as u32);
        let many = w1 - w >= 8;
        if !many || self.seen.get(&key).is_none_or(|&m| m < self.sub) {
            let (s, sub) = (&self.s, self.sub);
            let due = |w: usize| s.looked[w].load(Ordering::Acquire) < sub;
            while w < w1 {
                if s.named[w].load(Ordering::Relaxed) != sub {
                    s.named[w].store(sub, Ordering::Relaxed);
                }
                if !due(w) {
                    w += 1;
                    continue;
                }
                // (The moments before the look, not after it.)
                let now = mem.moment().unwrap_or(sub).max(sub);
                let k = w;
                while w < w1 && due(w) {
                    s.named[w].store(sub, Ordering::Relaxed);
                    w += 1;
                }
                let _p = super::frame::Prof::new(16);
                s.look(mem, (k, w), &due, now, false, &mut self.stats);
            }
            if many {
                if self.seen.len() > 4096 {
                    self.seen.clear();
                }
                self.seen.insert(key, sub);
            }
        }
    }

    /// The needed pages of [p0, p1), no longer needed, into `out`; of the GPU's own the CPU's words laid
    /// ready.
    fn take(&mut self, mem: &mut impl Memory, p0: u64, p1: u64, out: &mut Copies) {
        let mut list = std::mem::take(&mut self.list);
        list.clear();
        let st = self.s.clone();
        runs(|w| st.need[w].load(Ordering::SeqCst), p0, p1, |x, y| list.push((x, y)));
        for &(x, y) in &list {
            let mut q = x;
            while q < y {
                let (e, readable) = mem.run(SPAN_BASE + q * PAGE);
                let e = (e.max(SPAN_BASE) - SPAN_BASE).div_ceil(PAGE).clamp(q + 1, y);
                // (Nothing mapped there: needed still, for when something is.)
                if !readable {
                    q = e;
                    continue;
                }
                // (Before what stands there is read: the thread ahead leaves a needed page to this.)
                words(q, e, |w, m| {
                    st.need[w].fetch_and(!m, Ordering::SeqCst);
                });
                for p in q..e {
                    let at = SPAN_BASE + p * PAGE;
                    self.stats.through += mem.held(p) as u64;
                    if !st.is_own(p) {
                        self.stats.bytes += PAGE;
                        out.run(at, PAGE);
                        continue;
                    }
                    self.stats.own += 1;
                    let mut n = 0;
                    let mut bytes = 0;
                    let settled = st.last[p as usize].load(Ordering::Relaxed) <= mem.committed();
                    self.stats.unsettled += !settled as u64;
                    let told = st.untold[(p / 64) as usize].fetch_and(!(1 << (p % 64)), Ordering::SeqCst) >> (p % 64) & 1 == 0;
                    let seq = st.seqs[p as usize / WINDOW].load(Ordering::SeqCst);
                    let known = mem.changed(p, told, settled, seq, &mut |k, w| {
                        n += 1;
                        bytes += 4 * w.len() as u64;
                        st.lay(p, k, w);
                    });
                    if !known {
                        // (Written by the GPU while nothing was mapped there for the CPU.)
                        mem.keep(p, p + 1, &mut |_, w| st.lay(p, 0, w));
                        (n, bytes) = (1, PAGE);
                    }
                    if let Some(t) = &mut self.trail {
                        t.insert(p, Took(self.frame, self.sub, settled, n, bytes));
                    }
                    self.stats.own_runs += n;
                    self.stats.own_same += (n == 0) as u64;
                    self.stats.bytes += bytes;
                }
                q = e;
            }
        }
        self.list = list;
    }

    /// A command of the builder's writes (or may write) guest [a, a + n) on the card. The pages that
    /// become the GPU's with it go to the card as their words are kept now, before the command: laid
    /// ready (`found`). Of those that are the GPU's already `want` gives what the card lacks.
    /// Whether it is the range's first write of the frame, or since memory was given out again.
    pub fn wrote(&mut self, mem: &mut impl Memory, a: u64, n: u64) -> bool {
        let Some((x, y)) = self.clip(a, n) else { return false };
        let (p0, p1) = (x / PAGE, y.div_ceil(PAGE));
        if !self.marks(a, n, p0, p1) {
            return false;
        }
        let mut over = Vec::new();
        self.take_over(p0, p1, (0, 0), &mut over, &mut Vec::new());
        let laid = mem.keep_many(&over, &[]);
        let have: HashSet<u64> = laid.iter().map(|l| l.0).collect();
        for p in over.iter().flat_map(|r| r.0..r.1).filter(|p| !have.contains(p)) {
            self.s.need_all(p, p + 1);
        }
        self.s.lay_whole(laid);
        self.written(p0, p1);
        true
    }

    /// Range [a, a + n), pages [p0, p1), marked in this frame: whether it was not yet, or some of it was
    /// given out again since.
    fn marks(&mut self, a: u64, n: u64, p0: u64, p1: u64) -> bool {
        let anew = self.s.anew.load(Ordering::SeqCst);
        let was = self.marked.insert((a, n), anew);
        if was == Some(anew) {
            return false;
        }
        let mut all = was.is_some();
        if all {
            words(p0, p1, |w, m| all &= self.s.own[w].load(Ordering::SeqCst) & m == m);
        }
        !all
    }

    /// Those of pages [p0, p1) that are not the GPU's yet become so, into `over`: their words are to be kept
    /// as they stand, and to go to the card. (The thread that looks ahead may find one written before that:
    /// not kept yet, it is needed again, and compared then.) Of those in `whole` the ones nobody has written
    /// since they were given out into `bare` instead: kept, and nothing of them for the card. (The particles'
    /// new state, ~700 pages a courtyard frame: kept, gathered and copied to the card they were 4 ms of three
    /// sections the next lists wait for, run 20261220-003033.)
    fn take_over(&mut self, p0: u64, p1: u64, whole: (u64, u64), over: &mut Vec<(u64, u64)>, bare: &mut Vec<(u64, u64)>) {
        let s = &self.s;
        let off = bare_off();
        runs(|w| !s.own[w].load(Ordering::SeqCst), p0, p1, |x, y| {
            // (No longer needed before they are read, as in `take`.)
            words(x, y, |w, m| {
                s.need[w].fetch_and(!m, Ordering::SeqCst);
            });
            let (l, h) = (whole.0.clamp(x, y), whole.1.clamp(x, y));
            if off || l >= h {
                over.push((x, y));
                return;
            }
            // (Marked first, then whether they are: who finds one written meanwhile sees the mark.)
            words(l, h, |w, m| {
                s.bare[w].fetch_or(m, Ordering::SeqCst);
            });
            let first = l as usize / 64;
            let wrote: Vec<u64> = (first..=(h as usize - 1) / 64).map(|w| s.wrote[w].load(Ordering::SeqCst)).collect();
            words(l, h, |w, m| {
                s.bare[w].fetch_and(!(m & wrote[w - first]), Ordering::SeqCst);
            });
            if x < l {
                over.push((x, l));
            }
            runs(|w| wrote[w - first], l, h, |a, b| over.push((a, b)));
            runs(|w| !wrote[w - first], l, h, |a, b| bare.push((a, b)));
            if h < y {
                over.push((h, y));
            }
        });
        words(p0, p1, |w, m| {
            s.own[w].fetch_or(m, Ordering::SeqCst);
        });
    }

    /// Of pages just taken over `bare` those the CPU wrote in since they were last looked at, no longer so: a
    /// word it wrote between that look and the moment the page's words were kept stands among them, and no
    /// look would ever show it (the model test found it, 2026-12-19).
    fn written_since(&self, mem: &mut impl Memory, bare: &[(u64, u64)]) -> Vec<(u64, u64)> {
        let s = &self.s;
        let mut late = Vec::new();
        let size = (CHUNK * WINDOW) as u64;
        for &(p0, p1) in bare {
            let mut p = p0;
            while p < p1 {
                let e = ((p / size + 1) * size).min(p1);
                // (A look under way there is over first, with all it found marked.)
                let mut found = s.chunks[(p / size) as usize].lock();
                found.clear();
                if mem.written(p, e, &mut found) {
                    for &q in found.iter().filter(|&&q| q >= p && q < e) {
                        s.wrote[(q / 64) as usize].fetch_or(1 << (q % 64), Ordering::SeqCst);
                    }
                } else {
                    words(p, e, |w, m| _ = s.wrote[w].fetch_or(m, Ordering::SeqCst));
                }
                runs(|w| s.wrote[w].load(Ordering::SeqCst), p, e, |a, b| late.push((a, b)));
                p = e;
            }
        }
        for &(a, b) in &late {
            words(a, b, |w, m| _ = s.bare[w].fetch_and(!m, Ordering::SeqCst));
        }
        late
    }

    /// The GPU writes in pages [p0, p1) in this frame.
    fn written(&self, p0: u64, p1: u64) {
        let s = &self.s;
        for g in &s.gpu[p0 as usize / PIECE..=(p1 as usize - 1) / PIECE] {
            g.store(self.frame + 1, Ordering::Relaxed);
        }
        for x in &s.last[p0 as usize..(p1 as usize)] {
            x.store(self.frame + 1, Ordering::Relaxed);
        }
    }

    /// The frames ended so far.
    pub fn frame(&self) -> u32 {
        self.frame
    }

    /// `State::gpu_wrote` as of this frame.
    pub fn gpu_wrote(&self, a: u64, n: u64, kept: impl Fn(u64, u64) -> bool) -> bool {
        self.s.gpu_wrote(a, n, self.frame, kept)
    }

    /// What is known of the page at address `a`, for the log.
    pub fn said(&self, a: u64) -> String {
        let Some((x, _)) = self.clip(a, 1) else { return "outside the span".into() };
        let p = x / PAGE;
        let g = self.s.gpu[p as usize / PIECE].load(Ordering::Relaxed);
        format!(
            "{}{}, the builder's GPU {} in its 64 KiB",
            if bit(&self.s.need, p) { "its page needed from the CPU" } else { "its page on the card" },
            if self.s.is_own(p) { " and written by the builder's GPU" } else { "" },
            if g == 0 {
                "never wrote".to_string()
            } else if g == self.frame + 1 {
                "wrote this frame".to_string()
            } else {
                format!("last wrote {} frames ago", self.frame + 1 - g)
            }
        )
    }

    /// Whether the builder's GPU wrote in a page of guest [a, a + n).
    pub fn shared(&self, a: u64, n: u64) -> bool {
        let Some((a, b)) = self.clip(a, n) else { return false };
        any_own(&self.s.own, a / PAGE, b.div_ceil(PAGE))
    }

    /// Whether a command of this frame's wrote (or may have written) guest word `a`.
    pub fn written_now(&self, a: u64) -> bool {
        self.marked.keys().any(|&(x, n)| a >= x && a < x + n)
    }

    /// What is known of the word at guest address `a` in a page of the GPU's, for the log.
    pub fn word(&self, a: u64) -> String {
        let Some((x, _)) = self.clip(a, 4) else { return "outside the span".into() };
        let p = x / PAGE;
        let kept = match shard(a / PAGE).lock().get(&(a / PAGE)) {
            Some(k) => {
                let i = (a % PAGE / 4) as usize;
                format!("kept as {:x}, {}", k.words[i], if k.gpu[i / 64] >> (i % 64) & 1 != 0 { "a result of the current renderer's" } else { "the CPU's" })
            }
            None => "not kept".into(),
        };
        let took = match self.trail.as_ref().and_then(|t| t.get(&p)) {
            Some(t) => format!("its page last taken {} frames and {} submissions ago, {}, {} runs of {} bytes", self.frame - t.0, self.sub - t.1, if t.2 { "settled" } else { "not settled" }, t.3, t.4),
            None => "its page not taken since the check began".into(),
        };
        let g = self.s.last[p as usize].load(Ordering::Relaxed);
        format!("{kept}; {took}; {}; the builder's GPU wrote in the page {}", if bit(&self.s.need, p) { "needed" } else { "not needed" }, if g == 0 { "never".into() } else { format!("{} frames ago", self.frame + 1 - g) })
    }

    /// The pages the card should hold as the CPU has them, of the windows looked at in this frame's
    /// submissions from `since` on, as runs of guest bytes: looked at once more first, so that what
    /// the CPU wrote meanwhile is not among them (`Builder::stale_check`).
    pub fn settled(&mut self, mem: &mut impl Memory, since: u32) -> Vec<(u64, u64)> {
        let at = |w: usize| self.s.looked[w].load(Ordering::Relaxed);
        let seen: Vec<usize> = (0..self.s.looked.len()).filter(|&w| at(w) >= since && at(w) != 0).collect();
        let mut out = Vec::new();
        for w in seen {
            self.s.look(mem, (w, w + 1), &|_| true, self.sub, false, &mut self.stats);
            let (p0, p1) = ((w * WINDOW) as u64, (((w + 1) * WINDOW) as u64).min(self.s.pages()));
            let mut p = p0;
            while p < p1 {
                let (e, readable) = mem.run(SPAN_BASE + p * PAGE);
                let e = (e.max(SPAN_BASE) - SPAN_BASE).div_ceil(PAGE).clamp(p + 1, p1);
                for q in p..e {
                    if readable && !bit(&self.s.need, q) && !self.s.is_own(q) && !mem.held(q) {
                        match out.last_mut() {
                            Some((a, n)) if *a + *n == SPAN_BASE + q * PAGE => *n += PAGE,
                            _ => out.push((SPAN_BASE + q * PAGE, PAGE)),
                        }
                    }
                }
                p = e;
            }
        }
        out
    }

    /// Whether the page at address `a`, one of `settled`'s, is so still (its window looked at again).
    pub fn still(&mut self, mem: &mut impl Memory, a: u64) -> bool {
        let Some((x, _)) = self.clip(a, 1) else { return false };
        let p = x / PAGE;
        let w = p as usize / WINDOW;
        self.s.look(mem, (w, w + 1), &|_| true, self.sub, false, &mut self.stats);
        !bit(&self.s.need, p) && !mem.held(p)
    }

    /// The submission now, for `settled`.
    pub fn at(&self) -> u32 {
        self.sub
    }
}

/// A page the builder's GPU wrote, as guest memory had it at the last look or the host stored it since
/// for the current renderer.
struct Kept {
    words: [u32; 1024],
    /// A bit a word: the current renderer's GPU wrote it since the CPU did.
    gpu: [u64; 16],
    /// A bit a word: given out again since the last look (`Memory::afresh`).
    fresh: [u64; 16],
    /// The host stored results in it since the last look: that landing's number (`LANDINGS`), else 0.
    /// (Numbered before its words were stored, a look between the two took the landing for one it had
    /// seen and the next one its mark for the CPU's: the page went back from then on, 3,074 pages a
    /// frame and 8,904 after 600 frames, run 20261219-060219.)
    landed: u64,
    /// `DS_HALF_ALONE_RETURN=check`: the words as they would be kept had only what `back` lets go back.
    old: Option<Box<[u32; 1024]>>,
}

impl Kept {
    #[cfg(test)]
    fn of(words: &[u32; 1024]) -> Box<Kept> {
        let mut k = Kept::room();
        k.words = *words;
        k
    }

    /// Room for a page's words, nothing known of them.
    fn room() -> Box<Kept> {
        let k = SPARE.lock().pop();
        k.map_or_else(|| Box::new(Kept { words: [0; 1024], gpu: [0; 16], fresh: [0; 16], landed: 0, old: None }), Kept::cleared)
    }

    fn cleared(mut k: Box<Kept>) -> Box<Kept> {
        (k.gpu, k.fresh, k.landed, k.old) = ([0; 16], [0; 16], 0, None);
        k
    }

    /// Its room for another's.
    fn spare(self: Box<Kept>) {
        let mut g = SPARE.lock();
        if g.len() < 4096 {
            g.push(self);
        }
    }

    /// A result stored at word `k` by landing `n`.
    fn land(&mut self, k: usize, x: u32, n: u64) {
        self.words[k] = x;
        self.gpu[k / 64] |= 1 << (k % 64);
        self.landed = n;
    }

    /// A result about to be stored at word `k`, where guest memory has `now`. One that stands there
    /// already though it is not the word kept: the CPU wrote it since the last look, and it is left
    /// for that to find (marked as the GPU's, no look would).
    fn lands(&mut self, k: usize, x: u32, now: u32, n: u64) {
        if x == now && self.words[k] != x {
            self.landed = n;
            return;
        }
        self.land(k, x, n);
    }

    /// Words [k0, k1) given out again: the CPU's, whatever stands there.
    fn afresh(&mut self, k0: usize, k1: usize) {
        words(k0 as u64, k1 as u64, |w, m| {
            self.fresh[w] |= m;
            self.gpu[w] &= !m;
        });
    }

    /// The page looked at, its words `now`, the write watch having `told` of a write there or not. A
    /// word not as kept is the CPU's doing, and so is a write told of where no result landed. The
    /// runs of words that changed go to `f`, and those given out again; when `settled`, every word
    /// the GPU has not written since the CPU did. A landing after number `seq` the next look hears of
    /// too. Whether the CPU wrote there.
    fn look(&mut self, told: bool, settled: bool, seq: u64, now: &[u32; 1024], f: &mut dyn FnMut(usize, &[u32])) -> bool {
        let mut cpu = told && self.landed == 0;
        if self.landed <= seq {
            self.landed = 0;
        }
        let mut new = [0u64; 16];
        // (Nothing changed, the common answer, told in one comparison.)
        let most = if self.words == *now { 0 } else { 1024 };
        for (k, w) in self.words.iter_mut().enumerate().take(most) {
            let x = now[k];
            if *w != x {
                // (The check: without its results here this write would not show.)
                if let Some(o) = &mut self.old {
                    if o[k] == x && self.fresh[k / 64] >> (k % 64) & 1 == 0 {
                        UNSEEN.lock().push((k as u32, x, *w));
                    }
                    o[k] = x;
                }
                *w = x;
                new[k / 64] |= 1 << (k % 64);
                cpu = true;
            }
        }
        let fresh = std::mem::take(&mut self.fresh);
        if !cpu && fresh == [0; 16] {
            return false;
        }
        for (g, n) in self.gpu.iter_mut().zip(new) {
            *g &= !n;
        }
        let gpu = self.gpu;
        runs(|w| fresh[w] | if cpu && settled { !gpu[w] } else { new[w] }, 0, 1024, |s, e| f(s as usize, &self.words[s as usize..e as usize]));
        cpu
    }
}

type Words = std::collections::BTreeMap<u64, Box<Kept>>;

/// Kept pages' room to use again.
static SPARE: Mutex<Vec<Box<Kept>>> = Mutex::new(Vec::new());

/// The pages the builder's GPU wrote (by their number in the whole address space), in parts with a
/// lock each: the thread that stores the results holds a page's while it does.
static KEPT: [Mutex<Words>; 1024] = [const { Mutex::new(Words::new()) }; 1024];

fn shard(p: u64) -> &'static Mutex<Words> {
    &KEPT[p as usize % KEPT.len()]
}

/// The landings of results done so far, a page's each: one is numbered once its words are stored, so
/// that a look taken after that number has its mark.
static LANDINGS: AtomicU64 = AtomicU64::new(0);
/// The last landing in each page of the span, kept words there or not.
static LANDED_AT: OnceLock<Vec<AtomicU64>> = OnceLock::new();

/// A landing in page `p` (absolute) done: its number.
fn landed(p: u64) -> u64 {
    let n = LANDINGS.fetch_add(1, Ordering::SeqCst) + 1;
    if let Some(x) = LANDED_AT.get().and_then(|v| v.get(p.checked_sub(SPAN_BASE / PAGE)? as usize)) {
        x.store(n, Ordering::SeqCst);
    }
    n
}

/// The landings done so far, for `unchanged`.
pub fn landings() -> u64 {
    LANDINGS.load(Ordering::SeqCst)
}

/// Whether guest [a, a + n) reads now as it did after landing `seq`, as far as the card goes: none of its
/// results came there since, and none is missing there.
pub fn unchanged(a: u64, n: u64, seq: u64) -> bool {
    let Some(v) = LANDED_AT.get() else { return !gpus(a, n) };
    let (x, y) = (a.max(SPAN_BASE), a.saturating_add(n).min(SPAN_END));
    y <= x || (v[((x - SPAN_BASE) / PAGE) as usize..(y - SPAN_BASE).div_ceil(PAGE) as usize].iter().all(|l| l.load(Ordering::SeqCst) <= seq) && !behind(a, n))
}

/// The frame builder looks at the write watch (`start`).
static ON: AtomicBool = AtomicBool::new(false);
/// The flips the current renderer committed (`commit`), from the game's first on as the builder's
/// frames.
pub static COMMITTED: AtomicU64 = AtomicU64::new(0);

/// The current renderer is through a frame: its GPU passed it and the host stored its results.
pub fn commit() {
    COMMITTED.fetch_add(1, Ordering::Release);
}

/// Pages kept, and words of them the host stored.
pub static KEPT_PAGES: AtomicU64 = AtomicU64::new(0);
pub static LANDED_WORDS: AtomicU64 = AtomicU64::new(0);

/// The labels the builder's commands wrote (each word's guest address), with how often the current
/// renderer's own write of each has come to guest memory since the builder's first.
static LABELS: Mutex<Option<crate::gpu::fx::Map<u64, u64>>> = Mutex::new(None);

/// The builder's commands write the word at `a` as a label: its arrivals counted from here on (the
/// builder walks a submission before the current renderer has it).
pub fn label(a: u64) {
    LABELS.lock().get_or_insert_with(Default::default).entry(a).or_insert(0);
}

/// How often the current renderer's write of the label at `a` has arrived.
pub fn label_arrived(a: u64) -> u64 {
    LABELS.lock().as_ref().and_then(|m| m.get(&a).copied()).unwrap_or(0)
}

/// The host stored `n` words of the command processor's at guest address `a` (`native_guest_write`).
pub fn label_stored(a: u64, n: usize) {
    if n > 64 || !ON.load(Ordering::Acquire) {
        return;
    }
    if let Some(m) = LABELS.lock().as_mut() {
        for k in 0..n as u64 {
            if let Some(c) = m.get_mut(&(a + 4 * k)) {
                *c += 1;
            }
        }
    }
}

/// The builder starts: from now on the write watch keeps what it has not looked at.
pub fn start() {
    super::ww::half_start();
    let _ = LANDED_AT.set((0..(SPAN_END - SPAN_BASE) / PAGE).map(|_| AtomicU64::new(0)).collect());
    if super::solo::on() && super::solo::returns() != super::solo::Returns::All {
        let _ = BACK.set((0..(SPAN_END - SPAN_BASE) / PAGE / 64).map(|_| AtomicU64::new(0)).collect());
    }
    ON.store(true, Ordering::Release);
}

/// The host stores the current renderer's results in a page of guest memory while this lives, each told
/// to `note`; nobody compares the page's words meanwhile.
pub struct Landing(Option<MutexGuard<'static, Words>>, u64);

/// For the page at guest address `a`.
pub fn landing(a: u64) -> Landing {
    Landing(ON.load(Ordering::Acquire).then(|| shard(a / PAGE).lock()), a / PAGE)
}

impl Drop for Landing {
    /// Its words stored: the landing numbered.
    fn drop(&mut self) {
        let Some(m) = self.0.as_mut() else { return };
        let n = landed(self.1);
        if let Some(w) = m.get_mut(&self.1).filter(|w| w.landed == u64::MAX) {
            w.landed = n;
        }
    }
}

impl Landing {
    /// These words are about to be stored at guest address `a`, in the landing's page, memory that may
    /// be read and written.
    pub fn note(&mut self, a: u64, words: impl Iterator<Item = u32>) {
        if let Some(m) = self.0.as_mut() {
            // SAFETY: readable memory (the caller's, checked before it stores there).
            note(m, a, u64::MAX, words, |a| Some(unsafe { std::ptr::read_volatile(a as *const u32) }));
        }
    }
}

/// Results `data` stored at guest address `a`, memory that may be read and written, page by page.
pub fn store(a: u64, data: &[u32]) {
    let mut k = 0;
    while k < data.len() {
        let at = a + 4 * k as u64;
        let n = ((PAGE - (at & !3) % PAGE) / 4).min((data.len() - k) as u64) as usize;
        let mut land = landing(at);
        land.note(at, data[k..k + n].iter().copied());
        for (j, &v) in data[k..k + n].iter().enumerate() {
            // SAFETY: the caller's.
            unsafe { std::ptr::write_volatile((at + 4 * j as u64) as *mut u32, v) };
        }
        k += n;
    }
}

/// A copy or fill the card made: from where (0: filled), to where, the bytes, and the value it was filled with.
pub type Moved = (u64, u64, u64, u32);

/// Such a copy or fill made in guest memory as well, in the pages of it that go back: the CPU has what was
/// copied, so nothing comes from the card for it. (A word that stands there already though it is not the one
/// kept the CPU wrote since the last look: left for that to find, as `Kept::lands`.)
pub fn moved(&(from, to, n, value): &Moved) {
    let (p0, p1) = (to / PAGE, (to + n).div_ceil(PAGE));
    let page = |p: u64| {
        let (x, y) = ((p * PAGE).max(to), ((p + 1) * PAGE).min(to + n));
        if !goes_back(p) || !crate::gpu::cp::native_writable(x, y - x) || (from != 0 && !crate::gpu::cp::guest_readable(from + (x - to), y - x)) {
            return;
        }
        let (k0, m) = ((x % PAGE / 4) as usize, ((y - x) / 4) as usize);
        let (mut new, mut now) = ([value; 1024], [0u32; 1024]);
        let mut g = shard(p).lock();
        // SAFETY: mapped memory of the game's (asked just now), the source not freed before this is done
        // (`Acts::moved`), both whole words.
        unsafe {
            if from != 0 {
                std::ptr::copy_nonoverlapping((from + (x - to)) as *const u32, new.as_mut_ptr(), m);
            }
            std::ptr::copy_nonoverlapping(x as *const u32, now.as_mut_ptr(), m);
        }
        let (new, now) = (&new[..m], &now[..m]);
        if checking() {
            note(&mut g, x, u64::MAX, new.iter().copied(), |a| Some(now[((a - x) / 4) as usize]));
        } else if let Some(w) = g.get_mut(&p) {
            if w.words[k0..k0 + m] == *now {
                w.words[k0..k0 + m].copy_from_slice(new);
                words(k0 as u64, (k0 + m) as u64, |i, b| w.gpu[i] |= b);
            } else {
                for k in 0..m {
                    if new[k] != now[k] || w.words[k0 + k] == new[k] {
                        w.words[k0 + k] = new[k];
                        w.gpu[(k0 + k) / 64] |= 1 << ((k0 + k) % 64);
                    }
                }
            }
        }
        // SAFETY: as above.
        unsafe { std::ptr::copy_nonoverlapping(new.as_ptr(), x as *mut u32, m) };
        let seq = landed(p);
        if let Some(w) = g.get_mut(&p) {
            w.landed = seq;
        }
        LANDED_WORDS.fetch_add(m as u64, Ordering::Relaxed);
    };
    // (Few pages here, many on the worker pool.)
    const GROUP: u64 = 16;
    if p1 - p0 < 4 * GROUP {
        (p0..p1).for_each(page);
    } else {
        crate::gpu::pool::for_each((p1 - p0).div_ceil(GROUP) as usize, &|g| (p0 + g as u64 * GROUP..(p0 + (g as u64 + 1) * GROUP).min(p1)).for_each(page));
    }
}

/// Of a copy or fill the parts whose pages go back, each to `f` with whether what it copies is a result of the
/// card's itself, which guest memory may not have yet: page by page. (A copy of 8 MiB fetched whole for one page of
/// its source: 13 ms of the guest thread's, the engine waiting for its labels, run 20261220-032725.)
pub fn parts_back(&(from, to, n, value): &Moved, f: &mut dyn FnMut(Moved, bool)) {
    parts(to, n, |p| goes_back(p), |x, k| from != 0 && gpus(from + (x - to), k), &mut |x, k, card| f((if from == 0 { 0 } else { from + (x - to) }, x, k, value), card));
}

/// The runs of [to, to + n) in pages that are `wanted`, cut where `kind` (an address, its bytes: one page's)
/// changes.
fn parts(to: u64, n: u64, wanted: impl Fn(u64) -> bool, kind: impl Fn(u64, u64) -> bool, f: &mut dyn FnMut(u64, u64, bool)) {
    let mut run: Option<(u64, u64, bool)> = None;
    for p in to / PAGE..(to + n).div_ceil(PAGE) {
        if !wanted(p) {
            continue;
        }
        let (x, y) = ((p * PAGE).max(to), ((p + 1) * PAGE).min(to + n));
        let k = kind(x, y - x);
        match &mut run {
            Some(r) if r.0 + r.1 == x && r.2 == k => r.1 += y - x,
            _ => {
                if let Some(r) = run.replace((x, y - x, k)) {
                    f(r.0, r.1, r.2);
                }
            }
        }
    }
    if let Some(r) = run {
        f(r.0, r.1, r.2);
    }
}

/// Results stored in guest [a, a + n) by `f`, the comparisons of all its pages held off meanwhile.
pub fn store_span(a: u64, n: u64, f: impl FnOnce()) {
    if !ON.load(Ordering::Acquire) || n == 0 {
        f();
        return;
    }
    let (p0, p1) = (a / PAGE, (a + n).div_ceil(PAGE));
    // (Each part's lock once, in their order.)
    let mut parts: Vec<usize> = (p0..p1.min(p0 + KEPT.len() as u64)).map(|p| p as usize % KEPT.len()).collect();
    parts.sort_unstable();
    let mut held: Vec<(usize, MutexGuard<'static, Words>)> = parts.into_iter().map(|i| (i, KEPT[i].lock())).collect();
    f();
    for p in p0..p1 {
        let seq = landed(p);
        let (x, y) = ((p * PAGE).max(a & !3), ((p + 1) * PAGE).min(a + n));
        if let Some((_, m)) = held.iter_mut().find(|h| h.0 == p as usize % KEPT.len()) {
            // SAFETY: memory the host has just stored to.
            note(m, x, seq, (0..(y - x) / 4).map(|k| unsafe { std::ptr::read_volatile((x + 4 * k) as *const u32) }), |_| None);
        }
    }
}

/// Results of landing `seq` from guest address `a` on, where memory has `now` before they are stored
/// (None: not known, they are stored already).
fn note(m: &mut Words, a: u64, seq: u64, words: impl Iterator<Item = u32>, now: impl Fn(u64) -> Option<u32>) {
    let mut at: Option<(u64, &mut Box<Kept>)> = None;
    let mut gone = None;
    let mut n = 0;
    for (k, x) in words.enumerate() {
        let a = (a & !3) + 4 * k as u64;
        let p = a / PAGE;
        if gone == Some(p) {
            continue;
        }
        if at.as_ref().is_none_or(|x| x.0 != p) {
            // SAFETY (borrow): the map is not changed while `at` lives.
            let map: &mut Words = unsafe { &mut *(m as *mut Words) };
            match map.get_mut(&p) {
                Some(w) => {
                    if checking() && !goes_back(p) && w.old.is_none() {
                        w.old = Some(Box::new(w.words));
                    }
                    at = Some((p, w))
                }
                None => {
                    (at, gone) = (None, Some(p));
                    continue;
                }
            }
        }
        if let Some((_, w)) = at.as_mut() {
            let k = (a % PAGE / 4) as usize;
            match now(a) {
                Some(y) => w.lands(k, x, y, seq),
                None => w.land(k, x, seq),
            }
            if let Some(o) = w.old.as_mut().filter(|_| goes_back(p)) {
                o[k] = x;
            }
            n += 1;
        }
    }
    LANDED_WORDS.fetch_add(n, Ordering::Relaxed);
}

/// Of each word from guest address `a` on, whether the current renderer's GPU wrote it last.
pub fn theirs(a: u64, out: &mut [bool]) {
    let mut page: Option<(u64, Option<[u64; 16]>)> = None;
    for (k, o) in out.iter_mut().enumerate() {
        let a = a + 4 * k as u64;
        let p = a / PAGE;
        if page.as_ref().is_none_or(|x| x.0 != p) {
            page = Some((p, shard(p).lock().get(&p).map(|w| w.gpu)));
        }
        let i = (a % PAGE / 4) as usize;
        *o = page.as_ref().and_then(|x| x.1).is_some_and(|g| g[i / 64] >> (i % 64) & 1 != 0);
    }
}

/// Alone: the pages whose results go back to guest memory, a bit a page of the span.
static BACK: OnceLock<Vec<AtomicU64>> = OnceLock::new();
/// A written range up to this size goes back whole.
pub const BACK_MAX: u64 = 64 << 10;
/// A larger one outside the engine's frame memory goes back in the first frames it is written in: what
/// a load or a first use makes once and the CPU then works in (a pool the card fills with one value:
/// the CPU's zeros over it were not seen, run 20261219-030030). Written frame after frame it stops.
pub const FIRST_FRAMES: u32 = 8;
/// The check's finds, not looked through yet: the word in its page, the value the CPU wrote there
/// again and the one the card had put; and with their addresses.
static UNSEEN: Mutex<Vec<(u32, u32, u32)>> = Mutex::new(Vec::new());
static UNSEEN_AT: Mutex<Vec<(u64, u32, u32)>> = Mutex::new(Vec::new());

fn checking() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::solo::on() && super::solo::returns() == super::solo::Returns::Check)
}

/// Whether what the card writes in page `p` (by its number in the whole address space) goes back.
pub fn goes_back(p: u64) -> bool {
    let (Some(b), Some(i)) = (BACK.get(), p.checked_sub(SPAN_BASE / PAGE)) else { return true };
    let set = |b: &Vec<AtomicU64>| b.get((i / 64) as usize).is_some_and(|w| w.load(Ordering::Relaxed) >> (i % 64) & 1 != 0);
    set(b) || FOR_NOW.get().is_some_and(set)
}

/// Whether all of guest [a, a + n) goes back.
pub fn all_back(a: u64, n: u64) -> bool {
    let Some(b) = BACK.get() else { return true };
    let (x, y) = (a.max(SPAN_BASE), a.saturating_add(n).min(SPAN_END));
    let mut all = true;
    if y > x {
        words((x - SPAN_BASE) / PAGE, (y - SPAN_BASE).div_ceil(PAGE), |w, m| all &= b[w].load(Ordering::Relaxed) & m == m);
    }
    all
}

/// The pages that go back from some time on, by why: small written ranges, the arrays the game reads,
/// pages the CPU wrote other words in, pages it was told to have written in with no word changed, what
/// was asked for or fetched.
pub static BACK_WHY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// How often pages of each MiB began to go back, by why.
static BACK_AT: Mutex<std::collections::BTreeMap<u64, [u32; 5]>> = Mutex::new(std::collections::BTreeMap::new());

/// For the log: why pages of guest [a, a + n) go back, with how many do now.
pub fn why_back(a: u64, n: u64) -> String {
    let Some(b) = BACK.get() else { return String::new() };
    let (x, y) = (a.max(SPAN_BASE), a.saturating_add(n).min(SPAN_END));
    if y <= x {
        return String::new();
    }
    let mut now = 0;
    words((x - SPAN_BASE) / PAGE, (y - SPAN_BASE).div_ceil(PAGE), |w, m| now += (b[w].load(Ordering::Relaxed) & m).count_ones());
    let mut by = [0u32; 5];
    for v in BACK_AT.lock().range(x >> 20..=(y - 1) >> 20) {
        by.iter_mut().zip(v.1).for_each(|(s, k)| *s += k);
    }
    format!("; {now} of its {} pages go back, begun so far in its MiBs: {} as small ranges, {} under arrays the game reads, {} for the CPU's words, {} for its writes told of, {} asked for", (y - x).div_ceil(PAGE), by[0], by[1], by[2], by[3], by[4])
}

/// From now on what the card writes in the pages of guest [a, a + n) goes back.
pub fn back(a: u64, n: u64) {
    back_as(4, a, n);
}

/// `back`, and the pages that did not go back before (a word of the bits and those of it).
pub fn back_new(a: u64, n: u64) -> Vec<(usize, u64)> {
    let Some(b) = BACK.get() else { return Vec::new() };
    let (x, y) = (a.max(SPAN_BASE), a.saturating_add(n).min(SPAN_END));
    let mut new = Vec::new();
    if y > x {
        words((x - SPAN_BASE) / PAGE, (y - SPAN_BASE).div_ceil(PAGE), |w, m| {
            let m = m & !b[w].load(Ordering::Relaxed);
            if m != 0 {
                new.push((w, m));
            }
        });
        back(a, n);
    }
    new
}

/// Such pages go back no more.
pub fn back_no_more(pages: &[(usize, u64)]) {
    let Some(b) = BACK.get() else { return };
    for &(w, m) in pages {
        let was = m & b[w].fetch_and(!m, Ordering::Relaxed);
        if was != 0 {
            super::exec::solo_want(SPAN_BASE / PAGE + 64 * w as u64, was, false);
        }
    }
}

fn back_as(why: usize, a: u64, n: u64) {
    let Some(b) = BACK.get() else { return };
    let (x, y) = (a.max(SPAN_BASE), a.saturating_add(n).min(SPAN_END));
    if y > x {
        let (p0, p1) = ((x - SPAN_BASE) / PAGE, (y - SPAN_BASE).div_ceil(PAGE));
        words(p0, p1, |w, m| {
            let new = m & !b[w].fetch_or(m, Ordering::Relaxed);
            if new != 0 {
                BACK_WHY[why].fetch_add(new.count_ones() as u64, Ordering::Relaxed);
                BACK_AT.lock().entry((SPAN_BASE >> 20) + (w as u64 >> 2)).or_default()[why] += new.count_ones();
                super::exec::solo_want(SPAN_BASE / PAGE + 64 * w as u64, new, true);
            }
        });
    }
}

/// The programs whose results are the card's alone: the characters' skin and cloth bent (the game's
/// `deformers/*`), made anew from the pose each frame, 720 of the 2,150 pages that went back in a courtyard
/// frame and half a millisecond of the card in the frame's first lists, which the engine waits for (run
/// 20261220-025045). The released renderer holds their memory against any touch of the CPU's since 2026-12-09
/// (`hold_prog`) and met none in play.
const CARDS_ALONE: [u64; 3] = [0x7378_180a_550a_36aa, 0xb4e6_5aa1_682c_5b9b, 0xbd5f_7d3e_544b_34cb];

/// Whether what program `by` writes is the card's alone. `DS_HALF_DEFORMED=back`: it goes back as any.
pub fn cards_alone(by: u64) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    CARDS_ALONE.contains(&by) && *ON.get_or_init(|| std::env::var("DS_HALF_DEFORMED").ok().as_deref() != Some("back"))
}

/// Program `by` may write guest [a, a + n): what of it goes back by the rule (`BACK_MAX`, and the parts
/// over the arrays the game reads, `cullread::array_ranges`; nothing of what is the card's alone, but the pages
/// it shares at its ends).
pub fn written_back(by: u64, a: u64, n: u64) {
    let alone = cards_alone(by);
    if n <= BACK_MAX && !alone {
        if match small_back() {
            0 => false,
            1 => !frame_memory(a),
            _ => true,
        } {
            back_as(0, a, n);
        }
        return;
    }
    // (And the pages it has a part of, at its ends: others' words are there too. A table of 16 bytes the CPU
    // had just made, right before such a range, was taken for one only the card had, and the builder stood 1
    // to 6 ms for it in every second courtyard frame, run 20261219-222328.)
    for x in [a, a + n] {
        if x % PAGE != 0 {
            back_as(0, x & !(PAGE - 1), PAGE);
        }
    }
    if alone {
        return;
    }
    for (x, m) in crate::cullread::array_ranges() {
        if m != 0 && a < x + m && x < a + n {
            let (lo, hi) = (a.max(x), (a + n).min(x + m));
            back_as(1, lo, hi - lo);
        }
    }
}

/// Whether `a` lies in the engine's frame memory: given out to a frame, whole MiBs freed with it.
fn frame_memory(a: u64) -> bool {
    let o = crate::engine::arena_owner();
    o != 0 && crate::engine::owner(a) == o
}

/// `DS_HALF_BACK_SMALL=0`: small written ranges go back only where something asks; `1`: those in the engine's
/// frame memory.
fn small_back() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_HALF_BACK_SMALL").ok().and_then(|v| v.parse().ok()).unwrap_or(2))
}

/// `DS_HALF_LANDS=1`: the census of whose results land, while the chain is recorded (it takes the memory's
/// thread some ms a frame: no chain recorded with it says how long anything takes).
fn lands_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    super::solo::chaining() && *ON.get_or_init(|| std::env::var("DS_HALF_LANDS").ok().as_deref() == Some("1"))
}

/// The census, whose results land: a page's last writer (program, resource, the range's bytes);
/// and by writer and the engine's allocator the pages lie in: the pages landed, their dwords and the largest range.
type Writer = (u64, u32, u64);
static WHOSE: Mutex<Option<HashMap<u64, Writer>>> = Mutex::new(None);
static LANDS: Mutex<std::collections::BTreeMap<(u64, u32, u8), [u64; 3]>> = Mutex::new(std::collections::BTreeMap::new());

/// Program `by` writes guest [a, a + n) through one of its resources.
pub fn whose(by: (u64, u32), a: u64, n: u64) {
    if lands_on() {
        let mut g = WHOSE.lock();
        let m = g.get_or_insert_with(HashMap::new);
        for p in a / PAGE..(a + n).div_ceil(PAGE).min(a / PAGE + 32768) {
            m.insert(p, (by.0, by.1, n));
        }
    }
}

/// `dwords` of the card's landed in the page at guest address `a`.
pub fn lands_of(a: u64, dwords: u64) {
    if lands_on() {
        let by = WHOSE.lock().as_ref().and_then(|m| m.get(&(a / PAGE)).copied()).unwrap_or_default();
        let mut g = LANDS.lock();
        let e = g.entry((by.0, by.1, crate::engine::owner(a))).or_default();
        *e = [e[0] + 1, e[1] + dwords, e[2].max(by.2)];
    }
}

/// For the log, once the chain is written: whose results landed, the most pages first.
pub fn lands_said() {
    *WHOSE.lock() = None;
    let mut v: Vec<_> = std::mem::take(&mut *LANDS.lock()).into_iter().collect();
    if v.is_empty() {
        return;
    }
    v.sort_by_key(|x| std::cmp::Reverse(x.1[0]));
    let names = crate::engine::names();
    let name = |o: u8| names.get(&o).map_or_else(|| format!("allocator {o:#x}"), |n| n.clone());
    let mut by: std::collections::BTreeMap<u8, u64> = Default::default();
    v.iter().for_each(|x| *by.entry(x.0 .2).or_default() += x.1[0]);
    let by: Vec<String> = by.into_iter().map(|(o, n)| format!("{n} of {} ({o:#x})", name(o))).collect();
    crate::info!("half: memory: landed while the chain was recorded, pages: {}; {} writers", by.join(", "), v.len());
    for ((h, r, o), [p, d, n]) in v.into_iter().take(60) {
        crate::info!("half: memory: landed: {p} pages, {d} dwords of program {h:016x}'s resource {r}, ranges up to {n:#x}, {}", name(o));
    }
}

/// Whether the builder's GPU wrote in a page of guest [a, a + n), as far as the builder has come.
pub fn gpus(a: u64, n: u64) -> bool {
    let Some(own) = OWN.get() else { return false };
    let (x, y) = (a.max(SPAN_BASE), a.saturating_add(n).min(SPAN_END));
    y > x && any_own(own, (x - SPAN_BASE) / PAGE, (y - SPAN_BASE).div_ceil(PAGE))
}

/// Whether a page of guest [a, a + n) holds less than the card: the builder's GPU wrote in it and
/// what it wrote does not go back.
pub fn behind(a: u64, n: u64) -> bool {
    let (Some(own), Some(b)) = (OWN.get(), BACK.get()) else { return false };
    let (x, y) = (a.max(SPAN_BASE), a.saturating_add(n).min(SPAN_END));
    let mut any = false;
    if y > x {
        words((x - SPAN_BASE) / PAGE, (y - SPAN_BASE).div_ceil(PAGE), |w, m| any |= own[w].load(Ordering::Relaxed) & !b[w].load(Ordering::Relaxed) & m != 0);
    }
    any
}

/// The runs of such pages (`behind`) in the 64 KiB pieces guest [a, a + n) touches.
pub fn behind_parts(a: u64, n: u64, out: &mut Vec<(u64, u64)>) {
    let (Some(own), Some(b)) = (OWN.get(), BACK.get()) else { return };
    let (x, y) = (a.max(SPAN_BASE), a.saturating_add(n).min(SPAN_END));
    if y > x {
        let k = PIECE as u64;
        let (p0, p1) = ((x - SPAN_BASE) / PAGE / k * k, (y - SPAN_BASE).div_ceil(PAGE).next_multiple_of(k));
        runs(|w| own[w].load(Ordering::Relaxed) & !b[w].load(Ordering::Relaxed), p0, p1, |p, q| out.push((SPAN_BASE + p * PAGE, (q - p) * PAGE)));
    }
}

/// The card's words of the page at guest address `a`, read back just now with the CPU's newest among
/// them, into guest memory: each that is not the word kept, where the CPU has not written since.
pub fn land_page(a: u64, card: &[u32]) {
    let p = a / PAGE;
    let mut g = shard(p).lock();
    let Some(w) = g.get_mut(&p) else { return };
    if !crate::gpu::cp::native_writable(p * PAGE, PAGE) {
        return;
    }
    let mut n = 0;
    for (k, &x) in card.iter().enumerate().take(1024) {
        if x != w.words[k] {
            // SAFETY: a mapped, writable page of the game's (checked above), the word whole.
            let at = unsafe { std::sync::atomic::AtomicU32::from_ptr((p * PAGE + 4 * k as u64) as *mut u32) };
            if at.compare_exchange(w.words[k], x, Ordering::SeqCst, Ordering::SeqCst).is_ok() {
                w.land(k, x, u64::MAX);
                n += 1;
            }
        }
    }
    if n > 0 {
        w.landed = landed(p);
    }
    LANDED_WORDS.fetch_add(n, Ordering::Relaxed);
}

/// The pages of guest [a, a + n) go back for now (`on`), or no longer where nothing else asks for them.
pub fn back_for_now(a: u64, n: u64, on: bool) {
    let Some(b) = BACK.get() else { return };
    let (x, y) = (a.max(SPAN_BASE), a.saturating_add(n).min(SPAN_END));
    if y > x {
        words((x - SPAN_BASE) / PAGE, (y - SPAN_BASE).div_ceil(PAGE), |w, m| {
            let m = m & !b[w].load(Ordering::Relaxed);
            if m != 0 {
                super::exec::solo_want(SPAN_BASE / PAGE + 64 * w as u64, m, on);
            }
            if checking() {
                let t = FOR_NOW.get_or_init(|| (0..b.len()).map(|_| AtomicU64::new(0)).collect());
                if on {
                    t[w].fetch_or(m, Ordering::Relaxed);
                } else {
                    t[w].fetch_and(!m, Ordering::Relaxed);
                }
            }
        });
    }
}

/// With the check: the pages that go back for now (`back_for_now`).
static FOR_NOW: OnceLock<Vec<AtomicU64>> = OnceLock::new();

/// The check's finds since the last call: each word's address, the value written again and the card's.
pub fn unseen() -> Vec<(u64, u32, u32)> {
    std::mem::take(&mut *UNSEEN_AT.lock())
}

/// The pages the builder's GPU wrote (`State::own`), for the engine's threads.
static OWN: OnceLock<Arc<Vec<AtomicU64>>> = OnceLock::new();
/// `State::wrote`, for the engine's threads.
static WROTE: OnceLock<Arc<Vec<AtomicU64>>> = OnceLock::new();

/// The whole pages of [x, y), bytes of the span from its start, given out anew: nobody has written there since.
fn unwritten(wrote: &[AtomicU64], x: u64, y: u64) {
    words(x.div_ceil(PAGE), (y / PAGE).max(x.div_ceil(PAGE)), |w, m| {
        wrote[w].fetch_and(!m, Ordering::SeqCst);
    });
}

/// `DS_HALF_BARE=0`: every page the GPU takes over goes to the card first, as until 2026-12-20.
fn bare_off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| std::env::var("DS_HALF_BARE").ok().as_deref() == Some("0"))
}

/// How often so far the CPU wrote in a page the card was not given the words of.
pub static STRAYS: AtomicU64 = AtomicU64::new(0);

/// The CPU wrote in page `p` of the span, one the card was not given the words of (`State::bare`).
fn stray(p: u64) {
    if STRAYS.fetch_add(1, Ordering::Relaxed) < 40 {
        crate::warn!("half: memory: the CPU wrote in the page at {:#x}, which a program's range covers and nobody had written since it was given out", SPAN_BASE + p * PAGE);
    }
}

/// The blocks the engine gave out over such pages since the builder last asked.
static GIVEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// The engine's allocate gave out guest [a, a + n) (`half::allocs`, in whichever thread asked for it,
/// before that has it): whatever a GPU left there is dead.
pub fn given(a: u64, n: u64) {
    let Some(own) = OWN.get() else { return };
    let (x, y) = (a.max(SPAN_BASE), a.saturating_add(n).min(SPAN_END));
    if checking() && y > x {
        let mut g = GIVEN_LOG.lock();
        g.push_back((a, n, super::solo::moments()));
        if g.len() > 1_000_000 {
            g.pop_front();
        }
    }
    if y > x {
        if let Some(w) = WROTE.get() {
            unwritten(w, x - SPAN_BASE, y - SPAN_BASE);
        }
    }
    if y > x && any_own(own, (x - SPAN_BASE) / PAGE, (y - SPAN_BASE).div_ceil(PAGE)) {
        GIVEN.lock().push((x, y - x));
    }
}

/// The engine's frame arena freed guest [a, a + n), whole MiBs, with the frame that used them
/// (`engine::arena_free_hook`): dead, as a block given out again.
pub fn freed(a: u64, n: u64) {
    if n == 0 {
        return;
    }
    if checking() {
        let t = FREED_AT.get_or_init(|| (0..(SPAN_END - SPAN_BASE) >> 20).map(|_| std::sync::atomic::AtomicU32::new(0)).collect());
        let now = super::solo::moments();
        for m in a >> 20..(a + n) >> 20 {
            if let Some(x) = m.checked_sub(SPAN_BASE >> 20).and_then(|i| t.get(i as usize)) {
                x.store(now, Ordering::Relaxed);
            }
        }
    }
    given(a, n);
}

/// With the check: who frees the arena's tags, and when (the first frees, and some later on).
pub fn freed_by(tag: u64, mibs: u64) {
    static N: AtomicU64 = AtomicU64::new(0);
    if !checking() {
        return;
    }
    let n = N.fetch_add(1, Ordering::Relaxed);
    if n < 24 || (n % 64 < 4 && n < 8192) {
        crate::info!("half: alone: return check: the arena's tag {tag:#x} freed, {mibs} MiB, at moment {} by {}", super::solo::moments(), crate::exception::current_guest_frames(8).join(" <- "));
    }
}

/// With the check: the moment each MiB of the span was last freed at (`freed`).
static FREED_AT: OnceLock<Vec<std::sync::atomic::AtomicU32>> = OnceLock::new();

/// With the check: the moment guest address `a`'s MiB was last freed at, where that is after `moment`:
/// a command handed over by then should not name it any more.
pub fn freed_after(a: u64, moment: u32) -> Option<u32> {
    let t = FREED_AT.get()?;
    let x = (a >> 20).checked_sub(SPAN_BASE >> 20).and_then(|i| t.get(i as usize))?.load(Ordering::Relaxed);
    (x > moment).then_some(x)
}

/// With the check: the blocks given out lately and the moment each was.
static GIVEN_LOG: Mutex<std::collections::VecDeque<(u64, u64, u32)>> = Mutex::new(std::collections::VecDeque::new());

/// The last three blocks given out over address `a`: address, bytes, moment.
pub fn given_lately(a: u64) -> Vec<(u64, u64, u32)> {
    GIVEN_LOG.lock().iter().rev().filter(|x| a >= x.0 && a < x.0 + x.1).take(3).copied().collect()
}

/// Page `p` (absolute) as guest memory has it.
fn page_now(p: u64) -> [u32; 1024] {
    // SAFETY: a mapped page of the game's (the callers').
    unsafe { std::ptr::read_volatile((p * PAGE) as *const [u32; 1024]) }
}

/// The words of page `p` of the span, mapped, kept in `w` as they are now, and in `l` for the card.
fn keep_page(p: u64, mut w: Box<Kept>, l: Option<Box<Laid>>) -> Option<Box<Laid>> {
    let b = SPAN_BASE / PAGE + p;
    // (Words kept from before it became the GPU's count for nothing.)
    let mut m = shard(b).lock();
    // SAFETY: a mapped page of the game's (the callers').
    unsafe { std::ptr::copy_nonoverlapping((b * PAGE) as *const u32, w.words.as_mut_ptr(), 1024) };
    let l = l.map(|l| Laid::whole_in(l, &w.words));
    // (The system tells of a page nobody had touched as written once this has read it: a mark of ours, as a
    // landing's. Taken for the CPU's, the buffers only the card writes went back from then on, 26,000 pages a
    // frame in the title, run 20261219-060853.)
    w.landed = LANDINGS.fetch_add(1, Ordering::SeqCst) + 1;
    match m.insert(b, w) {
        None => _ = KEPT_PAGES.fetch_add(1, Ordering::Relaxed),
        Some(old) => old.spare(),
    }
    l
}

/// The game's memory itself.
pub struct Game;

impl Memory for Game {
    fn written(&mut self, p0: u64, p1: u64, out: &mut Vec<u64>) -> bool {
        let b = SPAN_BASE / PAGE;
        let first = out.len();
        if !super::ww::half_take(b + p0, b + p1, out) {
            return false;
        }
        for p in &mut out[first..] {
            *p -= b;
        }
        true
    }

    fn moment(&self) -> Option<u32> {
        super::solo::on().then(super::solo::moments)
    }

    fn run(&mut self, a: u64) -> (u64, bool) {
        let (_, e, ok) = crate::mem::span_at(a);
        (e, ok)
    }

    fn held(&self, p: u64) -> bool {
        ::native::exec::held_page(SPAN_BASE + p * PAGE)
    }

    fn keep(&mut self, p0: u64, p1: u64, f: &mut dyn FnMut(u64, &[u32])) {
        let mut p = p0;
        while p < p1 {
            let (e, readable) = self.run(SPAN_BASE + p * PAGE);
            let e = (e.max(SPAN_BASE) - SPAN_BASE).div_ceil(PAGE).clamp(p + 1, p1);
            if readable {
                for q in p..e {
                    if let Some(l) = keep_page(q, Kept::room(), Some(Laid::room())) {
                        f(q, &l.words);
                        LAID.lock().push(l);
                    }
                }
            }
            p = e;
        }
    }

    fn one_use(&self, a: u64) -> bool {
        frame_memory(a)
    }

    fn landed_after(&self, p: u64, seq: u64) -> bool {
        // (Under the page's lock, which a landing holds until it is numbered. The page's own mark too: it has
        // one from being kept, which may have been the first touch of it, and the system tells of that as of a
        // write.)
        let g = shard(SPAN_BASE / PAGE + p).lock();
        g.get(&(SPAN_BASE / PAGE + p)).is_some_and(|w| w.landed != 0) || LANDED_AT.get().is_none_or(|v| v[p as usize].load(Ordering::SeqCst) > seq)
    }

    fn keep_many(&mut self, runs: &[(u64, u64)], bare: &[(u64, u64)]) -> Vec<(u64, Box<Laid>)> {
        let mut pages = Vec::new();
        for (&(p0, p1), lay) in runs.iter().map(|r| (r, true)).chain(bare.iter().map(|r| (r, false))) {
            let mut p = p0;
            while p < p1 {
                let (e, readable) = self.run(SPAN_BASE + p * PAGE);
                let e = (e.max(SPAN_BASE) - SPAN_BASE).div_ceil(PAGE).clamp(p + 1, p1);
                if readable {
                    pages.extend((p..e).map(|p| (p, lay)));
                }
                p = e;
            }
        }
        // (Their rooms taken together: each taken by the thread that fills it, eight of them stood in line for
        // the two lists, 2 to 4 us a page, run 20261219-235926.)
        let mut rooms: Vec<Box<Kept>> = {
            let mut g = SPARE.lock();
            let n = g.len() - g.len().min(pages.len());
            g.split_off(n)
        };
        rooms.resize_with(pages.len(), Kept::room);
        let mut lays: Vec<Box<Laid>> = {
            let mut g = LAID.lock();
            let n = g.len() - g.len().min(pages.iter().filter(|x| x.1).count());
            g.split_off(n)
        };
        let mut next = move |p: u64, lay: bool| (p, Kept::cleared(rooms.pop().unwrap_or_else(Kept::room)), lay.then(|| lays.pop().unwrap_or_else(Laid::room)));
        // (Few of them here, many on the worker pool.)
        const GROUP: usize = 16;
        if pages.len() < 3 * GROUP {
            return pages.into_iter().filter_map(|(p, lay)| {
                let (p, w, l) = next(p, lay);
                keep_page(p, w, l).map(|l| (p, l))
            }).collect();
        }
        type Group = (Vec<(u64, Box<Kept>, Option<Box<Laid>>)>, Vec<(u64, Box<Laid>)>);
        let groups: Vec<Mutex<Group>> = pages.chunks(GROUP).map(|c| Mutex::new((c.iter().map(|&(p, lay)| next(p, lay)).collect(), Vec::with_capacity(GROUP)))).collect();
        crate::gpu::pool::for_each(groups.len(), &|g| {
            let mut x = groups[g].lock();
            let (todo, done) = &mut *x;
            done.extend(todo.drain(..).filter_map(|(p, w, l)| keep_page(p, w, l).map(|l| (p, l))));
        });
        groups.into_iter().flat_map(|v| v.into_inner().1).collect()
    }

    fn committed(&self) -> u32 {
        // (Alone nothing lands but its own results, so a word that shows no change is the card's.)
        if super::solo::on() {
            return 0;
        }
        COMMITTED.load(Ordering::Acquire) as u32
    }

    fn no_more_back(&mut self, p0: u64, p1: u64) {
        let Some(b) = BACK.get() else { return };
        words(p0, p1, |w, m| {
            let was = m & b[w].fetch_and(!m, Ordering::Relaxed);
            if was != 0 {
                super::exec::solo_want(SPAN_BASE / PAGE + 64 * w as u64, was, false);
            }
        });
    }

    fn goes_back(&mut self, by: u64, a: u64, n: u64) {
        if super::solo::on() {
            written_back(by, a, n);
        }
    }

    fn given(&mut self, out: &mut Vec<(u64, u64)>) {
        std::mem::swap(&mut *GIVEN.lock(), out);
    }

    fn drop_kept(&mut self, p0: u64, p1: u64) {
        for p in p0..p1 {
            let p = SPAN_BASE / PAGE + p;
            let was = shard(p).lock().remove(&p);
            if let Some(k) = was {
                k.spare();
                KEPT_PAGES.fetch_sub(1, Ordering::Relaxed);
            }
        }
    }

    fn afresh(&mut self, p: u64, k0: usize, k1: usize) {
        let p = SPAN_BASE / PAGE + p;
        if let Some(w) = shard(p).lock().get_mut(&p) {
            w.afresh(k0, k1);
        }
    }

    fn changed(&mut self, p: u64, told: bool, settled: bool, seq: u64, f: &mut dyn FnMut(usize, &[u32])) -> bool {
        changed(p, told, settled, seq, |p| Some(page_now(p)), f)
    }

    fn landings(&self) -> u64 {
        LANDINGS.load(Ordering::SeqCst)
    }
}

/// `Memory::changed`, the page as `now` reads it under its lock; false where it can't either.
fn changed(p: u64, told: bool, settled: bool, seq: u64, now: impl FnOnce(u64) -> Option<[u32; 1024]>, f: &mut dyn FnMut(usize, &[u32])) -> bool {
    let p = SPAN_BASE / PAGE + p;
    let mut g = shard(p).lock();
    let Some(w) = g.get_mut(&p) else { return false };
    let Some(now) = now(p) else { return false };
    // (A page both write in goes back from now on: a look can tell whose a word is then.)
    let mut n = 0;
    if w.look(told, settled, seq, &now, &mut |k, w| {
        n += 1;
        f(k, w)
    }) {
        if checking() {
            let mut u = UNSEEN.lock();
            if !u.is_empty() {
                UNSEEN_AT.lock().extend(u.drain(..).map(|(k, x, g)| (p * PAGE + 4 * k as u64, x, g)));
            }
        }
        back_as(if n > 0 { 2 } else { 3 }, p * PAGE, PAGE);
    }
    true
}

/// The game's memory as the thread that looks ahead reads it: no command vouches for a page there, the
/// engine may give it back to the system at any time.
struct Ahead;

impl Memory for Ahead {
    fn written(&mut self, p0: u64, p1: u64, out: &mut Vec<u64>) -> bool {
        Game.written(p0, p1, out)
    }
    fn run(&mut self, a: u64) -> (u64, bool) {
        Game.run(a)
    }
    fn held(&self, p: u64) -> bool {
        Game.held(p)
    }
    fn keep(&mut self, _: u64, _: u64, _: &mut dyn FnMut(u64, &[u32])) {}
    fn committed(&self) -> u32 {
        Game.committed()
    }
    fn no_more_back(&mut self, p0: u64, p1: u64) {
        Game.no_more_back(p0, p1)
    }
    fn given(&mut self, out: &mut Vec<(u64, u64)>) {
        Game.given(out)
    }
    fn drop_kept(&mut self, p0: u64, p1: u64) {
        Game.drop_kept(p0, p1)
    }
    fn afresh(&mut self, p: u64, k0: usize, k1: usize) {
        Game.afresh(p, k0, k1)
    }
    fn changed(&mut self, p: u64, told: bool, settled: bool, seq: u64, f: &mut dyn FnMut(usize, &[u32])) -> bool {
        changed(p, told, settled, seq, |p| crate::mem::page_if_there(p * PAGE), f)
    }
    fn landings(&self) -> u64 {
        Game.landings()
    }
}

/// What the scan asks the thread that looks ahead to look at (`ask`), and whether there is any.
static ASKED: Mutex<Vec<(u32, u64, u64)>> = Mutex::new(Vec::new());
static ASKS: AtomicBool = AtomicBool::new(false);

/// The pages' state, where the helpers look themselves (`look_ahead`).
static HELPED: OnceLock<Arc<State>> = OnceLock::new();

/// Whether whoever asks looks itself: a section's ranges together then.
pub fn helped() -> bool {
    HELPED.get().is_some()
}

/// Alone: a list handed over at a moment reads or writes these ranges of guest memory (the moment, from,
/// to): looked at before the builder comes to it, here or by the thread that looks ahead. `list` is emptied.
pub fn ask(list: &mut Vec<(u32, u64, u64)>) {
    if list.is_empty() {
        return;
    }
    if let Some(s) = HELPED.get() {
        // (The moments so far, read before the looks: what was asked was handed over by then.)
        s.asked(&mut Ahead, list, super::solo::moments());
        list.clear();
        return;
    }
    ASKED.lock().append(list);
    ASKS.store(true, Ordering::Release);
    super::solo::wake_looker();
}

/// Alone: the thread that looks ahead of the builder: at what the scan finds the lists to name (`ask`).
/// `DS_HALF_ALONE_LOOKS=rounds`: and between that, each time the engine has handed something over, at
/// every window the last frames named (`State::round`), as it was until 2026-12-19: 13 rounds of 2.6 ms a
/// courtyard frame, and still the builder came to a list first and looked itself, 2.3 ms a frame (run
/// 20261219-083630). `0`: none, the builder looks itself. `helpers`: each helper looks at what its section
/// names, side by side (`HELPED`). With one thread the memory's comes first to 464 of a courtyard frame's
/// ~1,570 looks, 2.5 of its 12 ms (run 20261220-002438); with the helpers to 30, but they come later with the
/// records for it, 32 -> 56 ms over the four: 28.6 and 28.7 ms a frame against 28.0 and 28.1 (runs
/// 20261220-005445 to -005807).
pub fn look_ahead(s: Arc<State>) {
    let how = std::env::var("DS_HALF_ALONE_LOOKS").ok();
    if how.as_deref() == Some("0") {
        return;
    }
    if how.as_deref() == Some("helpers") {
        let _ = HELPED.set(s);
        return;
    }
    let rounds = how.as_deref() == Some("rounds");
    let t = std::thread::Builder::new().name("native-look".into()).spawn(move || {
        crate::thread::pin_native();
        let mut last = 0;
        let mut list = Vec::new();
        while !crate::gpu::shutting_down() {
            if ASKS.swap(false, Ordering::AcqRel) {
                std::mem::swap(&mut *ASKED.lock(), &mut list);
                // (The moments so far, read before the looks: what was asked was handed over by then.)
                s.asked(&mut Ahead, &list, super::solo::moments());
                list.clear();
                continue;
            }
            let now = super::solo::moments();
            if now == last || !rounds {
                std::thread::park_timeout(std::time::Duration::from_millis(50));
                continue;
            }
            if s.round(&mut Ahead, now) {
                last = now;
            }
        }
    });
    if let Ok(t) = t {
        super::solo::looker(t.thread().clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A memory of the game's whose writes, mappings and holds a test sets.
    #[derive(Default)]
    struct Fake {
        mem: HashMap<u64, Box<[u32; 1024]>>,
        kept: Words,
        writes: Vec<u64>,
        unmapped: Vec<u64>,
        held: Vec<u64>,
        dark: bool,
        looks: Vec<(u64, u64)>,
        committed: u32,
        given: Vec<(u64, u64)>,
        /// Blocks given out again are not heard of.
        deaf: bool,
        /// All of it the engine's frame memory (`Memory::one_use`).
        frames: bool,
    }

    impl Fake {
        fn get(&self, p: u64, k: usize) -> u32 {
            self.mem.get(&p).map_or(0, |w| w[k])
        }
        fn set(&mut self, p: u64, k: usize, x: u32) {
            self.mem.entry(p).or_insert_with(|| Box::new([0; 1024]))[k] = x;
            if !self.writes.contains(&p) {
                self.writes.push(p);
            }
        }
        /// The host stores a result of the other renderer's: the write watch sees it too.
        fn land(&mut self, p: u64, k: usize, x: u32) {
            let now = self.get(p, k);
            note(&mut self.kept, (p * PAGE) + 4 * k as u64, 1, [x].into_iter(), |_| Some(now));
            self.set(p, k, x);
        }
        /// The engine's allocate gives out a block, as `given` hears of it.
        fn give(&mut self, v: &Pages, a: u64, n: u64) {
            unwritten(&v.s.wrote, a - SPAN_BASE, a + n - SPAN_BASE);
            if !self.deaf && any_own(&v.s.own, (a - SPAN_BASE) / PAGE, (a + n - SPAN_BASE).div_ceil(PAGE)) {
                self.given.push((a, n));
            }
        }
    }

    impl Memory for Fake {
        fn written(&mut self, p0: u64, p1: u64, out: &mut Vec<u64>) -> bool {
            self.looks.push((p0, p1));
            if self.dark {
                return false;
            }
            out.extend(self.writes.iter().copied().filter(|&p| p >= p0 && p < p1));
            self.writes.retain(|&p| p < p0 || p >= p1);
            true
        }
        fn run(&mut self, a: u64) -> (u64, bool) {
            (a + PAGE, !self.unmapped.contains(&((a - SPAN_BASE) / PAGE)))
        }
        fn held(&self, p: u64) -> bool {
            self.held.contains(&p)
        }
        fn keep(&mut self, p0: u64, p1: u64, f: &mut dyn FnMut(u64, &[u32])) {
            for p in p0..p1 {
                if !self.unmapped.contains(&p) {
                    let w = Kept::of(self.mem.get(&p).map_or(&[0; 1024], |w| &**w));
                    f(p, &w.words);
                    self.kept.insert(p, w);
                }
            }
        }
        fn committed(&self) -> u32 {
            self.committed
        }
        fn one_use(&self, _: u64) -> bool {
            self.frames
        }
        fn landed_after(&self, p: u64, _: u64) -> bool {
            self.kept.get(&p).is_some_and(|k| k.landed != 0)
        }
        fn given(&mut self, out: &mut Vec<(u64, u64)>) {
            std::mem::swap(&mut self.given, out);
        }
        fn drop_kept(&mut self, p0: u64, p1: u64) {
            for p in p0..p1 {
                self.kept.remove(&p);
            }
        }
        fn afresh(&mut self, p: u64, k0: usize, k1: usize) {
            if let Some(w) = self.kept.get_mut(&p) {
                w.afresh(k0, k1);
            }
        }
        fn changed(&mut self, p: u64, told: bool, settled: bool, seq: u64, f: &mut dyn FnMut(usize, &[u32])) -> bool {
            let mem = &self.mem;
            let Some(w) = self.kept.get_mut(&p) else { return false };
            w.look(told, settled, seq, mem.get(&p).map_or(&[0; 1024], |w| &**w), f);
            true
        }
    }

    fn at(p: u64) -> u64 {
        SPAN_BASE + p * PAGE
    }

    /// What goes to the card for guest [a, a + n), as runs of bytes in order.
    fn want(v: &mut Pages, m: &mut Fake, a: u64, n: u64) -> Vec<(u64, u64)> {
        let mut out = Copies::default();
        v.want(m, a, n, &mut out);
        v.found(&mut out);
        let mut all: Vec<(u64, u64)> = out.runs.iter().copied().chain(out.kept.iter().map(|x| (x.0, 4 * x.3 as u64))).collect();
        all.sort_unstable();
        let mut joined: Vec<(u64, u64)> = Vec::new();
        for (a, n) in all {
            match joined.last_mut() {
                Some(l) if l.0 + l.1 == a => l.1 += n,
                _ => joined.push((a, n)),
            }
        }
        joined
    }

    fn wrote(v: &mut Pages, m: &mut Fake, a: u64, n: u64) {
        v.wrote(m, a, n);
        v.found(&mut Copies::default());
    }

    /// Numbers that look random, the same in every run.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    #[test]
    fn runs_of_bits() {
        let mut v = vec![0u64; 4];
        for p in [0, 1, 5, 62, 63, 64, 65, 127, 128, 200] {
            v[p / 64] |= 1 << (p % 64);
        }
        let all = |a, b| {
            let mut r = Vec::new();
            runs(|w| v[w], a, b, |x, y| r.push((x, y)));
            r
        };
        assert_eq!(all(0, 256), [(0, 2), (5, 6), (62, 66), (127, 129), (200, 201)]);
        assert_eq!(all(1, 64), [(1, 2), (5, 6), (62, 64)]);
        assert_eq!(all(63, 65), [(63, 65)]);
        assert_eq!(all(2, 5), []);
        assert_eq!(all(128, 129), [(128, 129)]);
        let mut r = Vec::new();
        runs(|_| u64::MAX, 3, 190, |x, y| r.push((x, y)));
        assert_eq!(r, [(3, 190)]);
    }

    /// The same runs as a plain walk over the bits gives, over many patterns.
    #[test]
    fn runs_as_the_plain_walk() {
        let mut x = Rng(0x9e37_79b9_7f4a_7c15);
        for _ in 0..2000 {
            let v: Vec<u64> = (0..3)
                .map(|_| match x.below(4) {
                    0 => 0,
                    1 => u64::MAX,
                    2 => x.next() & x.next(),
                    _ => x.next() | x.next(),
                })
                .collect();
            let (a, b) = (x.below(192), x.below(193));
            let (a, b) = (a.min(b), a.max(b));
            let mut got = Vec::new();
            runs(|w| v[w], a, b, |x, y| got.push((x, y)));
            let mut plain: Vec<(u64, u64)> = Vec::new();
            for p in a..b {
                if v[(p / 64) as usize] >> (p % 64) & 1 != 0 {
                    match plain.last_mut() {
                        Some(l) if l.1 == p => l.1 = p + 1,
                        _ => plain.push((p, p + 1)),
                    }
                }
            }
            assert_eq!(got, plain, "{v:x?} {a}..{b}");
        }
    }

    /// A page goes once, then again only after the CPU wrote it, seen at the next submission.
    #[test]
    fn once_until_written() {
        let (mut v, mut m) = (Pages::of(4096), Fake::default());
        assert_eq!(want(&mut v, &mut m, at(10) + 100, 5000), [(at(10), 2 * PAGE)]);
        assert_eq!(want(&mut v, &mut m, at(10), 2 * PAGE), []);
        m.set(11, 0, 1);
        assert_eq!(want(&mut v, &mut m, at(10), 2 * PAGE), [], "looked at once a submission");
        v.submission(&mut m);
        assert_eq!(want(&mut v, &mut m, at(10), 2 * PAGE), [(at(11), PAGE)]);
        v.submission(&mut m);
        assert_eq!(want(&mut v, &mut m, at(10), 2 * PAGE), []);
    }

    /// A write to a page of a window looked at for another range is not lost.
    #[test]
    fn a_window_keeps_what_it_found() {
        let (mut v, mut m) = (Pages::of(4096), Fake::default());
        want(&mut v, &mut m, at(0), 256 * PAGE);
        v.submission(&mut m);
        m.set(3, 0, 1);
        m.set(200, 0, 1);
        assert_eq!(want(&mut v, &mut m, at(3), PAGE), [(at(3), PAGE)]);
        assert_eq!(want(&mut v, &mut m, at(199), 3 * PAGE), [(at(200), PAGE)]);
        assert_eq!(m.looks.len(), 2, "one look a window and submission");
    }

    /// Of a page the builder's GPU wrote the words the CPU wrote last go, once it writes there; results
    /// of the other renderer's landing there alone bring nothing.
    #[test]
    fn the_gpus_words_stay() {
        let (mut v, mut m) = (Pages::of(4096), Fake::default());
        want(&mut v, &mut m, at(20), 4 * PAGE);
        wrote(&mut v, &mut m, at(20) + 0xe10, 2 * PAGE);
        for _ in 0..3 {
            v.end_frame();
            v.submission(&mut m);
            assert_eq!(want(&mut v, &mut m, at(20), 4 * PAGE), []);
        }
        for k in 0..1000 {
            m.land(21, k, 7 + k as u32);
        }
        m.land(20, 900, 12);
        m.set(23, 1, 11);
        v.submission(&mut m);
        assert_eq!(want(&mut v, &mut m, at(20), 4 * PAGE), [(at(23), PAGE)]);
        assert_eq!((v.stats.own, v.stats.own_same, v.stats.own_runs), (2, 2, 0));
        // (The CPU writes one of the GPU's words: it goes; and those no result landed on, once the
        // other renderer is through the frame the GPU wrote there in.)
        m.set(21, 4, 1);
        m.land(21, 6, 13);
        v.submission(&mut m);
        assert_eq!(want(&mut v, &mut m, at(20), 4 * PAGE), [(at(21) + 16, 4)]);
        m.committed = 1;
        m.set(21, 5, 1);
        v.submission(&mut m);
        assert_eq!(want(&mut v, &mut m, at(20), 4 * PAGE), [(at(21) + 16, 8), (at(21) + 4000, 96)]);
        // (It writes there what stood there before: no word differs, but nothing landed.)
        m.set(21, 1001, 0);
        v.submission(&mut m);
        assert_eq!(want(&mut v, &mut m, at(20), 4 * PAGE), [(at(21) + 16, 8), (at(21) + 4000, 96)]);
        v.submission(&mut m);
        assert_eq!(want(&mut v, &mut m, at(20), 4 * PAGE), []);
    }

    /// Nothing mapped: needed until it is. A held page: left while the card has it, read through when
    /// the CPU wrote it before the hold.
    #[test]
    fn unmapped_and_held() {
        let (mut v, mut m) = (Pages::of(4096), Fake::default());
        m.unmapped.push(51);
        assert_eq!(want(&mut v, &mut m, at(50), 3 * PAGE), [(at(50), PAGE), (at(52), PAGE)]);
        // (Written by the GPU meanwhile, its words never kept: whole when it is mapped.)
        wrote(&mut v, &mut m, at(51), PAGE);
        m.committed = 1;
        m.unmapped.clear();
        assert_eq!(want(&mut v, &mut m, at(50), 3 * PAGE), [(at(51), PAGE)]);
        m.set(51, 2, 5);
        v.submission(&mut m);
        assert_eq!(want(&mut v, &mut m, at(50), 3 * PAGE), [(at(51), PAGE)]);
        want(&mut v, &mut m, at(60), PAGE);
        m.held.push(60);
        assert_eq!(want(&mut v, &mut m, at(60), PAGE), []);
        assert_eq!(v.stats.through, 0);
        v.submission(&mut m);
        m.set(60, 0, 1);
        assert_eq!(want(&mut v, &mut m, at(60), PAGE), [(at(60), PAGE)]);
        assert_eq!(v.stats.through, 1);
    }

    /// Where nothing can tell, every page goes again at each submission, of the GPU's the CPU's words.
    #[test]
    fn untold() {
        let (mut v, mut m) = (Pages::of(4096), Fake { dark: true, ..Default::default() });
        want(&mut v, &mut m, at(0), 4 * PAGE);
        wrote(&mut v, &mut m, at(1), PAGE);
        v.end_frame();
        v.submission(&mut m);
        m.committed = 1;
        for k in 3..1024 {
            m.land(1, k, 1);
        }
        m.set(1, 5, 2);
        assert_eq!(want(&mut v, &mut m, at(0), 4 * PAGE), [(at(0), PAGE + 12), (at(1) + 20, 4), (at(2), 2 * PAGE)]);
    }

    /// Ranges outside the span, or past its end, ask for what lies in it.
    #[test]
    fn clipped() {
        let (mut v, mut m) = (Pages::of(256), Fake::default());
        assert_eq!(want(&mut v, &mut m, SPAN_BASE - 4 * PAGE, 4 * PAGE), []);
        assert_eq!(want(&mut v, &mut m, at(254), 10 * PAGE), [(at(254), 2 * PAGE)]);
        assert_eq!(want(&mut v, &mut m, at(3), 0), []);
        wrote(&mut v, &mut m, at(255), 10 * PAGE);
        assert!(v.gpu_wrote(at(250), PAGE, |_, _| false), "the 64 KiB piece of page 255");
        assert!(!v.gpu_wrote(at(200), PAGE, |_, _| true));
        v.end_frame();
        assert!(!v.gpu_wrote(at(250), PAGE, |_, _| false));
        assert!(v.gpu_wrote(at(250), PAGE, |_, _| true));
    }

    /// A copy's parts: whole where all of it goes back, cut where a page does not or its source is of another kind.
    #[test]
    fn parts_of_a_move() {
        let all = |to: u64, n: u64, wanted: &[u64], card: &[u64]| {
            let mut v = Vec::new();
            parts(to, n, |p| wanted.contains(&p), |x, _| card.contains(&(x / PAGE)), &mut |x, k, c| v.push((x, k, c)));
            v
        };
        let (a, p) = (5 * PAGE + 16, PAGE);
        assert_eq!(all(a, 32, &[5], &[]), [(a, 32, false)]);
        assert_eq!(all(a, 32, &[4, 6], &[]), []);
        assert_eq!(all(a, 3 * p, &[5, 6, 7, 8], &[]), [(a, 3 * p, false)]);
        assert_eq!(all(a, 3 * p, &[5, 6, 7, 8], &[6]), [(a, p - 16, false), (6 * p, p, true), (7 * p, p + 16, false)]);
        assert_eq!(all(a, 3 * p, &[5, 8], &[8]), [(a, p - 16, false), (8 * p, 16, true)]);
    }

    /// The landings' words across pages, some of them kept.
    #[test]
    fn landings_are_noted() {
        let mut m = Words::new();
        m.insert(5, Kept::of(&[0; 1024]));
        m.insert(7, Kept::of(&[0; 1024]));
        note(&mut m, 4 * PAGE + 4088, 1, (1..=2 * 1024 + 4).map(|x| x as u32), |_| None);
        assert_eq!((m[&5].words[0], m[&5].words[1023]), (3, 1026));
        assert_eq!((m[&7].words[0], m[&7].words[1], m[&7].words[2]), (2051, 2052, 0));
        assert_eq!((m[&5].gpu, m[&7].gpu[0], m[&7].gpu[15]), ([u64::MAX; 16], 3, 0));
    }

    /// A result that stands in memory already, the CPU's own word carried by it: that goes all the
    /// same. One that says what was kept is the GPU's.
    #[test]
    fn a_result_like_the_cpus_word() {
        let (mut v, mut m) = (Pages::of(4096), Fake::default());
        want(&mut v, &mut m, at(30), PAGE);
        wrote(&mut v, &mut m, at(30), PAGE);
        v.end_frame();
        v.submission(&mut m);
        m.committed = 1;
        m.set(30, 4, 5);
        m.land(30, 4, 5);
        m.land(30, 5, 0);
        assert_eq!(want(&mut v, &mut m, at(30), PAGE), [(at(30), 20), (at(30) + 24, PAGE - 24)]);
    }

    /// Memory given out again: whole pages as if no GPU had written there, gone whole; of a page the
    /// block has a part of, that part's words, whatever stands there. The rest of it stays the GPU's.
    #[test]
    fn given_out_again() {
        let (mut v, mut m) = (Pages::of(4096), Fake::default());
        want(&mut v, &mut m, at(40), 8 * PAGE);
        wrote(&mut v, &mut m, at(40), 8 * PAGE);
        for p in 40..48 {
            for k in 0..1024 {
                m.land(p, k, 1);
            }
        }
        v.end_frame();
        m.committed = 1;
        v.submission(&mut m);
        assert_eq!(want(&mut v, &mut m, at(40), 8 * PAGE), []);
        // (The CPU writes the very values that stand there: nothing shows it.)
        m.give(&v, at(41) + 64, 3 * PAGE);
        m.set(41, 20, 1);
        m.set(42, 20, 1);
        m.set(44, 2, 1);
        m.set(46, 2, 1);
        assert_eq!(want(&mut v, &mut m, at(40), 8 * PAGE), [], "from the next submission on");
        v.submission(&mut m);
        assert_eq!(want(&mut v, &mut m, at(40), 8 * PAGE), [(at(41) + 64, 3 * PAGE)]);
        assert_eq!((v.stats.blocks, v.stats.afresh), (1, 2));
        v.submission(&mut m);
        assert_eq!(want(&mut v, &mut m, at(40), 8 * PAGE), []);
        // (A block no page of the GPU's lies in is not heard of; one within a page of its is.)
        m.give(&v, at(42), 2 * PAGE);
        assert!(m.given.is_empty());
        m.give(&v, at(47) + 8, 16);
        v.submission(&mut m);
        assert_eq!(want(&mut v, &mut m, at(40), 8 * PAGE), [(at(47) + 8, 16)]);
        // (Written by the GPU again in the same frame, by the same command: the GPU's again.)
        wrote(&mut v, &mut m, at(40), 8 * PAGE);
        m.give(&v, at(42), PAGE);
        v.submission(&mut m);
        wrote(&mut v, &mut m, at(40), 8 * PAGE);
        assert!(v.shared(at(42), 4));
    }

    /// Pages a program's range covers whole and nobody has written since they were given out: the GPU's and
    /// kept, and the card is given nothing of them. One written before, or covered in part, goes as any.
    #[test]
    fn nobody_wrote_there() {
        let (mut v, mut m) = (Pages::of(4096), Fake { frames: true, ..Default::default() });
        want(&mut v, &mut m, at(100), 8 * PAGE);
        let mut take = |v: &mut Pages, m: &mut Fake, a: u64, n: u64| {
            let mut out = Copies::default();
            v.want_to_write(m, 0, a, n, &mut out);
            v.found(&mut out);
            let mut all: Vec<(u64, u64)> = out.kept.iter().map(|x| (x.0, 4 * x.3 as u64)).chain(out.runs.iter().copied()).collect();
            all.sort_unstable();
            all
        };
        // (Never given out: the CPU may have written any of it.)
        assert_eq!((take(&mut v, &mut m, at(200), PAGE), v.stats.bare), (vec![(at(200), PAGE)], 0));
        m.give(&v, at(100), 8 * PAGE);
        m.set(102, 3, 7);
        v.submission(&mut m);
        assert_eq!(take(&mut v, &mut m, at(100) + 16, 8 * PAGE - 16), [(at(100), PAGE), (at(102), PAGE)]);
        assert_eq!((v.stats.kept, v.stats.bare, v.stats.strays), (9, 6, 0));
        // (A result that lands says nothing; a word of the CPU's goes, and is told of.)
        m.land(103, 5, 8);
        m.set(104, 5, 9);
        v.submission(&mut m);
        assert_eq!((want(&mut v, &mut m, at(100), 8 * PAGE), v.stats.strays), (vec![(at(104) + 20, 4)], 1));
        // (Given out again in part: that part's words, whatever stands there; the rest stays the GPU's.)
        m.give(&v, at(105) + 8, 16);
        v.submission(&mut m);
        assert_eq!(want(&mut v, &mut m, at(100), 8 * PAGE), [(at(105) + 8, 16)]);
        // (And whole: read before anybody writes it, it goes, dead words or not.)
        m.give(&v, at(100), 8 * PAGE);
        v.submission(&mut m);
        assert_eq!(want(&mut v, &mut m, at(100), 2 * PAGE), [(at(100), 2 * PAGE)]);
        assert_eq!((take(&mut v, &mut m, at(100), 8 * PAGE), v.stats.bare), (vec![], 14));
        // (Written after the look of its moment, before its words are kept: it goes after all.)
        m.give(&v, at(100), 8 * PAGE);
        v.submission(&mut m);
        want(&mut v, &mut m, at(110), PAGE);
        m.set(101, 7, 7);
        assert_eq!(take(&mut v, &mut m, at(100), 2 * PAGE), [(at(101), PAGE)]);
        assert_eq!((v.stats.bare, v.stats.strays), (15, 1));
        // (Memory not of that one use goes whole.)
        m.frames = false;
        m.give(&v, at(100), 8 * PAGE);
        v.submission(&mut m);
        assert_eq!(take(&mut v, &mut m, at(100), 2 * PAGE), [(at(100), PAGE), (at(101), PAGE)]);
    }

    /// The card against a model of what it must hold, word by word: the last writer's word, the CPU or
    /// the builder's GPU, whatever else lands in guest memory. Random writes of the CPU's (few values
    /// over and over, one word of the page new each time, as a frame's number among its constants;
    /// some while the builder is at work), commands that read and write ranges, results of the other
    /// renderer's landing on most words the GPU writes (the CPU's few values among them) and never on
    /// some (its lists differ), memory given out again in blocks of any size, frames and submissions.
    #[test]
    fn the_card_holds_the_last_writers_words() {
        model(false, false, false);
    }

    /// The same in the engine's frame memory, where a page nobody has written since it was given out is not
    /// brought over for a program that covers it whole: nothing is asked of its dead words.
    #[test]
    fn the_same_in_frame_memory() {
        model(false, false, true);
    }

    #[test]
    fn the_same_in_frame_memory_ahead() {
        model(false, true, true);
    }

    /// The same with a thread that looks ahead, which comes to it at any time: the builder's own looks
    /// and takes between its rounds, blocks beginning anew in either.
    #[test]
    fn the_same_looked_at_ahead() {
        model(false, true, false);
    }

    /// Without hearing of the memory given out again, the card keeps a result where the CPU wrote the
    /// very value another one had left: the model meets it.
    #[test]
    #[should_panic(expected = "failed: seed")]
    fn memory_given_out_unheard() {
        model(true, false, false);
    }

    /// A word the CPU writes twice in a page of the GPU's, a round between and one after: the newest
    /// goes. Nothing needed there for the builder to compare.
    #[test]
    fn found_ahead() {
        let (mut v, mut m) = (Pages::of(4096), Fake::default());
        want(&mut v, &mut m, at(20), 2 * PAGE);
        wrote(&mut v, &mut m, at(20), PAGE);
        v.end_frame();
        let s = v.state();
        m.set(20, 4, 1);
        m.set(21, 4, 1);
        s.round(&mut m, 2);
        m.set(20, 4, 2);
        m.set(20, 5, 3);
        s.round(&mut m, 3);
        assert!(!bit(&s.need, 20) && bit(&s.need, 21), "the GPU's page compared, the CPU's needed");
        v.moment(&mut m, 2);
        let looks = m.looks.len();
        let mut out = Copies::default();
        v.want(&mut m, at(20), PAGE, &mut out);
        v.found(&mut out);
        assert_eq!((out.runs.len(), &out.kept[..], out.words(&out.kept[0]), m.looks.len()), (0, &[(at(20) + 16, 0, 4, 2)][..], &[2, 3][..], looks));
        assert_eq!(want(&mut v, &mut m, at(20), 2 * PAGE), [(at(21), PAGE)]);
        // (Given out again, what lay ready for it is dropped with it; a window nobody named is not
        // looked at.)
        m.set(20, 6, 1);
        m.set(600, 0, 1);
        s.round(&mut m, 4);
        m.give(&v, at(20), PAGE);
        s.round(&mut m, 5);
        let mut out = Copies::default();
        v.found(&mut out);
        assert!(out.is_empty() && !v.shared(at(20), 4) && m.writes == [600]);
        assert_eq!(want(&mut v, &mut m, at(20), PAGE), [(at(20), PAGE)]);
        // (The range marked in this frame is the GPU's again where memory began anew since.)
        assert!(v.wrote(&mut m, at(20), PAGE) && !v.wrote(&mut m, at(20), PAGE));
        m.give(&v, at(20), PAGE);
        s.round(&mut m, 6);
        assert!(!v.shared(at(20), 4) && v.wrote(&mut m, at(20), PAGE) && v.shared(at(20), 4));
    }

    /// A window nobody named for long is not looked at ahead any more, and by the builder when one does.
    #[test]
    fn named_no_more() {
        let (mut v, mut m) = (Pages::of(4096), Fake::default());
        want(&mut v, &mut m, at(10), PAGE);
        let s = v.state();
        s.round(&mut m, 1 + NAMED);
        assert_eq!(m.looks.len(), 2);
        m.set(10, 0, 1);
        s.round(&mut m, 2 + NAMED);
        assert_eq!(m.looks.len(), 2);
        v.moment(&mut m, 2 + NAMED);
        assert_eq!((want(&mut v, &mut m, at(10), PAGE), m.looks.len()), (vec![(at(10), PAGE)], 3));
    }

    fn model(deaf: bool, ahead: bool, frames: bool) {
        const N: u64 = 600;
        let words = [0usize, 1, 2, 3, 511, 512, 900, 1023];
        type At = (u64, usize);
        struct World {
            m: Fake,
            st: Arc<State>,
            card: HashMap<At, u32>,
            /// What the card must hold; a word the CPU wrote since the submission began is not asked.
            truth: HashMap<At, u32>,
            late: HashSet<At>,
            /// The words the builder's GPU wrote whose result has not landed, with the frame; those
            /// where one did; those the CPU wrote over one that never did, the page not gone whole
            /// since; and those nothing is asked of until they are written again.
            waiting: HashMap<At, u32>,
            gpu: HashSet<At>,
            alone: HashSet<At>,
            unsure: HashSet<At>,
            /// The frame each page was last written by the GPU in (plus one).
            last: HashMap<u64, u32>,
            /// The blocks given out since the submission began, in words.
            given: Vec<(u64, u64)>,
            /// The pages the CPU wrote in since they were last given out whole, by the submission's begin; and
            /// since.
            by_cpu: HashSet<u64>,
            by_cpu_late: HashSet<u64>,
            fresh: u32,
        }
        impl World {
            fn in_given(&self, at: At) -> bool {
                let w = at.0 * 1024 + at.1 as u64;
                self.given.iter().any(|&(a, n)| w >= a && w < a + n)
            }
            /// Words [a, a + n) given out again, once the other renderer is through what the GPU wrote
            /// there: the CPU's, as they stand.
            fn give(&mut self, v: &Pages, a: u64, n: u64, all: &[usize], late: bool) -> bool {
                let inside = |at: &At| (a..a + n).contains(&(at.0 * 1024 + at.1 as u64));
                if self.waiting.iter().any(|(at, &f)| inside(at) && f > self.m.committed) {
                    return false;
                }
                self.m.give(v, SPAN_BASE + 4 * a, 4 * n);
                self.given.push((a, n));
                for p in a / 1024..=(a + n - 1) / 1024 {
                    for at in all.iter().map(|&k| (p, k)).filter(|at| inside(at)) {
                        self.waiting.remove(&at);
                        self.gpu.remove(&at);
                        self.alone.remove(&at);
                        self.unsure.remove(&at);
                        let v = self.m.get(at.0, at.1);
                        self.truth.insert(at, v);
                        if late {
                            self.late.insert(at);
                        }
                    }
                    if a <= p * 1024 && a + n >= (p + 1) * 1024 {
                        self.last.remove(&p);
                        self.by_cpu.remove(&p);
                        self.by_cpu_late.remove(&p);
                    }
                }
                true
            }
            /// The CPU writes a word of a page, and the page's word that is new each time.
            fn cpu(&mut self, at: At, few: u32, late: bool) {
                self.fresh += 1;
                // (The other renderer is through what the GPU wrote in the page: then the page's words
                // the CPU wrote last go with it.)
                let settled = !late && self.last.get(&at.0).is_none_or(|&f| f <= self.m.committed);
                for (at, v) in [(at, few), ((at.0, 700), self.fresh)] {
                    // (The game waits for the GPU before it writes over what it wrote.)
                    if self.waiting.get(&at).is_some_and(|&f| f > self.m.committed) {
                        continue;
                    }
                    if self.waiting.remove(&at).is_some() {
                        self.alone.insert(at);
                    }
                    // (The value last seen there, over a word only the builder's GPU wrote, in a page
                    // its GPU wrote in since; or the very value a result left there: nothing shows
                    // it, but in memory given out again.)
                    let bit = |b: &[u64; 16]| b[at.1 / 64] >> (at.1 % 64) & 1 != 0;
                    let (seen, landed) = self.m.kept.get(&at.0).map_or((None, false), |k| (Some(k.words[at.1]), bit(&k.gpu) && !bit(&k.fresh)));
                    let given = self.in_given(at);
                    let same = landed && seen == Some(v) && !given;
                    // (Or the value kept of a page the card was not given, unless the page is to begin anew for a
                    // block given out since it was taken over.)
                    let word = SPAN_BASE + 4 * (at.0 * 1024 + at.1 as u64);
                    let bare = self::bit(&self.st.bare, at.0) && !self.m.given.iter().any(|&(a, n)| (a..a + n).contains(&word));
                    let hidden = same || (!settled && self.alone.contains(&at) && seen == Some(v) && !given) || (bare && seen == Some(v));
                    self.m.set(at.0, at.1, v);
                    self.by_cpu_late.insert(at.0);
                    self.truth.insert(at, v);
                    // (Put back so after another value too, no look between.)
                    if same {
                        self.gpu.insert(at);
                    } else {
                        self.gpu.remove(&at);
                    }
                    if hidden {
                        self.unsure.insert(at);
                    } else {
                        self.unsure.remove(&at);
                    }
                    if late {
                        self.late.insert(at);
                    }
                }
                // (Words of the page only the builder's GPU wrote: the CPU's, as the other renderer
                // has them, where it was through the frame they were written in. Before that nothing
                // can tell, and nothing is asked.)
                let only: Vec<At> = self.waiting.keys().chain(&self.unsure).copied().filter(|x| x.0 == at.0 && !self.gpu.contains(x)).collect();
                for x in only {
                    if settled {
                        self.waiting.remove(&x);
                        self.unsure.remove(&x);
                        let v = self.m.get(x.0, x.1);
                        self.truth.insert(x, v);
                    } else {
                        self.unsure.insert(x);
                    }
                }
                if settled {
                    self.alone.retain(|x| x.0 != at.0);
                }
            }
            fn copy(&mut self, out: &mut Copies) {
                for &(s, len) in &out.runs {
                    for w in (s - SPAN_BASE) / 4..(s - SPAN_BASE + len) / 4 {
                        let at = (w / 1024, (w % 1024) as usize);
                        let v = self.m.get(at.0, at.1);
                        self.card.insert(at, v);
                    }
                }
                for run in &out.kept {
                    for (k, &x) in out.words(run).iter().enumerate() {
                        let w = (run.0 - SPAN_BASE) / 4 + k as u64;
                        self.card.insert((w / 1024, (w % 1024) as usize), x);
                    }
                }
                out.clear();
            }
        }
        let (mut asked, mut left, mut given, mut bare) = (0u64, 0u64, 0u64, 0u64);
        let all: Vec<usize> = words.iter().copied().chain([700]).collect();
        for seed in 1..=16u64 {
            let mut x = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let mut v = Pages::of(N as usize);
            let mut s = World { m: Fake { deaf, frames, ..Default::default() }, st: v.state(), card: HashMap::new(), truth: HashMap::new(), late: HashSet::new(), waiting: HashMap::new(), gpu: HashSet::new(), alone: HashSet::new(), unsure: HashSet::new(), last: HashMap::new(), given: Vec::new(), by_cpu: (0..N).collect(), by_cpu_late: HashSet::new(), fresh: 1000 };
            for step in 0..400 {
                for _ in 0..x.below(12) {
                    s.cpu((x.below(N), words[x.below(8) as usize]), x.below(3) as u32, false);
                }
                // A block given out again, and the CPU at work in it at once.
                for _ in 0..x.below(3) {
                    let a = 4 * x.below(N * 256 - 16);
                    let most = if x.below(3) == 0 { 8 } else { 4096 };
                    let n = (4 * (1 + x.below(most))).min(N * 1024 - a);
                    if s.give(&v, a, n, &all, false) {
                        given += 1;
                        for _ in 0..x.below(6) {
                            s.cpu(((a + x.below(n)) / 1024, words[x.below(8) as usize]), x.below(3) as u32, false);
                        }
                    }
                }
                // The other renderer comes through a frame, up to two behind: its results land, on
                // the words the GPU wrote (one in eight never).
                let frame = v.frame;
                if s.m.committed < frame && (frame - s.m.committed > 2 || x.below(3) == 0) {
                    let c = s.m.committed + 1;
                    let mut now: Vec<At> = s.waiting.iter().filter(|w| *w.1 <= c && (w.0.0 + w.0.1 as u64) % 8 != 0).map(|w| *w.0).collect();
                    now.sort_unstable();
                    for at in now {
                        s.waiting.remove(&at);
                        s.gpu.insert(at);
                        s.fresh += 1;
                        let v = if x.below(2) == 0 { x.below(3) as u32 } else { s.fresh };
                        s.m.land(at.0, at.1, v);
                    }
                    s.m.committed = c;
                }
                if x.below(5) == 0 {
                    v.end_frame();
                }
                // (Handed over: the thread ahead may come before the builder, or after.)
                let state = v.state();
                if ahead && x.below(2) == 0 {
                    state.round(&mut s.m, v.sub + 1);
                }
                v.submission(&mut s.m);
                s.late.clear();
                s.given.clear();
                let late = std::mem::take(&mut s.by_cpu_late);
                s.by_cpu.extend(late);
                for _ in 0..1 + x.below(3) {
                    // A command: a range of words it reads and may write; the game's other threads
                    // write meanwhile, in the range too.
                    let a = x.below(N * 1024 - 64);
                    let most = if x.below(4) == 0 { 40 * 1024 } else { 48 };
                    let n = (1 + x.below(most)).min(N * 1024 - a);
                    let mut busy = |s: &mut World, v: &Pages, x: &mut Rng| {
                        if ahead && x.below(3) == 0 {
                            state.round(&mut s.m, v.sub);
                        }
                        if x.below(4) == 0 {
                            let g = 4 * ((a + x.below(n)) / 4);
                            let most = (N * 1024 - g) / 4;
                            s.give(v, g, 4 * (1 + x.below(2048.min(most))), &all, true);
                        }
                        for _ in 0..x.below(3) {
                            let w = a + x.below(n);
                            s.cpu((w / 1024, words[x.below(8) as usize]), x.below(3) as u32, true);
                        }
                    };
                    let mut out = Copies::default();
                    busy(&mut s, &v, &mut x);
                    let pages = a / 1024..=(a + n - 1) / 1024;
                    let was: Vec<bool> = pages.clone().map(|p| bit(&state.bare, p)).collect();
                    // (What it writes marked at once, as a program's, or only after.)
                    let first = x.below(2) == 0;
                    if first && x.below(2) == 0 {
                        v.want_to_write(&mut s.m, 0, SPAN_BASE + 4 * a, 4 * n, &mut out);
                    } else if first {
                        // (As several ranges that touch or overlap, taken over together, as a section's.)
                        let cut = a + x.below(n);
                        let l = [(a, cut - a + x.below(3000).min(a + n - cut)), (cut, a + n - cut), (a + n - 1, 1)].map(|(a, n)| (0, SPAN_BASE + 4 * a, 4 * n));
                        v.want_to_write_all(&mut s.m, &l, &mut out, &mut |_| ());
                    } else {
                        v.want(&mut s.m, SPAN_BASE + 4 * a, 4 * n, &mut out);
                    }
                    // (Not brought over: nothing is asked of their words until somebody writes them.)
                    for (p, _) in pages.zip(was).filter(|(p, was)| !was && bit(&state.bare, *p)) {
                        assert!(!s.by_cpu.contains(&p) && !s.by_cpu_late.contains(&p), "seed {seed} step {step}: page {p} not brought over, which the CPU wrote in");
                        bare += 1;
                        all.iter().for_each(|&k| _ = s.unsure.insert((p, k)));
                    }
                    busy(&mut s, &v, &mut x);
                    v.found(&mut out);
                    s.copy(&mut out);
                    for w in a..a + n {
                        let at = (w / 1024, (w % 1024) as usize);
                        let Some(t) = s.truth.get(&at) else { continue };
                        if s.late.contains(&at) || s.unsure.contains(&at) {
                            left += 1;
                            continue;
                        }
                        asked += 1;
                        assert_eq!(s.card.get(&at), Some(t), "seed {seed} step {step}: page {} word {}", at.0, at.1);
                    }
                    if first || x.below(2) == 0 {
                        busy(&mut s, &v, &mut x);
                        if !first {
                            v.wrote(&mut s.m, SPAN_BASE + 4 * a, 4 * n);
                        }
                        busy(&mut s, &v, &mut x);
                        v.found(&mut out);
                        s.copy(&mut out);
                        for p in a / 1024..=(a + n - 1) / 1024 {
                            s.last.insert(p, v.frame + 1);
                        }
                        // (It writes some of what it may, not what the CPU writes just then, nor in
                        // memory given out since it was submitted. In a page where the CPU writes just
                        // then nobody can tell the order later.)
                        let busy_pages: HashSet<u64> = s.late.iter().map(|x| x.0).collect();
                        for w in a..a + n {
                            let at = (w / 1024, (w % 1024) as usize);
                            if words.contains(&at.1) && x.below(3) == 0 && !s.late.contains(&at) && !s.in_given(at) {
                                s.fresh += 1;
                                s.card.insert(at, s.fresh);
                                s.truth.insert(at, s.fresh);
                                s.waiting.insert(at, v.frame + 1);
                                s.alone.remove(&at);
                                if busy_pages.contains(&at.0) {
                                    s.unsure.insert(at);
                                } else {
                                    s.unsure.remove(&at);
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(asked > 100_000 && left < asked / if frames { 1 } else { 4 } && given > 3000, "{asked} words asked, {left} left out, {given} blocks given out");
        assert!(frames == (bare > 500), "{bare} pages not brought over");
    }
}
