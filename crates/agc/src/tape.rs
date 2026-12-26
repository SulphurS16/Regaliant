//! The engine's commands as it records them.
//!
//! The port's own versions of Sony's graphics functions put each command here as the engine calls
//! them: in the engine's thread and order, typed (registers set, a draw, a wait), beside the address
//! the command takes in its command buffer. The addresses keep what the engine relies on: the
//! submission names ranges of its buffers, a call names another range, the patch functions name a
//! command by the address its writer returned, and a conditional block is counted in dwords.
//!
//! When a range is submitted, its commands go into a [`Snapshot`] (with the ranges it calls and
//! jumps to), and the renderer takes the snapshot instead of reading the buffer back. They are not
//! copied: what a segment holds by then is shared with the snapshot and never changed again, a later
//! patch of it makes a copy of its own. The game may then write the buffer again at once.
//!
//! Lists live in segments: the commands written one after another into one piece of memory. A
//! writer that starts elsewhere starts a segment there, which ends any older one it writes over.
//!
//! The engine's job threads write some 60,000 commands a frame through here, and the job that sets a
//! frame's pace is among them: nothing here is shared between threads but a segment's own lock and,
//! when a segment begins, the index. (With one counter for all of them a command took 172 ns with
//! eight threads writing and 19 with one, 2026-12-20.)

use parking_lot::Mutex;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Register spaces, as the command processor knows them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Space {
    Sh,
    Context,
    Uconfig,
    Config,
}

/// Words of an entry: a span of its run's pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Span {
    pub start: u32,
    pub len: u32,
}

impl Span {
    pub fn of<'a>(&self, pool: &'a [u32]) -> &'a [u32] {
        pool.get(self.start as usize..(self.start + self.len) as usize).unwrap_or(&[])
    }
}

/// What a command asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// Registers from `reg` on set to the words, one each. `filled`: the title writes the values
    /// into the command after the call (a range reserved without values), so they are taken from
    /// the command once the list is submitted. `index`: the `*_INDEX` form.
    Set { space: Space, reg: u32, words: Span, filled: bool, index: bool },
    /// {register, value} pairs the title keeps in its own memory at `addr` (its `Set*Indirect`
    /// calls), `n` of them, as the command processor reads them where the console runs the command.
    Pairs { space: Space, n: u32, addr: u64 },
    /// The same with the pairs among its words, as they were when it was put here (the library's lists of registers, `render::registers` in the runtime).
    Regs { space: Space, words: Span },
    /// The registers of a set of drawing programs bound together, kept once for all who bind them (`bound_set`): how many pairs of the context's, the uconfig's and the SH registers, a number that stands
    /// for these very pairs, then they.
    Bound(&'static [u32]),
    /// The context registers back to their cleared values.
    ClearState,
    IndexBase(u64),
    IndexSize(u32),
    Instances(u32),
    /// A base for indirect arguments: 1 draws, 2 dispatches.
    Base { index: u32, addr: u64 },
    /// (`leaves`: the results it leaves for the processor, `build::leaves`; 0 none.)
    Dispatch { groups: [u32; 3], initiator: u32, leaves: u32 },
    /// An indirect dispatch: its arguments at `addr` (compute queues name them: `own`), else at the
    /// dispatch base plus `offset`.
    DispatchIndirect { own: bool, offset: u32, addr: u64, initiator: u32 },
    /// A direct draw of `count` vertices or indices; its words the index buffer (low, high) and its
    /// size where the draw sets them itself (its indexed form with an address), else none.
    Draw { kind: u8, count: u32, offset: u32, initiator: u32, words: Span },
    /// An indirect draw, with the words the executor reads it from (offset, ..., initiator).
    DrawIndirect { kind: u32, words: Span },
    /// Another range of commands run here (`chain`: and nothing after it in this one).
    Call { addr: u64, dwords: u32, chain: bool },
    /// Synchronization and memory work in order: waits, label writes, events, cache actions,
    /// copies, conditional blocks, as the words the executor takes them in (its form of them until
    /// the renderer's own marks replace them).
    Effect { op: u32, words: Span },
    /// The port's own driver operations: flips, waits for the display, markers, the branch.
    Private { op: u32, words: Span },
    /// Nothing to do: a data command (labels and the title's reserved space live in its words).
    Nop,
}

/// The port's own operations a submission is asked about by themselves: the flip and the branch.
pub const FLIP: u32 = 1;

/// The engine's graphics queue among those submissions name; its other queues only compute.
pub const GRAPHICS: u32 = u32::MAX;
pub const BRANCH: u32 = 8;
/// A compute queue's reset (its SH registers cleared) and the context state operation (0 clear, 1
/// push, 2 pop, 3 push and clear), as the library's writers number them.
pub const ACB_RESET: u32 = 11;
pub const CONTEXT_STATE: u32 = 12;
/// The renderer's own clears, in place of the linked library's passes (which clear a target through
/// its compression data or as plain memory): a colour target's [base lo, hi, width, height, first
/// slice, last slice, first level, last level, r, g, b, a (floats), its CB_COLOR_INFO], a depth target's [base lo, hi,
/// width, height, first slice, last slice, first level, last level, parts (1 depth, 2 stencil), depth
/// (a float), stencil].
pub const CLEAR_COLOR: u32 = 14;
pub const CLEAR_DEPTH: u32 = 15;

/// `Op::Bound`'s words before the pairs.
pub const BOUND: usize = 5;

/// What `Op::Bound`'s words hold: the number that stands for them, and the pairs of the context's, the uconfig's and the SH registers.
#[inline]
pub fn bound(w: &[u32]) -> Option<(u64, [&[u32]; 3])> {
    let (head, l) = w.split_at_checked(BOUND)?;
    let (cx, l) = l.split_at_checked(2 * head[0] as usize)?;
    let (uc, l) = l.split_at_checked(2 * head[1] as usize)?;
    Some((head[3] as u64 | (head[4] as u64) << 32, [cx, uc, l.get(..2 * head[2] as usize)?]))
}

/// The words of `Op::Bound` for these pairs (of the context's, the uconfig's and the SH registers), the same for all that ask for the same: they stay for good (a few thousand in a game, half a
/// kilobyte each). (Written out with every draw until 2026-12-25: a megabyte a frame that no processor had in its cache.)
pub fn bound_set(context: &[u32], uconfig: &[u32], sh: &[u32]) -> &'static [u32] {
    static SETS: Mutex<BTreeMap<u64, Vec<&'static [u32]>>> = Mutex::new(BTreeMap::new());
    static NUMBER: AtomicU64 = AtomicU64::new(0);
    let hash = [context, uconfig, sh].iter().flat_map(|l| l.iter()).fold(0xcbf2_9ce4_8422_2325u64, |h, &w| (h ^ w as u64).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(23));
    let mut g = SETS.lock();
    let l = g.entry(hash).or_default();
    if let Some(s) = l.iter().find(|s| bound(s).is_some_and(|(_, x)| x == [context, uconfig, sh])) {
        return s;
    }
    let n = NUMBER.fetch_add(1, Ordering::Relaxed) + 1;
    let mut w = vec![context.len() as u32 / 2, uconfig.len() as u32 / 2, sh.len() as u32 / 2, n as u32, (n >> 32) as u32];
    [context, uconfig, sh].iter().for_each(|x| w.extend_from_slice(&x[..x.len() & !1]));
    let s: &'static [u32] = Box::leak(w.into_boxed_slice());
    l.push(s);
    s
}

impl Op {
    fn span_mut(&mut self) -> Option<&mut Span> {
        match self {
            Op::Set { words, .. } | Op::Regs { words, .. } | Op::Draw { words, .. } | Op::DrawIndirect { words, .. } | Op::Effect { words, .. } | Op::Private { words, .. } => Some(words),
            _ => None,
        }
    }
    pub fn span(&self) -> Option<Span> {
        match self {
            Op::Set { words, .. } | Op::Regs { words, .. } | Op::Draw { words, .. } | Op::DrawIndirect { words, .. } | Op::Effect { words, .. } | Op::Private { words, .. } => Some(*words),
            _ => None,
        }
    }
    /// Found in a run without going through all of it (`Run::noted`).
    fn noted(&self) -> bool {
        matches!(self, Op::Call { .. } | Op::Private { op: FLIP | BRANCH, .. })
    }
    /// Its words are values the title keeps in its own memory: where, and how many (its command at `at`).
    pub fn titles(&self, at: u64) -> Option<(u64, u32)> {
        match *self {
            Op::Pairs { addr, n, .. } => Some((addr, 2 * n)),
            Op::Set { filled: true, words, .. } => Some((at + 8, words.len)),
            _ => None,
        }
    }
}

/// A command with the place it takes in its buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub at: u64,
    pub dwords: u32,
    pub op: Op,
}

impl Entry {
    pub fn end(&self) -> u64 {
        self.at + 4 * self.dwords as u64
    }
}

/// Counters for the status report: entries put, segments begun, puts that went the slow way,
/// patches, patches that found no entry, patches that went the slow way, patches of commands a
/// submission had taken already (the run copied first where one still holds it), segments let go (`frame_over`), registers that came late (`late`).
static COUNTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
/// Segments a submission asked for again, by how many frames after the time before: up to 2, 8, 30, 120, 600, more.
static AGAIN: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

fn count(i: usize) {
    count_by(i, 1);
}

fn count_by(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Ordering::Relaxed);
}

thread_local! {
    /// This thread's entries put and patches since it last told `COUNTS`.
    static TALLY: [Cell<u32>; 2] = const { [const { Cell::new(0) }; 2] };
}

/// `count` of the two that every command raises: told every 1,024.
fn tally(i: usize, of: usize) {
    const EACH: u32 = 1024;
    TALLY.with(|t| {
        let n = t[i].get() + 1;
        if n < EACH {
            t[i].set(n);
        } else {
            t[i].set(0);
            COUNTS[of].fetch_add(EACH as u64, Ordering::Relaxed);
        }
    });
}

/// Room for a run's entries and words, by size, and how much of each is kept: what a run outgrew or left is
/// the next one's, so that none begins with fresh pages of the system's.
const ROOMS: [(usize, usize, usize); 4] = [(32, 512, 1024), (128, 2048, 512), (512, 8192, 256), (PIECE, WORDS, 512)];
/// A run goes no further than so many commands or words: the next begins, and none is copied for having grown large. (With the registers among the words, 2026-12-25, a pass's list came to
/// some megabytes, copied at every doubling and in fresh pages of the system's each time.)
const PIECE: usize = 1024;
const WORDS: usize = 32768;
type Room = (Vec<Entry>, Vec<u32>);
static SPARE: [Mutex<Vec<Room>>; ROOMS.len()] = [const { Mutex::new(Vec::new()) }; ROOMS.len()];

fn room(entries: usize, words: usize) -> Room {
    match ROOMS.iter().position(|r| r.0 >= entries && r.1 >= words) {
        Some(k) => SPARE[k].lock().pop().unwrap_or_else(|| (Vec::with_capacity(ROOMS[k].0), Vec::with_capacity(ROOMS[k].1))),
        None => (Vec::with_capacity(entries.next_power_of_two()), Vec::with_capacity(words.next_power_of_two())),
    }
}

fn give_back((mut e, mut w): Room) {
    let Some(k) = ROOMS.iter().position(|r| r.0 == e.capacity() && r.1 == w.capacity()) else { return };
    e.clear();
    w.clear();
    let mut g = SPARE[k].lock();
    if g.len() < ROOMS[k].2 {
        g.push((e, w));
    }
}

/// The line at `p` is written soon.
#[inline(always)]
fn soon<T>(p: *const T) {
    // SAFETY: a hint, of any address.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_ET0 }>(p as *const i8);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = p;
}

/// Commands written one after another, and the words they hold.
#[derive(Default, Debug)]
struct Run {
    entries: Vec<Entry>,
    pool: Vec<u32>,
    /// Those of them a submission asks for by themselves (`Op::noted`).
    noted: Vec<u32>,
    /// Those whose values it has to read in the title's memory (`Op::titles`): looked for among all of them, half a millisecond of every frame of the thread that submits went into it.
    asks: Vec<u32>,
}

impl Run {
    #[inline]
    fn push(&mut self, mut e: Entry, words: &[u32]) {
        if self.entries.len() == self.entries.capacity() || self.pool.capacity() - self.pool.len() < words.len() {
            self.grow(words.len());
        }
        if let Some(sp) = e.op.span_mut() {
            *sp = self.keep(words);
        }
        if e.op.noted() {
            self.noted.push(self.entries.len() as u32);
        }
        if e.op.titles(0).is_some() {
            self.asks.push(self.entries.len() as u32);
        }
        self.entries.push(e);
        // (What comes next is written where another processor read last: asked for ahead, a sixth of a pass's job went into waiting for it, 2026-12-25.)
        soon(self.entries.as_ptr().wrapping_add(self.entries.len() + 5));
        soon(self.pool.as_ptr().wrapping_add(self.pool.len() + 40));
    }

    /// `words` in the pool. (The common sizes inline, without the library's copy of any size.)
    #[inline]
    fn keep(&mut self, words: &[u32]) -> Span {
        let sp = Span { start: self.pool.len() as u32, len: words.len() as u32 };
        match *words {
            [] => {}
            [a] => self.pool.push(a),
            [a, b] => self.pool.extend_from_slice(&[a, b]),
            [a, b, c, d] => self.pool.extend_from_slice(&[a, b, c, d]),
            _ => self.pool.extend_from_slice(words),
        }
        sp
    }

    /// Room for one more entry and `words` more words, with the next size of it.
    #[cold]
    fn grow(&mut self, words: usize) {
        let (n, k) = (self.entries.len(), self.pool.len());
        let (mut e, mut w) = room(if n == self.entries.capacity() { n + 1 } else { n }, k + words);
        e.extend_from_slice(&self.entries);
        w.extend_from_slice(&self.pool);
        give_back((std::mem::replace(&mut self.entries, e), std::mem::replace(&mut self.pool, w)));
    }

    fn words(&self, e: &Entry) -> &[u32] {
        match e.op {
            Op::Bound(w) => w,
            _ => e.op.span().map_or(&[], |s| s.of(&self.pool)),
        }
    }
}

impl Clone for Run {
    fn clone(&self) -> Run {
        let (mut e, mut w) = room(self.entries.len(), self.pool.len());
        e.extend_from_slice(&self.entries);
        w.extend_from_slice(&self.pool);
        Run { entries: e, pool: w, noted: self.noted.clone(), asks: self.asks.clone() }
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        give_back((std::mem::take(&mut self.entries), std::mem::take(&mut self.pool)));
    }
}

struct Seg {
    start: u64,
    /// The first address past the last entry.
    end: u64,
    /// The runs before the open one, how many commands of each still stand (one at least), and whether a submission took it (else it only came to its size, `PIECE`).
    taken: Vec<(Arc<Run>, usize, bool)>,
    /// Those since.
    open: Run,
    /// The frame (`FRAMES`) in which it was begun or a submission asked for it last.
    used: u64,
    /// So many commands lay here when its runs were cut to their size (`Seg::fit`).
    fitted: usize,
}

impl Seg {
    /// The entry at `at`: its run (`taken.len()`: the open one) and its place there.
    fn find(&self, at: u64) -> Option<(usize, usize)> {
        let o = &self.open.entries;
        if o.first().is_some_and(|f| at >= f.at) {
            // (Nearly every patch names one of the last few.)
            let from = o.len().saturating_sub(8);
            if at >= o[from].at {
                return o[from..].iter().position(|e| e.at == at).map(|k| (self.taken.len(), from + k));
            }
            return o[..from].binary_search_by_key(&at, |e| e.at).ok().map(|k| (self.taken.len(), k));
        }
        let p = self.taken.partition_point(|x| x.0.entries[0].at <= at).checked_sub(1)?;
        let (r, n, _) = &self.taken[p];
        r.entries[..*n].binary_search_by_key(&at, |e| e.at).ok().map(|k| (p, k))
    }

    /// Puts a command behind the others.
    #[inline]
    fn push(&mut self, e: Entry, words: &[u32]) {
        if self.open.entries.len() >= PIECE || self.open.pool.len() + words.len() > WORDS && !self.open.entries.is_empty() {
            self.turn(false);
        }
        self.open.push(e, words);
    }

    /// The open run is closed, the next begins with nothing.
    #[cold]
    fn turn(&mut self, taken: bool) {
        let r = std::mem::take(&mut self.open);
        let n = r.entries.len();
        self.taken.push((Arc::new(r), n, taken));
    }

    fn len(&self) -> usize {
        self.open.entries.len() + self.taken.iter().map(|t| t.1).sum::<usize>()
    }

    /// Its runs with no more room than they need. (A list written once keeps what its last run had to spare for as long as the engine has it: 800 MiB of lists outside the passing memory after a few
    /// areas, 2026-12-25.)
    fn fit(&mut self) {
        self.fitted = self.len();
        let cut = |r: &mut Run| {
            if r.entries.capacity() > r.entries.len() + r.entries.len() / 8 {
                r.entries = r.entries.as_slice().to_vec();
            }
            if r.pool.capacity() > r.pool.len() + r.pool.len() / 8 {
                r.pool = r.pool.as_slice().to_vec();
            }
        };
        cut(&mut self.open);
        // (One a submission still holds: with the next look.)
        self.taken.iter_mut().for_each(|t| match Arc::get_mut(&mut t.0) {
            Some(r) => cut(r),
            None => self.fitted = usize::MAX,
        });
    }

    /// The run `part` to change: one a submission still holds is copied first.
    fn run(&mut self, part: usize) -> &mut Run {
        if part == self.taken.len() {
            return &mut self.open;
        }
        count(6);
        Arc::make_mut(&mut self.taken[part].0)
    }

    /// Entries at `at` and past it go: another writer wrote over them.
    fn cut(&mut self, at: u64) {
        let k = self.open.entries.partition_point(|e| e.at < at);
        self.open.entries.truncate(k);
        self.open.noted.retain(|&i| (i as usize) < k);
        self.open.asks.retain(|&i| (i as usize) < k);
        if k == 0 {
            while let Some((r, n, _)) = self.taken.last_mut() {
                *n = r.entries[..*n].partition_point(|e| e.at < at);
                if *n > 0 {
                    break;
                }
                self.taken.pop();
            }
        }
        let last = self.open.entries.last().or_else(|| self.taken.last().map(|(r, n, _)| &r.entries[*n - 1]));
        self.end = last.map_or(self.start, |e| e.end()).min(at).max(self.start);
    }
}

type SegRef = Arc<Mutex<Seg>>;

/// Frames of the engine's that are over (`frame_over`).
static FRAMES: AtomicU64 = AtomicU64::new(0);
/// So many frames after a submission asked for them last, commands in passing memory go. (The engine is two or three frames ahead of who counts them.)
const AGE: u64 = 4;
/// Commands elsewhere that nobody asked for in so many are cut to their size (`Seg::fit`).
const STILL: u64 = 30;
/// Those no submission ever asked for go after so many.
const NEVER_ASKED: u64 = 240;
/// So many segments are looked at a frame: all of them within a few, and nobody who writes waits long for the index.
const LOOKED_AT: usize = 1024;

/// Where the last look stopped, and the memory that passes.
static LOOK: Mutex<(u64, Vec<(u64, u64)>)> = Mutex::new((0, Vec::new()));

/// A frame of the engine's is over. Its lists of commands lie in memory that is written anew for later frames (`passing`: from, to), and what is kept
/// of them went only when the engine wrote over them: that memory goes round once in a hundred frames, and until 2026-12-23 the commands
/// of as many were kept, 1 GB in a fight (19,692 segments). Now they go some frames after their submission. Lists elsewhere stay: those are
/// written once and submitted again and again.
pub fn frame_over(passing: &[(u64, u64)]) {
    let now = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    let mut look = LOOK.lock();
    if look.1 != passing {
        look.1 = passing.to_vec();
    }
    // (Let go outside the index's lock.)
    let mut gone: Vec<(Vec<(Arc<Run>, usize, bool)>, Run)> = Vec::new();
    let mut index = INDEX.lock();
    let (mut old, mut last, mut n) = (Vec::new(), 0, 0);
    for (&at, s) in index.range(look.0..).take(LOOKED_AT) {
        (last, n) = (at, n + 1);
        let mut g = s.lock();
        let age = now.saturating_sub(g.used);
        if !passing.iter().any(|p| at >= p.0 && at < p.1) {
            if age > STILL && g.fitted != g.len() {
                g.fit();
            }
            continue;
        }
        if age > if g.open.entries.is_empty() { AGE } else { NEVER_ASKED } {
            // (A thread that wrote here last may still name it: with this end nothing continues it.)
            g.end = u64::MAX;
            gone.push((std::mem::take(&mut g.taken), std::mem::take(&mut g.open)));
            old.push(at);
        }
    }
    for at in &old {
        index.remove(at);
    }
    look.0 = if n < LOOKED_AT { 0 } else { last + 1 };
    drop(index);
    COUNTS[7].fetch_add(old.len() as u64, Ordering::Relaxed);
}

/// The segments by their first address; disjoint.
static INDEX: Mutex<BTreeMap<u64, SegRef>> = Mutex::new(BTreeMap::new());

struct Cur {
    cb: u64,
    seg: SegRef,
    /// The next segment's start when this one began: writing past it ends that one.
    limit: u64,
}

thread_local! {
    static CUR: RefCell<Option<Cur>> = const { RefCell::new(None) };
}

/// Puts a command the writer for the command buffer object `cb` wrote at `at` (`dwords` long),
/// its words (if its kind has any) given apart.
#[inline]
pub fn put(cb: u64, at: u64, dwords: u32, op: Op, words: &[u32]) {
    if at == 0 || dwords == 0 {
        return;
    }
    tally(0, 0);
    let e = Entry { at, dwords, op };
    let end = e.end();
    let fast = CUR.with(|c| {
        let c = c.borrow();
        let Some(cur) = c.as_ref() else { return false };
        if cur.cb != cb || end > cur.limit {
            return false;
        }
        let mut s = cur.seg.lock();
        if s.end != at {
            return false;
        }
        s.push(e, words);
        s.end = end;
        true
    });
    if !fast {
        put_elsewhere(cb, e, words);
    }
}

/// `put` where the thread did not write last.
#[cold]
fn put_elsewhere(cb: u64, e: Entry, words: &[u32]) {
    let (at, end) = (e.at, e.end());
    count(2);
    let mut index = INDEX.lock();
    // (A continuation of a segment another thread or object began, or this one's past its limit.)
    let prev = index.range(..=at).next_back().map(|(_, s)| s.clone());
    let seg = match prev {
        Some(s) if s.lock().end == at => s,
        Some(s) => {
            // Written over in the middle, or begun anew at its start.
            let mut g = s.lock();
            if g.start == at {
                // (A thread that wrote here last may still name it: with this end nothing continues it.)
                g.end = u64::MAX;
                drop(g);
                index.remove(&at);
            } else if g.end > at {
                g.cut(at);
            }
            new_seg(&mut index, at)
        }
        None => new_seg(&mut index, at),
    };
    // Segments this command writes over end, and the next one's start bounds this one's writer.
    let over: Vec<u64> = index.range(at + 1..end).map(|(&k, _)| k).collect();
    for k in over {
        if let Some(s) = index.remove(&k) {
            s.lock().end = u64::MAX;
        }
    }
    let limit = index.range(at + 1..).next().map_or(u64::MAX, |(&k, _)| k);
    {
        let mut s = seg.lock();
        s.push(e, words);
        s.end = end;
        s.used = FRAMES.load(Ordering::Relaxed);
    }
    drop(index);
    CUR.with(|c| *c.borrow_mut() = Some(Cur { cb, seg, limit }));
}

fn new_seg(index: &mut BTreeMap<u64, SegRef>, at: u64) -> SegRef {
    count(1);
    let s = Arc::new(Mutex::new(Seg { start: at, end: at, taken: Vec::new(), open: Run::default(), used: FRAMES.load(Ordering::Relaxed), fitted: 0 }));
    index.insert(at, s.clone());
    s
}

/// Changes the command at `at` (a patch function names it by the address its writer returned):
/// `f` gets the entry and its words. False when no command is kept there.
pub fn patch(at: u64, f: impl FnOnce(&mut Entry, &mut [u32])) -> bool {
    tally(1, 3);
    // (Nearly every patch names a command this thread has just written, in its segment: the
    // indexed draws merged into one command patch its count once a draw, ~200 million in a boot.)
    let mut f = Some(f);
    let done = CUR.with(|c| {
        let c = c.borrow();
        let Some(cur) = c.as_ref() else { return false };
        let mut s = cur.seg.lock();
        if at < s.start || at >= s.end {
            return false;
        }
        let Some((p, k)) = s.find(at) else { return false };
        change(&mut s, p, k, f.take().unwrap());
        true
    });
    if done {
        return true;
    }
    count(5);
    if let Some(seg) = seg_at(at) {
        let mut s = seg.lock();
        if let Some((p, k)) = s.find(at) {
            change(&mut s, p, k, f.take().unwrap());
            return true;
        }
    }
    count(4);
    false
}

/// `patch` for an entry that was found.
fn change(s: &mut Seg, p: usize, k: usize, f: impl FnOnce(&mut Entry, &mut [u32])) {
    if let Some(t) = s.taken.get(p) {
        if t.2 {
            return late(s, p, k, f);
        }
        return apply_patch(s.run(p), k, f);
    }
    apply_patch(&mut s.open, k, f);
}

/// The same for a command a submission has taken already.
///
/// The engine keeps a list of registers open and adds to it until it draws or dispatches; what comes in between stands behind the list's
/// command. So a list can grow after the submission it stands in, even once that is through (a few times in a run). The console's
/// graphics processor is a frame behind and sees the registers all the same. Here they go to the next submission of that queue, before
/// all else in it (`submitted`): nothing in the first one can have needed them, or the list would have been closed. (Until 2026-12-24
/// they were lost: a target bound so stayed the one before, and the particles' small map of heat haze was drawn into the picture's
/// corner, red.)
#[cold]
fn late(s: &mut Seg, p: usize, k: usize, f: impl FnOnce(&mut Entry, &mut [u32])) {
    let was = s.taken[p].0.entries[k];
    apply_patch(s.run(p), k, f);
    let now = s.taken[p].0.entries[k];
    if let (Op::Pairs { space, n, addr }, Op::Pairs { n: more, addr: same, .. }) = (was.op, now.op)
        && addr == same
        && more > n
    {
        let of = SUBMITTED.lock().iter().rev().find(|(_, l)| l.iter().any(|&(a, n)| (a..a + 4 * n as u64).contains(&was.at))).map(|x| x.0);
        if let Some(queue) = of {
            LATE.lock().push((queue, Entry { at: was.at, dwords: 0, op: Op::Pairs { space, n: more - n, addr: addr + 8 * n as u64 } }));
            return;
        }
    }
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 24 {
        gpu::say(1, &format!("commands: one changed after its submission: {:#x} {:x?} is {:x?}", was.at, was.op, now.op));
    }
}

/// The last submissions: queue, its ranges (address, dwords).
type Ranges = Vec<(u64, u32)>;
static SUBMITTED: Mutex<std::collections::VecDeque<(u32, Ranges)>> = Mutex::new(std::collections::VecDeque::new());
const SUBMITTED_KEPT: usize = 256;
/// Registers added to lists of submissions already taken, for the next submission of that queue.
static LATE: Mutex<Vec<(u32, Entry)>> = Mutex::new(Vec::new());

/// Command buffers that go on from where another was full: where each begins, that one's address and dwords.
static GOES_ON: Mutex<BTreeMap<u64, (u64, u32)>> = Mutex::new(BTreeMap::new());

/// What is submitted from `at` on has these commands before it (address, dwords), after `begins`.
pub fn goes_on(at: u64, before: (u64, u32)) {
    GOES_ON.lock().insert(at, before);
}

/// A command buffer begins in [at, at + bytes): what lay there is over, and nobody goes on with it. (Without a word of it a list was over only once a command came to lie at its very beginning. One that
/// ended where the new buffer begins, by chance, went on with that one's commands, and all of it went when its own beginning was written over.)
pub fn begins(at: u64, bytes: u64) {
    GOES_ON.lock().remove(&at);
    let mut index = INDEX.lock();
    if let Some((_, s)) = index.range(..at).next_back() {
        let mut g = s.lock();
        if g.end >= at {
            if g.end > at {
                g.cut(at);
            }
            g.end = u64::MAX;
        }
    }
    let over: Vec<u64> = index.range(at..at + bytes).map(|(&k, _)| k).collect();
    // (Let go outside the index's lock.)
    let gone: Vec<SegRef> = over.iter().filter_map(|k| index.remove(k)).inspect(|s| s.lock().end = u64::MAX).collect();
    drop(index);
    drop(gone);
}

/// `ranges` with those each goes on from in front of it.
fn whole(ranges: &[(u64, u32)]) -> Vec<(u64, u32)> {
    let g = GOES_ON.lock();
    let mut out = Vec::with_capacity(ranges.len());
    for r in ranges {
        let at = out.len();
        out.push(*r);
        // (None goes round in a circle: each begins in memory given out after the one before it was full. A bound all the same.)
        while let Some(b) = g.get(&out[at].0).filter(|_| out.len() - at < 1024) {
            out.insert(at, *b);
        }
    }
    out
}

/// `snapshot` of a submission to `queue`, with what came late for one before it (`late`) at its beginning.
pub fn submitted(queue: u32, ranges: &[(u64, u32)], read: &mut dyn FnMut(u64, &mut [u32]) -> bool) -> Snapshot {
    let ranges = &whole(ranges)[..];
    {
        let mut g = SUBMITTED.lock();
        while g.len() >= SUBMITTED_KEPT {
            g.pop_front();
        }
        g.push_back((queue, ranges.to_vec()));
    }
    let mut first = Vec::new();
    LATE.lock().retain(|(q, e)| {
        let theirs = *q == queue;
        first.extend(theirs.then_some(*e));
        !theirs
    });
    count_by(8, first.len() as u64);
    let at = Some(std::time::Instant::now());
    Snapshot { at, ..valued(commands_after(first, ranges), read) }
}

/// The segment that begins last at or before `at`.
fn seg_at(at: u64) -> Option<SegRef> {
    INDEX.lock().range(..=at).next_back().map(|(_, s)| s.clone())
}

fn apply_patch(r: &mut Run, k: usize, f: impl FnOnce(&mut Entry, &mut [u32])) {
    let Run { entries, pool, .. } = r;
    let e = &mut entries[k];
    let words: &mut [u32] = match e.op.span() {
        Some(sp) => pool.get_mut(sp.start as usize..(sp.start + sp.len) as usize).unwrap_or(&mut []),
        None => &mut [],
    };
    f(e, words);
}

/// `f` for this thread's last commands, the newest first, back to its last draw or dispatch, until it answers.
pub fn since_draw<T>(f: &mut dyn FnMut(&Entry, &[u32]) -> Option<T>) -> Option<T> {
    CUR.with(|c| {
        let c = c.borrow();
        let s = c.as_ref()?.seg.lock();
        for e in s.open.entries.iter().rev().take(400) {
            if matches!(e.op, Op::Draw { .. } | Op::DrawIndirect { .. } | Op::Dispatch { .. } | Op::DispatchIndirect { .. }) {
                return None;
            }
            if let Some(x) = f(e, s.open.words(e)) {
                return Some(x);
            }
        }
        None
    })
}

/// Replaces the command at `at` with `op` and its words (`dwords` its new length: a draw that grows
/// in place into one of several). False when none is kept there.
pub fn replace(at: u64, dwords: u32, op: Op, words: &[u32]) -> bool {
    let mine = CUR.with(|c| c.borrow().as_ref().map(|c| c.seg.clone())).filter(|s| {
        let s = s.lock();
        at >= s.start && at < s.end
    });
    let Some(seg) = mine.or_else(|| seg_at(at)) else { return false };
    let mut s = seg.lock();
    let Some((p, k)) = s.find(at) else { return false };
    let last = p == s.taken.len() && k + 1 == s.open.entries.len() || p + 1 == s.taken.len() && s.open.entries.is_empty() && k + 1 == s.taken[p].1;
    let r = s.run(p);
    if r.pool.capacity() - r.pool.len() < words.len() {
        r.grow(words.len());
    }
    let mut e = Entry { at, dwords, op };
    if let Some(sp) = e.op.span_mut() {
        *sp = r.keep(words);
    }
    if e.op.noted() && !r.noted.contains(&(k as u32)) {
        r.noted.push(k as u32);
        r.noted.sort_unstable();
    }
    if e.op.titles(0).is_some() && !r.asks.contains(&(k as u32)) {
        r.asks.push(k as u32);
        r.asks.sort_unstable();
    }
    r.entries[k] = e;
    if last {
        s.end = e.end();
    }
    true
}

/// For the status report.
pub fn status() -> String {
    let c = |i: usize| COUNTS[i].load(Ordering::Relaxed);
    let of = |r: &Run| r.entries.capacity() * size_of::<Entry>() + 4 * r.pool.capacity();
    let segs: Vec<SegRef> = INDEX.lock().values().cloned().collect();
    let passing = LOOK.lock().1.clone();
    let now = FRAMES.load(Ordering::Relaxed);
    let (mut bytes, mut stays) = (0, 0);
    // (Where the others lie, by 64 MiB: segments, bytes, those no submission asked for in the last 120 frames, the oldest's age.)
    let mut by: BTreeMap<u64, (u32, usize, usize, u64)> = BTreeMap::new();
    for s in &segs {
        let s = s.lock();
        let n = of(&s.open) + s.taken.iter().map(|r| of(&r.0)).sum::<usize>();
        bytes += n;
        if !passing.iter().any(|p| s.start >= p.0 && s.start < p.1) {
            stays += n;
            let (e, age) = (by.entry(s.start >> 26).or_default(), now.saturating_sub(s.used));
            *e = (e.0 + 1, e.1 + n, e.2 + if age > 120 { n } else { 0 }, e.3.max(age));
        }
    }
    let mb = |n: usize| n as f64 / (1 << 20) as f64;
    let mut by: Vec<_> = by.into_iter().collect();
    by.sort_by_key(|x| std::cmp::Reverse(x.1.1));
    let whose: Vec<String> = by.iter().take(8).map(|(a, (k, n, old, age))| format!("{:#x} {k} with {:.0} MiB, {:.0} of it not asked for in 120 frames, the oldest {age}", a << 26, mb(*n), mb(*old))).collect();
    let again: Vec<String> = AGAIN.iter().map(|a| a.load(Ordering::Relaxed).to_string()).collect();
    format!(
        "{} commands kept, {} segments begun, {} puts the slow way, {} patches ({} the slow way, {} found none, {} of commands submitted before, {} times registers that go to the next submission), {} segments let go after their frame, {} now with {:.1} MiB, {:.1} of them outside the memory that passes ({}); asked for again up to 2, 8, 30, 120, 600 and more frames later: {}",
        c(0),
        c(1),
        c(2),
        c(3),
        c(5),
        c(4),
        c(6),
        c(8),
        c(7),
        segs.len(),
        mb(bytes),
        mb(stays),
        whose.join("; "),
        again.join(", ")
    )
}

/// A stretch of a run.
#[derive(Debug)]
struct Part {
    run: Arc<Run>,
    from: usize,
    to: usize,
}

/// A range of commands as submitted.
#[derive(Default, Debug)]
pub struct List {
    pub addr: u64,
    pub dwords: u32,
    parts: Vec<Part>,
    /// The values the title keeps in its own memory (`Op::titles`), in the commands' order, where the
    /// snapshot was to read them.
    values: Vec<Span>,
    pool: Vec<u32>,
    /// Dwords of the range no kept command covers.
    pub gaps: u32,
}

impl List {
    pub fn len(&self) -> usize {
        self.parts.iter().map(|p| p.to - p.from).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// Its commands in order, each with its words: the title's own values where the snapshot read them
    /// (`snapshot`), else none for pairs and what the reserved registers were given (`commands`).
    pub fn iter(&self) -> Iter<'_> {
        Iter { list: self, next: 0, run: None, entries: [].iter(), value: 0 }
    }

    /// The command at `at`, as `iter` gives it.
    pub fn at(&self, at: u64) -> Option<(&Entry, &[u32])> {
        self.iter().find(|x| x.0.at >= at).filter(|x| x.0.at == at)
    }

    /// Those it calls, branches or flips with.
    fn noted(&self) -> impl Iterator<Item = (&Entry, &[u32])> {
        self.parts.iter().flat_map(|p| {
            let of = p.run.noted.iter().map(|&i| i as usize).filter(|i| (p.from..p.to).contains(i));
            of.map(|i| (&p.run.entries[i], p.run.words(&p.run.entries[i])))
        })
    }
}

/// A list's commands (`List::iter`).
#[derive(Clone)]
pub struct Iter<'a> {
    list: &'a List,
    /// The next stretch, the run gone through and what is left of it, and the title's values so far.
    next: usize,
    run: Option<&'a Run>,
    entries: std::slice::Iter<'a, Entry>,
    value: usize,
}

impl<'a> Iterator for Iter<'a> {
    type Item = (&'a Entry, &'a [u32]);

    #[inline]
    fn next(&mut self) -> Option<(&'a Entry, &'a [u32])> {
        loop {
            if let (Some(e), Some(r)) = (self.entries.next(), self.run) {
                if !self.list.values.is_empty() && e.op.titles(e.at).is_some() {
                    let sp = self.list.values.get(self.value).copied().unwrap_or_default();
                    self.value += 1;
                    return Some((e, sp.of(&self.list.pool)));
                }
                return Some((e, r.words(e)));
            }
            let p = self.list.parts.get(self.next)?;
            self.next += 1;
            (self.run, self.entries) = (Some(&*p.run), p.run.entries[p.from..p.to].iter());
        }
    }
}

/// A submission's commands as they were when it was submitted: its ranges' lists, and those of every
/// range they call, jump or branch to.
#[derive(Default, Debug)]
pub struct Snapshot {
    pub lists: Vec<List>,
    pub top: Vec<usize>,
    by: HashMap<(u64, u32), usize>,
    /// The values the title keeps in its own memory were read (`snapshot`).
    pub valued: bool,
    /// Those of them that could not be: (address, words).
    pub unread: Vec<(u64, u32)>,
    /// The submitter's mark (`build::Host::behind` gets it back).
    pub tag: u64,
    /// Which of the game's frames it is of, by the submitter's count (`build::Host::flipped`).
    pub frame: u64,
    /// When it was submitted.
    pub at: Option<std::time::Instant>,
}

impl Snapshot {
    /// The list of the range (`addr`, `dwords`) a command of this snapshot names.
    pub fn list(&self, addr: u64, dwords: u32) -> Option<&List> {
        self.by.get(&(addr, dwords)).map(|&i| &self.lists[i])
    }

    /// The index in `lists` of the range (`addr`, `dwords`) a command of this snapshot names.
    pub fn by_range(&self, addr: u64, dwords: u32) -> Option<usize> {
        self.by.get(&(addr, dwords)).copied()
    }

    /// One of its lists flips.
    pub fn flips(&self) -> bool {
        self.lists.iter().any(|l| l.noted().any(|x| matches!(x.0.op, Op::Private { op: FLIP, .. })))
    }
}

/// A register space as a number, and back.
fn space_number(s: Space) -> u32 {
    match s {
        Space::Sh => 0,
        Space::Context => 1,
        Space::Uconfig => 2,
        Space::Config => 3,
    }
}

fn space_of(n: u32) -> Option<Space> {
    [Space::Sh, Space::Context, Space::Uconfig, Space::Config].get(n as usize).copied()
}

impl Snapshot {
    /// Commands of the port's own, one after another, each with its words (`build::Host::around`).
    pub fn own(l: &[(Op, Vec<u32>)]) -> Snapshot {
        let mut run = Run::default();
        for (k, (op, w)) in l.iter().enumerate() {
            run.push(Entry { at: 4 * k as u64, dwords: 1, op: *op }, w);
        }
        let n = run.entries.len();
        let list = List { dwords: n as u32, parts: vec![Part { run: Arc::new(run), from: 0, to: n }], ..Default::default() };
        Snapshot { lists: vec![list], top: vec![0], valued: true, ..Default::default() }
    }

    /// The snapshot into bytes: every command with its words, the title's own values with them (`keep`).
    pub fn write(&self, o: &mut crate::keep::Out) {
        o.u32(self.lists.len() as u32);
        for l in &self.lists {
            o.u64(l.addr);
            o.u32(l.dwords);
            o.u32(l.gaps);
            o.u32(l.len() as u32);
            for (e, w) in l.iter() {
                o.u64(e.at);
                o.u32(e.dwords);
                let t: [u64; 5] = match e.op {
                    Op::Set { space, reg, filled, index, .. } => [0, space_number(space) as u64, reg as u64, filled as u64, index as u64],
                    Op::Pairs { space, n, addr } => [1, space_number(space) as u64, n as u64, addr, 0],
                    Op::Regs { space, .. } => [15, space_number(space) as u64, 0, 0, 0],
                    Op::Bound(_) => [16, 0, 0, 0, 0],
                    Op::ClearState => [2, 0, 0, 0, 0],
                    Op::IndexBase(a) => [3, a, 0, 0, 0],
                    Op::IndexSize(n) => [4, n as u64, 0, 0, 0],
                    Op::Instances(n) => [5, n as u64, 0, 0, 0],
                    Op::Base { index, addr } => [6, index as u64, addr, 0, 0],
                    Op::Dispatch { groups, initiator, leaves } => [7, groups[0] as u64, groups[1] as u64, groups[2] as u64, initiator as u64 | (leaves as u64) << 32],
                    Op::DispatchIndirect { own, offset, addr, initiator } => [8, own as u64, offset as u64, addr, initiator as u64],
                    Op::Draw { kind, count, offset, initiator, .. } => [9, kind as u64, count as u64, offset as u64, initiator as u64],
                    Op::DrawIndirect { kind, .. } => [10, kind as u64, 0, 0, 0],
                    Op::Call { addr, dwords, chain } => [11, addr, dwords as u64, chain as u64, 0],
                    Op::Effect { op, .. } => [12, op as u64, 0, 0, 0],
                    Op::Private { op, .. } => [13, op as u64, 0, 0, 0],
                    Op::Nop => [14, 0, 0, 0, 0],
                };
                for v in t {
                    o.u64(v);
                }
                o.words(w);
            }
        }
        o.u32(self.top.len() as u32);
        for &t in &self.top {
            o.u32(t as u32);
        }
    }

    /// `write`'s bytes back; None where they are not a snapshot.
    pub fn read(i: &mut crate::keep::In) -> Option<Snapshot> {
        let mut s = Snapshot { valued: true, ..Default::default() };
        for k in 0..i.u32()? as usize {
            let mut l = List { addr: i.u64()?, dwords: i.u32()?, gaps: i.u32()?, ..Default::default() };
            let n = i.u32()? as usize;
            let mut run = Run::default();
            for _ in 0..n {
                let (at, dwords) = (i.u64()?, i.u32()?);
                let mut t = [0u64; 5];
                for v in &mut t {
                    *v = i.u64()?;
                }
                let w = i.words()?;
                let words = Span::default();
                let op = match t[0] {
                    0 => Op::Set { space: space_of(t[1] as u32)?, reg: t[2] as u32, words, filled: t[3] != 0, index: t[4] != 0 },
                    1 => Op::Pairs { space: space_of(t[1] as u32)?, n: t[2] as u32, addr: t[3] },
                    2 => Op::ClearState,
                    3 => Op::IndexBase(t[1]),
                    4 => Op::IndexSize(t[1] as u32),
                    5 => Op::Instances(t[1] as u32),
                    6 => Op::Base { index: t[1] as u32, addr: t[2] },
                    7 => Op::Dispatch { groups: [t[1] as u32, t[2] as u32, t[3] as u32], initiator: t[4] as u32, leaves: (t[4] >> 32) as u32 },
                    8 => Op::DispatchIndirect { own: t[1] != 0, offset: t[2] as u32, addr: t[3], initiator: t[4] as u32 },
                    9 => Op::Draw { kind: t[1] as u8, count: t[2] as u32, offset: t[3] as u32, initiator: t[4] as u32, words },
                    10 => Op::DrawIndirect { kind: t[1] as u32, words },
                    11 => Op::Call { addr: t[1], dwords: t[2] as u32, chain: t[3] != 0 },
                    12 => Op::Effect { op: t[1] as u32, words },
                    13 => Op::Private { op: t[1] as u32, words },
                    14 => Op::Nop,
                    15 => Op::Regs { space: space_of(t[1] as u32)?, words },
                    16 => {
                        let (_, [context, uconfig, sh]) = bound(&w)?;
                        Op::Bound(bound_set(context, uconfig, sh))
                    }
                    _ => return None,
                };
                let e = Entry { at, dwords, op };
                run.push(e, &w);
                // (The title's own values lie apart, as `snapshot` leaves them.)
                if op.titles(at).is_some() {
                    l.values.push(Span { start: l.pool.len() as u32, len: w.len() as u32 });
                    l.pool.extend_from_slice(&w);
                }
            }
            s.by.insert((l.addr, l.dwords), k);
            if n > 0 {
                l.parts.push(Part { run: Arc::new(run), from: 0, to: n });
            }
            s.lists.push(l);
        }
        for _ in 0..i.u32()? {
            s.top.push(i.u32()? as usize);
        }
        s.top.iter().all(|&t| t < s.lists.len()).then_some(s)
    }
}

/// How deep calls are followed (the command processor's limit is lower).
const DEPTH: u32 = 8;

/// The submitted ranges' commands; `read` reads the title's memory for the values some commands keep
/// there (`Op::titles`), false where it can't.
pub fn snapshot(ranges: &[(u64, u32)], read: &mut dyn FnMut(u64, &mut [u32]) -> bool) -> Snapshot {
    valued(commands(ranges), read)
}

fn valued(mut s: Snapshot, read: &mut dyn FnMut(u64, &mut [u32]) -> bool) -> Snapshot {
    s.valued = true;
    let Snapshot { lists, unread, .. } = &mut s;
    for l in lists {
        // (Room for all of them at once: grown as they came, a third of a submission's time went into copying what was there already, 2026-12-25.)
        // (Those of a part, in order: `Run::asks`.)
        fn asked(p: &Part) -> impl Iterator<Item = (u64, u32)> + '_ {
            let k = p.run.asks.partition_point(|&i| (i as usize) < p.from);
            p.run.asks[k..].iter().map(|&i| i as usize).take_while(|&i| i < p.to).filter_map(|i| p.run.entries[i].op.titles(p.run.entries[i].at))
        }
        let each = |p: &Part| asked(p).fold((0, 0), |a, (_, n)| (a.0 + 1, a.1 + n as usize));
        let (many, all) = l.parts.iter().map(each).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        if many == 0 {
            continue;
        }
        let (mut pool, mut values) = (Vec::<u32>::with_capacity(all), Vec::with_capacity(many));
        for p in &l.parts {
            for (a, n) in asked(p) {
                let start = pool.len();
                pool.resize(start + n as usize, 0);
                if n > 0 && !read(a, &mut pool[start..]) {
                    unread.push((a, n));
                }
                values.push(Span { start: start as u32, len: n });
            }
        }
        (l.pool, l.values) = (pool, values);
    }
    s
}

/// The submitted ranges' commands, without the values the title keeps in its own memory: whoever goes
/// through them reads those itself, before the submission is done with.
pub fn commands(ranges: &[(u64, u32)]) -> Snapshot {
    commands_after(Vec::new(), ranges)
}

/// The same with some before them.
fn commands_after(first: Vec<Entry>, ranges: &[(u64, u32)]) -> Snapshot {
    let mut s = Snapshot::default();
    for &(a, n) in ranges {
        let i = collect(&mut s, a, n, 0);
        s.top.push(i);
    }
    if let (Some(&i), false) = (s.top.first(), first.is_empty()) {
        let mut r = Run::default();
        r.asks = first.iter().enumerate().filter(|(_, e)| e.op.titles(e.at).is_some()).map(|(k, _)| k as u32).collect();
        r.entries = first;
        let n = r.entries.len();
        s.lists[i].parts.insert(0, Part { run: Arc::new(r), from: 0, to: n });
    }
    s
}

fn collect(s: &mut Snapshot, addr: u64, dwords: u32, depth: u32) -> usize {
    if let Some(&i) = s.by.get(&(addr, dwords)) {
        return i;
    }
    let i = s.lists.len();
    s.by.insert((addr, dwords), i);
    let end = addr + 4 * dwords as u64;
    let segs: Vec<SegRef> = {
        let index = INDEX.lock();
        let first = index.range(..=addr).next_back().map(|(&k, _)| k).unwrap_or(addr);
        index.range(first..end).map(|(_, v)| v.clone()).collect()
    };
    let mut list = List { addr, dwords, ..Default::default() };
    let mut covered = 0u64;
    for seg in segs {
        let mut g = seg.lock();
        let now = FRAMES.load(Ordering::Relaxed);
        if g.open.entries.is_empty() {
            let age = now.saturating_sub(g.used);
            AGAIN[[2, 8, 30, 120, 600].iter().position(|&n| age <= n).unwrap_or(5)].fetch_add(1, Ordering::Relaxed);
        }
        g.used = now;
        // (What it holds so far is shared from here on, the next command begins a new run.)
        if !g.open.entries.is_empty() {
            g.turn(true);
        }
        let first = g.taken.partition_point(|(r, n, _)| r.entries[*n - 1].at < addr);
        for (r, n, taken) in &mut g.taken[first..] {
            let v = &r.entries[..*n];
            if v[0].at >= end {
                break;
            }
            *taken = true;
            let from = if v[0].at >= addr { 0 } else { v.partition_point(|e| e.at < addr) };
            let to = if v[*n - 1].at < end { *n } else { v.partition_point(|e| e.at < end) };
            if from < to {
                covered += (v[to - 1].end().min(end) - v[from].at) / 4;
                list.parts.push(Part { run: r.clone(), from, to });
            }
        }
    }
    list.gaps = (dwords as u64).saturating_sub(covered) as u32;
    let mut calls = Vec::new();
    for (e, w) in list.noted().filter(|_| depth < DEPTH) {
        match e.op {
            Op::Call { addr: a, dwords: n, .. } => calls.push((a, n)),
            // (The branch's two targets: [.., b1 lo, b1 hi, size1 | cp << 28, b2 lo, b2 hi, size2 | cp << 28].)
            Op::Private { op: BRANCH, .. } if w.len() >= 13 => {
                for k in [7usize, 10] {
                    let a = w[k] as u64 | (w[k + 1] as u64) << 32;
                    let n = w[k + 2] & 0xF_FFFF;
                    if a != 0 && n != 0 {
                        calls.push((a, n));
                    }
                }
            }
            _ => {}
        }
    }
    s.lists.push(list);
    for (a, n) in calls {
        collect(s, a, n, depth + 1);
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    // Each test uses addresses of its own: the index is shared by the tests' threads.
    /// SH registers from 0x240 on, their values given to `put`.
    fn regs() -> Op {
        Op::Set { space: Space::Sh, reg: 0x240, words: Span::default(), filled: false, index: false }
    }

    fn none(_: u64, _: &mut [u32]) -> bool {
        false
    }

    fn words(l: &List) -> Vec<Vec<u32>> {
        l.iter().map(|x| x.1.to_vec()).collect()
    }

    /// A list is written, then another in the same memory for an object at the same address, begun by one thread and gone on with by the one that wrote the first: all of the second one is there.
    /// (Until 2026-12-26 that thread went on with the first, which nobody asks for any more. The game stood still while 4-1 loaded: a label that one of the card's queues waited for was among what was lost.)
    #[test]
    fn a_thread_never_goes_on_with_a_list_that_was_written_over() {
        let base = 0x7000_00A0_0000u64;
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let (done, seen) = std::sync::mpsc::channel::<()>();
        let other = std::thread::spawn(move || {
            put(9, base, 3, regs(), &[1]);
            put(9, base + 12, 3, regs(), &[2]);
            done.send(()).unwrap();
            wait.recv().unwrap();
            put(9, base + 24, 3, regs(), &[5]);
        });
        seen.recv().unwrap();
        assert_eq!(words(&snapshot(&[(base, 6)], &mut none).lists[0]), [[1], [2]]);
        put(9, base, 3, regs(), &[3]);
        put(9, base + 12, 3, regs(), &[4]);
        go.send(()).unwrap();
        other.join().unwrap();
        let s = snapshot(&[(base, 9)], &mut none);
        assert_eq!((words(&s.lists[0]), s.lists[0].gaps), (vec![vec![3], vec![4], vec![5]], 0));
        // The same where the first one's memory was begun a little before the second's.
        let base = base + 0x1_0000;
        put(9, base + 12, 3, regs(), &[1]);
        put(8, base, 6, regs(), &[2]);
        put(9, base + 24, 3, regs(), &[3]);
        assert_eq!(words(&snapshot(&[(base, 9)], &mut none).lists[0]), [[2], [3]]);
        // A buffer that begins right where an older list ends, and then one where that list began.
        let base = base + 0x1_0000;
        put(9, base, 3, regs(), &[1]);
        begins(base + 12, 0x1000);
        put(8, base + 12, 3, regs(), &[2]);
        put(8, base + 24, 3, regs(), &[3]);
        begins(base, 12);
        put(7, base, 3, regs(), &[4]);
        assert_eq!(words(&snapshot(&[(base + 12, 6)], &mut none).lists[0]), [[2], [3]]);
        assert_eq!(words(&snapshot(&[(base, 3)], &mut none).lists[0]), [[4]]);
        // One that is full goes on elsewhere: what is submitted from there has the first part in front.
        goes_on(base + 0x2000, (base + 12, 6));
        put(8, base + 0x2000, 3, regs(), &[5]);
        let s = submitted(79, &[(base + 0x2000, 3)], &mut none);
        assert_eq!(s.top.iter().flat_map(|&i| words(&s.lists[i])).collect::<Vec<_>>(), [[2], [3], [5]]);
        begins(base + 0x2000, 0x100);
        put(8, base + 0x2000, 3, regs(), &[6]);
        let s = submitted(79, &[(base + 0x2000, 3)], &mut none);
        assert_eq!(s.top.iter().flat_map(|&i| words(&s.lists[i])).collect::<Vec<_>>(), [[6]]);
    }

    #[test]
    fn commands_come_back_in_order_with_their_words() {
        let base = 0x7000_0000_0000u64;
        put(1, base, 3, regs(), &[7]);
        put(1, base + 12, 5, Op::Dispatch { groups: [4, 1, 1], initiator: 0x41, leaves: 0 }, &[]);
        put(1, base + 32, 2, Op::Effect { op: 0x46, words: Span::default() }, &[0x407]);
        let s = snapshot(&[(base, 10)], &mut none);
        let l = &s.lists[s.top[0]];
        let v: Vec<_> = l.iter().collect();
        assert_eq!((l.len(), v.len()), (3, 3));
        assert_eq!(l.gaps, 0);
        assert_eq!(v[0].1, &[7]);
        assert!(matches!(v[1].0.op, Op::Dispatch { groups: [4, 1, 1], .. }));
        assert_eq!(v[2].1, &[0x407]);
        assert_eq!((l.at(base + 32), l.at(base + 4)), (Some(v[2]), None));
        // A part of the range only.
        let s = snapshot(&[(base + 12, 5)], &mut none);
        assert_eq!(s.lists[s.top[0]].len(), 1);
    }

    #[test]
    fn a_buffer_begun_again_replaces_what_it_held() {
        let base = 0x7001_0000_0000u64;
        put(2, base, 3, regs(), &[1]);
        put(2, base + 12, 3, regs(), &[2]);
        // The engine resets the buffer and writes it anew: one command, shorter.
        put(2, base, 2, Op::Effect { op: 0x46, words: Span::default() }, &[9]);
        let s = snapshot(&[(base, 6)], &mut none);
        let l = &s.lists[s.top[0]];
        assert_eq!(words(l), [vec![9]]);
        assert_eq!(l.gaps, 4);
    }

    #[test]
    fn commands_go_some_frames_after_their_submission() {
        let (passes, stays) = (0x7035_0000_0000u64, 0x7036_0000_0000u64);
        let there = |a: u64| snapshot(&[(a, 3)], &mut none).lists[0].len();
        let kept = |a: u64| seg_at(a).is_some_and(|s| s.lock().start == a);
        for a in [passes, passes + 0x1000, stays] {
            put(9, a, 3, regs(), &[1]);
        }
        assert_eq!((there(passes), there(stays)), (1, 1));
        let over = |n: u64| (0..n).for_each(|_| frame_over(&[(passes, passes + 0x10_0000)]));
        over(AGE);
        assert!(kept(passes) && kept(stays));
        over(1);
        assert!(!kept(passes) && kept(passes + 0x1000) && kept(stays), "submitted; not yet; elsewhere");
        // Asked for again and again it stays, wherever it lies.
        for _ in 0..3 * AGE {
            assert_eq!(there(passes + 0x1000), 1);
            over(1);
        }
        // The thread that wrote there last goes on right behind it, long after: its commands are found, the old ones are gone.
        put(9, passes, 3, regs(), &[2]);
        assert_eq!(there(passes), 1);
        over(AGE + 1);
        put(9, passes + 12, 3, regs(), &[3]);
        let s = snapshot(&[(passes, 6)], &mut none);
        assert_eq!((words(&s.lists[s.top[0]]), s.lists[s.top[0]].gaps), (vec![vec![3]], 3));
        // Never submitted: a good while later.
        put(9, passes + 0x2000, 3, regs(), &[1]);
        over(NEVER_ASKED);
        assert!(kept(passes + 0x2000));
        over(1);
        assert!(!kept(passes + 0x2000));
    }

    #[test]
    fn patches_change_the_kept_command() {
        let base = 0x7002_0000_0000u64;
        put(3, base, 7, Op::Effect { op: 0x3C, words: Span::default() }, &[0x13, 0, 0, 1, !0, 10]);
        assert!(patch(base, |e, w| {
            assert_eq!(e.dwords, 7);
            w[1] = 0x1000;
            w[2] = 0x10;
        }));
        assert!(!patch(base + 4, |_, _| {}));
        let s = snapshot(&[(base, 7)], &mut none);
        let l = &s.lists[s.top[0]];
        assert_eq!(&words(l)[0][1..3], &[0x1000, 0x10]);
    }

    #[test]
    fn calls_and_the_titles_values_are_copied() {
        let (base, other) = (0x7003_0000_0000u64, 0x7003_1000_0000u64);
        put(4, other, 3, regs(), &[5]);
        put(5, base, 4, Op::Call { addr: other, dwords: 3, chain: false }, &[]);
        put(5, base + 16, 4, Op::Pairs { space: Space::Context, addr: 0x1234_0000, n: 2 }, &[]);
        put(5, base + 32, 4, Op::Set { space: Space::Sh, reg: 0x4c, words: Span::default(), filled: true, index: false }, &[0, 0]);
        let mut read = |a: u64, out: &mut [u32]| {
            for (k, w) in out.iter_mut().enumerate() {
                *w = (a as u32).wrapping_add(k as u32);
            }
            true
        };
        let s = snapshot(&[(base, 12)], &mut read);
        let l = &s.lists[s.top[0]];
        assert_eq!(words(l), [vec![], vec![0x1234_0000, 0x1234_0001, 0x1234_0002, 0x1234_0003], vec![(base + 40) as u32, (base + 40) as u32 + 1]]);
        assert_eq!(words(s.list(other, 3).expect("the called range")), [vec![5]]);
        // Without the title's values: what the commands hold themselves.
        let s = commands(&[(base, 12)]);
        assert_eq!(words(&s.lists[s.top[0]]), [vec![], vec![], vec![0, 0]]);
        assert_eq!(words(s.list(other, 3).expect("the called range")), [vec![5]]);
    }

    #[test]
    fn a_grown_draw_replaces_the_kept_one() {
        let base = 0x7004_0000_0000u64;
        put(6, base, 5, Op::DrawIndirect { kind: 0x25, words: Span::default() }, &[0, 0, 0, 0]);
        assert!(replace(base, 10, Op::DrawIndirect { kind: 0x38, words: Span::default() }, &[0, 0, 0, 0, 2, 0, 0, 20, 0]));
        put(6, base + 40, 2, Op::Nop, &[]);
        let s = snapshot(&[(base, 12)], &mut none);
        let l = &s.lists[s.top[0]];
        assert_eq!(l.len(), 2);
        assert_eq!(l.iter().next().unwrap().0.dwords, 10);
        assert_eq!(words(l)[0].len(), 9);
        assert_eq!(l.gaps, 0);
    }

    /// What a submission took stays as it was: the engine goes on behind it, patches it, writes it again.
    /// A list of registers that grows after its submission: what came late stands before all else in the next one of that queue.
    #[test]
    fn registers_that_come_late() {
        let base = 0x6100_0000_0000u64;
        let list = 0x6200_0000_0000u64;
        // (What the list's memory holds: each word its own place in it.)
        let mut read = |a: u64, out: &mut [u32]| {
            out.iter_mut().enumerate().for_each(|(k, w)| *w = ((a - list) / 4) as u32 + k as u32);
            true
        };
        let set = |at: u64, v: u32| put(1, at, 3, Op::Set { space: Space::Sh, reg: 1, words: Span::default(), filled: false, index: false }, &[v]);
        set(base, 7);
        put(1, base + 12, 4, Op::Pairs { space: Space::Context, addr: list, n: 2 }, &[]);
        let first = submitted(77, &[(base, 7)], &mut read);
        assert_eq!(words(&first.lists[0]), [vec![7], vec![0, 1, 2, 3]]);
        let more = |k: u32| patch(base + 12, |e, _| if let Op::Pairs { n, .. } = &mut e.op { *n += k });
        assert!(more(3) && more(1));
        set(base + 28, 8);
        // Another queue's submission meanwhile has nothing of it.
        set(base + 0x1000, 9);
        assert_eq!(words(&submitted(78, &[(base + 0x1000, 3)], &mut read).lists[0]), [[9]]);
        let next = submitted(77, &[(base + 28, 3)], &mut read);
        assert_eq!(words(&next.lists[0]), [vec![4, 5, 6, 7, 8, 9], vec![10, 11], vec![8]]);
        assert_eq!(next.lists[0].gaps, 0);
        assert_eq!(words(&submitted(77, &[(base + 28, 3)], &mut read).lists[0]), [[8]], "once only");
        assert_eq!(words(&first.lists[0]), [vec![7], vec![0, 1, 2, 3]]);
    }

    #[test]
    fn a_submission_keeps_what_it_took() {
        let base = 0x7005_0000_0000u64;
        put(7, base, 3, regs(), &[1]);
        put(7, base + 12, 3, regs(), &[2]);
        let first = snapshot(&[(base, 6)], &mut none);
        // Behind it, in the same buffer.
        put(7, base + 24, 3, regs(), &[3]);
        assert!(patch(base + 12, |_, w| w[0] = 20));
        assert!(patch(base + 24, |_, w| w[0] = 30));
        let all = snapshot(&[(base, 9)], &mut none);
        assert_eq!(words(&first.lists[0]), [[1], [2]]);
        assert_eq!(words(&all.lists[0]), [[1], [20], [30]]);
        assert_eq!((all.lists[0].gaps, all.lists[0].len()), (0, 3));
        // A part that begins in the first stretch and ends in the second.
        assert_eq!(words(&snapshot(&[(base + 12, 6)], &mut none).lists[0]), [[20], [30]]);
        // Written over from the middle on.
        put(8, base + 12, 3, regs(), &[4]);
        assert_eq!(words(&snapshot(&[(base, 9)], &mut none).lists[0]), [[1], [4]]);
        assert_eq!(words(&all.lists[0]), [[1], [20], [30]]);
        assert!(!patch(base + 24, |_, _| {}));
        // And from its start.
        put(8, base, 3, regs(), &[5]);
        assert_eq!(words(&snapshot(&[(base, 3)], &mut none).lists[0]), [[5]]);
        assert_eq!(words(&first.lists[0]), [[1], [2]]);
    }

    /// A list longer than its room, several times over, with words of every size.
    #[test]
    fn a_list_outgrows_its_room() {
        let base = 0x7006_0000_0000u64;
        let mut at = base;
        let of = |k: u32| (0..(k * 7) % 23).map(|i| k ^ i).collect::<Vec<u32>>();
        for k in 0..20_000u32 {
            let w = of(k);
            put(9, at, 2 + w.len() as u32, regs(), &w);
            if k % 5 == 0 && !w.is_empty() {
                assert!(patch(at, |_, w| w[0] = !w[0]));
            }
            at += 8 + 4 * w.len() as u64;
        }
        let s = snapshot(&[(base, ((at - base) / 4) as u32)], &mut none);
        let l = &s.lists[0];
        assert_eq!((l.len(), l.gaps), (20_000, 0));
        for (k, (_, w)) in (0u32..).zip(l.iter()) {
            let mut x = of(k);
            if k % 5 == 0 && !x.is_empty() {
                x[0] = !x[0];
            }
            assert_eq!(w, x, "command {k}");
        }
    }

    /// Flips and branches are found without going through the list; a range named by two is taken once.
    #[test]
    fn what_a_submission_asks_for_by_itself() {
        let (base, a, b) = (0x7007_0000_0000u64, 0x7007_1000_0000u64, 0x7007_2000_0000u64);
        put(10, a, 3, regs(), &[1]);
        put(11, b, 5, Op::Private { op: FLIP, words: Span::default() }, &[0, 1]);
        for k in 0..100 {
            put(12, base + 12 * k, 3, regs(), &[k as u32]);
        }
        let x = base + 1200;
        let w = [0, 0, 0, 0, 0, 0, 0, a as u32, (a >> 32) as u32, 3, b as u32, (b >> 32) as u32, 5];
        put(12, x, 16, Op::Private { op: BRANCH, words: Span::default() }, &w);
        put(12, x + 64, 4, Op::Call { addr: a, dwords: 3, chain: false }, &[]);
        let s = commands(&[(base, 320)]);
        assert_eq!(s.lists.len(), 3);
        assert!(s.flips() && s.list(a, 3).is_some() && s.list(b, 5).is_some());
        assert!(!commands(&[(base, 300)]).flips());
    }

    /// A draw that grows after a submission took it: the submission's stays, the next has the grown one.
    #[test]
    fn a_submitted_draw_grows() {
        let base = 0x7008_0000_0000u64;
        put(13, base, 5, Op::DrawIndirect { kind: 0x25, words: Span::default() }, &[0, 0, 0, 0]);
        let s = commands(&[(base, 5)]);
        assert!(replace(base, 10, Op::DrawIndirect { kind: 0x38, words: Span::default() }, &[0, 0, 0, 0, 2, 0, 0, 20, 0]));
        put(13, base + 40, 3, regs(), &[6]);
        assert_eq!(words(&commands(&[(base, 13)]).lists[0]), [vec![0, 0, 0, 0, 2, 0, 0, 20, 0], vec![6]]);
        assert_eq!(words(&s.lists[0]), [[0, 0, 0, 0]]);
    }

    /// Threads write lists of their own at the same time, over and over in the same places.
    #[test]
    fn threads_write_side_by_side() {
        std::thread::scope(|s| {
            for t in 0..6u64 {
                s.spawn(move || {
                    let base = 0x7010_0000_0000 + t * 0x1_0000_0000;
                    for r in 0..40u32 {
                        let n = 300 + 50 * (r % 7);
                        for k in 0..n {
                            put(100 + t, base + 12 * k as u64, 3, regs(), &[r * 1000 + k]);
                        }
                        let s = commands(&[(base, 3 * n)]);
                        assert!(s.lists[0].iter().map(|x| x.1[0]).eq((0..n).map(|k| r * 1000 + k)), "thread {t}, round {r}");
                    }
                });
            }
        });
    }
}
