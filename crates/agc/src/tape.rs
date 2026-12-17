//! The engine's commands as it records them.
//!
//! The port's own versions of Sony's graphics functions put each command here as the engine calls
//! them: in the engine's thread and order, typed (registers set, a draw, a wait), beside the address
//! the command takes in its command buffer. The addresses keep what the engine relies on: the
//! submission names ranges of its buffers, a call names another range, the patch functions name a
//! command by the address its writer returned, and a conditional block is counted in dwords.
//!
//! When a range is submitted, its commands are copied into a [`Snapshot`] (with the ranges it calls
//! and jumps to, and the values the title keeps in its own memory for some commands), and the
//! renderer takes the snapshot instead of reading the buffer back. The game may then write the
//! buffer again at once.
//!
//! Lists live in segments: the commands written one after another into one piece of memory. A
//! writer that starts elsewhere starts a segment there, which ends any older one it writes over.

use parking_lot::Mutex;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

/// Register spaces, as the command processor knows them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Space {
    Sh,
    Context,
    Uconfig,
    Config,
}

/// Words of an entry: a span of its list's pool.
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
    /// the command when the list is copied for a submission. `index`: the `*_INDEX` form.
    Set { space: Space, reg: u32, words: Span, filled: bool, index: bool },
    /// {register, value} pairs the title keeps in its own memory at `addr` (its `Set*Indirect`
    /// calls): the snapshot copies them into the words (`2 * n`), as the command processor reads
    /// them where the console runs the command.
    Pairs { space: Space, addr: u64, n: u32, words: Span },
    /// The context registers back to their cleared values.
    ClearState,
    IndexBase(u64),
    IndexSize(u32),
    Instances(u32),
    /// A base for indirect arguments: 1 draws, 2 dispatches.
    Base { index: u32, addr: u64 },
    Dispatch { groups: [u32; 3], initiator: u32 },
    /// An indirect dispatch: its arguments at `addr` (compute queues name them), else at the
    /// dispatch base plus `offset`.
    DispatchIndirect { addr: Option<u64>, offset: u32, initiator: u32 },
    /// A direct draw of `count` vertices or indices; `index`: the index buffer and its size the
    /// draw sets itself (its indexed form with an address).
    Draw { kind: u32, count: u32, offset: u32, initiator: u32, index: Option<(u64, u32)> },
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

impl Op {
    fn span_mut(&mut self) -> Option<&mut Span> {
        match self {
            Op::Set { words, .. } | Op::Pairs { words, .. } | Op::DrawIndirect { words, .. } | Op::Effect { words, .. } | Op::Private { words, .. } => Some(words),
            _ => None,
        }
    }
    pub fn span(&self) -> Option<Span> {
        match self {
            Op::Set { words, .. } | Op::Pairs { words, .. } | Op::DrawIndirect { words, .. } | Op::Effect { words, .. } | Op::Private { words, .. } => Some(*words),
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

/// 0 off, 1 recording (the runtime's choice at start: `DS_TAPE`).
static ON: AtomicU8 = AtomicU8::new(0);

pub fn on() -> bool {
    ON.load(Ordering::Relaxed) != 0
}

pub fn set_on(v: bool) {
    ON.store(v as u8, Ordering::Relaxed);
}

struct Seg {
    start: u64,
    /// The first address past the last entry.
    end: u64,
    entries: Vec<Entry>,
    pool: Vec<u32>,
}

impl Seg {
    fn find(&self, at: u64) -> Option<usize> {
        self.entries.binary_search_by_key(&at, |e| e.at).ok()
    }
    /// Entries at `at` and past it go: another writer wrote over them.
    fn cut(&mut self, at: u64) {
        let k = self.entries.partition_point(|e| e.at < at);
        self.entries.truncate(k);
        self.end = self.entries.last().map_or(self.start, |e| e.end()).min(at);
        if self.end < self.start {
            self.end = self.start;
        }
    }
}

type SegRef = Arc<Mutex<Seg>>;

/// The segments by their first address; disjoint.
static INDEX: Mutex<BTreeMap<u64, SegRef>> = Mutex::new(BTreeMap::new());

/// Counters for the status report: entries put, segments begun, puts that went the slow way,
/// patches, patches that found no entry, patches that went the slow way.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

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
pub fn put(cb: u64, at: u64, dwords: u32, mut op: Op, words: &[u32]) {
    if at == 0 || dwords == 0 {
        return;
    }
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    let end = at + 4 * dwords as u64;
    let push = |s: &mut Seg, op: &mut Op| {
        if let Some(sp) = op.span_mut() {
            *sp = Span { start: s.pool.len() as u32, len: words.len() as u32 };
            s.pool.extend_from_slice(words);
        }
        s.entries.push(Entry { at, dwords, op: *op });
        s.end = end;
    };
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
        push(&mut s, &mut op);
        true
    });
    if fast {
        return;
    }
    COUNTS[2].fetch_add(1, Ordering::Relaxed);
    let mut index = INDEX.lock();
    // (A continuation of a segment another thread or object began, or this one's past its limit.)
    let prev = index.range(..=at).next_back().map(|(_, s)| s.clone());
    let seg = match prev {
        Some(s) if s.lock().end == at => s,
        Some(s) => {
            // Written over in the middle, or begun anew at its start.
            let mut g = s.lock();
            if g.start == at {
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
        index.remove(&k);
    }
    let limit = index.range(at + 1..).next().map_or(u64::MAX, |(&k, _)| k);
    {
        let mut s = seg.lock();
        push(&mut s, &mut op);
    }
    drop(index);
    CUR.with(|c| *c.borrow_mut() = Some(Cur { cb, seg, limit }));
}

fn new_seg(index: &mut BTreeMap<u64, SegRef>, at: u64) -> SegRef {
    COUNTS[1].fetch_add(1, Ordering::Relaxed);
    let s = Arc::new(Mutex::new(Seg { start: at, end: at, entries: Vec::new(), pool: Vec::new() }));
    index.insert(at, s.clone());
    s
}

/// Changes the command at `at` (a patch function names it by the address its writer returned):
/// `f` gets the entry and its words. False when no command is kept there.
pub fn patch(at: u64, f: impl FnOnce(&mut Entry, &mut [u32])) -> bool {
    COUNTS[3].fetch_add(1, Ordering::Relaxed);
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
        let k = match s.entries.last() {
            Some(e) if e.at == at => s.entries.len() - 1,
            _ => match s.find(at) {
                Some(k) => k,
                None => return false,
            },
        };
        apply_patch(&mut s, k, f.take().unwrap());
        true
    });
    if done {
        return true;
    }
    COUNTS[5].fetch_add(1, Ordering::Relaxed);
    let seg = {
        let index = INDEX.lock();
        index.range(..=at).next_back().map(|(_, s)| s.clone())
    };
    if let Some(seg) = seg {
        let mut s = seg.lock();
        if let Some(k) = s.find(at) {
            apply_patch(&mut s, k, f.take().unwrap());
            return true;
        }
    }
    COUNTS[4].fetch_add(1, Ordering::Relaxed);
    false
}

fn apply_patch(s: &mut Seg, k: usize, f: impl FnOnce(&mut Entry, &mut [u32])) {
    let Seg { entries, pool, .. } = s;
    let e = &mut entries[k];
    let words: &mut [u32] = match e.op.span() {
        Some(sp) => pool.get_mut(sp.start as usize..(sp.start + sp.len) as usize).unwrap_or(&mut []),
        None => &mut [],
    };
    f(e, words);
}

/// Replaces the command at `at` with `op` and its words (`dwords` its new length: a draw that grows
/// in place into one of several). False when none is kept there.
pub fn replace(at: u64, dwords: u32, mut op: Op, words: &[u32]) -> bool {
    let seg = {
        let index = INDEX.lock();
        index.range(..=at).next_back().map(|(_, s)| s.clone())
    };
    let Some(seg) = seg else { return false };
    let mut s = seg.lock();
    let Some(k) = s.find(at) else { return false };
    if let Some(sp) = op.span_mut() {
        *sp = Span { start: s.pool.len() as u32, len: words.len() as u32 };
        s.pool.extend_from_slice(words);
    }
    s.entries[k] = Entry { at, dwords, op };
    if k + 1 == s.entries.len() {
        s.end = at + 4 * dwords as u64;
    }
    true
}

/// For the status report.
pub fn status() -> String {
    let c = |i: usize| COUNTS[i].load(Ordering::Relaxed);
    format!("{} commands kept, {} segments begun, {} puts the slow way, {} patches ({} the slow way, {} found none), {} segments now", c(0), c(1), c(2), c(3), c(5), c(4), INDEX.lock().len())
}

/// A range of commands as submitted.
#[derive(Default, Debug)]
pub struct List {
    pub addr: u64,
    pub dwords: u32,
    pub entries: Vec<Entry>,
    pub pool: Vec<u32>,
    /// Dwords of the range no kept command covers.
    pub gaps: u32,
}

impl List {
    pub fn words(&self, e: &Entry) -> &[u32] {
        e.op.span().map_or(&[], |s| s.of(&self.pool))
    }
}

/// A submission's commands, copied when it was submitted: its ranges' lists, and those of every
/// range they call, jump or branch to.
#[derive(Default, Debug)]
pub struct Snapshot {
    pub lists: Vec<List>,
    pub top: Vec<usize>,
    by: HashMap<(u64, u32), usize>,
    /// Values read from the title's memory that could not be: (address, words).
    pub unread: Vec<(u64, u32)>,
}

impl Snapshot {
    /// The list of the range (`addr`, `dwords`) a command of this snapshot names.
    pub fn list(&self, addr: u64, dwords: u32) -> Option<&List> {
        self.by.get(&(addr, dwords)).map(|&i| &self.lists[i])
    }
}

/// How deep calls are followed (the command processor's limit is lower).
const DEPTH: u32 = 8;

/// Copies the submitted ranges' commands; `read` reads the title's memory for the values some
/// commands keep there (`Op::Pairs`, filled `Op::Set`), false where it can't.
pub fn snapshot(ranges: &[(u64, u32)], read: &mut dyn FnMut(u64, &mut [u32]) -> bool) -> Snapshot {
    let mut s = Snapshot::default();
    for &(a, n) in ranges {
        let i = collect(&mut s, a, n, 0, read);
        s.top.push(i);
    }
    s
}

fn collect(s: &mut Snapshot, addr: u64, dwords: u32, depth: u32, read: &mut dyn FnMut(u64, &mut [u32]) -> bool) -> usize {
    if let Some(&i) = s.by.get(&(addr, dwords)) {
        return i;
    }
    let i = s.lists.len();
    s.by.insert((addr, dwords), i);
    s.lists.push(List { addr, dwords, ..Default::default() });
    let end = addr + 4 * dwords as u64;
    let segs: Vec<SegRef> = {
        let index = INDEX.lock();
        let first = index.range(..=addr).next_back().map(|(&k, _)| k).unwrap_or(addr);
        index.range(first..end).map(|(_, v)| v.clone()).collect()
    };
    let mut list = List { addr, dwords, ..Default::default() };
    let mut covered = 0u64;
    let mut calls = Vec::new();
    for seg in segs {
        let g = seg.lock();
        let from = g.entries.partition_point(|e| e.at < addr);
        for e in &g.entries[from..] {
            if e.at >= end {
                break;
            }
            let mut e = *e;
            if let Some(sp) = e.op.span() {
                let start = list.pool.len() as u32;
                list.pool.extend_from_slice(sp.of(&g.pool));
                *e.op.span_mut().unwrap() = Span { start, len: sp.len };
            }
            covered += e.dwords.min(((end - e.at) / 4) as u32) as u64;
            match e.op {
                Op::Call { addr: a, dwords: n, .. } if depth < DEPTH => calls.push((a, n)),
                // (The branch's two targets: [.., b1 lo, b1 hi, size1 | cp << 28, b2 lo, b2 hi, size2 | cp << 28].)
                Op::Private { op: 8, words } if words.len >= 13 && depth < DEPTH => {
                    let w = words.of(&list.pool);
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
            list.entries.push(e);
        }
    }
    // Values the title keeps in its memory, read as the command processor would read them.
    for e in list.entries.iter_mut() {
        match &mut e.op {
            Op::Pairs { addr: a, n, words, .. } => {
                let start = list.pool.len() as u32;
                list.pool.resize(list.pool.len() + 2 * *n as usize, 0);
                if *n > 0 && !read(*a, &mut list.pool[start as usize..]) {
                    s.unread.push((*a, 2 * *n));
                }
                *words = Span { start, len: 2 * *n };
            }
            Op::Set { filled: true, words, .. } => {
                let (start, len) = (words.start as usize, words.len as usize);
                if len > 0 && !read(e.at + 8, &mut list.pool[start..start + len]) {
                    s.unread.push((e.at + 8, len as u32));
                }
            }
            _ => {}
        }
    }
    list.gaps = (dwords as u64).saturating_sub(covered) as u32;
    s.lists[i] = list;
    for (a, n) in calls {
        collect(s, a, n, depth + 1, read);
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

    #[test]
    fn commands_come_back_in_order_with_their_words() {
        let base = 0x7000_0000_0000u64;
        put(1, base, 3, regs(), &[7]);
        put(1, base + 12, 5, Op::Dispatch { groups: [4, 1, 1], initiator: 0x41 }, &[]);
        put(1, base + 32, 2, Op::Effect { op: 0x46, words: Span::default() }, &[0x407]);
        let s = snapshot(&[(base, 10)], &mut none);
        let l = &s.lists[s.top[0]];
        assert_eq!(l.entries.len(), 3);
        assert_eq!(l.gaps, 0);
        assert_eq!(l.words(&l.entries[0]), &[7]);
        assert!(matches!(l.entries[1].op, Op::Dispatch { groups: [4, 1, 1], .. }));
        assert_eq!(l.words(&l.entries[2]), &[0x407]);
        // A part of the range only.
        let s = snapshot(&[(base + 12, 5)], &mut none);
        assert_eq!(s.lists[s.top[0]].entries.len(), 1);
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
        assert_eq!(l.entries.len(), 1);
        assert_eq!(l.words(&l.entries[0]), &[9]);
        assert_eq!(l.gaps, 4);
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
        assert_eq!(&l.words(&l.entries[0])[1..3], &[0x1000, 0x10]);
    }

    #[test]
    fn calls_and_the_titles_values_are_copied() {
        let (base, other) = (0x7003_0000_0000u64, 0x7003_1000_0000u64);
        put(4, other, 3, regs(), &[5]);
        put(5, base, 4, Op::Call { addr: other, dwords: 3, chain: false }, &[]);
        put(5, base + 16, 4, Op::Pairs { space: Space::Context, addr: 0x1234_0000, n: 2, words: Span::default() }, &[]);
        put(5, base + 32, 4, Op::Set { space: Space::Sh, reg: 0x4c, words: Span::default(), filled: true, index: false }, &[0, 0]);
        let mut read = |a: u64, out: &mut [u32]| {
            for (k, w) in out.iter_mut().enumerate() {
                *w = (a as u32).wrapping_add(k as u32);
            }
            true
        };
        let s = snapshot(&[(base, 12)], &mut read);
        let l = &s.lists[s.top[0]];
        assert_eq!(l.entries.len(), 3);
        assert_eq!(l.words(&l.entries[1]), &[0x1234_0000, 0x1234_0001, 0x1234_0002, 0x1234_0003]);
        assert_eq!(l.words(&l.entries[2]), &[(base + 40) as u32, (base + 40) as u32 + 1]);
        let called = s.list(other, 3).expect("the called range");
        assert_eq!(called.words(&called.entries[0]), &[5]);
    }

    #[test]
    fn a_grown_draw_replaces_the_kept_one() {
        let base = 0x7004_0000_0000u64;
        put(6, base, 5, Op::DrawIndirect { kind: 0x25, words: Span::default() }, &[0, 0, 0, 0]);
        assert!(replace(base, 10, Op::DrawIndirect { kind: 0x38, words: Span::default() }, &[0, 0, 0, 0, 2, 0, 0, 20, 0]));
        put(6, base + 40, 2, Op::Nop, &[]);
        let s = snapshot(&[(base, 12)], &mut none);
        let l = &s.lists[s.top[0]];
        assert_eq!(l.entries.len(), 2);
        assert_eq!(l.entries[0].dwords, 10);
        assert_eq!(l.words(&l.entries[0]).len(), 9);
        assert_eq!(l.gaps, 0);
    }
}
