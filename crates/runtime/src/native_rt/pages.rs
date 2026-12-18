//! The game's memory on the frame builder's card, page by page (`frame`): which pages the card
//! lacks the CPU's newest words of, and which the builder's own GPU wrote.
//!
//! A page goes to the card when a command reads it and the CPU wrote it since it last went. The
//! guest write watch tells each such write once (`ww::half_take`), looked at a MiB at a time, once a
//! submission. A page the builder's GPU never wrote goes whole. Of one it did, only the words the
//! CPU changed go: guest memory's words there are kept as they were last looked at, and what differs
//! is the CPU's. Everything else on the card stays as the GPU left it, for as long as the game
//! leaves it: the game's GPU carries much from frame to frame in buffers (particles, the light
//! probes, counters of 16 bytes among the CPU's own words).
//!
//! Beside the current renderer guest memory also gets that renderer's results: gathered write-backs,
//! labels, timestamps. They are not the CPU's: the host's stores of them are noted among the words
//! kept (`landing`), and with the builder that renderer stores them all through the host (its GPU's
//! own stores through imported memory, which nothing here sees, refused: `gpu::REFUSE_IMPORTS`).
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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const PAGE: u64 = 4096;
/// The pages looked at together: 1 MiB.
const WINDOW: usize = 256;
/// The pages one entry of `Pages::gpu` stands for: 64 KiB.
const PIECE: usize = 16;

/// What `Pages` asks of the game's memory. Pages are numbered from the span's start.
pub trait Memory {
    /// The pages of [p0, p1) the CPU wrote since they were last asked for here, into `out`; false
    /// where nothing can tell.
    fn written(&mut self, p0: u64, p1: u64, out: &mut Vec<u64>) -> bool;
    /// Where the run of pages like the one at address `a` ends, and whether they are readable.
    fn run(&mut self, a: u64) -> (u64, bool);
    /// Whether the current renderer holds page `p`: a read of it has it given back.
    fn held(&self, p: u64) -> bool;
    /// The words of pages [p0, p1) kept as they are now, where they are not kept already.
    fn keep(&mut self, p0: u64, p1: u64);
    /// The runs of bytes of page `p` whose words are not as kept, each to `f`, the words then kept as
    /// they are now; false for a page never kept.
    fn changed(&mut self, p: u64, f: &mut dyn FnMut(u64, u64)) -> bool;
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
    /// Pages needed while the current renderer holds them, read through it.
    pub through: u64,
}

pub struct Pages {
    /// A bit a page: the card lacks the CPU's words of it (every page at first).
    need: Vec<u64>,
    /// A bit a page: the builder's GPU wrote in it (or may have: a written buffer covers it), its
    /// words kept.
    own: Vec<u64>,
    /// The submission each window was last looked at in.
    looked: Vec<u32>,
    /// The frame the builder's GPU last wrote in each piece in, plus one.
    gpu: Vec<u32>,
    sub: u32,
    frame: u32,
    /// The ranges `wrote` marked in this frame.
    marked: HashSet<(u64, u64)>,
    found: Vec<u64>,
    pub stats: Stats,
}

fn bit(v: &[u64], p: u64) -> bool {
    v[(p / 64) as usize] >> (p % 64) & 1 != 0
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

impl Pages {
    pub fn new() -> Pages {
        Pages::of(((SPAN_END - SPAN_BASE) / PAGE) as usize)
    }

    fn of(pages: usize) -> Pages {
        let w = pages.div_ceil(64);
        Pages {
            need: vec![u64::MAX; w],
            own: vec![0; w],
            looked: vec![0; pages.div_ceil(WINDOW)],
            gpu: vec![0; pages.div_ceil(PIECE)],
            sub: 1,
            frame: 0,
            marked: HashSet::new(),
            found: Vec::new(),
            stats: Stats::default(),
        }
    }

    /// A submission begins (or the CPU went on within one, a wait on it met): each window is looked
    /// at again at its next use.
    pub fn submission(&mut self) {
        self.sub = self.sub.wrapping_add(1).max(1);
    }

    /// The frame's commands are done.
    pub fn end_frame(&mut self) {
        self.marked.clear();
        self.frame += 1;
    }

    /// Nothing on the card counts any more (the builder missed frames): all taken again.
    pub fn forget(&mut self) {
        self.need.fill(u64::MAX);
        self.own.fill(0);
        self.gpu.fill(0);
    }

    /// The bytes of the span guest [a, a + n) has, from its start.
    fn clip(&self, a: u64, n: u64) -> Option<(u64, u64)> {
        let end = SPAN_BASE + self.need.len() as u64 * 64 * PAGE;
        let (a, b) = (a.max(SPAN_BASE), a.saturating_add(n).min(end));
        (n > 0 && b > a).then_some((a - SPAN_BASE, b - SPAN_BASE))
    }

    /// A command reads (or writes a part of) guest [a, a + n): what the card lacks of it, as runs of
    /// guest bytes to copy there now, into `out`.
    pub fn want(&mut self, mem: &mut impl Memory, a: u64, n: u64, out: &mut Vec<(u64, u64)>) {
        let Some((a, b)) = self.clip(a, n) else { return };
        let (p0, p1) = (a / PAGE, b.div_ceil(PAGE));
        let (mut w, w1) = (p0 as usize / WINDOW, (p1 as usize - 1) / WINDOW + 1);
        while w < w1 {
            if self.looked[w] == self.sub {
                w += 1;
                continue;
            }
            let s = w;
            while w < w1 && self.looked[w] != self.sub {
                self.looked[w] = self.sub;
                w += 1;
            }
            self.look(mem, s, w);
        }
        // (Nothing needed, the common answer: a look over the words.)
        let mut any = false;
        words(p0, p1, |w, m| any |= self.need[w] & m != 0);
        if any {
            self.take(mem, p0, p1, out);
        }
    }

    /// Windows [w0, w1): the pages the CPU wrote since the last look needed again.
    fn look(&mut self, mem: &mut impl Memory, w0: usize, w1: usize) {
        let (p0, p1) = ((w0 * WINDOW) as u64, ((w1 * WINDOW) as u64).min(self.need.len() as u64 * 64));
        let mut found = std::mem::take(&mut self.found);
        found.clear();
        self.stats.looks += 1;
        self.stats.windows += (w1 - w0) as u64;
        if mem.written(p0, p1, &mut found) {
            for &p in found.iter().filter(|&&p| p >= p0 && p < p1) {
                self.stats.written += 1;
                self.need[(p / 64) as usize] |= 1 << (p % 64);
            }
        } else {
            self.stats.untold += (w1 - w0) as u64;
            words(p0, p1, |w, m| self.need[w] |= m);
        }
        self.found = found;
    }

    /// The needed pages of [p0, p1) as runs of bytes, no longer needed.
    fn take(&mut self, mem: &mut impl Memory, p0: u64, p1: u64, out: &mut Vec<(u64, u64)>) {
        let mut list: Vec<(u64, u64)> = Vec::new();
        runs(|w| self.need[w], p0, p1, |x, y| list.push((x, y)));
        let first = out.len();
        let mut push = |a: u64, b: u64| {
            if out.len() > first {
                let l = out.last_mut().unwrap();
                if l.0 + l.1 == SPAN_BASE + a {
                    l.1 += b - a;
                    return;
                }
            }
            out.push((SPAN_BASE + a, b - a));
        };
        for (x, y) in list {
            let mut q = x;
            while q < y {
                let (e, readable) = mem.run(SPAN_BASE + q * PAGE);
                let e = (e.max(SPAN_BASE) - SPAN_BASE).div_ceil(PAGE).clamp(q + 1, y);
                // (Nothing mapped there: needed still, for when something is.)
                if !readable {
                    q = e;
                    continue;
                }
                words(q, e, |w, m| self.need[w] &= !m);
                for p in q..e {
                    let at = p * PAGE;
                    self.stats.through += mem.held(p) as u64;
                    if !bit(&self.own, p) {
                        push(at, at + PAGE);
                        continue;
                    }
                    self.stats.own += 1;
                    let mut n = 0;
                    if !mem.changed(p, &mut |s, e| {
                        n += 1;
                        push(at + s, at + e)
                    }) {
                        // (Written by the GPU while nothing was mapped there for the CPU.)
                        mem.keep(p, p + 1);
                        push(at, at + PAGE);
                        n = 1;
                    }
                    self.stats.own_runs += n;
                    self.stats.own_same += (n == 0) as u64;
                }
                q = e;
            }
        }
        self.stats.bytes += out[first..].iter().map(|x| x.1).sum::<u64>();
    }

    /// A command of the builder's writes (or may write) guest [a, a + n) on the card, where what the
    /// card lacked of it is already (`want`).
    pub fn wrote(&mut self, mem: &mut impl Memory, a: u64, n: u64) {
        if !self.marked.insert((a, n)) {
            return;
        }
        let Some((a, b)) = self.clip(a, n) else { return };
        let (p0, p1) = (a / PAGE, b.div_ceil(PAGE));
        runs(|w| !self.own[w], p0, p1, |x, y| mem.keep(x, y));
        words(p0, p1, |w, m| self.own[w] |= m);
        for g in &mut self.gpu[p0 as usize / PIECE..=(p1 as usize - 1) / PIECE] {
            *g = self.frame + 1;
        }
    }

    /// Whether the builder's GPU wrote in a 64 KiB piece of guest [a, a + n) in this frame, or in an
    /// earlier one and `kept` says the piece (its address and bytes) holds its words still.
    pub fn gpu_wrote(&self, a: u64, n: u64, kept: impl Fn(u64, u64) -> bool) -> bool {
        let Some((a, b)) = self.clip(a, n) else { return false };
        let size = PIECE as u64 * PAGE;
        (a / size..=(b - 1) / size).any(|g| match self.gpu[g as usize] {
            0 => false,
            f if f == self.frame + 1 => true,
            _ => kept(SPAN_BASE + g * size, size),
        })
    }

    /// What is known of the page at address `a`, for the log.
    pub fn said(&self, a: u64) -> String {
        let Some((x, _)) = self.clip(a, 1) else { return "outside the span".into() };
        let p = x / PAGE;
        let g = self.gpu[p as usize / PIECE];
        format!(
            "{}{}, the builder's GPU {} in its 64 KiB",
            if bit(&self.need, p) { "its page needed from the CPU" } else { "its page on the card" },
            if bit(&self.own, p) { " and written by the builder's GPU" } else { "" },
            if g == 0 {
                "never wrote".to_string()
            } else if g == self.frame + 1 {
                "wrote this frame".to_string()
            } else {
                format!("last wrote {} frames ago", self.frame + 1 - g)
            }
        )
    }

    /// The pages the card should hold as the CPU has them, of the windows looked at in this frame's
    /// submissions from `since` on, as runs of guest bytes: looked at once more first, so that what
    /// the CPU wrote meanwhile is not among them (`Builder::stale_check`).
    pub fn settled(&mut self, mem: &mut impl Memory, since: u32) -> Vec<(u64, u64)> {
        let seen: Vec<usize> = (0..self.looked.len()).filter(|&w| self.looked[w] >= since && self.looked[w] != 0).collect();
        let mut out = Vec::new();
        for w in seen {
            self.look(mem, w, w + 1);
            let (p0, p1) = ((w * WINDOW) as u64, (((w + 1) * WINDOW) as u64).min(self.need.len() as u64 * 64));
            let mut p = p0;
            while p < p1 {
                let (e, readable) = mem.run(SPAN_BASE + p * PAGE);
                let e = (e.max(SPAN_BASE) - SPAN_BASE).div_ceil(PAGE).clamp(p + 1, p1);
                for q in p..e {
                    if readable && !bit(&self.need, q) && !bit(&self.own, q) && !mem.held(q) {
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
        self.look(mem, w, w + 1);
        !bit(&self.need, p) && !mem.held(p)
    }

    /// The submission now, for `settled`.
    pub fn at(&self) -> u32 {
        self.sub
    }
}

type Words = HashMap<u64, Box<[u32; 1024]>>;

/// The words of the pages the builder's GPU wrote (by their number in the whole address space), as
/// guest memory had them at the last look or the host stored them since for the current renderer.
static KEPT: Mutex<Option<Words>> = Mutex::new(None);
/// The frame builder looks at the write watch (`start`).
static ON: AtomicBool = AtomicBool::new(false);
/// Pages kept, and words of them the host stored.
pub static KEPT_PAGES: AtomicU64 = AtomicU64::new(0);
pub static LANDED_WORDS: AtomicU64 = AtomicU64::new(0);

/// The builder starts: from now on the write watch keeps what it has not looked at.
pub fn start() {
    super::ww::half_start();
    *KEPT.lock() = Some(HashMap::new());
    ON.store(true, Ordering::Release);
}

/// The host stores the current renderer's results in guest memory while this lives, each told to
/// `note`; the builder compares no words meanwhile.
pub struct Landing(Option<MutexGuard<'static, Option<Words>>>);

pub fn landing() -> Landing {
    Landing(ON.load(Ordering::Acquire).then(|| KEPT.lock()))
}

impl Landing {
    /// These words were stored at guest address `a`.
    pub fn note(&mut self, a: u64, words: impl Iterator<Item = u32>) {
        if let Some(m) = self.0.as_mut().and_then(|g| g.as_mut()) {
            note(m, a, words);
        }
    }

    /// Guest [a, a + n) was stored to: its words as they are now.
    pub fn note_span(&mut self, a: u64, n: u64) {
        // SAFETY: memory the host has just stored to.
        self.note(a, (0..n / 4).map(|k| unsafe { std::ptr::read_volatile((a + 4 * k) as *const u32) }));
    }
}

fn note(m: &mut Words, a: u64, words: impl Iterator<Item = u32>) {
    let mut at: Option<(u64, &mut Box<[u32; 1024]>)> = None;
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
                Some(w) => at = Some((p, w)),
                None => {
                    (at, gone) = (None, Some(p));
                    continue;
                }
            }
        }
        if let Some((_, w)) = at.as_mut() {
            w[(a % PAGE / 4) as usize] = x;
            n += 1;
        }
    }
    LANDED_WORDS.fetch_add(n, Ordering::Relaxed);
}

/// Word `k` of page `p` (absolute) as guest memory has it.
fn word(p: u64, k: usize) -> u32 {
    // SAFETY: a mapped page of the game's (the callers').
    unsafe { std::ptr::read_volatile(((p * PAGE) as *const u32).add(k)) }
}

/// The runs of bytes whose words `now` says differ from `kept`, which then has them.
fn differ(kept: &mut [u32; 1024], now: impl Fn(usize) -> u32, f: &mut dyn FnMut(u64, u64)) {
    let mut start = None;
    for (k, w) in kept.iter_mut().enumerate() {
        let x = now(k);
        if *w != x {
            *w = x;
            start = start.or(Some(k));
        } else if let Some(s) = start.take() {
            f(4 * s as u64, 4 * k as u64);
        }
    }
    if let Some(s) = start {
        f(4 * s as u64, PAGE);
    }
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

    fn run(&mut self, a: u64) -> (u64, bool) {
        let (_, e, ok) = crate::mem::span_at(a);
        (e, ok)
    }

    fn held(&self, p: u64) -> bool {
        ::native::exec::held_page(SPAN_BASE + p * PAGE)
    }

    fn keep(&mut self, p0: u64, p1: u64) {
        let b = SPAN_BASE / PAGE;
        let mut g = KEPT.lock();
        let Some(m) = g.as_mut() else { return };
        let mut p = p0;
        while p < p1 {
            let (e, readable) = self.run(SPAN_BASE + p * PAGE);
            let e = (e.max(SPAN_BASE) - SPAN_BASE).div_ceil(PAGE).clamp(p + 1, p1);
            if readable {
                for q in p..e {
                    m.entry(b + q).or_insert_with(|| {
                        KEPT_PAGES.fetch_add(1, Ordering::Relaxed);
                        let mut w = Box::new([0u32; 1024]);
                        for (k, x) in w.iter_mut().enumerate() {
                            *x = word(b + q, k);
                        }
                        w
                    });
                }
            }
            p = e;
        }
    }

    fn changed(&mut self, p: u64, f: &mut dyn FnMut(u64, u64)) -> bool {
        let p = SPAN_BASE / PAGE + p;
        let mut g = KEPT.lock();
        let Some(w) = g.as_mut().and_then(|m| m.get_mut(&p)) else { return false };
        differ(w, |k| word(p, k), f);
        true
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
            self.set(p, k, x);
            note(&mut self.kept, (p * PAGE) + 4 * k as u64, [x].into_iter());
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
        fn keep(&mut self, p0: u64, p1: u64) {
            for p in p0..p1 {
                if !self.unmapped.contains(&p) && !self.kept.contains_key(&p) {
                    let w: Vec<u32> = (0..1024).map(|k| self.get(p, k)).collect();
                    self.kept.insert(p, Box::new(w.try_into().unwrap()));
                }
            }
        }
        fn changed(&mut self, p: u64, f: &mut dyn FnMut(u64, u64)) -> bool {
            let mem = &self.mem;
            let Some(w) = self.kept.get_mut(&p) else { return false };
            differ(w, |k| mem.get(&p).map_or(0, |w| w[k]), f);
            true
        }
    }

    fn at(p: u64) -> u64 {
        SPAN_BASE + p * PAGE
    }

    fn want(v: &mut Pages, m: &mut Fake, a: u64, n: u64) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        v.want(m, a, n, &mut out);
        out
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
                if bit(&v, p) {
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
        v.submission();
        assert_eq!(want(&mut v, &mut m, at(10), 2 * PAGE), [(at(11), PAGE)]);
        v.submission();
        assert_eq!(want(&mut v, &mut m, at(10), 2 * PAGE), []);
    }

    /// A write to a page of a window looked at for another range is not lost.
    #[test]
    fn a_window_keeps_what_it_found() {
        let (mut v, mut m) = (Pages::of(4096), Fake::default());
        want(&mut v, &mut m, at(0), 256 * PAGE);
        v.submission();
        m.set(3, 0, 1);
        m.set(200, 0, 1);
        assert_eq!(want(&mut v, &mut m, at(3), PAGE), [(at(3), PAGE)]);
        assert_eq!(want(&mut v, &mut m, at(199), 3 * PAGE), [(at(200), PAGE)]);
        assert_eq!(m.looks.len(), 2, "one look a window and submission");
    }

    /// Of a page the builder's GPU wrote only the CPU's own words go; the other renderer's results
    /// landing there do not.
    #[test]
    fn the_gpus_words_stay() {
        let (mut v, mut m) = (Pages::of(4096), Fake::default());
        want(&mut v, &mut m, at(20), 4 * PAGE);
        v.wrote(&mut m, at(20) + 0xe10, 2 * PAGE);
        for _ in 0..3 {
            v.end_frame();
            v.submission();
            assert_eq!(want(&mut v, &mut m, at(20), 4 * PAGE), []);
        }
        m.set(21, 4, 7);
        m.set(21, 5, 8);
        m.set(21, 1023, 9);
        m.set(22, 0, 10);
        m.set(23, 1, 11);
        m.land(20, 900, 12);
        m.land(21, 6, 13);
        v.submission();
        assert_eq!(want(&mut v, &mut m, at(20), 4 * PAGE), [(at(21) + 16, 8), (at(21) + 4092, 8), (at(23), PAGE)]);
        assert_eq!((v.stats.own, v.stats.own_same, v.stats.own_runs), (3, 1, 3));
        v.submission();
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
        v.wrote(&mut m, at(51), PAGE);
        m.unmapped.clear();
        assert_eq!(want(&mut v, &mut m, at(50), 3 * PAGE), [(at(51), PAGE)]);
        m.set(51, 2, 5);
        v.submission();
        assert_eq!(want(&mut v, &mut m, at(50), 3 * PAGE), [(at(51) + 8, 4)]);
        want(&mut v, &mut m, at(60), PAGE);
        m.held.push(60);
        assert_eq!(want(&mut v, &mut m, at(60), PAGE), []);
        assert_eq!(v.stats.through, 0);
        v.submission();
        m.set(60, 0, 1);
        assert_eq!(want(&mut v, &mut m, at(60), PAGE), [(at(60), PAGE)]);
        assert_eq!(v.stats.through, 1);
    }

    /// Where nothing can tell, every page goes again at each submission, of the GPU's the CPU's words.
    #[test]
    fn untold() {
        let (mut v, mut m) = (Pages::of(4096), Fake { dark: true, ..Default::default() });
        want(&mut v, &mut m, at(0), 4 * PAGE);
        v.wrote(&mut m, at(1), PAGE);
        v.end_frame();
        v.submission();
        m.set(1, 3, 1);
        assert_eq!(want(&mut v, &mut m, at(0), 4 * PAGE), [(at(0), PAGE), (at(1) + 12, 4), (at(2), 2 * PAGE)]);
    }

    /// Ranges outside the span, or past its end, ask for what lies in it.
    #[test]
    fn clipped() {
        let (mut v, mut m) = (Pages::of(256), Fake::default());
        assert_eq!(want(&mut v, &mut m, SPAN_BASE - 4 * PAGE, 4 * PAGE), []);
        assert_eq!(want(&mut v, &mut m, at(254), 10 * PAGE), [(at(254), 2 * PAGE)]);
        assert_eq!(want(&mut v, &mut m, at(3), 0), []);
        v.wrote(&mut m, at(255), 10 * PAGE);
        assert!(v.gpu_wrote(at(250), PAGE, |_, _| false), "the 64 KiB piece of page 255");
        assert!(!v.gpu_wrote(at(200), PAGE, |_, _| true));
        v.end_frame();
        assert!(!v.gpu_wrote(at(250), PAGE, |_, _| false));
        assert!(v.gpu_wrote(at(250), PAGE, |_, _| true));
    }

    /// The landings' words across pages, some of them kept.
    #[test]
    fn landings_are_noted() {
        let mut m: Words = HashMap::new();
        m.insert(5, Box::new([0; 1024]));
        m.insert(7, Box::new([0; 1024]));
        note(&mut m, 4 * PAGE + 4088, (1..=2 * 1024 + 4).map(|x| x as u32));
        assert_eq!((m[&5][0], m[&5][1023]), (3, 1026));
        assert_eq!((m[&7][0], m[&7][1], m[&7][2]), (2051, 2052, 0));
    }

    /// The card against a model of what it must hold, word by word: the last writer's word, the CPU or
    /// the builder's GPU, whatever else lands in guest memory. Random writes of the CPU's, commands
    /// that read and write ranges, results of the other renderer's landing on words the GPU writes,
    /// frames and submissions.
    #[test]
    fn the_card_holds_the_last_writers_words() {
        const N: u64 = 600;
        let words = [0usize, 1, 2, 3, 511, 512, 900, 1023];
        for seed in 1..=40u64 {
            let mut x = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let (mut v, mut m) = (Pages::of(N as usize), Fake::default());
            let mut card: HashMap<(u64, usize), u32> = HashMap::new();
            let mut truth: HashMap<(u64, usize), u32> = HashMap::new();
            let mut gpu: Vec<(u64, usize)> = Vec::new();
            let mut fresh = 0u32;
            for step in 0..600 {
                // Between submissions the CPU writes and results land.
                for _ in 0..x.below(12) {
                    let (p, k) = (x.below(N), words[x.below(8) as usize]);
                    fresh += 1;
                    m.set(p, k, fresh);
                    truth.insert((p, k), fresh);
                }
                for _ in 0..x.below(6) {
                    if gpu.is_empty() {
                        break;
                    }
                    let (p, k) = gpu[x.below(gpu.len() as u64) as usize];
                    // (Not over a word the CPU wrote that the card has not got: the game waits for the
                    // GPU before it writes memory of the GPU's again.)
                    if truth.get(&(p, k)) == card.get(&(p, k)) {
                        fresh += 1;
                        m.land(p, k, fresh);
                    }
                }
                if x.below(5) == 0 {
                    v.end_frame();
                }
                v.submission();
                for _ in 0..1 + x.below(3) {
                    // A command: a range of words it reads and may write.
                    let a = x.below(N * 1024 - 64);
                    let most = if x.below(4) == 0 { 40 * 1024 } else { 48 };
                    let n = 1 + x.below(most);
                    let (a, n) = (a, n.min(N * 1024 - a));
                    let mut out = Vec::new();
                    v.want(&mut m, SPAN_BASE + 4 * a, 4 * n, &mut out);
                    for (s, len) in out {
                        for w in (s - SPAN_BASE) / 4..(s - SPAN_BASE + len) / 4 {
                            let at = (w / 1024, (w % 1024) as usize);
                            card.insert(at, m.get(at.0, at.1));
                        }
                    }
                    for w in a..a + n {
                        let at = (w / 1024, (w % 1024) as usize);
                        if let Some(t) = truth.get(&at) {
                            assert_eq!(card.get(&at), Some(t), "seed {seed} step {step}: page {} word {}", at.0, at.1);
                        }
                    }
                    if x.below(2) == 0 {
                        v.wrote(&mut m, SPAN_BASE + 4 * a, 4 * n);
                        // (It writes some of what it may.)
                        for w in a..a + n {
                            let at = (w / 1024, (w % 1024) as usize);
                            if words.contains(&at.1) && x.below(3) == 0 {
                                fresh += 1;
                                card.insert(at, fresh);
                                truth.insert(at, fresh);
                                gpu.push(at);
                            }
                        }
                    }
                }
            }
        }
    }
}
