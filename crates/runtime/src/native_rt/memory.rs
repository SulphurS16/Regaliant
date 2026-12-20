//! The memory of the lists' sections seen to ahead of the builder (`scan`, `pages`, `frame`).
//!
//! What a section's commands write becomes the card's, and what they read and the card lacks is gathered
//! from the game's memory into a part of the staging buffer, section by section on a thread of its own: the
//! builder has the copies to record when it comes to the section. On the builder's thread this was 8 of the
//! 21 ms it worked in a courtyard frame (run 20261219-090247).
//!
//! **Order.** The thread takes the sections as the lists were handed over, and a section's copies (`Batch`)
//! are recorded when the builder comes to it, with those of every section before it, none sooner: the CPU
//! writes over words the card wrote in an earlier list (a counter set back for the next frame), and copied
//! too soon they would be lost under that list's results. The thread stops behind a section with a program
//! whose writes only the builder can tell, until that is walked (`Body::alone`), unless the builder needs a
//! later one first.
//!
//! **What only the builder knows.** A record it writes again may name a range its section does not
//! (`Shared::own`): taken from the pages' state then, together with what the thread has gathered of it for
//! later sections, whose copies follow in their place as well.

use super::pages::{self, Copies, Game, Pages, State};
use super::scan::{self, Body, Maker, Section};
use ::native::exec::StagePart;
use parking_lot::{Condvar, Mutex, MutexGuard};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::*};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

/// The bytes of the staging buffer that are the thread's: some six courtyard frames' copies.
pub const RING: u64 = 64 << 20;

/// The frames a larger range goes back for after it was asked for last.
const ASKED_FRAMES: u32 = 120;

/// The pages' state and what a written range's way back depends on.
pub struct Held {
    pub pages: Pages,
    /// The engine's frame memory's allocator (`engine::arena_owner`), and the large ranges the programs
    /// write outside it, with the frames each was written in so far and the last of them.
    arena: u8,
    large: crate::gpu::fx::Map<(u64, u64), (u32, u32)>,
    /// The larger ranges the programs wrote in the last frames: program, resource, address, bytes.
    lately: VecDeque<(u64, u32, u64, u64)>,
    /// Of what a program writes through a resource, the parts (offset, bytes) something read in guest
    /// memory (`learn`): they go back wherever it writes from then on.
    read: crate::gpu::fx::Map<(u64, u32), Vec<(u64, u64)>>,
    /// The larger ranges asked for (`asked`): address, bytes, the frame it was last in, and the pages that
    /// go back for that alone.
    asked: Vec<(u64, u64, u32, Vec<(usize, u64)>)>,
}

impl Held {
    /// A section's memory: what its commands write the GPU's from now on, then what they read; what the
    /// card lacks of both into `out`.
    pub(super) fn see(&mut self, b: &Body, out: &mut Copies) {
        let said = super::solo::chaining().then(|| (std::time::Instant::now(), self.pages.stats));
        let mut at = [0u64; 5];
        let mut step = |k: usize| {
            if let Some((t, _)) = &said {
                at[k] = t.elapsed().as_micros() as u64;
            }
        };
        self.pages.moment(&mut Game, b.moment);
        step(0);
        let list: Vec<(u64, u64, u64)> = b.writes.iter().map(|w| (w.0.hash, w.2, w.3)).collect();
        let mut first: Vec<usize> = Vec::with_capacity(list.len());
        self.pages.want_to_write_all(&mut Game, &list, out, &mut |i| first.push(i));
        if super::solo::on() {
            for i in first {
                let (p, r, a, n) = b.writes[i];
                self.wrote((p.hash, r), a, n);
            }
        }
        step(1);
        for &(a, n) in &b.effects {
            self.pages.want_to_write(&mut Game, 0, a, n, out);
        }
        step(2);
        for &(a, e) in &b.reads {
            self.read(a, e, out);
        }
        step(3);
        self.pages.found(out);
        step(4);
        // (While the chain is recorded: what a long one was about.)
        if let Some((_, s)) = said.filter(|_| at[4] > 500) {
            let n = self.pages.stats;
            let back = b.writes.iter().max_by_key(|w| w.3).map_or(String::new(), |w| pages::why_back(w.2, w.3));
            let most = |v: &mut dyn Iterator<Item = (u64, u64)>| v.max_by_key(|x| x.1).map_or(String::new(), |(a, n)| format!(", the largest {a:#x}+{n:#x}"));
            crate::info!(
                "half: memory: a section of {:.2} ms: begun {} us, {} written {} us ({} KiB{}), {} effects {} us, {} read {} us ({} KiB{}), the rest {} us; {} looks over {} MiB, {} pages found written, {} compared, {} kept, {} KiB to copy{back}",
                at[4] as f64 / 1e3,
                at[0],
                b.writes.len(),
                at[1] - at[0],
                b.writes.iter().map(|w| w.3).sum::<u64>() >> 10,
                most(&mut b.writes.iter().map(|w| (w.2, w.3))),
                b.effects.len(),
                at[2] - at[1],
                b.reads.len(),
                at[3] - at[2],
                b.reads.iter().map(|r| r.1 - r.0).sum::<u64>() >> 10,
                most(&mut b.reads.iter().map(|r| (r.0, r.1 - r.0))),
                at[4] - at[3],
                n.looks - s.looks,
                n.windows - s.windows,
                n.written - s.written,
                n.own - s.own,
                n.kept - s.kept,
                (n.bytes - s.bytes) >> 10
            );
        }
    }

    /// Guest [a, e) read.
    pub fn read(&mut self, mut a: u64, e: u64, out: &mut Copies) {
        while a < e {
            let n = (e - a).min(256 << 20);
            self.pages.want(&mut Game, a, n, out);
            a += n;
        }
    }

    /// A program writes guest [a, a + n) through one of its resources, what it reads of it there too.
    pub fn write(&mut self, by: (u64, u32), a: u64, n: u64, out: &mut Copies) {
        if self.pages.want_to_write(&mut Game, by.0, a, n, out) && super::solo::on() {
            self.wrote(by, a, n);
        }
    }

    /// Alone: a range a program writes for the first time in a frame: what of it goes back besides the rule
    /// (`pages::written_back`).
    fn wrote(&mut self, by: (u64, u32), a: u64, n: u64) {
        pages::whose(by, a, n);
        if n > pages::BACK_MAX || !pages::all_back(a, n) {
            if self.lately.len() >= 4096 {
                self.lately.pop_front();
            }
            self.lately.push_back((by.0, by.1, a, n));
            for &(o, m) in self.read.get(&by).into_iter().flatten().filter(|x| x.0 < n) {
                pages::back(a + o, m.min(n - o));
            }
        }
        // (A large range's first frames, `pages::FIRST_FRAMES`; the engine's frame memory, a new one each
        // time, never.)
        if n > 64 << 10 && crate::engine::owner(a) != self.arena && !pages::cards_alone(by.0) {
            let now = self.pages.frame();
            let (k, last) = self.large.entry((a, n)).or_insert((0, u32::MAX));
            if *last != now {
                *last = now;
                *k += 1;
                if *k == 1 || *k == pages::FIRST_FRAMES {
                    pages::back_for_now(a, n, *k == 1);
                }
            }
        }
    }

    /// Guest [a, a + n), which the card wrote and guest memory had not, was read there: from now on it goes
    /// back wherever its writer puts it. (A table in the engine's frame memory lies elsewhere each frame, and
    /// what was asked for there is forgotten with it: the builder stood 1 to 7 ms for 4 KiB of one in every
    /// second courtyard frame, run 20261219-095021.)
    pub fn learn(&mut self, a: u64, n: u64) {
        if n > pages::BACK_MAX {
            return;
        }
        let Some(&(h, r, x, k)) = self.lately.iter().rev().find(|w| w.2 <= a && a + n <= w.2 + w.3) else { return };
        let (o, e) = ((a - x) & !4095, (a - x + n).next_multiple_of(4096));
        let v = self.read.entry((h, r)).or_default();
        if v.len() >= 16 || v.iter().any(|p| p.0 <= o && e <= p.0 + p.1) {
            return;
        }
        v.push((o, e - o));
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Relaxed) < 64 {
            crate::info!("half: memory: what program {h:016x} writes through resource {r} at +{o:#x}, {:#x} bytes ({a:#x} now, of {x:#x}+{k:#x}), is read in guest memory: it goes back from now on", e - o);
        }
    }

    /// Guest [a, a + n) was asked for: it goes back from now on, a larger one until nobody has asked for it
    /// for `ASKED_FRAMES`. (A texture read once from memory a program writes every frame, 3.75 MiB, went back
    /// in every frame from then on, a third of all that did, and was compared again each time: 2.2 ms of a
    /// courtyard frame, run 20261219-095524.)
    pub fn asked(&mut self, a: u64, n: u64) {
        let now = self.pages.frame();
        if n <= pages::BACK_MAX {
            pages::back(a, n);
        } else if let Some(x) = self.asked.iter_mut().find(|x| (x.0, x.1) == (a, n)) {
            x.2 = now;
        } else {
            let new = pages::back_new(a, n);
            self.asked.push((a, n, now, new));
        }
    }

    pub fn end_frame(&mut self) {
        let now = self.pages.frame();
        self.asked.retain_mut(|x| {
            let keep = x.2 + ASKED_FRAMES >= now;
            if !keep {
                pages::back_no_more(&x.3);
            }
            keep
        });
        self.pages.end_frame();
        self.arena = crate::engine::arena_owner();
    }
}

/// A section's copies, gathered in the staging buffer: the offset there, the guest address, the bytes.
pub struct Batch {
    index: u64,
    pub copies: Vec<(u64, u64, u64)>,
    /// How far the ring is used with it, as a position that only grows.
    pub end: u64,
    /// More than the ring had room for: the builder copies it.
    pub rest: Option<Copies>,
}

enum Step {
    Section(Arc<Section>),
    /// A frame's last section came before this.
    End,
}

/// What the thread and the builder share.
pub struct Shared {
    held: Mutex<Held>,
    pub state: Arc<State>,
    /// Sections are seen to ahead.
    ahead: bool,
    steps: Mutex<VecDeque<Step>>,
    more: Condvar,
    /// The sections so far; those whose pages the thread took up (told before it does), and those whose
    /// batch is there.
    sections: AtomicU64,
    begun: AtomicU64,
    done: AtomicU64,
    batches: Mutex<VecDeque<Batch>>,
    /// The ring's bytes the card is through with, as a position.
    free: AtomicU64,
    /// The section the builder waits for (0: none).
    needed: AtomicU64,
}

static SHARED: OnceLock<Arc<Shared>> = OnceLock::new();

/// Sections' nanoseconds on the thread, their copies' bytes; batches left to the builder for want of room;
/// ranges only the builder knew of, those of them parts of later batches went with, and the written ones
/// among these (the CPU's words of a later list under this one's results); stops behind a section.
pub static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// The builder starts: with `part` of the staging buffer the sections are seen to ahead.
/// `DS_HALF_MEMORY=0`: by the builder as it comes to them.
pub fn start(pages: Pages, part: Option<StagePart>) -> Arc<Shared> {
    let part = part.filter(|_| std::env::var("DS_HALF_MEMORY").ok().as_deref() != Some("0"));
    let s = Arc::new(Shared {
        state: pages.state(),
        held: Mutex::new(Held { pages, arena: crate::engine::arena_owner(), large: Default::default(), lately: Default::default(), read: Default::default(), asked: Vec::new() }),
        ahead: part.is_some(),
        steps: Default::default(),
        more: Condvar::new(),
        sections: AtomicU64::new(0),
        begun: AtomicU64::new(0),
        done: AtomicU64::new(0),
        batches: Default::default(),
        free: AtomicU64::new(0),
        needed: AtomicU64::new(0),
    });
    let _ = SHARED.set(s.clone());
    if let Some(p) = part {
        let t = s.clone();
        let _ = std::thread::Builder::new().name("native-memory".into()).spawn(move || t.run(Ring { part: p, head: 0 }));
    }
    s
}

/// A section's number, where its memory is seen to ahead (0: the builder sees to it).
pub fn number() -> u64 {
    SHARED.get().filter(|s| s.ahead).map_or(0, |s| s.sections.fetch_add(1, AcqRel) + 1)
}

/// A section with a number, in their order.
pub(super) fn push(s: Arc<Section>) {
    if let Some(m) = SHARED.get() {
        m.steps.lock().push_back(Step::Section(s));
        m.more.notify_one();
    }
}

/// Alone: the list just cut was a frame's last.
pub fn end_frame() {
    if let Some(m) = SHARED.get().filter(|s| s.ahead) {
        m.steps.lock().push_back(Step::End);
        m.more.notify_one();
    }
}

/// The thread's part of the staging buffer, used round and round.
struct Ring {
    part: StagePart,
    /// Its next byte, as a position that only grows.
    head: u64,
}

impl Ring {
    /// Room for `n` bytes, where the card is through with it up to `free`: the offset in the ring.
    fn room(&mut self, n: u64, free: u64) -> Option<u64> {
        let (size, n) = (self.part.size, n.next_multiple_of(64));
        let at = self.head % size;
        let h = if at + n > size { self.head + size - at } else { self.head };
        if n > size || h + n - free > size {
            return None;
        }
        self.head = h + n;
        Some(h % size)
    }

    /// The copies of `out` gathered in it; all or none.
    fn gather(&mut self, out: &Copies, free: u64) -> Option<Vec<(u64, u64, u64)>> {
        let from = self.head;
        let runs = out.runs.iter().map(|&(a, n)| (a, a as *const u8, n));
        let kept = out.kept.iter().map(|k| {
            let w = out.words(k);
            (k.0, w.as_ptr() as *const u8, 4 * w.len() as u64)
        });
        let mut list: Vec<(u64, u64, u64)> = Vec::with_capacity(out.runs.len() + out.kept.len());
        let mut copies: Vec<(usize, usize, usize)> = Vec::with_capacity(out.runs.len() + out.kept.len());
        for (a, src, n) in runs.chain(kept) {
            let Some(at) = self.room(n, free) else {
                self.head = from;
                return None;
            };
            copies.push((src as usize, self.part.ptr as usize + at as usize, n as usize));
            list.push((self.part.at + at, a, n));
        }
        // SAFETY: readable memory of the game's (`Pages::take`), or words of `out`; the ring's bytes ours
        // until the card has copied them (`free`), each copy's its own.
        let copy = |&(src, dst, n): &(usize, usize, usize)| unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n) };
        // (Many of them on the worker pool, by their number: nearly all are pages or less.)
        const GROUP: usize = 32;
        if copies.len() >= 3 * GROUP && copies.iter().map(|c| c.2).sum::<usize>() >= 512 << 10 {
            crate::gpu::pool::for_each(copies.len().div_ceil(GROUP), &|g| copies[g * GROUP..((g + 1) * GROUP).min(copies.len())].iter().for_each(copy));
        } else {
            copies.iter().for_each(copy);
        }
        Some(list)
    }
}

impl Shared {
    pub fn ahead(&self) -> bool {
        self.ahead
    }

    pub fn lock(&self) -> MutexGuard<'_, Held> {
        self.held.lock()
    }

    fn run(&self, mut ring: Ring) {
        crate::thread::pin_native();
        let mut maker = Maker::default();
        while !crate::gpu::shutting_down() {
            let step = {
                let mut g = self.steps.lock();
                if g.is_empty() {
                    self.more.wait_for(&mut g, Duration::from_millis(50));
                }
                g.pop_front()
            };
            match step {
                Some(Step::Section(s)) => self.section(&s, &mut maker, &mut ring),
                Some(Step::End) => self.held.lock().end_frame(),
                None => {}
            }
        }
    }

    fn section(&self, s: &Arc<Section>, maker: &mut Maker, ring: &mut Ring) {
        // (Its records first: nobody is kept from the pages meanwhile.)
        s.made(maker);
        let t = std::time::Instant::now();
        super::solo::delay(super::solo::Stage::Memory);
        let mut out = Copies::default();
        let alone = {
            let b = s.body();
            let mut g = self.held.lock();
            self.begun.store(s.index, SeqCst);
            g.see(&b, &mut out);
            b.alone
        };
        let mut batch = Batch { index: s.index, copies: Vec::new(), end: 0, rest: None };
        if !out.is_empty() {
            match ring.gather(&out, self.free.load(Acquire)) {
                Some(v) => {
                    STATS[1].fetch_add(v.iter().map(|c| c.2).sum(), Relaxed);
                    batch.copies = v;
                    out.clear();
                }
                None => {
                    STATS[2].fetch_add(1, Relaxed);
                    batch.rest = Some(out);
                }
            }
        }
        batch.end = ring.head;
        self.batches.lock().push_back(batch);
        self.done.store(s.index, SeqCst);
        super::solo::mark("seen", s.index, t.elapsed().as_nanos() as u64);
        s.seen();
        STATS[0].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        if alone {
            STATS[6].fetch_add(1, Relaxed);
            scan::wait_walked(|| s.walked() || self.needed.load(SeqCst) > s.index || crate::gpu::shutting_down());
        }
    }

    /// The builder waits for section `index` (0: no longer).
    pub fn need(&self, index: u64) {
        self.needed.store(index, SeqCst);
        if index != 0 {
            scan::wake();
        }
    }

    /// The copies of the sections up to `index`, in their order.
    pub fn batches(&self, index: u64) -> Vec<Batch> {
        let mut g = self.batches.lock();
        let n = g.iter().take_while(|b| b.index <= index).count();
        g.drain(..n).collect()
    }

    /// The card is through with the ring's bytes up to position `end`.
    pub fn freed(&self, end: u64) {
        self.free.fetch_max(end, AcqRel);
    }

    /// A range only the builder knows of, the pages' state held (`lock`): what the thread has gathered of
    /// it for later sections, to copy now as well; taken out of theirs where the range is written.
    pub fn own(&self, a: u64, n: u64, written: bool) -> (Vec<(u64, u64, u64)>, Vec<(u64, u64)>) {
        // (The section whose pages it took up last is not in its batch yet.)
        let begun = self.begun.load(SeqCst);
        while self.done.load(SeqCst) < begun {
            std::hint::spin_loop();
        }
        STATS[3].fetch_add(1, Relaxed);
        let (lo, hi) = (a & !4095, a.saturating_add(n + 4095) & !4095);
        let mut parts = Vec::new();
        let mut runs = Vec::new();
        let mut g = self.batches.lock();
        for b in g.iter_mut() {
            let first = parts.len();
            parts.extend(b.copies.iter().filter_map(|&c| within(c, lo, hi)));
            if let Some(r) = &b.rest {
                runs.extend(r.runs.iter().filter_map(|&(x, k)| within((x, x, k), lo, hi).map(|c| (c.1, c.2))));
            }
            if written && parts.len() > first {
                b.copies = b.copies.iter().flat_map(|&c| without(c, lo, hi)).collect();
            }
        }
        if !parts.is_empty() || !runs.is_empty() {
            STATS[4].fetch_add(1, Relaxed);
            STATS[5].fetch_add(written as u64, Relaxed);
        }
        (parts, runs)
    }
}

/// The part of a copy (offset, guest address, bytes) to guest [lo, hi).
fn within((at, a, n): (u64, u64, u64), lo: u64, hi: u64) -> Option<(u64, u64, u64)> {
    let (x, y) = (a.max(lo), (a + n).min(hi));
    (x < y).then(|| (at + (x - a), x, y - x))
}

/// The parts of a copy outside guest [lo, hi).
fn without((at, a, n): (u64, u64, u64), lo: u64, hi: u64) -> impl Iterator<Item = (u64, u64, u64)> {
    let e = a + n;
    let (l, r) = (e.min(lo).saturating_sub(a), e.saturating_sub(a.max(hi)));
    let all = [(at, a, l), (at + (n - r.min(n)), e - r, r)];
    all.into_iter().filter(|c| c.2 > 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_of_a_copy() {
        let c = (100, 0x1000, 0x3000);
        assert_eq!(within(c, 0x2000, 0x3000), Some((100 + 0x1000, 0x2000, 0x1000)));
        assert_eq!(within(c, 0x0, 0x1800), Some((100, 0x1000, 0x800)));
        assert_eq!((within(c, 0x4000, 0x5000), within(c, 0, 0x1000)), (None, None));
        let left = |lo, hi| without(c, lo, hi).collect::<Vec<_>>();
        assert_eq!(left(0x2000, 0x3000), [(100, 0x1000, 0x1000), (100 + 0x2000, 0x3000, 0x1000)]);
        assert_eq!(left(0, 0x2000), [(100 + 0x1000, 0x2000, 0x2000)]);
        assert_eq!(left(0x3000, 0x9000), [(100, 0x1000, 0x2000)]);
        assert_eq!(left(0x1000, 0x4000), []);
        assert_eq!(left(0x4000, 0x5000), [c]);
        assert_eq!(left(0, 0x1000), [c]);
    }

    /// The ring's bytes are used again only once the card is through with them, a range never over its end.
    #[test]
    fn a_ring_used_round() {
        let mut room = vec![0u8; 1024];
        let mut r = Ring { part: StagePart { ptr: room.as_mut_ptr(), at: 4096, size: 1024 }, head: 0 };
        assert_eq!((r.room(400, 0), r.room(400, 0), r.head), (Some(0), Some(448), 896));
        assert_eq!((r.room(400, 0), r.head), (None, 896));
        assert_eq!((r.room(400, 448), r.head), (Some(0), 1024 + 448));
        assert_eq!((r.room(2000, u64::MAX / 2), r.room(64, 448)), (None, None));
        assert_eq!(r.room(64, 896), Some(448));
    }
}
