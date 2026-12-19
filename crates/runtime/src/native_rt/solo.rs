//! `DS_HALF_ALONE=1`: the new renderer's frame builder (`frame`) alone. The current renderer gets no
//! submission and makes no picture; the builder answers the game itself:
//!
//! - **What the game waits for** (labels, clock stamps, interrupts, flips, the texture statistics):
//!   made by the guest thread once the builder's card has passed the point (`exec::solo_send`).
//! - **What its card wrote** comes to guest memory before them, word by word, by the executor's own
//!   written-bit marks and gathers, as the current renderer's does.
//! - **Memory**: nothing is held. The engine writes a block again only once a label says the card is
//!   done with it, and those labels are the builder's now, so a command's memory stands until the
//!   builder has read it, as on the console.
//! - **The game's reads without a label** (the culling's counts and masks, the engine's readbacks:
//!   the console's card had always run them by then) wait here for the builder (`wait_writes`).
//! - **The picture**: the display buffer at each flip copied into one of the presenter's slots
//!   (`Show`), shown through a swapchain of the builder's device.

use super::exec::Done;
use ::native::exec::{Exec, NImage};
use ash::vk;
use parking_lot::{Condvar, Mutex};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::*};
use std::time::{Duration, Instant};

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_HALF_ALONE").ok().as_deref() == Some("1"))
}

/// Submissions the engine handed over, those the builder walked as far as their waits let it, and the
/// last mark it sent after them; the marks the guest thread has come to.
static HANDED: AtomicU64 = AtomicU64::new(0);
static WALKED: AtomicU64 = AtomicU64::new(0);
static SENT: AtomicU64 = AtomicU64::new(0);
static ARRIVED: AtomicU64 = AtomicU64::new(0);
static GATE: Mutex<()> = Mutex::new(());
static MOVED: Condvar = Condvar::new();
/// The game's reads that waited, their microseconds, those given up at their limit.
static READS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The engine hands a submission over: its number.
pub fn handed() -> u64 {
    HANDED.fetch_add(1, AcqRel) + 1
}

fn moved() {
    let _g = GATE.lock();
    MOVED.notify_all();
}

/// Everything up to the builder's mark `n` is in guest memory (the guest thread).
pub fn arrived(n: u64) {
    ARRIVED.fetch_max(n, AcqRel);
    moved();
}

/// The builder has walked the submissions up to number `n` as far as it can.
pub fn walked(n: u64) {
    WALKED.fetch_max(n, AcqRel);
    moved();
}

/// The game reads what its card may have written in `ranges`: waits until what the submissions
/// handed over so far write is in guest memory, at most `limit`. (A list that itself waits for
/// something later is not waited for: nothing could bring it while the game stands here.)
pub fn wait_writes(_ranges: &[(u64, u64)], limit: Duration) -> Option<bool> {
    let want = HANDED.load(Acquire);
    let here = || WALKED.load(Acquire) >= want && ARRIVED.load(Acquire) >= SENT.load(Acquire);
    if here() {
        return None;
    }
    let t = Instant::now();
    READS[0].fetch_add(1, Relaxed);
    let mut g = GATE.lock();
    while !here() {
        let left = limit.saturating_sub(t.elapsed());
        if left.is_zero() || crate::gpu::shutting_down() {
            READS[2].fetch_add(1, Relaxed);
            break;
        }
        MOVED.wait_for(&mut g, left.min(Duration::from_millis(2)));
    }
    drop(g);
    READS[1].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
    Some(here())
}

/// The reads' waits since the last call: how many, their milliseconds, those given up.
pub fn reads() -> (u64, f64, u64) {
    (READS[0].swap(0, Relaxed), READS[1].swap(0, Relaxed) as f64 / 1e3, READS[2].swap(0, Relaxed))
}

/// The submissions the engine may be ahead of the builder's walk: past them its submitting thread
/// waits. `DS_HALF_ALONE_AHEAD=<n>`, 120 by default (about three courtyard frames); 0 in step.
fn ahead() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_HALF_ALONE_AHEAD").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(120))
}

/// The engine's thread after it handed submission `n` over: not more than `ahead` before the walk.
pub fn throttle(n: u64) {
    let (t, ahead) = (Instant::now(), ahead());
    let mut g = GATE.lock();
    while WALKED.load(Acquire) + ahead < n && t.elapsed() < Duration::from_secs(60) && !crate::gpu::shutting_down() {
        MOVED.wait_for(&mut g, Duration::from_millis(5));
    }
}

/// What the builder has gathered for the guest thread since the last point.
#[derive(Default)]
pub struct Acts {
    list: Vec<Done>,
    /// Ranges its copies wrote in video memory, for guest memory.
    ranges: Vec<(u64, u64)>,
    /// Its programs wrote memory since the last gather.
    pub wrote: bool,
}

impl Acts {
    pub fn write(&mut self, a: u64, vals: &[u32]) {
        self.list.push(Done::Write(a, vals.to_vec()));
    }
    pub fn clock(&mut self, a: u64) {
        self.list.push(Done::Clock(a));
    }
    pub fn interrupt(&mut self, context: u32) {
        self.list.push(Done::Eop(context));
    }
    pub fn copy(&mut self, src: u64, dst: u64, n: u64) {
        self.list.push(Done::Copy(src, dst, n));
    }
    pub fn statistics(&mut self, buf: u64, reset: bool) {
        self.list.push(Done::Lod(buf, reset));
    }
    /// A copy or fill of the card's wrote guest [a, a + n).
    pub fn range(&mut self, a: u64, n: u64) {
        if n > 0 {
            self.ranges.push((a, n));
            self.wrote = true;
        }
    }

    /// A flip of the game's: its ticket taken (waiting for room in the display's queue), shown once
    /// the card is done with the work before it.
    pub fn flip(&mut self, handle: i32, index: i32, arg: i64) {
        use crate::hle::libs::videoout;
        let t = Instant::now();
        let mut r = videoout::reserve_flip(handle, index, arg, 0);
        while r == Err(videoout::ERR_FLIP_QUEUE_FULL) && !crate::gpu::shutting_down() && t.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_micros(300));
            r = videoout::reserve_flip(handle, index, arg, 0);
        }
        match r {
            Ok(t) => self.list.push(Done::Commit(t)),
            Err(e) => crate::warn!("half: alone: the flip of buffer {index} (handle {handle:#x}) failed ({e:#x})"),
        }
        crate::gpu::FRAMES.fetch_add(1, Relaxed);
    }

    /// A point: the work so far submitted, what it wrote and the acts handed to the guest thread.
    pub fn send(&mut self, ex: &mut Exec) -> Result<(), String> {
        if self.list.is_empty() && !self.wrote {
            return Ok(());
        }
        let n = SENT.load(Acquire) + 1;
        let mut list = std::mem::take(&mut self.list);
        list.push(Done::Mark(n));
        let mut ranges = std::mem::take(&mut self.ranges);
        ranges.sort_unstable();
        let mut joined: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
        for (a, n) in ranges {
            match joined.last_mut() {
                Some(l) if a <= l.0 + l.1 => l.1 = l.1.max(a + n - l.0),
                _ => joined.push((a, n)),
            }
        }
        SENT.store(n, Release);
        let r = super::exec::solo_send(ex, list, std::mem::take(&mut self.wrote), &joined);
        if r.is_err() {
            arrived(n);
        }
        r
    }
}

/// The window's pictures: the presenter's slots on the builder's device.
#[derive(Default)]
pub struct Show {
    open: Option<(u32, u32, vk::Format)>,
    /// No presenter: the window shows nothing.
    none: bool,
    slots: [u64; ::native::exec::SHARE_SLOTS],
    n: u64,
    pub skipped: u64,
}

impl Show {
    fn open(&mut self, ex: &mut Exec, w: u32, h: u32, f: vk::Format) -> Result<(), String> {
        let slots = ex.share_open_local(w, h, f)?;
        let (d, t) = ex.timeline_probe();
        super::present::set_probe(d, t);
        if let Err(e) = super::present::attach_own(&ex.gpu, t, slots, w, h, f, self.n + 1) {
            let _ = ex.share_close();
            return Err(e);
        }
        self.slots = Default::default();
        self.open = Some((w, h, f));
        Ok(())
    }

    /// The picture in `img` of the display buffer at `addr`, flip `flip`, to the window, after the
    /// work recorded so far; a shot the tests asked for taken of it too.
    pub fn show(&mut self, ex: &mut Exec, img: &NImage, addr: u64, flip: u64) {
        let want = (img.desc.width, img.desc.height, img.desc.format);
        if self.none || want.0 == 0 || want.1 == 0 {
            return;
        }
        if let Some((path, half)) = super::present::take_shot() {
            let bytes = want.0 as u64 * want.1 as u64 * crate::gpu::images::texel_bytes(want.2) as u64;
            match ex.read_level(img, 0, 0, 1, bytes).ok().and_then(|raw| super::images::shown_bgra(want.2, &raw)) {
                Some(bgra) => super::present::write_shot(path, want.0, want.1, &bgra, half),
                None => super::present::shot_dropped(),
            }
        }
        if self.open != Some(want) {
            let r = if self.open.is_some() {
                super::present::own_retire();
                ex.share_close()
            } else {
                Ok(())
            };
            if let Err(e) = r.and_then(|()| self.open(ex, want.0, want.1, want.2)) {
                crate::error!("half: alone: no presenter ({e}): the window shows nothing");
                self.none = true;
                return;
            }
            crate::info!("half: alone: the window's pictures: {}x{} {:?}", want.0, want.1, want.2);
        }
        // (A slot is free once the window is done with its picture or a newer one.)
        let done = super::present::consumed();
        let Some(slot) = (0..self.slots.len()).find(|&s| self.slots[s] <= done) else {
            self.skipped += 1;
            return;
        };
        match ex.share_copy(img, slot, None, None) {
            Ok(ready) => {
                self.n += 1;
                self.slots[slot] = self.n;
                super::present::publish(super::present::Picture { addr, tag: 0, flip, width: want.0, height: want.1, px: super::present::Pixels::Slot { slot, n: self.n, ready }, fg: false, fgx: false });
            }
            Err(e) => {
                static N: AtomicU64 = AtomicU64::new(0);
                if N.fetch_add(1, Relaxed) < 8 {
                    crate::warn!("half: alone: a picture not copied for the window: {e}");
                }
            }
        }
    }
}
