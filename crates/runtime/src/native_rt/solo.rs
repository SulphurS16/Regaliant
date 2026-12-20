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

/// What of the programs' results goes back to guest memory (`DS_HALF_ALONE_RETURN`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Returns {
    /// What something reads, and the pages both the card and the CPU write in (`pages::back`).
    Read,
    /// All of it (`all`).
    All,
    /// All of it, with a count of what the rule would not have seen (`check`).
    Check,
}

pub fn returns() -> Returns {
    static R: OnceLock<Returns> = OnceLock::new();
    *R.get_or_init(|| match std::env::var("DS_HALF_ALONE_RETURN").ok().as_deref() {
        Some("all") => Returns::All,
        Some("check") => Returns::Check,
        _ => Returns::Read,
    })
}

/// Spans the game reads of which nothing went back yet: asked for, and the last served.
static FETCH: Mutex<(Vec<(u64, u64)>, u64)> = Mutex::new((Vec::new(), 0));
static SERVED: AtomicU64 = AtomicU64::new(0);

/// The builder's, at a point: the spans asked for since the last, and the number to hand `served`.
pub fn fetches() -> Option<(Vec<(u64, u64)>, u64)> {
    let mut g = FETCH.lock();
    (!g.0.is_empty()).then(|| (std::mem::take(&mut g.0), g.1))
}

/// The spans asked for up to number `n` are in guest memory.
pub fn served(n: u64) {
    SERVED.fetch_max(n, AcqRel);
    moved();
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

/// The chain of some frames, for the speed work: what each side did when (nanoseconds, what, two
/// numbers), written once the frames are over. `half chain <frames>`.
static CHAIN: Mutex<(u64, Vec<(u64, &'static str, u64, u64)>)> = Mutex::new((0, Vec::new()));
static CHAINING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn chain(frames: u64) {
    *CHAIN.lock() = (frames + 1, Vec::with_capacity(1 << 16));
    NAMED.lock().clear();
    CHAINING.store(true, Release);
}

/// Something happened in the chain.
pub fn mark(what: &'static str, a: u64, b: u64) {
    if CHAINING.load(Relaxed) {
        let t = ::native::exec::clock_ns();
        let mut g = CHAIN.lock();
        if g.1.len() < 1 << 18 {
            g.1.push((t, what, a, b));
        }
    }
}

/// The chain is being recorded.
pub fn chaining() -> bool {
    CHAINING.load(Relaxed)
}

/// The clock at the last chain's first mark.
static CHAIN_START: AtomicU64 = AtomicU64::new(0);

pub fn chain_start() -> u64 {
    CHAIN_START.load(Acquire)
}

/// At a frame's end: whether the frames asked for are over and their chain is written.
pub fn chain_over() -> bool {
    if !CHAINING.load(Relaxed) {
        return false;
    }
    let list = {
        let mut g = CHAIN.lock();
        g.0 -= 1;
        if g.0 > 0 {
            return false;
        }
        let list = std::mem::take(&mut g.1);
        CHAIN_START.store(list.first().map_or(0, |x| x.0), Release);
        CHAINING.store(false, Release);
        list
    };
    let t0 = chain_start();
    let stacks: String = LET_GO.lock().drain(..).map(|(t, tid, s)| format!("{:.1},{tid},{}\n", (t as f64 - t0 as f64) / 1e3, s.iter().map(|a| format!("{a:x}")).collect::<Vec<_>>().join(" "))).collect();
    let _ = crate::run_dir().map(|d| std::fs::write(d.join("half-stacks.csv"), stacks));
    let text: String = std::iter::once("us,what,a,b\n".to_string()).chain(list.iter().map(|x| format!("{:.1},{},{},{}\n", (x.0 - t0) as f64 / 1e3, x.1, x.2, x.3))).collect();
    crate::run_dir().is_some_and(|d| std::fs::write(d.join("half-chain.csv"), text).is_ok())
}

/// While the chain is recorded: where the engine's jobs let go of their threads to wait (on the chain's clock, the
/// thread, the game's return addresses), into `half-stacks.csv` beside it.
type LetGo = (u64, u32, Vec<u64>);
static LET_GO: Mutex<Vec<LetGo>> = Mutex::new(Vec::new());

pub fn let_go() {
    if CHAINING.load(Relaxed) {
        let t = ::native::exec::clock_ns();
        let s = crate::exception::current_guest_returns(16, &|a| crate::mem::readable(a, 8));
        // SAFETY: no conditions.
        LET_GO.lock().push((t, unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }, s));
    }
}

/// The stages of the line a frame goes through (`delay`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Stage {
    Engine,
    Scan,
    Make,
    Memory,
    Builder,
    Record,
    Guest,
    Card,
}

/// `DS_HALF_DELAY=<stage>:<ns>` (a measure): that stage takes so much longer, the engine at each list it hands
/// over, the recording worker at each list and batch of its, the guest thread at each submission's results, the
/// others at each section; `card:<bytes>`: so much more filled at each submission. How much longer a frame takes
/// with it tells how much the frames hang on that stage: the stages wait for each other, and the busiest is not
/// always the one that counts (2026-12-20).
pub fn delay(at: Stage) {
    static D: OnceLock<Option<(Stage, u64)>> = OnceLock::new();
    let d = D.get_or_init(|| {
        let v = std::env::var("DS_HALF_DELAY").ok()?;
        let (s, n) = v.split_once(':')?;
        use Stage::*;
        let s = [Engine, Scan, Make, Memory, Builder, Record, Guest, Card].into_iter().find(|x| format!("{x:?}").eq_ignore_ascii_case(s))?;
        let n = n.trim().parse().ok()?;
        match s {
            Record => ::native::exec::DELAY_RECORD.store(n, Relaxed),
            Card => ::native::exec::DELAY_CARD.store(n, Relaxed),
            _ => {}
        }
        crate::info!("half: alone: a measure: {s:?} slower by {n} (DS_HALF_DELAY)");
        Some((s, n))
    });
    if let Some((_, n)) = d.filter(|d| d.0 == at) {
        ::native::exec::spend(n);
    }
}

/// The last mark sent.
pub fn sent() -> u64 {
    SENT.load(Acquire)
}

/// Moments in the engine's time: one each time it hands a submission over, and one each time the
/// builder finds a wait of the card's that the CPU has released. What a command reads, the CPU wrote
/// before its submission's moment or its last such wait's (`Pages::moment`).
static MOMENTS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);

/// A moment, now.
pub fn moment() -> u32 {
    let m = MOMENTS.fetch_add(1, SeqCst) + 1;
    wake_looker();
    m
}

/// The thread that looks ahead (`pages::look_ahead`), told of each moment.
static LOOKER: OnceLock<std::thread::Thread> = OnceLock::new();

pub fn looker(t: std::thread::Thread) {
    let _ = LOOKER.set(t);
}

pub fn wake_looker() {
    if let Some(t) = LOOKER.get() {
        t.unpark();
    }
}

/// The moments so far.
pub fn moments() -> u32 {
    MOMENTS.load(SeqCst)
}

fn moved() {
    let _g = GATE.lock();
    MOVED.notify_all();
}

/// The marks that came before ones sent earlier (`Acts::send_aside`), and how many ever did.
static EARLY: Mutex<std::collections::BTreeSet<u64>> = Mutex::new(std::collections::BTreeSet::new());
static EARLIER: AtomicU64 = AtomicU64::new(0);

/// What the builder sent with mark `n` is in guest memory (a guest thread): `ARRIVED` the last mark up to which
/// all is.
pub fn arrived(n: u64) {
    {
        let mut g = EARLY.lock();
        let mut k = ARRIVED.load(Acquire);
        if n == k + 1 {
            k = n;
            while g.remove(&(k + 1)) {
                k += 1;
            }
            ARRIVED.store(k, Release);
        } else if n > k {
            g.insert(n);
            EARLIER.fetch_add(1, AcqRel);
        }
    }
    mark("arrived", n, 0);
    moved();
}

/// What was sent with mark `n` is in guest memory.
fn there(n: u64) -> bool {
    ARRIVED.load(Acquire) >= n || EARLY.lock().contains(&n)
}

/// The builder has walked the submissions up to number `n` as far as it can.
pub fn walked(n: u64) {
    WALKED.fetch_max(n, AcqRel);
    moved();
}

/// What the builder's commands may have written of guest memory and is not there yet: from, to, and the
/// mark it comes with, in their order.
static WRITES: Mutex<std::collections::VecDeque<(u64, u64, u64)>> = Mutex::new(std::collections::VecDeque::new());

/// What each list handed over and not walked to its end may write (`scan`), by its number, in their
/// order; and the last one scanned.
static PLANS: Mutex<std::collections::VecDeque<(u64, std::sync::Arc<super::scan::Plan>)>> = Mutex::new(std::collections::VecDeque::new());
static SCANNED: AtomicU64 = AtomicU64::new(0);
/// The lists walked to their end so far, as `ended` is told of them.
static OVER: AtomicU64 = AtomicU64::new(0);
/// The lists walked to their end before they were scanned.
static ENDED: Mutex<std::collections::BTreeSet<u64>> = Mutex::new(std::collections::BTreeSet::new());

/// The lists scanned beyond the first not scanned yet.
static LATER: Mutex<std::collections::BTreeSet<u64>> = Mutex::new(std::collections::BTreeSet::new());

/// List `n` scanned, what it may write and name known: by whoever made its last record, the lists in any
/// order (`SCANNED`: all up to it are).
pub fn scanned(n: u64, plan: super::scan::Plan) {
    if CHAINING.load(Relaxed) {
        NAMED.lock().push((n, plan.names.clone(), plan.vague));
    }
    {
        let mut g = PLANS.lock();
        if !ENDED.lock().remove(&n) {
            g.push_back((n, std::sync::Arc::new(plan)));
        }
        let mut later = LATER.lock();
        later.insert(n);
        let mut k = SCANNED.load(Acquire);
        while later.remove(&(k + 1)) {
            k += 1;
        }
        SCANNED.store(k, Release);
    }
    moved();
}

/// The builder has walked these lists to their end, and what they may have written is told (`WRITES`).
pub fn ended(lists: &mut Vec<u64>) {
    if lists.is_empty() || super::scan::how() == super::scan::How::Off {
        lists.clear();
        return;
    }
    let mut g = PLANS.lock();
    let k = lists.len() as u64;
    for n in lists.drain(..) {
        match g.iter().position(|p| p.0 == n) {
            Some(i) => _ = g.remove(i),
            None if n > SCANNED.load(Acquire) => _ = ENDED.lock().insert(n),
            None => {}
        }
    }
    OVER.fetch_add(k, AcqRel);
}

/// With `DS_HALF_ALONE_SCAN=check`: what list `n` may write, waited for at most a second.
pub fn plan_of(n: u64) -> Option<std::sync::Arc<super::scan::Plan>> {
    let t = Instant::now();
    while SCANNED.load(Acquire) < n && t.elapsed() < Duration::from_secs(1) {
        std::thread::yield_now();
    }
    PLANS.lock().iter().find(|p| p.0 == n).map(|p| p.1.clone())
}

/// The mark after which the last write so far over `ranges` is in guest memory (0: it is).
fn last_write(writes: &std::collections::VecDeque<(u64, u64, u64)>, ranges: &[(u64, u64)]) -> u64 {
    writes.iter().rev().find(|w| ranges.iter().any(|&(a, n)| w.0 < a + n && a < w.1)).map_or(0, |w| w.2)
}

/// The game reads what its card may have written in `ranges`: waits until those of the submissions
/// handed over so far that may write there (`scan`) are walked and the last write of theirs there is in
/// guest memory, at most `limit`. (A list that itself waits for something later is waited for only until
/// all are walked as far as they go: nothing could bring it while the game stands here. Until 2026-12-19 everything they wrote was waited for: 10-14 ms of a frame's 84 for an
/// entry of a ring an earlier frame had filled, run 20261219-034140.)
pub fn wait_writes(ranges: &[(u64, u64)], limit: Duration) -> Option<bool> {
    // (Memory whose results did not go back so far: they do from now on, and what the card holds of
    // it comes over now.)
    let mut asked = 0;
    for &(a, n) in ranges.iter().filter(|&&(a, n)| n > 0 && !super::pages::all_back(a, n)) {
        // (Of pages no program has written in there is nothing to fetch: they go back from now on.)
        let behind = super::pages::behind(a, n);
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Relaxed) < 32 {
            crate::info!("half: alone: the game reads {a:#x}+{n:#x}, which did not go back so far: from now on it does{}", if behind { ", and what the card holds of it is fetched" } else { "" });
        }
        if behind {
            let mut g = FETCH.lock();
            g.0.push((a, n));
            g.1 += 1;
            asked = g.1;
        } else {
            super::pages::back(a, n);
        }
    }
    if asked != 0 {
        super::frame::wake();
    }
    let want = HANDED.load(Acquire);
    let need = std::cell::Cell::new(None);
    let here = || {
        if SERVED.load(Acquire) < asked {
            return false;
        }
        // (Not all walked: whether one that is not may write there.)
        if WALKED.load(Acquire) < want {
            if SCANNED.load(Acquire) < want || PLANS.lock().iter().any(|p| p.0 <= want && ranges.iter().any(|&(a, n)| p.1.writes(a, n))) {
                return false;
            }
        }
        let arrived = ARRIVED.load(Acquire);
        // (Looked up once, with every list that may write there walked: what is handed over later is not
        // this read's.)
        let n = match need.get() {
            Some(n) => n,
            None if arrived >= SENT.load(Acquire) => 0,
            None => last_write(&WRITES.lock(), ranges),
        };
        need.set(Some(n));
        arrived >= n || there(n)
    };
    if here() {
        return None;
    }
    let t = Instant::now();
    READS[0].fetch_add(1, Relaxed);
    let who = || unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } as u64;
    if CHAINING.load(Relaxed) {
        mark("read waits", ranges.first().map_or(0, |r| r.0), who());
        // (What holds it: the first list that may write there, or how far the lists are scanned.)
        let by = PLANS.lock().iter().filter(|p| p.0 <= want && ranges.iter().any(|&(a, n)| p.1.writes(a, n))).map(|p| p.0).min();
        mark(if by.is_some() { "read held by list" } else { "read held by scan" }, by.unwrap_or(SCANNED.load(Acquire)), want);
    }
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
    if CHAINING.load(Relaxed) {
        // (And the mark its last write there came with.)
        mark("read needs", need.get().unwrap_or(0), who());
        mark("read goes on", want, who());
    }
    READS[1].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
    Some(here())
}

/// While the chain is recorded: what each list scanned names (`Plan::names`, and whether others too).
static NAMED: Mutex<Vec<(u64, Vec<u32>, bool)>> = Mutex::new(Vec::new());

/// For the log, while the chain is recorded: what is freed, and the lists of the chain so far that name it,
/// by how (`scan::By`).
fn say_freed(want: u64, ranges: &[(u64, u64)]) {
    let g = NAMED.lock();
    let mut by: Vec<String> = Vec::new();
    for (n, names, vague) in g.iter() {
        let mut c = [0u32; 8];
        for &m in names {
            if ranges.iter().any(|&(a, k)| (m >> 8) as u64 >= a >> 20 && ((m >> 8) as u64) < (a + k) >> 20) {
                c[(m & 7) as usize] += 1;
            }
        }
        if c != [0; 8] || *vague {
            by.push(format!("{n}:{}{}", c.iter().zip(["?", "tables", "read", "written", "images", "targets", "effects", "?"]).filter(|x| *x.0 > 0).map(|(k, w)| format!(" {k} {w}")).collect::<String>(), if *vague { " vague" } else { "" }));
        }
    }
    let mib: u64 = ranges.iter().map(|r| r.1 >> 20).sum();
    crate::info!("half: alone: free at list {want}: {mib} MiB in {} runs from {:#x}; the lists since {} that name it (MiBs): {}", ranges.len(), ranges[0].0, g.first().map_or(0, |x| x.0), by.join("; "));
}

/// The engine's waits before it frees frame memory, and their microseconds.
static FREES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The engine is about to free a frame's memory, these ranges of it (`engine::arena_free_hook`): waits
/// until no list handed over so far and not walked to its end names any of it (`scan`), and the last of
/// the card's results there is in guest memory. The engine keeps two sets of it and frees one at each
/// frame's start: the console's card is through with that by then, the builder was not always (run
/// 20261219-030030). (Until 2026-12-19 it waited until everything handed over was walked: 12 ms of a
/// courtyard frame's 35 in which the engine did not go on with the next one.)
///
/// The lists handed over last are waited for until they are scanned, 2.3 ms of a courtyard frame, though none of
/// them names what is freed there: in the title's frames some do (list 136 of run 20261220-023206 reads a MiB
/// freed right after it was handed over). So the engine goes on where it can, and the memory is freed once this is
/// over (`Hold`, `engine::free_later`).
pub struct Hold {
    /// The lists handed over by then.
    want: u64,
    ranges: Vec<(u64, u64)>,
    /// The mark the last result there comes with, once all of them that may write there are walked.
    need: Option<u64>,
    /// How far the line was when last asked.
    seen: [u64; 4],
}

impl Hold {
    /// What has to be waited for before guest `ranges` are freed, where there is something.
    pub fn of(ranges: &[(u64, u64)]) -> Option<Hold> {
        if !on() || ranges.is_empty() {
            return None;
        }
        let mut h = Hold { want: HANDED.load(Acquire), ranges: ranges.to_vec(), need: None, seen: [u64::MAX; 4] };
        (!h.over()).then_some(h)
    }

    /// Nothing names them any more, and all the card's results there are in guest memory.
    pub fn over(&mut self) -> bool {
        // (Asked over and over by every idle worker: looked into only once the line has moved.)
        let now = [WALKED.load(Acquire), SCANNED.load(Acquire), OVER.load(Acquire), ARRIVED.load(Acquire) + EARLIER.load(Acquire)];
        if std::mem::replace(&mut self.seen, now) == now {
            return false;
        }
        let want = self.want;
        if WALKED.load(Acquire) < want && (super::scan::how() == super::scan::How::Off || SCANNED.load(Acquire) < want || PLANS.lock().iter().any(|p| p.0 <= want && p.1.names(&self.ranges))) {
            return false;
        }
        let arrived = ARRIVED.load(Acquire);
        let n = match self.need {
            Some(n) => n,
            None if arrived >= SENT.load(Acquire) => 0,
            None => last_write(&WRITES.lock(), &self.ranges),
        };
        self.need = Some(n);
        arrived >= n || there(n)
    }
}

/// Waits here until what `Hold` is about is over.
pub fn before_free(ranges: &[(u64, u64)]) {
    let Some(mut h) = Hold::of(ranges) else { return };
    let want = h.want;
    let t = Instant::now();
    if CHAINING.load(Relaxed) {
        mark("free waits", want, PLANS.lock().iter().filter(|p| p.0 <= want && p.1.names(ranges)).map(|p| p.0).max().unwrap_or(0));
    }
    let mut g = GATE.lock();
    while !h.over() && t.elapsed() < Duration::from_secs(10) && !crate::gpu::shutting_down() {
        MOVED.wait_for(&mut g, Duration::from_millis(2));
    }
    drop(g);
    mark("free goes on", want, h.need.unwrap_or(0));
    if CHAINING.load(Relaxed) {
        say_freed(want, ranges);
    }
    FREES[0].fetch_add(1, Relaxed);
    FREES[1].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
}

/// An arena's free put off until it was over (`engine::free_later`), for the chain.
pub fn freed_late(since: Instant) {
    mark("freed late", t_ns(since), 0);
}

fn t_ns(t: Instant) -> u64 {
    t.elapsed().as_nanos() as u64
}

/// `before_free`'s waits since the last call: how many, their milliseconds.
pub fn frees() -> (u64, f64) {
    (FREES[0].swap(0, Relaxed), FREES[1].swap(0, Relaxed) as f64 / 1e3)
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
    /// What its commands may have written since the last point, each range once (`WRITES`).
    spans: crate::gpu::fx::Set<(u64, u64)>,
    /// The card's copies and fills since, to be made in guest memory too.
    moves: Vec<super::pages::Moved>,
}

impl Acts {
    pub fn write(&mut self, a: u64, vals: &[u32]) {
        self.list.push(match *vals {
            [x] => Done::Words(a, [x, 0], false),
            [x, y] => Done::Words(a, [x, y], true),
            _ => Done::Write(a, vals.to_vec()),
        });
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
    /// A command may write guest [a, a + n).
    pub fn writes(&mut self, a: u64, n: u64) {
        self.spans.insert((a, n));
    }

    /// The card copied or filled this: the same in guest memory, where its pages go back. (What it copies from is
    /// read there then: a free of that waits for it, as for what the card wrote.)
    pub fn moved(&mut self, m: super::pages::Moved) {
        if m.0 != 0 {
            self.spans.insert((m.0, m.2));
        }
        self.moves.push(m);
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
        if self.list.is_empty() && !self.wrote && self.moves.is_empty() {
            return Ok(());
        }
        self.send_to(ex, false)
    }

    /// The same of what was recorded beside the first queue's work, which ends here (`Exec::end_aside`): its
    /// results come by `ranges` alone.
    pub fn send_aside(&mut self, ex: &mut Exec) -> Result<(), String> {
        self.send_to(ex, true)
    }

    fn send_to(&mut self, ex: &mut Exec, aside: bool) -> Result<(), String> {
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
        {
            // (Told before the mark is: a reader that finds every list walked finds these too.)
            let mut g = WRITES.lock();
            let done = ARRIVED.load(Acquire);
            while g.front().is_some_and(|w| w.2 <= done) {
                g.pop_front();
            }
            g.extend(self.spans.drain().map(|(a, b)| (a, a.saturating_add(b), n)));
        }
        SENT.store(n, Release);
        let (moves, wrote) = (std::mem::take(&mut self.moves), std::mem::take(&mut self.wrote));
        let r = if aside { super::exec::solo_send_aside(ex, list, moves, &joined) } else { super::exec::solo_send(ex, list, moves, wrote, &joined) };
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Lists are scanned in any order: those up to a number are when all of them are.
    #[test]
    fn scanned_in_any_order() {
        let at = SCANNED.load(Acquire);
        for (n, then) in [(3, 0), (2, 0), (1, 3), (5, 3), (4, 5)] {
            scanned(at + n, Default::default());
            assert_eq!(SCANNED.load(Acquire), at + then, "after list {n}");
        }
        ended(&mut (1..=5).map(|n| at + n).collect());
        assert!(PLANS.lock().iter().all(|p| p.0 <= at || p.0 > at + 5));
    }

    /// Marks come in any order (two guest threads): each is there once it came, `ARRIVED` the last up to which all are.
    #[test]
    fn marks_in_any_order() {
        let at = ARRIVED.load(Acquire);
        for (n, then) in [(2, 0), (4, 0), (1, 2), (5, 2), (3, 5), (6, 6)] {
            assert!(!there(at + n), "mark {n} before it came");
            arrived(at + n);
            assert_eq!(ARRIVED.load(Acquire), at + then, "after mark {n}");
            assert!(there(at + n));
        }
        assert!(EARLY.lock().iter().all(|&n| n > at + 6));
        assert!(!there(at + 7));
    }

    /// A read waits for the last write over what it reads, not for what came after it elsewhere.
    #[test]
    fn the_last_write_there() {
        let w: std::collections::VecDeque<_> = [(0x1000, 0x2000, 5), (0x1800, 0x1900, 6), (0x8000, 0x9000, 7), (0x1000, 0x1010, 8)].into();
        assert_eq!(last_write(&w, &[(0x1840, 8)]), 6);
        assert_eq!(last_write(&w, &[(0x1a00, 0x100)]), 5);
        assert_eq!(last_write(&w, &[(0x100c, 4)]), 8);
        assert_eq!(last_write(&w, &[(0x2000, 0x6000)]), 0, "between them: the ends are not in them");
        assert_eq!(last_write(&w, &[(0x3000, 4), (0x8ffc, 4)]), 7, "any of several ranges");
        assert_eq!(last_write(&w, &[]), 0);
    }
}
