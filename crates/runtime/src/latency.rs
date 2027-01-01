//! Low Latency: a frame begins only when there is something to gain from beginning it, so that what the player does reaches the screen sooner.
//!
//! The engine steps a frame first thing and reads the controls then (`gamestep::after_step`), works it out on its main thread, waits there until its render thread is through with the frame before, and
//! hands the frame over (eboot+0xb26030). The render thread records it, the renderer's builder and the card follow, then the display's line. Whichever of them is the slowest has the frames of the
//! others wait in front of it, and what the player did waits with them: at a frame rate limit finished pictures wait for their moment, with a slow card the engine is two frames ahead of it.
//!
//! - **The port's own way** (On, for every card, `due`): how long each step takes is known from the last frames, and so is when the render thread, the card and the display's line will be ready for the
//!   next one. It begins as late as still has it there in time.
//! - **NVIDIA's Reflex and AMD's Anti-Lag 2**, choices where the driver has them: it says when a frame begins, and is told of each frame's steps. They know the card's line only, not the engine's
//!   nor the limit's, so they come on top of the port's own. (`gpu::Latency` and `gpu::Gpu::anti_lag`, from another port of the owner's, which has no card of AMD's either to try the last on.)
//!
//! `latency` in the control file says how long each part of a frame's way takes, `latency test` times it from the mouse to the picture, `latency off|own|reflex|antilag|auto` compares in one run.

use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// The setting: 0 off, 1 the port's own way, 2 the maker's of the card (Reflex, Anti-Lag 2), 3 Reflex with the card's clock kept up.
pub static MODE: AtomicU8 = AtomicU8::new(1);
/// A test's (`latency off|own|...`): 0 as the setting says, else a `Way` and one.
static FORCED: AtomicU8 = AtomicU8::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Way {
    Off,
    Own,
    Reflex,
    AntiLag,
}
const WAYS: [(Way, &str); 4] = [(Way::Off, "off"), (Way::Own, "own"), (Way::Reflex, "reflex"), (Way::AntiLag, "antilag")];

/// What the card's driver has: Reflex, Anti-Lag 2.
pub fn offers() -> (bool, bool) {
    crate::render::gpu().map_or((false, false), |g| (g.caps.reflex, g.caps.anti_lag))
}

/// How frames begin now.
fn way() -> Way {
    let has = |w: Way| match w {
        Way::Reflex => offers().0 && WINDOW.lock().is_some(),
        Way::AntiLag => offers().1,
        _ => true,
    };
    let want = match (FORCED.load(Relaxed), MODE.load(Relaxed)) {
        (0, 0) => Way::Off,
        (0, 1) => Way::Own,
        (0, _) if offers().1 => Way::AntiLag,
        (0, _) => Way::Reflex,
        (f, _) => WAYS[(f as usize - 1).min(3)].0,
    };
    if has(want) { want } else { Way::Own }
}

/// A frame's steps, in their order.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Step {
    /// It begins: the controls are read from here on.
    Begun,
    /// The game last read the controller for it.
    Read,
    /// The engine's main thread is through with it, and its render thread free for it: it is handed over.
    Through,
    Handed,
    /// The render thread is through with it.
    Over,
    /// Its camera is known; the first of its work comes to the renderer; the builder comes to its flip.
    Viewed,
    First,
    Flip,
    /// The card is done with it.
    Done,
    /// It goes to the display.
    Shown,
}
const STEPS: usize = 10;

#[derive(Clone, Copy)]
struct Frame {
    n: u64,
    /// When the engine's main thread came for it.
    came: Instant,
    at: [Option<Instant>; STEPS],
    ticket: u64,
    /// Its camera.
    eye: Option<crate::jitter::Cam>,
    /// The nanoseconds the card had worked by its beginning.
    card: u64,
    /// The limit's step then (ms; 0: none).
    pace: f64,
}

/// The last frames, one after the other by number.
static FRAMES: Mutex<VecDeque<Frame>> = Mutex::new(VecDeque::new());
/// The frame the main thread is at, and the one the render thread is at (0: none).
static NOW: AtomicU64 = AtomicU64::new(0);
static HANDED: AtomicU64 = AtomicU64::new(0);

fn with<T>(n: u64, f: impl FnOnce(&mut Frame) -> T) -> Option<T> {
    let mut g = FRAMES.lock();
    let first = g.front()?.n;
    g.get_mut(n.checked_sub(first)? as usize).map(f)
}

/// Notes a step of frame `n`, its first time.
fn note(n: u64, step: Step) {
    let now = Instant::now();
    with(n, |f| {
        f.at[step as usize].get_or_insert(now);
    });
}

/// The engine's main thread is about to begin a frame: here it waits until it is to. How long that was.
pub fn begin() -> Duration {
    let came = Instant::now();
    begun(came);
    came.elapsed()
}

fn begun(came: Instant) {
    let n = NOW.load(Relaxed) + 1;
    let way = way();
    let frame = |begun: Instant| {
        let card = crate::render::worked();
        let mut at = [None; STEPS];
        at[Step::Begun as usize] = Some(begun);
        let mut g = FRAMES.lock();
        g.push_back(Frame { n, came, at, ticket: 0, eye: None, card, pace: pace() });
        while g.len() > 4096 {
            g.pop_front();
        }
        NOW.store(n, Relaxed);
        crate::jobtrace::step(1, n);
    };
    told(way);
    if crate::loading::on() {
        return frame(came);
    }
    // (**The makers' ways come on top of the port's own**: they know the card's line alone, and at a frame rate limit or with V-Sync that is empty while finished pictures wait for their moment. Until 2027-01-02 they
    // stood for it, and at 60 a second what the player did came as late as without any: some 65 ms where the port's own way has 17 to 32, two players' reports with an RTX 5070 and an RTX 5080.)
    if way != Way::Off
        && let Some(ms) = own(n, came)
    {
        let until = came + Duration::from_secs_f64(ms / 1e3);
        // (A longer wait, as at a frame rate limit: the engine's idle workers rest meanwhile.)
        let rest = ms > 3.0;
        if rest {
            crate::jobidle::quiet(true);
        }
        while let Some(left) = until.checked_duration_since(Instant::now()).filter(|l| *l > Duration::from_micros(50)) {
            crate::thread::short_sleep(left);
        }
        if rest {
            crate::jobidle::quiet(false);
        }
    }
    match way {
        Way::Off | Way::Own => {}
        Way::Reflex => {
            // (Should the driver not answer, as when nothing is presented, the next frames don't wait for it.)
            static MISSED: AtomicU64 = AtomicU64::new(0);
            let w = WINDOW.lock().clone();
            if MISSED.load(Relaxed) > 0 {
                MISSED.fetch_sub(1, Relaxed);
            } else if w.is_some_and(|w| !w.sleep(Duration::from_millis(100))) {
                MISSED.store(30, Relaxed);
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| crate::warn!("latency: Reflex didn't say when to begin a frame within 100 ms"));
            }
        }
        Way::AntiLag => {
            if let Some(g) = crate::render::gpu() {
                g.anti_lag(Some((gpulayer::LagStep::Input, n)));
            }
        }
    }
    frame(Instant::now());
    mark(way, n, gpulayer::Mark::Begin);
    mark(way, n, gpulayer::Mark::Input);
}

/// The time from flip to flip the limit asks for now (ms; 0: none).
fn pace() -> f64 {
    crate::hle::libs::videoout::PACE_NS.load(Relaxed) as f64 / 1e6
}

// --- The port's own way -------------------------------------------------------------------------------------------------------

/// A frame's steps for `due`, in ms from any moment; what isn't known yet is no number.
#[derive(Clone, Copy, Debug)]
struct Past {
    n: u64,
    begun: f64,
    through: f64,
    handed: f64,
    over: f64,
    viewed: f64,
    first: f64,
    flip: f64,
    done: f64,
    shown: f64,
    /// The limit's step when it began.
    pace: f64,
}

/// How things stand, for `due`.
#[derive(Clone, Copy, Debug, Default)]
struct Stand {
    /// The time from flip to flip the limit asks for (ms; 0: none), and how much a flip may come later than that by the display's own step (where a limit isn't a whole number of refreshes).
    pace: f64,
    uneven: f64,
    /// How long the card works on a frame.
    card: f64,
    /// Pictures between the engine's frames need the next one's camera so long after a frame is shown (ms); None: there are none.
    soon: Option<f64>,
}

/// Frames looked back over.
const BACK: usize = 128;
/// The card holds the game up while it works this much of the time.
const BUSY: f64 = 0.87;
/// By so much a flip comes later than its moment now and then, though its picture was there (ms): off the display's refreshes it goes by the system's timers, which wake every half millisecond. (Not counted until 0.3.0:
/// a third of the frames at 60 a second are 17.02 ms apart then, the others 16.52, and with a limit from outside that was taken for one that isn't held. So nothing was held back for it, and what the player did reached
/// the screen after 54 ms where 28 are possible.)
const TICK: f64 = 0.55;

/// The value a share `f` of them lie under.
fn at(mut l: Vec<f64>, f: f64) -> f64 {
    l.sort_by(f64::total_cmp);
    l.get(((l.len() as f64 * f) as usize).min(l.len().saturating_sub(1))).copied().unwrap_or(0.0)
}

/// When frame `n` is to begin, by the frames before it (in a row, the last of them on their way). The latest of these, none of which holds anything up:
/// - so that the main thread is through with it as the render thread gets free;
/// - where the card holds the game up, so that its first work comes to the card a little before that is free;
/// - at a frame rate limit that is held, so that its picture is there a little before its moment.
///
/// How long each step takes comes from the last frames, never how often frames came: a rule that went by that would keep any pace it once fell to (2026-12-25: 30 ms a frame where 22 were possible,
/// long after what had been slow was over). None: at once.
fn due(l: &[Past], n: u64, s: Stand) -> Option<f64> {
    let l = &l[l.len().saturating_sub(BACK + 4)..];
    let done: Vec<&Past> = l.iter().filter(|p| p.shown.is_finite()).collect();
    let last = l.last()?;
    if done.len() < 9 || last.n + 1 != n || last.handed.is_nan() {
        return None;
    }
    let lately = &done[done.len().saturating_sub(16)..];
    let each = |f: &dyn Fn(&Past) -> f64, share: f64| at(lately.iter().map(|p| f(p)).filter(|v| v.is_finite()).collect(), share);
    let main = each(&|p| p.through - p.begun, 0.8);
    let render = each(&|p| p.over - p.handed, 0.2);
    let first = each(&|p| p.first - p.handed, 0.5);
    let free = if last.over.is_finite() { last.over } else { last.handed + render };
    let engine = free - main - 0.75;

    // The card: what is before this frame there, one after the other.
    let gaps: Vec<f64> = lately.windows(2).map(|w| w[1].shown - w[0].shown).collect();
    let apart = gaps.iter().sum::<f64>() / gaps.len() as f64;
    let card = (s.card >= BUSY * apart).then(|| {
        // (What the quicker ones of the last frames took: idle, it would cost the next one's time.)
        let work = at(lately.windows(2).map(|w| w[1].done - w[0].done.max(w[1].first)).collect(), 0.15);
        let (mut t, mut k) = (f64::NEG_INFINITY, 0);
        for p in l {
            if p.done.is_finite() {
                (t, k) = (p.done, p.n);
            } else if p.n > k {
                t = t.max(if p.first.is_finite() { p.first } else { p.handed + first }) + work;
            }
        }
        // (The render thread goes on recording while the first of its work waits.)
        t - main - first - 1.0 - 0.1 * apart
    });

    // The limit: each of the last frames could have begun later by what it waited in vain, and this one as many of the limit's steps after that. A picture that comes late is seen, so the one that had
    // least to spare counts, but for those no waiting picture would have covered. (What waits for the card isn't all in vain: the render thread works on meanwhile.)
    // (Only frames that went by this very step say so. Until 2026-12-27 all did: another limit, or a picture in between more, was counted back over the last hundred, and frame after frame waited for 150 ms.)
    let held: Vec<&Past> = done.iter().copied().filter(|p| (p.pace - s.pace).abs() < 0.03 * s.pace).collect();
    let gaps: Vec<f64> = held[held.len().saturating_sub(16)..].windows(2).map(|w| w[1].shown - w[0].shown).collect();
    let steps = gaps.iter().filter(|g| **g < s.pace * 1.02 + s.uneven + TICK).count();
    let moment = (s.pace > 0.0 && held.len() >= 9 && steps * 4 >= gaps.len() * 3).then(|| {
        let spare: Vec<(bool, f64)> = held
            .windows(2)
            .map(|w| {
                let (b, f) = (w[0], w[1]);
                let (late, card) = ((f.shown - b.shown - s.pace * 1.02 - s.uneven - TICK).max(0.0), (b.done - f.first).max(0.0));
                // (Nor do those say much that were just being moved to a later moment, the most one is moved by at once below: part of what they waited for was the display's line, which nothing here
                // counts. One of them kept every frame's way 13 ms too long for as long as it was among the last hundred.)
                let steady = f.begun - b.begun < 1.55 * apart.max(s.pace);
                (steady && card < s.pace * 0.15, f.begun + (f.handed - f.through) + card / 2.0 + (f.shown - f.done) - late + (n - f.n) as f64 * s.pace)
            })
            .collect();
        // (Frames that wait for one another say too little: while they still do, the newest are enough to go by, and a few steps later it is known how long one takes that waits for nothing.)
        let clear = spare[spare.len() - 8..].iter().filter(|x| x.0).count() >= 6;
        let l: Vec<f64> = if clear { spare.iter().filter(|x| x.0).map(|x| x.1).collect() } else { spare[spare.len() - 8..].iter().map(|x| x.1).collect() };
        let middle = at(l.clone(), 0.5);
        let sure = l.into_iter().filter(|t| *t > middle - s.pace).fold(middle, f64::min);
        sure - 0.75 - (middle - sure) * 0.25
    });

    // (The pictures between the frame before and this one are made with this one's camera.)
    let later = card.unwrap_or(f64::NEG_INFINITY).max(moment.unwrap_or(f64::NEG_INFINITY));
    let later = match s.soon {
        Some(p) => {
            let shown = if last.done.is_finite() { last.done } else { last.begun + each(&|p| p.done - p.begun - (p.handed - p.through), 0.5) };
            let newest = done[done.len() - 1];
            let shown = if moment.is_some() { shown.max(newest.shown + (last.n - newest.n) as f64 * s.pace) } else { shown };
            later.min(shown + p - 0.5 - each(&|p| p.viewed - p.begun - (p.handed - p.through), 0.95))
        }
        None => later,
    };
    // (And never much later than a frame's time after the last one began, whatever the rest says.)
    Some(engine.max(later).min(last.begun + 1.6 * apart.max(s.pace)))
}

/// When frame `n` is to begin, in ms from `now`; None: at once.
fn own(n: u64, now: Instant) -> Option<f64> {
    let ms = |t: Instant| if t >= now { (t - now).as_secs_f64() * 1e3 } else { -(now - t).as_secs_f64() * 1e3 };
    let (l, card) = {
        let g = FRAMES.lock();
        let mut l: Vec<Past> = Vec::with_capacity(BACK + 4);
        // (From the last one back, as long as they follow one another. A longer gap is something else: a place that was loaded, the window moved. A wait of ours can be four frames of a low limit.)
        let mut oldest = None;
        for f in g.iter().rev().take(BACK + 4) {
            let t = |s: Step| f.at[s as usize].map_or(f64::NAN, ms);
            let p = Past {
                n: f.n,
                begun: t(Step::Begun),
                through: t(Step::Through),
                handed: t(Step::Handed),
                over: t(Step::Over),
                viewed: if f.at[Step::Viewed as usize].is_some() { t(Step::Viewed) } else { t(Step::Handed) },
                first: t(Step::First),
                flip: t(Step::Flip),
                done: t(Step::Done),
                shown: t(Step::Shown),
                pace: f.pace,
            };
            if l.last().is_some_and(|x: &Past| x.begun - p.begun > 400.0) || p.begun < -4000.0 {
                break;
            }
            l.push(p);
            oldest = Some(f);
        }
        l.reverse();
        let (newest, oldest) = (g.back()?, oldest?);
        (l, newest.card.saturating_sub(oldest.card) as f64 / 1e6 / (newest.n - oldest.n).max(1) as f64)
    };
    use crate::hle::libs::videoout::UNEVEN_NS;
    let stand = Stand {
        pace: pace(),
        uneven: UNEVEN_NS.load(Relaxed) as f64 / 1e6,
        card,
        soon: crate::render::between::soon().map(|s| s.as_secs_f64() * 1e3),
    };
    due(&l, n, stand).filter(|t| *t > 0.0).map(|t| t.min(150.0))
}

// --- The makers' ways ---------------------------------------------------------------------------------------------------------

/// The window's swapchain for Reflex's calls.
static WINDOW: Mutex<Option<gpulayer::Latency>> = Mutex::new(None);
pub fn window(l: gpulayer::Latency) {
    *WINDOW.lock() = Some(l);
}

/// The driver hears what is chosen, when that changes.
fn told(way: Way) {
    static TOLD: Mutex<Option<(Way, bool)>> = Mutex::new(None);
    let want = (way, way == Way::Reflex && MODE.load(Relaxed) == 3);
    let mut t = TOLD.lock();
    if *t == Some(want) {
        return;
    }
    let was = t.replace(want);
    crate::info!("latency: {}{}", WAYS[way as usize].1, if want.1 { ", the card's clock kept up" } else { "" });
    if offers().0 {
        if let Some(w) = WINDOW.lock().as_ref() {
            w.set_sleep(gpulayer::Sleep { on: way == Way::Reflex, boost: want.1, interval_us: 0 });
        }
    }
    if was.is_some_and(|w| w.0 == Way::AntiLag) {
        if let Some(g) = crate::render::gpu() {
            g.anti_lag(None);
            g.set_frame(0);
        }
    }
}

/// Reflex hears of a frame's steps while it is chosen.
fn mark(way: Way, n: u64, m: gpulayer::Mark) {
    if way == Way::Reflex && n != 0 {
        if let Some(w) = WINDOW.lock().as_ref() {
            w.mark(n, m);
        }
    }
}

/// The number a frame's picture is presented with (0: none), and the drivers' two calls around that.
pub fn number(n: u64) -> u64 {
    if matches!(way(), Way::Reflex | Way::AntiLag) { n } else { 0 }
}
pub fn presenting(n: u64, before: bool) {
    let way = way();
    if n == 0 {
        return;
    }
    if before && way == Way::AntiLag {
        if let Some(g) = crate::render::gpu() {
            g.anti_lag(Some((gpulayer::LagStep::Present, n)));
        }
    }
    mark(way, n, if before { gpulayer::Mark::PresentBegin } else { gpulayer::Mark::PresentEnd });
}

// --- A frame's steps ------------------------------------------------------------------------------------------------------------

/// The game reads the controller.
pub fn controls() {
    let now = Instant::now();
    with(NOW.load(Relaxed), |f| {
        if f.at[Step::Through as usize].is_none() {
            f.at[Step::Read as usize] = Some(now);
        }
    });
}

/// eboot+0xb2608b, before the main thread waits for the render thread.
pub extern "sysv64" fn through(_: *const u64, _: u32) {
    let n = NOW.load(Relaxed);
    note(n, Step::Through);
    crate::jobtrace::step(2, n);
    if crate::jobtrace::WHOSE.load(Relaxed) {
        crate::jobtrace::whose(crate::jobtrace::MAIN);
    }
    mark(way(), n, gpulayer::Mark::Ended);
}

/// eboot+0xb260e0, after: the frame goes to the render thread, which is through with the one before.
pub extern "sysv64" fn handed(_: *const u64, _: u32) {
    let n = NOW.load(Relaxed);
    note(n, Step::Handed);
    crate::jobtrace::step(3, n);
    HANDED.store(n, Relaxed);
}

/// eboot+0x9ffe37: the render thread is through with its frame, and says so next.
pub extern "sysv64" fn over(_: *const u64, _: u32) {
    note(HANDED.load(Relaxed), Step::Over);
    crate::jobtrace::step(4, HANDED.load(Relaxed));
    if crate::jobtrace::WHOSE.load(Relaxed) {
        crate::jobtrace::whose(crate::jobtrace::RENDER);
    }
}

/// The camera of the frame the render thread is at.
pub fn viewed(eye: &crate::jitter::Cam) {
    let n = HANDED.load(Relaxed);
    note(n, Step::Viewed);
    with(n, |f| f.eye = Some(*eye));
}
/// The camera of frame `n`.
pub fn eye(n: u64) -> Option<crate::jitter::Cam> {
    with(n, |f| f.eye).flatten()
}

/// How long the last frames waited from where their view was made until they were shown, and how far apart they were (seconds, both on the mean of the last few). None: too few are known.
pub fn waits() -> Option<(f64, f64)> {
    let n = HANDED.load(Relaxed);
    let g = FRAMES.lock();
    let l: Vec<(u64, Instant, Instant)> = g.iter().rev().filter(|f| f.n < n).take(40).filter_map(|f| Some((f.n, f.at[Step::Viewed as usize]?, f.at[Step::Shown as usize]?))).take(17).collect();
    let (last, first) = (*l.first()?, *l.last()?);
    if last.0 < first.0 + 4 || n - last.0 > 8 {
        return None;
    }
    let each = last.2.saturating_duration_since(first.2).as_secs_f64() / (last.0 - first.0) as f64;
    let waits = l.iter().take(8).map(|x| x.2.saturating_duration_since(x.1).as_secs_f64()).sum::<f64>() / l.len().min(8) as f64;
    (each < 0.1 && waits < 0.25).then_some((waits, each))
}

/// Work comes to the renderer: whose it is.
pub fn submitted() -> u64 {
    let n = HANDED.load(Relaxed);
    let now = Instant::now();
    if with(n, |f| f.at[Step::First as usize].replace(f.at[Step::First as usize].unwrap_or(now)).is_none()) == Some(true) {
        mark(way(), n, gpulayer::Mark::SubmitBegin);
    }
    n
}

/// The builder is at the flip of frame `n`, which the display has a ticket for.
pub fn flipped(n: u64, ticket: u64) {
    let now = Instant::now();
    with(n, |f| {
        if f.at[Step::Flip as usize].is_none() {
            (f.at[Step::Flip as usize], f.ticket) = (Some(now), ticket);
        }
    });
    let way = way();
    mark(way, n, gpulayer::Mark::SubmitEnd);
    // (What is submitted from here on is the next one's.)
    if way == Way::Reflex {
        if let Some(g) = crate::render::gpu() {
            g.set_frame(n + 1);
        }
    }
}

fn by_ticket(ticket: u64, step: Step) {
    let now = Instant::now();
    let mut g = FRAMES.lock();
    if let Some(f) = g.iter_mut().rev().take(64).find(|f| f.ticket == ticket && ticket != 0) {
        f.at[step as usize].get_or_insert(now);
    }
}
/// The card is done with the frame of this ticket; it goes to the display.
pub fn done(ticket: u64) {
    by_ticket(ticket, Step::Done);
}
pub fn shown(ticket: u64) {
    by_ticket(ticket, Step::Shown);
}

// --- Said -------------------------------------------------------------------------------------------------------------------

/// Mean, middle and the one in twenty that is longer, in ms.
fn figures(mut l: Vec<f64>) -> String {
    if l.is_empty() {
        return "-".into();
    }
    l.sort_by(f64::total_cmp);
    let mean = l.iter().sum::<f64>() / l.len() as f64;
    format!("{mean:.2} (p5 {:.2} p50 {:.2} p95 {:.2})", l[l.len() / 20], l[l.len() / 2], l[l.len() * 19 / 20])
}

/// The frames shown since the last report: how long each part of their way took.
pub fn report() -> String {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let l: Vec<Frame> = FRAMES.lock().iter().copied().collect();
    let from = LAST.swap(l.iter().rev().find(|f| f.at[Step::Shown as usize].is_some()).map_or(0, |f| f.n), Relaxed);
    let mut parts: [Vec<f64>; 12] = Default::default();
    for w in l.windows(2).filter(|w| w[1].n > from) {
        let t = |k: usize, s: Step| w[k].at[s as usize];
        let (Some(begun), Some(through), Some(handed), Some(first), Some(flip), Some(done), Some(shown)) =
            (t(1, Step::Begun), t(1, Step::Through), t(1, Step::Handed), t(1, Step::First), t(1, Step::Flip), t(1, Step::Done), t(1, Step::Shown))
        else {
            continue;
        };
        let (Some(done_before), Some(shown_before)) = (t(0, Step::Done), t(0, Step::Shown)) else { continue };
        let ms = |a: Instant, b: Instant| b.saturating_duration_since(a).as_secs_f64() * 1e3;
        let read = t(1, Step::Read).unwrap_or(begun);
        for (p, v) in parts.iter_mut().zip([
            ms(shown_before, shown),
            ms(w[1].came, begun),
            ms(begun, read),
            ms(begun, through),
            ms(through, handed),
            ms(handed, t(1, Step::Over).unwrap_or(handed)),
            ms(handed, first),
            ms(first, done_before),
            ms(first.max(done_before), done),
            ms(flip, done),
            ms(done, shown),
            ms(begun, shown),
        ]) {
            p.push(v);
        }
    }
    // (The card's work comes in with its answers, some frames at once: over eight of them.)
    let mut work: Vec<f64> = l.windows(9).filter(|w| w[0].n > from).map(|w| w[8].card.saturating_sub(w[0].card) as f64 / 8e6).collect();
    work.sort_by(f64::total_cmp);
    let work = if work.is_empty() { String::new() } else { format!("; the card at work {:.2} ms for each, {:.2} at the least", work[work.len() / 2], work[0]) };
    // (Beside other programs their turns on the card fall into many of these: the lower eighth hardly has any.)
    let mut each = std::mem::take(&mut *agc::build::BETWEEN.lock());
    each.sort_by(f32::total_cmp);
    let work = if each.len() < 8 { work } else { format!("{work}; {} pictures in between, {:.2} ms at the lower eighth, {:.2} in the middle", each.len(), each[each.len() / 8], each[each.len() / 2]) };
    let n = parts[0].len();
    let names = ["a frame every", "held back", "the controller last read after", "the main thread's part", "waits for the render thread", "the render thread's part", "to the first work", "that waits for the card", "the card's and the rest", "the builder's flip to the card done", "waits for its moment", "FROM THE CONTROLS TO THE DISPLAY"];
    format!("{n} frames{work}, ms: {}; {}", names.iter().zip(parts).map(|(n, p)| format!("{n} {}", figures(p))).collect::<Vec<_>>().join("; "), crate::render::present::shown())
}

/// What the engine takes for a frame by itself, by the longer of its two threads' parts, less what the render thread waits for the card (ms, the middle of the last frames). `between`: what the card works on
/// pictures between two frames; None: not known yet.
pub fn engines(between: f64) -> Option<f64> {
    let g = FRAMES.lock();
    let mut l: Vec<f64> = Vec::with_capacity(24);
    for (f, before) in g.iter().rev().zip(g.iter().rev().skip(1)).take(48) {
        let t = |s: Step| f.at[s as usize];
        let (Some(begun), Some(through), Some(handed), Some(over), Some(first), Some(done)) = (t(Step::Begun), t(Step::Through), t(Step::Handed), t(Step::Over), t(Step::First), before.at[Step::Done as usize]) else { continue };
        let ms = |a: Instant, b: Instant| if b >= a { (b - a).as_secs_f64() * 1e3 } else { -(a - b).as_secs_f64() * 1e3 };
        l.push(own_part(ms(begun, through), ms(handed, over), ms(first, done) + between));
        if l.len() == 24 {
            break;
        }
    }
    (l.len() >= 8).then(|| at(l, 0.5))
}
/// Of one frame: the main thread's part, or the render thread's less what it waited for the card, which was busy for so long after the first of its work came (less than 0: it was free by then).
fn own_part(main: f64, render: f64, busy: f64) -> f64 {
    main.max(render - busy.max(0.0))
}

/// From a frame's beginning to its going to the display, over the last second (ms).
pub fn recent() -> Option<f64> {
    let now = Instant::now();
    let g = FRAMES.lock();
    let l: Vec<f64> = g
        .iter()
        .rev()
        .take(1024)
        .filter_map(|f| {
            let shown = f.at[Step::Shown as usize]?;
            (now.saturating_duration_since(shown) < Duration::from_secs(1)).then(|| shown.saturating_duration_since(f.at[Step::Begun as usize].unwrap()).as_secs_f64() * 1e3)
        })
        .collect();
    (!l.is_empty()).then(|| l.iter().sum::<f64>() / l.len() as f64)
}

/// The last 700 frames step by step, for a script (`latency frames <name>`).
pub fn table() -> String {
    let g = FRAMES.lock();
    let Some(first) = g.iter().rev().nth(700).or_else(|| g.front()).map(|f| (f.n, f.came)) else { return String::new() };
    let mut s = String::from("frame\tcame (us)\tits steps behind that, in the order of `Step` (us, - none)\tthe card had worked (us)\n");
    for f in g.iter().filter(|f| f.n >= first.0) {
        let at: Vec<String> = f.at.iter().map(|t| t.map_or("-".into(), |t| format!("{}", t.saturating_duration_since(f.came).as_micros() as i64 - f.came.saturating_duration_since(t).as_micros() as i64))).collect();
        s += &format!("{}\t{}\t{}\t{}\n", f.n, f.came.duration_since(first.1).as_micros(), at.join("\t"), f.card / 1000);
    }
    s
}

/// `latency [<a way>|<name>]` in the control file: a way is taken from now on (`auto`: the setting's), else the report under this name.
pub fn command(w: Option<&str>) {
    match (w, WAYS.iter().find(|x| Some(x.1) == w)) {
        (_, Some(x)) => FORCED.store(x.0 as u8 + 1, Relaxed),
        (Some("auto"), _) => FORCED.store(0, Relaxed),
        _ => crate::info!("latency {}: {}", w.unwrap_or("now"), report()),
    }
}

/// `latency test [<times>] [<name>]`: the mouse moves at moments of no rule, and it is timed until a picture goes to the display whose camera turned.
pub fn test(times: u32, name: String) {
    let _ = std::thread::Builder::new().name("lagtest".into()).spawn(move || {
        let mut l = Vec::new();
        let mut seed = 0x9E37_79B9u32;
        for k in 0..times {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            std::thread::sleep(Duration::from_micros(120_000 + (seed >> 8) as u64 % 60_000));
            let was = FRAMES.lock().iter().rev().find_map(|f| f.eye.map(|e| e.fwd));
            let at = Instant::now();
            crate::input::inject_motion(if k % 2 == 0 { 40 } else { -40 }, 0, 0);
            let Some(was) = was else { continue };
            // (The first frame that looks elsewhere, once it is shown.)
            while at.elapsed() < Duration::from_millis(400) {
                std::thread::sleep(Duration::from_millis(2));
                let turned = |f: &&Frame| f.at[Step::Handed as usize].is_some_and(|t| t > at) && f.eye.is_some_and(|a| (0..3).any(|k| (a.fwd[k] - was[k]).abs() > 1e-3));
                let g = FRAMES.lock();
                if let Some(t) = g.iter().rev().take(200).filter(turned).last().and_then(|f| f.at[Step::Shown as usize]) {
                    l.push(t.saturating_duration_since(at).as_secs_f64() * 1e3);
                    break;
                }
            }
        }
        let n = l.len();
        crate::info!("latency test {name}: from the mouse to the display {} ms, {n} of {times} times", figures(l));
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What `play` found for the last thousand frames: the time from a frame's beginning to its picture, the frames' time, the share of pictures that came more than half a frame late, and of those that
    /// were in time for the pictures between; and how many frames from the first one on it took until a frame's way was as short as in the end.
    #[derive(Debug)]
    struct Found {
        way: f64,
        each: f64,
        late: f64,
        in_time: f64,
        until: usize,
    }

    /// A pipeline of the engine's main thread, its render thread, the card and the display's line, each with one frame at a time, 1,600 of them, those from the 200th to the 300th three times as slow.
    /// `ms`: how long each works on one, give or take the share `uneven`. `between`: pictures between them need the next frame's camera so long after a frame is shown.
    fn play(ms: [f64; 3], limit: f64, low: bool, between: Option<f64>, uneven: f64) -> Found {
        let l = frames(ms, &|_| limit, low, between, uneven);
        let last = &l[600..];
        let each = (last[last.len() - 1].shown - last[0].shown) / (last.len() - 1) as f64;
        let share = |f: &dyn Fn(&[Past]) -> bool| last.windows(2).filter(|w| f(w)).count() as f64 / (last.len() - 1) as f64;
        let way = last.iter().map(|p| p.shown - p.begun).sum::<f64>() / last.len() as f64;
        Found {
            way,
            until: l.windows(8).skip(8).position(|w| w.iter().map(|p| p.shown - p.begun).sum::<f64>() / 8.0 < way * 1.25).unwrap_or(9999),
            each,
            late: share(&|w| w[1].shown - w[0].shown > each * 1.5),
            in_time: share(&|w| w[1].viewed <= w[0].shown + between.unwrap_or(0.0)),
        }
    }

    /// The frames themselves; `limit`: the limit's step for each.
    fn frames(ms: [f64; 3], limit: &dyn Fn(u64) -> f64, low: bool, between: Option<f64>, uneven: f64) -> Vec<Past> {
        frames_by(0.0, ms, limit, low, between, uneven)
    }
    /// `tick`: the timer by which they are shown wakes that often (0: at any time).
    fn frames_by(tick: f64, ms: [f64; 3], limit: &dyn Fn(u64) -> f64, low: bool, between: Option<f64>, uneven: f64) -> Vec<Past> {
        let mut l: Vec<Past> = Vec::new();
        let (mut main, mut render, mut card, mut line) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut seed = 0x2545_F491u32;
        // (Most are near the middle, one in forty takes twice as long and more.)
        let mut some = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let v = seed as f64 / u32::MAX as f64;
            1.0 + uneven * if v > 0.975 { 4.0 } else { 2.0 * v - 1.0 }
        };
        for n in 1..=1600u64 {
            let slow = if (200..300).contains(&n) { 3.0 } else { 1.0 };
            let limit = limit(n);
            let mean = ms[2] * slow;
            let ms = [ms[0] * slow * some(), ms[1] * slow * some(), ms[2] * slow * some()];
            let mut begun = main;
            if low {
                // (Only what is over by now is known.)
                let known = |t: f64| if t <= main { t } else { f64::NAN };
                let seen: Vec<Past> = l.iter().rev().take(BACK + 4).rev().map(|p| Past { over: known(p.over), viewed: known(p.viewed), first: known(p.first), flip: known(p.flip), done: known(p.done), shown: known(p.shown), ..*p }).collect();
                if let Some(t) = due(&seen, n, Stand { pace: limit, uneven: 0.0, card: mean, soon: between }) {
                    begun = begun.max(t);
                }
            }
            // (Never more than three pictures wait for their moment, and the frames behind them.)
            let through = begun + ms[0];
            let handed = through.max(render);
            let first = handed + 0.3;
            // (The render thread hands its first work over at once and is through once the card has begun with the frame.)
            let room = l.iter().rev().nth(2).map_or(0.0, |p| p.shown);
            let start = first.max(card).max(room);
            render = (handed + ms[1]).max(start);
            let done = start.max(render - ms[2]) + ms[2];
            card = done;
            let moment = done.max(line);
            let shown = if tick > 0.0 { (moment / tick).ceil() * tick } else { moment };
            // (The line goes on from the moment itself where it was kept.)
            line = if done <= line { line } else { shown } + limit;
            main = handed + 0.1;
            l.push(Past { n, begun, through, handed, over: render, viewed: handed, first, flip: done - ms[2] / 2.0, done, shown, pace: limit });
        }
        l
    }

    #[test]
    fn another_limit_holds_nothing_up() {
        // The display's rate to 60, back, one picture in between more and none again; a card that needs longer than the display's step too.
        for ms in [[2.0, 3.0, 4.0], [4.0, 5.0, 9.0]] {
            for steps in [[6.06, 18.18], [18.18, 6.06], [6.06, 12.12], [12.12, 6.06]] {
                let l = frames(ms, &|n| steps[(n / 400 % 2) as usize], true, None, 0.3);
                for w in l.windows(2).filter(|w| w[1].n > 390 && w[1].n % 400 < 200) {
                    let most = 2.2 * steps[0].max(steps[1]).max(ms[2]) + 10.0;
                    assert!(w[1].shown - w[0].shown < most, "{ms:?} {steps:?}: frame {} came {:.1} ms after the one before", w[1].n, w[1].shown - w[0].shown);
                }
            }
        }
    }

    #[test]
    fn an_engine_that_waits_for_the_card_isnt_slow() {
        // The main thread 5.8 ms, the render thread 18.6 of which the card kept it 5.5 for the frame before and 8.3 for the picture behind that; the same with the card free.
        assert_eq!(own_part(5.8, 18.6, 5.5 + 8.3), 5.8);
        assert_eq!(own_part(5.8, 7.0, -3.0), 7.0);
    }

    #[test]
    fn frames_begin_later_and_come_as_often() {
        let both = |ms, limit, between, uneven| {
            let (was, is) = (play(ms, limit, false, between, uneven), play(ms, limit, true, between, uneven));
            println!("{ms:?} at {limit}, uneven by {uneven}{}: {was:.2?}, then {is:.2?}", if between.is_some() { ", with pictures between" } else { "" });
            (was, is)
        };
        // At a limit: from some four or five frames' time to little more than the work itself.
        for (ms, limit) in [([2.0, 3.0, 4.0], 16.68), ([2.0, 3.0, 4.0], 8.33), ([1.0, 5.0, 9.0], 16.68)] {
            let (was, is) = both(ms, limit, None, 0.0);
            assert!((is.each - limit).abs() < 0.01 && is.way < ms.iter().sum::<f64>() + 2.5 && was.way > is.way + limit && is.until < 60);
            // (Uneven frames: hardly one more that is late.)
            let (was, is) = both(ms, limit, None, 0.3);
            assert!(is.each < was.each * 1.002 && is.late < was.late + 0.001 && is.way < was.way - limit);
        }
        // The card holds the game up, or the render thread, or the main thread: no frame less.
        for ms in [[2.0, 3.0, 20.0], [2.0, 12.0, 4.0], [12.0, 5.0, 4.0]] {
            let (was, is) = both(ms, 0.0, None, 0.0);
            assert!(is.each < was.each * 1.001 && is.way < was.way + 0.1 && (ms[0] > 10.0 || is.way < was.way - 5.0));
            let (was, is) = both(ms, 0.0, None, 0.3);
            assert!(is.each < was.each * 1.02 && is.way < was.way + 0.1);
        }
        // With pictures between: later too, but no later than those need the next camera.
        for (ms, limit) in [([2.0, 3.0, 4.0], 16.68), ([4.0, 12.0, 4.0], 0.0)] {
            let (was, is) = both(ms, limit, Some(4.0), 0.0);
            assert!(is.each < was.each * 1.001 && is.way < was.way - 5.0 && is.in_time > 0.98);
            let (was, is) = both(ms, limit, Some(4.0), 0.3);
            assert!(is.each < was.each * 1.02 && is.way < was.way - 3.0 && is.in_time > was.in_time - 0.1);
        }
    }

    #[test]
    fn a_limit_kept_by_a_coarse_timer_is_a_limit() {
        for (ms, limit) in [([2.0, 3.0, 4.0], 16.68), ([4.0, 4.0, 8.0], 16.645), ([2.0, 3.0, 4.0], 11.11), ([1.5, 2.0, 3.0], 8.333), ([4.0, 4.0, 8.0], 33.33)] {
            let way = |l: Vec<Past>| l[600..].iter().map(|p| p.shown - p.begun).sum::<f64>() / (l.len() - 600) as f64;
            let l = frames_by(0.5, ms, &|_| limit, true, None, 0.0);
            let each = (l[1599].shown - l[600].shown) / 999.0;
            let (is, was) = (way(l), way(frames_by(0.5, ms, &|_| limit, false, None, 0.0)));
            assert!((each - limit).abs() < 0.01 && is < ms.iter().sum::<f64>() + 3.2 && was > is + limit, "{ms:?} at {limit}: {is:.2} ms, {was:.2} with nothing held back, a frame every {each:.3}");
        }
    }

    #[test]
    fn nothing_known_nothing_waited() {
        assert!(due(&[], 1, Stand::default()).is_none());
    }
}
