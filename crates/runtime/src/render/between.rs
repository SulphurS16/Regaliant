//! Pictures between the engine's own frames (docs/native/PLAN.md section 3, "In-between frames"; how they are put together: AGC.md section 26).
//!
//! The card is done with a frame long before the engine has made the next one. In that time what depends on where the camera stands is drawn
//! again (`agc::build::Host::repeats`: the same recordings, over constants made anew, `between`), for moments on the way to the next frame.
//! Where the camera goes on to is known by then: the engine works that out first thing of a frame (`jitter`), so a picture lies exactly between
//! two real ones, nothing is guessed, and no frame of the engine's comes later for it.
//!
//! What is renewed: the view's block (one on the card for the graphics queue, brought there anew by every list; one in the frame's own
//! memory for the compute queues), the lights it names, and what a few steps have of the camera in tables of their own (`KNOWN`; the redraw
//! tool's `--follows` finds them all).
//!
//! What moves by itself goes on as it went from the frame before to this one, that part of the way further: a thing by the record each frame
//! brings to the card with both of its places (`between::onward`), a skinned mesh's corners by both sets the engine keeps of them (a
//! program of ours, `between::ONWARD`).
//!
//! **A picture follows this frame, not the one before it.** What a frame says of where things, corners and the camera were before is where they
//! are in this one, for a picture in between, and the images that carry the past from frame to frame (the smoothed picture, the occlusion, the
//! focus, the reflections, the fog) hold this frame's results: of each there are two that take turns, so this one's is copied over the
//! other, which the next frame writes over anyway, and back after the last picture. (Until 2026-12-23 noon the frame before was the past
//! of these pictures too: everything had moved one and a half times as far, so they were blurred more and had nothing to go by along the
//! edge a turning camera uncovers.)
//!
//! Each picture is shown at its moment by a thread of its own (`show`), so many parts of a frame's time after the engine's.
//!
//! (After another port's native/between.rs, which draws ahead of the last frame instead: PROVENANCE.md.)

use agc::build::{Again, Picture};
use agc::images::Tex;
use agc::places::ByPlace;
use agc::regs::Regs;
use agc::tape::Op;
use between::Rows;
use gpulayer::{Access, Buffer, Commands, Image, Pipeline, Region, Submission};
use parking_lot::{Condvar, Mutex};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// How many pictures between two frames: 0 none, up to `MOST` that many, `AUTO` as many as there is room for (`Room`).
static MODE: AtomicU32 = AtomicU32::new(0);
pub const MOST: u32 = 3;
pub const AUTO: u32 = 9;
/// This long after a frame its pictures go out without the next frame's camera, or without where that one has things and figures, on the way the last one went (`patient`, in microseconds).
static PATIENCE: AtomicU64 = AtomicU64::new(4000);
pub fn patience() -> Duration {
    Duration::from_micros(PATIENCE.load(Relaxed))
}
/// So long after the engine's frame before them is shown the next one's camera is there early enough (microseconds): what `latency` begins that one by. 0: no pictures come.
static SOON: AtomicU64 = AtomicU64::new(0);
pub fn soon() -> Option<Duration> {
    Some(Duration::from_micros(SOON.load(Relaxed))).filter(|s| !s.is_zero())
}

/// For `n` pictures, the next frame `each` after this one, the card's `card` milliseconds for a picture: a quarter of that time, and longer where the first still has the time to be drawn by its
/// moment. (Until 2026-12-24 never more than 12 ms. At 15 frames a second, beside other ports, the next one's lists came later than that in 12 of 100 frames, and a shield that turned round
/// went on the way it had come.)
fn patient(each: Duration, n: usize, card: f64) -> Duration {
    let ms = each.as_secs_f64() * 1e3;
    let time_left = ms / (n + 1) as f64 - card - 2.0;
    Duration::from_secs_f64((ms / 4.0).min(12.0).max(time_left).clamp(4.0, 40.0) / 1e3)
}

/// Asked for; made for the next camera, and without it; given up, by why; the microseconds to make them; shown at their moment, and late.
/// (From 10 on: flips asked about while they are on; skinning steps whose tables weren't understood; things and skinned corners moved on; meshes that stay where they are; tables with a camera of their own that wasn't the frame's; pictures the window had no image to spare for.)
/// (18, 19: made between two known poses; the microseconds they waited for what they were made from.)
/// (27, 28: pieces of the interface put where they belong in a picture; those whose corners lie where they can't be.)
/// (29: pictures whose fog was taken over from the frame's; 30: how often Automatic chose another number; 31: how often none was wanted for so long that the frames went without what they need;
/// 32: those left out because the next camera wasn't known and the view turned fast; 35: pieces of the interface that went along with a view turned since they were laid out.)
static COUNTS: [AtomicU64; 36] = [const { AtomicU64::new(0) }; 36];

pub fn set(n: u32) {
    let n = if n == AUTO { n } else { n.min(MOST) };
    if n == 0 {
        SHARE.store(1, Relaxed);
        SOON.store(0, Relaxed);
    }
    if MODE.swap(n, Relaxed) != n {
        RESTS.store(false, Relaxed);
        crate::info!("render: between: {} pictures between two frames from now on", if n == AUTO { "as many as there is room for".into() } else { n.to_string() });
        // (The window needs more images, or fewer.)
        crate::host::window::RESIZED.store(true, SeqCst);
    }
}

/// The player's setting: 0 off, 1 as many as there is room for, 2 to 4 one to three. (`DS_RENDER_BETWEEN` holds over it for the whole run.)
pub fn choose(option: u32) {
    static LAST: AtomicU32 = AtomicU32::new(u32::MAX);
    if std::env::var_os("DS_RENDER_BETWEEN").is_none() && LAST.swap(option, Relaxed) != option {
        set(match option {
            0 => 0,
            1 => AUTO,
            n => n - 1,
        });
    }
}

/// Of so many that are asked for: no more than leave the engine thirty frames a second of its own under the limit, as on the console, or than there is room for beside generated ones.
fn fixed(n: usize, limit: f64) -> usize {
    (1..=n.min(super::generate::most_between())).take_while(|k| limit / (*k as f64 + 1.0) >= 29.5).last().unwrap_or(0)
}

/// Images the window needs beyond the usual.
pub fn images() -> u32 {
    match MODE.load(Relaxed) {
        0 => 0,
        n => n.min(MOST) + 1,
    }
}

/// Whether the next frame's work is to be recorded for it.
pub fn on() -> bool {
    MODE.load(Relaxed) > 0 && !RESTS.load(Relaxed) && programs().is_some()
}

/// None has been right for a while: the engine's frames are recorded as if they were off. (What they are noted down for costs the card a tenth of its time and the builder two milliseconds a frame:
/// until 2026-12-27 Automatic took that all the same where no picture came, 97 frames a second instead of 110 in 4-1.)
static RESTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// So many frames without one until then, and so many recorded for them again before the first comes: the engine makes the next frame's lists already, and a picture needs what the frame before had.
const REST_AFTER: u32 = 60;
const WARM: u32 = 4;

/// `agc::build::Host::between`, asked at every flip.
pub fn next() -> bool {
    if MODE.load(Relaxed) == 0 || programs().is_none() {
        return false;
    }
    if RESTS.load(Relaxed) {
        let mut g = STATE.lock();
        let s = g.get_or_insert_default();
        let room = s.room.frame();
        if how_many(room) == 0 {
            return false;
        }
        s.begin_anew();
        RESTS.store(false, Relaxed);
    }
    true
}

/// How many pictures the frame just flipped is to have behind it, where there is `room` for so many.
/// (None while a film plays. The engine draws an empty world behind it, so pictures between can come, but they only show the film's last picture again, and the film itself went by the engine's frames, 41 to 55 a
/// second at 165 Hz: its thirty pictures stood for one of those or two by turns. The logos, the opening and the title's menu looked choppy, 2026-12-27. In a menu it is the interface that moves, which is the
/// engine's own in every picture: it gets all the frames there are. Nor while a place loads: the loading goes on with each of the engine's frames, and what is shown of them keeps to the player's limit,
/// `present::seen_while_loading`. A fixed number made them all the same until 0.3.0.)
fn how_many(room: usize) -> usize {
    match MODE.load(Relaxed) {
        _ if crate::films::playing() || crate::pcsettings::pointer::menu_open() || crate::loading::on() => 0,
        AUTO => room,
        n => fixed(n as usize, limit()),
    }
}

// --- How many ----------------------------------------------------------------------------------------------------------------

/// How long the last frames took, and how many pictures there is room for. (The rule is another port's, native/between.rs.)
#[derive(Default)]
struct Room {
    /// For each of the last frames: when it was over, what the card had worked on by then (nanoseconds), how many pictures between frames it had made.
    past: VecDeque<(Instant, u64, u64)>,
    /// So many now, and since when another number would have been right.
    number: usize,
    other: Option<Instant>,
    more: More,
    /// Milliseconds the engine takes for a frame where the card doesn't hold it up; how much longer that is than the longest of its steps (`latency::engines`), once known.
    own: f64,
    longer: f64,
    /// What the card takes for a frame with nothing between, and for a picture between on top of that; how those two go together in this place (`part`, 0: not known).
    work: (f64, f64),
    part: f64,
    /// Milliseconds of each frame the card stands still although it is what holds the engine up: until the next frame's work comes. With pictures between it stands for longer (`over`, 0: not known; kept from place
    /// to place, as is what a picture between cost in the last one, `usual`).
    lost: f64,
    over: f64,
    usual: f64,
    /// With the number before this one: how many there were, and what the card took for a frame and them. Until it has told `part`.
    before: Option<(usize, f64)>,
    /// From one of the engine's frames to the next since there is this number, in milliseconds.
    lately: Lately,
    /// And with each number there was in this place: what a frame of the card's took alone then, how far apart the engine's were, and when.
    seen: [Option<(f64, f64, Instant)>; MOST as usize + 1],
    /// The same of numbers that were too many here, and when there were fewer for that last.
    failed: [Option<(f64, f64, Instant)>; MOST as usize + 1],
    fell: Option<Instant>,
    /// What a frame of the card's took alone when the last more came, and when that was.
    tried: Option<(f64, Instant)>,
    /// What a frame of the card's takes alone, over the last four seconds, and how many frames that knows of: one more comes by this. (A look at a wall is lighter than the place is.)
    alone: f64,
    frames: u32,
    /// The limit all that was under.
    limit: f64,
}

/// What a frame that is over tells (`Room::judge`), in milliseconds and on the mean of the last `PAST` of them.
#[derive(Clone, Copy, Debug)]
struct Told {
    now: Instant,
    /// From one of the engine's frames to the next, how long the card worked in that, how many pictures between were made.
    each: f64,
    busy: f64,
    made: f64,
    /// The step the limit asks for; the most pictures a second.
    pace: f64,
    limit: f64,
}

/// Frames looked back over; so few where one more has just come.
const PAST: usize = 24;
const TRIED: usize = 8;
/// What a picture between is taken to cost the card in a place where none was made yet, of a frame's own work: as little as it ever does, so that one is tried wherever it could do. (Two thirds on the mean over
/// 20 places, 0.5 to 0.9 from one view to another, 2026-12-27. Taken for two thirds, 4-1 stood for five seconds without one that then left the engine 59 frames.)
const PART: f64 = 0.5;
/// So long what a number made in this place is held to be right.
const SEEN_FOR: Duration = Duration::from_secs(20);
/// And that one was too many, though the view may be lighter by now (what is known goes by that): each try that fails is seen, the engine's frames take twice as long for half a second.
/// (Until 2026-12-29 as long as the others: every 23 seconds one came and went again on the owner's desktop.)
const FAILED_FOR: Duration = Duration::from_secs(600);
/// One that fails sooner than this says nothing of what the view weighs: that is known from before it. (What the card takes for a frame alone is worked out while there are some, by what they are thought to cost. Where
/// they cost more than that the view looked half as heavy again as it was, the next look at it light enough for another try.)
const TRY: Duration = Duration::from_secs(2);
/// What pictures between cost here is half forgotten after so long without any (seconds): other programs may have gone by then.
const FORGOTTEN: f64 = 600.0;
/// So long after there were fewer again a number has to fit in well: a view that is lighter for a moment is no reason to change it.
const FELL_FOR: Duration = Duration::from_secs(60);
const WELL: f64 = 0.92;
/// And somewhat wherever it is known what they cost: one that would only just do is no gain worth a try. (Where it isn't, the first shows it.)
const SURELY: f64 = 0.95;
/// How long the card stands still in each frame with pictures between, before that was seen (3 to 6.5 ms on an RTX 4090, 2026-12-29). The most that is believed.
const OVER: (f64, f64) = (3.5, 8.0);

impl Room {
    /// A frame is over: how many pictures after it.
    fn frame(&mut self) -> usize {
        let Some(b) = super::BUILDER.get() else { return 0 };
        let c = &b.counts;
        let now = (Instant::now(), c.card.load(Relaxed) + c.between.load(Relaxed), c.pictures.load(Relaxed));
        // (While a place is on its way what frames take changes from one to the next, and what pictures cost in the last place says nothing of the new one: all is learned anew behind it. Kept, a cost once
        // thought to be too high never let one come that could have shown otherwise.)
        if crate::loading::busy() {
            *self = Room { longer: self.longer, over: self.over, usual: if self.part > 0.0 { self.part } else { self.usual }, ..Room::default() };
            return 0;
        }
        let gap = self.past.back().map(|p| (now.0 - p.0).as_secs_f64() * 1e3);
        // (It stood still: counted anew.)
        if gap.is_some_and(|g| g > 100.0) {
            self.past.clear();
            (self.before, self.lately) = (None, Lately::default());
        } else if let Some(g) = gap {
            self.lately.frame(g);
        }
        let Some((each, busy, made)) = self.lately_done(now) else { return self.number };
        let t = Told { now: now.0, each, busy, made, pace: crate::hle::libs::videoout::PACE_NS.load(Relaxed) as f64 / 1e6, limit: limit() };
        // (What the engine takes by itself, by its steps.)
        if self.judge(&t, &crate::latency::engines) {
            self.past.clear();
        }
        self.number
    }

    /// Another frame is over: how far apart the last ones were, how long the card worked for each, how many pictures were made behind each. None: too few yet.
    fn lately_done(&mut self, now: (Instant, u64, u64)) -> Option<(f64, f64, f64)> {
        self.past.push_back(now);
        // (One that has just come is judged soon: a try that fails is seen for as long as it lasts.)
        let back = if self.more.since.is_some_and(|t| now.0 - t < Duration::from_secs(1)) { TRIED } else { PAST };
        while self.past.len() > PAST + 1 {
            self.past.pop_front();
        }
        let old = *self.past.get(self.past.len().checked_sub(back + 1)?)?;
        let each = |x: f64| x / back as f64;
        Some((each((now.0 - old.0).as_secs_f64() * 1e3), each((now.1 - old.1) as f64 / 1e6), each((now.2 - old.2) as f64)))
    }

    /// Whether the number is another one now.
    fn judge(&mut self, t: &Told, engines: &dyn Fn(f64) -> Option<f64>) -> bool {
        if self.number == 0 {
            let left = 0.5f64.powf(t.each / 1e3 / FORGOTTEN);
            for (x, first) in [(&mut self.over, OVER.0), (&mut self.part, PART), (&mut self.usual, PART)] {
                if *x > 0.0 {
                    *x = first + (*x - first) * left;
                }
            }
        }
        // (All of these frames had as many behind them as there are to be, or as few of them had any that it is no matter.)
        let whole = (t.made - self.number as f64).abs() <= 0.1 * self.number.max(1) as f64;
        if whole {
            if let Some((n, was)) = self.before.take() {
                self.part = part(self.part, (n, was), (self.number, t.busy));
            }
            // (As in the last place where it wasn't seen in this one.)
            let part = if self.part > 0.0 { self.part } else { self.usual.max(PART) };
            let alone = t.busy / (1.0 + self.number as f64 * part);
            self.work = (alone, alone * part);
            self.frames += 1;
            self.alone += (alone - self.alone) * (1.0 / self.frames as f64).max(t.each / 4e3).min(1.0);
            if self.lately.said() > 0.0 {
                self.seen[self.number] = Some((alone, self.lately.said(), t.now));
            }
            // (The card is what holds the engine up, no limit does.)
            if self.number > 0 && t.busy > 0.6 * t.each && t.each > 1.03 * (self.number + 1) as f64 * 1e3 / t.limit {
                let now = (t.each - t.busy).clamp(0.0, OVER.1);
                self.over = if self.over == 0.0 { now } else { self.over + (now - self.over) * 0.05 };
            }
        }
        match engines(t.made * self.work.1) {
            Some(steps) => {
                let free = t.made == 0.0 && t.busy < 0.7 * t.each && t.each > 1.05 * t.pace;
                self.longer = longer(self.longer, steps, t.each, free);
                self.own = steps * self.longer;
            }
            None => self.own = own_time(self.own, t.busy, t.each),
        }
        self.lost = lost_time(self.lost, t.busy, t.each);
        if std::mem::replace(&mut self.limit, t.limit) != t.limit {
            (self.seen, self.failed, self.lately) = Default::default();
        }
        // (With another number they were as far apart as they were with it lately, by how much heavier the view is now: more goes into that than the card's work.)
        let now = t.now;
        let heavier = (self.alone / self.work.0.max(0.01)).max(1.0);
        let seen = std::array::from_fn(|n| {
            let by = self.work.0 * if n > self.number { heavier } else { 1.0 };
            let known = |s: Option<(f64, f64, Instant)>, long: Duration| s.filter(|s| now - s.2 < long);
            match known(self.failed[n], FAILED_FOR).filter(|_| n != self.number) {
                Some(s) => 1.05 * s.1 * by / s.0,
                // (Fewer aren't taken to be quicker than they were seen: what the view weighs is worked out while there are more, and a cost taken for too much makes it too light. If it really is lighter, so
                // is it with those there are.)
                None => self.seen[n].filter(|s| n == self.number || now - s.2 < SEEN_FOR).map_or(0.0, |s| s.1 * if n == self.number { 1.0 } else if n < self.number { (by / s.0).max(1.0) } else { by / s.0 }),
            }
        });
        let lost = (self.lost, if self.over > 0.0 { self.over } else { OVER.0 });
        let known = self.over > 0.0 && self.part.max(self.usual) > 0.0;
        let well = match () {
            _ if self.fell.is_some_and(|f| now - f < FELL_FOR) => WELL,
            _ if known => SURELY,
            _ => 1.0,
        };
        let right = if whole { room(self.number, self.own, self.work, lost, &seen, t.limit, (well, heavier)) } else { self.number };
        // (One more at a time until it is known what one costs: three at once were too many for half a second as often as not.)
        let right = if known { right } else { right.min(self.number + 1) };
        // (Soon fewer, more only after a while: the number is to stay the same while the player looks about.)
        if self.more.holds(now) {
            self.failed[self.number] = None;
        }
        if right == self.number {
            self.other = None;
        } else if now - *self.other.get_or_insert(now) >= if right > self.number { self.more.after() } else { Duration::from_millis(150) } {
            self.more.changes(right > self.number, now);
            // (What it went by, said the first times.)
            if COUNTS[30].fetch_add(1, Relaxed) < 200 && MODE.load(Relaxed) == AUTO {
                crate::info!("render: between: Automatic goes from {} to {right}: a frame of the engine's came every {:.1} ms, {:.1} lately; by itself it takes {:.1}, the card {:.1} and {:.1} more for a picture between, {:.1} stood still, {:.1} with pictures between", self.number, t.each, self.lately.said(), self.own, self.work.0, self.work.1, self.lost, lost.1);
            }
            if right < self.number {
                let weighs = self.tried.filter(|w| now - w.1 < TRY).map_or(self.work.0, |w| w.0);
                self.failed[self.number] = Some((weighs, self.lately.said().max(t.each), now));
                self.fell = Some(now);
            } else {
                self.tried = Some((self.work.0, now));
            }
            if whole {
                self.before = Some((self.number, t.busy));
            }
            (self.number, self.other, self.lately) = (right, None, Lately::default());
            // (What it was like before says nothing of now.)
            self.seen[right] = None;
            return true;
        }
        false
    }
}

/// How long the engine's frames were apart lately: over the last second or so, and over the last four.
#[derive(Default)]
struct Lately {
    frames: u32,
    quick: f64,
    slow: f64,
}
impl Lately {
    fn frame(&mut self, ms: f64) {
        self.frames += 1;
        // (The mean of all there were at first.)
        let first = 1.0 / self.frames as f64;
        self.quick += (ms - self.quick) * first.max(ms / 1e3).min(1.0);
        self.slow += (ms - self.slow) * first.max(ms / 4e3).min(1.0);
    }
    /// What the number is judged by: a turn of the camera into a heavy view is no reason to change it, a second of slow frames is. (0: too few yet.)
    fn said(&self) -> f64 {
        if self.frames < PAST as u32 { 0.0 } else if self.quick > SLOW { self.quick } else { self.slow }
    }
}

/// What a picture between costs of a frame's own work (`was` so far, 0: not known), by what the card took for a frame with `a.0` pictures behind it and, a moment later, with `b.0`. What can't be is left out:
/// something else changed at the same time. (More than a whole frame can be: other programs' turns on the card fall into ours, more of them the longer it works. That was left out until 2026-12-29, so a try that
/// failed for this taught nothing: 8.5 ms alone and 18.7 with one between, in the owner's play and the tests'.)
fn part(was: f64, a: (usize, f64), b: (usize, f64)) -> f64 {
    let of = b.0 as f64 * a.1 - a.0 as f64 * b.1;
    if a.0 == b.0 || of.abs() < 0.1 {
        return was;
    }
    match (b.1 - a.1) / of {
        now if !(0.4..=1.6).contains(&now) => was,
        now if was == 0.0 => now,
        now => was * 0.4 + now * 0.6,
    }
}

/// How long more pictures have to be right before there are more. Where that doesn't hold (a card that is busy, or other programs beside the game: what it takes for the same work goes up and down, and
/// there would be one between two frames for a third of a second, then none for half a second, over and over, every change a jolt) it is twice as long each time, up to eight seconds, until a number has
/// held for ten. (From another port of the owner's, 2026-12-27.)
#[derive(Default)]
struct More {
    waits: Duration,
    since: Option<Instant>,
}
impl More {
    fn after(&self) -> Duration {
        self.waits.max(Duration::from_millis(500))
    }
    fn changes(&mut self, up: bool, now: Instant) {
        if up {
            self.since = Some(now);
        } else if self.since.take().is_some_and(|t| now - t < Duration::from_secs(10)) {
            self.waits = (self.after() * 2).min(Duration::from_secs(8));
        }
    }
    /// Whether the number has held for ten seconds by now, for the first time.
    fn holds(&mut self, now: Instant) -> bool {
        let long = self.since.is_some_and(|t| now - t >= Duration::from_secs(10));
        if long {
            *self = More::default();
        }
        long
    }
}

/// How much longer than the longest of its steps the engine takes for a frame by itself. That is seen where nothing holds it up (`free`): neither the card nor a limit nor pictures between.
/// (By the time from frame to frame alone it isn't known while something does. Until 2026-12-27 it was taken from there: what it was in a loading screen stayed for as long as the card was busy with
/// pictures between, and 1-1 went at 45 frames a second with as many between where it makes 85 or 109 without. And an engine that is held for the display's steps looked as slow as those.
/// Another port of the owner's had the second.)
fn longer(was: f64, steps: f64, each: f64, free: bool) -> f64 {
    let was = if was == 0.0 { 1.2 } else { was };
    if free { was + ((each / steps.max(0.05)).clamp(1.0, 1.6) - was) * 0.1 } else { was }
}

/// What the engine takes for a frame by itself while its steps aren't known, from what was held for it so far: a frame came every `each` milliseconds with the card at work for
/// `busy` of them. Told only while the card has room to spare: near its limit it is what holds the frames up, and the pictures between with it.
/// (Until 2026-12-23 told up to 85 % of the card: every picture more made the engine look slower and so gave room for another, three of
/// them halved its 29 frames a second beside other ports, run 20261223-101615.)
fn own_time(own: f64, busy: f64, each: f64) -> f64 {
    if own == 0.0 {
        each
    } else if busy < 0.7 * each {
        own * 0.9 + each * 0.1
    } else {
        own.min(each)
    }
}

/// What the card stands still in each frame while it is busy for most of it (`own_time`'s other side). No more than 1.5 ms: what is beyond that is the engine's own.
/// (Without it, until 2026-12-25, the engine alone was thought to be as fast as the card's bare work: 140 frames a second in 1-2, where 104 to 115 came. So there seemed to be nothing in pictures between them, and none came,
/// where 82 with one between each fill a display of 165 Hz.)
fn lost_time(lost: f64, busy: f64, each: f64) -> f64 {
    if busy < 0.7 * each { lost } else { lost * 0.9 + (each - busy).clamp(0.0, 1.5) * 0.1 }
}

/// The most pictures a second, the engine's and those between them: the limit that is set, one from outside (`outside`), and the display's own rate where V-Sync holds them to it or that is the limit. The
/// generated ones have their share of it.
fn limit() -> f64 {
    use crate::host::tune;
    let display = || display().unwrap_or(f64::MAX);
    let set = match (tune::frame_cap(), tune::uncapped() != 0) {
        (n @ 1.., _) => n as f64,
        (_, false) => 59.94,
        _ if super::present::unlimited() => f64::MAX,
        _ => display(),
    };
    let set = super::outside::rate().map_or(set, |o| set.min(o));
    (if super::present::free() { set } else { set.min(display()) }) / super::generate::share() as f64
}

pub fn display() -> Option<f64> {
    crate::displayclock::snapshot().map(|s| if s.mode_hz > 0 { s.mode_hz as f64 } else { 1.0 / s.period.as_secs_f64() })
}

/// Pictures shown from one of the engine's frames to the next, that one among them, while their number goes by the room there is: the pace of
/// the engine's frames is theirs, so that the pictures between have moments of their own (`hle::libs::videoout`). 1: none.
static SHARE: AtomicU32 = AtomicU32::new(1);
pub fn share() -> u32 {
    SHARE.load(Relaxed)
}
/// The same with the generated ones: all the player sees for each of the engine's frames.
pub fn shown_for_each() -> u32 {
    share() * super::generate::share()
}
/// The least time from one of the engine's frames to the next where the display's rate is the limit: so long that the display can show all that comes for each. (None at all: nothing is held back.)
/// (Until 0.3.0 only with something between them: a display that takes frames as they come, with V-Sync off, was shown more than its rate.)
pub fn least_apart() -> Duration {
    match (shown_for_each(), display()) {
        _ if super::present::unlimited() => Duration::ZERO,
        (n, Some(hz)) => Duration::from_secs_f64(n as f64 / hz),
        _ => Duration::ZERO,
    }
}

/// The longest there may be from one of the engine's own frames to the next where pictures are put between them, in milliseconds, for one more to come and for those there are to stay: about sixty a second
/// (the owner, 2026-12-27), nearly twice what the console has. What the player does is seen that soon. (55 a second are three of a 165 Hz display's refreshes: with two between, each picture stays for one.)
const OWN: (f64, f64) = (18.3, 19.0);
/// A second of frames this far apart is too slow, whatever the last four were like.
const SLOW: f64 = 20.5;
/// How many times as many pictures have to be shown with one more for it to come, and to stay: what is as good without holds the engine's frames up for nothing.
const SEEN: (f64, f64) = (1.05, 1.02);

/// How many pictures to put in between: as many as show the most (the owner, 2026-12-27) while the engine's own frames still come about sixty times a second (`OWN`), or hardly later than they would by
/// themselves where that is slower. The engine takes `own` milliseconds for a frame by itself, the card `work` for it and for each one between and stands still for `lost` a frame, without any and with
/// some, and no more than `limit` a second are shown. `seen`: how far apart the engine's frames really are with so many, where that was seen (0: it wasn't). `up`: for one more to come they have to be that much
/// shorter than the longest there may be, with a view that is so much heavier.
/// (Until then one more had to show nearly a third more: in none of 20 places it did, 104 pictures a second where one between shows 126. Another port of the owner's goes by sixty as well.)
///
/// What there is `now` stays where it wouldn't come: the number is not to change all the time.
fn room(now: usize, own: f64, work: (f64, f64), lost: (f64, f64), seen: &[f64; MOST as usize + 1], limit: f64, up: (f64, f64)) -> usize {
    let own = own.max(work.0 + lost.0);
    // The engine's own frame with so many between: by the card's work, and held for the limit; what is shown then.
    let with = |n: usize| if seen[n] > 0.0 { seen[n] } else { own.max((work.0 + n as f64 * work.1) * if n > now { up.1 } else { 1.0 } + if n > 0 { lost.1 } else { lost.0 }) }.max((n + 1) as f64 * 1e3 / limit);
    let shown = |n: usize| (n + 1) as f64 / with(n);
    let right = |n: usize| {
        let (longest, longer, more) = if n > now { (OWN.0 * up.0, 1.05 * up.0.max(1.0 / 1.05), SEEN.0) } else { (OWN.1, 1.15, SEEN.1) };
        with(n) <= (own * longer).max(longest) && shown(n) >= shown(n - 1) * more
    };
    (1..=super::generate::most_between()).take_while(|n| right(*n)).last().unwrap_or(0)
}

// --- The view's edges ---------------------------------------------------------------------------------------------------------

/// The main view's constants of the frame the engine is making (`jitter`), and how much wider its view is to be for what comes between that
/// frame and the next: radians to every side.
static VIEW: AtomicU64 = AtomicU64::new(0);
static WIDER: AtomicU32 = AtomicU32::new(0);

/// A frame's camera is known, and the one before it. The engine leaves out what this frame doesn't see before the next camera is known, so it is
/// taken to go on as it went, somewhat faster; with that much more to every side nothing is missing along the edge it turns to.
pub fn turned(constants: u64, now: &crate::jitter::Cam, last: Option<&crate::jitter::Cam>, hand: f32) {
    let step = last.map(|l| between::apart(&rows(l), &rows(now)));
    static BEFORE: Mutex<Option<(f32, f32)>> = Mutex::new(None);
    let mut b = BEFORE.lock();
    // (Behind a cut nobody knows where it goes on to.)
    let step = step.filter(|d| !between::cut(*d, *b) || between::swung(*d, hand));
    *b = step;
    VIEW.store(constants, Relaxed);
    WIDER.store(step.map_or(0.0, |d| wider(d.0, d.1)).to_bits(), Relaxed);
}

/// (Something two metres away goes by at the side as fast as the way says.)
fn wider(far: f32, turned: f32) -> f32 {
    (0.3 + 1.25 * turned.min(40.0)).to_radians() + (far / 2.0).atan()
}

/// eboot+0x99b170 entry (`titlefix`): rsi a view's matrix (three rows), rdx its projection (four columns). Of the main view's the planes are
/// made from a wider projection.
pub extern "sysv64" fn widen(regs: *const u64, _arg: u32) {
    let vc = VIEW.load(Relaxed);
    if vc == 0 || MODE.load(Relaxed) == 0 || RESTS.load(Relaxed) {
        return;
    }
    // SAFETY: the engine's own objects at the entry of its function; `regs` is the trampoline's save area, which it restores rdx from.
    unsafe {
        let (rsi, rdx) = (*regs.add(6), *regs.add(2));
        let same = |a: u64, b: u64, n: usize| a == b || (0..n).all(|k| *((a + 4 * k as u64) as *const u32) == *((b + 4 * k as u64) as *const u32));
        // (Its matrix at +0xc4 and its projection at +0xc of its constants, or a copy of them.)
        if !same(rsi, vc + 0xc4, 12) || !same(rdx, vc + 0xc, 16) {
            return;
        }
        thread_local!(static P: std::cell::UnsafeCell<[f32; 16]> = const { std::cell::UnsafeCell::new([0.0; 16]) });
        P.with(|p| {
            let p = &mut *p.get();
            *p = *(rdx as *const [f32; 16]);
            opened(p, f32::from_bits(WIDER.load(Relaxed)));
            *(regs as *mut u64).add(2) = p.as_ptr() as u64;
        });
    }
}

/// A projection (its columns one after another) that sees `more` radians further to every side.
fn opened(p: &mut [f32; 16], more: f32) {
    for r in 0..2 {
        let half = (1.0 / p[5 * r].max(1e-3)).atan();
        let k = 1.0 / ((half + more).min(1.5).tan() * p[5 * r]);
        (0..4).for_each(|c| p[4 * c + r] *= k);
    }
}

// --- Which work comes again ---------------------------------------------------------------------------------------------------

/// What a compute program of the engine's is here.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum What {
    Once,
    /// (Which of `between::REPEATS`; one of `KNOWN`, or any other.)
    Again(u8, Option<Step>),
    /// Makes an image smaller: the picture's again, others' not.
    Smaller(u8),
    /// The engine's copy, the step that skins a mesh, the one for a cloth's directions, the one that places fur (it comes again; which of `between::REPEATS`).
    Copies,
    Skins,
    Cloth,
    Fur(u8),
    /// Draws particles.
    Particles,
}

/// A step among those that come again whose own table matters. (Which: read off two kept frames in a row, 2026-12-23; `--follows` of the redraw
/// tool, local-data/scripts/newr/carried2.py.)
struct Known {
    /// How its name begins.
    name: &'static str,
    /// Where it names a result the next frame reads, and where the frame before's, which it reads itself: the two take turns. (None: there is one
    /// alone, or the other isn't named here.)
    hands_on: Option<(u64, Option<u64>)>,
    /// What else in it is to be made anew, and where.
    holds: Option<(Kind, u64)>,
}

/// One of `KNOWN`.
type Step = u8;

const KNOWN: [Known; 11] = [
    Known { name: "temporalaa/cs_main", hands_on: Some((0x100, Some(0x90))), holds: None },
    Known { name: "hbao/cs_main", hands_on: Some((0xc0, Some(0x80))), holds: None },
    Known { name: "depthsharedprep/cs_main", hands_on: Some((0x40, None)), holds: None },
    Known { name: "depthoffield/cs_dofamount_", hands_on: Some((0x470, Some(0x410))), holds: None },
    Known { name: "ssrcreaterays/", hands_on: Some((0x60, None)), holds: None },
    Known { name: "ssrraymarch/", hands_on: Some((0x180, Some(0x140))), holds: None },
    Known { name: "fogscatter/cs_scatter", hands_on: Some((0x1a0, Some(0x110))), holds: Some((Kind::Rows(3), 0)) },
    Known { name: "ambientshadowocclusioncull/", hands_on: None, holds: Some((Kind::Rows(4), 0)) },
    Known { name: between::FOG.0, hands_on: None, holds: Some((Kind::Fog, between::FOG.1 as u64)) },
    Known { name: between::PROBES.0, hands_on: None, holds: Some((Kind::Probes, between::PROBES.1 as u64)) },
    Known { name: "motionblursetup/", hands_on: None, holds: Some((Kind::Blur, 0)) },
];

/// So many words of a program tell it from all others here (`Programs`: checked when they are read).
const FIRST: usize = 64;

struct Programs {
    by_words: HashMap<[u32; FIRST], What>,
    /// Those that are shorter, whole.
    short: Vec<(Vec<u32>, What)>,
    /// By where they lie, once met.
    seen: ByPlace<What>,
    /// Which of its data names a program's table, if it makes the entries of particles drawn as meshes (`notes::meshes`).
    meshes: ByPlace<Option<u32>>,
    /// Where a vertex program takes its corners from (`agc::corners`).
    corners: ByPlace<Option<Arc<agc::corners::Corners>>>,
}

static PROGRAMS: OnceLock<Option<Programs>> = OnceLock::new();

fn programs() -> Option<&'static Programs> {
    static ASKED: std::sync::Once = std::sync::Once::new();
    ASKED.call_once(|| {
        // (A few dozen files: read beside the game's frames.)
        let _ = std::thread::Builder::new().name("between-read".into()).stack_size(8 << 20).spawn(|| {
            let _ = PROGRAMS.set(Programs::read());
        });
    });
    PROGRAMS.get()?.as_ref()
}

impl Programs {
    fn read() -> Option<Programs> {
        const ROOT: &str = "coredata/enginesupport/shaders/_ps5";
        const COPIES: &str = "cs_memset32";
        let t = Instant::now();
        let src = crate::game::source();
        let wanted = |folder: &str| folder.starts_with(COPIES) || between::SKINS.starts_with(folder) || between::CLOTH.starts_with(folder) || between::PARTICLES.starts_with(folder) || between::REPEATS.iter().any(|r| r.split('/').next() == Some(folder));
        let list = |d: &str| -> Vec<(String, bool)> {
            // (Only those folders, of all the game's programs.)
            if !(ROOT.starts_with(d) || d.starts_with(ROOT)) {
                return Vec::new();
            }
            src.list(d).map(|v| v.into_iter().map(|e| (e.name, e.dir)).filter(|e| d != ROOT || wanted(&e.0)).collect()).unwrap_or_default()
        };
        let read = |p: &str| src.read(p).map_err(|e| e.to_string());
        let (bundles, bad) = agc::bundles::read_game_with(&list, &read);
        let mut by_words: HashMap<[u32; FIRST], What> = HashMap::new();
        let mut short: Vec<(Vec<u32>, What)> = Vec::new();
        let (mut n, mut twice) = (0, 0);
        for b in &bundles {
            let Some((_, name)) = b.path.split_once("_ps5/") else { continue };
            let what = if name.starts_with(COPIES) {
                What::Copies
            } else if name.starts_with(between::SKINS) {
                What::Skins
            } else if name.starts_with(between::CLOTH) {
                What::Cloth
            } else if name.starts_with(between::PARTICLES) {
                What::Particles
            } else if let Some(r) = between::repeats(name) {
                if name.starts_with(between::FUR) { What::Fur(r as u8) } else if between::makes_smaller(name) { What::Smaller(r as u8) } else { What::Again(r as u8, KNOWN.iter().position(|k| name.starts_with(k.name)).map(|k| k as Step)) }
            } else {
                What::Once
            };
            for p in &b.programs {
                let from = agc::bundles::Object::parse(&p.object).and_then(|x| x.program_offset()).unwrap_or(0) as usize / 4;
                let code = p.code.get(from..).unwrap_or(&[]);
                // (As far as it goes: what lies behind it in the game's memory is something else.)
                let end = rdna::decode_program(code).ok().and_then(|v| v.last().map(|l| (l.pc / 4) as usize + l.len as usize)).unwrap_or(code.len()).min(code.len());
                n += 1;
                let was = match code[..end].first_chunk::<FIRST>() {
                    Some(w) => by_words.insert(*w, what),
                    None if end == 0 => None,
                    None => {
                        let was = short.iter().find(|s| s.0 == code[..end]).map(|s| s.1);
                        short.push((code[..end].to_vec(), what));
                        was
                    }
                };
                if was.is_some_and(|x| x != what) {
                    twice += 1;
                }
            }
        }
        crate::info!("render: between: {n} programs of {} files read in {:.0} ms ({} not read, {twice} not told apart)", bundles.len(), t.elapsed().as_secs_f64() * 1e3, bad.len());
        if n == 0 || twice > 0 {
            crate::warn!("render: between: no pictures between frames: the game's programs for them can't be told");
            return None;
        }
        short.sort_by_key(|s| std::cmp::Reverse(s.0.len()));
        Some(Programs { by_words, short, seen: ByPlace::default(), meshes: ByPlace::default(), corners: ByPlace::default() })
    }

    /// The list of corners a draw of the interface's takes them from: where it lies, bytes from one to the next, how many there are; whether they are points of the target.
    fn corners(&self, v: &agc::draws::Stage) -> Option<(u64, u32, u32, bool)> {
        let own = self.corners.get(v.address, &read, || {
            let words = [1024usize, 512, 256, 128, 64, 32].iter().find_map(|&n| { let mut w = vec![0u32; n]; read(v.address, &mut w).then_some(w) })?;
            let code = rdna::decode_program(&words).ok()?;
            agc::corners::of(&code, &rdna::analysis::analyze(&code, v.user_sgprs(), 8)).map(Arc::new)
        })?;
        let mut w = [0u32; 4];
        for (x, p) in w.iter_mut().zip(&own.list) {
            *x = agc::programs::eval_prov(p, &v.user, v.address, &read)?;
        }
        agc::corners::list(&w).map(|(at, stride, n)| (at, stride, n, own.points))
    }

    /// Stones and splinters, particles drawn as solid meshes: where this program puts their entries, and how many there may be. (Told by the list its table names first, and by the program
    /// itself once.)
    fn thrown(&self, r: &agc::regs::ComputeRegs) -> Option<(u64, u32)> {
        use rdna::translate::notes::{MESH, MESHES, TABLES, meshes};
        let root = pointer(&r.user, 0);
        let mut w = [0u32; 6];
        if root < rdna::translate::PT_BASE || root & 3 != 0 || !read(root + TABLES[0] as u64, &mut w) {
            return None;
        }
        TABLES.into_iter().find_map(|t| {
            let table = pointer(&w, (t - TABLES[0]) as usize / 4);
            let mut d = [0u32; 4];
            if table < rdna::translate::PT_BASE || table & 3 != 0 || !read(table + MESHES as u64, &mut d) || d[1] >> 16 & 0x3FFF != MESH || !(1..=1 << 16).contains(&d[2]) {
                return None;
            }
            let own = self.meshes.get(r.address, &read, || {
                let words = [8192usize, 4096, 2048, 1024].iter().find_map(|&n| { let mut v = vec![0u32; n]; read(r.address, &mut v).then_some(v) })?;
                let code = rdna::decode_program(&words).ok()?;
                meshes(&code, &rdna::analysis::analyze(&code, (r.rsrc2 >> 1 & 0x1F).min(16) as u16, 0))
            });
            (own == Some(t)).then(|| (pointer(&d, 0), d[2]))
        })
    }

    fn what(&self, a: u64) -> What {
        self.seen.get(a, &read, || {
            let mut w = [0u32; FIRST];
            if !read(a, &mut w) {
                return What::Once;
            }
            self.by_words.get(&w).copied().or_else(|| self.short.iter().find(|s| w.starts_with(&s.0)).map(|s| s.1)).unwrap_or(What::Once)
        })
    }
}

fn read(a: u64, out: &mut [u32]) -> bool {
    agc::build::Host::read(&super::GameHost, a, out)
}

fn pointer(w: &[u32], k: usize) -> u64 {
    w[k] as u64 | ((w[k + 1] & 0xFFFF) as u64) << 32
}

// --- What a frame says of itself as it is gone through -----------------------------------------------------------------------

#[derive(Clone, Default)]
struct Seen {
    /// The view's block on the card, the one of the processor's brought there last, the picture's size as the last one says that holds the frame's own camera. (The
    /// lamps' and the sun's shadow maps have blocks too, and the same way to the card.)
    to: u64,
    from: u64,
    size: (u32, u32),
    /// Whether the last block is another view's: a lamp's, the sun's. The shadow maps cleared this frame that come again.
    other: bool,
    cleared: Vec<u64>,
    /// (While the watch is on.) The size the last block says, whosever; what came up in the frame's order, and how often one after another.
    said: (u32, u32),
    judged: Vec<(Judged, u32)>,
    /// Those brought there that work that comes again read; the compute queues' own.
    marks: Vec<u64>,
    others: Vec<u64>,
    /// The tables of the steps that matter; those of the particles' passes.
    tables: Vec<(Step, u64)>,
    passes: Vec<u64>,
    /// Records of moving things, by where on the card: where the processor's lies.
    things: HashMap<u64, u64>,
    /// Skinned meshes and cloths: where their corners are, where they were, how many. The tips of fur.
    skins: Vec<(u64, u64, u32)>,
    /// Which of them are cloths, by where their corners are now.
    cloths: std::collections::HashSet<u64>,
    fur: Vec<(u64, u64, u32)>,
    /// Lists of stones and splinters: where, how many there may be.
    thrown: Vec<(u64, u32)>,
    /// All the frame brought to the card by copies: where, how many numbers.
    brought: HashMap<u64, u32>,
    /// The interface's layer was cleared, and the pass that puts it before the picture hasn't come yet: all that is drawn meanwhile is the interface's. What is drawn into that layer, piece by piece.
    interface: bool,
    drawn: Vec<Drawn>,
    /// The corners of all of these, one after another.
    corners: Vec<u32>,
    /// Whether the fog's volume isn't lit anew for this frame's pictures (asked where the first step comes that does so); that volume.
    takes_fog: Option<bool>,
    fog: Option<Fog>,
    /// What all of these held when the frame's commands were gone through, by where it lies. (The pictures are made after the frame's flip. The engine may have written
    /// something else there by then.)
    words: HashMap<u64, Vec<u32>>,
}

/// The volume a frame's fog is lit into, as the step that does it has it in its table (`between::FOG_SEEN`): how its columns and slices lie before the camera (`between::fog_seen`), how many there
/// are; the numbers of the image it writes and of the one with the frame before's, which takes turns with it; the memory of what is in the air, that is drawn into slice by slice.
#[derive(Clone, Copy, Debug)]
struct Fog {
    ray: [f32; 4],
    depth: [f32; 3],
    size: [u32; 3],
    now: u32,
    past: u32,
    media: u64,
}

/// That step.
const SCATTER: &str = "fogscatter/cs_scatter";

impl Fog {
    fn of(table: u64) -> Option<Fog> {
        use agc::images::{TDesc, number};
        let mut w = [0u32; 0x1c0 / 4];
        if !read(table, &mut w) {
            return None;
        }
        let [media, past, now] = [0xf0, 0x110, 0x1a0].map(|at: usize| -> [u32; 8] { std::array::from_fn(|k| w[at / 4 + k]) });
        let (images, t, before) = (super::images()?, TDesc::decode(&now), TDesc::decode(&past));
        let (a, b) = (images.named(&now)?, images.named(&past)?);
        let f = |at: usize| f32::from_bits(w[at / 4]);
        let fog = Fog { ray: [f(0x40), f(0x44), f(0x48), f(0x4c)], depth: [f(0x70), f(0x74), f(0x78)], size: [t.width, t.height, t.depth], now: number(&now), past: number(&past), media: TDesc::decode(&media).base };
        let turns = !Arc::ptr_eq(&a, &b) && a.image.desc == b.image.desc && a.storage && t.three_d() && before.three_d() && fog.now != 0 && fog.past != 0 && fog.size.iter().all(|n| *n < 1024);
        let known = fog.ray.iter().chain(&fog.depth).all(|x| x.is_finite()) && fog.ray[0] != 0.0 && fog.ray[1] != 0.0 && fog.depth[0] > 1.0 && fog.depth[1] > 0.0;
        (turns && known).then_some(fog)
    }
}

/// A piece of the interface, a card as a rule (a draw holds many: all that has the same texture): what it is drawn by and with and how far it reaches; where its corners lie, bytes from one to the
/// next, how many; the layer's size where they are points of it (else they go from -1 to 1 across it, upwards); where they are among `Seen::corners`.
#[derive(Clone, Copy, Debug)]
struct Drawn {
    mark: between::marks::Mark,
    at: u64,
    stride: u32,
    n: u32,
    points: Option<[f32; 2]>,
    first: usize,
}

impl Drawn {
    fn words(&self) -> usize {
        (self.n * self.stride / 4) as usize
    }
    /// Its corners, so far from where the frame has them.
    fn on(&self, corners: &[u32], by: [f32; 2]) -> Vec<f32> {
        let by = self.points.map_or(by, |s| [by[0] * s[0] / 2.0, -by[1] * s[1] / 2.0]);
        let mut v: Vec<f32> = corners[self.first..self.first + self.words()].iter().map(|x| f32::from_bits(*x)).collect();
        for corner in v.chunks_exact_mut(self.stride as usize / 4) {
            corner[0] += by[0];
            corner[1] += by[1];
        }
        v
    }
}

/// What was asked whether it comes again: a target by its size, or a step of the engine's (`between::REPEATS`), and what was said.
#[derive(Clone, Copy, PartialEq)]
enum Judged {
    /// (Of depth alone; whether the rule before 2026-12-23's evening, by whosever block came last, would have said the opposite.)
    Target { size: (u32, u32), depth: bool, again: bool, other: bool },
    Step { which: u8, again: bool },
    /// The way of a view's block to the card: whether of the frame's own camera, and to another place than the last one.
    View { own: bool, moved: bool },
}

impl Seen {
    /// Whether it skinned any.
    fn figures(&self) -> bool {
        self.skins.iter().any(|s| !self.cloths.contains(&s.0))
    }

    fn judged(&mut self, j: Judged) {
        let n = self.judged.len();
        match self.judged.last_mut() {
            Some(l) if l.0 == j => l.1 += 1,
            _ if n < 4096 => self.judged.push((j, 1)),
            _ => {}
        }
    }

    /// `n` dwords at `a` as they are now, for later.
    fn keep(&mut self, a: u64, n: usize) {
        if self.words.get(&a).is_none_or(|w| w.len() < n) {
            let mut w = vec![0u32; n];
            if read(a, &mut w) {
                self.words.insert(a, w);
            }
        }
    }

    fn read(&self, a: u64, out: &mut [u32]) -> bool {
        match self.words.get(&a) {
            Some(w) if w.len() >= out.len() => {
                out.copy_from_slice(&w[..out.len()]);
                true
            }
            _ => false,
        }
    }

    fn floats(&self, a: u64, n: usize) -> Option<Vec<f32>> {
        let w = self.words.get(&a)?.get(..n)?;
        Some(w.iter().map(|x| f32::from_bits(*x)).collect())
    }

    /// The records a buffer's descriptor at `at` names, `each` dwords one: where they lie, how many.
    fn named(&self, at: u64, each: usize) -> Option<(u64, usize)> {
        let mut w = [0u32; 4];
        let b = self.read(at, &mut w).then(|| between::buffer(&w)).flatten().filter(|b| b.1 as usize == 4 * each && b.2 > 0 && b.2 <= 1024)?;
        Some((b.0, b.2 as usize))
    }

    /// What stands in a table at `at`, kept: a buffer's descriptor with the records it names, or the numbers themselves.
    fn keep_kind(&mut self, kind: Kind, at: u64) {
        let (each, many) = kind.size();
        if !many {
            self.keep(at, each);
            return;
        }
        self.keep(at, 4);
        if let Some((a, n)) = self.named(at, each) {
            self.keep(a, each * n);
        }
    }

    /// (While the watch is on.) What of it isn't there any more as it was: said the first times.
    fn check(&self, view: u64) {
        static SAID: AtomicU32 = AtomicU32::new(0);
        for (&a, was) in &self.words {
            let mut now = vec![0u32; was.len()];
            let read = read(a, &mut now);
            let Some(k) = (0..was.len()).find(|&k| !read || was[k] != now[k]) else { continue };
            COUNTS[17].fetch_add(1, Relaxed);
            if SAID.fetch_add(1, Relaxed) < 24 {
                let off = was.iter().zip(&now).filter(|x| x.0 != x.1).count();
                let what = [
                    (self.tables.iter().any(|t| (t.1..t.1 + 0x600).contains(&a)), "in a step's table"),
                    (self.others.contains(&a), "a compute queue's view"),
                    (self.passes.contains(&a), "a pass's table"),
                    (self.things.values().any(|t| *t == a), "a thing's record"),
                    (was.len() == between::DWORDS, "a view's block"),
                ];
                let what = what.iter().find(|w| w.0).map_or("records", |w| w.1);
                crate::info!("render: between: view {view}: {what} at {a:#x}, {} dwords, written over before its pictures were made: {off} of them, the first {k} ({:#x}, now {:#x})", was.len(), was[k], now[k]);
            }
        }
    }
}

/// What a frame brought to the card of what moves. (Some things aren't brought every frame, far ones above all: with nothing from the frame right
/// before, the two places a record names are further apart than one frame's way.)
#[derive(Default)]
struct Moved {
    skins: std::collections::HashSet<u64>,
    /// (Both places of each record.)
    things: HashMap<u64, Vec<f32>>,
}

/// A frame whose pictures are to be made.
struct Plan {
    /// The mark its particles' ways bear (`notes`).
    noted: u32,
    seen: Seen,
    /// The view's number, camera and time, how many pictures, the display buffer, the engine's frame's number in the window.
    view: u64,
    cam: crate::jitter::Cam,
    time: (f32, f32),
    n: usize,
    index: i32,
    of: u64,
}

#[derive(Default)]
struct State {
    seen: Seen,
    written: agc::depths::Written,
    plan: Option<Plan>,
    /// So many frames in a row no picture could be put behind; so many none was wanted behind (`RESTS`); so many recorded for them since it was off.
    missed: u32,
    idle: u32,
    warm: u32,
    index: i32,
    number: u64,
    /// The camera a frame before, by number; what moved then: where each skinned mesh's corners were put, where each thing's record said it is.
    last: Option<(u64, Rows)>,
    /// How far it came in the last step, and how many degrees it turned (None: there was a cut); that step, cut or not (`between::goes_on`).
    came: Option<(f32, f32)>,
    way: Option<([f32; 3], f32)>,
    /// How far it goes to the next frame, whose pictures are made.
    camera: [f32; 3],
    moved: Moved,
    /// What each thing's record said last, by where it lies: whose it was until the next frame's came.
    records: HashMap<u64, [u32; between::THING]>,
    /// Where each mesh drawn so far lies, and which of its two sets of corners was written last; what else has its place.
    sets: between::Sets,
    /// Whether the next frame's first lists wait after all: there is no room for what they write over (`early`).
    wait: bool,
    poses: Poses,
    kept: Kept,
    /// Depth targets that were drawn under another view than the frame's own: shadow maps of what moves (`shadow`).
    shadows: std::collections::HashSet<u64>,
    /// Images for what is put aside, by what they are for; the corners of skinned meshes; the program for those.
    aside: Vec<(Step, Image)>,
    /// What hangs on the world in the interface.
    marks: between::marks::Marks,
    /// Which meshes were put somewhere else: the program, how far each went (`between::LEAP`); which is which, by its two sets of corners, with the frame it was last asked in.
    leaps: Option<(Pipeline, Buffer)>,
    steps: HashMap<(u64, u64, u32), (u32, u64)>,
    corners: Option<Buffer>,
    /// The most bytes of them a picture asked for lately, over so many pictures.
    corners_most: (u64, u32),
    onward: Option<Pipeline>,
    /// The program that carries stones on, and where what the frame has of them is kept meanwhile.
    throws: Option<(Pipeline, Buffer)>,
    /// How far each figure's corners reach (`spans`).
    spans: Option<Buffer>,
    /// Particles that belong to the camera: the program for them, and what it finds.
    cards: Option<(Pipeline, Buffer)>,
    /// The fog's volume as the last frame had it (none: there was none, or it can't be taken over), and the program that takes it over.
    fog: Option<Fog>,
    fogs: Option<Pipeline>,
    room: Room,
}

impl State {
    /// They come again after a while without: nothing is known of the frame before.
    fn begin_anew(&mut self) {
        let seen = std::mem::take(&mut self.seen);
        (self.seen.to, self.seen.from, self.seen.size, self.seen.said, self.seen.other) = (seen.to, seen.from, seen.size, seen.said, seen.other);
        (self.plan, self.last, self.came, self.way) = (None, None, None, None);
        (self.moved, self.records, self.sets, self.marks) = Default::default();
        (self.missed, self.idle, self.warm, self.wait) = (0, 0, 0, false);
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// The interface's layer, which isn't drawn again (`upscale` tells it when the output pass reads it).
pub static LAYER: AtomicU64 = AtomicU64::new(0);

/// What a skinning step writes: where a mesh's corners are now, where they were, how many. (Its user data points to its tables: what the mesh is made from, the whole figure's, the part's own.)
fn skinned(user: &[u32; 16], groups: u32) -> Option<(u64, u64, u32)> {
    let (mut u, mut t) = ([0u32; 6], [0u32; 0x80 / 4]);
    (read(pointer(user, 0), &mut u) && read(pointer(&u, 4), &mut t)).then(|| between::skinned(&t, groups)).flatten()
}

/// What a cloth's step says of its corners, by what was `brought` before it.
fn cloth(user: &[u32; 16], brought: &HashMap<u64, u32>) -> Vec<(u64, u64, u32)> {
    let (mut u, mut t) = ([0u32; 2], [0u32; 0x60 / 4]);
    let l = (read(pointer(user, 0), &mut u) && read(pointer(&u, 0), &mut t)).then(|| between::cloth(&t)).flatten();
    l.map_or(Vec::new(), |(at, n)| between::cloth_corners(at, n, |a| brought.get(&a).copied()))
}

/// `agc::build::Host::repeats`. The interface comes again apart: where something in it moves.
pub fn repeats(queue: u32, regs: &Regs, op: Op, w: &[u32], late: bool, next: &dyn Fn() -> Option<u64>) -> Again {
    if let Some(p) = programs() {
        if interface(regs, op, w) {
            return Again::Apart;
        }
        if comes_again(p, queue, regs, op, w, late, next) {
            return Again::Yes;
        }
    }
    Again::No
}

/// Whether this is the interface's: what is drawn and cleared from where its layer is cleared until the pass that puts it before the picture. (A line of writing is put together in an image of its
/// own first, one after another in the same: all of it comes again, or none.)
fn interface(regs: &Regs, op: Op, w: &[u32]) -> bool {
    let layer = LAYER.load(Relaxed);
    if layer == 0 {
        return false;
    }
    match op {
        Op::Draw { .. } | Op::DrawIndirect { .. } => {
            let mut g = STATE.lock();
            let s = &mut g.get_or_insert_default().seen;
            s.interface = s.interface && super::upscale::step(agc::draws::Stage::both(regs).1.address) != Some(resolve::Step::Output);
            s.interface
        }
        Op::Private { op: agc::tape::CLEAR_COLOR, .. } => {
            let mut g = STATE.lock();
            let s = &mut g.get_or_insert_default().seen;
            s.interface |= w[0] as u64 | (w[1] as u64) << 32 == layer && !without("interface");
            s.interface
        }
        _ => false,
    }
}

/// `agc::build::Host::apart`: a draw of the interface's, of the frame whose view is `tag` - 1. Whether it was moved along with a view that was turned since the interface was laid out. (One that isn't
/// understood stays where the frame has it: said once for each program.)
pub fn apart(regs: &Regs, op: Op, tag: u64) -> bool {
    static SAID: Mutex<Vec<(u64, &'static str)>> = Mutex::new(Vec::new());
    let l = mark_of(regs, op, tag);
    if let Err(why) = l {
        let program = agc::draws::Stage::both(regs).0.address;
        let mut l = SAID.lock();
        if l.len() < 64 && !l.contains(&(program, why)) {
            l.push((program, why));
            crate::info!("render: between: a draw of the interface's stays where the frame has it: {why}; vertex program {program:#x}, {op:?}");
        }
    }
    l.unwrap_or(false)
}

/// `agc::build::Host::looked_at`, `looked_through`: the interface without pictures in between, while something in it hangs on the world and the view turns (`turn::hangs`).
pub fn looked_at(regs: &Regs, op: Op, w: &[u32], tag: u64) -> bool {
    interface(regs, op, w) && matches!(op, Op::Draw { .. }) && apart(regs, op, tag)
}
pub fn looked_through(tag: u64) {
    let mut g = STATE.lock();
    let s = g.get_or_insert_default();
    let l: Vec<between::marks::Mark> = std::mem::take(&mut s.seen.drawn).iter().map(|d| d.mark).collect();
    s.seen.corners.clear();
    s.seen.interface = false;
    s.marked(tag, &l);
}

impl State {
    /// The interface of the frame whose view is `tag` - 1 has these.
    fn marked(&mut self, tag: u64, l: &[between::marks::Mark]) {
        let Some((cam, time)) = crate::jitter::marked(tag).and_then(|j| Some((j.cam?, j.time))) else {
            self.marks = Default::default();
            return;
        };
        // (Where the game's own camera saw it from: that is what it was laid out for.)
        let v = tag.checked_sub(1).and_then(crate::turn::view);
        self.marks.frame(eye(&v.as_ref().map_or(rows(&cam), |v| v.game), &cam, 1.0), l, time.1 as f64 * 60.0);
        if let Some(v) = v {
            self.marks.said(v.placed());
        }
    }
}

fn mark_of(regs: &Regs, op: Op, tag: u64) -> Result<bool, &'static str> {
    use agc::draws::cx;
    let Some(p) = programs() else { return Ok(false) };
    // (Its list of corners gone through one after another: 0x2D.)
    let Op::Draw { kind: 0x2D, count, .. } = op else { return Err("it doesn't go through its list of corners one after another") };
    let c = |r: u32| regs.ctx[r as usize];
    let color = (c(cx::CB_COLOR0_BASE) as u64) << 8 | (c(cx::CB_COLOR0_BASE_EXT) as u64 & 0xFF) << 40;
    if color != LAYER.load(Relaxed) {
        return Ok(false);
    }
    let a = c(cx::CB_COLOR0_ATTRIB2);
    let size = [((a >> 14 & 0x3FFF) + 1) as f32, ((a & 0x3FFF) + 1) as f32];
    let (v, ps) = agc::draws::Stage::both(regs);
    let (at, stride, n, points) = p.corners(&v).ok_or("its program doesn't take corners as they lie in a list")?;
    let uc = |r: u32| regs.get(agc::tape::Space::Uconfig, r);
    let from = uc(agc::draws::uc::GE_INDX_OFFSET);
    let (at, n) = (at + from as u64 * stride as u64, n.saturating_sub(from).min(count));
    if n == 0 || n as usize > MARKED || stride > 24 {
        return Err("its list of corners is of another kind");
    }
    let mut l = vec![0u32; (n * stride / 4) as usize];
    let mut key = std::hash::DefaultHasher::new();
    // (The writing names its texture in a table made anew in every frame.)
    let with = if ps.user_sgprs() >= 8 { &ps.user[..8] } else { &[] };
    std::hash::Hash::hash(&(v.address, ps.address, with), &mut key);
    let key = std::hash::Hasher::finish(&key);
    if !read(at, &mut l) {
        return Err("its corners can't be read");
    }
    // (Two triangles make a card: 4 is a list of them, 6 a strip.)
    let each = if uc(agc::draws::uc::VGT_PRIMITIVE_TYPE) & 0x3F == 4 && n % 6 == 0 { 6 } else { n };
    // (A view that was turned since the interface was laid out: from where the game saw it, and from where it is drawn.)
    let turned = tag.checked_sub(1).and_then(crate::turn::view).filter(|v| v.game != v.eye).zip(crate::jitter::marked(tag).and_then(|j| j.cam)).map(|(v, c)| (eye(&v.game, &c, 1.0), eye(&v.eye, &c, 1.0)));
    let mut wrote = false;
    let mut g = STATE.lock();
    let State { seen: s, marks, .. } = g.get_or_insert_default();
    let turned = turned.filter(|_| marks.hanging() > 0 && !without("along"));
    for (i, l) in l.chunks_exact((each * stride / 4) as usize).enumerate() {
        let mut m = between::marks::Mark { key, low: [f32::INFINITY; 2], high: [f32::NEG_INFINITY; 2] };
        for corner in l.chunks_exact(stride as usize / 4) {
            let v = [f32::from_bits(corner[0]), f32::from_bits(corner[1])];
            let v = if points { [2.0 * v[0] / size[0] - 1.0, 1.0 - 2.0 * v[1] / size[1]] } else { v };
            for k in 0..2 {
                (m.low[k], m.high[k]) = (m.low[k].min(v[k]), m.high[k].max(v[k]));
            }
        }
        // (One that lies wholly outside the picture is a menu's that waits there.)
        if s.drawn.len() < 4096 && (0..2).all(|k| m.low[k] < 1.0 && m.high[k] > -1.0) {
            let d = Drawn { mark: m, at: at + i as u64 * (each * stride) as u64, stride, n: each, points: points.then_some(size), first: s.corners.len() };
            s.corners.extend_from_slice(l);
            // (Its place in the memory the game wrote this frame's corners into: nothing else reads it, and the card hasn't got it yet.)
            if let Some(by) = turned.as_ref().and_then(|(laid, drawn)| marks.along(&m, laid, drawn))
                && !super::buffers::is_ours(d.at)
            {
                let v = d.on(&s.corners, by);
                // SAFETY: so many words there, read just now and as many as are written.
                unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, d.at as *mut u8, 4 * v.len()) };
                COUNTS[35].fetch_add(1, Relaxed);
                wrote = true;
            }
            s.drawn.push(d);
        }
    }
    Ok(wrote)
}

/// So many corners at most has a draw of the interface's: the engine begins another one then.
const MARKED: usize = 3072;

/// So many frames more are written down with all their interface's draws and their camera (diagnosis: the control command `interface <n>`; into the run's folder).
pub static WRITTEN: AtomicU32 = AtomicU32::new(0);

fn write_down(view: u64, cam: &crate::jitter::Cam, time: (f32, f32), l: &[Drawn]) {
    use std::io::Write;
    if WRITTEN.fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1)).is_err() {
        return;
    }
    let Some(mut f) = crate::run_dir().and_then(|d| std::fs::OpenOptions::new().create(true).append(true).open(d.join("interface.txt")).ok()) else { return };
    let mut s = format!("view {view} time {} {} camera {:?} projection {:?}\n", time.0, time.1, rows(cam), cam.proj);
    for d in l {
        s += &format!("  {:016x} {} {:#x} {} {:?} {:?} {}\n", d.mark.key, d.n, d.at, d.stride, d.mark.low, d.mark.high, d.points.is_some());
    }
    let _ = f.write_all(s.as_bytes());
}

fn comes_again(p: &Programs, queue: u32, regs: &Regs, op: Op, w: &[u32], late: bool, next: &dyn Fn() -> Option<u64>) -> bool {
    use agc::draws::cx;
    let mut g = STATE.lock();
    let state = g.get_or_insert_default();
    let watched = super::watching::on();
    // **A step that comes behind its frame's flip is that frame's still**: it goes with that one's pictures, or with none if they are made. Counted to the next frame, its view and its table were put back into
    // memory the engine had for the frame behind that by then (it uses a frame's again as soon as that one's pictures are drawn): one frame of the engine's in some hundred thousand was drawn with another's
    // numbers, mostly where the size of the picture changes. White all over, its fog's program without an end (run mix of 2026-12-28).
    if late {
        if let What::Again(k, _) | What::Smaller(k) | What::Fur(k) = p.what(regs.compute().address) {
            COUNTS[33].fetch_add(1, Relaxed);
            // (While the watch is on: which steps, each the first times.)
            static SAID: [AtomicU32; 64] = [const { AtomicU32::new(0) }; 64];
            if watched && SAID.get(k as usize).is_some_and(|n| n.fetch_add(1, Relaxed) < 3) {
                crate::info!("render: between: a step of queue {queue:#x} came behind its frame's flip, whose pictures are {}: {}", if state.plan.is_some() { "to come" } else { "made" }, between::REPEATS[k as usize]);
            }
        }
    }
    let seen = if late && !without("late") {
        match &mut state.plan {
            Some(p) => &mut p.seen,
            None => return false,
        }
    } else {
        &mut state.seen
    };
    let (s, written, shadows, fog) = (seen, &mut state.written, &mut state.shadows, &mut state.fog);
    // The fog isn't lit anew for a picture: it takes over what the frame has (`between::FOG_SEEN`), where the last frame's could be.
    let had = *fog;
    let takes = |s: &mut Seen| *s.takes_fog.get_or_insert_with(|| had.is_some() && !without("fogwarp"));
    let target = |s: &mut Seen, base: u64, size: (u32, u32), depth: bool, shadow: bool| {
        let again = shadow || s.size.0 != 0 && between::of_the_picture(size, s.size) && (base == 0 || base != LAYER.load(Relaxed));
        // (What is in the air, slice by slice: only the fog's light asks for it.)
        let again = again && !(base != 0 && had.is_some_and(|f| f.media == base && (f.size[0], f.size[1]) == size) && takes(s));
        if watched {
            let was = s.said.0 != 0 && between::of_the_picture(size, s.said) && (base == 0 || base != LAYER.load(Relaxed));
            s.judged(Judged::Target { size, depth, again, other: again != was });
        }
        again
    };
    match op {
        Op::Dispatch { .. } | Op::DispatchIndirect { .. } => {
            let groups = if let Op::Dispatch { groups, .. } = op { groups[0] } else { 0 };
            let r = regs.compute();
            match p.what(r.address) {
                What::Once => {
                    if let Some(x) = p.thrown(&r).filter(|x| !s.thrown.contains(x)) {
                        s.thrown.push(x);
                    }
                    false
                }
                What::Particles => false,
                What::Copies => {
                    let (from, to) = (pointer(&r.user, 0), pointer(&r.user, 4));
                    let mut n = [0u32; 2];
                    let count = pointer(&r.user, 8);
                    let any = read(count, &mut n);
                    if any && n[0] as usize == between::THING && n[1] >= n[0] && to >= super::buffers::FROM {
                        s.things.insert(to, from);
                        s.keep(from, between::THING);
                    }
                    if any && to >= super::buffers::FROM {
                        s.brought.insert(to, n[0]);
                    }
                    if queue == agc::tape::GRAPHICS && any && n[0] as usize == between::DWORDS {
                        let moved = s.to != to;
                        (s.to, s.from) = (to, from);
                        s.keep(from, between::DWORDS);
                        s.keep_kind(Kind::Lights, from + between::LIGHTS_AT as u64);
                        // (Until 2026-12-23 the size of whichever came last: a lamp's shadow maps counted for the picture's and were all drawn again with every picture in between.)
                        if let Some(v) = s.floats(from, between::DWORDS) {
                            s.said = (v[0x2a0 / 4] as u32, v[0x2a4 / 4] as u32);
                            let own = between::camera(&v).is_some_and(|c| crate::jitter::looked_from(&c.back));
                            s.other = !own;
                            if own {
                                s.size = s.said;
                            }
                            if watched {
                                s.judged(Judged::View { own, moved });
                            }
                        }
                    }
                    // (Never into what the processor reads.)
                    any && between::copied_again(n[0] as usize) && to >= super::buffers::FROM && next().is_some_and(|a| matches!(p.what(a), What::Again(..) | What::Smaller(_)))
                }
                What::Skins => {
                    match skinned(&r.user, groups) {
                        Some(x) => s.skins.push(x),
                        None => drop(COUNTS[11].fetch_add(1, Relaxed)),
                    }
                    false
                }
                What::Cloth => {
                    for x in cloth(&r.user, &s.brought) {
                        s.cloths.insert(x.0);
                        s.skins.push(x);
                    }
                    false
                }
                What::Fur(which) => {
                    let mut u = [0u32; 6];
                    let mut t = [0u32; 0x160 / 4];
                    if read(pointer(&r.user, 0), &mut u) {
                        if let Some(x) = read(pointer(&u, 4), &mut t).then(|| between::fur(&t)).flatten() {
                            s.fur.push(x);
                        }
                        let view = pointer(&u, 0);
                        if view != s.to && view != 0 && !s.others.contains(&view) {
                            s.others.push(view);
                            s.keep(view, between::DWORDS);
                        }
                    }
                    if watched {
                        s.judged(Judged::Step { which, again: true });
                    }
                    true
                }
                // (Until 2026-12-23 told by the queue: the water's were in the first compute queue in every frame read till then. The engine gives its work to
                // whichever is free: in 1-2 the characters' soft shadows are in that one, and were missing in every picture between.)
                What::Smaller(which) => {
                    let l = written.images(&super::GameHost, &r);
                    let again = s.size.0 != 0 && !l.is_empty() && l.iter().all(|t| between::of_the_picture((t.width, t.height), s.size));
                    if watched {
                        s.judged(Judged::Step { which, again });
                    }
                    again
                }
                // (To see the most that taking them over from the frame could bring: the picture is wrong without them.)
                What::Again(which, _) if UNLIT.load(Relaxed) != 0 && ["soft", "light"].iter().enumerate().any(|(k, w)| UNLIT.load(Relaxed) >> k & 1 != 0 && between::lit_by(between::REPEATS[which as usize], w)) => false,
                What::Again(which, step) => {
                    let taken = between::lights_fog(which as usize) && takes(s);
                    if watched {
                        s.judged(Judged::Step { which, again: !taken });
                    }
                    let mut u = [0u32; 4];
                    if read(pointer(&r.user, 0), &mut u) {
                        let (view, table) = (pointer(&u, 0), pointer(&u, 2));
                        if view != s.to && view != 0 && !s.others.contains(&view) {
                            s.others.push(view);
                            s.keep(view, between::DWORDS);
                        }
                        if let Some(k) = step
                            && !s.tables.contains(&(k, table))
                        {
                            s.tables.push((k, table));
                            let known = &KNOWN[k as usize];
                            for at in known.hands_on.iter().flat_map(|h| [Some(h.0), h.1]).flatten() {
                                s.keep(table + at, 8);
                            }
                            if let Some((kind, at)) = known.holds.filter(|_| !taken) {
                                s.keep_kind(kind, table + at);
                            }
                            if known.name == SCATTER {
                                *fog = Fog::of(table);
                                s.fog = fog.filter(|_| taken);
                            }
                        }
                    }
                    !taken
                }
            }
        }
        Op::Draw { .. } | Op::DrawIndirect { .. } => {
            let c = |r: u32| regs.ctx[r as usize];
            let color = (c(cx::CB_COLOR0_BASE) as u64) << 8 | (c(cx::CB_COLOR0_BASE_EXT) as u64 & 0xFF) << 40;
            let (a, z) = (c(cx::CB_COLOR0_ATTRIB2), c(cx::DB_DEPTH_SIZE_XY));
            // (The pass that puts the picture and the interface's layer together says where that is.)
            if super::upscale::step(agc::draws::Stage::both(regs).1.address) == Some(resolve::Step::Output)
                && let Some(a) = resolve::layer(&read, regs)
            {
                LAYER.store(a, Relaxed);
            }
            if UNLIT.load(Relaxed) & 4 != 0 && color != 0 && c(cx::CB_COLOR0_BASE + 0xF) != 0 && c(cx::CB_COLOR0_BASE + 2 * 0xF) != 0 && c(cx::CB_TARGET_MASK) & 0xFF0 != 0 {
                return false;
            }
            // (What goes to the display is of the picture, whatever its shape.)
            if color != 0 && s.size.0 != 0 && crate::hle::libs::videoout::is_display_buffer(color) {
                true
            } else if color != 0 {
                target(s, color, ((a >> 14 & 0x3FFF) + 1, (a & 0x3FFF) + 1), false, false)
            } else {
                // The shadows of what moves are drawn anew in every frame, into maps of their own: what stands has others, drawn once (AGC.md section 24). They come again too, with the
                // figures where they are in the picture. (Until 2026-12-24 a figure's shadow stood still in every picture between while the figure went on.) A map that wasn't cleared this
                // frame would hold both; one is known by its first frame.
                let base = (c(cx::DB_Z_WRITE_BASE) as u64) << 8 | (c(cx::DB_Z_WRITE_BASE_HI) as u64 & 0xFF) << 40;
                if s.other && base != 0 {
                    if shadows.len() > 256 {
                        shadows.clear();
                    }
                    shadows.insert(base);
                }
                let shadow = s.other && s.cleared.contains(&base);
                target(s, 0, ((z & 0x3FFF) + 1, (z >> 16 & 0x3FFF) + 1), true, shadow)
            }
        }
        Op::Private { op: op @ (agc::tape::CLEAR_COLOR | agc::tape::CLEAR_DEPTH), .. } => {
            let base = w[0] as u64 | (w[1] as u64) << 32;
            let shadow = op == agc::tape::CLEAR_DEPTH && shadows.contains(&base) && !without("shadows");
            if shadow && !s.cleared.contains(&base) {
                s.cleared.push(base);
            }
            target(s, base, (w[2], w[3]), false, shadow)
        }
        _ => false,
    }
}

/// `agc::build::Host::watches`: the programs that draw particles.
pub fn watches(program: u64) -> bool {
    programs().is_some_and(|p| p.what(program) == What::Particles)
}

/// `agc::build::Host::watched`: such a draw's pass.
pub fn watched(regs: &Regs) {
    let v = agc::draws::Stage::both(regs).0;
    let mut u = [0u32; 2];
    if !read(pointer(&v.user, 0), &mut u) {
        return;
    }
    let t = pointer(&u, 0);
    let mut g = STATE.lock();
    let s = &mut g.get_or_insert_default().seen;
    if !s.passes.contains(&t) {
        s.passes.push(t);
        s.keep_kind(Kind::Rows(4), t);
        s.keep(t + between::PARTICLE_RECORDS.0, 4);
    }
}

/// `agc::build::Host::mark`.
pub fn mark(queue: u32) -> u64 {
    if queue != agc::tape::GRAPHICS {
        return 0;
    }
    let mut g = STATE.lock();
    let s = &mut g.get_or_insert_default().seen;
    if s.from != 0 && s.marks.last() != Some(&s.from) && !s.marks.contains(&s.from) {
        s.marks.push(s.from);
    }
    s.from
}

/// Where the engine has the end of a frame written, two places in turn (its backend, eboot+0x2f65f58, +0x8e8 and +0x8f0); 0: not known yet.
static ENDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether this label tells the engine that a frame is over: it uses the frame's memory again from then on (0x904090 at the beginning of its render job), so
/// it hears it only once the pictures after that frame are drawn. `DS_RENDER_HOLDEND=0`: at once, to compare.
pub fn ends_frame(addr: u64) -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    addr != 0 && ENDS.iter().any(|e| e.load(Relaxed) == addr) && !*OFF.get_or_init(|| std::env::var("DS_RENDER_HOLDEND").is_ok_and(|v| v.trim() == "0"))
}

/// The engine's frame that was just flipped is number `number` in the window, from display buffer `index`.
pub fn flipped(index: i32, number: u64) {
    // (The backend's own two pointers, made once; looked up while they aren't there.)
    if ENDS[1].load(Relaxed) == 0 {
        let mut w = [0u32; 2];
        let at = |w: [u32; 2]| w[0] as u64 | (w[1] as u64) << 32;
        if read(crate::own::base() + 0x2f65f58, &mut w) && at(w) != 0 {
            let backend = at(w);
            for (k, e) in ENDS.iter().enumerate() {
                if read(backend + 0x8e8 + 8 * k as u64, &mut w) {
                    e.store(at(w), Relaxed);
                }
            }
            crate::info!("render: between: the engine's frames end at {:#x} and {:#x}", ENDS[0].load(Relaxed), ENDS[1].load(Relaxed));
        }
    }
    let mut g = STATE.lock();
    let s = g.get_or_insert_default();
    (s.index, s.number) = (index, number);
}

/// `agc::build::Host::pictures`.
pub fn pictures(tag: u64) -> usize {
    let mut g = STATE.lock();
    let s = g.get_or_insert_default();
    let seen = std::mem::take(&mut s.seen);
    (s.seen.to, s.seen.from, s.seen.size, s.seen.said, s.seen.other) = (seen.to, seen.from, seen.size, seen.said, seen.other);
    let noted = NOTED.fetch_add(1, Relaxed);
    for (&to, from) in &seen.things {
        if let Some(w) = seen.words.get(from).and_then(|w| w.first_chunk()) {
            s.records.insert(to, *w);
        }
    }
    s.sets.put(&seen.skins);
    s.sets.bring(seen.brought.iter().map(|(at, n)| (*at, *n)));
    s.wait = false;
    let n = how_many(s.room.frame());
    s.idle = if n == 0 { s.idle + 1 } else { 0 };
    if s.idle >= REST_AFTER {
        RESTS.store(true, Relaxed);
        COUNTS[31].fetch_add(1, Relaxed);
    }
    s.warm = (s.warm + 1).min(WARM);
    let n = if s.warm < WARM { 0 } else { n };
    // (Where none can come, as in films and flat menus, the engine's frames have all the moments for themselves: a third of 60 frames a second would be all there is to see.)
    let missed = s.missed;
    s.missed = (missed + 1).min(MISSED);
    SHARE.store(if missed < MISSED { 1 + n as u32 } else { 1 }, Relaxed);
    if n == 0 {
        SOON.store(0, Relaxed);
    }
    COUNTS[10].fetch_add(1, Relaxed);
    let give_up = |k: usize| {
        COUNTS[k].fetch_add(1, Relaxed);
        0
    };
    s.marked(tag, &seen.drawn.iter().map(|d| d.mark).collect::<Vec<_>>());
    if n == 0 || s.number == 0 {
        return 0;
    }
    let (Some(view), Some((cam, time))) = (tag.checked_sub(1), crate::jitter::marked(tag).and_then(|j| Some((j.cam?, j.time)))) else { return give_up(3) };
    if seen.to == 0 || seen.marks.is_empty() {
        return give_up(4);
    }
    COUNTS[0].fetch_add(n as u64, Relaxed);
    write_down(view, &cam, time, &seen.drawn);
    let each = TIMES.lock().as_ref().map_or(Duration::ZERO, |t| t.each);
    // (Counted from the moment this frame is shown: at a limit that is after it is done. Until 2026-12-25 from now, which with frames begun just in time was too early to know the next camera.)
    let (soon, line) = (patient(each, n, s.room.work.1), crate::hle::libs::videoout::line().min(Duration::from_millis(60)));
    SOON.store(soon.as_micros() as u64, Relaxed);
    PATIENCE.store((soon + line).as_micros() as u64, Relaxed);
    s.missed = 0;
    s.plan = Some(Plan { noted, seen, view, cam, time, n, index: s.index, of: s.number });
    n
}
/// So many frames in a row nothing could be put behind until their pace is one without.
const MISSED: u32 = 4;

/// A camera as the interface needs it, which sees so much wider than the frame's own `cam`. The interface's layer is 16:9 whatever the picture is.
fn eye(back: &Rows, cam: &crate::jitter::Cam, wider: f32) -> between::marks::Eye {
    let shape = cam.proj[1][1].abs() / cam.proj[0][0].abs().max(1e-3) / (16.0 / 9.0);
    between::marks::Eye { back: *back, scale: [cam.proj[0][0].abs() * shape / wider, cam.proj[1][1].abs() / wider] }
}

/// Each picture has a shift of its own (`make`). (Off by the control command `ownshift 0`: as until 0.3.2, to compare within one run.)
pub static OWN_SHIFT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// How much further than in the game's last step (`last` seconds) what moves by itself gets in the next one. The camera goes to where the next frame has it, whose step
/// may be a longer or a shorter one: by the last step alone, figures ran ahead of the picture or stayed behind it, and stood double (found 2026-12-23).
fn pace(last: f32, next: f32) -> f32 {
    if last > 0.0 { (next / last).clamp(0.0, 3.0) } else { 1.0 }
}

fn rows(c: &crate::jitter::Cam) -> Rows {
    std::array::from_fn(|r| [c.right[r], c.up[r], c.fwd[r], c.pos[r]])
}

/// The camera `c` standing as `at` says, and seeing `wider` as far to every side.
fn standing(c: &crate::jitter::Cam, at: &Rows, wider: f32) -> crate::jitter::Cam {
    let column = |k: usize| std::array::from_fn(|r| at[r][k]);
    let mut n = crate::jitter::Cam { right: column(0), up: column(1), fwd: column(2), pos: column(3), fov_y: 2.0 * ((c.fov_y / 2.0).tan() * wider).atan(), ..*c };
    (n.proj[0][0], n.proj[1][1]) = (c.proj[0][0] / wider, c.proj[1][1] / wider);
    n
}

/// `agc::build::Host::early`: the engine hands over a frame's first lists right after its camera is worked out: in the graphics queue the copies of all that moves (`between::THING`, the
/// figures' bones, cloths), in a compute queue the skinning. What they write over that this frame's pictures may be drawn from is kept before that (`Kept`); without room for it they wait.
/// `DS_RENDER_BETWEEN_AHEAD=0`: they wait always, and what moves goes on by its last step (diagnosis; `ahead` of `without`).
pub fn early(queue: u32, runs: &[agc::build::Run]) -> bool {
    let Some(p) = programs().filter(|_| !runs.is_empty() && ahead()) else { return false };
    let graphics = queue == agc::tape::GRAPHICS;
    // (Where a copy goes, and how many numbers it has.)
    let copy = |r: &agc::build::Run| {
        let mut n = [0u32; 2];
        (p.what(r.program) == What::Copies && read(pointer(&r.user, 8), &mut n)).then(|| (pointer(&r.user, 4), n[0]))
    };
    let first = if graphics {
        // (The list behind it begins with the view's block.)
        p.what(runs[0].program) == What::Copies && runs.iter().take(8).filter(|r| p.what(r.program) == What::Copies).all(|r| copy(r).is_some_and(|c| c.1 as usize != between::DWORDS && c.1 < 1 << 18))
    } else {
        runs.iter().all(|r| p.what(r.program) == What::Skins)
    };
    if !first {
        return false;
    }
    let mut g = STATE.lock();
    let s = g.get_or_insert_default();
    let Some(view) = s.plan.as_ref().map(|p| p.view) else { return true };
    // (The skinning takes the bones the other list brings.)
    if s.wait {
        return false;
    }
    let brought: HashMap<u64, u32> = if graphics { runs.iter().filter_map(copy).filter(|c| c.0 >= super::buffers::FROM).collect() } else { HashMap::new() };
    let meshes: Vec<(u64, u64, u32)> = if graphics {
        runs.iter().filter(|r| p.what(r.program) == What::Cloth).flat_map(|r| cloth(&r.user, &brought)).collect()
    } else {
        runs.iter().filter_map(|r| skinned(&r.user, r.groups)).collect()
    };
    let (corners, mut stretches) = s.sets.over(&meshes);
    let own: std::collections::HashSet<u64> = meshes.iter().map(|y| y.0).collect();
    stretches.extend(brought.iter().filter(|&(at, n)| !own.contains(at) && !s.sets.known(*at, *n)).map(|(at, n)| (*at, 4 * *n as u64)));
    let (n, bytes) = (stretches.len() as u64, stretches.iter().map(|x| x.1).sum::<u64>());
    s.wait = !s.kept.come(view, !graphics as usize, corners, stretches);
    COUNTS[if s.wait { 22 } else { 25 }].fetch_add(if s.wait { 1 } else { n }, Relaxed);
    if n > 0 && super::watching::on() {
        static SAID: AtomicU32 = AtomicU32::new(0);
        if SAID.fetch_add(1, Relaxed) < 100 {
            crate::info!("render: between: after view {view} the next frame's {} give {n} stretches of memory ({} KB) to something new{}", if graphics { "copies" } else { "figures" }, bytes >> 10, if s.wait { ": too much to keep, they wait" } else { "" });
        }
    }
    !s.wait
}

/// `agc::build::Host::second`: whether this frame skinned figures.
pub fn figures() -> bool {
    STATE.lock().as_ref().and_then(|s| s.plan.as_ref()).is_some_and(|p| p.seen.figures())
}

/// `agc::build::Host::before`.
pub fn before(queue: u32, on: gpulayer::Queue) -> Option<agc::build::Behind> {
    let mut g = STATE.lock();
    let s = g.as_mut()?;
    let view = s.plan.as_ref()?.view;
    s.kept.keep(on, &mut s.poses, (queue != agc::tape::GRAPHICS) as usize, view)
}

/// What the next frame's first lists write over that this frame's pictures may still be drawn from, kept right before those lists: they go to the card before the pictures (`early`). Corners of
/// meshes that are written into the same place again (`Poses` has them); and memory that changes hands: it held something else, or nothing yet, when this frame was drawn. That lies there again
/// as this frame had it while its pictures are drawn. (Until 2026-12-24 only meshes that lay in other meshes were looked for. A figure is drawn one frame before it is skinned for the first
/// time, from whatever lies there, and shows as nothing; in the pictures between its proper corners were there already, at a place it had never stood in: a dark body before the lens over two
/// thirds of the picture, in 3-1's scene 040000.)
#[derive(Default)]
struct Kept {
    /// For the pictures after this view; so much of the room is taken.
    view: u64,
    used: u64,
    /// The graphics queue's list, and the compute queue's.
    lists: [Before; 2],
    /// Room for this frame's, and for the next one's meanwhile.
    aside: Option<Buffer>,
}

/// What one of the lists writes over.
#[derive(Default)]
struct Before {
    corners: Vec<(u64, u32)>,
    /// By the buffer they lie in: where in it, where they are kept, how many bytes.
    stretches: Vec<(agc::space::Place, Vec<(u64, u64, u64)>)>,
    done: bool,
}

/// Room for as much memory that changes hands: a few figures at once.
const HANDS: u64 = 12 << 20;

impl Kept {
    /// What the list of a queue (0: graphics) will write over after `view`: meshes' corners, stretches (from where, how many bytes). False: there is no room for them.
    fn come(&mut self, view: u64, queue: usize, corners: Vec<(u64, u32)>, stretches: Vec<(u64, u64)>) -> bool {
        if self.view != view {
            (self.view, self.used, self.lists) = (view, 0, Default::default());
        }
        let mut l = Before { corners, ..Before::default() };
        for (mut at, mut bytes) in stretches {
            // (What isn't the card's own the processor writes, in its own time.)
            while let Some(p) = lies(at).filter(|p| bytes > 0 && p.import.host == 0) {
                let n = bytes.min(p.guest + p.size - at);
                if self.used + n > HANDS {
                    return false;
                }
                let part = (p.offset + (at - p.guest), self.used, n);
                match l.stretches.iter_mut().find(|x| Arc::ptr_eq(&x.0.import, &p.import)) {
                    Some(x) => x.1.push(part),
                    None => l.stretches.push((p, vec![part])),
                }
                self.used += n.next_multiple_of(16);
                (at, bytes) = (at + n, bytes - n);
            }
        }
        self.lists[queue] = l;
        true
    }

    /// Right before that list.
    fn keep(&mut self, on: gpulayer::Queue, poses: &mut Poses, queue: usize, view: u64) -> Option<agc::build::Behind> {
        let l = &mut self.lists[queue];
        if self.view != view || l.corners.is_empty() && l.stretches.is_empty() {
            return None;
        }
        let gpu = super::gpu()?;
        if self.aside.is_none() && !l.stretches.is_empty() {
            self.aside = Some(gpu.buffer(2 * HANDS).ok()?);
        }
        poses.begin();
        let mut c = gpu.commands_on(on).ok()?;
        c.label("what the next frame writes over");
        c.buffers(Access::All, Access::CopyFrom);
        c.buffers(Access::All, Access::CopyTo);
        c.barriers();
        for &mesh in &l.corners {
            let bytes = 12 * mesh.1 as u64;
            let (Some((from, offset)), Some((to, kept))) = (card(mesh.0, bytes), poses.place(gpu, mesh, view)) else { continue };
            // (Kept already, and written over since.)
            let Some(b) = poses.buffer.as_ref().filter(|_| !kept) else { continue };
            c.copy_buffer(from.import.buffer(), offset, b, to - b.address, bytes);
            poses.of.entry(mesh).and_modify(|x| x.1 = view);
        }
        if let Some(aside) = &self.aside {
            l.stretches.iter().for_each(|(p, l)| c.copy_buffer_parts(p.import.buffer(), aside, l));
        }
        c.buffers(Access::CopyFrom, Access::All);
        c.buffers(Access::CopyTo, Access::All);
        c.barriers();
        c.label_end();
        l.done = true;
        Some(agc::build::Behind { work: c.finish(), held: Vec::new(), comes: agc::build::Comes::Never })
    }

    /// Memory that changes hands is as this frame had it again, for its pictures; `back`: as the next one wrote it. (Ends behind a barrier.)
    fn swap(&self, c: &mut Commands, view: u64, back: bool) {
        let l = || self.lists.iter().filter(|l| self.view == view && l.done).flat_map(|l| &l.stretches);
        let Some(aside) = self.aside.as_ref().filter(|_| l().next().is_some() && !without("hands")) else { return };
        c.buffers(Access::All, Access::CopyFrom);
        c.buffers(Access::All, Access::CopyTo);
        c.barriers();
        if !back {
            l().for_each(|(p, l)| c.copy_buffer_parts(p.import.buffer(), aside, &l.iter().map(|x| (x.0, HANDS + x.1, x.2)).collect::<Vec<_>>()));
            c.buffers(Access::CopyFrom, Access::CopyTo);
            c.barriers();
        }
        let from = if back { HANDS } else { 0 };
        l().for_each(|(p, l)| c.copy_buffer_parts(aside, p.import.buffer(), &l.iter().map(|x| (from + x.1, x.0, x.2)).collect::<Vec<_>>()));
        c.buffers(Access::CopyTo, Access::All);
        c.barriers();
    }
}

/// No picture goes further than this on a guess, in degrees.
const GUESSED: f32 = 3.0;

fn ahead() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    !*OFF.get_or_init(|| std::env::var("DS_RENDER_BETWEEN_AHEAD").is_ok_and(|v| v.trim() == "0")) && !without("ahead")
}

/// `agc::build::Host::made`.
pub fn made(waited: Duration, next_there: [bool; 2]) -> Option<Vec<Picture>> {
    let mut g = STATE.lock();
    let s = g.get_or_insert_default();
    let Some(p) = &s.plan else { return Some(Vec::new()) };
    let next = crate::jitter::view(p.view + 1);
    if next.is_none() && waited < patience() {
        return None;
    }
    let p = s.plan.take().unwrap();
    let a = rows(&p.cam);
    let before = s.last.replace((p.view, a)).filter(|l| l.0 + 1 == p.view).map(|l| l.1);
    let came = before.map(|l| between::apart(&l, &a));
    // (This step and the next one, by their ways too: a camera that flies from the first picture of a shot on goes on.)
    let here = before.map(|l| between::way(&l, &a));
    let goes_on = |step, last: Option<_>| last.is_some_and(|l| between::goes_on(step, l));
    let by_hand = |view, step: Option<_>| step.is_some_and(|d| between::swung(d, crate::jitter::by_hand(view)));
    let cut = came.is_none_or(|d| between::cut(d, s.came)) && !here.is_some_and(|w| goes_on(w, s.way)) && !by_hand(p.view, came);
    let b = match &next {
        Some((c, _)) => rows(c),
        None => between::guessed(before.as_ref(), &a, cut),
    };
    let ((far, turned), on) = (between::apart(&a, &b), between::way(&a, &b));
    s.came = came.filter(|_| !cut);
    (s.way, s.camera) = (here, on.0);
    // (How much more the next one sees to every side.)
    let wider = next.as_ref().map_or(1.0, |(c, _)| (c.fov_y / 2.0).tan() / (p.cam.fov_y / 2.0).tan());
    // (And how long the game's step to it is, against the last one.)
    let step = next.as_ref().map_or(p.time.1, |(_, t)| t.1);
    let pace = pace(p.time.1, step);
    if between::cut((far, turned), s.came) && !goes_on(on, here) && !by_hand(p.view + 1, Some((far, turned))) || !(0.8..1.25).contains(&wider) {
        COUNTS[5].fetch_add(1, Relaxed);
        return Some(Vec::new());
    }
    // (The next frame is late and the view turns fast: a hand that stops or turns back meanwhile leaves the picture far off, and the next frame jumps back. Until 2026-12-27 it was taken on all the same,
    // 14 degrees too far for one picture as the size of the picture was changed: a camera that shakes.)
    if next.is_none() && turned > GUESSED {
        COUNTS[32].fetch_add(1, Relaxed);
        return Some(Vec::new());
    }
    COUNTS[if next.is_some() { 1 } else { 2 }].fetch_add(1, Relaxed);
    let t = Instant::now();
    let (known, view) = (next.is_some(), p.view);
    if super::watching::on() {
        p.seen.check(view);
    }
    let [things, figures] = next_there.map(|x| x && known);
    COUNTS[18].fetch_add(things as u64, Relaxed);
    COUNTS[26].fetch_add((things && !figures && p.seen.figures()) as u64, Relaxed);
    COUNTS[19].fetch_add(if waited == Duration::MAX { 0 } else { waited.as_micros() as u64 }, Relaxed);
    let l = s.make(&p, &a, &b, wider, cut, step, if things { None } else { Some(pace) }, figures).unwrap_or_else(|e| {
        static SAID: AtomicU32 = AtomicU32::new(0);
        if SAID.fetch_add(1, Relaxed) < 8 {
            crate::warn!("render: between: no pictures: {e}");
        }
        COUNTS[6].fetch_add(1, Relaxed);
        Vec::new()
    });
    COUNTS[7].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
    {
        let mut g = WRITES.lock();
        let w = std::mem::take(&mut g.0);
        if let Some(x) = l.last() {
            g.1.push_back((x.ticket & !TICKET, w));
        }
        // (Pictures that never come are forgotten.)
        while g.1.len() > 16 {
            g.1.pop_front();
        }
    }
    let blocks = if super::watching::on() { cameras(&p, &a) } else { String::new() };
    let mut m = MADE.lock();
    for (k, x) in l.iter().enumerate() {
        let how = format!(
            "between, {} of {} after view {view}, the next camera {}, the engine at view {}, waited for {:.1} ms, made in {:.1}, poses {}, {far:.3} m and {turned:.2} degrees on{}, the game's step {:.1} ms, the last {:.1}, {} blocks of the view{}, {} tables",
            k + 1, l.len(), if known { "known" } else { "not known" }, crate::jitter::mark().saturating_sub(1), waited.as_secs_f64() * 1e3, t.elapsed().as_secs_f64() * 1e3, if figures { "known" } else if things { "of things known, of figures guessed" } else { "guessed" }, if cut { ", behind a cut" } else { "" }, step * 1e3, p.time.1 * 1e3, x.views.len(), blocks, p.seen.tables.len()
        );
        m.push_back((x.ticket & !TICKET, how));
        if m.len() > 128 {
            m.pop_front();
        }
    }
    drop(m);
    Some(l)
}

/// (While the watch is on.) What cameras a frame's own blocks of the view hold, in words: how many the one it was to be drawn with, how far off others are; how many of the picture's
/// size hold none.
fn cameras(p: &Plan, a: &Rows) -> String {
    let (mut own, mut none, mut others) = (0, 0, Vec::new());
    for m in p.seen.marks.iter().chain(&p.seen.others) {
        let Some(v) = p.seen.floats(*m, between::DWORDS) else { continue };
        match between::camera(&v) {
            Some(c) => {
                let d = between::apart(&c.back, a);
                if d.0 < 0.01 && d.1 < 0.05 { own += 1 } else { others.push(format!("{:.3} m and {:.2} degrees off", d.0, d.1)) }
            }
            None => none += (v[0x2a0 / 4] as u32 == p.seen.size.0) as usize,
        }
    }
    // (What came up, in order: targets, `d` depth alone, and steps, `+` again, `-` not, `!` the rule before 2026-12-23's evening would have said the opposite; `V` the way of the
    // frame's own view to the card, `v` another's.)
    let sign = |again: bool| if again { "+" } else { "-" };
    let t: Vec<String> = p.seen.judged.iter().map(|&(j, n)| {
        let x = match j {
            Judged::Target { size: (w, h), depth, again, other } => format!("{}{w}x{h}{}{}", if depth { "d" } else { "" }, sign(again), if other { "!" } else { "" }),
            Judged::Step { which, again } => format!("{}{}", between::REPEATS[which as usize].split('/').next().unwrap_or(""), sign(again)),
            Judged::View { own, moved } => format!("{}{}", if own { "V" } else { "v" }, if moved { "@" } else { "" }),
        };
        if n > 1 { format!("{n}*{x}") } else { x }
    }).collect();
    format!(" ({own} the frame's, {} others{}; {})", others.len(), if none > 0 { format!(", {none} without a camera") } else { String::new() }, t.join(" "))
}

/// `agc::build::Host::put_together`.
pub fn put_together(ticket: u64, pieces: usize, views: usize, strange: usize) {
    if ticket & TICKET != 0 && super::watching::on() {
        if let Some(m) = MADE.lock().iter_mut().rev().find(|m| m.0 == ticket & !TICKET) {
            m.1 += &format!(", of {pieces} pieces, the view put {views} times{}", if strange > 0 { format!(", {strange} pieces of another view") } else { String::new() });
        }
    }
}

/// How the last pictures were made, by their numbers (`watching`: what a fault in one goes with).
static MADE: Mutex<std::collections::VecDeque<(u64, String)>> = Mutex::new(std::collections::VecDeque::new());

/// So was picture `number` made.
pub fn tell(number: u64, how: String) {
    let mut m = MADE.lock();
    m.push_back((number, how));
    if m.len() > 128 {
        m.pop_front();
    }
}

/// How picture `number` was made; None: not one between two frames, or long ago.
pub fn told(number: u64) -> Option<String> {
    MADE.lock().iter().rev().find(|m| m.0 == number).map(|m| m.1.clone())
}

/// `DS_RENDER_BETWEEN_WITHOUT=<what>+<what>` (diagnosis; `betweenwithout` on the control channel): left as the frame has it in the pictures between, to find
/// which of them a fault comes from: `lights`, `fog`, `probes`, `rows`, `blur`, `others`, `things`, `skins` (`cloth`, `fur` of them), `particles`, `thrown`, `cards`, `carried`, `shadows`, `interface`; `hands`: memory that changes hands is as the next
/// frame has it; `ahead`: that one's first lists wait; `late`: a step that comes behind its frame's flip counts to the next one; `still`: what the engine wrote there meanwhile is written over.
fn without(what: &str) -> bool {
    let l = LEFT_OUT.lock();
    let all = l.as_deref().map_or_else(|| std::env::var("DS_RENDER_BETWEEN_WITHOUT").unwrap_or_default(), str::to_string);
    all.split('+').any(|w| w.trim() == what)
}
static LEFT_OUT: Mutex<Option<String>> = Mutex::new(None);

pub fn leave_out(l: &str) {
    *LEFT_OUT.lock() = Some(l.to_string());
    UNLIT.store(["soft", "light", "shapes"].iter().enumerate().fold(0, |m, (k, w)| m | (l.split('+').any(|x| x.trim() == *w) as u32) << k), Relaxed);
}
/// Of `between::lit_by`'s two sorts of steps those left out now (bits 0 and 1), and the scene's surfaces (bit 2: draws into several targets at once).
static UNLIT: AtomicU32 = AtomicU32::new(0);

// --- Making them -------------------------------------------------------------------------------------------------------------

/// How what moves by itself gets to its place in a picture between.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Goes {
    /// It is known where the next frame has it: a part of the way there.
    There,
    /// On as it went from the frame before to this one: so many times that step until the next frame.
    On(f32),
    /// The next frame's lie where this one's did: back from there to where this one had it (`Poses`), if that was kept.
    Again(bool),
    /// The same, for a mesh that comes into the next frame's sight: that says nothing of where it goes, so it stands where this one had it.
    Back,
    /// It stays where the frame has it.
    Not,
}

/// Where meshes were that are written into the same set of corners again: the next frame's lie over them before this one's pictures are made, so where this one has them is kept before
/// that (`before`). By a mesh's corners and how many: where in the buffer, for the pictures after which view.
#[derive(Default)]
struct Poses {
    buffer: Option<Buffer>,
    used: u64,
    of: HashMap<(u64, u32), (u64, u64)>,
}
/// Room for 1.4 million corners.
const POSES: u64 = 16 << 20;

impl Poses {
    /// The place of a mesh's, and whether what it keeps is for the pictures after `view`. None: there is no room, and from the next time on all begin anew.
    fn place(&mut self, gpu: &'static gpulayer::Gpu, mesh: (u64, u32), view: u64) -> Option<(u64, bool)> {
        if self.buffer.is_none() {
            self.buffer = gpu.buffer(POSES).ok();
        }
        let base = self.buffer.as_ref()?.address;
        if let Some(&(at, of)) = self.of.get(&mesh) {
            return Some((base + at, of == view));
        }
        let bytes = (12 * mesh.1 as u64).next_multiple_of(16);
        if self.used + bytes > POSES {
            self.used = u64::MAX / 2;
            return None;
        }
        self.of.insert(mesh, (self.used, 0));
        self.used += bytes;
        Some((base + self.used - bytes, false))
    }

    /// Before a frame's pictures are made.
    fn begin(&mut self) {
        if self.used > POSES {
            (self.used, self.of) = (0, HashMap::new());
        }
    }
}

/// The corners of a figure or a cloth: where they are; where the next frame has them, or the one before had them; where both are kept meanwhile (the card's addresses); how many numbers.
struct Skin {
    now: u64,
    other: u64,
    aside: u64,
    count: u32,
    goes: Goes,
    /// (For what is said of them: where they lie in the game's memory, whether it is a cloth.)
    guest: (u64, u64),
    cloth: bool,
    /// The mesh's step (`between::LEAP`), by its number and its address (0: none); whether it says the last one.
    step: (u32, u64),
    known: bool,
}
/// Meshes whose steps are kept.
const LEAPS: usize = 4096;
/// How many are measured (`State::spans`), and what was, by the pictures' numbers.
const SPANS: usize = 512;
type Measured = (u64, Buffer, Vec<((u64, u64), u32, Goes, bool, Option<u32>)>);
static MEASURED: Mutex<Vec<Measured>> = Mutex::new(Vec::new());

/// The picture's work is done: a figure's part that reaches much further than in the pictures before, or than where it goes, is said.
fn measured(number: u64) {
    let Some((_, b, of)) = ({
        let mut g = MEASURED.lock();
        g.iter().position(|m| m.0 == number).map(|k| g.remove(k))
    }) else { return };
    // SAFETY: mapped, as large; the card wrote it before.
    let (v, steps) = unsafe { (std::slice::from_raw_parts(b.ptr() as *const [u32; 13], of.len()), std::slice::from_raw_parts(b.ptr().add(52 * SPANS) as *const [u32; 4], LEAPS)) };
    let back = |u: u32| f32::from_bits(if u & 0x8000_0000 != 0 { u & 0x7FFF_FFFF } else { !u });
    static SAID: AtomicU32 = AtomicU32::new(0);
    static LAST: Mutex<Option<HashMap<(u64, u32), f32>>> = Mutex::new(None);
    let mut last = LAST.lock();
    let last = last.get_or_insert_default();
    for (s, (at, n, goes, cloth, step)) in v.iter().zip(&of) {
        if let Some([x, y, z, 1]) = step.map(|k| steps[k as usize]) {
            static LEAPT: AtomicU32 = AtomicU32::new(0);
            if LEAPT.fetch_add(1, Relaxed) < 100 {
                crate::info!("render: between: picture {number}: {} of {n} corners at {:#x} was put {:.2?} m away: it stands until the next frame", if *cloth { "a cloth" } else { "a figure's part" }, at.0, [x, y, z].map(f32::from_bits));
            }
        }
        let span = |o: usize| -> [f32; 3] { std::array::from_fn(|k| back(s[6 + o + k]) - back(s[o + k])) };
        let most = |x: [f32; 3]| x.iter().fold(0f32, |m, v| m.max(*v));
        // (A set that was never written holds anything.)
        let (a, b) = (most(span(0)), if matches!(goes, Goes::Not | Goes::Again(false)) { 0.0 } else { most(span(3)) });
        // (Nothing yet in one of the two: it comes into sight, or stood still.)
        let was = if a > 0.0 { last.insert((at.0.min(at.1), *n), a) } else { None };
        let grown = |x: f32, y: f32| y > 0.0 && x > 1.4 * y + 0.2;
        if (!(a + b).is_finite() || grown(a, b) || grown(b, a) || was.is_some_and(|w| grown(a, w))) && SAID.fetch_add(1, Relaxed) < 200 {
            let from = |o: usize| -> [f32; 3] { std::array::from_fn(|k| back(s[o + k])) };
            crate::info!("render: between: picture {number}: {} of {n} corners at {:#x} reaches {:.2?} m from {:.2?} ({:.2?} before), at {:#x} {:.2?} from {:.2?}; {goes:?}, {} numbers stayed", if *cloth { "a cloth" } else { "a figure's part" }, at.0, span(0), from(0), was, at.1, span(3), from(3), s[12]);
        }
    }
}

/// A thing that moves: its record on the card and what is in it now; where this frame has it, and the next one or the one before (three rows each).
struct Thing {
    at: agc::space::Place,
    offset: u64,
    old: Vec<f32>,
    now: Rows,
    other: Rows,
    goes: Goes,
    /// (On its way to the next frame's place.) The way it went in the step before this frame.
    last: [f32; 3],
    /// The rest of the record, where the next frame has another thing's there. Else nothing.
    rest: Vec<f32>,
}

fn place(v: &[f32]) -> Rows {
    std::array::from_fn(|r| std::array::from_fn(|c| v[4 * r + c]))
}

impl Thing {
    /// The record's two places for a picture a part `f` of the way to the next frame: there, and where this frame has it.
    fn on(&self, f: f32) -> Vec<f32> {
        let there = match self.goes {
            Goes::There => between::midway(&self.now, &self.other, self.last, f),
            Goes::On(pace) => between::onward(&self.now, &self.other, f * pace),
            Goes::Again(_) | Goes::Back | Goes::Not => None,
        };
        let mut v = there.as_ref().unwrap_or(&self.now).as_flattened().to_vec();
        v.extend_from_slice(self.now.as_flattened());
        v.extend_from_slice(&self.rest);
        v
    }
}

/// A stretch of the game's memory the card has its own copy of, with what is in it now.
struct Stretch {
    guest: u64,
    at: agc::space::Place,
    offset: u64,
    old: Vec<f32>,
}

/// What the pictures that are being made write to at the card's own address, which stays where it is until the card is done with them (`agc::space::Writes`): now, and by the number of the last of a
/// frame's pictures.
static WRITES: Mutex<(Vec<agc::space::Writes>, VecDeque<(u64, Vec<agc::space::Writes>)>)> = Mutex::new((Vec::new(), VecDeque::new()));

/// Where game address `a` lies on the card, to write there.
fn lies(a: u64) -> Option<agc::space::Place> {
    let (p, w) = super::space()?.to_write(a)?;
    if p.import.host == 0 {
        let mut g = WRITES.lock();
        if !g.0.iter().any(|x| x.of(&p.import)) {
            g.0.push(w);
        }
    }
    Some(p)
}

/// Memory of the card's own at [a, a + n): its place there, to write to.
fn card(a: u64, n: u64) -> Option<(agc::space::Place, u64)> {
    let p = lies(a)?;
    (p.import.host == 0 && a + n <= p.guest + p.size).then(|| {
        let o = p.offset + (a - p.guest);
        (p, o)
    })
}

/// The stretch at `a` that holds `old`.
fn stretch(a: u64, old: Vec<f32>) -> Option<Stretch> {
    let (at, offset) = card(a, 4 * old.len() as u64)?;
    Some(Stretch { guest: a, at, offset, old })
}

/// Whether `old` stands at `a` still, as far as the processor can tell.
fn stands(a: u64, old: &[f32]) -> bool {
    let mut now = vec![0u32; old.len()];
    !read(a, &mut now) || now.iter().zip(old).all(|(n, o)| *n == o.to_bits())
}

/// What stands in a table and is made anew for a picture.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    View,
    Lights,
    Fog,
    Probes,
    /// So many rows from the world through the view.
    Rows(u8),
    /// How long the blur of what moved is for how far it went since the picture before: as long as in the engine's own frames.
    Blur,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::View => "view",
            Kind::Lights => "lights",
            Kind::Fog => "fog",
            Kind::Probes => "probes",
            Kind::Rows(_) => "rows",
            Kind::Blur => "blur",
        }
    }

    /// The numbers of one record, and whether a buffer's descriptor names many of them (else they stand in the table itself).
    fn size(self) -> (usize, bool) {
        match self {
            Kind::View => (between::DWORDS, false),
            Kind::Lights => (between::LIGHT, true),
            Kind::Fog => (between::FOG_RECORD, true),
            Kind::Probes => (between::PROBE, true),
            Kind::Rows(n) => (4 * n as usize, false),
            Kind::Blur => (2, false),
        }
    }

    /// Whether these numbers stand in the terms of the camera `from`, so that they are made anew.
    fn ours(self, b: &[f32], from: &Rows) -> bool {
        match self {
            Kind::Lights => between::light(b, from).is_some(),
            Kind::Fog => between::fog(b, from),
            Kind::Probes => between::probe(b, from),
            _ => true,
        }
    }
}

/// Where a picture between looks from, a part `f` of the way from this frame's camera (`from`) to the next one's, and how much further to every side
/// than this frame's (the angle of view may be on its way too).
struct There {
    from: Rows,
    to: Rows,
    f: f32,
    wider: f32,
    /// How much later than this frame, by the game's time.
    later: f32,
    /// This frame's shift for the anti-aliasing, and how much further the picture is shifted.
    was: [f32; 2],
    by: [f32; 2],
}

/// `old` for a picture between.
fn renewed(kind: Kind, old: &[f32], &There { ref from, ref to, f, wider, later, was, by }: &There) -> Vec<f32> {
    let mut v = old.to_vec();
    match kind {
        Kind::View => {
            // (One of another camera's stays.)
            if let Some(c) = between::camera(&v) {
                let (far, turned) = between::apart(&c.back, from);
                if far < 0.01 && turned < 0.05 {
                    between::zoom(&mut v, wider);
                    between::turn(&mut v, to, &c.back);
                    between::zoom_before(&mut v, wider);
                    // (What sways or flows by the time alone is worked out by the drawing itself, for both. Until 2026-12-23's evening it stood still in between.)
                    v[between::TIME_BEFORE] = v[between::TIME];
                    v[between::TIME] += later;
                    // (One without the shift, or with another's, keeps what it has.)
                    if v[between::SHIFT..between::SHIFT + 2] == was {
                        (0..2).for_each(|k| v[between::SHIFT + k] += by[k]);
                    }
                }
            }
        }
        Kind::Lights => v.chunks_exact_mut(between::LIGHT).for_each(|b| {
            if let Some(p) = between::light(b, from) {
                between::relight(b, p, from, to);
            }
        }),
        Kind::Fog => v.chunks_exact_mut(between::FOG_RECORD).filter(|b| between::fog(b, from)).for_each(|b| between::refog(b, from, to)),
        Kind::Probes => v.chunks_exact_mut(between::PROBE).filter(|b| between::probe(b, from)).for_each(|b| between::reprobe(b, to)),
        Kind::Rows(_) => {
            between::from_the_world_anew(&mut v, from, to);
            between::zoom_rows(&mut v, wider);
            between::shift_rows(&mut v, was, by);
        }
        Kind::Blur => v.iter_mut().for_each(|x| *x /= f),
    }
    v
}

/// An image the next frame reads this one's results in, and where they are meanwhile: the image that has the frame before's, or one of ours
/// (`State::aside`).
struct Carried {
    tex: Arc<Tex>,
    past: Result<Arc<Tex>, usize>,
}

impl State {
    /// From the frame's camera `a` to the next one's `b`, which sees `wider` as far to every side. `cut`: the frame before looked from somewhere else, and what
    /// moved since then didn't get there on its way.
    /// `pace`: None where the next frame's own first lists went to the card (`early`), so that it is known where it has things and figures.
    /// `figures`: the skinning among them. The game's step to the next frame is `step` seconds long, `pace` times the last one.
    #[allow(clippy::too_many_arguments)]
    fn make(&mut self, p: &Plan, a: &Rows, b: &Rows, wider: f32, cut: bool, step: f32, pace: Option<f32>, figures: bool) -> Result<Vec<Picture>, String> {
        let gpu = super::gpu().ok_or("no device")?;
        let to = card(p.seen.to, 4 * between::DWORDS as u64).ok_or("the view's block isn't on the card")?;
        // The view's blocks, by the pieces they are for; what is renewed where it lies.
        let marks: Vec<(u64, Vec<f32>)> = p.seen.marks.iter().filter_map(|&m| Some((m, p.seen.floats(m, between::DWORDS)?))).collect();
        let main = marks.iter().find(|m| between::camera(&m.1).is_some_and(|c| { let d = between::apart(&c.back, a); d.0 < 0.01 && d.1 < 0.05 })).ok_or("no block of the frame's camera")?;
        // (The block's own numbers: what its lights and the rest were worked out from.)
        let from = between::camera(&main.1).unwrap().back;
        let mut there: Vec<(Kind, Stretch)> = Vec::new();
        for &o in p.seen.others.iter().filter(|_| !without("others")) {
            // (Some steps have something else in that place.)
            if let Some(s) = p.seen.floats(o, between::DWORDS).filter(|v| between::camera(v).is_some()).and_then(|v| stretch(o, v)) {
                there.push((Kind::View, s));
            }
        }
        let mut table = |kind: Kind, at: u64| {
            let (each, many) = kind.size();
            let (a, n) = if many { p.seen.named(at, each).unwrap_or_default() } else { (at, 1) };
            let Some(old) = p.seen.floats(a, each * n).filter(|_| n > 0 && !without(kind.name())) else { return };
            if matches!(kind, Kind::Rows(_)) && !between::from_the_world(&old, &from) {
                COUNTS[15].fetch_add(1, Relaxed);
                return;
            }
            // (A descriptor names more records than there are: behind the last lies something else. Those alone that stand in the camera's terms, as they follow one another.)
            let ours = |k: usize| kind.ours(&old[each * k..each * (k + 1)], &from);
            let mut k = 0;
            while k < n {
                let to = (k..n).find(|&j| !ours(j)).unwrap_or(n);
                if to > k {
                    if let Some(s) = stretch(a + 4 * (each * k) as u64, old[each * k..each * to].to_vec()).filter(|s| !there.iter().any(|t| t.1.guest == s.guest)) {
                        there.push((kind, s));
                    }
                }
                k = to + 1;
            }
        };
        table(Kind::Lights, main.0 + between::LIGHTS_AT as u64);
        for &(k, t) in &p.seen.tables {
            if let Some((kind, at)) = KNOWN[k as usize].holds {
                table(kind, t + at);
            }
        }
        p.seen.passes.iter().for_each(|&t| table(Kind::Rows(4), t));
        // (What is put there and back has to be this frame's still. Where the engine wrote something else meanwhile, that is a frame's to come: better no picture than a broken frame.)
        if !without("still") && there.iter().any(|(_, s)| !stands(s.guest, &s.old)) {
            COUNTS[34].fetch_add(1, Relaxed);
            return Ok(Vec::new());
        }
        // Things that moved, by their records; skinned meshes.
        let mut things: Vec<Thing> = Vec::new();
        let mut moved = Moved { skins: p.seen.skins.iter().chain(&p.seen.fur).map(|s| s.0).collect(), ..Moved::default() };
        // (What the next frame brings lies there already: right as it is where the thing stands. One it doesn't bring stands too. One this frame doesn't have yet lies there as this frame
        // had that memory: `Kept`.)
        if pace.is_none() {
            for (&to, &from) in &self.seen.things {
                let (Some((at, offset)), Some(mut old)) = (card(to, 4 * between::THING as u64), self.seen.floats(from, between::THING)) else { continue };
                let Some(l) = self.records.get(&to).filter(|_| self.sets.known(to, between::THING as u32)) else { continue };
                let mine = l.map(f32::from_bits);
                let same = |a: usize, b: usize, n: usize| (0..n).all(|k| l[a + k] == old[b + k].to_bits());
                // A record may be another thing's by now (behind the two places stand a thing's flags and its number, then how far it has faded), or the thing be put somewhere else: then
                // it is as this frame had it, whole.
                if !same(24, 24, 4) || !same(0, 12, 12) {
                    COUNTS[20].fetch_add(1, Relaxed);
                    static SAID: AtomicU32 = AtomicU32::new(0);
                    if SAID.fetch_add(1, Relaxed) < 12 {
                        crate::info!("render: between: the record at {to:#x} is another's in the next frame: at {:?} with {:?}, then at {:?} with {:?}", [mine[3], mine[7], mine[11]], &mine[24..], [old[15], old[19], old[23]], &old[24..]);
                    }
                    let now = place(&mine);
                    things.push(Thing { at, offset, now, other: now, old, goes: Goes::Not, last: [0.0; 3], rest: mine[24..].to_vec() });
                    continue;
                }
                // (How far it has faded is this frame's too.)
                let rest = if same(28, 28, 12) { Vec::new() } else { mine[24..].to_vec() };
                let goes = if old[..12] == old[12..24] { Goes::Not } else { Goes::There };
                if goes == Goes::There || !rest.is_empty() {
                    old.truncate(24 + rest.len());
                    let last = [3, 7, 11].map(|k| mine[k] - mine[k + 12]);
                    let last = if between::along([3, 7, 11].map(|k| old[k] - old[k + 12]), self.camera) { self.camera } else { last };
                    things.push(Thing { at, offset, now: place(&old[12..]), other: place(&old), old, goes, last, rest });
                }
            }
        }
        for (&to, &from) in &p.seen.things {
            let (Some((at, offset)), Some(old)) = (card(to, 96), p.seen.floats(from, 24)) else { continue };
            moved.things.insert(to, old.clone());
            if old[..12] == old[12..] || pace.is_none() && self.seen.things.contains_key(&to) {
                continue;
            }
            let goes_on = !cut && self.moved.things.get(&to).is_some_and(|l| l[..12] == old[12..] && !between::jumped(&place(&old), &place(l), &place(&l[12..])));
            let goes = match pace {
                Some(pace) if goes_on => Goes::On(pace),
                _ => Goes::Not,
            };
            things.push(Thing { at, offset, now: place(&old), other: place(&old[12..]), old, goes, last: [0.0; 3], rest: Vec::new() });
        }
        if without("things") {
            things.clear();
        }
        let next = if pace.is_none() { std::mem::take(&mut self.seen.skins) } else { Vec::new() };
        let own = self::pace(p.time.1, step);
        let skins = if without("skins") { Vec::new() } else { self.skins(gpu, p, &next, cut, if figures { pace } else { Some(own) }, own)? };
        self.seen.skins = next;
        let records = self.records(gpu, &p.seen)?;
        let cards = records.filter(|_| !without("cards"));
        let ways = records.filter(|_| !without("particles")).zip(NOTING.get().and_then(|n| n.as_ref()));
        // (Particles go on by their last step: the card moves them, and the next frame's steps are not known yet.)
        let on = self::pace(p.time.1, step);
        let thrown = if without("thrown") { Vec::new() } else { self.thrown(gpu, &p.seen)? };
        COUNTS[24].fetch_add(thrown.iter().map(|t| t.2 as u64).sum::<u64>(), Relaxed);
        // (As fast as the fastest of the other particles: `notes`.)
        let flies = self.camera.iter().map(|x| x * x).sum::<f32>().sqrt();
        let far = (80.0 * p.time.1).max(0.5).max(1.5 * flies);
        // (Half the view's width and height a metre ahead.)
        let view = between::camera(&main.1).map_or([0.0; 2], |c| [0, 1].map(|k| 1.0 / c.projection[k][k].abs().max(1e-3)));
        self.moved = moved;
        COUNTS[12].fetch_add(things.iter().filter(|t| t.goes != Goes::Not).count() as u64, Relaxed);
        COUNTS[13].fetch_add(skins.iter().filter(|s| s.goes != Goes::Not).map(|s| s.count as u64 / 3).sum::<u64>(), Relaxed);
        COUNTS[14].fetch_add(skins.iter().filter(|s| s.goes == Goes::Not).count() as u64, Relaxed);
        let carried = if without("carried") { Vec::new() } else { self.carried(p)? };
        // (The frame's fog stands in the other image of the two while the pictures are made: `aside`.)
        let fog = p.seen.fog.filter(|f| carried.iter().any(|c| c.tex.has_number(f.now) && c.past.as_ref().is_ok_and(|b| b.has_number(f.past))));
        if fog.is_some() && self.fogs.is_none() {
            let words: Vec<u32> = between::FOG_SEEN.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            self.fogs = Some(gpu.compute(&gpu.module(&words)?, 0)?);
        }
        let part = |k: usize| k as f32 / (p.n + 1) as f32;
        // (Each has the hand where it was in a moment of its own between those of the two views: `turn`.)
        let hands = crate::turn::view(p.view).zip(crate::turn::view(p.view + 1));
        let mut had = vec![None; p.n + 1];
        // **Each picture has a shift for the anti-aliasing of its own** (`Jitter::between`). Until 0.3.2 they all had their frame's: an upscaler got the same points of the scene two to four times over, built up less
        // detail from them, and held each odd frame's for that long. (After two other ports of the owner's: docs/PROVENANCE.md.)
        let was: [f32; 2] = [main.1[between::SHIFT], main.1[between::SHIFT + 1]];
        let shift = OWN_SHIFT.load(Relaxed).then(|| crate::jitter::marked(p.view + 1)).flatten().and_then(|j| {
            let c = j.clip();
            // (The block says so in its own way: up may be down there. One that says something else isn't this view's.)
            let sign: [f32; 2] = std::array::from_fn(|k| if (c[k] - was[k]).abs() < 1e-6 { 1.0 } else if (c[k] + was[k]).abs() < 1e-6 { -1.0 } else { 0.0 });
            if sign.contains(&0.0) {
                static SAID: AtomicU32 = AtomicU32::new(0);
                if SAID.fetch_add(1, Relaxed).is_power_of_two() {
                    crate::info!("render: between: the view's shift is {was:?} where {c:?} was expected: the pictures keep their frame's");
                }
                return None;
            }
            Some((j, sign))
        });
        let theres: Vec<There> = (0..=p.n)
            .map(|k| {
                let f = part(k);
                let mut to = between::between(&from, b, f);
                if k > 0
                    && let Some((n, moment)) = hands.and_then(|(a, b)| crate::turn::late(&a, &b, f, &to))
                {
                    (to, had[k]) = (n, Some(moment));
                }
                let by = shift.as_ref().filter(|_| k > 0).map_or([0.0; 2], |(j, sign)| { let c = j.between(k, p.n).clip(); std::array::from_fn(|a| sign[a] * c[a] - was[a]) });
                There { from, to, f, wider: 1.0 + (wider - 1.0) * f, later: step * f, was, by }
            })
            .collect();
        // (What hangs on the world in the interface: where each of its pieces is in each picture. One that moves in any of them is put in its place in all.)
        let moves: Vec<Vec<Option<[f32; 2]>>> = if p.seen.drawn.is_empty() || without("interface") || self.marks.len() != p.seen.drawn.len() {
            Vec::new()
        } else {
            (1..=p.n).map(|k| self.marks.at(&eye(&theres[k].to, &p.cam, theres[k].wider), (part(k) * own) as f64)).collect()
        };
        let mut signs = Vec::new();
        for (i, d) in p.seen.drawn.iter().enumerate().filter(|(i, _)| moves.iter().any(|m| m[*i].is_some())) {
            match card(d.at, 4 * d.words() as u64) {
                Some(place) => signs.push((i, d, place)),
                None => drop(COUNTS[28].fetch_add(1, Relaxed)),
            }
        }
        COUNTS[27].fetch_add((signs.len() * moves.len()) as u64, Relaxed);
        let bytes = 4 * (marks.iter().map(|m| m.1.len()).sum::<usize>() + there.iter().map(|t| t.1.old.len()).sum::<usize>() + things.iter().map(|t| t.old.len()).sum::<usize>() + signs.iter().map(|s| s.1.words()).sum::<usize>()) as u64;
        let mut out = Vec::new();
        for k in 1..=p.n {
            let f = part(k);
            let now = &theres[k];
            super::generate::between(f, standing(&p.cam, &now.to, now.wider));
            let Some((shown, number)) = super::present::more(p.index) else {
                COUNTS[16].fetch_add((p.n + 1 - k) as u64, Relaxed);
                break;
            };
            super::eyes::drawn(number, now.to, f, had[k]);
            let new = gpu.staging_buffer(bytes)?;
            let mut at = 0u64;
            let mut put = |v: &[f32]| {
                // SAFETY: a new mapped buffer of ours, as large as all of it together.
                unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, new.ptr().add(at as usize), 4 * v.len()) };
                at += 4 * v.len() as u64;
                at - 4 * v.len() as u64
            };
            let mut c = gpu.commands()?;
            c.label("a picture in between");
            c.buffers(Access::All, Access::CopyTo);
            c.buffers(Access::All, Access::Work);
            if k == 1 {
                self.aside(&mut c, &carried, false);
            }
            c.barriers();
            if k == 1 {
                self.kept.swap(&mut c, p.view, false);
            }
            for (kind, s) in &there {
                let o = put(&renewed(*kind, &s.old, now));
                c.copy_buffer(&new, o, s.at.import.buffer(), s.offset, 4 * s.old.len() as u64);
            }
            for t in &things {
                let v = t.on(f);
                let o = put(&v);
                c.copy_buffer(&new, o, t.at.import.buffer(), t.offset, 4 * v.len() as u64);
            }
            for (i, d, place) in &signs {
                let v = d.on(&p.seen.corners, moves[k - 1][*i].unwrap_or_default());
                let o = put(&v);
                c.copy_buffer(&new, o, place.0.import.buffer(), place.1, 4 * v.len() as u64);
            }
            if k == 1 {
                self.leaps(&mut c, &skins);
                self.spans(&mut c, &skins, number, false);
            }
            self.onward(&mut c, &skins, f, if k == 1 { 1 } else { 0 });
            self.throw(&mut c, &thrown, f * on, if k == 1 { 1 } else { 0 }, far);
            if let Some((v, program)) = fog.zip(self.fogs.as_ref()) {
                let mut w: Vec<u32> = between::fog_seen(v.ray, v.depth, &from, &now.to, now.wider).iter().map(|x| x.to_bits()).collect();
                w.extend([v.size[0] | v.size[1] << 10 | v.size[2] << 20, v.past, v.now]);
                c.compute(program, &w, v.size[0].div_ceil(8), v.size[1].div_ceil(8), 1);
                COUNTS[29].fetch_add(1, Relaxed);
            }
            if k == 1 {
                self.spans(&mut c, &skins, number, true);
            }
            // (Those that belong to the camera are looked for where the frame has them, and put where they belong behind the others.)
            if let Some(r) = cards.filter(|_| k == 1) {
                self.cards(&mut c, r, &from, view, 0);
            }
            if let Some((r, w)) = ways {
                w.go(&mut c, r, p.noted, f * on, if k == 1 { 1 } else { 2 }, number, [between::ahead(&from), between::ahead(&now.to)]);
            }
            if let Some(r) = cards {
                self.cards(&mut c, r, &now.to, [now.wider; 2], 1);
            }
            c.buffers(Access::Work, Access::All);
            c.buffers(Access::CopyTo, Access::All);
            c.barriers();
            c.label_end();
            let views = marks
                .iter()
                .map(|(m, old)| {
                    let v = renewed(Kind::View, old, now);
                    // (Left as it was, though its camera is next to the frame's: that is what made whole pictures stand still until 2026-12-24.)
                    if now.to != from && v == *old && between::camera(old).is_some_and(|c| { let d = between::apart(&c.back, &from); d.0 < 0.5 && d.1 < 2.0 }) {
                        COUNTS[23].fetch_add(1, Relaxed);
                    }
                    Ok((*m, block(gpu, &new, put(&v), &to)?))
                })
                .collect::<Result<Vec<(u64, Submission)>, String>>()?;
            schedule(number, p.of, f);
            out.push(Picture { first: c.finish(), views, shown: Some(shown), last: None, ticket: TICKET | number, own: super::upscale::between(k, p.n, p.view + 1, shift.as_ref().map(|(j, _)| j.between(k, p.n))), apart: !signs.is_empty() });
        }
        // After the last one everything is as the frame left it.
        if let Some(l) = out.last_mut() {
            let left = p.seen.floats(p.seen.from, between::DWORDS).ok_or("the view's last block is gone")?;
            let signs_left: Vec<Vec<f32>> = signs.iter().map(|s| s.1.on(&p.seen.corners, [0.0; 2])).collect();
            let old = gpu.staging_buffer(4 * (left.len() + there.iter().map(|t| t.1.old.len()).sum::<usize>() + things.iter().map(|t| t.old.len()).sum::<usize>() + signs_left.iter().map(|v| v.len()).sum::<usize>()) as u64)?;
            let mut c = gpu.commands()?;
            c.label("after the pictures in between");
            c.buffers(Access::All, Access::CopyTo);
            c.buffers(Access::All, Access::Work);
            self.aside(&mut c, &carried, true);
            c.barriers();
            let mut at = 0u64;
            let back = there.iter().map(|(_, s)| (&s.old[..], s.at.import.buffer(), s.offset)).chain([(&left[..], to.0.import.buffer(), to.1)]).chain(things.iter().map(|t| (&t.old[..], t.at.import.buffer(), t.offset))).chain(signs.iter().zip(&signs_left).map(|(s, v)| (&v[..], s.2.0.import.buffer(), s.2.1)));
            for (v, buffer, offset) in back {
                // SAFETY: as above.
                unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, old.ptr().add(at as usize), 4 * v.len()) };
                c.copy_buffer(&old, at, buffer, offset, 4 * v.len() as u64);
                at += 4 * v.len() as u64;
            }
            self.onward(&mut c, &skins, 0.0, 2);
            self.throw(&mut c, &thrown, 0.0, 2, far);
            if let Some((r, w)) = ways {
                w.go(&mut c, r, p.noted, 0.0, 3, 0, [[0.0; 4]; 2]);
            }
            if let Some(r) = cards {
                self.cards(&mut c, r, &from, [1.0; 2], 2);
            }
            c.buffers(Access::Work, Access::All);
            c.buffers(Access::CopyTo, Access::All);
            c.barriers();
            // (Behind all that was put back into it.)
            self.kept.swap(&mut c, p.view, true);
            c.label_end();
            l.last = Some(c.finish());
        }
        Ok(out)
    }

    /// (`own`: how long the game's step to the next frame is against the last one, for what goes on by itself.)
    /// The frame's figures, cloths and fur as the program takes them, with room for their corners aside. `next`: those the next frame skinned already: it writes where they are over where
    /// they were in the frame before this one, and names as the ones before where this one has them; or it writes them over those (`between::Sets`).
    fn skins(&mut self, gpu: &'static gpulayer::Gpu, p: &Plan, next: &[(u64, u64, u32)], cut: bool, pace: Option<f32>, own: f32) -> Result<Vec<Skin>, String> {
        let seen = &p.seen;
        // (Diagnosis: the frames take turns at a cloth's corners; one that doesn't is said.)
        if super::watching::on() {
            let of = |s: &Seen, l: &[(u64, u64, u32)]| l.iter().filter(|x| s.cloths.contains(&x.0)).copied().collect::<Vec<_>>();
            let (a, b) = (of(seen, &seen.skins), of(&self.seen, next));
            static SAID: AtomicU32 = AtomicU32::new(0);
            for x in &a {
                if pace.is_none() && !b.iter().any(|y| (y.0, y.1, y.2) == (x.1, x.0, x.2)) && SAID.fetch_add(1, Relaxed) < 40 {
                    crate::info!("render: between: a cloth of {} corners at {:#x} (before {:#x}) comes otherwise in the next frame: {:x?}; brought there: {:?} {:?}, {} cloths then, {} now", x.2, x.0, x.1, b.iter().filter(|y| y.2 == x.2 || y.0 == x.0 || y.1 == x.0).collect::<Vec<_>>(), self.seen.brought.get(&x.0), self.seen.brought.get(&x.1), b.len(), a.len());
                }
            }
            for y in &b {
                if !a.iter().any(|x| (y.0, y.1, y.2) == (x.1, x.0, x.2)) && SAID.fetch_add(1, Relaxed) < 40 {
                    crate::info!("render: between: the next frame has a cloth of {} corners at {:#x} (before {:#x}) this one hasn't: brought {:?} {:?} here, skinned here: {:?}", y.2, y.0, y.1, seen.brought.get(&y.0), seen.brought.get(&y.1), seen.skins.iter().filter(|x| x.0 == y.0 || x.0 == y.1 || x.1 == y.0 || x.1 == y.1).collect::<Vec<_>>());
                }
            }
        }
        let mut l: Vec<((u64, u64, u32), Goes)> = Vec::new();
        for s in between::once(next) {
            match self.sets.turn(&s) {
                between::Turn::Other => l.push(((s.1, s.0, s.2), Goes::There)),
                between::Turn::Same => l.push((s, Goes::Again(false))),
                // (This frame draws nothing of it, or not from there.)
                between::Turn::New => {}
            }
        }
        // (What was kept and isn't said to go on, one that comes into sight above all, is put back where this frame has it.)
        let on: std::collections::HashSet<(u64, u32)> = l.iter().map(|x| (x.0.0, x.0.2)).collect();
        l.extend(self.poses.of.iter().filter(|(k, v)| v.1 == p.view && !on.contains(k)).map(|(k, _)| ((k.0, k.0, k.1), Goes::Back)));
        let written: std::collections::HashSet<u64> = next.iter().map(|s| s.0).collect();
        let there: std::collections::HashSet<u64> = l.iter().map(|s| s.0.0).collect();
        for s in between::once(&seen.skins).into_iter().chain(between::once(&seen.fur)) {
            // (Said by the next frame, or what it wrote over what was before isn't this mesh's before any more.)
            if there.contains(&s.0) || written.contains(&s.0) || written.contains(&s.1) {
                continue;
            }
            // (On by its last step, if it had one: fur's tips, which move by themselves and come too late in the next frame, and a figure that one doesn't skin or skins as another mesh, more or
            // less finely made: until 2026-12-24 that stood. What is far away is skinned in every other frame, and stands.)
            let goes_on = !cut && self.moved.skins.contains(&s.1);
            l.push((s, if goes_on { Goes::On(own) } else { Goes::Not }));
        }
        // (Diagnosis: one kind of them alone left where the frame has it.)
        let (cloth, fur) = (without("cloth"), without("fur"));
        let mut out: Vec<Skin> = Vec::new();
        let mut at = 0u64;
        for ((now, other, n), goes) in l {
            let is = |l: &Seen| l.cloths.contains(&now) || l.cloths.contains(&other);
            if cloth && (is(seen) || is(&self.seen)) || fur && seen.fur.iter().any(|f| f.0 == now) {
                continue;
            }
            let bytes = 12 * n as u64;
            let Some(a) = card(now, bytes) else { continue };
            let (other_at, goes) = if matches!(goes, Goes::Again(_) | Goes::Back) {
                let Some((k, kept)) = self.poses.place(gpu, (now, n), p.view) else { continue };
                COUNTS[21].fetch_add(1, Relaxed);
                static SAID: AtomicU32 = AtomicU32::new(0);
                if !kept && super::watching::on() && SAID.fetch_add(1, Relaxed) < 100 {
                    crate::info!("render: between: after view {}: {n} corners at {now:#x} are the next frame's already, and where this one has them wasn't kept", p.view);
                }
                (k, if goes == Goes::Back && kept { goes } else { Goes::Again(kept) })
            } else {
                let Some(b) = card(other, bytes) else { continue };
                (b.0.device(other), goes)
            };
            out.push(Skin { now: a.0.device(now), other: other_at, aside: at, count: 3 * n, goes, guest: (now, other), cloth: is(seen) || is(&self.seen), step: (0, 0), known: false });
            at += (2 * bytes).next_multiple_of(16);
        }
        if out.is_empty() {
            return Ok(out);
        }
        // (As large as the most of the last few hundred pictures asks for: a crowd in one place kept 180 MiB of the card's memory for good.)
        self.corners_most.1 += 1;
        self.corners_most.0 = self.corners_most.0.max(at);
        let much = self.corners_most.1 > 600 && self.corners.as_ref().is_some_and(|b| b.size > 2 * self.corners_most.0 + (16 << 20));
        if much || self.corners.as_ref().is_none_or(|b| b.size < at) {
            self.corners = Some(gpu.buffer((self.corners_most.0.max(at) * 5 / 4).next_multiple_of(1 << 20))?);
        }
        if self.corners_most.1 > 600 {
            self.corners_most = (at, 0);
        }
        if self.onward.is_none() {
            let words: Vec<u32> = between::ONWARD.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            self.onward = Some(gpu.compute(&gpu.module(&words)?, 0)?);
        }
        let base = self.corners.as_ref().unwrap().address;
        out.iter_mut().for_each(|s| s.aside += base);
        // (Whether one was put somewhere else is found on the card, which alone has its corners.)
        if self.leaps.is_none() {
            let words: Vec<u32> = between::LEAP.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            self.leaps = Some((gpu.compute(&gpu.module(&words)?, 0)?, gpu.buffer(between::LEAP_STEP * LEAPS as u64)?));
        }
        let steps = self.leaps.as_ref().unwrap().1.address;
        if self.steps.len() + out.len() > LEAPS {
            self.steps.clear();
        }
        for s in out.iter_mut().filter(|s| matches!(s.goes, Goes::There | Goes::Again(true))).take(LEAPS) {
            let number = self.steps.len() as u32;
            let e = self.steps.entry((s.guest.0.min(s.guest.1), s.guest.0.max(s.guest.1), s.count)).or_insert((number, 0));
            // (A frame or two without: what it did before still says how it goes.)
            (s.step, s.known) = ((e.0, steps + between::LEAP_STEP * e.0 as u64), e.1 != 0 && p.view <= e.1 + 4);
            e.1 = p.view;
        }
        Ok(out)
    }

    /// The frame's lists of stones and splinters, by the card's addresses: their entries, where those are kept meanwhile, how many.
    fn thrown(&mut self, gpu: &'static gpulayer::Gpu, seen: &Seen) -> Result<Vec<(u64, u64, u32)>, String> {
        let mut at = 0;
        let mut l: Vec<(u64, u64, u32)> = seen.thrown.iter().filter_map(|&(a, n)| {
            let bytes = (rdna::translate::notes::MESH * n) as u64;
            // (Whole in one piece of the card's view of the game's memory.)
            let p = lies(a).filter(|p| a + bytes <= p.guest + p.size)?;
            at += between::THROWN_KEPT * n as u64;
            Some((p.device(a), at - between::THROWN_KEPT * n as u64, n))
        }).collect();
        if l.is_empty() {
            return Ok(l);
        }
        if self.throws.as_ref().is_none_or(|t| t.1.size < at) {
            let room = gpu.buffer((at * 5 / 4).next_multiple_of(1 << 18))?;
            let program = match self.throws.take() {
                Some(t) => t.0,
                None => {
                    let words: Vec<u32> = between::THROWN.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
                    gpu.compute(&gpu.module(&words)?, 0)?
                }
            };
            self.throws = Some((program, room));
        }
        let base = self.throws.as_ref().unwrap().1.address;
        l.iter_mut().for_each(|x| x.1 += base);
        Ok(l)
    }

    /// They go on by a part of their last step; `what`: 1 for the first picture, 0 for another, 2 back. (Behind a barrier; the caller asks for the one after.)
    fn throw(&self, c: &mut Commands, l: &[(u64, u64, u32)], part: f32, what: u32, far: f32) {
        let Some((p, _)) = &self.throws else { return };
        for &(at, aside, n) in l {
            c.compute(p, &[at as u32, (at >> 32) as u32, aside as u32, (aside >> 32) as u32, n, part.to_bits(), what, far.to_bits()], n.div_ceil(64), 1, 1);
        }
    }

    /// Where the particles' records lie on the card, and how many: named by the tables of their passes, all the same.
    fn records(&mut self, gpu: &'static gpulayer::Gpu, seen: &Seen) -> Result<Option<(u64, u32)>, String> {
        let (at, each) = between::PARTICLE_RECORDS;
        let mut w = [0u32; 4];
        let named = seen.passes.iter().find_map(|&t| seen.read(t + at, &mut w).then(|| between::buffer(&w)).flatten().filter(|b| b.1 == each && b.2 > 0 && b.2 <= 1 << 20));
        let Some((a, _, n)) = named else { return Ok(None) };
        let Some((there, _)) = card(a, each as u64 * n as u64) else { return Ok(None) };
        if self.cards.is_none() {
            let words: Vec<u32> = between::CARDS.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            self.cards = Some((gpu.compute(&gpu.module(&words)?, 0)?, gpu.buffer(between::CARDS_FOUND.next_multiple_of(256))?));
        }
        Ok(Some((there.device(a), n)))
    }

    /// Those that belong to the camera (`between::CARDS`): looked for in the frame (`what` 0), put before a picture's camera (1), back (2).
    fn cards(&self, c: &mut Commands, (records, n): (u64, u32), eye: &Rows, view: [f32; 2], what: u32) {
        let Some((p, found)) = &self.cards else { return };
        if what == 0 {
            c.fill_buffer(found, 0, 4, 0);
            c.buffers(Access::CopyTo, Access::Work);
        } else {
            c.buffers(Access::Work, Access::Work);
        }
        c.barriers();
        let mut k = vec![records as u32, (records >> 32) as u32, found.address as u32, (found.address >> 32) as u32];
        k.extend(eye.as_flattened().iter().chain(&view).map(|x| x.to_bits()));
        k.extend([n, what]);
        c.compute(p, &k, if what == 0 { n.div_ceil(64) } else { 1 }, 1, 1);
    }

    /// Which of them were put somewhere else, by how far they went before: found before the first picture moves their corners.
    fn leaps(&self, c: &mut Commands, l: &[Skin]) {
        let Some((p, _)) = &self.leaps else { return };
        let [x, y, z] = self.camera.map(f32::to_bits);
        for s in l.iter().filter(|s| s.step.1 != 0) {
            let [n, b, m] = [s.now, s.other, s.step.1].map(|x| [x as u32, (x >> 32) as u32]);
            let to = if matches!(s.goes, Goes::Again(_)) { -1f32 } else { 1.0 };
            c.compute(p, &[n[0], n[1], b[0], b[1], m[0], m[1], s.count / 3, !s.known as u32, between::FAR.to_bits(), to.to_bits(), x, y, z], 1, 1, 1);
        }
        c.buffers(Access::Work, Access::Work);
        c.barriers();
    }

    /// Their corners a part `f` of the way to the next frame; `what`: 1 for the first picture, 0 for another, 2 back to how they were. (Behind a
    /// barrier; the caller asks for the one after.)
    fn onward(&self, c: &mut Commands, l: &[Skin], f: f32, what: u32) {
        let Some(p) = &self.onward else { return };
        let spans = self.spans.as_ref().filter(|_| super::watching::on());
        let flies = self.camera.iter().map(|x| x * x).sum::<f32>().sqrt();
        for (i, s) in l.iter().enumerate() {
            let a = |x: u64| [x as u32, (x >> 32) as u32];
            let [n, b, k] = [a(s.now), a(s.other), a(s.aside)];
            let (part, far): (f32, f32) = match s.goes {
                // (However far: both sets are the mesh's own, and the tips of a dragon's wings go metres in a step. Until 2026-12-24 each number that went further than 2.5 stayed. A mesh that
                // was put somewhere else as a whole stands: `leaps`.)
                Goes::There => (f, 1e6),
                // (Further than a stride in one frame, it was put somewhere else, or it falls with the camera.)
                Goes::On(pace) => (-f * pace, 0.75f32.max(1.5 * flies)),
                // (From where the next frame has it, which lies there now, to where this one had it.)
                Goes::Again(true) => (1.0 - f, 1e6),
                Goes::Back => (1.0, 1e6),
                Goes::Again(false) | Goes::Not => (0.0, 0.0),
            };
            let d = spans.filter(|_| i < SPANS && what == 1).map_or([0; 2], |b| a(b.address + 52 * i as u64));
            // (Where this frame has it: there now, or where it was put aside.)
            let (m, stands) = (a(s.step.1), if matches!(s.goes, Goes::Again(true)) { 1f32 } else { 0.0 });
            c.compute(p, &[n[0], n[1], b[0], b[1], k[0], k[1], s.count, part.to_bits(), what, far.to_bits(), d[0], d[1], m[0], m[1], stands.to_bits()], s.count.div_ceil(256), 1, 1);
        }
    }

    /// (With the watch on.) How far each figure's corners reach is measured on the card: before the first picture's are put there, and behind them on to where it is read.
    fn spans(&mut self, c: &mut Commands, l: &[Skin], number: u64, after: bool) {
        let Some(gpu) = super::gpu().filter(|_| super::watching::on()) else { return };
        if self.spans.is_none() {
            self.spans = gpu.buffer(52 * SPANS as u64).ok();
        }
        let Some(b) = &self.spans else { return };
        if !after {
            // (The lowest number first, the highest last; how many stayed.)
            let mut v = vec![0u32; 13 * SPANS];
            v.chunks_exact_mut(13).for_each(|s| s[..6].fill(u32::MAX));
            let Ok(from) = gpu.staging_buffer(4 * v.len() as u64) else { return };
            // SAFETY: mapped, new, as large.
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), from.ptr() as *mut u32, v.len()) };
            c.copy_buffer(&from, 0, b, 0, 4 * v.len() as u64);
            c.buffers(Access::CopyTo, Access::Work);
            c.barriers();
            return;
        }
        let Some((_, steps)) = &self.leaps else { return };
        let Ok(to) = gpu.readback_buffer(52 * SPANS as u64 + steps.size) else { return };
        c.buffers(Access::Work, Access::CopyFrom);
        c.barriers();
        c.copy_buffer(b, 0, &to, 0, 52 * SPANS as u64);
        c.copy_buffer(steps, 0, &to, 52 * SPANS as u64, between::LEAP_STEP * LEAPS as u64);
        let of = l.iter().take(SPANS).map(|s| (s.guest, s.count / 3, s.goes, s.cloth, (s.step.1 != 0).then_some(s.step.0))).collect();
        let mut g = MEASURED.lock();
        g.push((number, to, of));
        if g.len() > 16 {
            g.remove(0);
        }
    }

    /// The images the next frame reads of what comes again, each with the one that keeps it meanwhile.
    fn carried(&mut self, p: &Plan) -> Result<Vec<Carried>, String> {
        let (gpu, images) = (super::gpu().ok_or("no device")?, super::images().ok_or("no images")?);
        let mut out: Vec<Carried> = Vec::new();
        let named = |at: u64| {
            let mut w = [0u32; 8];
            p.seen.read(at, &mut w).then(|| images.named(&w)).flatten()
        };
        for &(step, table) in &p.seen.tables {
            let Some((at, before)) = KNOWN[step as usize].hands_on else { continue };
            let Some(tex) = named(table + at).filter(|t| !out.iter().any(|o| Arc::ptr_eq(&o.tex, t))) else { continue };
            let d = &tex.image.desc;
            if let Some(b) = before.and_then(|b| named(table + b)).filter(|b| !Arc::ptr_eq(b, &tex) && b.image.desc == *d) {
                out.push(Carried { tex, past: Ok(b) });
                continue;
            }
            let k = match self.aside.iter().position(|a| a.0 == step) {
                Some(k) if self.aside[k].1.desc == *d => k,
                k => {
                    let i = gpu.image(d)?;
                    let k = k.unwrap_or(self.aside.len());
                    if k < self.aside.len() { self.aside[k].1 = i } else { self.aside.push((step, i)) }
                    k
                }
            };
            out.push(Carried { tex, past: Err(k) });
        }
        Ok(out)
    }

    /// They go there, or `back`. (Behind the barrier the caller asks for; the copies' own end stands with its next one.)
    fn aside(&self, c: &mut Commands, l: &[Carried], back: bool) {
        let ours = |p: &Result<Arc<Tex>, usize>| match p {
            Ok(_) => None,
            Err(k) => Some(&self.aside[*k].1),
        };
        for t in l {
            c.image(&t.tex.image, Access::Work, if back { Access::CopyTo } else { Access::CopyFrom });
            match &t.past {
                Ok(b) => c.image(&b.image, Access::Work, if back { Access::CopyFrom } else { Access::CopyTo }),
                Err(k) => c.image(&self.aside[*k].1, if back { Access::CopyTo } else { Access::Nothing }, if back { Access::CopyFrom } else { Access::CopyTo }),
            }
        }
        c.barriers();
        for t in l {
            let (tex, other) = (&t.tex.image, t.past.as_ref().map_or_else(|_| ours(&t.past).unwrap(), |b| &b.image));
            let d = &tex.desc;
            let r = Region { mip: 0, layer: 0, layers: d.layers.max(1), offset: [0; 3], size: [d.width, d.height, d.depth.max(1)] };
            if back { c.copy_image(other, &r, tex, &r) } else { c.copy_image(tex, &r, other, &r) }
        }
        for t in l {
            c.image(&t.tex.image, if back { Access::CopyTo } else { Access::CopyFrom }, Access::Work);
            if let Ok(b) = &t.past {
                c.image(&b.image, if back { Access::CopyFrom } else { Access::CopyTo }, Access::Work);
            }
        }
    }
}

/// What the game's own programs that move particles note (`rdna::translate::notes`), and what moves the records by it.
struct Noting {
    /// Where each particle's last record stood, by the particle's address; how far each record's went.
    stood: Buffer,
    ways: Buffer,
    program: Pipeline,
    kept: Buffer,
    /// What the program counted, by the pictures' numbers; which picture's each place holds (a picture without particles has nothing there, only the first after a frame counts).
    counted: Buffer,
    of: [AtomicU64; COUNTED],
}
static NOTING: OnceLock<Option<Noting>> = OnceLock::new();
/// The mark of the frame whose commands are taken now.
static NOTED: AtomicU32 = AtomicU32::new(1);
/// As many records as the engine's list has room for.
const RECORDS: u32 = 1 << 17;
/// Entries for 64 MiB of the memory the particles lie in: all of it is less, so the lower part of an address says which one is meant.
const PARTICLES: u32 = 1 << (26 - rdna::translate::notes::GRAIN);
const COUNTED: usize = 64;
/// Pictures whose particles were counted, those that went, pieces of ribbons, the longest step (millimetres), those that said they stand, those dimmed otherwise than in the frame.
static WENT: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// `agc::build::Host::notes`. (Asked for each program that moves particles.)
pub fn notes() -> Option<[u32; rdna::translate::notes::WORDS as usize]> {
    if !on() || without("particles") {
        return None;
    }
    let n = NOTING.get_or_init(|| Noting::new().inspect_err(|e| crate::warn!("render: between: particles stand still: {e}")).ok()).as_ref()?;
    let a = |b: &Buffer| [b.address as u32, (b.address >> 32) as u32];
    let [s, w] = [a(&n.stood), a(&n.ways)];
    // (The engine's last step: this frame's, or the next one's, much the same.)
    let took = crate::jitter::marked(crate::jitter::mark()).map_or(1.0 / 60.0, |j| j.time.1);
    Some([s[0], s[1], w[0], w[1], RECORDS, PARTICLES - 1, NOTED.load(Relaxed), (took * flies()).to_bits()])
}

/// So many times longer than it was the last step counts for the particles, which may go 80 metres a second at most (`rdna::translate::notes`): where the camera itself flies or falls as fast, what
/// is around it goes along (`between::along`).
fn flies() -> f32 {
    static LAST: Mutex<(u64, f32)> = Mutex::new((0, 1.0));
    let mark = crate::jitter::mark();
    let mut l = LAST.lock();
    if l.0 != mark {
        let at = |k: u64| mark.checked_sub(k).and_then(crate::jitter::view).map(|(c, t)| (rows(&c), t.1));
        let speed = match (at(1), at(2), at(3)) {
            (Some((a, took)), Some((b, _)), Some((c, _))) if took > 1e-4 => {
                let step = between::apart(&b, &a);
                let on = !between::cut(step, Some(between::apart(&c, &b))) || between::goes_on(between::way(&b, &a), between::way(&c, &b));
                if on { step.0 / took } else { 0.0 }
            }
            _ => 0.0,
        };
        *l = (mark, (speed / 40.0).max(1.0));
    }
    l.1
}

impl Noting {
    fn new() -> Result<Noting, String> {
        let gpu = super::gpu().ok_or("no device")?;
        let each = rdna::translate::notes::ENTRY as u64;
        let words: Vec<u32> = between::WAYS.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let n = Noting {
            stood: gpu.buffer(each * PARTICLES as u64)?,
            ways: gpu.buffer(rdna::translate::notes::NOTE as u64 * RECORDS as u64)?,
            program: gpu.compute(&gpu.module(&words)?, 0)?,
            kept: gpu.buffer(between::ways_kept(RECORDS).next_multiple_of(256))?,
            counted: gpu.readback_buffer(between::WAYS_FOUND * COUNTED as u64)?,
            of: [const { AtomicU64::new(0) }; COUNTED],
        };
        // (Nothing is known at first: all of it is 0 before a program of the game's looks.)
        let mut c = gpu.commands()?;
        for b in [&n.stood, &n.ways, &n.kept] {
            c.fill_buffer(b, 0, b.size, 0);
        }
        c.buffers(Access::CopyTo, Access::All);
        c.barriers();
        let s = gpu.submit(vec![c.finish()], &[], None)?;
        if gpu.wait(s) { Ok(n) } else { Err("the card doesn't answer".into()) }
    }

    /// The records a part of their way on, seen by the picture's camera instead of the frame's (`eyes`); `what`: 1 for the first picture, 2 for another, 3 back. (Behind a barrier; the caller
    /// asks for the one after.)
    fn go(&self, c: &mut Commands, (records, n): (u64, u32), mark: u32, part: f32, what: u32, number: u64, eyes: [[f32; 4]; 2]) {
        let a = |x: u64| [x as u32, (x >> 32) as u32];
        let [r, w, k] = [a(records), a(self.ways.address), a(self.kept.address)];
        let n = n.min(RECORDS);
        let run = |c: &mut Commands, what: u32| {
            let mut l = vec![r[0], r[1], w[0], w[1], k[0], k[1], n, mark, part.to_bits(), what];
            l.extend(eyes.iter().flatten().map(|x| x.to_bits()));
            c.compute(&self.program, &l, n.div_ceil(64), 1, 1);
            c.buffers(Access::Work, Access::Work);
            c.barriers();
        };
        if what != 1 {
            return run(c, what);
        }
        c.fill_buffer(&self.kept, 0, between::WAYS_FOUND, 0);
        c.buffers(Access::CopyTo, Access::Work);
        c.barriers();
        // (What was just born and the pieces ribbons are smoothed with first.)
        run(c, 4);
        run(c, 0);
        run(c, 1);
        c.buffers(Access::Work, Access::CopyFrom);
        c.barriers();
        c.copy_buffer(&self.kept, 0, &self.counted, between::WAYS_FOUND * (number % COUNTED as u64), between::WAYS_FOUND);
        self.of[(number % COUNTED as u64) as usize].store(number, Relaxed);
    }

    /// The picture's work is done: what was counted.
    fn done(&self, number: u64) {
        if self.of[(number % COUNTED as u64) as usize].load(Relaxed) != number {
            return;
        }
        // SAFETY: mapped, as large; the card wrote it before.
        let v = unsafe { (self.counted.ptr() as *const [u32; between::WAYS_FOUND as usize / 4]).add((number % COUNTED as u64) as usize).read_volatile() };
        WENT[0].fetch_add(1, Relaxed);
        WENT[1].fetch_add(v[0] as u64, Relaxed);
        WENT[2].fetch_add(v[2] as u64, Relaxed);
        WENT[3].fetch_max(v[1] as u64, Relaxed);
        WENT[4].fetch_add(v[3] as u64, Relaxed);
        WENT[5].fetch_add(v[4] as u64, Relaxed);
        if super::watching::on()
            && let Some(m) = MADE.lock().iter_mut().rev().find(|m| m.0 == number)
        {
            m.1 += &format!(", {} particles go on, {} stand, the longest step {:.2} m, {} seen nearer or further", v[0], v[3], v[1] as f64 / 1e3, v[4]);
        }
    }
}

/// The view's block brought to the card, from `o` on in `new`. (For more than once: a picture comes back to a view it had left, eight to thirteen times, and all of them go in one submission. Begun for
/// one until 2026-12-25, which Vulkan forbids.)
fn block(gpu: &'static gpulayer::Gpu, new: &Buffer, o: u64, to: &(agc::space::Place, u64)) -> Result<Submission, String> {
    let mut c = gpu.commands_again(gpulayer::Queue::Main)?;
    c.buffers(Access::All, Access::CopyTo);
    c.barriers();
    c.copy_buffer(new, o, to.0.import.buffer(), to.1, 4 * between::DWORDS as u64);
    c.buffers(Access::CopyTo, Access::All);
    c.barriers();
    Ok(c.finish())
}

// --- Showing them ------------------------------------------------------------------------------------------------------------

/// Tickets of pictures in between, for `flip_done`: this and the picture's number in the window.
pub const TICKET: u64 = 1 << 63;

struct Coming {
    number: u64,
    /// The engine's frame it follows, how far on the way to the next one.
    of: u64,
    part: f32,
    done: bool,
}

#[derive(Default)]
struct Times {
    coming: VecDeque<Coming>,
    /// The engine's frame shown last, when, and the time from one to the next.
    shown: Option<(u64, Instant)>,
    each: Duration,
}

static TIMES: Mutex<Option<Times>> = Mutex::new(None);
static WAKE: Condvar = Condvar::new();

fn schedule(number: u64, of: u64, part: f32) {
    static THREAD: std::sync::Once = std::sync::Once::new();
    THREAD.call_once(|| {
        let _ = std::thread::Builder::new().name("between-show".into()).spawn(show);
    });
    TIMES.lock().get_or_insert_default().coming.push_back(Coming { number, of, part, done: false });
}

/// The card is done with a picture.
pub fn done(ticket: u64) {
    measured(ticket & !TICKET);
    {
        let mut g = WRITES.lock();
        while g.1.front().is_some_and(|x| x.0 <= ticket & !TICKET) {
            g.1.pop_front();
        }
    }
    if let Some(Some(n)) = NOTING.get() {
        n.done(ticket & !TICKET);
    }
    let mut g = TIMES.lock();
    if let Some(c) = g.get_or_insert_default().coming.iter_mut().find(|c| c.number == ticket & !TICKET) {
        c.done = true;
    }
    drop(g);
    WAKE.notify_all();
}

/// The time from one picture shown to the next, those the engine's frames and the pictures between them alike.
pub fn each_shown() -> Duration {
    // (As many as there are: a limit leaves room for fewer than the player asks for. Until 0.3.0 by what they asked for, and a generated one came too early then.)
    TIMES.lock().as_ref().map_or(Duration::ZERO, |t| t.each) / share()
}

/// The engine's frame `number` was handed over: its pictures follow at their moments. (What was still to come before it went with it.)
pub fn shown(number: u64) {
    let now = Instant::now();
    let mut g = TIMES.lock();
    let t = g.get_or_insert_default();
    if MODE.load(Relaxed) == 0 && super::generate::share() == 1 {
        return;
    }
    let late = t.coming.iter().filter(|c| c.number < number).count();
    COUNTS[9].fetch_add(late as u64, Relaxed);
    t.coming.retain(|c| c.number > number);
    if let Some((_, at)) = t.shown.replace((number, now)) {
        let gap = now - at;
        // (Something was loaded, or it stood still: counted anew.)
        t.each = if gap > Duration::from_millis(100) || t.each.is_zero() { gap.min(Duration::from_millis(50)) } else { (t.each * 7 + gap) / 8 };
    }
    drop(g);
    WAKE.notify_all();
}

/// Hands each picture over at its moment.
fn show() {
    crate::log::set_thread_name("between-show");
    let mut g = TIMES.lock();
    loop {
        let t = g.get_or_insert_default();
        let next = match (t.coming.front(), t.shown) {
            (Some(c), Some((of, at))) if c.done && c.of == of => Some((c.number, at + t.each.mul_f32(c.part))),
            _ => None,
        };
        let Some((number, when)) = next else {
            WAKE.wait_for(&mut g, Duration::from_millis(20));
            continue;
        };
        let now = Instant::now();
        if when > now + Duration::from_micros(100) {
            // (A frame of the engine's may come before: looked at again after.)
            drop(g);
            crate::thread::short_sleep((when - now).min(Duration::from_millis(2)));
            g = TIMES.lock();
            continue;
        }
        t.coming.pop_front();
        COUNTS[8].fetch_add(1, Relaxed);
        drop(g);
        super::present::show(number);
        g = TIMES.lock();
    }
}

pub fn status() -> String {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    if c(10) == 0 {
        return String::new();
    }
    let made = (c(1) + c(2)).max(1) as f64;
    let each = TIMES.lock().as_ref().map_or(0.0, |t| t.each.as_secs_f64() * 1e3);
    let (number, own, work) = STATE.lock().as_ref().map_or((0, 0.0, (0.0, 0.0)), |s| (s.room.number, s.room.own, s.room.work));
    let w = |i: usize| WENT[i].load(Relaxed);
    let went = if w(0) > 0 { format!("; {:.0} particles moved on in each, {:.0} pieces of ribbons with them, {:.0} stand, the longest step {:.2} m, {:.0} seen from so much nearer or further that they are dimmed otherwise", w(1) as f64 / w(0) as f64, w(2) as f64 / w(0) as f64, w(4) as f64 / w(0) as f64, w(3) as f64 / 1e3, w(5) as f64 / w(0) as f64) } else { String::new() };
    let went = if c(29) > 0 { format!("{went}; the fog taken over from the frame in {} pictures", c(29)) } else { went };
    let went = if c(20) > 0 { format!("{went}, {:.2} records a picture that the next frame has for another thing", c(20) as f64 / made) } else { went };
    let went = if c(24) > 0 { format!("{went}, room for {:.0} stones a picture", c(24) as f64 / made) } else { went };
    let went = if c(21) > 0 { format!("{went}, {:.1} figures' parts written over the same corners again", c(21) as f64 / made) } else { went };
    let went = if c(27) + c(28) > 0 { format!("{went}; {:.1} pieces of the interface a picture go with the world{}", c(27) as f64 / made, if c(28) > 0 { format!(", {} CAN'T BE REACHED", c(28)) } else { String::new() }) } else { went };
    let went = if c(35) > 0 { format!("{went}; {} times a piece of the interface went along with a view that was turned since", c(35)) } else { went };
    let went = if c(25) > 0 { format!("{went}; {} stretches of memory the next frame gave to something new were kept", c(25)) } else { went };
    let went = if c(26) > 0 { format!("{went}; {} times the next frame's skinning came too late, and figures went on by their last step", c(26)) } else { went };
    let went = if c(22) > 0 { format!("{went}; {} times the next frame's first lists waited, there was no room for what they write over", c(22)) } else { went };
    let went = if c(23) > 0 { format!("{went}; {} BLOCKS OF THE VIEW LEFT WITH THE FRAME'S OWN CAMERA", c(23)) } else { went };
    let over = if c(17) > 0 { format!(", {} of the places their steps read written over by the engine before they were made", c(17)) } else { String::new() };
    let over = if c(33) + c(34) > 0 { format!("{over}, {} steps came behind their frame's flip, {} times none because the engine had gone on", c(33), c(34)) } else { over };
    format!(
        "    render: between: of {} frames {} pictures asked for, those with the next camera known {}, without {} (figures and things between two known poses in {}, made {:.2} ms after the flip); none for: no camera {}, no block of the view {}, a cut {}, a fast turn nobody knew the end of {}, trouble {}, no image of the window's to spare {}; {:.0} us to make a frame's, {:.0} things and {:.0} skinned corners moved on in each ({} skinning steps not understood, {:.1} meshes a frame stay, not skinned in the one before, {:.1} tables with another camera); shown {} at their moment, {} with the frame after them; {each:.2} ms from one frame to the next; by itself the engine takes {own:.1}, the card {:.1} for a frame and {:.1} for a picture between; room for {number} (Automatic chose another number {} times, {} times none for so long that frames went without what they need){over}{went}\n",
        c(10), c(0), c(1), c(2), c(18), c(19) as f64 / 1e3 / made, c(3), c(4), c(5), c(32), c(6), c(16), c(7) as f64 / made, c(12) as f64 / made, c(13) as f64 / made, c(11), c(14) as f64 / made, c(15) as f64 / made, c(8), c(9), work.0, work.1, c(30), c(31)
    )
}

#[cfg(test)]
mod tests {
    use super::{lost_time, opened, own_time, patient, wider};
    use std::time::{Duration, Instant};

    fn room(now: usize, own: f64, work: (f64, f64), limit: f64) -> usize {
        with(now, own, work, 0.0, &[0.0; 4], limit)
    }
    fn with(now: usize, own: f64, work: (f64, f64), lost: f64, seen: &[f64; 4], limit: f64) -> usize {
        super::room(now, own, work, (lost, lost), seen, limit, (1.0, 1.0))
    }

    #[test]
    fn slow_frames_leave_time_to_wait() {
        let wait = |each: f64, n, card| (patient(Duration::from_secs_f64(each / 1e3), n, card).as_secs_f64() * 1e3).round();
        // (60 frames a second, 30, 30 with three between; 15 beside other ports, and with a card that takes half of that for one; nothing known yet.)
        assert_eq!([wait(16.7, 1, 4.0), wait(33.3, 1, 7.0), wait(33.3, 3, 3.0)], [4.0, 8.0, 8.0]);
        assert_eq!([wait(65.0, 1, 8.0), wait(65.0, 1, 30.0), wait(200.0, 1, 8.0), wait(0.0, 1, 0.0)], [23.0, 12.0, 40.0, 4.0]);
    }

    #[test]
    fn pictures_between_dont_make_room_for_more() {
        // Beside other ports: the engine takes 34 ms by itself, the card 16.4 for a frame and 16.3 for a picture between.
        let (mut own, mut n) = (0.0, 0);
        for _ in 0..200 {
            let busy = 16.4 + n as f64 * 16.3;
            own = own_time(own, busy, 34f64.max(busy * 1.15));
            n = room(n, own, (16.4, 16.3), 165.0);
        }
        assert!(n == 1 && (own - 34.0).abs() < 1.0, "{n} {own}");
        // An engine that gets slower by itself is seen to.
        (0..60).for_each(|_| own = own_time(own, 30.0, 60.0));
        assert!((own - 60.0).abs() < 1.0);
    }

    #[test]
    fn a_card_that_stands_still_between_two_frames() {
        // World 1-2 on a 4090 at 165 Hz (2026-12-25): frames 8.7 ms apart, the card at work for 7.1 of them and for 4.3 more with a picture between; 5 ms once, in a loading screen.
        let mut lost = 0.0;
        (0..60).for_each(|_| lost = lost_time(lost, 7.1, 8.7));
        assert!((lost - 1.5).abs() < 0.01);
        // (Two between show 165, one 155: the display's every refresh, and 55 frames of the engine's own.)
        assert_eq!(with(0, 5.0, (7.1, 4.3), lost, &[0.0; 4], 165.0), 2);
        // It stays: with it the engine is held for the display.
        (0..60).for_each(|_| lost = lost_time(lost, 11.4, 12.4));
        assert_eq!([1, 2].map(|now| with(now, 5.0, (7.1, 4.3), lost, &[0.0; 4], 165.0)), [1, 2]);
        // An engine that holds itself up says nothing about the card.
        assert_eq!(lost_time(1.0, 4.0, 8.0), 1.0);
    }

    #[test]
    fn what_the_engine_takes_by_itself_goes_by_its_steps() {
        // A loading screen, 30 ms a frame with steps of 24: as long as that. Then play, steps of 5.8 ms, the card at work for 12.7 on a frame and 8 on a picture between (1-1 at 165 Hz, 2026-12-27).
        let mut l = 0.0;
        (0..60).for_each(|_| l = super::longer(l, 24.0, 30.0, true));
        assert!((l - 1.25).abs() < 0.01);
        l = super::longer(l, 5.8, 21.5, false);
        assert_eq!([0, 1].map(|now| with(now, 5.8 * l, (12.7, 8.0), 0.9, &[0.0; 4], 165.0)), [0, 0]);
        // Held for two of the display's steps by the picture between: an engine that needs half of that is seen to.
        assert_eq!(with(1, 4.8 * l, (3.0, 2.0), 0.0, &[0.0; 4], 165.0), 0);
        // And one that can't make more than 90 keeps it.
        assert_eq!([0, 1].map(|now| with(now, 9.0 * l, (5.0, 3.5), 0.9, &[0.0; 4], 165.0)), [1, 1]);
    }

    #[test]
    fn what_a_picture_costs_is_learned_where_it_is_made() {
        // 1-1 (2026-12-27): where it begins 9.5 ms alone and 17.8 with one behind it, turned away 9.6 and 14.2.
        assert!((super::part(0.0, (0, 9.5), (1, 17.8)) - 0.87).abs() < 0.01 && (super::part(0.0, (1, 14.2), (0, 9.6)) - 0.48).abs() < 0.01);
        assert!((super::part(0.0, (1, 17.8), (2, 25.9)) - 0.83).abs() < 0.02);
        // (Something else changed at the same time.)
        assert_eq!([super::part(0.0, (0, 9.5), (1, 9.0)), super::part(0.7, (0, 5.0), (1, 30.0)), super::part(0.7, (1, 9.0), (1, 9.0))], [0.0, 0.7, 0.7]);
        // Where it begins one would leave the engine 52 frames: not to come, and gone where it was tried. Turned away it stays, in a heavy view for half a second too.
        let seen = |a: f64, b: f64, c: f64| [a, b, c, 0.0];
        assert_eq!([with(0, 7.0, (9.5, 8.3), 1.4, &seen(10.9, 0.0, 0.0), 165.0), with(1, 7.0, (9.5, 8.3), 1.4, &seen(10.9, 19.3, 0.0), 165.0), with(1, 7.0, (9.6, 4.6), 2.0, &seen(10.8, 16.4, 0.0), 165.0)], [0, 0, 1]);
        // 4-2: the card would be through with one behind each in 12.7 ms, and the engine's frames come every 14.8. Two show the display's 165, one 135: they come, and stay.
        assert_eq!([1, 2].map(|now| with(now, 9.0, (6.8, 4.4), 1.5, &seen(9.0, 14.8, if now == 2 { 18.3 } else { 0.0 }), 165.0)), [2, 2]);
        let mut l = super::Lately::default();
        (0..300).for_each(|_| l.frame(16.4));
        (0..25).for_each(|_| l.frame(21.0));
        assert!((l.said() - 17.0).abs() < 0.3, "{}", l.said());
        (0..100).for_each(|_| l.frame(21.5));
        assert!(l.said() > super::SLOW);
    }

    #[test]
    fn a_number_that_does_not_hold_is_tried_less_often() {
        let (mut m, from) = (super::More::default(), std::time::Instant::now());
        let at = |s: f64| from + Duration::from_secs_f64(s);
        let mut t = 0.0;
        for wait in [0.5, 1.0, 2.0, 4.0, 8.0, 8.0] {
            assert_eq!(m.after().as_secs_f64(), wait);
            t += wait;
            m.changes(true, at(t));
            t += 0.3;
            m.changes(false, at(t));
        }
        // (It holds: then as at first.)
        m.changes(true, at(t));
        m.holds(at(t + 9.0));
        assert_eq!(m.after().as_secs_f64(), 8.0);
        m.holds(at(t + 10.0));
        m.changes(false, at(t + 20.0));
        assert_eq!(m.after().as_secs_f64(), 0.5);
    }

    /// A place: what the card takes for a frame alone at a time (seconds), what for a picture between of that, how long it stands still with some, what the engine takes; for so many seconds. When the number changed.
    fn play(r: &mut super::Room, from: Instant, alone: &dyn Fn(f64) -> f64, part: f64, over: f64, engine: f64, long: f64) -> Vec<(f64, usize)> {
        let (mut t, mut l, mut k) = (0.0, Vec::new(), 0u32);
        let (mut worked, mut made) = (0u64, 0u64);
        while t < long {
            let n = r.number as f64;
            let busy = alone(t) * (1.0 + n * part);
            // (Frames are uneven by a tenth.)
            k = k.wrapping_mul(1664525).wrapping_add(1013904223);
            let each = engine.max(busy + if n > 0.0 { over } else { 1.5 }) * (0.9 + 0.2 * (k >> 8) as f64 / (1 << 24) as f64);
            t += each / 1e3;
            r.lately.frame(each);
            (worked, made) = (worked + (busy * 1e6) as u64, made + r.number as u64);
            let now = from + Duration::from_secs_f64(t);
            let Some((each, busy, made)) = r.lately_done((now, worked, made)) else { continue };
            if r.judge(&super::Told { now, each, busy, made, pace: 0.0, limit: f64::MAX }, &|_| Some(engine / 1.2)) {
                l.push((t, r.number));
                r.past.clear();
            }
        }
        l
    }

    #[test]
    fn a_number_that_was_too_many_does_not_come_again_and_again() {
        let from = Instant::now();
        // The owner's desktop on 2026-12-29: the card takes some 9 ms for a frame and 8 for a picture between, the engine 11, and with one between its frames came every 20 to 24 ms where 12 were
        // possible. One was tried every 23 seconds. The view gets lighter and heavier as the player looks about.
        let mut r = super::Room::default();
        let l = play(&mut r, from, &|t| 8.9 + 1.4 * (t * 0.9).sin(), 0.88, 4.5, 11.0, 240.0);
        assert!(l.len() <= 2 && r.number == 0 && l.windows(2).all(|w| w[1].0 - w[0].0 < 0.5), "{l:?}");
        // In the next place, as heavy, none is tried any more.
        let (over, usual) = (r.over, r.part);
        let mut r = super::Room { over, usual, ..Default::default() };
        let l = play(&mut r, from, &|t| 8.9 + 1.4 * (t * 0.9).sin(), 0.88, 4.5, 11.0, 240.0);
        assert!(l.is_empty(), "{l:?}");
        // A lighter one has its picture between soon and keeps it.
        let mut r = super::Room { over, usual, ..Default::default() };
        let l = play(&mut r, from, &|t| 5.8 + 0.6 * (t * 0.9).sin(), 0.8, 4.0, 9.0, 120.0);
        assert!(l.len() == 1 && l[0].1 == 1 && l[0].0 < 2.0, "{l:?}");
        // And one where two are right gets two.
        let l = play(&mut super::Room::default(), from, &|_| 5.0, 0.8, 3.5, 8.0, 60.0);
        assert!(l.last().is_some_and(|x| x.1 == 2) && l.len() <= 3, "{l:?}");
        // Beside other programs a picture between costs more than a whole frame: one try shows that, and it isn't forgotten in forty minutes' play but for one more now and then, a third of a second each.
        let l = play(&mut super::Room::default(), from, &|t| 7.8 + 1.1 * (t * 0.9).sin(), 1.15, 5.0, 12.0, 2400.0);
        assert!(l.len() <= 8 && l.chunks(2).all(|w| w.len() == 2 && w[1].0 - w[0].0 < 0.5) && l.windows(3).step_by(2).all(|w| w[2].0 - w[1].0 > 590.0), "{l:?}");
        // And once they are gone it has its pictures between again.
        let mut r = super::Room::default();
        play(&mut r, from, &|_| 7.8, 1.15, 5.0, 12.0, 60.0);
        r.past.clear();
        let l = play(&mut r, from + Duration::from_secs(60), &|_| 6.2, 0.6, 3.5, 9.0, 1200.0);
        assert!(l.len() <= 2 && l.last().is_some_and(|x| x.1 == 2) && l.iter().all(|x| x.1 > 0), "{l:?}");
        // A place that has just begun: things still come in as the first picture between does, so what that one costs is taken for too much and the view for lighter than it is. It stays all the same.
        // (The package in 1-1 at 1080p, 2026-12-29: it came, went after 1.6 s with the engine's frames 13 ms apart and came again 6 s later.)
        for heavier in [6.8, 7.4, 8.0] {
            let l = play(&mut super::Room::default(), from, &|t| if t < 0.8 { 5.5 } else if t < 1.7 { heavier } else { 5.2 }, 0.7, 3.5, 8.0, 30.0);
            assert!(l.windows(2).all(|w| w[1].1 > w[0].1) && !l.is_empty(), "{heavier}: {l:?}");
        }
        // On the edge, where a turn of the camera decides, it changes now and then, and never at once back again.
        let l = play(&mut super::Room::default(), from, &|t| 7.2 + 1.2 * (t * 0.4).sin(), 0.8, 3.5, 9.0, 300.0);
        assert!(l.len() <= 12 && l.windows(2).skip(1).filter(|w| w[1].0 - w[0].0 < 3.0).count() == 0, "{l:?}");
    }

    #[test]
    fn a_view_with_wider_edges() {
        // 70 degrees across, 43 up and down; two more to every side.
        let (x, y) = (35f32.to_radians(), 21.5f32.to_radians());
        let mut p = [1.0 / x.tan(), 0.0, 0.0, 0.0, 0.0, 1.0 / y.tan(), 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.1, 0.0];
        opened(&mut p, 2f32.to_radians());
        assert!(((1.0 / p[0]).atan().to_degrees() - 37.0).abs() < 1e-3 && ((1.0 / p[5]).atan().to_degrees() - 23.5).abs() < 1e-3);
        assert_eq!((p[11], p[14]), (1.0, 0.1));
        // A camera that stands: a third of a degree; one that turns fast: no more than for forty degrees a step.
        assert!((wider(0.0, 0.0).to_degrees() - 0.3).abs() < 1e-4 && wider(0.05, 3.0).to_degrees() > 4.0 && wider(0.0, 90.0) == wider(0.0, 40.0));
    }

    #[test]
    fn only_what_there_is_room_for() {
        let none = f64::MAX;
        // The courtyard on a 4090 (2026-12-23): 11 ms of the engine, 6.7 of the card, some 4 more for a picture. With two of them 68 of the engine's own and 204 shown, with three 53 of its own.
        assert_eq!(room(0, 11.0, (6.7, 4.0), none), 2);
        // The same beside another port: 66 of the engine's and as many between for 82.
        assert_eq!(room(0, 12.2, (9.0, 6.1), none), 1);
        // The card is what holds the engine up: none.
        assert_eq!(room(1, 11.0, (13.0, 8.0), none), 0);
        // Most places on a 4090 without a limit (2026-12-27): 63 of the engine's own and as many between for 104 alone. The Nexus: 51, too few. 3-3: as many alone as with one between.
        assert_eq!([0, 1].map(|now| room(now, 7.0, (9.1, 6.3), none)), [1, 1]);
        assert_eq!([0, 1].map(|now| room(now, 7.0, (10.9, 8.7), none)), [0, 0]);
        assert_eq!([0, 1].map(|now| room(now, 7.0, (9.1, 9.1), none)), [0, 0]);
        // A quick card: never more than three.
        assert_eq!(room(0, 16.0, (1.0, 1.0), none), 3);
        // Under a limit: 60 is the engine's own; 120, 144 and 165 are two for each of its frames, which come 60 to 82 times a second; an
        // engine that fills the limit by itself has none.
        assert_eq!([60.0, 120.0, 144.0, 165.0].map(|l| room(0, 11.0, (4.0, 3.0), l)), [0, 1, 1, 1]);
        assert_eq!(room(0, 8.0, (4.0, 3.0), 120.0), 0);
        assert_eq!(room(0, 16.7, (4.0, 3.0), 165.0), 2);
        // An engine that can't make sixty gets those that don't hold it up.
        assert_eq!([room(0, 25.0, (9.0, 7.0), none), room(0, 25.0, (20.0, 12.0), none)], [2, 0]);
        // What is there stays where it wouldn't come.
        assert_eq!([0, 1].map(|now| room(now, 15.0, (9.0, 9.7), none)), [0, 1]);
    }
}
