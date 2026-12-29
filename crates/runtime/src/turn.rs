//! The newest movement of the mouse in every picture, and in each as old as in the next.
//!
//! The game's camera takes all counts of the mouse at its update, on the main thread. What is seen by it comes much later: the main thread goes on with its frame, waits for the render thread, that one makes the
//! view and records, and the card draws. With pictures between the engine's frames each of those steps comes less often and the card has twice the work. In 1-1 beside two other games a picture looked where the
//! hand had been 51 ms before (2026-12-29, `tools/hand.py`).
//!
//! **The view is turned as the render thread makes it** (`view_made`), by what the mouse did since the update it is from. Everything the engine works out for the frame comes from the view: what is left out because
//! it isn't seen, the lamps, the shadows, what the anti-aliasing compares with. So nothing is missing at the edges and nothing has to be put right afterwards. The game's own camera takes the same movement at its
//! next update, once.
//!
//! **All pictures have the hand at the same time before they are shown** (`Clock`), the engine's own and those between them (`late`), so that the view turns evenly however uneven the frames are: a picture that is
//! soon to be shown looks where the hand was a moment ago. How long that is goes by the engine's own frames, which wait longest. Where they wait longer than a frame without pictures between does, the hand is taken
//! to go on as it does for the rest (`ahead`), nine thousandths of a second at most: so the view is nearly as close behind it with them as without.
//!
//! **The eye goes around with it.** It circles the player at some four metres. A view turned about the eye alone has him swing aside for a picture. The point the camera looks at is known (`Update::about`), and
//! how near to him the eye has to be at the angles the hand is on its way to is asked as the game's own camera asks for walls (`camera_placed`, `Way`): so it stands where that one will put it. Where nobody asked, the
//! eye stays, and the view turns by itself, `SWING` at most.
//!
//! What hangs on the world in the interface (the bar over an enemy) is put where the game's own camera saw it, on the main thread, before anyone knew of the turn. It is moved along as it is drawn
//! (`render::between::apart`). How far off it is the game says itself (`mark_placed`).
//!
//! (After another port of the owner's, its native/turn.rs: PROVENANCE.md. There each picture is turned right before it goes to the card. This engine hands its frame over in pieces, so its view is
//! turned at the beginning, and pictures between are drawn from two such views.)

use crate::own::{base, rd, wr};
use between::Rows;
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

crate::own::own! {
    camera_step(also): 0x181b00, fn(f32, u64, u64, u64, u32), camera_step;
    camera_placed(also): 0x196d40, fn(u64, u64), camera_placed;
    view_made(also): 0xa0ccb0, fn(u64, u64, u64), view_made;
    mark_placed(also): 0x4d67d0, fn(u64, u64) -> Placed, mark_placed;
}

/// All the mouse's counts since the start, and after each of the last movements.
struct Mouse {
    total: [i64; 2],
    past: VecDeque<(Instant, [i64; 2])>,
}
static MOUSE: Mutex<Mouse> = Mutex::new(Mouse { total: [0; 2], past: VecDeque::new() });

/// The mouse moved so many counts, which `give` puts where the camera takes them.
pub fn moved(by: [i64; 2], give: impl FnOnce()) {
    let mut m = MOUSE.lock();
    give();
    let now = Instant::now();
    // (After a rest it begins to move now, not where it last did.)
    if m.past.back().is_none_or(|p| now.duration_since(p.0) > Duration::from_millis(20)) {
        let rest = (now.checked_sub(Duration::from_millis(1)).unwrap_or(now), m.total);
        m.past.push_back(rest);
    }
    (0..2).for_each(|k| m.total[k] += by[k]);
    let total = m.total;
    m.past.push_back((now, total));
    while m.past.len() > 2 && now.duration_since(m.past[1].0) > Duration::from_millis(400) {
        m.past.pop_front();
    }
    drop(m);
    crate::render::eyes::mouse(now, total);
}

impl Mouse {
    /// Its counts at `t` by what it had told until `known`. Later than that the hand goes on from the mouse's last word as fast as in the last eight milliseconds, or the last two words, and faster or slower by as
    /// much more as it was then than in the eight before. (A mouse tells its way 125 to 8000 times a second.) Once a word is overdue, the hand is taken to rest.
    /// (By its speed alone a quick stroke was off by twice as much, behind it at first and beyond its end: 0.48 degrees against 0.28 on the mean, 11 ms ahead, over twenty minutes' recordings of the test's hand.)
    fn at(&self, t: Instant, known: Instant) -> [f64; 2] {
        if t <= known {
            return self.until(t);
        }
        let n = self.past.partition_point(|p| p.0 <= known);
        let Some(last) = n.checked_sub(1).map(|i| self.past[i]) else { return self.until(known) };
        let ms = |a: Instant, b: Instant| b.saturating_duration_since(a).as_secs_f64() * 1e3;
        let first = self.past.partition_point(|p| ms(p.0, known) >= 20.0);
        let each = if n > first + 1 { ms(self.past[first].0, last.0) / (n - 1 - first) as f64 } else { 8.0 };
        let long = (2.0 * each).clamp(8.0, 16.0);
        let before = |k: f64| last.0.checked_sub(Duration::from_secs_f64(k * long / 1e3)).map_or(self.until(known), |t| self.until(t));
        let (one, two, on) = (before(1.0), before(2.0), ms(last.0, t));
        let goes = (1.0 - (ms(last.0, known) - (1.5 * each).max(3.0)) / 8.0).clamp(0.0, 1.0) * on;
        std::array::from_fn(|k| {
            let (now, then) = ((last.1[k] as f64 - one[k]) / long, (one[k] - two[k]) / long);
            let more = ((now - then) / long * (long + on) / 2.0).clamp(-0.5 * now.abs(), 0.5 * now.abs());
            last.1[k] as f64 + (now + more) * goes
        })
    }
    fn until(&self, t: Instant) -> [f64; 2] {
        let i = self.past.partition_point(|p| p.0 <= t);
        let f = |c: [i64; 2]| c.map(|x| x as f64);
        match (i.checked_sub(1).map(|i| self.past[i]), self.past.get(i)) {
            (Some(a), Some(b)) => {
                let part = (t - a.0).as_secs_f64() / (b.0 - a.0).as_secs_f64().max(1e-9);
                std::array::from_fn(|k| a.1[k] as f64 + (b.1[k] - a.1[k]) as f64 * part)
            }
            (Some(a), None) => f(a.1),
            // (Longer ago than anybody asks for.)
            (None, Some(b)) => f(b.1),
            _ => f(self.total),
        }
    }
    /// Which way it goes, in counts a second: in the last hundredths, or in the last tenth, where it rests now.
    fn goes(&self, now: Instant) -> [f64; 2] {
        let since = |ms: u64| {
            let from = now.checked_sub(Duration::from_millis(ms)).map_or(self.total.map(|x| x as f64), |t| self.until(t));
            std::array::from_fn::<f64, 2, _>(|k| (self.total[k] as f64 - from[k]) * 1e3 / ms as f64)
        };
        let now = since(25);
        if now == [0.0; 2] { since(100) } else { now }
    }
    /// How fast it goes, in counts a second: the most of the last tenth.
    fn speed(&self, now: Instant) -> [f64; 2] {
        let at = |ms: u64| now.checked_sub(Duration::from_millis(ms)).map_or(self.total.map(|x| x as f64), |t| self.until(t));
        let l: [[f64; 2]; 5] = std::array::from_fn(|i| at(25 * i as u64));
        std::array::from_fn(|k| (0..4).map(|i| (l[i][k] - l[i + 1][k]).abs() / 0.025).fold(0.0, f64::max))
    }
}

/// The game's camera after one of its updates.
#[derive(Clone, Copy, Debug)]
pub struct Update {
    /// How it stands and looks (the renderer's world, whose x goes the other way), and the point it looks at and goes around.
    eye: Rows,
    about: [f64; 3],
    /// The mouse's counts that are in it, and what one turns it by: to the right, down (radians).
    has: [f64; 2],
    per: [f64; 2],
    /// It takes the mouse.
    free: bool,
    /// How far down it looks, between which limits.
    down: f64,
    limits: [f64; 2],
    /// How near to the player its eye has to be where the hand is on its way to.
    way: Way,
    /// Where the interface has something on the world, so many of them (`mark_placed`): across and up in the picture from -1 to 1, how far ahead.
    placed: [[f32; 3]; PLACES],
    places: usize,
}
const PLACES: usize = 16;

/// How near to the player the eye has to be at some angles. The game's camera has a ball set out to it from the point it looks at and puts it where that one meets a wall.
#[derive(Clone, Copy, Debug)]
struct Way {
    /// Where the ball sets out (the renderer's world).
    start: [f64; 3],
    /// From a little behind the hand to ahead of it: so far to the right and down from where the camera is (radians), and the part of the way out that is free there.
    at: [[f64; 3]; WAYS],
    n: usize,
}
const WAYS: usize = 8;
impl Way {
    /// Nobody asked.
    const NONE: Way = Way { start: [0.0; 3], at: [[0.0, 0.0, 1.0]; WAYS], n: 1 };
    /// The place on it that is nearest to a turn by so much.
    fn near(&self, by: [f64; 2]) -> [f64; 3] {
        let far = |p: &[f64; 3]| (p[0] - by[0]).hypot(p[1] - by[1]);
        self.at[..self.n].windows(2).fold(self.at[0], |best, w| {
            let d = [w[1][0] - w[0][0], w[1][1] - w[0][1]];
            let long = d[0] * d[0] + d[1] * d[1];
            let f = if long > 0.0 { (((by[0] - w[0][0]) * d[0] + (by[1] - w[0][1]) * d[1]) / long).clamp(0.0, 1.0) } else { 0.0 };
            let p = std::array::from_fn(|k| w[0][k] + (w[1][k] - w[0][k]) * f);
            if far(&p) < far(&best) { p } else { best }
        })
    }
}

/// A turn to the right and down (radians): of the view; of its eye around the player, which stands at such a part of the way out.
#[derive(Clone, Copy, Debug)]
struct Turn {
    view: [f64; 2],
    eye: [f64; 2],
    part: f64,
}

/// The last of them; what the views made from them have of the mouse, by their numbers; the clock.
struct Turns {
    updates: VecDeque<Update>,
    views: VecDeque<View>,
    clock: Clock,
    /// What `camera_placed` found for the update under way.
    way: Way,
}
static TURNS: Mutex<Turns> = Mutex::new(Turns { updates: VecDeque::new(), views: VecDeque::new(), clock: Clock { ago: 0.0, last: None }, way: Way::NONE });

/// A view the renderer draws: of which frame, from which update, with how much of the mouse; as the game had it.
#[derive(Clone, Copy, Debug)]
pub struct View {
    /// The engine's number of it, once it is known (`numbered`; u64::MAX: not yet).
    number: u64,
    of: Update,
    has: [f64; 2],
    /// Where the game's own camera saw it from, and where it is seen from now.
    pub game: Rows,
    pub eye: Rows,
    /// The moment of the hand it has, and until when the mouse's words were known then.
    pub had: Option<(Instant, Instant)>,
}
impl View {
    pub fn placed(&self) -> &[[f32; 3]] {
        &self.of.placed[..self.of.places]
    }
}

/// How far the eye goes along where nobody has looked what stands there: less than the camera keeps from walls (metres).
const ASIDE: f64 = 0.1;
/// So much further than its eye can follow a view is turned at most: the player swings aside by that, and the rest comes with the next frame, whose eye is there.
const SWING: f64 = 4.0 * std::f64::consts::PI / 180.0;
/// For so long (seconds) the hand is taken to go on as it does, by how long the engine's frames wait to be shown from where they are turned: a little always, more where they wait for longer than frames without
/// pictures between do (17 to 19 ms in 1-1 on an RTX 4090), and never for longer than anybody's hand goes on by itself.
fn ahead(waits: f64) -> f64 {
    match AHEAD.load(Relaxed) {
        u32::MAX => 0.004 + (waits - 0.019).clamp(0.0, 0.005),
        n => n as f64 / 1e6,
    }
}
/// Tests (`turn ahead <ms>`; u32::MAX: as above).
static AHEAD: AtomicU32 = AtomicU32::new(u32::MAX);
/// Tests (`turn off`): the views as the game's camera has them.
static ON: AtomicBool = AtomicBool::new(true);
/// Views turned, pictures between turned, views whose eye couldn't go all the way, those whose eye had to come nearer, times the physics was asked, how long that took (ns).
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Whether the update under way takes the mouse (`camhook::stick_hook`).
pub static FREE: AtomicBool = AtomicBool::new(false);
/// How far the mouse turned the last view from the one before (degrees, a float's bits).
static HAND: AtomicU32 = AtomicU32::new(0);

/// How long before it is shown a picture asks where the hand is.
struct Clock {
    /// In seconds.
    ago: f64,
    /// The last frame's: when it is to be shown, as far as can be told, and the moment of the hand it had.
    last: Option<(Instant, Instant)>,
}
impl Clock {
    /// The moment of the hand for a frame that is turned `now` and will wait for `waits` seconds, as the last ones did, `each` after the one before; and when it is taken to be shown.
    ///
    /// Frames are shown a millisecond or two sooner or later, and nothing tells in time which. (By the last ones' moments, by when this one was begun, by both: what is wrong stays as large, runs of 2026-12-29.)
    /// So the moments go on by as much as frames are apart, and only a third of what is off is made up for at a time: what is taken for sure and wasn't would make the view uneven as well. They never go back.
    fn of(&mut self, now: Instant, waits: f64, each: f64) -> (Instant, Instant) {
        let s = Duration::from_secs_f64;
        let told = now + s(waits);
        let last = self.last.filter(|l| each > 0.0 && each < 0.1 && told.saturating_duration_since(l.0) < s(0.25));
        let at = last.map_or(told, |l| {
            let on = l.0 + s(each);
            if told > on { on + (told - on).mul_f64(0.35) } else { on - (on - told).mul_f64(0.35) }
        });
        let ahead = ahead(waits);
        let long = (waits - ahead).max(0.0);
        self.ago = if last.is_some() { self.ago + (long - self.ago).clamp(-0.05 * each, 0.15 * each) } else { long };
        let t = at.checked_sub(s(self.ago)).unwrap_or(now).min(now + s(ahead + 0.003));
        let t = last.map_or(t, |l| t.max(l.1));
        self.last = Some((at, t));
        (t, at)
    }
}

/// `eye` turned about the point `about`, the view and itself, and as near to `start` as it has to be.
fn turned(eye: &Rows, about: [f64; 3], start: [f64; 3], t: &Turn) -> Rows {
    let turn = |by: [f64; 2]| between::moved(eye, [0.0; 3], by[0].to_degrees() as f32, -by[1].to_degrees() as f32);
    let (mut n, m) = (turn(t.view), turn(t.eye));
    let from: [f64; 3] = std::array::from_fn(|r| eye[r][3] as f64 - about[r]);
    let along: [f64; 3] = std::array::from_fn(|c| (0..3).map(|r| eye[r][c] as f64 * from[r]).sum());
    for r in 0..3 {
        let out = about[r] + (0..3).map(|c| along[c] * m[r][c] as f64).sum::<f64>();
        n[r][3] = if t.part < 1.0 { start[r] + (out - start[r]) * t.part } else { out } as f32;
    }
    n
}

impl Update {
    fn reach(&self) -> f64 {
        (0..3).map(|r| (self.eye[r][3] as f64 - self.about[r]).powi(2)).sum::<f64>().sqrt()
    }
    /// What a turn by so many counts comes to here: to the right, down, no further than the camera looks up and down, and with an eye that goes along as far as somebody has looked (`way`) and `ASIDE` beyond.
    fn by(&self, counts: [f64; 2], down: f64, way: &Way) -> Turn {
        let mut by: [f64; 2] = std::array::from_fn(|k| counts[k] * self.per[k]);
        by[1] = (down + by[1]).clamp(self.limits[0].min(down), self.limits[1].max(down)) - down;
        let p = way.near(by);
        let off = [by[0] - p[0], by[1] - p[1]];
        let long = off[0].hypot(off[1]);
        let aside = (ASIDE / self.reach().max(0.1)).min(long);
        let so_far = |far: f64| std::array::from_fn(|k| p[k] + if long > 0.0 { off[k] / long * far } else { 0.0 });
        Turn { view: if long > aside + SWING { so_far(aside + SWING) } else { by }, eye: if long > aside { so_far(aside) } else { by }, part: p[2] }
    }
}

/// How many radians one count of the mouse turns the camera by, to the right and down, with its speed `speed`.
fn per_count(speed: f32) -> [f64; 2] {
    let (yaw, pitch) = crate::input::camera_radians_per_count(speed);
    let ((x, y), flip) = (crate::input::inverted(), if crate::pcsettings::convar::mirrored() { -1.0 } else { 1.0 });
    [yaw as f64 * if x { -1.0 } else { 1.0 } * flip, pitch as f64 * if y { -1.0 } else { 1.0 }]
}

/// The game's own two ways of asking what stands between two places: the ball its lens keeps from walls with, against what the camera minds (0x190210), then against what it minds only where its eye would be inside of it
/// (0x1902f0).
const SWEEPS: [u64; 2] = [0x190210, 0x1902f0];

/// The camera's stages, and behind them, while its questions to the physics can still be asked: how near to the player its eye would have to be where the hand is on its way to.
extern "sysv64" fn camera_placed(rig: u64, ctx: u64) {
    if let Some(f) = own::camera_placed() {
        f(rig, ctx);
    }
    let mut way = Way::NONE;
    if FREE.load(Relaxed) && ON.load(Relaxed) {
        let now = Instant::now();
        let (speed, goes) = {
            let m = MOUSE.lock();
            (m.speed(now), m.goes(now))
        };
        if goes != [0.0; 2] {
            // SAFETY: the camera's own work context, on the thread that works on it, right behind its own last question.
            way = unsafe { asked(ctx, speed, goes) };
            COUNTS[5].fetch_add(now.elapsed().as_nanos() as u64, Relaxed);
        }
    }
    TURNS.lock().way = way;
}

/// The part of the way from `from` to `to` that is free (the game's world), by the game's own questions.
unsafe fn free(ctx: u64, from: [f64; 3], to: [f64; 3]) -> f64 {
    let place = |v: [f64; 3]| Aligned([v[0] as f32, v[1] as f32, v[2] as f32, 1.0]);
    let (a, mut b, mut free) = (place(from), place(to), 1.0);
    for f in SWEEPS {
        let (mut part, mut hit) = (1.0f32, Aligned([0.0; 4]));
        unsafe { std::mem::transmute::<u64, extern "sysv64" fn(u64, *const Aligned, *const Aligned, *mut f32, *mut Aligned) -> u64>(base() + f)(ctx, &a, &b, &mut part, &mut hit) };
        if part < 1.0 {
            free *= part.max(0.0) as f64;
            b = hit;
        }
    }
    COUNTS[4].fetch_add(1, Relaxed);
    free
}

/// How near its eye has to be on the way the hand is on, a little behind it and ahead of it.
unsafe fn asked(ctx: u64, speed: [f64; 2], goes: [f64; 2]) -> Way {
    // SAFETY: as `camera_placed` says. (`ctx`: its controller first, the physics it asks at +0x10, whether it minds walls in +0x75, where its ball sets out at +0x190.)
    unsafe {
        let ctl: u64 = rd(ctx);
        let at = |a: u64| rd::<[f32; 3]>(a).map(|x| x as f64);
        let (about, eye, start) = (at(ctl + 0xd0), at(ctl + 0x40), at(ctx + 0x190));
        let from: [f64; 3] = std::array::from_fn(|k| eye[k] - about[k]);
        let reach = from.iter().map(|x| x * x).sum::<f64>().sqrt();
        let per = per_count(rd(ctl + 0x1f0));
        let (down, limits) = (rd::<f32>(ctl + 0x130) as f64, [rd::<f32>(ctl + 0x1d8) as f64, rd::<f32>(ctl + 0x1d4) as f64]);
        let goes = [goes[0] * per[0], goes[1] * per[1]];
        let fast = goes[0].hypot(goes[1]);
        if !(0.3..20.0).contains(&reach) || !(fast > 0.0) || !(limits[0] <= limits[1]) {
            return Way::NONE;
        }
        // (As far as the hand may have it until the picture is made: what it does in a twentieth of a second.)
        let far = (0.05 * (speed[0] * per[0]).hypot(speed[1] * per[1])).clamp(LEAST, 0.5);
        let minds = rd::<u64>(ctx + 0x10) != 0 && rd::<u8>(ctx + 0x75) & 0x80 != 0;
        let ask = |s: f64| -> [f64; 3] {
            let right = goes[0] / fast * far * s;
            let lower = (down + goes[1] / fast * far * s).clamp(limits[0].min(down), limits[1].max(down)) - down;
            // (In the game's own world turning to the right makes the camera's angle about the upright larger, and looking down raises it.)
            let (sin, cos) = right.sin_cos();
            let flat = from[0].hypot(from[2]).max(1e-6);
            let up = from[1].atan2(flat) + lower;
            let out = reach * up.cos() / flat;
            let to = [about[0] + (from[0] * cos + from[2] * sin) * out, about[1] + reach * up.sin(), about[2] + (from[2] * cos - from[0] * sin) * out];
            [right, lower, if minds { free(ctx, start, to) } else { 1.0 }]
        };
        // How far on the way, and what is there. (Where it is now it stands right.)
        let mut l: Vec<(f64, [f64; 3])> = vec![(-0.5, ask(-0.5)), (0.0, [0.0, 0.0, 1.0])];
        let n = (far / LEAST).ceil().clamp(1.0, 3.0);
        l.extend((1..=n as usize).map(|k| k as f64 / n).map(|s| (s, ask(s))));
        // (A corner is somewhere between a place where all is free and one where it isn't.)
        while l.len() < WAYS {
            let Some((i, _)) = l.windows(2).map(|w| (w[1].1[2] - w[0].1[2]).abs() * reach).enumerate().filter(|(i, d)| *d > 0.3 && (l[i + 1].0 - l[*i].0) * far > 0.03).max_by(|a, b| a.1.total_cmp(&b.1)) else { break };
            let s = (l[i].0 + l[i + 1].0) / 2.0;
            l.insert(i + 1, (s, ask(s)));
        }
        let mut way = Way { start: [-start[0], start[1], start[2]], n: l.len(), ..Way::NONE };
        l.iter().enumerate().for_each(|(i, p)| way.at[i] = p.1);
        way
    }
}
/// So far (radians) it is asked at least, and as far apart at most where the hand is slow enough for three questions.
const LEAST: f64 = 0.09;

/// A place as the game's vector code takes it.
#[repr(C, align(16))]
struct Aligned([f32; 4]);

/// The game's camera has done its step: what it is now, and how much of the mouse is in it.
extern "sysv64" fn camera_step(dt: f32, rig: u64, player: u64, world: u64, how: u32) {
    FREE.store(false, Relaxed);
    if let Some(f) = own::camera_step() {
        f(dt, rig, player, world, how);
    }
    // SAFETY: the game's camera, on the thread that just worked it out: the rig's matrix (rows: to its right, up, ahead, where it stands), its kind, its two controllers.
    let u = unsafe {
        let m: [[f32; 4]; 4] = rd(rig + 0x10);
        // (The renderer's x goes the other way: `jitter::Cam`.)
        let eye: Rows = std::array::from_fn(|r| std::array::from_fn(|c| if r == 0 { -m[c][0] } else { m[c][r] }));
        let kind: u32 = rd(rig + 0x84);
        let aims = kind == 2;
        let ctl: u64 = rd(rig + if aims { 0x68 } else { 0x60 });
        let f = |a: u64| rd::<f32>(ctl + a) as f64;
        let (about, down, limits, speed) = if aims {
            let zoom = Some(f(0x50) / f(0x114)).filter(|z| z.is_finite() && *z > 0.0 && *z <= 4.0).unwrap_or(1.0);
            ([-f(0x90), f(0x94) + 1.35, f(0x98)], f(0x124), [f(0xd4).to_radians(), f(0xd0).to_radians()], f(0xe0) * zoom)
        } else {
            ([-f(0xd0), f(0xd4), f(0xd8)], f(0x130), [f(0x1d8), f(0x1d4)], f(0x1f0))
        };
        let per = per_count(speed as f32);
        // (Counts nobody has taken yet wait beside the total.)
        let has = {
            let m = MOUSE.lock();
            let left = [&crate::host::window::MOUSE_DX, &crate::host::window::MOUSE_DY].map(|x| x.load(Relaxed));
            std::array::from_fn(|k| (m.total[k] - left[k]) as f64)
        };
        let free = ctl != 0 && matches!(kind, 0 | 2) && FREE.load(Relaxed) && crate::input::camera_takes_the_mouse() && limits[0] <= limits[1];
        let way = if aims { Way::NONE } else { TURNS.lock().way };
        Update { eye, about, has, per, free, down, limits, way, placed: [[0.0; 3]; PLACES], places: 0 }
    };
    crate::render::eyes::note(|t| format!("u {t:.3} {} {} {} {:.4} {:.4} {} {:.3}", u.free as u8, u.has[0], u.has[1], u.eye[0][2].atan2(u.eye[2][2]).to_degrees(), u.down.to_degrees(), u.way.n, u.way.at[..u.way.n].iter().map(|p| p[2]).fold(1.0, f64::min)));
    let mut t = TURNS.lock();
    if t.updates.len() == 16 {
        t.updates.pop_front();
    }
    t.updates.push_back(u);
}

/// A place on the game's own screen of 1280 by 720: the bits of four numbers, two in each of the registers whole numbers come back in, as this function gives them. (Taken for one of the wide registers at first,
/// every enemy's bar stood in the picture's corner: run 20261229-133942.)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Placed([u32; 4]);

/// Where on that screen the game puts a mark for something `at` (its place before the camera: to the right, up, ahead): an enemy's bar, the mark on the one locked on to, the number of a blow, a name. Noted with
/// the camera's last update.
extern "sysv64" fn mark_placed(camera: u64, at: u64) -> Placed {
    let Some(f) = own::mark_placed() else { return Placed::default() };
    let on = f(camera, at);
    // SAFETY: the game's own place before the camera.
    let ahead: f32 = unsafe { rd(at + 8) };
    PLACED.store(crate::log::elapsed_ms() as u64, Relaxed);
    let mut t = TURNS.lock();
    if let Some(u) = t.updates.back_mut().filter(|u| u.places < PLACES && ahead > 0.0) {
        u.placed[u.places] = [f32::from_bits(on.0[0]) / 640.0 - 1.0, 1.0 - f32::from_bits(on.0[1]) / 360.0, ahead];
        u.places += 1;
    }
    on
}
/// When the last of them was (ms).
static PLACED: AtomicU64 = AtomicU64::new(0);

/// Whether something in the interface hangs on the world while the view is turned: it has to go along, with pictures in between or without.
pub fn hangs() -> bool {
    let now = crate::log::elapsed_ms() as u64;
    ON.load(Relaxed) && PLACED.load(Relaxed) + 500 > now && MOUSE.lock().past.back().is_some_and(|p| p.0.elapsed() < Duration::from_secs(5))
}

/// The last update whose camera this is. (Another one, as a cutscene's, is of none.)
fn whose(t: &Turns, eye: &Rows) -> Option<Update> {
    let off = |u: &Update| (0..3).flat_map(|r| (0..3).map(move |c| (r, c))).map(|(r, c)| (u.eye[r][c] - eye[r][c]).abs()).fold(0f32, f32::max);
    // (Its shakes move it by a hand's breadth.)
    let far = |u: &Update| (0..3).map(|r| (u.eye[r][3] - eye[r][3]).powi(2)).sum::<f32>().sqrt();
    t.updates.iter().rev().find(|u| off(u) < 2e-4 && far(u) < 0.5).copied()
}

/// In front of the engine's own work on a view (0xa0ccb0): its camera, a copy on the caller's stack for this frame alone (from +8 on: to its right, up, behind it, where it stands).
extern "sysv64" fn view_made(renderer: u64, camera: u64, view: u64) {
    // SAFETY: that copy, on this thread.
    let c: [[f32; 3]; 4] = unsafe { rd(camera + 8) };
    let eye: Rows = std::array::from_fn(|r| [c[0][r], c[1][r], -c[2][r], c[3][r]]);
    let now = Instant::now();
    let mut said = None;
    {
        let mut g = TURNS.lock();
        let t = &mut *g;
        if let Some(u) = whose(t, &eye) {
            let mut v = View { number: u64::MAX, of: u, has: u.has, game: eye, eye, had: None };
            if u.free && ON.load(Relaxed) {
                let (waits, each) = crate::latency::waits().unwrap_or((0.02, 0.0));
                let (moment, at) = t.clock.of(now, waits, each);
                let hand = MOUSE.lock().at(moment, now);
                let turn = u.by(std::array::from_fn(|k| hand[k] - u.has[k]), u.down, &u.way);
                let n = turned(&eye, u.about, u.way.start, &turn);
                // (What of the hand is in it: less where it can't go all the way.)
                v.has = std::array::from_fn(|k| u.has[k] + if u.per[k] != 0.0 { turn.view[k] / u.per[k] } else { 0.0 });
                (v.eye, v.had) = (n, Some((moment, now)));
                said = Some((moment, at));
                if turn.view != [0.0; 2] {
                    COUNTS[0].fetch_add(1, Relaxed);
                    COUNTS[2].fetch_add((turn.eye != turn.view) as u64, Relaxed);
                    COUNTS[3].fetch_add((turn.part < 1.0) as u64, Relaxed);
                    let new: [[f32; 3]; 4] = std::array::from_fn(|c| std::array::from_fn(|r| if c == 2 { -n[r][c] } else { n[r][c] }));
                    // SAFETY: as above.
                    unsafe { wr(camera + 8, new) };
                }
            }
            let hand = t.views.back().map_or(0.0, |l| (0..2).map(|k| ((v.has[k] - l.has[k]) * u.per[k]).powi(2)).sum::<f64>().sqrt().to_degrees());
            HAND.store((hand as f32).to_bits(), Relaxed);
            if t.views.len() == 32 {
                t.views.pop_front();
            }
            t.views.push_back(v);
        }
    }
    crate::render::eyes::note(|t| match said {
        Some((m, at)) => format!("v {t:.3} {:.3} {:.3}", t - now.duration_since(m.min(now)).as_secs_f64() * 1e3 + m.saturating_duration_since(now).as_secs_f64() * 1e3, t + at.saturating_duration_since(now).as_secs_f64() * 1e3),
        None => format!("v {t:.3} 0 0"),
    });
    if let Some(f) = own::view_made() {
        f(renderer, camera, view);
    }
}

/// The view just made is number `n` of the engine's (`jitter`), if it stands there. How far the mouse turned it from the one before, in degrees.
pub fn numbered(n: u64, at: [f32; 3]) -> f32 {
    let mut t = TURNS.lock();
    let Some(v) = t.views.back_mut().filter(|v| v.number == u64::MAX && (0..3).all(|r| (v.eye[r][3] - at[r]).abs() < 0.5)) else { return 0.0 };
    v.number = n;
    f32::from_bits(HAND.load(Relaxed))
}

/// (Tests.) The moment of the hand that the last view from this place has.
pub fn had(at: [f32; 3]) -> Option<Instant> {
    TURNS.lock().views.iter().rev().find(|v| (0..3).all(|r| (v.eye[r][3] - at[r]).abs() < 1e-3))?.had.map(|h| h.0)
}

/// View `n`, if it is one of the game's own camera.
pub fn view(n: u64) -> Option<View> {
    TURNS.lock().views.iter().rev().find(|v| v.number == n).copied()
}

/// A picture `part` of the way from view `a` to `b`, whose camera between the two is `eye`: turned to where the hand was in the moment that lies there between those of the two. That moment.
/// (By what was known of the hand as long before that as for the two. More is known by now. But where it gathers speed they are a little behind it and where it slows down ahead, and a picture between that was right
/// made every other step too long: runs of 2026-12-29.)
pub fn late(a: &View, b: &View, part: f32, eye: &Rows) -> Option<(Rows, Instant)> {
    if !(a.of.free && b.of.free && ON.load(Relaxed)) {
        return None;
    }
    let (from, to) = a.had.zip(b.had)?;
    let between = |from: Instant, to: Instant| from + to.saturating_duration_since(from).mul_f32(part);
    let (moment, known) = (between(from.0, to.0), between(from.1, to.1));
    let hand = MOUSE.lock().at(moment, known);
    let f = part as f64;
    // (The camera between the two has this much of it.)
    let has: [f64; 2] = std::array::from_fn(|k| a.has[k] + (b.has[k] - a.has[k]) * f);
    let (u, down) = (&b.of, a.of.down + (a.has[1] - a.of.has[1]) * a.of.per[1]);
    let down = down + (b.of.down + (b.has[1] - b.of.has[1]) * b.of.per[1] - down) * f;
    let turn = u.by(std::array::from_fn(|k| hand[k] - has[k]), down, &Way::NONE);
    let about: [f64; 3] = std::array::from_fn(|r| a.of.about[r] + (b.of.about[r] - a.of.about[r]) * f);
    COUNTS[1].fetch_add(1, Relaxed);
    Some((turned(eye, about, about, &turn), moment))
}

/// `turn on|off`, `turn ahead <ms>` (tests).
pub fn command(what: Option<&str>, n: Option<&str>) -> Result<(), String> {
    match (what, n.and_then(|n| n.parse::<f64>().ok())) {
        (Some("on"), _) => ON.store(true, Relaxed),
        (Some("off"), _) => ON.store(false, Relaxed),
        (Some("ahead"), Some(ms)) => AHEAD.store((ms * 1e3).clamp(0.0, 20e3) as u32, Relaxed),
        (Some("ahead"), None) => AHEAD.store(u32::MAX, Relaxed),
        _ => return Err("turn on | off | ahead [<ms>]".into()),
    }
    Ok(())
}

pub fn status() -> String {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    if c(0) + c(1) == 0 {
        return String::new();
    }
    let ago = TURNS.lock().clock.ago;
    format!("    the view and the hand: {} views and {} pictures between turned to where it is, {:.1} ms before they are shown; the eye couldn't follow all the way in {} and had to come nearer in {}, the camera's physics asked {} times, {:.1} us each\n", c(0), c(1), ago * 1e3, c(2), c(3), c(4), c(5) as f64 / 1e3 / c(4).max(1) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eye(yaw: f32, about: [f64; 3], far: f64) -> Rows {
        let (s, c) = yaw.to_radians().sin_cos();
        // (To its right, up, ahead; it looks at `about` from `far` away.)
        let m: Rows = [[-c, 0.0, s, 0.0], [0.0, 1.0, 0.0, 0.0], [s, 0.0, c, 0.0]];
        let mut m = m;
        (0..3).for_each(|r| m[r][3] = (about[r] - far * m[r][2] as f64) as f32);
        m
    }

    /// Four numbers in the two registers for whole ones, as the game's own function gives them (`mov rax`, `mov rdx`).
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn a_place_comes_back_in_the_registers_for_whole_numbers() {
        #[unsafe(naked)]
        extern "sysv64" fn game(_: u64, _: u64) -> Placed {
            std::arch::naked_asm!("mov eax, 0x3F800000", "mov rcx, 0x40000000", "shl rcx, 32", "or rax, rcx", "mov edx, 0x40400000", "ret")
        }
        assert_eq!(game(0, 0).0.map(f32::from_bits), [1.0, 2.0, 3.0, 0.0]);
    }

    #[test]
    fn the_eye_goes_around_what_it_looks_at() {
        let about = [3.0, 1.5, -7.0];
        let e = eye(30.0, about, 4.0);
        let far = |n: &Rows, p: [f64; 3]| (0..3).map(|r| (n[r][3] as f64 - p[r]).powi(2)).sum::<f64>().sqrt();
        for by in [[0.1, 0.0], [-0.3, 0.0], [0.0, 0.2], [0.15, -0.1]] {
            let n = turned(&e, about, about, &Turn { view: by, eye: by, part: 1.0 });
            // It still looks at the same place, from as far.
            let long = far(&n, about);
            assert!((long - 4.0).abs() < 1e-3 && (0..3).all(|r| ((about[r] - n[r][3] as f64) / long - n[r][2] as f64).abs() < 1e-4), "{n:?}");
            // From nearer, where a wall is in its way: it still looks there.
            let n = turned(&e, about, about, &Turn { view: by, eye: by, part: 0.4 });
            assert!((far(&n, about) - 1.6).abs() < 1e-3 && (0..3).all(|r| ((about[r] - n[r][3] as f64) / 1.6 - n[r][2] as f64).abs() < 1e-3));
        }
        // The eye goes along as far as it may, the rest is the view's by itself.
        let n = turned(&e, about, about, &Turn { view: [0.1, 0.0], eye: [0.025, 0.0], part: 1.0 });
        assert!((far(&n, [e[0][3] as f64, e[1][3] as f64, e[2][3] as f64]) - 0.1).abs() < 1e-3);
        // To the right is to its right.
        assert!((0..3).map(|r| n[r][2] * e[r][0]).sum::<f32>() > 0.05);
    }

    #[test]
    fn no_further_than_it_looks_up_and_down_and_can_follow() {
        let about = [0.0; 3];
        let mut u = Update { eye: eye(0.0, about, 4.0), about, has: [0.0; 2], per: [0.001, 0.001], free: true, down: 0.5, limits: [-0.6, 0.55], way: Way::NONE, placed: [[0.0; 3]; PLACES], places: 0 };
        let by = |u: &Update, a: f64, b: f64| u.by([a, b], 0.5, &u.way);
        // The lowest look; the other way it is free.
        assert!((by(&u, 0.0, 100.0).view[1] - 0.05).abs() < 1e-9 && (by(&u, 0.0, -80.0).view[1] + 0.08).abs() < 1e-9);
        // Nobody has looked: the eye goes along by a hand's breadth, the view a swing further.
        let t = by(&u, -900.0, 0.0);
        assert!((t.eye[0] + ASIDE / 4.0).abs() < 1e-6 && (t.view[0] + ASIDE / 4.0 + SWING).abs() < 1e-6 && t.part == 1.0, "{t:?}");
        // To the right somebody has, and a corner stands there.
        let l = [[-0.1, 0.0, 1.0], [0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.12, 0.0, 0.4], [0.2, 0.0, 0.4]];
        u.way = Way { n: l.len(), ..Way::NONE };
        l.iter().enumerate().for_each(|(i, p)| u.way.at[i] = *p);
        let at = |a: f64| by(&u, a, 0.0);
        assert!(at(50.0).part == 1.0 && (at(110.0).part - 0.7).abs() < 1e-9 && (at(150.0).part - 0.4).abs() < 1e-9);
        assert!([-90.0, 50.0, 150.0, 200.0].iter().all(|a| at(*a).eye == at(*a).view && (at(*a).view[0] - a / 1e3).abs() < 1e-9));
        assert!((at(900.0).eye[0] - 0.2 - ASIDE / 4.0).abs() < 1e-6 && (at(900.0).part - 0.4).abs() < 1e-9);
    }

    #[test]
    fn uneven_frames_have_the_hand_evenly() {
        let start = Instant::now();
        let ms = |x: f64| start + Duration::from_secs_f64(x / 1e3);
        let of = |t: Instant| (t - start).as_secs_f64() * 1e3;
        let mut c = Clock { ago: 0.0, last: None };
        // A frame every 20 ms, turned up to 3 ms sooner or later than 26 before it is shown; one between each two.
        let mut had: Vec<(f64, f64)> = Vec::new();
        for f in 0..200 {
            let at = 1000.0 + 20.0 * f as f64;
            let now = at - 26.0 + (f * 7 % 5) as f64 * 1.5 - 3.0;
            if f > 0 {
                let (a, b) = (had[had.len() - 1].1, of(c.of(ms(now), 0.026, 0.020).0));
                had.extend([(at - 10.0, (a + b) / 2.0), (at, b)]);
            } else {
                had.push((at, of(c.of(ms(now), 0.026, 0.020).0)));
            }
        }
        had.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert!(had.windows(2).all(|w| w[1].1 >= w[0].1));
        let steps: Vec<f64> = had[200..].windows(2).map(|w| w[1].1 - w[0].1).collect();
        assert!(steps.iter().all(|s| (s - 10.0).abs() < 2.0), "{steps:?}");
        // As old as the wait less what the hand is taken to go on for: 4 ms and up to 5 of what is beyond 19.
        assert!((had[300].0 - had[300].1 - 17.0).abs() < 2.0 && ahead(0.015) == 0.004 && (ahead(0.040) - 0.009).abs() < 1e-9, "{:?}", had[300]);
        // It stood still for a while: counted anew.
        let (t, at) = c.of(ms(9000.0), 0.018, 0.010);
        assert!((of(at) - 9018.0).abs() < 1e-3 && (of(t) - 9004.0).abs() < 1e-3, "{} {}", of(t), of(at));
    }

    #[test]
    fn the_hand_between_two_words_and_a_little_later() {
        let t = Instant::now();
        let us = |x: u64| t + Duration::from_micros(x);
        let m = Mouse { total: [160, 0], past: (0..=40).map(|k| (us(1000 * k), [4 * k as i64, 0])).collect() };
        assert_eq!((m.at(us(5500), us(40_000))[0], m.at(us(0), us(40_000))[0]), (22.0, 0.0));
        assert!((m.at(us(45_000), us(40_000))[0] - 180.0).abs() < 1e-6);
        // By what was known at 30 ms alone; and by its last word, half a millisecond after that.
        assert!((m.at(us(35_000), us(30_000))[0] - 140.0).abs() < 1e-6 && (m.at(us(45_000), us(40_500))[0] - 180.0).abs() < 1.5);
        assert!((m.speed(us(40_000))[0] - 3200.0).abs() < 1000.0);
        // One that slows down: where it comes to, not beyond.
        let stops = Mouse { total: [0, 0], past: (0..=40).map(|k| (us(1000 * k), [(100.0 * (1.0 - (1.0 - k as f64 / 50.0).powi(2))) as i64, 0])).collect() };
        assert!((stops.at(us(50_000), us(40_000))[0] - 100.0).abs() < 2.5, "{}", stops.at(us(50_000), us(40_000))[0]);
        // A mouse that speaks 125 times a second: between two of its words the hand goes on all the same, and rests once two of them are overdue.
        let slow = Mouse { total: [400, 0], past: (0..=10).map(|k| (us(8000 * k), [40 * k as i64, 0])).collect() };
        for known in [80_000, 83_000, 87_000] {
            assert!((slow.at(us(known + 10_000), us(known))[0] - 5.0 * (known + 10_000) as f64 / 1e3).abs() < 1.0, "{known}");
        }
        assert_eq!(slow.at(us(110_000), us(101_000))[0], 400.0);
    }
}
