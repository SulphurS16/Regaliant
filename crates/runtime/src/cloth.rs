//! Cloth (capes, skirts, hoods, flags), at the console's pace at any frame rate.
//!
//! The game has Havok's cloth library (2019.1) work them out, one step a frame for all of them (`PhysicsManager::ClothThreadedStep` 0xbdf820, started by 0xbdd620). The
//! library is told how long a step is, and speeds, weight and damping follow that. What holds a cloth together doesn't: links, bends, the limits of how far a point may
//! stray, friction are applied once a step, however short it is. With three times as many steps a cape is three times as stiff, swings less far and trembles.
//!
//! So a cloth takes the console's steps here, one every sixtieth of a second, whatever the frame rate. In between, each frame works out the step under way from where the
//! last one left off, and shows as much of the way there as has gone by. What drives the cloth is the body of that very frame: its fixed points, the shape it hangs by and
//! the bodies it rests on are taken further, to where they will be when the step ends if they go on like this. Then the way there is straight, nothing lags behind the body,
//! a cloth at rest stands still, and at the end of each step it is where the console would have it. Each frame costs one step of the library, as before.
//!
//! From another port of the owner's (`cloth.rs`, 2026-12-20 to 23, for the library's 2014 version), its places in memory found anew here (docs/native/ENGINE.md). New here:
//! a cloth that is taken along with the body (`transfer motion`), and the points the body holds, which this version leads from where they were to where they are itself.

use crate::own::{base, rd};
use parking_lot::{Mutex, RwLock};
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};

crate::own::own! {
    start(also): 0xbdd620, fn(f32, u64), start;
    prepare(also): 0x1bfdda0, fn(u64, u64), prepare;
    simulate(also): 0x1bfc4e0, fn(u64, u64), simulate;
    drive(also): 0x1a9c940, fn(f32, u64, u64, u64, u32), drive;
}
/// What a range around a shape and a transition to one do each step (`hclLocalRangeConstraintSet`'s and `hclTransitionConstraintSet`'s, the eighth of their tables), and the lists a cloth keeps of the bone it is taken along by
/// (which transforms, which of them) and of the bones its bodies hang on (which transforms, their numbers).
const RANGE: [u64; 2] = [0x1b68af0, 0x1aa67b0];
const ALONG: u64 = 0x1a9a1f0;
const BODIES: u64 = 0x1a9b420;

/// A step of the console's, in seconds.
const STEP: f32 = 1.0 / 60.0;
/// Frames that last as long as this are a step each, as long as they are, but never longer than the console's slow mode has them.
const LONG: f32 = STEP * 0.75;
const MOST: f32 = 1.0 / 30.0;

/// Three numbers, as the library keeps them: the fourth means nothing, and often isn't even a number.
type Place = [f32; 4];
fn add(a: Place, b: Place) -> Place {
    std::array::from_fn(|k| a[k] + b[k])
}
fn sub(a: Place, b: Place) -> Place {
    std::array::from_fn(|k| a[k] - b[k])
}
fn times(a: Place, n: f32) -> Place {
    std::array::from_fn(|k| a[k] * n)
}
/// Whether two are the same, to the bit.
fn same(a: &Place, b: &Place) -> bool {
    (0..3).fold(0, |d, k| d | (a[k].to_bits() ^ b[k].to_bits())) == 0
}
fn all_same(a: &[Place], b: &[Place]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
}

/// A cloth: how the last whole step left it, and how far the one under way is.
#[derive(Default)]
struct Cloth {
    /// Where its points are and were a step of the solver before, and their normals.
    at: Vec<Place>,
    before: Vec<Place>,
    normals: Vec<Place>,
    /// How long the solver's steps were, and the damping that goes with that.
    paces: [f32; 2],
    /// The bodies it rests on.
    colliders: Vec<[f32; 16]>,
    /// Where the bone was that it is taken along by.
    along: [f32; 16],
    /// The shapes it hangs by.
    shapes: Vec<Shape>,
    /// How long ago that was; what is gone of the step under way with this frame.
    since: f32,
    share: f32,
    /// How far the body went in the last whole step, and has come since (metres).
    way: f32,
    come: f32,
    /// What the last frame left in the game's memory. (Something else there: the game has put the cloth elsewhere.)
    left: Vec<Place>,
    /// The points the body holds, and where, in this frame.
    held: Vec<(usize, Place)>,
    /// The frame it was stepped in last, and whether this one's step has begun from the last whole one.
    frame: u32,
    begun: bool,
    /// (For the measurements: how often it began anew, of so many.)
    anew: [u32; 2],
    /// How far its points lay from the first one at most (`thrown`).
    size: f64,
}

static CLOTHS: RwLock<Option<HashMap<u64, Arc<Mutex<Cloth>>>>> = RwLock::new(None);
static FRAME: AtomicU32 = AtomicU32::new(0);
static OFF: AtomicBool = AtomicBool::new(false);
/// (For tests, `cloth without <bits>`: 1 shapes aren't taken further, 2 held points aren't, 4 bodies have the whole step's time, 8 what a cloth is taken along by isn't; 16 the fourth numbers.)
static WITHOUT: AtomicU32 = AtomicU32::new(0);
/// Steps that went on from the last one; those that began anew: switched off, not stepped in the last frame, another cloth in its place, its points put elsewhere.
static WHY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Points that came out of the library as no numbers, and how many steps it did.
static BROKEN: AtomicU32 = AtomicU32::new(0);
static STEPS: AtomicU64 = AtomicU64::new(0);
thread_local! {
    /// What is gone of the step under way: the way of the bodies that a cloth rests on is that much of theirs in the whole step.
    static SHARE: Cell<f32> = const { Cell::new(1.0) };
    /// Which of them hang on the bone that has been taken further already (a bit each), and how many were sent on their way.
    static AHEAD: Cell<(u64, u32)> = const { Cell::new((0, 0)) };
}
/// How long this frame is, as the engine says it when it starts the cloth.
static SECONDS: AtomicU32 = AtomicU32::new(0);

/// The engine starts this frame's step of all cloth: so many seconds, the physics' manager.
extern "sysv64" fn start(seconds: f32, manager: u64) {
    SECONDS.store(seconds.to_bits(), Relaxed);
    frame();
    if let Some(f) = own::start() {
        f(seconds, manager);
    }
}
/// (Cloths that aren't there any more are forgotten now and then.)
fn frame() {
    let f = FRAME.fetch_add(1, Relaxed) + 1;
    if f % 1024 == 0 {
        if let Some(all) = CLOTHS.write().as_mut() {
            all.retain(|_, c| c.try_lock().is_none_or(|c| f.wrapping_sub(c.frame) < 1024));
        }
    }
}
fn cloth(at: u64) -> Arc<Mutex<Cloth>> {
    if let Some(c) = CLOTHS.read().as_ref().and_then(|all| all.get(&at)) {
        return c.clone();
    }
    CLOTHS.write().get_or_insert_default().entry(at).or_default().clone()
}

/// The library's cloth (`hclSimClothInstance`) that an operator works on.
unsafe fn of(operator: u64, instance: u64) -> u64 {
    unsafe { rd(rd::<u64>(instance + 0x40) + rd::<i32>(operator + 0x48) as i64 as u64 * 8) }
}
/// Its points, where they were, their normals.
unsafe fn places(cloth: u64) -> [&'static mut [Place]; 3] {
    [(0x20, 0x28), (0x30, 0x38), (0x40, 0x48)].map(|(at, n)| unsafe {
        let (p, n) = (rd::<u64>(cloth + at) as *mut Place, rd::<u32>(cloth + n) as usize);
        if p.is_null() { &mut [][..] } else { std::slice::from_raw_parts_mut(p, n) }
    })
}
/// The same by another name, where one is called `places`.
unsafe fn places_of(cloth: u64) -> [&'static mut [Place]; 3] {
    unsafe { places(cloth) }
}
/// Whether the body holds point `i`: it has no mass of its own.
unsafe fn held(cloth: u64, i: usize) -> bool {
    unsafe { rd::<f32>(rd::<u64>(rd::<u64>(cloth + 0x18) + 0x40) + i as u64 * 16 + 4) == 0.0 }
}
/// How long the solver's steps were last, and the damping for that.
unsafe fn paces(cloth: u64) -> *mut [f32; 2] {
    (cloth + 0x50) as *mut [f32; 2]
}
/// The transforms of the bodies it rests on.
unsafe fn colliders(cloth: u64) -> impl ExactSizeIterator<Item = *mut [f32; 16]> {
    let (l, n) = unsafe { (rd::<u64>(cloth + 0x168), rd::<u32>(cloth + 0x170)) };
    (0..n).map(move |i| unsafe { (rd::<u64>(l + i as u64 * 8) + 0x20) as *mut [f32; 16] })
}
/// The buffers with the shapes around which its points may stray only so far (each once).
unsafe fn shapes(instance: u64, cloth: u64, mut each: impl FnMut(u64)) {
    unsafe {
        let data = rd::<u64>(cloth + 0x18);
        let (sets, buffers) = (rd::<u64>(data + 0x88), rd::<u64>(instance + 0x20));
        let (mut seen, mut n) = ([0u64; 8], 0);
        for i in 0..rd::<u32>(data + 0x90) as u64 {
            let set = rd::<u64>(sets + i * 8);
            if RANGE.contains(&rd::<u64>(rd::<u64>(set) + 0x38).wrapping_sub(base())) {
                let b = rd::<u64>(buffers + rd::<i32>(rd::<u64>(buffers + rd::<i32>(set + 0x48) as u64 * 8) + 0x110) as u64 * 8);
                if n < seen.len() && !seen[..n].contains(&b) {
                    (seen[n], n) = (b, n + 1);
                    each(b);
                }
            }
        }
    }
}

/// Which of its bones a cloth is taken along by: its place among the transforms, and which of the cloth's bodies hang on the same one (a bit each). None: by none.
unsafe fn along(instance: u64, cloth: u64) -> Option<(*mut [f32; 16], u64)> {
    unsafe {
        if rd::<u8>(cloth + 0x248) == 0 {
            return None;
        }
        let list = |f: u64| -> u64 { std::mem::transmute::<u64, extern "sysv64" fn(u64) -> u64>(base() + f)(cloth) };
        let (a, b) = (list(ALONG), list(BODIES));
        let (set, bone) = (rd::<i32>(a), rd::<i32>(a + 4));
        let at = rd::<u64>(rd::<u64>(rd::<u64>(instance + 0x30) + set as i64 as u64 * 8) + 0x18) + bone as i64 as u64 * 0x40;
        let mut same = 0;
        if rd::<i32>(b) == set {
            for i in 0..rd::<u32>(cloth + 0x170).min(64) as u64 {
                same |= ((rd::<i32>(rd::<u64>(b + 8) + i * 4) == bone) as u64) << i;
            }
        }
        Some((at as *mut [f32; 16], same))
    }
}
/// A bone where it will be when it goes on for `on` times the way it came from `was`: its axes stay at right angles and as long as they are.
fn further(was: &[f32; 16], now: &[f32; 16], on: f32) -> [f32; 16] {
    let mut o: [f32; 16] = std::array::from_fn(|i| now[i] + (now[i] - was[i]) * on);
    let axis = |m: &[f32; 16], k: usize| [m[k * 4], m[k * 4 + 1], m[k * 4 + 2]];
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mut done: Vec<[f32; 3]> = vec![];
    for k in 0..3 {
        let mut v = axis(&o, k);
        for d in &done {
            let n = dot(v, *d);
            v = std::array::from_fn(|i| v[i] - d[i] * n);
        }
        let (l, want) = (dot(v, v).sqrt(), dot(axis(now, k), axis(now, k)).sqrt());
        if !(l > want * 0.5) || dot(axis(was, k), axis(now, k)) < want * want * 0.5 {
            return *now; // (It turned too far to say where it goes.)
        }
        let v = v.map(|x| x / l);
        done.push(v);
        (0..3).for_each(|i| o[k * 4 + i] = v[i] * want);
    }
    o
}

/// A shape that a cloth hangs by: a buffer of the library's whose points the body's bones have just placed.
#[derive(Default)]
struct Shape {
    buffer: u64,
    /// Where in the world its points were when the last whole step ended, and are when this one does.
    was: Vec<Place>,
    end: Vec<Place>,
    /// Its own numbers, while others stand in the buffer.
    own: Vec<[f32; 3]>,
}
/// A buffer's points: each `step` bytes three numbers, placed in the world by the matrix at +0x90.
struct Points {
    at: u64,
    n: usize,
    step: u64,
    m: [Place; 4],
}
impl Points {
    unsafe fn of(b: u64) -> Points {
        unsafe { Points { at: rd(b + 0x18), n: rd::<u32>(b + 0x20) as usize, step: rd::<u8>(b + 0x24) as u64, m: rd(b + 0x90) } }
    }
    unsafe fn point(&self, i: usize) -> *mut [f32; 3] {
        (self.at + i as u64 * self.step) as *mut [f32; 3]
    }
    fn world(&self, p: [f32; 3]) -> Place {
        add(add(times(self.m[0], p[0]), times(self.m[1], p[1])), add(times(self.m[2], p[2]), self.m[3]))
    }
    /// The way back, for directions: the three columns of the inverse.
    fn back(&self) -> Option<[Place; 3]> {
        let [a, b, c] = [0, 1, 2].map(|i| [self.m[i][0], self.m[i][1], self.m[i][2]]);
        let cross = |u: [f32; 3], v: [f32; 3]| [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let (x, y, z) = (cross(b, c), cross(c, a), cross(a, b));
        let d = a[0] * x[0] + a[1] * x[1] + a[2] * x[2];
        (d.abs() > 1e-12).then(|| [0, 1, 2].map(|k| [x[k] / d, y[k] / d, z[k] / d, 0.0]))
    }
}
impl Shape {
    /// How far it has come since the last whole step, on the mean of a few of its points.
    unsafe fn come(&self) -> f32 {
        unsafe {
            let p = Points::of(self.buffer);
            if p.n == 0 || p.n != self.was.len() {
                return 0.0;
            }
            let each = p.n.div_ceil(8);
            let l = (0..p.n).step_by(each).map(|i| far(sub(p.world(p.point(i).read_unaligned()), self.was[i])) as f32);
            let n = p.n.div_ceil(each) as f32;
            l.sum::<f32>() / n
        }
    }
    /// Where its points are now is where the next step begins.
    unsafe fn begin(&mut self) {
        unsafe {
            let p = Points::of(self.buffer);
            self.was.clear();
            self.was.extend((0..p.n).map(|i| p.world(p.point(i).read_unaligned())));
        }
    }
    /// Puts its points where they will be when the step ends: `on` times as much further as they have come since it began. False: it is
    /// another shape than then.
    unsafe fn further(&mut self, on: f32) -> bool {
        unsafe {
            let p = Points::of(self.buffer);
            let Some(back) = p.back().filter(|_| p.n == self.was.len()) else { return false };
            self.own.clear();
            self.end.clear();
            for (i, &was) in self.was.iter().enumerate() {
                let o = p.point(i).read_unaligned();
                let now = p.world(o);
                let d = times(sub(now, was), on);
                self.own.push(o);
                self.end.push(add(now, d));
                let l = add(add(times(back[0], d[0]), times(back[1], d[1])), times(back[2], d[2]));
                p.point(i).write_unaligned([o[0] + l[0], o[1] + l[1], o[2] + l[2]]);
            }
            true
        }
    }
    unsafe fn put_back(&self) {
        unsafe {
            let p = Points::of(self.buffer);
            self.own.iter().enumerate().for_each(|(i, o)| p.point(i).write_unaligned(*o));
        }
    }
}

/// How the game has moved a cloth since its last step, where it moved all of its points alike: it takes a cloth along to where the body is by the time the frame is drawn, and back
/// before the next step, which leaves a hundredth of a millimetre or so. None: it has put it elsewhere, each point its own way.
fn carried(now: &[Place], left: &[Place]) -> Option<Place> {
    let d = times(now.iter().zip(left).fold([0.0; 4], |d, (a, b)| add(d, sub(*a, *b))), 1.0 / now.len().max(1) as f32);
    let near = |a: &Place, b: &Place| (0..3).all(|k| (a[k] - b[k] - d[k]).abs() < 1e-4);
    now.iter().zip(left).all(|(a, b)| near(a, b)).then_some([d[0], d[1], d[2], 0.0])
}

/// So much of a step is taken as gone when the body has come so far (`come`) in a share of it, after a last step of `way`: the time's share, but never so little that the body
/// would go more than twice as far as in the last step and a third of a metre (ten metres a second from standing). What drives a cloth is stretched to the step's end by it: where
/// other programs hold the PC up, a frame of a thousandth of a second follows one of a twentieth, the way it shows was not gone in that thousandth, and stretched thirty times it
/// tore a skirt apart: points at infinity, one picture of giant triangles (seen once, 2026-12-23; the frames' lengths then even gave shares under nothing).
fn gone(share: f32, come: f32, way: f32) -> f32 {
    share.max((come / (2.0 * way + 0.33)).min(1.0)).max(0.02)
}
/// How long a step is in a frame that lasts so long, with so much gone since the last whole one.
fn length(frame: f32, since: f32) -> f32 {
    if frame >= LONG { since.min(MOST) } else { STEP }
}
/// Whether a step is over with this frame: no other frame is nearer to its end.
fn over(frame: f32, share: f32) -> bool {
    share >= 1.0 - frame / STEP / 2.0
}

/// All simulations are made ready before any of the frame's work on cloth begins: here a step begins, from the last whole one. (The points the body holds are put where they are now after this, and
/// where they were then stands beside it, for the library to lead them from there.)
extern "sysv64" fn prepare(operator: u64, step: u64) {
    let Some(f) = own::prepare() else { return };
    // SAFETY: the operator and the record of the step that the library hands to it: how long it is, and at +0x10 the cloth's instance.
    unsafe {
        let (own, at) = (rd::<f32>(step), of(operator, rd(step + 0x10)));
        let seconds = f32::from_bits(SECONDS.load(Relaxed)).max(1e-4);
        let c = cloth(at);
        let mut c = c.lock();
        let now = FRAME.load(Relaxed);
        let [places, before, normals] = places(at);
        let alike = places.len() == c.left.len() && normals.len() == c.normals.len() && colliders(at).len() == c.colliders.len();
        let moved = if alike { carried(places, &c.left) } else { None };
        let why = if OFF.load(Relaxed) {
            1
        } else if now.wrapping_sub(c.frame) != 1 {
            2
        } else if !alike {
            3
        } else if moved.is_none() {
            4
        } else {
            0
        };
        WHY[why].fetch_add(1, Relaxed);
        if why == 4 && LOOKING.load(Relaxed) {
            static SAID: AtomicU32 = AtomicU32::new(0);
            if SAID.fetch_add(1, Relaxed) < 60 {
                // (How they were moved: all alike, or each its own way?)
                let ways: Vec<(bool, Place)> = places.iter().zip(&c.left).enumerate().map(|(i, (a, b))| (held(at, i), sub(*a, *b))).collect();
                let of = |h: bool| -> (usize, usize, Place, f64) {
                    let l: Vec<Place> = ways.iter().filter(|w| w.0 == h).map(|w| w.1).collect();
                    let mean = times(l.iter().fold([0.0; 4], |a, b| add(a, *b)), 1.0 / l.len().max(1) as f32);
                    (l.iter().filter(|w| far(**w) > 0.0).count(), l.len(), mean, l.iter().map(|w| far(sub(*w, mean))).fold(0.0, f64::max))
                };
                let (free, fixed) = (of(false), of(true));
                let bone = along(rd(step + 0x10), at).map(|(b, _)| { let b = *b; [b[12] - c.along[12], b[13] - c.along[13], b[14] - c.along[14]] });
                crate::info!("cloth: {} put elsewhere: {} of {} free points, on the mean by {:?}, at most {:.6} beside it; {} of {} held by {:?}, {:.6} beside it; the bone it is taken along by went {bone:?}; first point now {:?}", text(rd::<u64>(at + 0x18) + 0x18), free.0, free.1, &free.2[..3], free.3, fixed.0, fixed.1, &fixed.2[..3], fixed.3, &places[0][..3]);
            }
        }
        c.begun = why == 0;
        c.frame = now;
        c.anew = [c.anew[0] + !c.begun as u32, c.anew[1] + 1];
        if !c.begun {
            return f(operator, step);
        }
        if let Some(d) = moved.filter(|d| *d != [0.0; 4]) {
            c.go_along(d);
        }
        places.copy_from_slice(&c.at);
        before.copy_from_slice(&c.before);
        if WITHOUT.load(Relaxed) & 16 != 0 {
            places.iter_mut().chain(before.iter_mut()).for_each(|p| p[3] = 0.0);
        }
        normals.copy_from_slice(&c.normals);
        *paces(at) = c.paces;
        colliders(at).zip(&c.colliders).for_each(|(p, v)| *p = *v);
        *((at + 0x100) as *mut [f32; 16]) = c.along;
        c.since += seconds;
        let length = length(seconds, c.since);
        c.share = c.since / length;
        *(step as *mut f32) = length;
        f(operator, step);
        *(step as *mut f32) = own;
    }
}

extern "sysv64" fn simulate(operator: u64, step: u64) {
    let Some(f) = own::simulate() else { return };
    let start = LOOKING.load(Relaxed).then(std::time::Instant::now);
    // SAFETY: the operator and the record of the step, whose cloth's simulation this is.
    unsafe {
        let instance = rd::<u64>(step + 0x10);
        let seconds = f32::from_bits(SECONDS.load(Relaxed)).max(1e-4);
        let at = of(operator, instance);
        let c = cloth(at);
        let c = &mut *c.lock();
        if c.begun {
            c.step(f, seconds, operator, step, instance, at);
        } else {
            f(operator, step);
            c.mend(seconds, at);
            c.keep(at);
            c.shapes.clear();
            shapes(instance, at, |b| c.shapes.push(Shape { buffer: b, ..Default::default() }));
            c.shapes.iter_mut().for_each(|s| s.begin());
            c.since = 0.0;
            c.way = 0.0;
            c.left.clone_from(&c.at);
        }
        if crate::render::watching::on() || LOOKING.load(Relaxed) {
            c.thrown(seconds, operator, instance, at);
        }
        if let Some(t) = start {
            TOOK[1].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
            look(seconds, operator, instance, if c.begun { c.share } else { -1.0 });
        }
    }
}

impl Cloth {
    /// Everything known of the last whole step moved as the game has moved the cloth since.
    fn go_along(&mut self, d: Place) {
        let shapes = self.shapes.iter_mut().flat_map(|s| s.was.iter_mut());
        self.at.iter_mut().chain(&mut self.before).chain(shapes).for_each(|p| *p = add(*p, d));
        for m in self.colliders.iter_mut().chain([&mut self.along]) {
            (0..3).for_each(|k| m[12 + k] += d[k]);
        }
    }

    /// While a run looks its own pictures over: says so when a point flies off, further from the first one than twice the cloth's size before and a metre.
    unsafe fn thrown(&mut self, frame: f32, _operator: u64, instance: u64, at: u64) {
        unsafe {
            let [places, ..] = places_of(at);
            let Some(&first) = places.first() else { return };
            let far = places.iter().map(|&p| far(sub(p, first))).fold(0.0f64, |m, d| if d.is_finite() { m.max(d) } else { f64::INFINITY });
            let was = std::mem::replace(&mut self.size, far);
            if far.is_infinite() != was.is_infinite() {
                static SAID: AtomicU32 = AtomicU32::new(0);
                if SAID.fetch_add(1, Relaxed) < 60 {
                    let bad = |l: &[Place]| l.iter().filter(|p| !p[..3].iter().all(|v| v.is_finite())).count();
                    let i = places.iter().position(|p| !p[..3].iter().all(|v| v.is_finite())).unwrap_or(0);
                    let [_, before, normals] = places_of(at);
                    crate::warn!(
                        "cloth: {} / {}: {} (frame {}, {:.2} ms, begun {}): {} of its points, {} of where they were, {} of their normals aren't numbers; before the step {}, {}, {}; the first, number {i}{}: {:?}, was {:?}, before the step {:?}, was {:?}; paces {:?}, bodies {} of {}, shapes {:?}",
                        text(rd::<u64>(instance + 0x18) + 0x18), text(rd::<u64>(at + 0x18) + 0x18), if far.is_infinite() { "broken" } else { "whole again" }, FRAME.load(Relaxed), frame * 1e3, self.begun,
                        bad(places), bad(before), bad(normals), bad(&self.at), bad(&self.before), bad(&self.normals), if self.held.iter().any(|h| h.0 == i) { ", held" } else { "" },
                        places.get(i), before.get(i), self.at.get(i), self.before.get(i), self.paces, colliders(at).filter(|c| !(**c).iter().all(|v| v.is_finite())).count(), colliders(at).len(),
                        self.shapes.iter().map(|s| (bad(&s.was), bad(&s.end), s.was.len())).collect::<Vec<_>>()
                    );
                }
            }
            if was > 0.0 && far > 2.0 * was + 1.0 {
                static SAID: AtomicU32 = AtomicU32::new(0);
                if SAID.fetch_add(1, Relaxed) < 40 {
                    crate::warn!("cloth: {} / {}: {far:.2} m wide after {was:.2}; {} points, {} held; the frame {:.1} ms, {:.1} gone since the last whole step, share {:.3}, the body's way {:.3} m after {:.3} in the last step, begun {}, picture of frame {}",
                        text(rd::<u64>(instance + 0x18) + 0x18), text(rd::<u64>(at + 0x18) + 0x18), places.len(), self.held.len(), frame * 1e3, self.since * 1e3, self.share, self.come, self.way, self.begun, FRAME.load(Relaxed));
                }
            }
        }
    }

    /// A point or a normal that came out of the library as no number is put back as it was before the step: they would stay so for as long as the cloth lives, more of them with
    /// every step, and the cloth torn there. (Where the first one comes from isn't known: with the console's steps none was seen in a minute, with ours one now and then in
    /// long robes; `BROKEN` counts them.)
    unsafe fn mend(&mut self, frame: f32, at: u64) {
        unsafe {
            let fine = |p: &Place| (p[0] + p[1] + p[2]).is_finite();
            let [places, before, normals] = places(at);
            STEPS.fetch_add(1, Relaxed);
            if places.iter().all(fine) && normals.iter().all(fine) {
                return;
            }
            let bad = |l: &[Place]| -> Vec<usize> { (0..l.len()).filter(|&i| !fine(&l[i])).collect() };
            let (points, turned) = (bad(places), bad(normals));
            if BROKEN.fetch_add((points.len() + turned.len()) as u32, Relaxed) < 200 {
                let show = |i: usize| format!("{i}: {:?}, before {:?}, normal {:?}, held {}", self.at.get(i), self.before.get(i), self.normals.get(i), self.held.iter().any(|h| h.0 == i));
                crate::warn!(
                    "cloth: of {}'s {} points {points:?} came out as no numbers, of the normals {turned:?}; as they were: {}; share {:.3}, the frame {:.3} ms, begun {}, its {} bodies {}",
                    text(rd::<u64>(at + 0x18) + 0x18),
                    places.len(),
                    points.first().or(turned.first()).map_or(String::new(), |&i| show(i)),
                    self.share,
                    frame * 1e3,
                    self.begun,
                    colliders(at).len(),
                    if colliders(at).all(|c| std::slice::from_raw_parts(c as *const f32, 24).iter().all(|v| v.is_finite())) { "fine" } else { "not" }
                );
            }
            let near = places.iter().copied().find(fine);
            for i in points {
                let Some(p) = self.at.get(i).copied().filter(fine).or(near) else { return };
                (places[i], before[i]) = (p, p);
            }
            for i in turned {
                normals[i] = self.normals.get(i).copied().filter(fine).unwrap_or([0.0, 1.0, 0.0, 0.0]);
            }
        }
    }

    /// What the library has just worked out is where the next step begins.
    unsafe fn keep(&mut self, at: u64) {
        unsafe {
            let [places, before, normals] = places(at);
            for (v, from) in [(&mut self.at, places), (&mut self.before, before), (&mut self.normals, normals)] {
                v.clear();
                v.extend_from_slice(from);
            }
            self.paces = *paces(at);
            self.colliders.clear();
            self.colliders.extend(colliders(at).map(|p| *p));
            self.along = rd(at + 0x100);
        }
    }

    unsafe fn step(&mut self, f: extern "sysv64" fn(u64, u64), frame: f32, operator: u64, step: u64, instance: u64, at: u64) {
        unsafe {
            // Points that the body holds aren't where the last step left them; nor are the shapes it hangs by. How far the body has come since:
            let [places, before, normals] = places(at);
            let mut ways = (0.0f32, 0u32);
            for (p, was) in places.iter().zip(&self.at).filter(|(p, was)| !same(p, was)) {
                ways = (ways.0 + far(sub(*p, *was)) as f32, ways.1 + 1);
            }
            self.come = ways.0 / ways.1.max(1) as f32;
            self.come = self.shapes.iter().map(|s| s.come()).fold(self.come, f32::max);
            let share = gone(self.share, if self.come.is_finite() { self.come } else { 0.0 }, self.way);
            // As much further as is still to come: what is driven goes on as it has since the last step.
            let on = 1.0 / share - 1.0;
            let without = WITHOUT.load(Relaxed);
            self.held.clear();
            for (i, (p, was)) in places.iter_mut().zip(&self.at).enumerate() {
                if !same(p, was) {
                    self.held.push((i, *p));
                    if without & 2 == 0 {
                        // (Where it was: the library leads it there from that, in cloths that have a list of such points.)
                        let put = same(p, &before[i]);
                        *p = add(*p, times(sub(*p, *was), on));
                        if put {
                            before[i] = *p;
                        }
                    }
                }
            }
            // The shapes it hangs by, in their own buffers while the library looks.
            let whole = over(frame, self.share);
            let mut known = [false; 8];
            for (k, s) in known.iter_mut().zip(&mut self.shapes) {
                *k = s.further(if without & 1 == 0 { on } else { 0.0 });
            }
            SHARE.set(if without & 4 == 0 { share } else { 1.0 });
            // The bone it is taken along by, with the bodies that hang on it.
            let bone = if without & 8 == 0 { along(instance, at).map(|(b, same)| (b, same, *b)) } else { None };
            if let Some((b, _, now)) = &bone {
                **b = further(&self.along, now, on);
            }
            AHEAD.set((bone.as_ref().map_or(0, |b| b.1), 0));
            let start = LOOKING.load(Relaxed).then(std::time::Instant::now);
            let own = rd::<f32>(step);
            *(step as *mut f32) = length(frame, self.since);
            f(operator, step);
            *(step as *mut f32) = own;
            if let Some((b, _, now)) = bone {
                *b = now;
            }
            self.mend(frame, at);
            if let Some(t) = start {
                TOOK[0].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
            }
            SHARE.set(1.0);
            AHEAD.set((0, 0));
            for (&known, s) in known.iter().zip(&mut self.shapes) {
                if known {
                    s.put_back();
                }
                if whole && known {
                    std::mem::swap(&mut s.was, &mut s.end);
                } else if !known {
                    s.begin();
                }
            }
            if whole {
                // What comes after it begins here. (`left` and the normals' old place make room for what was.)
                std::mem::swap(&mut self.at, &mut self.left);
                let was = std::mem::take(&mut self.normals);
                self.keep(at);
                self.way = self.come / share * (STEP / length(frame, self.since)).min(1.0);
                self.since = if frame >= LONG { 0.0 } else { self.since - STEP };
                show([places, before, normals], [&self.left, &was], share);
            } else {
                show([places, before, normals], [&self.at, &self.normals], share);
            }
            self.held.iter().for_each(|&(i, p)| places[i] = p);
            self.left.clear();
            self.left.extend_from_slice(places);
        }
    }
}

/// So much of the way from where its points and normals were to where they are at the end of the step.
fn show([places, before, normals]: [&mut [Place]; 3], [was, were]: [&[Place]; 2], share: f32) {
    for ((p, b), &w) in places.iter_mut().zip(before).zip(was) {
        let end = *p;
        *p = add(w, times(sub(end, w), share));
        // (Their speed stays, should the game go on from here.)
        *b = sub(*p, sub(end, *b));
    }
    for (n, &w) in normals.iter_mut().zip(were) {
        let v = add(w, times(sub(*n, w), share));
        let l = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        if l > 1e-12 {
            *n = times(v, l.sqrt().recip());
        }
    }
}

/// A body that cloths rest on is sent on its way from where it was to where it is, in so many seconds: of the step under way only a share
/// is gone, so it has that much less time for it, and is as far ahead at the step's end as the rest.
extern "sysv64" fn drive(seconds: f32, body: u64, to: u64, from: u64, whole: u32) {
    if let Some(f) = own::drive() {
        let (ahead, i) = AHEAD.get();
        AHEAD.set((ahead, i + 1));
        // (Those on the bone that was taken further are at the step's end already.)
        f(if i < 64 && ahead >> i & 1 != 0 { seconds } else { seconds * SHARE.get() }, body, to, from, whole);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_are_the_consoles() {
        for rate in [35.0f32, 40.0, 41.0, 45.0, 60.0, 75.0, 100.0, 165.0, 240.0, 333.0, 700.0] {
            let frame = 1.0 / rate;
            let (mut since, mut steps, mut shares) = (0.0, 0, 0.0f32);
            for _ in 0..(rate * 20.0) as u32 {
                since += frame;
                let share = since / length(frame, since);
                // (Never so near to where it began that what drives it could not be told.)
                assert!(share >= frame / STEP * 0.49 && share < 1.6, "{rate}: {share}");
                if over(frame, share) {
                    steps += 1;
                    shares = shares.max((share - 1.0).abs());
                    since = if frame >= LONG { 0.0 } else { since - STEP };
                }
            }
            let want = if frame >= LONG { rate * 20.0 } else { 1200.0 };
            assert!((steps as f32 - want).abs() <= 2.0, "{rate}: {steps} steps");
            assert!(shares <= frame / STEP * 0.51, "{rate}: {shares}");
        }
    }

    /// A shape that turns and moves as a body does, in a buffer laid out like the library's.
    #[test]
    fn a_shape_goes_on_as_it_has() {
        #[repr(C, align(16))]
        struct Buffer {
            _a: [u64; 3],
            at: u64,
            n: u32,
            step: u8,
            _b: [u8; 3 + 0x68],
            m: [Place; 4],
        }
        let turn = |a: f32, x: f32| [[a.cos() * 1.5, 0.0, -a.sin() * 1.5, 0.0], [0.0, 1.5, 0.0, 0.0], [a.sin() * 1.5, 0.0, a.cos() * 1.5, 0.0], [x, 2.0, 30.0, 1.0]];
        let mut points: Vec<[f32; 4]> = (0..20).map(|i| [i as f32 * 0.1, 1.0 - i as f32 * 0.02, 0.3, f32::NAN]).collect();
        let before = points.clone();
        let mut b = Buffer { _a: [0; 3], at: points.as_mut_ptr() as u64, n: 20, step: 16, _b: [0; 0x6B], m: turn(0.2, 5.0) };
        assert_eq!((std::mem::offset_of!(Buffer, n), std::mem::offset_of!(Buffer, step), std::mem::offset_of!(Buffer, m)), (0x20, 0x24, 0x90));
        let mut s = Shape { buffer: &b as *const _ as u64, ..Default::default() };
        let place = |m: [Place; 4], p: [f32; 4]| -> [f32; 3] { std::array::from_fn(|k| m[0][k] * p[0] + m[1][k] * p[1] + m[2][k] * p[2] + m[3][k]) };
        unsafe { s.begin() };
        // A quarter of the step is gone: the rest of the way is three times as long.
        b.m = turn(0.21, 5.1);
        assert!(unsafe { s.further(3.0) });
        for (i, (&p, &o)) in points.iter().zip(&before).enumerate() {
            let (was, now, end) = (place(turn(0.2, 5.0), o), place(b.m, o), place(b.m, p));
            for k in 0..3 {
                let want = now[k] + (now[k] - was[k]) * 3.0;
                assert!((end[k] - want).abs() < 2e-5 && (s.end[i][k] - want).abs() < 2e-5, "{i} {k}: {} {want}", end[k]);
            }
        }
        unsafe { s.put_back() };
        assert!(all_same(&points, &before));
        assert!(!all_same(&points, &points[1..]));
    }

    /// A bone that turns and goes on as it has; its axes stay as long as they are and at right angles.
    #[test]
    fn a_bone_goes_on_as_it_has() {
        let bone = |a: f32, x: f32| -> [f32; 16] { [a.cos() * 1.5, 0.0, -a.sin() * 1.5, 0.0, 0.0, 1.5, 0.0, 0.0, a.sin() * 1.5, 0.0, a.cos() * 1.5, 0.0, x, 2.0, 30.0, 1.0] };
        let end = further(&bone(0.2, 5.0), &bone(0.21, 5.1), 3.0);
        assert!(end.iter().zip(bone(0.24, 5.4)).all(|(a, b)| (a - b).abs() < 2e-3), "{end:?}");
        let long = |k: usize| (end[k * 4].powi(2) + end[k * 4 + 1].powi(2) + end[k * 4 + 2].powi(2)).sqrt();
        assert!((0..3).all(|k| (long(k) - 1.5).abs() < 1e-5));
        // Turned right round: where it is now.
        assert_eq!(further(&bone(0.0, 5.0), &bone(3.0, 5.1), 3.0), bone(3.0, 5.1));
    }

    /// Taken along by the game a hair's breadth or a mile, a cloth goes on; put elsewhere point by point, it begins anew.
    #[test]
    fn taken_along_is_not_put_elsewhere() {
        let left: Vec<Place> = (0..60).map(|i| [-17.3 + i as f32 * 0.013, 22.1, -159.4 - i as f32 * 0.007, if i % 7 == 0 { f32::NAN } else { 0.0 }]).collect();
        for d in [[0.0f32; 4], [1.5e-5, -7.6e-6, 3.05e-5, 0.0], [120.0, -3.0, 45.0, 0.0]] {
            let now: Vec<Place> = left.iter().map(|p| add(*p, d)).collect();
            let c = carried(&now, &left).expect("taken along");
            assert!((0..3).all(|k| (c[k] - d[k]).abs() < 3e-5) && c[3] == 0.0, "{c:?} {d:?}");
        }
        let mut now = left.clone();
        now[31][1] += 0.002;
        assert!(carried(&now, &left).is_none());
        now[31][1] = f32::NAN;
        assert!(carried(&now, &left).is_none());
        // What is known of the last step goes along whole.
        let mut c = Cloth { at: left.clone(), before: left.clone(), colliders: vec![[1.0; 16]], shapes: vec![Shape { was: left.clone(), ..Default::default() }], ..Default::default() };
        c.go_along([1.0, 2.0, 3.0, 0.0]);
        assert_eq!((c.at[1][0], c.before[1][1], c.shapes[0].was[1][2]), (left[1][0] + 1.0, left[1][1] + 2.0, left[1][2] + 3.0));
        assert_eq!((&c.colliders[0][11..], &c.along[11..]), (&[1.0, 2.0, 3.0, 4.0, 1.0][..], &[0.0, 1.0, 2.0, 3.0, 0.0][..]));
    }

    #[test]
    fn a_short_frame_after_a_long_one_tears_nothing() {
        // Even frames: by the time alone, running, starting to run, at rest.
        for share in [0.05f32, 0.3, 1.0, 1.4] {
            for (speed, way) in [(6.0f32, 0.2f32), (6.0, 0.0), (0.0, 0.0)] {
                assert_eq!(gone(share, speed * STEP * share, way), share);
            }
        }
        // 20 cm in a thousandth of a second, or in less than no time: not stretched to more than twice the last step and a third of a metre.
        for share in [0.03f32, 0.0, -0.01] {
            let g = gone(share, 0.2, 0.05);
            assert!(0.2 / g < 0.44, "{g}");
        }
        assert_eq!(gone(-0.01, 0.0, 0.0), 0.02);
    }

    #[test]
    fn half_the_way_is_shown_half_way() {
        let (was, were) = ([[0.0, 0.0, 0.0, f32::NAN], [1.0, 2.0, 3.0, 0.0]], [[0.0, 1.0, 0.0, 0.0]; 2]);
        let (mut p, mut b, mut n) = ([[1.0, 0.0, 0.0, 0.0], [1.0, 2.0, 3.0, 0.0]], [[0.75, 0.0, 0.0, 0.0], [1.0, 2.0, 3.0, 0.0]], [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]);
        show([&mut p, &mut b, &mut n], [&was, &were], 0.5);
        assert_eq!((&p[0][..3], &p[1][..3]), (&[0.5, 0.0, 0.0][..], &[1.0, 2.0, 3.0][..]));
        assert_eq!((&b[0][..3], &b[1][..3]), (&[0.25, 0.0, 0.0][..], &[1.0, 2.0, 3.0][..]));
        assert!((n[0][0] - 0.5f32.sqrt()).abs() < 1e-6 && n[1][1] == 1.0);
    }
}

// --- For development: what there is and how it moves -----------------------------------------------------------------------

static LOOKING: AtomicBool = AtomicBool::new(false);
/// What the library's steps took meanwhile, and with ours around them, in nanoseconds.
static TOOK: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static MOVES: Mutex<Option<HashMap<u64, Moves>>> = Mutex::new(None);

#[derive(Default)]
struct Moves {
    name: String,
    about: String,
    points: usize,
    fixed: usize,
    frames: u32,
    seconds: f64,
    /// The free points as the last frame left them, beside the middle of the fixed ones; their last way.
    last: Vec<Place>,
    way: Vec<Place>,
    /// The same every thirtieth of a second.
    slow: Vec<Place>,
    since: f64,
    ticks: u32,
    path: f64,
    path30: f64,
    turns: f64,
    mean: Vec<[f64; 3]>,
    square: f64,
}

fn far(a: Place) -> f64 {
    ((a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) as f64).sqrt()
}

unsafe fn text(at: u64) -> String {
    unsafe {
        let p = rd::<u64>(at) & !1;
        if p < 0x10000 {
            return "-".into();
        }
        (0..80).map(|i| rd::<u8>(p + i)).take_while(|&c| c != 0).map(|c| if (32..127).contains(&c) { c as char } else { '?' }).collect()
    }
}

/// A cloth's numbers, for the list.
unsafe fn about(seconds: f32, operator: u64, instance: u64, cloth: u64) -> String {
    unsafe {
        let data = rd::<u64>(cloth + 0x18);
        let mut s = format!(
            "frame {:.2} ms, the solver's step {:.2} ms, damping {:.4}, colliders {}+{}, taken along by a bone {}, points it is led by {}, buffers {}",
            seconds * 1000.0, rd::<f32>(cloth + 0x50) * 1000.0, rd::<f32>(cloth + 0x54), rd::<u32>(cloth + 0x170), rd::<u32>(cloth + 0x180), rd::<u8>(cloth + 0x248), rd::<u32>(data + 0x58), rd::<u32>(instance + 0x28)
        );
        let sets = rd::<u64>(data + 0x88);
        for i in 0..rd::<u32>(data + 0x90).min(40) as u64 {
            let c = rd::<u64>(sets + i * 8);
            let t = rd::<u64>(c) - base();
            s.push_str(&format!("\n      set {i}: kind {:2}, table +{t:x}, apply +{:x}, '{}', {}", rd::<u32>(c + 0x24), rd::<u64>(base() + t + 0x38) - base(), text(c + 0x18), words(c)));
        }
        let _ = operator;
        s
    }
}
/// The set's own words after its head: counts and numbers.
unsafe fn words(c: u64) -> String {
    (0..14u64)
        .map(|i| {
            let v = unsafe { rd::<u32>(c + 0x28 + i * 4) };
            let f = f32::from_bits(v);
            if v != 0 && (1e-6..1e6).contains(&f.abs()) { format!("{f:.4}") } else { format!("{v:x}") }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

unsafe fn look(seconds: f32, operator: u64, instance: u64, share: f32) {
    unsafe {
        let cloth = of(operator, instance);
        let data = rd::<u64>(cloth + 0x18);
        let n = rd::<u32>(cloth + 0x28) as usize;
        let at = std::slice::from_raw_parts(rd::<u64>(cloth + 0x20) as *const Place, n);
        // (Points without a mass: the body holds them.)
        let fixed: Vec<usize> = (0..n).filter(|&i| rd::<f32>(rd::<u64>(data + 0x40) + i as u64 * 16 + 4) == 0.0).collect();
        let mut middle = [0.0f32; 4];
        for &i in &fixed {
            let p = at[i];
            for k in 0..3 {
                middle[k] += p[k] / fixed.len() as f32;
            }
        }
        if let Some(f) = FILM.lock().as_mut() {
            f.extend(cloth.to_le_bytes());
            f.extend((n as u32).to_le_bytes());
            f.extend(FRAME.load(Relaxed).to_le_bytes());
            f.extend(seconds.to_le_bytes());
            f.extend(share.to_le_bytes());
            for p in at {
                p[..3].iter().for_each(|v| f.extend(v.to_le_bytes()));
            }
        }
        let mut g = MOVES.lock();
        let Some(all) = g.as_mut() else { return };
        let m = all.entry(cloth).or_default();
        if m.name.is_empty() {
            m.name = format!("{} / {}", text(rd::<u64>(instance + 0x18) + 0x18), text(data + 0x18));
            m.about = about(seconds, operator, instance, cloth);
            m.points = n;
            m.fixed = fixed.len();
            m.mean = vec![[0.0; 3]; n];
        }
        let free = (n - fixed.len()).max(1) as f64;
        let here: Vec<Place> = at.iter().map(|&p| sub(p, middle)).collect();
        m.frames += 1;
        m.seconds += seconds as f64;
        for (k, h) in here.iter().enumerate() {
            for a in 0..3 {
                let d = h[a] as f64 - m.mean[k][a];
                m.mean[k][a] += d / m.frames as f64;
                m.square += d * (h[a] as f64 - m.mean[k][a]) / free;
            }
        }
        if m.last.len() == n {
            let way: Vec<Place> = here.iter().zip(&m.last).map(|(&a, &b)| sub(a, b)).collect();
            m.path += way.iter().map(|&w| far(w)).sum::<f64>() / free;
            if m.way.len() == n {
                m.turns += way.iter().zip(&m.way).filter(|(a, b)| a[0] * b[0] + a[1] * b[1] + a[2] * b[2] < 0.0).count() as f64 / free;
            }
            m.way = way;
        }
        m.since += seconds as f64;
        if m.slow.is_empty() || m.since > 1.0 / 30.0 - 0.0005 {
            if m.slow.len() == n {
                m.path30 += here.iter().zip(&m.slow).map(|(&a, &b)| far(sub(a, b))).sum::<f64>() / free;
                m.ticks += 1;
            }
            m.slow = here.clone();
            m.since = 0.0;
        }
        m.last = here;
    }
}

/// Every point of every cloth in every frame, for `cloth film <name> <seconds>`.
static FILM: Mutex<Option<Vec<u8>>> = Mutex::new(None);

/// `cloth <name> <seconds>`: how each cloth moves for so long (the first time also what it is), to the log and `cloth_<name>.txt`.
pub fn command(a: &[&str]) -> Result<(), String> {
    if let [on @ ("on" | "off")] = a {
        OFF.store(*on == "off", Relaxed);
        return Ok(());
    }
    if let ["without", n] = a {
        crate::info!("cloth: {} points came out as no numbers in {} steps, without {}", BROKEN.swap(0, Relaxed), STEPS.swap(0, Relaxed), WITHOUT.load(Relaxed));
        WITHOUT.store(n.parse().map_err(|_| "cloth without <bits>")?, Relaxed);
        return Ok(());
    }
    let film = a.first() == Some(&"film");
    let a = if film { &a[1..] } else { a };
    let (name, seconds) = match a {
        [name, s] => (name.to_string(), s.parse::<f32>().map_err(|_| "cloth <name> <seconds>")?),
        _ => return Err("cloth <name> <seconds> | on | off".into()),
    };
    *MOVES.lock() = Some(HashMap::new());
    *FILM.lock() = film.then(Vec::new);
    TOOK.iter().for_each(|t| t.store(0, Relaxed));
    LOOKING.store(true, Relaxed);
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs_f32(seconds));
        LOOKING.store(false, Relaxed);
        let all = MOVES.lock().take().unwrap_or_default();
        if let (Some(f), Some(d)) = (FILM.lock().take(), crate::run_dir()) {
            let _ = std::fs::write(d.join(format!("cloth_{name}.film")), f);
        }
        let mut l: Vec<_> = all.into_iter().collect();
        l.sort_by(|a, b| (&a.1.name, a.0).cmp(&(&b.1.name, b.0)));
        let mut s = String::new();
        for (at, m) in &l {
            s.push_str(&format!(
                "{at:#x} {}: {} points ({} fixed), {} frames in {:.2} s; way {:.2} cm/s by frames, {:.2} cm/s by thirtieths; {:.1} turns/s; spread {:.2} cm; anew {} times\n",
                m.name,
                m.points,
                m.fixed,
                m.frames,
                m.seconds,
                m.path / m.seconds * 100.0,
                m.path30 / (m.ticks.max(1) as f64 / 30.0) * 100.0,
                m.turns / m.seconds,
                (m.square / m.frames as f64).sqrt() * 100.0,
                std::mem::take(&mut cloth(*at).lock().anew)[0]
            ));
        }
        if let Some(d) = crate::run_dir() {
            let list: String = l.iter().map(|(at, m)| format!("{at:#x} {}\n   {}\n", m.name, m.about)).collect();
            let _ = std::fs::write(d.join(format!("cloth_{name}.txt")), s.clone() + "\n" + &list);
        }
        let (frames, took) = (l.iter().map(|m| m.1.frames).max().unwrap_or(1).max(1) as f64, [0, 1].map(|i| TOOK[i].swap(0, Relaxed) as f64 / 1e3));
        crate::info!("cloth {name}: the library's steps {:.0} us a frame in all, {:.0} with what is done around them; {} cloths; steps since the last time {:?} (went on; anew: off, not in the frame before, another cloth, put elsewhere)\n{s}", took[0] / frames, took[1] / frames, l.len(), WHY.each_ref().map(|w| w.swap(0, Relaxed)));
    });
    Ok(())
}
