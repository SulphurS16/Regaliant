//! Which objects of the static world each view sees, worked out on the processor (docs/native/PLAN.md section 3, "No
//! mid-frame round trips"; docs/native/WAITS.md, nos. 4 and 7).
//!
//! The engine keeps the static world in sets (`BPXPR::StaticModelSection`): objects, each with up to eight levels of detail,
//! and instances, each a box that belongs to one level of one object. At the start of a frame one job of its
//! (eboot+0xa0a980) has the card work out every object's level and how far it has faded (0xa1f600), then for every view
//! which instances it sees, one bit each (0xa20750 the shadow views, 0xa1f930 the main one). The jobs that record the
//! draws wait for those bits: the processor stands still in the middle of the frame until the card came to it, and the
//! card then until they are recorded.
//!
//! All of it follows from what never changes once an area is loaded and from the camera. So it is done here, in
//! the job that asked for it, by the programs' own arithmetic (checked offline against what the card left in a kept
//! frame, 2026-12-22: 86 shadow masks over 351,812 instances the same bit for bit, 8,473 objects' levels the same), and the
//! draws' jobs find their bits at once. The card goes on working the levels out for itself: its other programs read
//! them.
//!
//! The decals on the static world go the same way (0xa20ce0, no. 8): a box each, and gone from some distance on.
//!
//! What the main view's program tests besides is whether an instance is hidden behind the big shapes drawn first (a pyramid of
//! their depth). That is known on the card only: here everything inside the view is seen, never less than the card
//! would say (2,778 of 3,970 in the courtyard).
//!
//! **It takes over by itself** once it has shown that it says the same: until then the card's masks are used and
//! compared with these. `DS_RENDER_MASKS=0` leaves all of it to the card, `check` only compares.

use parking_lot::{Mutex, RwLock};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::time::Instant;

use crate::own::{rd, wr};

/// The engine's settings of the renderer that change what its programs do, all off in the game as players have it: views
/// of its developers'. With one on, the card's masks are used.
const DEBUG_VIEWS: [u64; 12] = [0x2e, 0xcd6, 0xcd7, 0xcd8, 0xcd9, 0xcda, 0xc5c, 0xcdb, 0xcdc, 0xcdd, 0xcde, 0xcdf];

/// Masks compared before these take over.
const ENOUGH: u64 = 4000;

/// An object, from the set's 64 bytes for it.
#[derive(Clone, Copy, Default)]
struct Object {
    at: [f32; 3],
    radius: f32,
    /// How many levels it has.
    levels: u32,
    /// A level is used while the object is at least so large.
    sizes: [f32; 8],
    /// How far away it is seen, how large it has to be to throw shadows.
    seen: f32,
    shadow_size: f32,
    /// It fades from one level into the next.
    fades: bool,
}

/// An object's state from frame to frame, as the card's program keeps it.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
struct State {
    /// The level now and the one before (-1: none yet).
    now: f32,
    before: f32,
    /// How much of it there is: in the main view, in each of the four cascades of the sun's shadows.
    there: [f32; 5],
    /// How far the change of level has come (1: done).
    changed: f32,
}

/// An instance: its box (three rows of: half an axis, half an axis, half an axis, the centre), its place among the set's.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Instance {
    rows: [f32; 12],
    place: u32,
}

/// What an instance has to say about itself before its box counts: its level, what kinds of pass and which views it is for.
#[derive(Clone, Copy)]
struct Marks {
    level: u32,
    kinds: u32,
    views: u32,
}

/// Boxes along the world's axes: the middle, half the size, eight at a time.
type Boxes = [Lanes; 6];

/// A set's instances in the order their masks are worked out in, and what leaves most of them out at once. (Until 2026-12-25 every view went through all instances of every object, 64 bytes each: 3.7 ms
/// of the frame's first job in world 3-1, which all passes of the static world wait for.)
#[derive(Default)]
struct Sorted {
    /// By object and level.
    all: Vec<Instance>,
    marks: Vec<Marks>,
    /// Where each object's instances of each level begin (the last place: those of any higher one, then the next object's).
    first: Vec<u32>,
    /// Those that throw shadows (of the level the shadow views draw, for such passes at all): their place in `all`, their views; where each object's begin.
    casts: Vec<(u32, u32)>,
    casts_first: Vec<u32>,
    /// Round each object's instances, and round all of them.
    around: Vec<Boxes>,
    whole: [f32; 6],
    /// The views any of those that throw shadows is for.
    cast_views: u32,
}

/// Levels with a place of their own in `Sorted::first`.
const LEVELS: usize = 9;

/// A set of objects as it is here.
struct Set {
    /// The engine's data of it (the set's +0x38). Read only while the engine uses the set.
    data: u64,
    /// Where the engine has the objects' records and the instances', as last seen: asked of sets that may be gone, too.
    places: [u64; 2],
    /// When it was last drawn, or taken in.
    used: Instant,
    instances: usize,
    /// The engine's records of the objects and of the instances as they were taken in, and whether the processor may have
    /// changed them since: both are the card's a while after they were made, and until then, or when something writes
    /// there later, the processor's (`touched`, `settled`).
    records: [Vec<[u32; 16]>; 2],
    loose: [bool; 2],
    objects: Vec<Object>,
    states: Vec<State>,
    sorted: Sorted,
    /// Instances still to be tested: their place in `sorted`, and the masks each goes into.
    wanted: Vec<(u32, u8)>,
}

/// The camera as the levels' program reads it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Camera {
    at: [f32; 3],
    /// Pixels an object as large as it is far away covers; a size all are taken to have instead, a level all are drawn in (below
    /// 0: none; both for the developers).
    scale: f32,
    size: f32,
    level: i32,
}

/// What the levels' program is given besides.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Levels {
    /// How far a change of level comes in this frame.
    step: f32,
    /// How far everything is seen (below 0: as each object says).
    seen: f32,
    /// How much a texel of each cascade spans.
    cascades: [f32; 4],
    /// Over how long a way they fade out, and what that is multiplied by.
    fade: [f32; 2],
    fades: Fades,
}

/// Which objects fade from one level into the next: the engine has a program for each, and its settings say which (+0xc74). With the render scale at half it is another one than at full size: until
/// 2026-12-25 the masks went back to the card for the rest of the session then, and every frame waited 2 to 4 ms in its middle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fades {
    /// Those that say so.
    Marked,
    /// They and those nearer than the way over which things fade out.
    Near,
    All,
    None,
}

/// The programs by their names (`agc::known::id`).
const FADES: [(u64, Fades); 4] = [(0xa451_ee41_2d10_a29e, Fades::Marked), (0x4a38_2e13_87a3_6657, Fades::Near), (0xcff6_9411_f7bc_7f7c, Fades::All), (0x2b34_9d15_b02c_e00e, Fades::None)];

/// The program at the frame's start (its number 0x10e): each object's level and fades.
fn step(objects: &[Object], states: &mut [State], c: &Camera, l: &Levels) {
    let texel = l.cascades.map(|x| 1.0 / x);
    let over = 1.0 / l.fade[0];
    for (o, s) in objects.iter().zip(states) {
        let d = [o.at[0] - c.at[0], o.at[1] - c.at[1], o.at[2] - c.at[2]];
        let square = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let size = if c.size > 0.0 { c.size } else { c.scale * o.radius * (1.0 / square.sqrt()) };
        let last = o.levels.wrapping_sub(1) & 0xFFFF;
        let mut level = (0..last.min(8)).find(|&k| size >= o.sizes[k as usize]).unwrap_or(last);
        if c.level >= 0 {
            level = c.level as u32;
        }
        let level = level.min(o.levels.wrapping_sub(1)) as f32;
        let seen = if l.seen > 0.0 { l.seen } else { o.seen };
        // (NaN, an object at the camera with nothing to it: nothing, as the console's clamp has it.)
        let past = (square.sqrt() - o.radius * (c.scale * (1.0 / seen))) * over;
        let main = l.fade[1] - if past > 0.0 { past.min(1.0) } else { 0.0 } * l.fade[1];
        s.there[0] = main;
        for (t, x) in s.there[1..].iter_mut().zip(texel) {
            *t = if o.radius * x * 1080.0 < o.shadow_size { 0.0 } else { 1.0f32 }.min(main);
        }
        let fades = match l.fades {
            Fades::Marked => o.fades,
            Fades::Near => o.fades || l.fade[0] > square.sqrt(),
            Fades::All => true,
            Fades::None => false,
        };
        if !fades {
            (s.now, s.before, s.changed) = (level, level, 1.0);
        } else if s.now == level {
            s.changed = (s.changed + l.step).min(1.0);
        } else if s.now == -1.0 {
            (s.now, s.changed) = (level, 1.0);
        } else {
            (s.now, s.before, s.changed) = (level, s.now, 1.0 - s.changed);
        }
    }
}

type Lanes = [f32; 8];

#[inline(always)]
fn each(f: impl Fn(usize) -> f32) -> Lanes {
    std::array::from_fn(f)
}

/// Which of eight boxes reach into the space all planes leave: the programs' own way of it, an axis of the box cut by one
/// plane after another, the plane as far out as the box's other two axes reach.
#[inline(always)]
fn inside(b: &[Lanes; 12], planes: &[[f32; 4]]) -> u8 {
    let mut a = [each(|i| b[0][i] + b[3][i]), each(|i| b[4][i] + b[7][i]), each(|i| b[8][i] + b[11][i]), [1.0; 8]];
    let mut e = [each(|i| b[3][i] - b[0][i]), each(|i| b[7][i] - b[4][i]), each(|i| b[11][i] - b[8][i]), [1.0; 8]];
    let mut all = 0xFFu8;
    for p in planes {
        let reach = each(|i| (p[0] * b[2][i] + p[1] * b[6][i] + p[2] * b[10][i]).abs() + (p[0] * b[1][i] + p[1] * b[5][i] + p[2] * b[9][i]).abs());
        let from = each(|i| p[0] * a[0][i] + reach[i] + p[1] * a[1][i] + p[2] * a[2][i] + p[3] * a[3][i]);
        let to = each(|i| p[0] * e[0][i] + reach[i] + p[1] * e[1][i] + p[2] * e[2][i] + p[3] * e[3][i]);
        let mut seen = 0u8;
        for i in 0..8 {
            seen |= ((from[i] >= 0.0 || to[i] >= 0.0) as u8) << i;
        }
        all &= seen;
        if all == 0 {
            return 0;
        }
        // The end outside moves to the plane; which of the two goes on as which is the program's.
        let part = each(|i| {
            let across = p[0] * (a[0][i] - e[0][i]) + p[1] * (a[1][i] - e[1][i]) + p[2] * (a[2][i] - e[2][i]) + p[3] * (a[3][i] - e[3][i]);
            let t = from[i] * (1.0 / across);
            let cut = (from[i] >= 0.0) != (to[i] >= 0.0);
            if cut { if t > 0.0 { t.min(1.0) } else { 0.0 } } else { 0.0 }
        });
        let keep: [bool; 8] = std::array::from_fn(|i| (from[i] >= 0.0) != (to[i] >= 0.0) && from[i] >= to[i]);
        for k in 0..4 {
            let next = each(|i| part[i] * (e[k][i] - a[k][i]) + a[k][i]);
            a[k] = each(|i| if keep[i] { a[k][i] } else { e[k][i] });
            e[k] = next;
        }
    }
    all
}

/// The masks of the instances in `wanted`: a bit in each mask an instance goes into, where it lies inside `planes`.
#[inline(always)]
fn test(sorted: &[Instance], wanted: &[(u32, u8)], planes: &[[f32; 4]], out: &mut [&mut [u32]]) {
    for w in wanted.chunks(8) {
        let mut b = [[0f32; 8]; 12];
        for (i, &(k, _)) in w.iter().enumerate() {
            let r = &sorted[k as usize].rows;
            for (x, v) in b.iter_mut().zip(r) {
                x[i] = *v;
            }
        }
        let seen = inside(&b, planes);
        for (_, &(k, masks)) in w.iter().enumerate().filter(|x| seen >> x.0 & 1 != 0) {
            let at = sorted[k as usize].place;
            for (m, o) in out.iter_mut().enumerate() {
                o[at as usize / 32] |= ((masks >> m & 1) as u32) << (at % 32);
            }
        }
    }
}

/// Which of eight boxes lie wholly outside one of the planes, by more than any rounding: nothing in them can pass `inside`, which only shortens what it cuts.
#[inline(always)]
fn outside(b: &Boxes, planes: &[[f32; 4]]) -> u8 {
    let mut out = 0u8;
    for p in planes {
        let q = p.map(f32::abs);
        let reach = each(|i| q[0] * b[3][i] + q[1] * b[4][i] + q[2] * b[5][i]);
        let far = each(|i| p[0] * b[0][i] + p[1] * b[1][i] + p[2] * b[2][i] + p[3] + reach[i]);
        let room = each(|i| 1e-4 * (q[0] * b[0][i].abs() + q[1] * b[1][i].abs() + q[2] * b[2][i].abs() + q[3] + reach[i]));
        for i in 0..8 {
            out |= ((far[i] < -room[i]) as u8) << i;
        }
        if out == 0xFF {
            break;
        }
    }
    out
}

/// What a view asks for: a shadow view its bit and whose fades count (1 to 4: a cascade of the sun's, 0 any other light's); the main one what kinds of pass, its bit.
#[derive(Clone, Copy)]
enum Asks {
    Shadow { views: u32, column: usize },
    Main { kinds: u32, views: u32 },
}

/// `$f` (inlined) in the widest form this processor has.
macro_rules! widest {
    ($name:ident, $f:ident, $($a:ident: $t:ty),*) => {
        fn $name($($a: $t),*) {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx,avx2")]
                fn wide($($a: $t),*) {
                    $f($($a),*);
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: the processor has it.
                    return unsafe { wide($($a),*) };
                }
            }
            $f($($a),*);
        }
    };
}
widest!(tested, test, sorted: &[Instance], wanted: &[(u32, u8)], planes: &[[f32; 4]], out: &mut [&mut [u32]]);
widest!(viewed, view, s: &Sorted, states: &[State], asks: Asks, wanted: &mut Vec<(u32, u8)>, planes: &[[f32; 4]], out: &mut [&mut [u32]]);

/// The masks of a view: of a shadow view two, what is wholly there and what is fading; of the main view four, but for what is hidden: all of them; those wholly there; those that fade, or come in with
/// a change of level; those that go with one.
#[inline(always)]
fn view(s: &Sorted, states: &[State], asks: Asks, wanted: &mut Vec<(u32, u8)>, planes: &[[f32; 4]], out: &mut [&mut [u32]]) {
    wanted.clear();
    let w = &s.whole;
    if outside(&w.map(|x| [x; 8]), planes) != 0 || matches!(asks, Asks::Shadow { views, .. } if s.cast_views & views == 0) {
        return;
    }
    // (A plane that has all of the set on its inner side leaves none of its objects out.)
    let (mut cuts, mut n) = ([[0f32; 4]; 16], 0);
    for p in planes.iter().take(16) {
        let least = p[0] * w[0] + p[1] * w[1] + p[2] * w[2] + p[3] - p[0].abs() * w[3] - p[1].abs() * w[4] - p[2].abs() * w[5];
        if !(least >= 0.0) {
            cuts[n] = *p;
            n += 1;
        }
    }
    let cuts = &cuts[..n];
    for (e, b) in s.around.iter().enumerate() {
        let mut left = !outside(b, cuts);
        while left != 0 {
            let k = 8 * e + left.trailing_zeros() as usize;
            left &= left - 1;
            let Some(t) = states.get(k) else { break };
            match asks {
                Asks::Shadow { views, column } => {
                    let there = t.there[column];
                    if there > 0.01 {
                        let masks = if there > 0.99 { 1 } else { 2 };
                        let l = &s.casts[s.casts_first[k] as usize..s.casts_first[k + 1] as usize];
                        wanted.extend(l.iter().filter(|c| c.1 & views != 0).map(|c| (c.0, masks)));
                    }
                }
                Asks::Main { kinds, views } => {
                    let there = t.there[0];
                    if there > 0.01 {
                        let (whole, changing) = (there > 0.99, t.changed < 1.0);
                        // (The level now, and while one changes the level before where that is another.)
                        let other = if changing && t.before != t.now { t.before } else { -1.0 };
                        for (level, now) in [(t.now, true), (other, false)] {
                            if !(level >= 0.0) {
                                continue;
                            }
                            let before = level == t.before;
                            let masks = 1 | ((whole && !changing) as u8) << 1 | ((now && !whole && !changing || changing && !before) as u8) << 2 | ((changing && before) as u8) << 3;
                            let at = LEVELS * k + (level as usize).min(LEVELS - 1);
                            for i in s.first[at]..s.first[at + 1] {
                                let x = &s.marks[i as usize];
                                if x.level as f32 == level && x.kinds & kinds != 0 && x.views & views != 0 {
                                    wanted.push((i, masks));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    test(&s.all, wanted, planes, out);
}

impl Sorted {
    fn of(objects: &[[u32; 16]], instances: &[[u32; 16]]) -> Sorted {
        let mut l: Vec<(u32, u32, u32)> = instances.iter().enumerate().filter(|(_, r)| (r[12] as usize) < objects.len()).map(|(k, r)| (r[12], r[13], k as u32)).collect();
        l.sort_unstable();
        let mut s = Sorted { first: vec![0; LEVELS * objects.len() + 1], casts_first: vec![0; objects.len() + 1], ..Default::default() };
        // (Lowest and highest along each axis; none yet: nothing is outside of it, and there is nothing in it.)
        const NONE: [[f32; 3]; 2] = [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]];
        let (mut around, mut whole) = (vec![NONE; objects.len()], NONE);
        for &(o, level, k) in &l {
            let r = &instances[k as usize];
            let rows: [f32; 12] = std::array::from_fn(|i| f32::from_bits(r[i]));
            let (kinds, views) = (r[14], r[15]);
            if level == objects[o as usize][1] >> 16 && kinds & 1 != 0 {
                s.casts.push((s.all.len() as u32, views));
                s.cast_views |= views;
                s.casts_first[o as usize + 1] += 1;
            }
            s.first[LEVELS * o as usize + (level as usize).min(LEVELS - 1) + 1] += 1;
            for x in [&mut around[o as usize], &mut whole] {
                for a in 0..3 {
                    let half = rows[4 * a].abs() + rows[4 * a + 1].abs() + rows[4 * a + 2].abs();
                    // (What is no number keeps its object from ever being left out.)
                    let (lo, hi) = if half.is_finite() && rows[4 * a + 3].is_finite() { (rows[4 * a + 3] - half, rows[4 * a + 3] + half) } else { (f32::NEG_INFINITY, f32::INFINITY) };
                    (x[0][a], x[1][a]) = (x[0][a].min(lo), x[1][a].max(hi));
                }
            }
            s.all.push(Instance { rows, place: k });
            s.marks.push(Marks { level, kinds, views });
        }
        for f in [&mut s.first, &mut s.casts_first] {
            for k in 1..f.len() {
                f[k] += f[k - 1];
            }
        }
        // (Without bounds the middle is 0 and half the size endless: a plane that doesn't lean that way makes NaN of it, and that is outside of nothing.)
        let boxed = |x: &[[f32; 3]; 2]| -> [f32; 6] {
            let at = |a: usize| if x[0][a].is_finite() && x[1][a].is_finite() { (0.5 * (x[0][a] + x[1][a]), 0.5 * (x[1][a] - x[0][a])) } else { (0.0, f32::INFINITY) };
            [at(0).0, at(1).0, at(2).0, at(0).1, at(1).1, at(2).1]
        };
        s.around = around.chunks(8).map(|c| std::array::from_fn(|v| std::array::from_fn(|i| c.get(i).map_or(0.0, |x| boxed(x)[v])))).collect();
        s.whole = boxed(&whole);
        s
    }
}

impl Set {
    /// A set from the engine's data of it: the objects' and the instances' records, the state both begin in.
    fn of(data: u64, objects: &[[u32; 16]], instances: &[[u32; 16]], fades: &[[f32; 8]], levels: &[[f32; 2]]) -> Set {
        let state = |(a, b): (&[f32; 8], &[f32; 2])| State { now: b[0], before: b[1], there: std::array::from_fn(|k| a[k]), changed: a[6] };
        Set {
            data,
            places: [0; 2],
            used: Instant::now(),
            instances: instances.len(),
            records: [objects.to_vec(), instances.to_vec()],
            loose: [true; 2],
            objects: objects.iter().map(Set::object).collect(),
            states: fades.iter().zip(levels).map(state).collect(),
            sorted: Sorted::of(objects, instances),
            wanted: Vec::new(),
        }
    }

    /// Takes the engine's records again where the processor may have changed them. (Of a set in use.)
    fn again(&mut self) {
        // SAFETY: the engine's data of a set it uses.
        let places = unsafe { [rd::<u64>(self.data), rd::<u64>(self.data + 0x30)] };
        (0..2).for_each(|k| self.loose[k] |= places[k] != self.places[k]);
        self.places = places;
        // SAFETY: the set's own arrays, as long as when they were taken in.
        let now = [0usize, 1].map(|k| if self.loose[k] { Some(unsafe { std::slice::from_raw_parts(places[k] as *const [u32; 16], self.records[k].len()) }) } else { None });
        self.are(now);
    }

    /// These are its records now, those that are given.
    fn are(&mut self, now: [Option<&[[u32; 16]]>; 2]) {
        let mut other = false;
        for (k, r) in now.into_iter().enumerate() {
            if let Some(r) = r.filter(|r| **r != self.records[k][..]) {
                self.records[k].copy_from_slice(r);
                other = true;
            }
        }
        if other {
            self.objects = self.records[0].iter().map(Set::object).collect();
            self.sorted = Sorted::of(&self.records[0], &self.records[1]);
            DID[5].fetch_add(1, Relaxed);
        }
    }

    fn object(r: &[u32; 16]) -> Object {
        let f = f32::from_bits;
        Object {
            at: [f(r[12]), f(r[13]), f(r[14])],
            radius: f(r[15]),
            levels: r[1] & 0xFFFF,
            sizes: std::array::from_fn(|k| f(r[4 + k])),
            seen: f(r[2]),
            shadow_size: f(r[3]),
            fades: r[0] & 1 != 0,
        }
    }

    /// A view's masks (`view`).
    fn masks(&mut self, planes: &[[f32; 4]], asks: Asks, out: &mut [&mut [u32]]) {
        viewed(&self.sorted, &self.states, asks, &mut self.wanted, planes, out);
    }
}

/// A decal as the engine has it: its box (as an instance's), a ball round it (where, how large), the sizes on the screen from
/// which it is wholly there and at which it is gone, ?.
type Decal = [f32; 20];

/// The masks of `decals`, one bit each: those that reach into the space `planes` leave and are there at all from where the
/// camera is. (`much`: how much of all of them there is.)
fn decals(decals: &[Decal], c: &Camera, planes: &[[f32; 4]], much: f32, out: &mut [u32]) {
    let there = |d: &Decal| -> f32 {
        let (whole, gone) = (d[16], d[17]);
        if !(whole > gone) {
            return 1.0;
        }
        let v = [d[12] - c.at[0], d[13] - c.at[1], d[14] - c.at[2]];
        let size = if c.size > 0.0 { c.size } else { c.scale * d[15] * (1.0 / (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()) };
        ((size - gone) * (1.0 / (whole - gone))).clamp(0.0, 1.0)
    };
    let l: Vec<Instance> = decals
        .iter()
        .enumerate()
        .filter(|(_, d)| much * there(d) > 0.0)
        .map(|(k, d)| Instance { rows: d[..12].try_into().unwrap(), place: k as u32 })
        .collect();
    let all: Vec<(u32, u8)> = (0..l.len() as u32).map(|k| (k, 1)).collect();
    tested(&l, &all, planes, &mut [out]);
}

// --- The engine's side -------------------------------------------------------------------------------------------------

/// The sets by the engine's own object of each.
static SETS: RwLock<Option<HashMap<u64, Arc<Mutex<Set>>>>> = RwLock::new(None);
/// Their decals, likewise.
static DECALS: RwLock<Option<HashMap<u64, Arc<Mutex<Decals>>>>> = RwLock::new(None);

/// A set's decals as they are here: where the engine has their records, and those as they were taken in (`loose`: the
/// processor may have changed them since, as with a set's).
struct Decals {
    list: u64,
    records: Vec<Decal>,
    loose: bool,
    used: Instant,
}

impl Decals {
    fn again(&mut self) {
        // SAFETY: the engine's records of a set it uses, as many as when they were taken in.
        self.records = unsafe { records(self.list, self.records.len()) };
    }
}

/// The decals of a set of the engine's, taken in where they are not yet.
///
/// # Safety
/// `set` is one the engine uses now, with decals (its +0x40).
unsafe fn decals_of(set: u64) -> Option<Arc<Mutex<Decals>>> {
    // SAFETY: the caller's promise.
    let (n, list) = unsafe {
        let data = rd::<u64>(set + 0x40);
        (rd::<u32>(data) as usize, rd::<u64>(data + 0x28))
    };
    if n == 0 || list == 0 {
        return None;
    }
    if let Some(d) = DECALS.read().as_ref().and_then(|g| g.get(&set)) {
        let mut g = d.lock();
        if g.list == list && g.records.len() == n {
            g.used = Instant::now();
            drop(g);
            return Some(d.clone());
        }
    }
    // SAFETY: the engine's records, as many as it says.
    let d = Arc::new(Mutex::new(Decals { list, records: unsafe { records(list, n) }, loose: true, used: Instant::now() }));
    DECALS.write().get_or_insert_default().insert(set, d.clone());
    Some(d)
}
/// The masks worked out here for (set, slot), while the card's are used: which frame's block they belong to, their words.
type Kept = HashMap<(u64, u32), (u64, Vec<u32>)>;
static OURS: Mutex<Option<Kept>> = Mutex::new(None);
/// These masks are used.
static USED: AtomicBool = AtomicBool::new(false);
/// Why they never will be, said once.
static NEVER: AtomicBool = AtomicBool::new(false);
/// Compared so far: masks; bits set in them; bits only the card's shadow masks have, only ours; bits the card's main masks have
/// that ours lack (one would be an object lost), bits only ours have (hidden, the card says).
static SEEN: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Masks that weren't the same and were said one by one.
static SAID: AtomicU64 = AtomicU64::new(0);
/// Masks used; nanoseconds for all views' and for the levels; sets taken in; views; sets whose records had changed; sets let go.
static DID: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

thread_local! {
    /// The job under way uses these masks (`begin`): the same for all of a frame.
    static NOW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A new place begins: sets nobody has drawn for a while are of one before it, and go. (Until 2026-12-26 all stayed for good, some 40 MiB more with every place. One that is wanted after all is taken in
/// again, `update`.)
pub fn place() {
    let idle = |t: Instant| t.elapsed() > std::time::Duration::from_secs(20);
    let mut gone = 0;
    if let Some(g) = SETS.write().as_mut() {
        let n = g.len();
        g.retain(|_, s| s.try_lock().is_none_or(|s| !idle(s.used)));
        gone += n - g.len();
    }
    if let Some(g) = DECALS.write().as_mut() {
        g.retain(|_, d| d.try_lock().is_none_or(|d| !idle(d.used)));
    }
    DID[6].fetch_add(gone as u64, Relaxed);
}

/// The memory [lo, hi) is the processor's from now on (`buffers`): records of a set there may change from here on.
pub fn touched(lo: u64, hi: u64) {
    let l: Vec<_> = DECALS.read().as_ref().map(|g| g.values().cloned().collect()).unwrap_or_default();
    for d in l {
        let mut d = d.lock();
        if (lo..hi).contains(&d.list) {
            d.loose = true;
        }
    }
    let Some(l) = SETS.read().as_ref().map(|g| g.values().cloned().collect::<Vec<_>>()) else { return };
    for s in l {
        let mut s = s.lock();
        for k in 0..2 {
            if (lo..hi).contains(&s.places[k]) {
                s.loose[k] = true;
            }
        }
    }
}

/// The memory [lo, hi), which the processor has at `held` as well, is about to be the card's alone: a set's records there are taken in as they are now. False: one is being
/// worked with, not now.
///
/// **Read only through `held`, never past it.** Whoever asks has the buffers' lock, and a touch of memory that lies on the card waits for that lock for ever. Until 2026-12-26 the records were read where the
/// engine has them: both of a set's as one was given back, and those of sets that are gone, whose places name another buffer by then, as many as there had been. The game stood still while a place loaded,
/// twice that day in some 250 loads.
///
/// # Safety
/// [held, held + hi - lo) can be read, and nobody writes it any more.
pub unsafe fn settled(lo: u64, hi: u64, held: *const u8) -> bool {
    // What lies at `a`, `n` records of it, if all of them are in there.
    fn there<'a, T>((lo, hi, held): (u64, u64, *const u8), a: u64, n: usize) -> Option<&'a [T]> {
        let whole = a >= lo && a < hi && (n * std::mem::size_of::<T>()) as u64 <= hi - a && a % std::mem::align_of::<T>() as u64 == 0;
        // SAFETY: inside what the caller holds, plain records.
        whole.then(|| unsafe { std::slice::from_raw_parts(held.add((a - lo) as usize) as *const T, n) })
    }
    let here = (lo, hi, held);
    let l: Vec<_> = DECALS.read().as_ref().map(|g| g.values().cloned().collect()).unwrap_or_default();
    for d in l {
        let Some(mut d) = d.try_lock() else { return false };
        if d.loose && let Some(r) = there(here, d.list, d.records.len()) {
            d.records = r.to_vec();
            d.loose = false;
        }
    }
    let Some(l) = SETS.read().as_ref().map(|g| g.values().cloned().collect::<Vec<_>>()) else { return true };
    for s in l {
        // (Never waited for: who works with it may be waiting for this memory.)
        let Some(mut s) = s.try_lock() else { return false };
        let now = [0usize, 1].map(|k| if s.loose[k] { there(here, s.places[k], s.records[k].len()) } else { None });
        let taken = now.map(|r| r.is_some());
        if taken.contains(&true) {
            s.are(now);
            for k in 0..2 {
                s.loose[k] &= !taken[k];
            }
        }
    }
    true
}

fn wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("DS_RENDER_MASKS").is_ok_and(|v| v.trim() == "0"))
}

fn only_compared() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_RENDER_MASKS").is_ok_and(|v| v.trim() == "check"))
}

fn never(why: &str) {
    if !NEVER.swap(true, Relaxed) {
        USED.store(false, Relaxed);
        crate::warn!("render: masks: the card's are used from here on: {why}");
    }
}

/// Whether anything is to be done here now.
fn on() -> bool {
    wanted() && !NEVER.load(Relaxed) && !CARD.load(Relaxed)
}

fn set_of(set: u64) -> Option<Arc<Mutex<Set>>> {
    SETS.read().as_ref()?.get(&set).cloned()
}

/// Copies `n` records of the engine's.
///
/// # Safety
/// So many lie at `a`.
unsafe fn records<T: Copy>(a: u64, n: usize) -> Vec<T> {
    // SAFETY: the caller's promise.
    (0..n).map(|k| unsafe { rd::<T>(a + (k * std::mem::size_of::<T>()) as u64) }).collect()
}

/// Takes a set's data in, as it is now.
fn learn(set: u64) {
    // SAFETY: a set the engine has just made or uses now; its arrays as long as it says.
    let new = unsafe {
        let data = rd::<u64>(set + 0x38);
        if data == 0 {
            return;
        }
        let (objects, instances) = (rd::<u16>(data + 0x58) as usize, rd::<u16>(data + 0x64) as usize);
        let at = |o: u64| rd::<u64>(data + o);
        if [0x00, 0x18, 0x28, 0x30].iter().any(|&o| at(o) == 0) {
            return;
        }
        Set { places: [at(0), at(0x30)], ..Set::of(data, &records(at(0), objects), &records(at(0x30), instances), &records(at(0x18), objects), &records(at(0x28), objects)) }
    };
    SETS.write().get_or_insert_default().insert(set, Arc::new(Mutex::new(new)));
    DID[3].fetch_add(1, Relaxed);
}

/// `BPXPR::StaticModelSection::Init`: the set, its meshes, its decals, what it holds on to.
extern "sysv64" fn init(set: u64, meshes: u64, decals: u64, held: u64) -> u64 {
    let r = own::init().map_or(0, |game| game(set, meshes, decals, held));
    if on() {
        learn(set);
        // SAFETY: the set the engine has just made.
        unsafe {
            if rd::<u64>(set + 0x40) != 0 {
                decals_of(set);
            }
        }
    }
    r
}

/// The camera of the job whose context is `x`, from the constants the engine made for its programs: 0xa00eb0 makes them in the
/// frame's memory, has the card copy them to where the programs look (the backend's +0x678) and leaves their address in the
/// context, which every job started after it gets a copy of. So these are the ones the job's own list finds there.
fn camera(x: u64) -> Option<Camera> {
    // SAFETY: a context of the engine's, whole; its constants are its own memory until the frame is over.
    unsafe {
        let at = rd::<u64>(x + 0x100) & 0xFFFF_FFFF_FFFF;
        if at == 0 {
            return None;
        }
        let f = |o: u64| rd::<f32>(at + o);
        Some(Camera { at: [f(0x2d0), f(0x2d4), f(0x2d8)], scale: f(0x2ec), size: f(0x2f0), level: rd::<i32>(at + 0x2fc) })
    }
}

/// The levels of a set's objects for this frame (0xa1f600): the shape all of them fade out over, the set, the job's context.
extern "sysv64" fn levels(over: f32, set: u64, x: u64) -> u64 {
    // (Its own first: that has the program for it loaded.)
    let r = own::levels().map_or(0, |game| game(over, set, x));
    if on() {
        let t = std::time::Instant::now();
        update(over, set, x);
        DID[2].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    }
    r
}

/// The control command `masks <0|1>`, to compare in one run: the card's or ours.
pub fn choose(ours: bool) {
    CARD.store(!ours, Relaxed);
}
static CARD: AtomicBool = AtomicBool::new(false);

/// How the program the engine takes with this setting (0xa1f600: number 0x10b, 0x10c or 0x10d for 1 to 3, else 0x10e) lets objects fade. None: one that is not known.
fn fades(choice: u32) -> Option<Fades> {
    static KNOWN: [std::sync::atomic::AtomicU8; 4] = [const { std::sync::atomic::AtomicU8::new(0) }; 4];
    let choice = if choice.wrapping_sub(1) < 3 { choice as usize } else { 0 };
    let k = match KNOWN[choice].load(Relaxed) {
        0 => {
            // SAFETY: the backend's table of programs and the program itself, as the engine's function has just used them; its code to its end.
            let id = unsafe {
                let table = rd::<u64>(rd::<u64>(rd::<u64>(rd::<u64>(crate::own::base() + 0x2f0_a5f8) + 0x950) + 0x20) + 0x68);
                let resource = rd::<u64>(table + (if choice == 0 { 0x10e } else { 0x10a + choice as u64 }) * 0x10);
                let object = rd::<u64>(rd::<u64>(rd::<u64>(resource + 0x20) + 0x60));
                let (code, bytes) = (rd::<u64>(object + 0x10), rd::<u32>(object + 0x44));
                if code == 0 || bytes > 0x1_0000 { 0 } else { agc::known::id(std::slice::from_raw_parts(code as *const u32, bytes as usize / 4)) }
            };
            let k = FADES.iter().position(|f| f.0 == id).map_or(255, |k| k as u8 + 1);
            crate::info!("render: masks: the levels of detail with setting {choice}: {}", if k == 255 { format!("by an unknown program {id:#x}") } else { format!("{:?} fade", FADES[k as usize - 1].1) });
            KNOWN[choice].store(k, Relaxed);
            k
        }
        k => k,
    };
    FADES.get(k as usize - 1).map(|f| f.1)
}

fn update(over: f32, set: u64, x: u64) {
    // SAFETY: the engine's own objects, as its function reads them (its constants, eboot+0xa1f600).
    let (data, choice, mut l) = unsafe {
        let (view, settings) = (rd::<u64>(x + 0x40), rd::<u64>(x + 0x68));
        let l = Levels {
            step: rd::<f32>(rd::<u64>(x + 0x10) + 0x50),
            seen: if rd::<u8>(settings + 0xc64) == 1 { rd::<f32>(settings + 0xc68) } else { -1.0 },
            cascades: [0x10c, 0x124, 0x13c, 0x154].map(|o| rd::<f32>(view + o)),
            fade: [rd::<f32>(settings + 0xc6c), over],
            fades: Fades::Marked,
        };
        (rd::<u64>(set + 0x38), rd::<u32>(settings + 0xc74), l)
    };
    if data == 0 {
        return;
    }
    match fades(choice) {
        Some(f) => l.fades = f,
        None => return never("the levels of detail are worked out another way"),
    }
    let Some(c) = camera(x) else { return };
    let known = match set_of(set) {
        Some(s) if s.lock().data == data => s,
        // (Made before this looked, or made anew.)
        _ => {
            learn(set);
            let Some(s) = set_of(set) else { return };
            s
        }
    };
    let mut s = known.lock();
    let s = &mut *s;
    s.used = Instant::now();
    s.again();
    step(&s.objects, &mut s.states, &c, &l);
}

/// The planes a view's program is given: turned round from the engine's own (`v`: where they begin and end).
///
/// # Safety
/// `v` is the engine's vector of them.
unsafe fn planes(v: u64) -> Vec<[f32; 4]> {
    // SAFETY: the caller's promise.
    unsafe {
        let (a, e) = (rd::<u64>(v), rd::<u64>(v + 8));
        (a..e).step_by(16).take(16).map(|p| rd::<[f32; 4]>(p).map(|x| -x)).collect()
    }
}

/// Room for `n` masks of `words` dwords in the frame's memory (its heap for constants, tag 0x2f643f0): the engine reads them eight
/// bytes at a time.
fn room(n: usize, words: usize) -> u64 {
    // SAFETY: the engine's allocate at its place in the module, its heap's tag.
    unsafe {
        let base = crate::own::base();
        let f: extern "sysv64" fn(u64, u64, u32, u32) -> u64 = std::mem::transmute(base + 0x7f9cf0);
        f((n * words * 4) as u64, base + 0x2f643f0, 0x10, 0)
    }
}

/// `n` masks of a set worked out by `f`, put where the draws' jobs look for them (`slots`) or kept to be compared.
fn masks<const N: usize>(set: u64, x: u64, slots: [u32; N], f: impl FnOnce(&mut Set, &mut [&mut [u32]])) -> bool {
    DID[4].fetch_add(1, Relaxed);
    let known = set_of(set).or_else(|| {
        learn(set);
        set_of(set)
    });
    // SAFETY: the engine's own: how many instances the set has, its number, the frame's block of masks (0x2d0 bytes a set).
    let (n, block) = unsafe { (rd::<u16>(rd::<u64>(set + 0x38) + 0x64) as usize, rd::<u64>(x + 0x58) + rd::<u32>(set + 0x198) as u64 * 0x2d0) };
    // (Whole pairs of dwords. A set with nothing to test has empty masks, as the card would leave them.)
    let words = n.div_ceil(32).max(1).next_multiple_of(2);
    let mut s = known.as_ref().map(|s| s.lock()).filter(|s| s.instances == n);
    if NOW.get() {
        let at = room(N, words);
        if at == 0 {
            return false;
        }
        // SAFETY: just taken, as large.
        let all = unsafe { std::slice::from_raw_parts_mut(at as *mut u32, N * words) };
        all.fill(0);
        if let Some(s) = &mut s {
            f(s, &mut all.chunks_mut(words).collect::<Vec<_>>());
        }
        for (k, slot) in slots.iter().enumerate() {
            // SAFETY: the set's place in the frame's block.
            unsafe { wr::<u64>(block + *slot as u64 * 8, at + (k * words * 4) as u64) };
        }
        DID[0].fetch_add(N as u64, Relaxed);
        return true;
    }
    let Some(s) = &mut s else { return false };
    let mut all = vec![0u32; N * words];
    f(s, &mut all.chunks_mut(words).collect::<Vec<_>>());
    let mut g = OURS.lock();
    let g = g.get_or_insert_default();
    for (k, slot) in slots.iter().enumerate() {
        g.insert((set, *slot), (block, all[k * words..(k + 1) * words].to_vec()));
    }
    false
}

/// A set's masks for one shadow view (0xa20750): the set, the job's context, which view (0 to 3 the sun's cascades), ?, its
/// planes, its bit.
extern "sysv64" fn shadow(set: u64, x: u64, view: i32, a4: u64, v: u64, bit: u32) -> u64 {
    // SAFETY: the engine's own objects, as its function reads them.
    if on() && unsafe { rd::<u64>(set + 0x38) } != 0 {
        let t = std::time::Instant::now();
        let (l, off) = unsafe {
            let settings = rd::<u64>(x + 0x68);
            let b = |o: u64| rd::<u8>(settings + o);
            (planes(v), b(0xcd5) != 0 || b(0x2f) != 0 || b(0x972) != 0 || b(0x973) == 1)
        };
        let (views, column) = if view > 3 { (bit << 9, 0) } else { (bit << 4, view as usize + 1) };
        let done = masks(set, x, [4 + view as u32, 0x18 + view as u32], |s, out| s.masks(&l, Asks::Shadow { views: if off { 0 } else { views }, column }, out));
        DID[1].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        if done {
            return 0;
        }
    }
    own::shadow().map_or(0, |game| game(set, x, view, a4, v, bit))
}

/// A set's masks for the main view (0xa1f930): the set, the job's context, the view, its planes.
extern "sysv64" fn main(set: u64, x: u64, view: u64, v: u64) -> u64 {
    // SAFETY: the engine's own objects, as its function reads them.
    if on() && unsafe { rd::<u64>(set + 0x38) } != 0 {
        let t = std::time::Instant::now();
        let (l, kinds, views, odd) = unsafe {
            let settings = rd::<u64>(x + 0x68);
            let b = |o: u64| rd::<u8>(settings + o);
            let off = b(0xcd5) == 1 || b(0x2f) == 1 || b(0x30) != 0 || b(0x31) == 1 || b(0x972) != 0 || b(0x973) == 1;
            (planes(v), 0x1e | ((rd::<u32>(settings + 0x24) != 0) as u32) << 5, if off { 0 } else { b(0xce3) as u32 * 4 + 2 }, DEBUG_VIEWS.iter().any(|&o| b(o) == 1))
        };
        if odd {
            // (The masks made here before stay good; the label is the card's again.)
            NOW.set(false);
            never("a view of the developers' is on");
        } else {
            let done = masks(set, x, [0, 1, 2, 3], |s, out| s.masks(&l, Asks::Main { kinds, views }, out));
            DID[1].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
            if done {
                return 0;
            }
        }
    }
    own::main().map_or(0, |game| game(set, x, view, v))
}

/// A set's decals in the main view (0xa20ce0): how much of them there is, the set, the job's context, the view, its planes. The
/// card's program also writes how far each has faded, for their draws: it runs all the same.
extern "sysv64" fn decal_set(much: f32, set: u64, x: u64, view: u64, v: u64) -> u64 {
    let r = own::decal_set().map_or(0, |game| game(much, set, x, view, v));
    // SAFETY: the engine's own objects, as its function read them just now.
    unsafe {
        let data = rd::<u64>(set + 0x40);
        if !on() || data == 0 {
            return r;
        }
        let t = std::time::Instant::now();
        let (Some(c), Some(of)) = (camera(x), decals_of(set)) else {
            // (Nothing to draw either way; without a camera the card's masks are waited for, `NOW` is off until there is one.)
            return r;
        };
        let mut of = of.lock();
        if of.loose {
            of.again();
        }
        let of = &of.records[..];
        let n = of.len();
        let words = n.div_ceil(32).next_multiple_of(2);
        let place = rd::<u64>(x + 0x58) + rd::<u32>(set + 0x198) as u64 * 0x2d0;
        let l = planes(v);
        if NOW.get() {
            let at = room(1, words);
            if at != 0 {
                let out = std::slice::from_raw_parts_mut(at as *mut u32, words);
                out.fill(0);
                decals(of, &c, &l, much, out);
                wr::<u64>(place + 0x160, at);
                DID[0].fetch_add(1, Relaxed);
            }
        } else {
            let mut out = vec![0u32; words];
            decals(of, &c, &l, much, &mut out);
            OURS.lock().get_or_insert_default().insert((set, 0x2c), (place, out));
        }
        DID[4].fetch_add(1, Relaxed);
        DID[1].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    }
    r
}

/// All of them (0xa08830).
extern "sysv64" fn all_decals(x: u64) -> u64 {
    NOW.set(on() && USED.load(Relaxed) && camera(x).is_some());
    let r = own::all_decals().map_or(0, |game| game(x));
    there(x, 0x200);
    r
}

/// Their draws (0xab6d00): the world, what is in view, the job's context, which. It waited for the card's masks.
extern "sysv64" fn decal_pass(world: u64, view: u64, x: u64, which: u32) -> u64 {
    let r = own::decal_pass().map_or(0, |game| game(world, view, x, which));
    if on() && !USED.load(Relaxed) {
        // SAFETY: the engine's own objects, as its function read them just now.
        unsafe {
            let block = rd::<u64>(x + 0x58);
            for s in (rd::<u64>(view + 0x100)..rd::<u64>(view + 0x108)).step_by(16) {
                let set = rd::<u64>(s);
                let data = rd::<u64>(set + 0x40);
                if data != 0 {
                    compare(set, block, 0x2c, rd::<u32>(data) as usize);
                }
            }
        }
    }
    r
}

/// The label at `at` of the job's context `x` (its +0x120: the block of the views' labels) says that the masks are there, as the
/// card would once it had them.
fn there(x: u64, at: u64) {
    if NOW.get() {
        // SAFETY: the engine's label of this frame: eight bytes, zero until then.
        unsafe { ((rd::<u64>(x + 0x120) + at) as *const AtomicU64).as_ref() }.unwrap().store(1, Release);
        crate::jobidle::wake_label();
    }
}

/// All shadow views' masks (0xa0b120), and the main view's (0xa0b020 around those, 0xa0b480 alone).
extern "sysv64" fn all_shadows(x: u64) -> u64 {
    let r = own::all_shadows().map_or(0, |game| game(x));
    there(x, 0x120);
    r
}
extern "sysv64" fn all_main(x: u64) -> u64 {
    NOW.set(on() && USED.load(Relaxed) && camera(x).is_some());
    let r = own::all_main().map_or(0, |game| game(x));
    there(x, 0x1c0);
    r
}
extern "sysv64" fn main_alone(x: u64) -> u64 {
    NOW.set(on() && USED.load(Relaxed) && camera(x).is_some());
    let r = own::main_alone().map_or(0, |game| game(x));
    there(x, 0x1c0);
    r
}

/// The static world's draws of one pass (0xab6080): the world, what is in view, the job's context, the pass. It waited for the
/// card's masks: here they are compared.
extern "sysv64" fn pass(world: u64, view: u64, x: u64, number: u32) -> u64 {
    let r = own::pass().map_or(0, |game| game(world, view, x, number));
    if on() && !USED.load(Relaxed) {
        // SAFETY: the engine's own objects, as its function read them just now.
        unsafe {
            let block = rd::<u64>(x + 0x58);
            let record = block + 0x2cd30 + number as u64 * 0x28;
            let (kind, k) = (rd::<u32>(record + 0x20), rd::<u32>(record + 0x24));
            let slot = match kind {
                0 => k + 4,
                1 => 1,
                3 => 2,
                4 => 3,
                6 => k + 0x18,
                _ => 0,
            };
            let (a, e) = (rd::<u64>(view + 0x100), rd::<u64>(view + 0x108));
            for s in (a..e).step_by(16) {
                let set = rd::<u64>(s);
                let data = rd::<u64>(set + 0x38);
                if data != 0 {
                    compare(set, block, slot, rd::<u16>(data + 0x64) as usize);
                }
            }
        }
        decide();
    }
    r
}

/// # Safety
/// `set` is one of the engine's in this frame, whose block of masks is `block`; the card is done with them. The mask in `slot`
/// holds `n` bits.
unsafe fn compare(set: u64, block: u64, slot: u32, n: usize) {
    // SAFETY: the caller's promise.
    let place = unsafe { block + rd::<u32>(set + 0x198) as u64 * 0x2d0 };
    let Some((of, ours)) = OURS.lock().as_mut().and_then(|g| g.remove(&(set, slot))) else { return };
    // SAFETY: as above.
    let card = unsafe { rd::<u64>(place + slot as u64 * 8) };
    if of != place || card == 0 || ours.len() < n.div_ceil(32) {
        return;
    }
    let mut c = [0u64; 4];
    for k in 0..n.div_ceil(32) {
        let some = if (k + 1) * 32 <= n { u32::MAX } else { (1u32 << (n % 32)) - 1 };
        // SAFETY: the mask holds a bit an instance.
        let (x, y) = (unsafe { rd::<u32>(card + 4 * k as u64) } & some, ours[k] & some);
        c[0] += x.count_ones() as u64;
        c[1] += (x & !y).count_ones() as u64;
        c[2] += (y & !x).count_ones() as u64;
    }
    let shadow = slot >= 4 && slot != 0x2c;
    if (c[1] != 0 || shadow && c[2] != 0) && SAID.fetch_add(1, Relaxed) < 12 {
        crate::info!("render: masks: set {set:#x}, slot {slot:#x}, {n} instances: {} seen by the card, {} by it alone, {} here alone; first words {:x?} and {:x?}", c[0], c[1], c[2], (0..n.div_ceil(32).min(6)).map(|k| unsafe { rd::<u32>(card + 4 * k as u64) }).collect::<Vec<_>>(), &ours[..n.div_ceil(32).min(6)]);
    }
    SEEN[0].fetch_add(1, Relaxed);
    SEEN[1].fetch_add(c[0], Relaxed);
    let to = if slot < 4 || slot == 0x2c { 4 } else { 2 };
    SEEN[to].fetch_add(c[1], Relaxed);
    SEEN[to + 1].fetch_add(c[2], Relaxed);
}

/// Whether these take over now. (An instance on the very edge of a view may come out otherwise on another maker's card: one in
/// twenty thousand would still say that the arithmetic is the same.)
fn decide() {
    let c = |i: usize| SEEN[i].load(Relaxed);
    if c(0) < ENOUGH || only_compared() {
        return;
    }
    let wrong = c(2) + c(3) + c(4);
    if wrong * 20_000 > c(1) {
        return never(&format!("they are not the same: {}", said()));
    }
    if !USED.swap(true, Relaxed) {
        *OURS.lock() = None;
        crate::info!("render: masks: worked out on the processor from here on: {}", said());
    }
}

fn said() -> String {
    let c = |i: usize| SEEN[i].load(Relaxed);
    format!("{} of the card's masks compared with {} bits set; shadow views: {} only in the card's, {} only in ours; the main view and its decals: {} only in the card's, {} only in ours (hidden, by the card)", c(0), c(1), c(2), c(3), c(4), c(5))
}

crate::own::own! {
    init (also): 0xa1ed10, fn(u64, u64, u64, u64) -> u64, init;
    levels (also): 0xa1f600, fn(f32, u64, u64) -> u64, levels;
    shadow (also): 0xa20750, fn(u64, u64, i32, u64, u64, u32) -> u64, shadow;
    main (also): 0xa1f930, fn(u64, u64, u64, u64) -> u64, main;
    all_shadows (also): 0xa0b120, fn(u64) -> u64, all_shadows;
    all_main (also): 0xa0b020, fn(u64) -> u64, all_main;
    main_alone (also): 0xa0b480, fn(u64) -> u64, main_alone;
    pass (also): 0xab6080, fn(u64, u64, u64, u32) -> u64, pass;
    decal_set (also): 0xa20ce0, fn(f32, u64, u64, u64, u64) -> u64, decal_set;
    all_decals (also): 0xa08830, fn(u64) -> u64, all_decals;
    decal_pass (also): 0xab6d00, fn(u64, u64, u64, u32) -> u64, decal_pass;
}

/// The rows, where this is wanted.
pub fn rows() -> Vec<crate::own::Replace> {
    if wanted() { table() } else { Vec::new() }
}

pub fn status() -> String {
    let c = |i: usize| DID[i].load(Relaxed);
    if c(3) == 0 {
        return String::new();
    }
    let views = c(4).max(1) as f64;
    format!(
        "    render: masks: {} sets taken in ({} times again, {} let go, {} there); {}{} masks worked out here and used; {} views, {:.1} us each, and {:.1} us for the levels; {}\n",
        c(3),
        c(5),
        c(6),
        SETS.read().as_ref().map_or(0, |g| g.len()),
        if NEVER.load(Relaxed) { "the card's are used; " } else if USED.load(Relaxed) { "" } else { "still compared; " },
        c(0),
        c(4),
        c(1) as f64 / 1e3 / views,
        c(2) as f64 / 1e3 / views,
        said()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn boxed(at: [f32; 3], half: f32) -> [u32; 16] {
        let mut r = [0u32; 16];
        for k in 0..3 {
            r[4 * k + k] = half.to_bits();
            r[4 * k + 3] = at[k].to_bits();
        }
        (r[13], r[14], r[15]) = (0, 0x1f, 0xFFFF);
        r
    }

    /// Boxes along x against a slab of space, 1 to 3: the masks hold what reaches into it, in the engine's order.
    #[test]
    fn boxes_are_seen_where_they_reach() {
        let object = |level: u32| {
            let mut o = [0u32; 16];
            (o[0], o[1], o[2], o[3], o[15]) = (0, 1 | level << 16, 10f32.to_bits(), 0f32.to_bits(), 1f32.to_bits());
            o
        };
        let boxes: Vec<[u32; 16]> = (0..20).map(|k| boxed([k as f32 * 0.5, 0.0, 0.0], 0.4)).collect();
        let mut s = Set::of(1, &[object(0)], &boxes, &[[1.0; 8]], &[[0.0, 0.0]]);
        let planes = [[1.0, 0.0, 0.0, -1.0], [-1.0, 0.0, 0.0, 3.0]];
        let (mut a, mut b) = (vec![0u32; 2], vec![0u32; 2]);
        s.masks(&planes, Asks::Shadow { views: 1, column: 1 }, &mut [&mut a, &mut b]);
        let want: u32 = (0..20).filter(|&k| k as f32 * 0.5 + 0.4 >= 1.0 && k as f32 * 0.5 - 0.4 <= 3.0).map(|k| 1 << k).sum();
        assert_eq!((a[0], b[0]), (want, 0));
        // Half gone, it is in the other mask; gone, in none.
        s.states[0].there[1] = 0.5;
        (a[0], b[0]) = (0, 0);
        s.masks(&planes, Asks::Shadow { views: 1, column: 1 }, &mut [&mut a, &mut b]);
        assert_eq!((a[0], b[0]), (0, want));
        s.states[0].there[1] = 0.0;
        b[0] = 0;
        s.masks(&planes, Asks::Shadow { views: 1, column: 1 }, &mut [&mut a, &mut b]);
        assert_eq!((a[0], b[0]), (0, 0));
        // The main view: all, those wholly there, those that fade, those that go.
        let mut l = vec![vec![0u32; 2]; 4];
        s.masks(&planes, Asks::Main { kinds: 0x1e, views: 6 }, &mut l.iter_mut().map(|x| &mut x[..]).collect::<Vec<_>>());
        assert_eq!(l.iter().map(|x| x[0]).collect::<Vec<_>>(), [want, want, 0, 0]);
    }

    /// A level changes with the distance, and the change takes its steps.
    #[test]
    fn levels_change_with_the_distance() {
        let mut o = Object { at: [0.0; 3], radius: 1.0, levels: 3, sizes: [100.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], seen: 1.0, fades: true, ..Default::default() };
        let l = Levels { step: 0.25, seen: -1.0, cascades: [1.0; 4], fade: [10.0, 1.0], fades: Fades::Marked };
        let camera = |z: f32| Camera { at: [0.0, 0.0, z], scale: 1000.0, size: -1.0, level: -1 };
        let mut s = [State { now: -1.0, before: -1.0, changed: 0.0, ..Default::default() }];
        step(&[o], &mut s, &camera(5.0), &l);
        assert_eq!((s[0].now, s[0].changed), (0.0, 1.0), "the first time at once");
        step(&[o], &mut s, &camera(50.0), &l);
        assert_eq!((s[0].now, s[0].before, s[0].changed), (1.0, 0.0, 0.0));
        step(&[o], &mut s, &camera(50.0), &l);
        assert_eq!((s[0].now, s[0].changed), (1.0, 0.25));
        step(&[o], &mut s, &camera(5.0), &l);
        assert_eq!((s[0].now, s[0].before, s[0].changed), (0.0, 1.0, 0.75), "back before it was done");
        o.fades = false;
        step(&[o], &mut s, &camera(500.0), &l);
        assert_eq!((s[0].now, s[0].before, s[0].changed), (2.0, 2.0, 1.0));
        // (All, those near the camera, none: whatever the object says.)
        let before = s;
        step(&[o], &mut s, &camera(5.0), &Levels { fades: Fades::Near, ..l });
        assert_eq!((s[0].now, s[0].before, s[0].changed), (0.0, 2.0, 0.0), "5 away it fades");
        s = before;
        step(&[o], &mut s, &camera(50.0), &Levels { fades: Fades::Near, ..l });
        assert_eq!((s[0].now, s[0].before, s[0].changed), (1.0, 1.0, 1.0), "50 away it does not");
        s = before;
        step(&[o], &mut s, &camera(50.0), &Levels { fades: Fades::All, ..l });
        assert_eq!((s[0].now, s[0].before, s[0].changed), (1.0, 2.0, 0.0));
        s = before;
        step(&[Object { fades: true, ..o }], &mut s, &camera(50.0), &Levels { fades: Fades::None, ..l });
        assert_eq!((s[0].now, s[0].before, s[0].changed), (1.0, 1.0, 1.0));
        s = before;
        // (Seen as far as it covers a pixel: 1,000 away, gone 10 further on.)
        assert_eq!(s[0].there, [1.0; 5]);
        step(&[o], &mut s, &camera(1010.0), &l);
        assert_eq!(s[0].there, [0.0; 5]);
    }

    /// The masks and levels of the kept frame court5, as the card left them (local-data, not in Git: nothing is
    /// checked where it isn't there). `tools/xprcase.py` makes the file.
    #[test]
    fn the_kept_frames_masks_come_out_the_same() {
        let Ok(b) = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../../local-data/research/xpr/case.bin")) else { return };
        let mut at = 0;
        let mut word = || {
            at += 4;
            u32::from_le_bytes(b[at - 4..at].try_into().unwrap())
        };
        fn rows<const N: usize>(word: &mut dyn FnMut() -> u32, n: usize) -> Vec<[u32; N]> {
            (0..n).map(|_| std::array::from_fn(|_| word())).collect()
        }
        let f = f32::from_bits;
        let c = Camera { at: [f(word()), f(word()), f(word())], scale: f(word()), size: f(word()), level: word() as i32 };
        let (mut views, mut bits, mut hidden, mut took) = (0, 0u64, 0u64, 0f64);
        for _ in 0..word() {
            let (objects, instances) = (word() as usize, word() as usize);
            let k: [f32; 8] = std::array::from_fn(|_| f(word()));
            let l = Levels { step: k[0], seen: k[1], cascades: [k[2], k[3], k[4], k[5]], fade: [k[6], k[7]], fades: Fades::Marked };
            let (o, i) = (rows::<16>(&mut word, objects), rows::<16>(&mut word, instances));
            let fades: Vec<[f32; 8]> = rows::<8>(&mut word, objects).iter().map(|r| r.map(f)).collect();
            let levels: Vec<[f32; 2]> = rows::<2>(&mut word, objects).iter().map(|r| r.map(f)).collect();
            let mut s = Set::of(1, &o, &i, &fades, &levels);
            let from = std::time::Instant::now();
            let before = s.states.clone();
            step(&s.objects, &mut s.states, &c, &l);
            took += from.elapsed().as_secs_f64();
            for (a, b) in before.iter().zip(&s.states) {
                assert_eq!((a.now, a.before, a.changed), (b.now, b.before, b.changed));
                assert!(a.there.iter().zip(&b.there).all(|(x, y)| (x - y).abs() < 1e-4), "{a:?} {b:?}");
            }
            for _ in 0..word() {
                let (main, column, kinds, seen) = (word() != 0, word() as usize, word(), word());
                let n = word() as usize;
                let planes: Vec<[f32; 4]> = rows::<4>(&mut word, n).iter().map(|r| r.map(f)).collect();
                let (masks, words) = (if main { 4 } else { 2 }, instances.div_ceil(32));
                let card: Vec<Vec<u32>> = (0..masks).map(|_| (0..words).map(|_| word()).collect()).collect();
                let mut ours = vec![vec![0u32; words]; masks];
                let mut out: Vec<&mut [u32]> = ours.iter_mut().map(|x| &mut x[..]).collect();
                let from = std::time::Instant::now();
                for _ in 0..20 {
                    s.masks(&planes, if main { Asks::Main { kinds, views: seen } } else { Asks::Shadow { views: seen, column } }, &mut out);
                }
                took += from.elapsed().as_secs_f64() / 20.0;
                for k in 0..words {
                    if main {
                        assert_eq!(card[0][k] & !ours[0][k], 0, "an instance the card sees isn't seen here");
                        hidden += (ours[0][k] & !card[0][k]).count_ones() as u64;
                    }
                    for m in main as usize..masks {
                        assert_eq!(card[m][k], ours[m][k] & if main { card[0][k] } else { u32::MAX });
                        bits += card[m][k].count_ones() as u64;
                    }
                }
                views += 1;
            }
        }
        assert_eq!(at, b.len());
        println!("{views} views, {bits} bits the same, {hidden} more seen in the main view; {:.0} us in all", took * 1e6);
    }
}
