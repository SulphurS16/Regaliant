//! What hangs on the world in a game's interface: the bar over an enemy, the mark on the one looked at, the numbers of a blow.
//!
//! The game draws all of it flat, where its camera of that frame sees what it belongs to. In a picture between two frames the camera and the enemy are on their way, so it has to go along: left where
//! the frame has it, it shakes against the enemy with every turn of the camera, half a step to and fro (found 2026-12-24, 5 to 12 points of 2560 in a fight).
//!
//! All that is known is where each piece of the interface stands in the picture, frame by frame, and the cameras: the frame before's, the frame's, the picture's. (A piece is a card of four corners: one
//! draw may hold the bars of three enemies and the player's emblem, whatever has the same texture.) How far a mark went from the last frame to this one is the camera's doing (its turn, and its way
//! divided by how far off the enemy is) and the enemy's own. The camera's part is known for the picture; the enemy's goes on as it was.
//! - How far off it is comes out of the steps in which the camera went aside, each weighed by how much it can say: the enemy's own steps are in them too. It needn't be right: what it gets wrong in the
//!   camera's part it puts into the enemy's, and only the change from one step to the next is off by it.
//! - A mark is taken to hang on the world once it went as the camera says, and no longer once it stood exactly still, or glided evenly, while the world went by: what is the interface's own, a bar of
//!   the player's, a menu, an emblem that turns, stays. (Not once it hardly moved: a camera that follows an enemy keeps the mark on it in its place, but never exactly.) What doesn't move at all to
//!   the side, or up and down, is the interface's own too: the end of a bar that fills glides along it, now and then just as fast as the world.
//! - What is put somewhere else, a mark that goes over to another enemy or a menu's cursor, stays for the picture: nothing goes on.

use crate::Rows;
use std::collections::HashMap;

/// A piece of the interface: what it is drawn by and with, and how far it reaches in the picture, from -1 to 1 across it and upwards.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Mark {
    pub key: u64,
    pub low: [f32; 2],
    pub high: [f32; 2],
}

/// A camera as the interface needs it: where it stands and looks (columns: to its right, up, ahead, its place), how large something a metre wide is a metre ahead.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Eye {
    pub back: Rows,
    pub scale: [f32; 2],
}

impl Eye {
    fn axis(&self, k: usize) -> [f64; 3] {
        [0, 1, 2].map(|r| self.back[r][k] as f64)
    }
    /// The place so far ahead that is seen here.
    fn place(&self, seen: [f64; 2], ahead: f64) -> [f64; 3] {
        let (right, up, fwd, at) = (self.axis(0), self.axis(1), self.axis(2), self.axis(3));
        [0, 1, 2].map(|k| at[k] + ahead * (fwd[k] + right[k] * seen[0] / self.scale[0] as f64 + up[k] * seen[1] / self.scale[1] as f64))
    }
    /// Where a place is seen, and how far ahead it is.
    fn sees(&self, p: [f64; 3]) -> Option<([f64; 2], f64)> {
        let at = self.axis(3);
        let v = [0, 1, 2].map(|k| p[k] - at[k]);
        let on = |k: usize| self.axis(k).iter().zip(v).map(|(a, b)| a * b).sum::<f64>();
        let ahead = on(2);
        (ahead > 0.05).then(|| ([on(0) / ahead * self.scale[0] as f64, on(1) / ahead * self.scale[1] as f64], ahead))
    }
}

/// What a mark is taken to be off where nothing says it, how far wrong that may be (one divided by metres), and between what it may be (metres).
const AHEAD: f64 = 5.0;
const UNSURE: f64 = 0.1;
const NEAREST: f64 = 0.7;
const FURTHEST: f64 = 80.0;
/// A step of less is none (a fifth of a point of 2560).
const STILL: f64 = 0.00015;
/// The engine puts some marks on whole points of the layer, 3840 of them across: a step of less may be none.
const ROUNDED: f64 = 1.75 * 2.0 / 3840.0;
/// So far at most from one frame to the next, a mark is taken for the same.
const REACH: f64 = 0.35;
/// So near a place the game named a mark is what it put there (a quarter of the picture's height is 0.5).
const NEXT_TO: f64 = 0.3;
/// How far what it belongs to may go by itself in a sixtieth of a second to be believed at once (15 points of 2560); further, it has to go as it did before.
const OWN: f64 = 0.012;
/// What it goes by itself wanes in so many sixtieths: of its last step 0.54 went on in the next one of 72 ms (3,000 steps of enemies in a fight, examples/marks.rs, 2026-12-24).
const WANES: f64 = 7.0;

/// A mark of the last frame's.
#[derive(Clone, Copy, Debug)]
struct Known {
    mark: Mark,
    /// What of its last step wasn't the camera's (None: it wasn't there before), and that where it goes on (None: it was put there).
    step: Option<[f64; 2]>,
    own: Option<[f64; 2]>,
    /// How far ahead of the camera it is, and how far wrong that may be (one divided by metres, squared).
    ahead: f64,
    unsure: f64,
    /// How sure it is that it goes with the world: above 1 it does.
    sure: i8,
}

impl Known {
    fn hangs(&self) -> bool {
        self.sure > 1
    }
    /// How far it is to go from the last frame's camera `a` to this one's `b`.
    fn expected(&self, a: &Eye, b: &Eye) -> [f64; 2] {
        let (then, own) = (middle(&self.mark), self.own.unwrap_or([0.0; 2]));
        let camera = if self.hangs() { b.sees(a.place(then, self.ahead)).map_or([0.0; 2], |x| less(x.0, then)) } else { [0.0; 2] };
        [camera[0] + own[0], camera[1] + own[1]]
    }
}
/// So sure at most: a few steps that say the opposite change it.
const SURE: i8 = 6;

#[derive(Default)]
pub struct Marks {
    known: Vec<Known>,
    eye: Option<Eye>,
    /// How much of what those that hang on the world went by themselves goes on.
    on: f64,
}

fn middle(m: &Mark) -> [f64; 2] {
    [0, 1].map(|k| (m.low[k] as f64 + m.high[k] as f64) / 2.0)
}
fn long(v: [f64; 2]) -> f64 {
    v[0].hypot(v[1])
}
fn less(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

/// How far a mark went, by what was to be expected of it: by its middle (one that turns), or by the end that went as expected (a bar that empties keeps one).
fn step(from: &Mark, to: &Mark, expected: [f64; 2]) -> [f64; 2] {
    [0, 1].map(|k| {
        let (low, high) = ((to.low[k] - from.low[k]) as f64, (to.high[k] - from.high[k]) as f64);
        [(low + high) / 2.0, low, high].into_iter().min_by(|a, b| (a - expected[k]).abs().total_cmp(&(b - expected[k]).abs())).unwrap()
    })
}

impl Marks {
    /// The marks of the next frame, in the order they are drawn, with its camera; `sixtieths`: how long its step was.
    pub fn frame(&mut self, eye: Eye, l: &[Mark], sixtieths: f64) {
        let before = self.eye.filter(|_| sixtieths > 0.0);
        let pairs = pair(&self.known, &|k| before.map_or([0.0; 2], |e| k.expected(&e, &eye)), l);
        let known: Vec<Known> = l
            .iter()
            .zip(pairs)
            .map(|(m, k)| match (k.map(|k| self.known[k]), before) {
                // (The interface's own, as it was.)
                (Some(was), Some(_)) if !was.hangs() && was.mark == *m => Known { step: Some([0.0; 2]), own: Some([0.0; 2]), ..was },
                (Some(was), Some(e)) => follow(&was, m, &e, &eye, sixtieths),
                (Some(was), None) => Known { mark: *m, step: None, own: None, ..was },
                _ => Known { mark: *m, step: None, own: None, ahead: AHEAD, unsure: UNSURE * UNSURE, sure: 0 },
            })
            .collect();
        (self.known, self.eye, self.on) = (known, Some(eye), (-sixtieths / WANES).exp());
    }

    /// How far each mark of the last frame is from there in a picture with this camera, so far on the way to the next frame (`part`, in the last step's length). None: it stays.
    pub fn at(&self, eye: &Eye, part: f64) -> Vec<Option<[f32; 2]>> {
        let Some(here) = self.eye else { return vec![None; self.known.len()] };
        self.known
            .iter()
            .map(|k| {
                let camera = if k.hangs() {
                    let seen = middle(&k.mark);
                    less(eye.sees(here.place(seen, k.ahead))?.0, seen)
                } else {
                    [0.0; 2]
                };
                let (own, part) = (k.own.unwrap_or([0.0; 2]), if k.hangs() { part * self.on } else { part });
                let all = [camera[0] + part * own[0], camera[1] + part * own[1]];
                (long(all) > STILL && long(all) < REACH as f64).then(|| all.map(|x| x as f32))
            })
            .collect()
    }

    /// How far a mark of the frame that comes now has to go, whose interface was laid out for the camera `laid` and whose picture is drawn from `drawn`: a view that was turned since. None: it is the
    /// interface's own, or wasn't there before.
    pub fn along(&self, m: &Mark, laid: &Eye, drawn: &Eye) -> Option<[f32; 2]> {
        let before = self.eye?;
        let far = |k: &Known, by: [f64; 2]| (0..2).map(|a| (m.low[a] as f64 - k.mark.low[a] as f64 - by[a]).abs() + (m.high[a] as f64 - k.mark.high[a] as f64 - by[a]).abs()).sum::<f64>() / 2.0;
        let (d, k) = self.known.iter().filter(|k| k.mark.key == m.key).map(|k| (far(k, k.expected(&before, laid)).min(far(k, [0.0; 2])), k)).min_by(|a, b| a.0.total_cmp(&b.0))?;
        if !k.hangs() || d >= REACH as f64 {
            return None;
        }
        let seen = middle(m);
        let by = less(drawn.sees(laid.place(seen, camera_ahead(laid, &before, middle(&k.mark), k.ahead)))?.0, seen);
        (long(by) > STILL && long(by) < 2.0 * REACH as f64).then(|| by.map(|x| x as f32))
    }

    /// Where the game itself says how far ahead something is that it put a mark on: across and up in the picture, metres. What stands next to such a place is as far.
    pub fn said(&mut self, l: &[[f32; 3]]) {
        for k in self.known.iter_mut().filter(|k| k.hangs()) {
            let at = middle(&k.mark);
            let near = l.iter().map(|p| (long([(p[0] as f64 - at[0]) * 1.78, p[1] as f64 - at[1]]), p[2])).min_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((_, ahead)) = near.filter(|n| n.0 < NEXT_TO) {
                (k.ahead, k.unsure) = ((ahead as f64).clamp(NEAREST, FURTHEST), 1e-6);
            }
        }
    }

    /// How many the last frame had, and how many of them go with the world.
    pub fn len(&self) -> usize {
        self.known.len()
    }
    pub fn is_empty(&self) -> bool {
        self.known.is_empty()
    }
    /// How far one goes on by itself in a step like the last (diagnosis, as the next).
    pub fn own(&self, i: usize) -> Option<[f64; 2]> {
        self.known.get(i)?.own
    }
    /// What is taken of one, in words.
    pub fn told(&self, i: usize) -> String {
        self.known.get(i).map_or(String::new(), |k| format!("{}, {:.1} m off, by itself {:?}", if k.hangs() { "goes with the world" } else { "the interface's own" }, k.ahead, k.own.map(|v| v.map(|x| (12800.0 * x).round() / 10.0))))
    }
    pub fn hanging(&self) -> usize {
        self.known.iter().filter(|k| k.hangs()).count()
    }
}

/// Which mark of the last frame each of these was: what stands exactly where one stood, and of the others the nearest to where it was to be `expected`.
fn pair(was: &[Known], expected: &dyn Fn(&Known) -> [f64; 2], l: &[Mark]) -> Vec<Option<usize>> {
    // (Most of it stands at the same place in the order too.)
    let mut out: Vec<Option<usize>> = l.iter().enumerate().map(|(i, m)| (was.get(i)?.mark == *m).then_some(i)).collect();
    let mut taken: Vec<bool> = (0..was.len()).map(|j| out.get(j).is_some_and(|x| x.is_some())).collect();
    if out.iter().any(|x| x.is_none()) {
        let exact = |m: &Mark| (m.key, [m.low[0], m.low[1], m.high[0], m.high[1]].map(f32::to_bits));
        let mut there: HashMap<_, Vec<usize>> = HashMap::new();
        was.iter().enumerate().rev().filter(|(j, _)| !taken[*j]).for_each(|(j, k)| there.entry(exact(&k.mark)).or_default().push(j));
        for (i, m) in l.iter().enumerate() {
            if out[i].is_none() && let Some(j) = there.get_mut(&exact(m)).and_then(|v| v.pop()) {
                (out[i], taken[j]) = (Some(j), true);
            }
        }
    }
    let rest: Vec<(usize, [f32; 2])> = was.iter().enumerate().filter(|(j, _)| !taken[*j]).map(|(j, k)| (j, expected(k).map(|x| x as f32))).collect();
    let new = out.iter().filter(|x| x.is_none()).count();
    if new * rest.len() > 200_000 {
        return out;
    }
    let mut near: Vec<(f64, usize, usize)> = Vec::new();
    for (i, m) in l.iter().enumerate().filter(|(i, _)| out[*i].is_none()) {
        for &(j, by) in rest.iter().filter(|x| was[x.0].mark.key == m.key) {
            let k = &was[j].mark;
            let far = |by: [f32; 2]| (0..2).map(|a| ((m.low[a] - k.low[a] - by[a]).abs() + (m.high[a] - k.high[a] - by[a]).abs()) as f64).sum::<f64>() / 2.0;
            let d = far(by).min(far([0.0; 2]));
            if d < REACH {
                // (Of two as near, those that stand at the same place in the order.)
                near.push((d + 1e-6 * i.abs_diff(j) as f64, i, j));
            }
        }
    }
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (_, i, j) in near {
        if out[i].is_none() && !taken[j] {
            (out[i], taken[j]) = (Some(j), true);
        }
    }
    out
}

/// How a mark went on from the last frame's camera `a` to this one's `b`.
fn follow(was: &Known, m: &Mark, a: &Eye, b: &Eye, sixtieths: f64) -> Known {
    let then = middle(&was.mark);
    // How far it would have gone if it had stood in the world, so far off.
    let stood = |ahead: f64| b.sees(a.place(then, ahead)).map(|x| less(x.0, then));
    let turned = stood(1e6).unwrap_or([0.0; 2]);
    let s = step(&was.mark, m, was.expected(a, b));
    // How far off it is, by the step: the camera's way aside, divided by that (both directions together; a hair's breadth says nothing).
    let off = |over: f64| (1.0 / over.max(1.0 / FURTHEST)).clamp(NEAREST, FURTHEST);
    let (mut found, mut ahead, mut unsure) = (None, was.ahead, was.unsure);
    if let Some(one) = stood(AHEAD).map(|v| less(v, turned).map(|x| x * AHEAD)) {
        // (One metre off it would have gone `one` aside, `ahead` off so much less.)
        let rest = less(s, turned);
        let strength = one[0] * one[0] + one[1] * one[1];
        if strength > 25.0 * STILL * STILL * AHEAD * AHEAD {
            let over = (rest[0] * one[0] + rest[1] * one[1]) / strength;
            found = Some(off(over));
            // (The enemy's own step may have made half of what is believed at once.)
            let noise = (0.5 * OWN * sixtieths).powi(2) / strength;
            let weight = was.unsure / (was.unsure + noise);
            ahead = off(1.0 / was.ahead + weight * (over.clamp(0.0, 1.0 / NEAREST) - 1.0 / was.ahead));
            unsure = ((1.0 - weight) * was.unsure + (0.004 * sixtieths).powi(2)).min(UNSURE * UNSURE);
        }
    }
    // Whether it goes with the world, by how wrong each of the two is about this step: that it went as the camera makes a thing go that far off, and that it stood or went on evenly.
    let by = |ahead: f64| stood(ahead).unwrap_or([0.0; 2]);
    let best = by(found.unwrap_or(was.ahead));
    let wrong = long(less(s, best));
    let along = (0..2).any(|k| m.low[k] == was.mark.low[k] && m.high[k] == was.mark.high[k] && best[k].abs() > ROUNDED);
    let even = long(s).min(was.step.filter(|_| !was.hangs()).map_or(f64::MAX, |l| long(less(s, l))));
    let sure = if along {
        (was.sure - 3).max(-SURE)
    } else if long(s) > 12.0 * STILL && wrong < 0.4 * long(s) {
        // (A few points may be chance: twice, then.)
        (was.sure + if long(s) > 60.0 * STILL { 2 } else { 1 }).min(SURE)
    } else if even < 4.0 * STILL && wrong > 20.0 * STILL {
        (was.sure - 3).max(-SURE)
    } else {
        was.sure
    };
    let hangs = sure > 1;
    let own = if hangs { less(s, by(ahead)) } else { s };
    // What goes on: a small step at once, a long one if it was like that before.
    let last = was.step.filter(|_| was.hangs() == hangs);
    let steady = last.is_some_and(|l| long(less(own, l)) <= 0.5 * long(own) + 0.25 * OWN * sixtieths);
    // (Of the interface's own, what glides as a whole: an emblem that turns isn't pushed.)
    let whole = (0..2).all(|k| ((m.low[k] - was.mark.low[k]) - (m.high[k] - was.mark.high[k])).abs() < 2.0 * STILL as f32);
    let goes_on = if hangs { steady || long(own) <= OWN * sixtieths } else { steady && whole };
    Known { mark: *m, step: Some(own), own: goes_on.then_some(own), ahead: camera_ahead(b, a, then, ahead), unsure, sure }
}

/// How far ahead of `b` what `a` saw `ahead` of it is.
fn camera_ahead(b: &Eye, a: &Eye, seen: [f64; 2], ahead: f64) -> f64 {
    b.sees(a.place(seen, ahead)).map_or(ahead, |x| x.1.clamp(NEAREST, FURTHEST))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Someone who stands here looks that way (degrees round the upright, up).
    fn eye(at: [f64; 3], round: f64, up: f64) -> Eye {
        let (r, u) = (round.to_radians(), up.to_radians());
        let fwd = [r.sin() * u.cos(), u.sin(), r.cos() * u.cos()];
        let right = [r.cos(), 0.0, -r.sin()];
        let top = [-r.sin() * u.sin(), u.cos(), -r.cos() * u.sin()];
        Eye { back: std::array::from_fn(|k| [right[k] as f32, top[k] as f32, fwd[k] as f32, at[k] as f32]), scale: [1.0, 1.78] }
    }
    fn bar(key: u64, e: &Eye, p: [f64; 3]) -> Mark {
        let s = e.sees(p).unwrap().0;
        Mark { key, low: [(s[0] - 0.035) as f32, (s[1] - 0.003) as f32], high: [(s[0] + 0.035) as f32, (s[1] + 0.003) as f32] }
    }
    fn off(m: &Mark, by: Option<[f32; 2]>, right: [f64; 2]) -> f64 {
        let (at, by) = (middle(m), by.unwrap_or([0.0; 2]));
        // (In points of 2560.)
        1280.0 * long(less([at[0] + by[0] as f64, at[1] + by[1] as f64], right))
    }

    /// The player walks round an enemy that walks too, faster and slower: the bar is where the enemy is in the picture between.
    #[test]
    fn a_bar_goes_with_its_enemy() {
        let (mut m, mut worst) = (Marks::default(), 0.0f64);
        let own = Mark { key: 1, low: [-0.9, 0.9], high: [-0.6, 0.92] };
        let round = |t: f64| 40.0 * (0.9 * t).sin();
        let cam = |t: f64| {
            let a = round(t).to_radians();
            eye([-3.5 * a.sin(), 1.6, -3.5 * a.cos()], round(t), -4.0)
        };
        let enemy = |t: f64| [0.3 * (1.3 * t).sin(), 1.9, 0.4 * t.sin()];
        for n in 0..240 {
            let t = n as f64 / 60.0;
            let e = cam(t);
            let b = bar(2, &e, enemy(t));
            m.frame(e, &[own, b], 1.0);
            let on = t + 0.5 / 60.0;
            let there = m.at(&cam(on), 0.5);
            assert_eq!(there[0], None, "the player's own bar stays");
            if n >= 2 {
                worst = worst.max(off(&b, there[1], cam(on).sees(enemy(on)).unwrap().0));
            }
        }
        assert!(worst < 0.7, "{worst} points off");
        assert_eq!(m.hanging(), 1);
    }

    /// The camera stands and then turns all at once, as a mouse does it: the mark goes along with the first picture, not a step behind.
    #[test]
    fn a_quick_turn() {
        let mut m = Marks::default();
        let p = [0.5, 1.4, 6.0];
        let turn = [0.0, 0.8, 1.5, 1.5, 1.5, 1.5, 7.0, 13.0, 13.4, 13.4];
        for (n, w) in turn.windows(2).enumerate() {
            let e = eye([0.0, 1.6, 0.0], w[0], 0.0);
            let b = bar(5, &e, p);
            m.frame(e, &[b], 1.0);
            let on = eye([0.0, 1.6, 0.0], (w[0] + w[1]) / 2.0, 0.0);
            if n >= 1 {
                let d = off(&b, m.at(&on, 0.5)[0], on.sees(p).unwrap().0);
                assert!(d < 0.5, "step {n}: {d} points off");
            }
        }
    }

    /// The frame is drawn with a newer turn of the view than its interface was laid out for: the bar stands at the enemy all the same, from the third frame on; the player's own stays.
    #[test]
    fn a_view_turned_since() {
        let mut m = Marks::default();
        let own = Mark { key: 2, low: [-0.9, 0.9], high: [-0.6, 0.92] };
        let p = [0.5, 1.4, 6.0];
        let cam = |a: f64| eye([-3.5 * a.to_radians().sin(), 1.6, -3.5 * a.to_radians().cos()], a, -4.0);
        for n in 0..40 {
            let a = 2.0 * n as f64;
            let (laid, drawn) = (cam(a), cam(a + 3.0));
            let b = bar(2, &laid, p);
            let by = m.along(&b, &laid, &drawn);
            assert_eq!(m.along(&own, &laid, &drawn), None);
            if n > 2 {
                let d = off(&b, by, drawn.sees(p).unwrap().0);
                assert!(d < 1.0, "frame {n}: {d} points off");
            }
            m.frame(laid, &[own, b], 1.0);
            m.said(&[[middle(&b)[0] as f32, middle(&b)[1] as f32 - 0.05, laid.sees(p).unwrap().1 as f32]]);
        }
    }

    /// The mark goes over to another enemy, a cursor to another line: nothing goes on from there.
    #[test]
    fn what_is_put_somewhere_else_stays() {
        let mut m = Marks::default();
        let still = eye([0.0, 1.6, 0.0], 0.0, 0.0);
        let one = |x: f32| Mark { key: 7, low: [x, 0.0], high: [x + 0.02, 0.03] };
        for x in [0.0, 0.0, 0.2, 0.2] {
            m.frame(still, &[one(x)], 1.0);
            assert_eq!(m.at(&still, 0.5), vec![None], "at {x}");
        }
        // (What glides on by itself does go on.)
        for k in 0..6 {
            m.frame(still, &[one(0.2 + 0.01 * k as f32)], 1.0);
        }
        let d = m.at(&still, 0.5)[0].unwrap();
        assert!((d[0] - 0.005).abs() < 1e-4 && d[1].abs() < 1e-6, "{d:?}");
    }

    /// The player's own bar fills just as fast as the world goes by: its end glides along it and stays the interface's.
    #[test]
    fn a_bar_that_fills() {
        let mut m = Marks::default();
        for n in 0..60 {
            // (4 points a step to the right; the camera turns to the left as fast.)
            let e = eye([0.0, 1.6, 0.0], -0.18 * n as f64, 5.0);
            let x = -0.8 + 0.0031 * n as f32;
            m.frame(e, &[Mark { key: 1, low: [x, 0.88], high: [x + 0.024, 0.9] }], 1.0);
            assert_eq!(m.hanging(), 0, "step {n}");
        }
        let d = m.at(&eye([0.0, 1.6, 0.0], -0.18 * 59.5, 5.0), 0.5)[0].unwrap();
        assert!((d[0] - 0.00155).abs() < 1e-4 && d[1] == 0.0, "{d:?}");
    }

    /// A bar that empties keeps its left end; three alike keep their enemies when the first is gone.
    #[test]
    fn a_bar_that_empties_and_three_alike() {
        let a = Mark { key: 1, low: [0.1, 0.5], high: [0.3, 0.51] };
        let b = Mark { key: 1, low: [0.11, 0.5], high: [0.26, 0.51] };
        assert!((step(&a, &b, [0.012, 0.0])[0] - 0.01).abs() < 1e-6);
        // (One that turns: its outline breathes, its middle goes on.)
        let (c, d) = (Mark { key: 2, low: [0.0, 0.0], high: [0.1, 0.1] }, Mark { key: 2, low: [0.0, -0.01], high: [0.12, 0.11] });
        assert!((step(&c, &d, [0.011, 0.0])[0] - 0.01).abs() < 1e-6 && step(&c, &d, [0.011, 0.0])[1].abs() < 1e-6);
        let of = |x: f32| Mark { key: 3, low: [x, 0.0], high: [x + 0.05, 0.01] };
        let was: Vec<Known> = [-0.5, 0.0, 0.4].map(|x| Known { mark: of(x), step: None, own: None, ahead: AHEAD, unsure: 0.0, sure: SURE }).to_vec();
        assert_eq!(pair(&was, &|_| [0.0; 2], &[of(0.01), of(0.41)]), vec![Some(1), Some(2)]);
        // (The camera turned: all three went as far as two of them are apart.)
        assert_eq!(pair(&was, &|_| [0.38, 0.0], &[of(-0.12), of(0.38), of(0.78)]), vec![Some(0), Some(1), Some(2)]);
        assert_eq!(pair(&was, &|_| [0.38, 0.0], &[of(0.4), of(0.38)]), vec![Some(2), Some(1)]);
    }
}
