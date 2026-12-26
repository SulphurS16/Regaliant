//! Blows touch what they touch on the console, at any frame rate.
//!
//! The game checks what a blow touches once a frame (0x3cd2b0): its capsule, turned as it is now, is cast from where it was in the frame before to where it is now, and how it turned in between is
//! left out. A sword's point comes a metre and more round in a sixtieth of a second, so what the capsule sweeps over depends on the moments the frames fall on, and at 60 a second it is another
//! stretch than at 240. The console plays at 60, its animations begin on a frame, and the windows in which a blow counts begin on every second one.
//!
//! So with shorter frames a blow checks at the console's moments: as its window opens, and each sixtieth of a second of the animation after that, its capsule as it is at that moment, made up
//! from the frames on either side, cast from where it was at the moment before. What an attack hits then no longer goes by the frame rate, and neither do the speeds the game works out from the
//! way between two checks (how hard it hits, which way somebody is thrown). Shots, clouds and whatever else no point of a body carries check once a frame, as made.
//! (After another port of the owner's, `attacks.rs` as of `7c16906`, whose game has the same events.)
//!
//! A blow (0x730 bytes): its number +0, its shape that is in use +8, the capsule +0x18, whose it is +0x28, what it met in the last check +0x40, the point of the body that carries it +0x5fc
//! (-1: none), where it is +0x610 and was +0x620, the way back from this frame's pose to the last one's +0x630 (three rows, valid with +0x67b), the blow it hangs on +0x6a0.

use crate::own::{own, rd, wr};
use parking_lot::Mutex;
use std::arch::x86_64::__m128;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

own! {
    event(also): 0x35a070, fn(u64, u64), event;
    cast(also): 0x3c8270, fn(f32, u64) -> u64, cast;
    met(also): 0x3c8450, fn(f32, u64), met;
}

/// A frame of the console's, in seconds.
const CONSOLE: f32 = 1.0 / 59.94;
/// Clears what a blow met in its last check (its list at +0x40); the blow with a number (the attacks' manager, the number).
const CLEAR: u64 = 0xbd_5c50;
const FIND: u64 = 0x3c_f0d0;
const ATTACKS: u64 = 0x27d_e038;
/// (`attacks plain`: every frame, as the game has it.)
static PLAIN: AtomicBool = AtomicBool::new(false);
/// Frames begun, and blows checked, checks left out, checks at a moment between two frames.
static FRAME: AtomicU64 = AtomicU64::new(0);
static DID: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

type Pose = [[f32; 4]; 4];

/// An event that makes or keeps a blow, as seen in a frame: whose it is, the slot that holds the blow's number, when its window begins, the animation's moments as the frame before left it and now.
#[derive(Clone, Copy, Debug)]
struct Event {
    who: u64,
    slot: u64,
    start: f32,
    from: f32,
    to: f32,
    frame: u64,
}

/// A blow as of the frame it was last seen in: its pose then, its pose at its last check, at which frame of the console's since its window began, how long ago (for one no event keeps).
#[derive(Clone, Copy, Debug)]
struct Blow {
    at: u64,
    number: u32,
    frame: u64,
    pose: Pose,
    checked: Pose,
    k: i32,
    since: f32,
    /// In this frame: whether it checks, from which pose.
    due: Option<Pose>,
}

static EVENTS: Mutex<Vec<Event>> = Mutex::new(Vec::new());
static BLOWS: Mutex<Vec<Blow>> = Mutex::new(Vec::new());

/// A frame of the game's begins.
pub fn frame() {
    FRAME.fetch_add(1, Relaxed);
}
/// How many have begun.
pub fn now() -> u64 {
    FRAME.load(Relaxed)
}

/// The animation's events, one call for each that is on (the listener with its character at +0x10; the event: kind +0, numbers +8, the animation's moments +0x10 and +0x14, whether it begins +0x18, its
/// window +0x20). Kinds 1 and 5 make blows, by the weapon (the slot is its second number) and by the body (its first).
extern "sysv64" fn event(listener: u64, e: u64) {
    // SAFETY: the game's own arguments, read as its handler reads them.
    unsafe {
        let kind = rd::<i32>(e);
        if (kind == 1 || kind == 5) && !PLAIN.load(Relaxed) {
            let (numbers, from, to, window, who) = (rd::<u64>(e + 8), rd::<f32>(e + 0x10), rd::<f32>(e + 0x14), rd::<u64>(e + 0x20), rd::<u64>(listener + 0x10));
            if numbers != 0 && window != 0 && who != 0 && crate::mem::readable(window, 8) {
                let slot = rd::<u32>(if kind == 1 { numbers + 4 } else { numbers }) as u64;
                let (start, end) = (rd::<f32>(window), rd::<f32>(window + 4));
                // (What it should look like; else the blow goes by the time since it was made.)
                if slot < 4 && start.is_finite() && (0.0..1000.0).contains(&start) && start <= end && from <= to {
                    let e = Event { who, slot, start, from, to, frame: FRAME.load(Relaxed) };
                    let mut l = EVENTS.lock();
                    l.retain(|x| e.frame.saturating_sub(x.frame) < 30 && !(x.who == who && x.slot == slot));
                    l.push(e);
                }
            }
        }
    }
    if let Some(f) = own::event() {
        f(listener, e);
    }
}

/// The event of this frame that keeps a blow, or the blow it hangs on.
unsafe fn keeping(a: u64, frame: u64) -> Option<Event> {
    // SAFETY: the game's blows, found and linked as its own code goes through them (0x3c8a10).
    unsafe {
        let base = crate::own::base();
        let find: extern "sysv64" fn(u64, u32) -> u64 = std::mem::transmute(base + FIND);
        let mut root = a;
        for _ in 0..8 {
            match find(rd::<u64>(base + ATTACKS), rd::<u32>(root + 0x6a0)) {
                0 => break,
                up => root = up,
            }
        }
        let number = rd::<u32>(root);
        EVENTS.lock().iter().find(|e| e.frame == frame && rd::<u32>(e.who + 0x5d4 + e.slot * 12) == number).copied()
    }
}

/// The console's next check of a blow checked last at the console's frame `k` of its window (which begins at `start`, by the animation's clock), in a frame that takes the animation from `from` to `to`
/// and lasts `frames` of the console's: which frame of the console's it is, and how far into this frame its moment lies (0: where the frame before left the animation, 1: now). None in this frame.
fn console_check(start: f32, k: i32, from: f32, to: f32, frames: f32) -> Option<(i32, f32)> {
    let went = to - from.max(0.0);
    if !(went > 0.0 && frames > 0.0) {
        return None;
    }
    // (The animation in a frame of the console's, at its present pace.)
    let step = went / frames;
    let moment = start + (k + 1) as f32 * step;
    (moment <= to + step * 1e-3).then(|| (k + 1, ((moment - from.max(0.0)) / went).clamp(0.0, 1.0)))
}

/// A turn as a unit quaternion (x, y, z, w), from a matrix's first three rows.
fn quaternion(m: &Pose) -> [f32; 4] {
    let (a, b, c, d, e, f, g, h, i) = (m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2]);
    let t = a + e + i;
    let q = if t > 0.0 {
        let s = (t + 1.0).sqrt() * 2.0;
        [(h - f) / s, (c - g) / s, (d - b) / s, s / 4.0]
    } else if a > e && a > i {
        let s = (1.0 + a - e - i).sqrt() * 2.0;
        [s / 4.0, (b + d) / s, (c + g) / s, (h - f) / s]
    } else if e > i {
        let s = (1.0 + e - a - i).sqrt() * 2.0;
        [(b + d) / s, s / 4.0, (f + h) / s, (c - g) / s]
    } else {
        let s = (1.0 + i - a - e).sqrt() * 2.0;
        [(c + g) / s, (f + h) / s, s / 4.0, (d - b) / s]
    };
    let n = q.iter().map(|v| v * v).sum::<f32>().sqrt();
    q.map(|v| v / n)
}

/// The rows of the turn a unit quaternion stands for (the other way round to `quaternion`).
fn rows([x, y, z, w]: [f32; 4]) -> [[f32; 3]; 3] {
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

/// The pose a share `t` of the way from `a` to `b`: the place on the straight way, the turn the shortest way round. (Rows: the three axes, then the place.)
fn between(a: &Pose, b: &Pose, t: f32) -> Pose {
    let (p, mut q) = (quaternion(a), quaternion(b));
    let mut d: f32 = p.iter().zip(&q).map(|(x, y)| x * y).sum();
    if d < 0.0 {
        q = q.map(|v| -v);
        d = -d;
    }
    let (s, u) = if d > 0.9995 {
        (1.0 - t, t)
    } else {
        let angle = d.min(1.0).acos();
        (((1.0 - t) * angle).sin() / angle.sin(), (t * angle).sin() / angle.sin())
    };
    let mut r = [0.0f32; 4];
    for k in 0..4 {
        r[k] = p[k] * s + q[k] * u;
    }
    let n = r.iter().map(|v| v * v).sum::<f32>().sqrt();
    let turn = rows(r.map(|v| v / n));
    let mut m = *b;
    for i in 0..3 {
        m[i][..3].copy_from_slice(&turn[i]);
        m[3][i] = a[3][i] + (b[3][i] - a[3][i]) * t;
    }
    m
}

/// The way from pose `b` back to pose `a` as the game keeps it (three rows for points as columns): a point that `b` has at p, `a` had at rows x p.
fn way_back(a: &Pose, b: &Pose) -> [[f32; 4]; 3] {
    // (p in b's own axes, then out of a's. The axes are rows, all at right angles and of length one.)
    let mut m = [[0.0f32; 4]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = (0..3).map(|k| a[k][i] * b[k][j]).sum();
        }
        m[i][3] = a[3][i] - (0..3).map(|j| m[i][j] * b[3][j]).sum::<f32>();
    }
    m
}
/// The pose that lies `m` (`way_back`) back from `b`.
fn before(m: &[[f32; 4]; 3], b: &Pose) -> Pose {
    let mut p = *b;
    for k in 0..4 {
        for i in 0..3 {
            p[k][i] = (0..3).map(|j| m[i][j] * b[k][j]).sum::<f32>() + if k == 3 { m[i][3] } else { 0.0 };
        }
    }
    p
}

/// The pose of a blow's shape, and that put to another one (its table's +0x30 and +0x10; +0x38: where it is then).
unsafe fn pose(a: u64) -> Pose {
    // SAFETY: the shape's own functions, called as the game calls them.
    unsafe {
        let shape = rd::<u64>(a + 8);
        let f: extern "sysv64" fn(*mut Pose, u64) -> u64 = std::mem::transmute(rd::<u64>(rd::<u64>(shape) + 0x30));
        #[repr(align(16))]
        struct Room(Pose);
        let mut out = Room([[0.0; 4]; 4]);
        f(&mut out.0, shape);
        out.0
    }
}
unsafe fn put(a: u64, p: &Pose) -> [f32; 4] {
    // SAFETY: as above.
    unsafe {
        let shape = rd::<u64>(a + 8);
        let table = rd::<u64>(shape);
        #[repr(align(32))]
        struct Room(Pose);
        let p = Room(*p);
        let set: extern "sysv64" fn(u64, *const Pose) = std::mem::transmute(rd::<u64>(table + 0x10));
        set(shape, &p.0);
        let place: extern "sysv64" fn(u64) -> __m128 = std::mem::transmute(rd::<u64>(table + 0x38));
        std::mem::transmute(place(shape))
    }
}

/// Whether a blow goes by the console's moments: a point of a body carries it, and it is no shot of its own.
unsafe fn ours(a: u64) -> bool {
    // SAFETY: the game's blow, its fields as its own functions read them.
    unsafe { !PLAIN.load(Relaxed) && rd::<u64>(a + 8) != 0 && rd::<u64>(a + 0x30) == 0 && rd::<i32>(a + 0x5fc) >= 0 && rd::<i32>(a + 0x28) != -1 && rd::<i32>(a + 0x664) < 0 && rd::<u8>(a + 0x608) == 0 }
}

/// What a blow may touch in this frame (0x3c8270, once a frame for each that is alive, after all of them have moved on): the cast to be made, 0 for none.
extern "sysv64" fn cast(dt: f32, a: u64) -> u64 {
    let Some(f) = own::cast() else { return 0 };
    // SAFETY: the game's blow, as its own function reads it.
    if dt <= 0.0 || unsafe { !ours(a) } {
        return f(dt, a);
    }
    // SAFETY: as above; its fields put back by `met`.
    unsafe {
        let (frame, number, now) = (FRAME.load(Relaxed), rd::<u32>(a), pose(a));
        let e = keeping(a, frame);
        let frames = dt / CONSOLE;
        let mut l = BLOWS.lock();
        l.retain(|x| frame.saturating_sub(x.frame) < 30 && (x.at != a || x.number == number && x.frame + 1 == frame));
        let old = l.iter().position(|x| x.at == a);
        // Which pose it checks with, from which, and at which frame of the console's.
        let (posed, from, k, since) = match (old.map(|i| l[i]), e) {
            // Made in this frame: where it was as its window opened.
            (None, e) => {
                let back = rd::<[[f32; 4]; 3]>(a + 0x630);
                let t = e.filter(|e| rd::<u8>(a + 0x67b) == 1 && e.from >= 0.0 && e.to > e.from && e.start > e.from && e.start <= e.to).map(|e| (e.start - e.from) / (e.to - e.from));
                let p = t.map_or(now, |t| between(&before(&back, &now), &now, t));
                // (With the console's frames and longer ones the game's own check is the one of this frame, and moments that lie in it are over with it.)
                let k = e.map_or(0, |e| if e.to > e.from { ((e.to - e.start) / ((e.to - e.from) / frames) + 1e-3).floor().max(0.0) as i32 } else { 0 });
                if frames >= 0.99 { (Some(now), now, k, 0.0) } else { (Some(p), p, 0, 0.0) }
            }
            (Some(x), Some(e)) if frames < 0.99 => match console_check(e.start, x.k, e.from, e.to, frames) {
                Some((k, t)) => (Some(between(&x.pose, &now, t)), x.checked, k, 0.0),
                None => (None, now, x.k, x.since + dt),
            },
            // No event keeps it: once a frame of the console's has gone by, at that moment.
            (Some(x), None) if frames < 0.99 => {
                let since = x.since + dt;
                if since >= CONSOLE * 0.999 { (Some(between(&x.pose, &now, 1.0 - ((since - CONSOLE) / dt).clamp(0.0, 1.0))), x.checked, x.k + 1, (since - CONSOLE).max(0.0)) } else { (None, now, x.k, since) }
            }
            // A frame as long as the console's or longer: as it is now, from its last check.
            (Some(x), e) => {
                let gone = e.map_or(0, |e| if e.to > e.from { ((e.to - e.start) / ((e.to - e.from) / frames) + 1e-3).floor().max(0.0) as i32 } else { 0 });
                (Some(now), x.checked, gone.max(x.k + 1), 0.0)
            }
        };
        let i = old.unwrap_or_else(|| {
            l.push(Blow { at: a, number, frame, pose: now, checked: now, k: 0, since: 0.0, due: None });
            l.len() - 1
        });
        let x = &mut l[i];
        (x.frame, x.pose, x.k, x.since, x.due) = (frame, now, k, since, posed.map(|_| from));
        let Some(p) = posed else {
            drop(l);
            DID[1].fetch_add(1, Relaxed);
            // Between two checks: nothing is met in this frame.
            let clear: extern "sysv64" fn(u64) = std::mem::transmute(crate::own::base() + CLEAR);
            clear(a + 0x40);
            return 0;
        };
        x.checked = p;
        drop(l);
        DID[0].fetch_add(1, Relaxed);
        if p != now {
            DID[2].fetch_add(1, Relaxed);
        }
        // (Where it was is asked of the shape too: the place it tells need not be its pose's.)
        let was = put(a, &from);
        let here = put(a, &p);
        wr(a + 0x610, here);
        wr(a + 0x620, was);
        if rd::<u8>(a + 0x67b) == 1 {
            wr(a + 0x630, way_back(&from, &p));
        }
        f(dt, a)
    }
}

/// What a blow met in this frame's check (0x3c8450, after the casts): speeds go by the time between two checks, then everything about the blow is as this frame has it.
extern "sysv64" fn met(dt: f32, a: u64) {
    let Some(f) = own::met() else { return };
    let frame = FRAME.load(Relaxed);
    let x = BLOWS.lock().iter().find(|x| x.at == a && x.frame == frame).copied();
    // SAFETY: the game's blow, as `cast` left it.
    unsafe {
        let Some(x) = x.filter(|_| ours(a)) else { return f(dt, a) };
        if x.due.is_none() {
            return;
        }
        f(dt.max(CONSOLE), a);
        if rd::<u64>(a + 8) != 0 && rd::<u32>(a) == x.number {
            let here = put(a, &x.pose);
            wr(a + 0x610, here);
        }
    }
}

/// Control command `attacks console|plain`: blows check at the console's moments (as made), or once a frame as the game has it.
pub fn command(a: &[&str]) -> Result<(), String> {
    match a {
        ["console"] => PLAIN.store(false, Relaxed),
        ["plain"] => PLAIN.store(true, Relaxed),
        _ => return Err("attacks console|plain".into()),
    }
    crate::info!("attacks: {}", a[0]);
    Ok(())
}

pub fn status() -> String {
    let [a, b, c] = [0, 1, 2].map(|k| DID[k].load(Relaxed));
    format!("    blows: {a} checks at the console's moments ({c} between two frames), {b} frames without one\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turned(angle: f32, place: [f32; 3]) -> Pose {
        let (s, c) = angle.sin_cos();
        [[c, 0.0, -s, 0.0], [0.0, 1.0, 0.0, 0.0], [s, 0.0, c, 0.0], [place[0], place[1], place[2], 1.0]]
    }
    fn alike(a: &Pose, b: &Pose) {
        for r in 0..4 {
            for c in 0..4 {
                assert!((a[r][c] - b[r][c]).abs() < 1e-4, "{r} {c}: {a:?} {b:?}");
            }
        }
    }

    #[test]
    fn a_pose_between_two() {
        let (a, b) = (turned(0.2, [0.0, 1.0, 2.0]), turned(1.4, [1.0, 3.0, 2.0]));
        alike(&between(&a, &b, 0.25), &turned(0.5, [0.25, 1.5, 2.0]));
        alike(&between(&a, &b, 1.0), &b);
        alike(&between(&a, &b, 0.0), &a);
        // The shortest way round.
        assert!((between(&turned(3.0, [0.0; 3]), &turned(-3.0, [0.0; 3]), 0.5)[0][0] - std::f32::consts::PI.cos()).abs() < 1e-4);
        // The way back, and back again.
        let m = way_back(&a, &b);
        alike(&before(&m, &b), &a);
        // A point that b carries lies where a carried it.
        let own = [0.3f32, -0.2, 0.9];
        let at = |p: &Pose| -> [f32; 3] { std::array::from_fn(|i| (0..3).map(|k| own[k] * p[k][i]).sum::<f32>() + p[3][i]) };
        let (pa, pb) = (at(&a), at(&b));
        for i in 0..3 {
            assert!(((0..3).map(|j| m[i][j] * pb[j]).sum::<f32>() + m[i][3] - pa[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn checks_fall_on_the_consoles_moments() {
        // A window that opens at 0.4 s of the animation, at 450 frames a second: the frames its next moments lie in, and where.
        let (step, frames) = (1.0 / 450.0, 59.94 / 450.0);
        let (mut found, mut t, mut k) = (Vec::new(), 0.4f32, 0);
        for _ in 0..40 {
            if let Some((n, share)) = console_check(0.4, k, t, t + step, frames) {
                found.push((n, t + share * step));
                k = n;
            }
            t += step;
        }
        assert_eq!(found.len(), 5);
        for (n, at) in found {
            assert!((at - (0.4 + n as f32 / 59.94)).abs() < 2e-5, "{n}: {at}");
        }
        // An animation that goes at half its pace takes twice as long to its next moment.
        assert!(console_check(0.4, 0, 0.4, 0.4 + 0.5 / 120.0, 0.5).is_none());
    }
}
