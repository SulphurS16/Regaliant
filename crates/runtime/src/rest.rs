//! Bodies come to rest after as long as on the console, at any frame rate.
//!
//! The physics library (Havok's, 2019.1) lets a body sleep once it has stayed where it is, and it counts its steps for that, not the time: a body has to stay within a few centimetres for windows of 4,
//! 8, 16 steps and so on, four of each (0x18cd700, asked once a step for each body that is awake). Above 60 frames a second every frame is a step, so at 240 what slides, rolls or tips over slowly
//! stopped four times as early, in the middle of it. Here it counts the console's 60 steps a second at most. (Found in another port of the owner's, `physics.rs` as of `c6c35e2`.)
//!
//! A direction held in the menus goes by the console's frames too. The game's six timers for it (0xdfcb70 and the like, their times named `uiKeyTimer_*`) wait 0.25 s, then move on after 0.1 s, a
//! little sooner every time down to 0.025 s, and begin each wait anew with the first frame that is past it. That is 30 rows a second at 60 frames a second and 40 at 240: a list held for five
//! seconds went 165 rows on instead of 128.

use crate::own::rd;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};

crate::own::own! {
    rests(also): 0x18cd700, fn(u64, u64, u64, u64, u64) -> i32, rests;
    held_a(also): 0xdfcb70, fn(f32, u64, u64, u64, u64, u64, u64, u64, u64) -> u64, held_a;
    held_b(also): 0xdfcca0, fn(f32, u64, u64, u64, u64, u64, u64, u64, u64) -> u64, held_b;
    held_c(also): 0xdfd360, fn(f32, u64, u64, u64, u64) -> u64, held_c;
    held_d(also): 0xdfd4a0, fn(f32, u64, u64, u64, u64) -> u64, held_d;
    held_e(also): 0xdfd5e0, fn(f32, u64, u64, u64, u64) -> u64, held_e;
    held_f(also): 0xdfd720, fn(f32, u64, u64, u64, u64) -> u64, held_f;
}

/// A frame of the console's, in seconds: as often is looked whether a body rests.
const LOOKS: f32 = 1.0 / 60.0;
/// Whether this frame's step is one of those, and how long ago the last was (a float's bits, seconds).
static LOOK: AtomicBool = AtomicBool::new(true);
static SINCE: AtomicU32 = AtomicU32::new(0);
/// (`rest off`: as the game does it by itself, to compare.)
pub static OFF: AtomicBool = AtomicBool::new(false);

/// Whether a step of `step` seconds looks, so long after the last that did, and how long ago it is then.
fn looks(step: f32, since: f32) -> (bool, f32) {
    let since = since + step;
    // (No other step is nearer to the time.)
    if since >= LOOKS - step / 2.0 { (true, (since - LOOKS).clamp(-LOOKS, LOOKS / 2.0)) } else { (false, since) }
}

/// A frame begins whose physics take steps of `step` seconds.
pub fn frame(step: f32, seconds: f32) {
    let (look, since) = looks(step, f32::from_bits(SINCE.load(Relaxed)));
    LOOK.store(look, Relaxed);
    SINCE.store(since.to_bits(), Relaxed);
    note(seconds);
}

/// Whether a body may sleep: all bits set, or none. `state`: what the library keeps of it (its steps in this window at +0xA, the windows it has come through at +0xB, 0xFF: it never sleeps); its motion
/// (what kind it is of at +0x38), the kinds (0x70 bytes each: at +0x38 a quarter of the windows it takes).
extern "sysv64" fn rests(state: u64, motion: u64, kinds: u64, d: u64, turn: u64) -> i32 {
    AWAKE.fetch_add(1, Relaxed);
    if LOOK.load(Relaxed) || OFF.load(Relaxed) {
        return own::rests().map_or(0, |f| f(state, motion, kinds, d, turn));
    }
    // SAFETY: the library's own records, on the thread that works on this body.
    unsafe {
        let (through, kind) = (rd::<u8>(state + 0xB), rd::<u16>(motion + 0x38) as u64);
        answer(through, rd::<u8>(kinds + kind * 0x70 + 0x38))
    }
}
/// What it said when it last looked.
fn answer(through: u8, wanted: u8) -> i32 {
    if through != 0xFF && through as u32 > wanted as u32 * 4 { -1 } else { 0 }
}

// --- A direction held in the menus -----------------------------------------------------------------------------------------

/// What a menu's timer is told of a frame of `dt` seconds: the console's frames only, whole ones (a longer frame counts as it is). A press itself counts at once, whatever it is told.
fn told(dt: f32, look: bool) -> f32 {
    if dt <= 0.0 || !look { dt.min(0.0) } else { dt.max(LOOKS) }
}
fn menu_time(dt: f32) -> f32 {
    if OFF.load(Relaxed) { dt } else { told(dt, LOOK.load(Relaxed)) }
}
/// The timers of nine and of five arguments: the frame's time, then what is pressed, held and counted.
macro_rules! held {
    ($($name:ident($($a:ident),*);)*) => {
        $(extern "sysv64" fn $name(dt: f32, $($a: u64),*) -> u64 {
            own::$name().map_or(0, |f| f(menu_time(dt), $($a),*))
        })*
    };
}
held! {
    held_a(a, b, c, d, e, f, g, h);
    held_b(a, b, c, d, e, f, g, h);
    held_c(a, b, c, d);
    held_d(a, b, c, d);
    held_e(a, b, c, d);
    held_f(a, b, c, d);
}

// --- For development -------------------------------------------------------------------------------------------------------

/// How often the library asked since the last frame: once for each body that is awake.
static AWAKE: AtomicU64 = AtomicU64::new(0);
/// `rest <name> <seconds>`: how many are awake, every quarter of a second of the game's time, for so long.
static TOLD: parking_lot::Mutex<Option<Told>> = parking_lot::Mutex::new(None);
struct Told {
    name: String,
    left: f32,
    since: f32,
    frames: u64,
    awake: u64,
    all: Vec<u32>,
}
pub fn tell(name: &str, seconds: f32) {
    *TOLD.lock() = Some(Told { name: name.into(), left: seconds, since: 0.0, frames: 0, awake: 0, all: vec![] });
}
fn note(seconds: f32) {
    let n = AWAKE.swap(0, Relaxed);
    let mut told = TOLD.lock();
    let Some(t) = told.as_mut() else { return };
    (t.since, t.frames, t.awake, t.left) = (t.since + seconds, t.frames + 1, t.awake + n, t.left - seconds);
    if t.since >= 0.25 {
        t.all.push((t.awake as f64 / t.frames as f64).round() as u32);
        (t.since, t.frames, t.awake) = (t.since - 0.25, 0, 0);
    }
    if t.left <= 0.0 {
        crate::info!("rest {}: bodies awake, every quarter of a second: {:?}", t.name, t.all);
        *told = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rest_is_looked_for_as_often_as_on_the_console() {
        for (rate, want) in [(30.0f32, 30.0), (45.0, 45.0), (60.0, 60.0), (90.0, 60.0), (144.0, 60.0), (165.0, 60.0), (240.0, 60.0), (500.0, 60.0), (1000.0, 60.0)] {
            let (mut since, mut n) = (0.0, 0);
            for _ in 0..(10.0 * rate) as u32 {
                let (look, s) = looks(1.0 / rate, since);
                (since, n) = (s, n + look as u32);
            }
            assert!((n as f32 / 10.0 - want).abs() <= want * 0.02, "{rate}: {n} in ten seconds");
        }
    }

    /// The game's timer (0xdfcb70) over a direction held for `hold` seconds at `rate` frames a second: the rows it moves.
    fn rows(rate: f32, hold: f32, ours: bool) -> u32 {
        let (dt, mut since, mut held, mut wait, mut left, mut n) = (1.0 / rate, 0.0, 0.0f32, 0.0f32, 0.1f32, 1);
        for _ in 0..(hold * rate) as u32 {
            let (look, s) = looks(dt, since);
            since = s;
            let t = if ours { told(dt, look) } else { dt };
            held += t;
            left = (left - t * 0.05).max(0.025);
            if held >= 0.25 {
                wait += t;
                if wait >= left {
                    (n, wait) = (n + 1, 0.0);
                }
            }
        }
        n
    }

    #[test]
    fn a_held_direction_moves_as_many_rows_as_on_the_console() {
        for hold in [1.0, 2.0, 5.0] {
            let want = rows(60.0, hold, false) as i32;
            for rate in [60.0, 90.0, 120.0, 144.0, 165.0, 240.0, 500.0, 1000.0] {
                let n = rows(rate, hold, true) as i32;
                assert!((n - want).abs() <= 1 + want / 50, "{hold} s at {rate}: {n} rows, {want} at 60");
            }
        }
        // (By itself it goes further the more frames there are.)
        assert!(rows(240.0, 5.0, false) > rows(60.0, 5.0, false) * 5 / 4);
        assert_eq!([told(0.0, true), told(0.004, false), told(0.004, true), told(0.033, true)], [0.0, 0.0, LOOKS, 0.033]);
    }

    #[test]
    fn between_two_looks_the_answer_stays() {
        assert_eq!([(0, 4), (16, 4), (17, 4), (254, 4), (255, 4), (1, 0)].map(|(t, w)| answer(t, w)), [0, 0, -1, -1, 0, -1]);
    }
}
