//! What the game means for one frame of the console's, told anew each frame for the one under way.
//!
//! The console plays at 60 frames a second, and here and there the game's code takes a number for each frame whatever that lasts: a share of the way, a speed that is added, a way that counts
//! as too far. `NUMBERS` lists such numbers: the instructions that read them read ours instead, which lie beside the game's code and are worked out anew as each frame begins. The rest is done
//! by functions of ours before the game's own (`own!`), each named for what it mends. How they were found: docs/native/ENGINE.md, "What goes by the frame".
//!
//! `k`: how many of the console's frames the one under way lasts.

use crate::own::{own, rd, wr};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};

/// A frame of the console's, in seconds.
pub const CONSOLE: f32 = 1.0 / 59.94;

/// How long the frame under way lasts (f32 bits), as the game was told.
static STEP: AtomicU32 = AtomicU32::new(0x3C88_AB86);
/// (`rates off`: as the game has it, to see the difference.)
static OFF: AtomicBool = AtomicBool::new(false);
/// Where our numbers lie (0: nowhere), and how many of them the game's code reads.
static LIVE: AtomicU64 = AtomicU64::new(0);
static READS: AtomicU32 = AtomicU32::new(0);

pub fn step() -> f32 {
    f32::from_bits(STEP.load(Relaxed))
}
pub fn on() -> bool {
    !OFF.load(Relaxed)
}
/// The console's frames in this one; 1 while the port keeps out of it.
pub fn k() -> f32 {
    if on() { step() / CONSOLE } else { 1.0 }
}

/// What is left out of a frame shorter than the console's when something is taken at its beginning for all of it: such things come out larger the longer the frames are, on the average by half a
/// frame. (A speed that fades and is taken at each frame's beginning; a time that ends with the first frame past it.)
pub fn half_frame() -> f32 {
    if on() { (CONSOLE - step()).max(0.0) * 0.5 } else { 0.0 }
}

/// Whether this frame stands for one of the console's: so many of them do as the console shows in the same time, all of them at 60 frames a second and below.
pub fn a_console_frame() -> bool {
    !on() || STANDS.load(Relaxed)
}
static STANDS: AtomicBool = AtomicBool::new(true);
/// How long ago the last of them was (f32 bits).
static SINCE: AtomicU32 = AtomicU32::new(0);
/// Whether a frame of `step` seconds is one of them, so long after the last that was, and how long ago that is then. (No other frame is nearer to its time.)
fn stands(step: f32, since: f32) -> (bool, f32) {
    let since = since + step;
    if since >= CONSOLE - step * 0.5 { (true, (since - CONSOLE).clamp(-CONSOLE, CONSOLE * 0.5)) } else { (false, since) }
}

/// One number of the game's that stands for a frame.
pub struct Number {
    pub name: &'static str,
    /// The instructions that read it, by their places in the game's program.
    pub at: &'static [u32],
    /// Where the game keeps it, and what it is.
    pub place: u32,
    pub was: f32,
    /// What it is for a frame of `k` of the console's.
    pub now: fn(k: f32, was: f32) -> f32,
}

/// So much of the way is made, or taken away, in a frame.
#[allow(dead_code)]
pub fn share(k: f32, was: f32) -> f32 {
    1.0 - (1.0 - was).powf(k)
}
/// So much is left after a frame.
#[allow(dead_code)]
pub fn kept(k: f32, was: f32) -> f32 {
    was.powf(k)
}
/// So much is added in a frame.
#[allow(dead_code)]
pub fn added(k: f32, was: f32) -> f32 {
    was * k
}
/// A speed held against the way made in one frame, over what it lasts: too fast is what was too far for a frame of the console's.
#[allow(dead_code)]
pub fn leap(k: f32, was: f32) -> f32 {
    was / k.min(1.0)
}

pub const NUMBERS: &[Number] = &[
    // (`bodies`: how fast a body may go up before it isn't eased over a step any more, 12 m/s.)
    Number { name: "a step or a leap", at: &[0x386b09], place: 0x237_f010, was: 12.0, now: leap },
    // A body that comes further than that in a second has fallen out of the world, and dies (0xe3d50). Somebody thrown is led to the place before the thrower in one frame: at 450 frames a second
    // 2.2 m were enough.
    Number { name: "out of the world", at: &[0xe3e9c], place: 0x237_e0a8, was: 1000.0, now: leap },
];

/// Eight times the same number each, so that an instruction that takes several at once finds them all.
const WIDTH: u64 = 32;

/// Has the instructions of `NUMBERS` read ours. (`live`: a page beside the game's code that stays writable.)
pub fn install(p: &mut crate::patch::Patcher, live: u64) {
    use iced_x86::{Decoder, DecoderOptions};
    let mut n = 0;
    for (i, x) in NUMBERS.iter().enumerate() {
        let to = live + i as u64 * WIDTH;
        put(to, x.was);
        let its = p.image.get(x.place as usize..x.place as usize + 4).map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        if its != Some(x.was) {
            crate::error!("rates: {}: {its:?} at eboot+{:#x} in place of {} (another program?); left alone", x.name, x.place, x.was);
            continue;
        }
        for &at in x.at {
            let ip = p.base + at as u64;
            let mut d = Decoder::with_ip(64, &p.image[at as usize..at as usize + 16], ip, DecoderOptions::NONE);
            let ins = d.decode();
            if ins.is_invalid() || !ins.is_ip_rel_memory_operand() || ins.ip_rel_memory_address() != p.base + x.place as u64 {
                crate::error!("rates: {}: the instruction at eboot+{at:#x} doesn't read it (another program?); left alone", x.name);
                continue;
            }
            let o = at as usize + d.get_constant_offsets(&ins).displacement_offset();
            let rel = to as i64 - (ip as i64 + ins.len() as i64);
            p.image[o..o + 4].copy_from_slice(&(rel as i32).to_le_bytes());
            n += 1;
        }
    }
    LIVE.store(live, Relaxed);
    READS.store(n, Relaxed);
    crate::info!("rates: {} numbers go by the frame's length now, in {n} places", NUMBERS.len());
}

fn put(at: u64, v: f32) {
    for j in 0..WIDTH / 4 {
        // SAFETY: our own page beside the game's code, read by the game's instructions one number at a time or several.
        unsafe { (*((at + j * 4) as *const AtomicU32)).store(v.to_bits(), Relaxed) };
    }
}

/// A frame of the game's begins that lasts `step` seconds.
pub fn frame(step: f32) {
    if step.is_finite() && step > 0.0 {
        STEP.store(step.to_bits(), Relaxed);
        let (is, since) = stands(step, f32::from_bits(SINCE.load(Relaxed)));
        STANDS.store(is, Relaxed);
        SINCE.store(since.to_bits(), Relaxed);
    }
    crate::bodies::frame();
    agc::known::frame(k());
    let (live, k) = (LIVE.load(Relaxed), k());
    if live != 0 {
        for (i, x) in NUMBERS.iter().enumerate() {
            put(live + i as u64 * WIDTH, if on() { (x.now)(k, x.was) } else { x.was });
        }
    }
}

/// Calls of the game's that ask for the frame's seconds where they stand for one of the console's frames.
pub fn calls() -> Vec<crate::own::Call> {
    vec![crate::own::Call { at: 0x37_af06, of: SECONDS as u32, name: "wear by an effect", ours: wear_seconds as *const () as usize }]
}
/// The game's own: the seconds of the frame under way.
const SECONDS: u64 = 0x147_9490;

/// What an effect takes off a weapon's or an armour's wear, or puts back (0x37ac70), is so much for the frame it comes in, times the frame's seconds: a grindstone gave 75 points at 60 frames a
/// second, 19 at 240. Such a frame is one of the console's at least.
extern "sysv64" fn wear_seconds(clock: u64) -> f32 {
    // SAFETY: the function the call was to, with its own argument.
    let dt = unsafe {
        let f: extern "sysv64" fn(u64) -> f32 = std::mem::transmute(crate::own::base() + SECONDS);
        f(clock)
    };
    if on() && dt > 0.0 { dt.max(CONSOLE) } else { dt }
}

own! {
    push(also): 0x389f40, fn(f32, f32, f32, u64, u64), push;
    effects(also): 0x3da030, fn(f32, u64) -> u64, effects;
    cloud(also): 0x307260, fn(u64, u64, u64) -> u64, cloud;
    stick(also): 0x3ac520, fn(f32, u64, u64), stick;
    motor(also): 0x699980, fn(f32, u64), motor;
}

/// A character's effects go on by a frame (a list from +0x08: the seconds it has left +0, until it works again +4, its state +0x10, its row of the game's tables +0x20, the next +0x28). One whose row
/// gives no time between (+0x1C) works in every frame. Two of those give health back by so many hundredths (+0x90), the knights' and the soldiers' healing: a knight was well again after 0.6 s at 240
/// instead of 2.5. They wait for the console's frames here. The others without a time have to hold in every frame, or come once.
extern "sysv64" fn effects(dt: f32, list: u64) -> u64 {
    let Some(f) = own::effects() else { return 0 };
    if !a_console_frame() && dt > 0.0 {
        // SAFETY: the game's list, gone through as its own function does.
        unsafe {
            let mut e = rd::<u64>(list + 8);
            while e != 0 {
                let row = rd::<u64>(e + 0x20);
                if row != 0 && rd::<f32>(row + 0x1C) == 0.0 && rd::<u32>(row + 0x90) & 0x7FFF_FFFF != 0 && rd::<f32>(e) > 0.0 && rd::<i32>(e + 0x10) >= 2 {
                    // (The game takes this frame off it: it is free again with the next.)
                    wr(e + 4, dt * 0.5);
                }
                e = rd::<u64>(e + 0x28);
            }
        }
    }
    f(dt, list)
}

/// Whether a shot that touches somebody goes on touching them for good (its row's `isEndlessHit`): the clouds of poison, plague and acid.
const ENDLESS: u64 = 0x30_ff80;
/// A shot touches somebody (its interface, the shot at +8; the hit; whom): whether they are noted, so that it doesn't touch them again. A cloud notes nobody and touched them in every frame: poison
/// filled four times as fast at 240. In the frames between the console's it touches nobody here, and nobody is noted.
extern "sysv64" fn cloud(shot: u64, hit: u64, whom: u64) -> u64 {
    let Some(f) = own::cloud() else { return 0 };
    if !a_console_frame() {
        // SAFETY: the game's shot, asked as the game's own function asks it.
        unsafe {
            let endless: extern "sysv64" fn(u64) -> u64 = std::mem::transmute(crate::own::base() + ENDLESS);
            let it = rd::<u64>(shot + 8);
            if it != 0 && endless(it) & 0xFF != 0 {
                return 0;
            }
        }
    }
    f(shot, hit, whom)
}

/// How many places the stick's ring has (6), and which is the newest, of what turns buttons into a character's doing.
const RING: u64 = 0x272_4e78;
const NEWEST: u64 = 0x364;
/// The stick of this frame goes into a ring of the last six, and a roll takes its way from the strongest of five: whoever let go of the stick up to 67 ms before the button still rolled that way
/// on the console, and stepped back at 240, where the ring was full after 17. A place stands for a frame of the console's here: between those the newest is written over.
extern "sysv64" fn stick(dt: f32, who: u64, body: u64) {
    let Some(f) = own::stick() else { return };
    if !a_console_frame() {
        // SAFETY: the game's own fields, as its function goes on to the next of them.
        unsafe {
            let (n, at) = (rd::<i32>(crate::own::base() + RING), rd::<i32>(who + NEWEST));
            if n > 0 && (0..n).contains(&at) {
                wr(who + NEWEST, (at + n - 1) % n);
            }
        }
    }
    f(dt, who, body);
}

/// A controller goes on by a frame. Its small motor runs in a pattern of eight frames (the place in it +0x1C), which are the console's here. And its clock (+0x10, seconds) was a small number added to
/// a growing one every frame: after some hours at 240 frames a second it ran wrong, and held buttons with it. The sum is kept exactly.
static CLOCKS: parking_lot::Mutex<Vec<(u64, f64)>> = parking_lot::Mutex::new(Vec::new());
extern "sysv64" fn motor(dt: f32, pad: u64) {
    let Some(f) = own::motor() else { return };
    // SAFETY: the game's own fields.
    unsafe {
        let (place, clock) = (rd::<i32>(pad + 0x1C), rd::<f32>(pad + 0x10));
        f(dt, pad);
        if !a_console_frame() && rd::<i32>(pad + 0x1C) == (place + 1) & 7 {
            wr(pad + 0x1C, place);
        }
        if on() && dt.is_finite() {
            let mut g = CLOCKS.lock();
            let k = g.iter().position(|x| x.0 == pad).unwrap_or_else(|| {
                g.push((pad, clock as f64));
                g.len() - 1
            });
            // (Set anew by the game, or another controller's place.)
            if (g[k].1 - clock as f64).abs() > 0.5 {
                g[k].1 = clock as f64;
            }
            g[k].1 += dt as f64;
            wr(pad + 0x10, g[k].1 as f32);
        }
    }
}

/// A push is given to a character by a blow: its speed, how long it lasts, over how much of that it fades at its end, the character's body, which way. The way is each frame's speed at its beginning
/// times its length, so at the console's rate it goes half a frame further than the push itself says: the shorter the frames, the less was left of that (a push of 0.04 s lost a sixth at 240).
extern "sysv64" fn push(speed: f32, lasts: f32, fades: f32, body: u64, way: u64) {
    if let Some(f) = own::push() {
        f(speed, if lasts > 0.0 { lasts + half_frame() } else { lasts }, fades, body, way);
    }
}

/// Control command `rates on|off`.
pub fn command(a: &[&str]) -> Result<(), String> {
    match a {
        ["on"] => OFF.store(false, Relaxed),
        ["off"] => OFF.store(true, Relaxed),
        _ => return Err("rates on|off".into()),
    }
    crate::info!("rates: {}", a[0]);
    Ok(())
}

pub fn status() -> String {
    format!("    a frame's numbers: {} in {} places, now for {:.2} of the console's frames\n", NUMBERS.len(), READS.load(Relaxed), k())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// After a second every rate comes to the same.
    #[test]
    fn a_second_at_any_rate() {
        let after = |rate: f32, f: fn(f32, f32) -> f32, was: f32| {
            let k = 59.94 / rate;
            let (mut way, mut left, mut sum) = (0.0f32, 1.0f32, 0.0f32);
            for _ in 0..rate as u32 / 2 {
                way += (1.0 - way) * f(k, was);
                left *= f(k, was);
                sum += f(k, was);
            }
            (way, left, sum)
        };
        for rate in [30.0, 60.0, 120.0, 240.0, 450.0] {
            // (Half a second, 30 of the console's frames.)
            assert!((after(rate, share, 0.1).0 - (1.0 - 0.9f32.powf(30.0))).abs() < 0.01, "{rate}");
            assert!((after(rate, kept, 0.9).1 - 0.9f32.powf(30.0)).abs() < 0.01, "{rate}");
            assert!((after(rate, added, 0.5).2 - 15.0).abs() < 0.3, "{rate}");
        }
        // As many frames stand for the console's as it shows.
        for rates in [vec![30.0f32], vec![60.0], vec![59.94], vec![90.0], vec![144.0], vec![165.0], vec![240.0], vec![450.0], vec![90.0, 300.0]] {
            let (mut n, mut since, mut t, mut k) = (0, 0.0f32, 0.0f32, 0usize);
            while t < 10.0 {
                let step = 1.0 / rates[k % rates.len()];
                let (is, s) = stands(step, since);
                (n, since, t, k) = (n + is as u32, s, t + step, k + 1);
            }
            assert!((n as f32 - 599.4f32.min(k as f32)).abs() < 3.0, "{rates:?}: {n}");
        }
        // A step of 17 cm up in one frame, at 12 m/s at most: no leap at any rate that shows it, nor at 30.
        for rate in [30.0, 60.0, 90.0, 240.0, 450.0] {
            let k = 59.94 / rate;
            assert!(0.17 * rate < leap(k, 12.0), "{rate}");
            assert!(0.3 * rate > leap(k, 12.0) || rate < 45.0, "{rate}");
        }
    }
}
