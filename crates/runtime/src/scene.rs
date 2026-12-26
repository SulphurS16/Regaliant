//! Scenes of a few seconds, staged and played by the game's own clock (tests only).
//!
//! `scene <file> [quit]` on the control channel plays the scenes of a file one after another, each at several frame rates: the player (and an enemy, held in front of them) are put in place,
//! stand for a moment, then buttons and sticks come at their times by the game's clock, however long the frames really take (`speeds::Lengths`). Every frame of it is written down as it lies in
//! memory (`scenes/<scene>-<rate>.bin` in the run's folder, read by a script): the characters, what moves them, every attack that is alive. So the same blow, fall or walk can be put side by side
//! at 60, 240 and jumping frames a second. (After another port of the owner's, its `scene.rs`.)
//!
//! A file:
//! ```text
//! scene <name> rates=60,240,rough secs=3 [settle=1.5]
//!   at <x> <y> <z> <yaw> [held]     where the player stands, degrees (0 looks along -z, 90 along -x; held: put there again and again until 0.7 s before the scene, for places whose ground has to
//!                                   be loaded first)
//!   camera <yaw>                    the camera's turn, degrees
//!   foe <metres> [<nth nearest>|#<number, hex>] [free] [thinks]   an enemy in front of the player, held there until it is hit (free: put there once), without a thought (thinks: it plays as ever)
//!   reach <from> <to> <step>        the foe's distance is looked for at which the blow no longer hits
//!   <seconds> press <buttons> <seconds>
//!   <seconds> stick l|r <x> <y> <seconds>
//!   <seconds> do <control command>
//! end
//! ```

use crate::gamestep::base;
use crate::input::PadState;
use crate::mem::readable;
use crate::speeds::Lengths;
use parking_lot::Mutex;

/// The characters' manager: a pointer to it; the list of all (+0x18, how many +0x24), the player (+0x258).
const CHARACTERS: u64 = 0x27c_f378;
/// Puts a character somewhere: itself, the place, the turn (radians), 16 bytes each.
const PLACE: u64 = 0x32_9b90;
/// The attacks' manager: a list of them (+0, how many +8).
const ATTACKS: u64 = 0x27d_e038;
/// What is written down of a character, of what moves it and its body, and of an attack.
const PARTS: [usize; 4] = [0x800, 0x300, 0x400, 0x730];
/// A character's health, and the most it can have.
const HEALTH: u64 = 0x710;
const HEALTHY: u64 = 0x718;
/// Whether a character thinks (what the game's scripts call `EnableLogic`): the character, 0 or 1.
const THINK: u64 = 0x33_1700;

#[derive(Clone, Debug, PartialEq)]
enum What {
    Press(u32),
    Stick(bool, i32, i32),
    Do(String),
}

/// An enemy: the nth nearest, or by its number.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Who {
    Near(usize),
    Number(u32),
}

#[derive(Clone, Debug, Default)]
struct Scene {
    name: String,
    rates: Vec<Lengths>,
    secs: f64,
    settle: f64,
    at: Option<[f32; 4]>,
    held: bool,
    camera: Option<f32>,
    foe: Option<(f32, Who, bool)>,
    /// The foe goes about its business.
    thinks: bool,
    reach: Option<[f32; 3]>,
    steps: Vec<(f64, f64, What)>,
}

fn parse(text: &str) -> Result<Vec<Scene>, String> {
    let mut out: Vec<Scene> = Vec::new();
    let mut open = false;
    for (n, l) in text.lines().enumerate() {
        let l = l.split("//").next().unwrap_or("").trim();
        let w: Vec<&str> = l.split_whitespace().collect();
        let bad = || format!("line {}: '{l}'", n + 1);
        let num = |k: usize| w.get(k).and_then(|v| v.parse::<f32>().ok()).ok_or_else(bad);
        match w.first() {
            None => continue,
            Some(&"scene") => {
                let mut s = Scene { name: w.get(1).ok_or_else(bad)?.to_string(), secs: 3.0, settle: 1.5, rates: vec![Lengths::Even(60)], ..Default::default() };
                for o in &w[2..] {
                    match o.split_once('=') {
                        Some(("rates", v)) => s.rates = v.split(',').map(|r| Lengths::parse(r).ok_or_else(bad)).collect::<Result<_, _>>()?,
                        Some(("secs", v)) => s.secs = v.parse().map_err(|_| bad())?,
                        Some(("settle", v)) => s.settle = v.parse().map_err(|_| bad())?,
                        _ => return Err(bad()),
                    }
                }
                out.push(s);
                open = true;
                continue;
            }
            Some(&"end") => {
                open = false;
                continue;
            }
            _ => {}
        }
        let Some(s) = out.last_mut().filter(|_| open) else { return Err(bad()) };
        match w[0] {
            "at" => {
                s.at = Some([num(1)?, num(2)?, num(3)?, num(4)?]);
                s.held = w.contains(&"held");
            }
            "camera" => s.camera = Some(num(1)?),
            "foe" => {
                let who = match w.get(2) {
                    Some(n) if n.starts_with('#') => Who::Number(u32::from_str_radix(&n[1..], 16).map_err(|_| bad())?),
                    n => Who::Near(n.and_then(|v| v.parse().ok()).unwrap_or(0)),
                };
                s.foe = Some((num(1)?, who, !w.contains(&"free")));
                s.thinks = w.contains(&"thinks");
            }
            "reach" => s.reach = Some([num(1)?, num(2)?, num(3)?]),
            t => {
                let t: f64 = t.parse().map_err(|_| bad())?;
                let (secs, what) = match *w.get(1).ok_or_else(bad)? {
                    "press" => {
                        let mut b = 0;
                        for n in w.get(2).ok_or_else(bad)?.split('+') {
                            b |= crate::input::button_bit(n).ok_or_else(bad)?;
                        }
                        (num(3)? as f64, What::Press(b))
                    }
                    "stick" => (num(5)? as f64, What::Stick(w.get(2) == Some(&"r"), num(3)? as i32, num(4)? as i32)),
                    "do" => (0.0, What::Do(w[2..].join(" "))),
                    _ => return Err(bad()),
                };
                s.steps.push((t, secs, what));
            }
        }
    }
    Ok(out)
}

/// One playing of a scene.
struct Take {
    scene: Scene,
    rate: Lengths,
    /// The foe's distance, and while the reach is looked for the nearest that missed and the farthest that hit.
    metres: f32,
    looked: Option<(f32, f32)>,
}

struct Stage {
    left: std::collections::VecDeque<Take>,
    now: Option<Take>,
    /// By the game's clock since the scene was set: below 0 it settles.
    clock: f64,
    frames: u64,
    foe: u64,
    foe_health: i32,
    hit: Option<f64>,
    film: Vec<u8>,
    quit: bool,
    told: String,
}

static STAGE: Mutex<Option<Stage>> = Mutex::new(None);

fn rd<T: Copy>(a: u64) -> Option<T> {
    // SAFETY: asked just now whether it can be read.
    readable(a, std::mem::size_of::<T>() as u64).then(|| unsafe { (a as *const T).read_unaligned() })
}

/// All characters of the place there is, the player first; none in the title.
fn characters() -> Vec<u64> {
    let Some(m) = rd::<u64>(base() + CHARACTERS).filter(|m| *m != 0) else { return Vec::new() };
    let Some(player) = rd::<u64>(m + 0x258).filter(|p| *p != 0) else { return Vec::new() };
    let (list, n) = (rd::<u64>(m + 0x18).unwrap_or(0), rd::<i32>(m + 0x24).unwrap_or(0).clamp(0, 4096));
    let mut out = vec![player];
    out.extend((0..n as u64).filter_map(|k| rd::<u64>(list + 8 * k)).filter(|c| *c != 0 && *c != player));
    out
}

/// What moves a character, and its body.
fn moved_by(c: u64) -> (u64, u64) {
    let ctl = rd::<u64>(c + 0x38).unwrap_or(0);
    (ctl, if ctl != 0 { rd::<u64>(ctl + 0x20).unwrap_or(0) } else { 0 })
}
fn place(c: u64) -> Option<[f32; 4]> {
    let (_, body) = moved_by(c);
    (body != 0).then(|| rd::<[f32; 4]>(body + 0x20)).flatten()
}
fn health(c: u64) -> i32 {
    rd::<i32>(c + HEALTH).unwrap_or(0)
}

fn put(c: u64, at: [f32; 3], yaw: f32) {
    #[repr(align(16))]
    struct Four([f32; 4]);
    let (p, a) = (Four([at[0], at[1], at[2], 1.0]), Four([0.0, yaw, 0.0, 0.0]));
    // SAFETY: the function the game's own command for it uses, on the thread and at the point of the frame where that runs.
    let f: extern "sysv64" fn(u64, *const Four, *const Four) = unsafe { std::mem::transmute(base() + PLACE) };
    f(c, &p, &a);
}

/// Control `scene <file> [quit]`, `scene who`: everybody there is.
pub fn command(a: &[&str]) -> Result<(), String> {
    match a {
        ["who"] => {
            let l = characters();
            let at = l.first().and_then(|p| place(*p)).unwrap_or_default();
            for (k, c) in l.iter().enumerate() {
                let p = place(*c).unwrap_or_default();
                let far = ((p[0] - at[0]).powi(2) + (p[1] - at[1]).powi(2) + (p[2] - at[2]).powi(2)).sqrt();
                crate::info!("scene: {k} {c:#x} number {:#x} at {:.2} {:.2} {:.2}, {far:.1} m away, health {}, turn {:?}", rd::<u32>(c + 8).unwrap_or(0), p[0], p[1], p[2], health(*c), rd::<[f32; 4]>(moved_by(*c).1 + 0x30));
            }
            Ok(())
        }
        [file, rest @ ..] => {
            let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
            let mut left = std::collections::VecDeque::new();
            for s in parse(&text)? {
                for r in s.rates.clone() {
                    let metres = s.reach.map_or(s.foe.map_or(0.0, |f| f.0), |r| r[0]);
                    left.push_back(Take { looked: s.reach.map(|r| (r[1], r[0])), scene: s.clone(), rate: r, metres });
                }
            }
            crate::info!("scene: {} takes of {file}", left.len());
            *STAGE.lock() = Some(Stage { left, now: None, clock: 0.0, frames: 0, foe: 0, foe_health: 0, hit: None, film: Vec::new(), quit: rest.contains(&"quit"), told: String::new() });
            Ok(())
        }
        _ => Err("usage: scene <file> [quit] | who".into()),
    }
}

/// A frame of the game's begins that lasts `step` seconds of its time.
pub fn frame(step: f64) {
    let mut g = STAGE.lock();
    let Some(s) = g.as_mut() else { return };
    let l = characters();
    if l.is_empty() {
        return;
    }
    if s.now.is_none() {
        let Some(t) = s.left.pop_front() else {
            crate::speeds::lengths(None);
            crate::info!("scene: all takes are done\n{}", s.told);
            if let Some(d) = crate::run_dir() {
                let _ = std::fs::write(d.join("scenes.txt"), &s.told);
            }
            let quit = s.quit;
            *g = None;
            drop(g);
            if quit {
                // (The script around the run waits for this.)
                crate::info!("dsport-script: done");
            }
            return;
        };
        crate::speeds::lengths(Some(t.rate.clone()));
        (s.clock, s.frames, s.hit) = (-t.scene.settle, 0, None);
        s.film.clear();
        s.foe = 0;
        if let Some(at) = t.scene.at {
            put(l[0], [at[0], at[1], at[2]], at[3].to_radians());
        }
        if let Some((_, Who::Number(n), _)) = t.scene.foe {
            s.foe = l[1..].iter().copied().find(|c| rd::<u32>(c + 8) == Some(n)).unwrap_or(0);
        }
        if let Some((_, Who::Near(nth), _)) = t.scene.foe {
            let p = place(l[0]).unwrap_or_default();
            let mut near: Vec<(f32, u64)> = l[1..].iter().filter(|c| health(**c) > 0).filter_map(|c| place(*c).map(|q| ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2), *c))).collect();
            near.sort_by(|a, b| a.0.total_cmp(&b.0));
            // (The one the last take had stays the one.)
            s.foe = near.get(nth).map_or(0, |c| c.1);
        }
        // Nobody else does anything, and both are as well as they can be.
        for c in l[1..].iter().filter(|c| rd::<u64>(**c + 0x38).is_some_and(|b| b != 0)) {
            // SAFETY: the game's own function for a character of its list.
            let f: extern "sysv64" fn(u64, u32) = unsafe { std::mem::transmute(base() + THINK) };
            f(*c, (*c == s.foe && t.scene.thinks) as u32);
        }
        for c in [l[0], s.foe].into_iter().filter(|c| *c != 0) {
            if let Some(n) = rd::<i32>(c + HEALTHY).filter(|n| *n > 0) {
                // SAFETY: read just now.
                unsafe { ((c + HEALTH) as *mut i32).write_unaligned(n) };
            }
        }
        s.now = Some(t);
        return;
    }
    let t = s.now.as_ref().unwrap();
    s.clock += step;
    s.frames += 1;
    let settled = s.clock >= -1e-9;
    if let (Some(at), true) = (t.scene.at, t.scene.held && s.clock < -0.7) {
        put(l[0], [at[0], at[1], at[2]], at[3].to_radians());
    }
    if let (Some(yaw), false) = (t.scene.camera, settled) {
        crate::camhook::turn_to(yaw.to_radians());
    }
    if let (Some((_, _, hold)), Some(at)) = (t.scene.foe, t.scene.at) {
        if s.foe != 0 && (!settled || hold && s.hit.is_none()) {
            let yaw = at[3].to_radians();
            // (Whoever is turned by an angle looks along (-sin, -cos).)
            let p = [at[0] - t.metres * yaw.sin(), at[1], at[2] - t.metres * yaw.cos()];
            let q = place(s.foe).unwrap_or_default();
            // (Only sideways: it stands on the ground by its own weight.)
            if (q[0] - p[0]).abs() + (q[2] - p[2]).abs() > 0.004 {
                put(s.foe, [p[0], if settled || s.frames > 8 { q[1] } else { p[1] }, p[2]], yaw + std::f32::consts::PI);
            }
        }
    }
    if !settled {
        s.foe_health = health(s.foe);
        return;
    }
    // What this frame's place in the scene is: as written, before anything of it is played.
    for (at, _, w) in &t.scene.steps {
        if let What::Do(c) = w {
            if *at <= s.clock && *at > s.clock - step {
                crate::control::later(c.clone());
            }
        }
    }
    film(&mut s.film, s.clock, step, &[l[0], s.foe]);
    if s.hit.is_none() && s.foe != 0 && health(s.foe) != s.foe_health {
        s.hit = Some(s.clock);
    }
    if s.clock < t.scene.secs {
        return;
    }
    // The take is over.
    let t = s.now.take().unwrap();
    let lost = s.foe_health - health(s.foe);
    let p = place(l[0]).unwrap_or_default();
    let line = format!("{} at {}: {} frames; foe at {:.3} m, {}; the player at {:.3} {:.3} {:.3}, health {}", t.scene.name, t.rate, s.frames, t.metres, s.hit.map_or("not hit".into(), |h| format!("hit at {h:.4} s, {lost} taken")), p[0], p[1], p[2], health(l[0]));
    crate::info!("scene: {line}");
    s.told += &(line + "\n");
    if let Some(d) = crate::run_dir() {
        let d = d.join("scenes");
        let _ = std::fs::create_dir_all(&d);
        let name = if t.looked.is_some() { format!("{}-{}-{:.3}.bin", t.scene.name, t.rate.name(), t.metres) } else { format!("{}-{}.bin", t.scene.name, t.rate.name()) };
        let film = std::mem::take(&mut s.film);
        std::thread::spawn(move || std::fs::write(d.join(name), film));
    }
    if let (Some((miss, hit)), Some([from, _, least])) = (t.looked, t.scene.reach) {
        let (miss, hit) = if s.hit.is_some() { (miss, t.metres.max(hit)) } else { (t.metres.min(miss), hit) };
        // (Halved until it is known to `least`; that the first place is hit has to be seen too.)
        let first = t.metres == from;
        if first && s.hit.is_none() {
            s.told += &format!("{} at {}: not even hit at {from:.2} m\n", t.scene.name, t.rate);
        } else if miss - hit > least {
            s.left.push_front(Take { metres: (miss + hit) / 2.0, looked: Some((miss, hit)), ..t });
        } else {
            let line = format!("{} at {}: reaches {hit:.3} m, not {miss:.3}", t.scene.name, t.rate);
            crate::info!("scene: {line}");
            s.told += &(line + "\n");
        }
    }
}

/// The buttons and sticks of the scene, as of the frame under way.
pub fn pad(st: &mut PadState) {
    let g = STAGE.lock();
    let Some(s) = g.as_ref() else { return };
    let Some(t) = &s.now else { return };
    for (at, secs, w) in &t.scene.steps {
        // (The first frame past the moment, as a press by hand.)
        if s.clock + 1e-6 < *at || s.clock + 1e-6 >= at + secs {
            continue;
        }
        match w {
            What::Press(b) => st.buttons |= b,
            What::Stick(right, x, y) => {
                let v = ((128 + x).clamp(0, 255) as u8, (128 + y).clamp(0, 255) as u8);
                if *right { (st.rx, st.ry) = v } else { (st.lx, st.ly) = v }
            }
            What::Do(_) => {}
        }
    }
}

/// A frame as it lies in memory: when, how long, then each character with what moves it and its body (all zero where there is none), then the attacks that are alive.
fn film(out: &mut Vec<u8>, clock: f64, step: f64, who: &[u64]) {
    if out.len() > 600 << 20 {
        return;
    }
    let mut alive = Vec::new();
    if let Some(m) = rd::<u64>(base() + ATTACKS).filter(|m| *m != 0) {
        let (list, n) = (rd::<u64>(m).unwrap_or(0), rd::<u32>(m + 8).unwrap_or(0).min(1024));
        for k in 0..n as u64 {
            let Some(a) = rd::<u64>(list + 8 * k).filter(|a| *a != 0) else { continue };
            if rd::<u64>(a + 8).unwrap_or(0) != 0 && rd::<i32>(a + 0x28).unwrap_or(-1) != -1 && alive.len() < 32 {
                alive.push(a);
            }
        }
    }
    for v in [clock.to_bits(), step.to_bits(), alive.len() as u64] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let mut part = |a: u64, n: usize| {
        let at = out.len();
        out.resize(at + n, 0);
        if a != 0 && readable(a, n as u64) {
            // SAFETY: asked just now; the game's thread is ours here.
            unsafe { std::ptr::copy_nonoverlapping(a as *const u8, out[at..].as_mut_ptr(), n) };
        }
    };
    for c in who {
        let (ctl, body) = if *c != 0 { moved_by(*c) } else { (0, 0) };
        part(*c, PARTS[0]);
        part(ctl, PARTS[1]);
        part(body, PARTS[2]);
    }
    for a in alive {
        part(a, PARTS[3]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_of_scenes() {
        let l = parse("// what\nscene blow rates=60,90/300,rough secs=2\n at 1 2 3 90\n foe 1.5 #1000000a free\n reach 1 3 0.02\n 0.5 press r1 0.1\n 1 stick l 0 -127 2.5\nend\nscene b\n 0 do shot x\nend\n").unwrap();
        assert_eq!(l.len(), 2);
        assert_eq!((l[0].at, l[0].foe, l[0].reach, l[0].secs), (Some([1.0, 2.0, 3.0, 90.0]), Some((1.5, Who::Number(0x1000_000a), false)), Some([1.0, 3.0, 0.02]), 2.0));
        assert_eq!(l[0].rates, vec![Lengths::Even(60), Lengths::Turns(vec![90, 300]), Lengths::Rough]);
        assert_eq!(l[0].steps.len(), 2);
        assert_eq!(l[0].steps[1], (1.0, 2.5, What::Stick(false, 0, -127)));
        assert!(parse("scene a\n nonsense\n").is_err() && parse("at 1 2 3 4").is_err());
    }
}
