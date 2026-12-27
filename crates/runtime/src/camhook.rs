//! Raw mouse look in the title's gameplay camera (PPSA01341 01.007.000;
//! FINDINGS.md 2026-10-21 evening).
//!
//! The camera system (its update writes the camera's frame at
//! eboot+0x79793b) drives a rig (eboot+0x181b00; mode at +0x84) whose
//! controller at +0x60 runs the gameplay camera: eboot+0x191d70 builds a work
//! context and eboot+0x196d40 runs its stages on it. The stick reader
//! (eboot+0x18bd60) stores the camera stick in the context: +0x120 drives the
//! pitch, +0x124 the yaw, +0x130 is their magnitude and +0x118 "the stick
//! moved this frame", which makes the stages treat the frame as manual
//! camera input (the angles taken against the pivot at +0x100, the auto
//! camera's timers reset). eboot+0x18c590 derives the controller's pitch
//! (+0x130, clamped between +0x1D8 and +0x1D4) and yaw (+0x134) from its
//! positions each frame; eboot+0x18cf00 adds the stick times the frame time
//! times the camera speeds (+0x1EC pitch, +0x1F0 yaw; faster after a ramp at
//! full horizontal tilt), wraps the yaw and clamps the pitch, and the stages
//! after it place the camera from those angles.
//!
//! Raw mouse look (`mouse_look_raw`, `input`): `stick_hook` (in the stick
//! reader) gives the title a negligible stick when mouse motion waits and the
//! stick rests, so the frame counts as manual input, and `apply_hook` (at the
//! end of eboot+0x18cf00) adds the mouse counts to the angles: linear, without
//! smoothing, acceleration or dead zone, independent of the frame rate, the
//! same angle per count on both axes (`input::camera_radians_per_count`).
//! Only while the controller takes stick input freely (it reads a device,
//! +0x2DC, and the context allows manual control, +0x74 bit 9); otherwise the
//! mouse moves the stick as before (`live`).
//!
//! The bow's precision aim (FINDINGS.md 2026-11-06 night): the rig's mode 3 (2 while it
//! blends in) runs its other controller (+0x68, update eboot+0x178300), whose stick stage
//! (eboot+0x176843..0x17692e) adds stick x response x zoom ratio (+0x50 over +0x114) x speed
//! (+0xDC pitch, +0xE0 yaw) x the frame time to its pitch (+0x124, clamped to +0xD4..+0xD0
//! degrees) and yaw (+0x128), both wrapped at 2 pi; the camera follows them. `aim_hook`, after
//! its stores, adds the mouse counts there: 2,000 counts as far as a second of full stick at
//! the aim's yaw speed and zoom, the same angle per count on both axes.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

/// The hooks are in place (`titlefix::apply`).
static READY: AtomicBool = AtomicBool::new(false);
/// The last camera update took stick input freely.
static FREE: AtomicBool = AtomicBool::new(false);
/// When the stick reader last ran (ms since start; 0: never).
static LAST_MS: AtomicU64 = AtomicU64::new(0);
/// Controller fields: pitch and yaw (radians), the pitch limits, manual
/// input's pitch, the base pitch and yaw speeds (radians per second at full
/// tilt), the fast yaw speed, the input device flag.
const PITCH: u64 = 0x130;
const YAW: u64 = 0x134;
const MANUAL_PITCH: u64 = 0x140;
const PITCH_MAX: u64 = 0x1D4;
const PITCH_MIN: u64 = 0x1D8;
const PITCH_SPEED: u64 = 0x1EC;
const YAW_SPEED: u64 = 0x1F0;
const YAW_SPEED_FAST: u64 = 0x208;
const DEVICE: u64 = 0x2DC;
/// Context fields: flags (bit 9: manual control), "the stick moved".
const CTX_FLAGS: u64 = 0x74;
const CTX_STICK_MOVED: u64 = 0x118;
/// A tilt the title takes as input but that turns nothing measurable
/// (1e-20 of full tilt; a normal float).
const TINY_TILT: u32 = 0x1E3C_E508;
/// [camera updates, updates with free stick input, updates given the tiny
/// tilt, updates that took mouse motion, counts x, counts y (absolute), aim
/// updates, aim updates that took mouse motion].
static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// The aim controller's last stick stage (ms since start; 0: never).
static AIM_MS: AtomicU64 = AtomicU64::new(0);
/// Aim controller fields: pitch and yaw (radians), the field of view and its base (their ratio
/// scales the stick), the yaw speed (radians per second at full tilt), the pitch limits (degrees).
const AIM_PITCH: u64 = 0x124;
const AIM_YAW: u64 = 0x128;
const AIM_FOV: u64 = 0x50;
const AIM_FOV_BASE: u64 = 0x114;
const AIM_YAW_SPEED: u64 = 0xE0;
const AIM_PITCH_MAX: u64 = 0xD0;
const AIM_PITCH_MIN: u64 = 0xD4;
/// The aim's pitch rises for downward motion, as the free camera's.
const AIM_PITCH_SIGN: f32 = 1.0;
/// The gameplay camera's controller at its last update with free stick input.
static LAST_CTL: AtomicU64 = AtomicU64::new(0);
/// The controllers seen (the first few logged).
static SEEN: parking_lot::Mutex<Vec<u64>> = parking_lot::Mutex::new(Vec::new());

/// Called once both hooks are installed.
pub fn enable() {
    READY.store(true, Ordering::Release);
}

/// Tests: until when the play camera says where the player and it are (ms as `now_ms`), and what it said last.
static SAYS: AtomicU64 = AtomicU64::new(0);
static SAID: parking_lot::Mutex<([f32; 3], u64)> = parking_lot::Mutex::new(([0.0; 3], 0));
/// Tests: for so many seconds the play camera says where the player is, ten times a second and whenever he is moved by more than a step takes him.
pub fn say(seconds: f32) {
    SAYS.store(now_ms() + (seconds * 1000.0) as u64, Ordering::Relaxed);
}

pub fn saying() -> bool {
    now_ms() <= SAYS.load(Ordering::Relaxed)
}

/// Whether something is where the camera last said the player is (half a metre around, and as he falls).
pub fn near_player(at: [f32; 3]) -> bool {
    let p = SAID.lock().0;
    // (The physics' x goes the other way.)
    (at[0].abs() - p[0].abs()).abs() < 0.6 && (at[2].abs() - p[2].abs()).abs() < 0.6 && (at[1] - p[1]).abs() < 3.0
}

/// Tests: every update of the play camera for a while (`film`), written to cam-<name>.txt in the run's folder: the frame's seconds, yaw and pitch (degrees), its place, the player's, how far it is from
/// him and how far it wants to be, and since when (ms).
struct Film {
    name: String,
    /// What is left of it, in the game's own seconds.
    left: f32,
    lines: Vec<[f32; 12]>,
}
static FILM: parking_lot::Mutex<Option<Film>> = parking_lot::Mutex::new(None);

pub fn film(name: &str, seconds: f32) {
    let before = FILM.lock().replace(Film { name: name.to_string(), left: seconds, lines: Vec::with_capacity(4096) });
    before.into_iter().for_each(filmed);
}

/// A film that is over.
fn filmed(f: Film) {
    let _ = std::thread::Builder::new().name("cam-film".into()).spawn(move || {
        let text: String = f.lines.iter().map(|l| l.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(" ") + "\n").collect();
        if let Some(d) = crate::run_dir() {
            let _ = std::fs::write(d.join(format!("cam-{}.txt", f.name)), text);
        }
        crate::info!("camhook: {} updates of the camera in cam-{}.txt", f.lines.len(), f.name);
    });
}

fn films(ctx: u64, ctl: u64) {
    let Some(mut g) = FILM.try_lock() else { return };
    let Some(f) = g.as_mut() else { return };
    let (v, dt) = (|o: u64| rdf(ctl + o), rdf(ctx + CTX_SECONDS));
    f.left -= dt.max(0.0);
    if f.left >= 0.0 {
        f.lines.push([dt, v(YAW).to_degrees(), v(PITCH).to_degrees(), v(0xE0), v(0xE4), v(0xE8), v(0x90), v(0x94), v(0x98), v(0x174), v(0x178), now_ms() as f32]);
        return;
    }
    let done = g.take();
    drop(g);
    done.into_iter().for_each(filmed);
}

fn says(ctx: u64, ctl: u64) {
    let now = now_ms();
    if now > SAYS.load(Ordering::Relaxed) {
        return;
    }
    let p = [rdf(ctl + 0x90), rdf(ctl + 0x94), rdf(ctl + 0x98)];
    let mut last = SAID.lock();
    let way = (0..3).map(|k| (p[k] - last.0[k]).powi(2)).sum::<f32>().sqrt();
    if way > 0.25 || now - last.1 >= 100 {
        // SAFETY: bytes of the game's camera controller.
        let b = |o: u64| unsafe { ((ctl + o) as *const u8).read_volatile() };
        crate::info!(
            "where: player {:.2} {:.2} {:.2}{}, facing {:.0}, camera {:.2} {:.2} {:.2}, yaw {:.1} pitch {:.1}, flags {:#x}, begun {} {}, step {:.1} ms",
            p[0],
            p[1],
            p[2],
            if way > 0.25 { format!(" (moved {way:.2} m)") } else { String::new() },
            rdf(ctl + 0x80).atan2(rdf(ctl + 0x88)).to_degrees(),
            rdf(ctl + 0xE0),
            rdf(ctl + 0xE4),
            rdf(ctl + 0xE8),
            rdf(ctl + YAW).to_degrees(),
            rdf(ctl + PITCH).to_degrees(),
            rd32(ctx + CTX_FLAGS),
            b(0x12C),
            b(0x12D),
            rdf(ctx + CTX_SECONDS) * 1000.0
        );
        *last = (p, now);
    }
}

/// Which way a test has the camera look at its next update (radians, as bits; no number: as it is).
static TURN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0x7FC0_0000);
/// Tests: the camera looks this way in the frame under way (needs `capture on`).
pub fn turn_to(yaw: f32) {
    TURN.store(yaw.to_bits(), Ordering::Relaxed);
    crate::input::inject_motion(1, 0, 0);
}

fn now_ms() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

/// The gameplay camera takes stick input freely (its last update, within
/// 250 ms, or three frames where those are longer): mouse motion goes to `apply_hook` rather than to the stick. (By the time alone until 2026-12-26: after a frame of a third of a
/// second a mouse on the move pushed the stick over instead, and the camera swung.)
pub fn live() -> bool {
    let lately = |ms: &AtomicU64, flip: &AtomicU64| {
        let t = ms.load(Ordering::Relaxed);
        t != 0 && (now_ms().saturating_sub(t) < 250 || crate::host::FRAMES.load(Ordering::Relaxed).saturating_sub(flip.load(Ordering::Relaxed)) <= 3)
    };
    READY.load(Ordering::Acquire) && (FREE.load(Ordering::Relaxed) && lately(&LAST_MS, &LAST_FLIP) || lately(&AIM_MS, &AIM_FLIP))
}
/// Degrees the mouse has turned the camera since somebody asked last (f32 bits).
static HAND: AtomicU32 = AtomicU32::new(0);
pub fn by_hand() -> f32 {
    f32::from_bits(HAND.swap(0, Ordering::Relaxed))
}
fn swings(yaw: f32, pitch: f32) {
    let more = yaw.hypot(pitch).to_degrees();
    let _ = HAND.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |b| Some((f32::from_bits(b) + more).to_bits()));
}
/// How much of the title's motion blur a view keeps (f32 bits): what the mouse turned smears no farther than the stick does at its fastest, though a hand turns the view many times as fast.
static BLUR: AtomicU32 = AtomicU32::new(1f32.to_bits());
/// The stick held all the way turns the camera so far in a second (degrees; measured, 4.67 rad).
const STICK: f32 = 268.0;
/// The view being made, and the one before it, were turned `degrees` by the mouse in `secs`.
pub fn blurs(degrees: f32, secs: f32) {
    BLUR.store(kept(degrees, secs).to_bits(), Ordering::Relaxed);
}
fn kept(degrees: f32, secs: f32) -> f32 {
    let most = STICK * secs;
    if degrees > most && most > 0.0 { most / degrees } else { 1.0 }
}
/// Before eboot+0x9e7369, `mov r15,[rbp-0C0h]`: half the exposure in seconds (xmm0) that the motion blur of a view goes by.
pub fn blur_code(_: u64) -> Vec<u8> {
    use iced_x86::code_asm::*;
    crate::bodies::with(&BLUR, |a| a.vmulss(xmm0, xmm0, dword_ptr(rax)))
}
/// The frames those two were updated in last.
static LAST_FLIP: AtomicU64 = AtomicU64::new(0);
static AIM_FLIP: AtomicU64 = AtomicU64::new(0);

/// The mouse's counts the way the picture goes: in the mirrored world the title turns the sticks round as it reads the pad, which the mouse goes past.
fn as_shown((dx, dy): (i64, i64)) -> (i64, i64) {
    (if crate::pcsettings::convar::mirrored() { -dx } else { dx }, dy)
}

/// The player's position as the gameplay camera's controller keeps it (+0x90..+0x98; its
/// last update with free stick input within 250 ms): for speed checks (`gamestep::walktest`).
pub fn player_pos() -> Option<[f32; 3]> {
    let ctl = LAST_CTL.load(Ordering::Relaxed);
    let t = LAST_MS.load(Ordering::Relaxed);
    if ctl == 0 || t == 0 || now_ms().saturating_sub(t) > 250 || !FREE.load(Ordering::Relaxed) {
        return None;
    }
    Some([rdf(ctl + 0x90), rdf(ctl + 0x94), rdf(ctl + 0x98)])
}

/// The gameplay camera's yaw (radians; its last update with free stick input within 250 ms):
/// for speed checks (`gamestep::turntest`).
pub fn camera_yaw() -> Option<f32> {
    let ctl = LAST_CTL.load(Ordering::Relaxed);
    let t = LAST_MS.load(Ordering::Relaxed);
    if ctl == 0 || t == 0 || now_ms().saturating_sub(t) > 250 || !FREE.load(Ordering::Relaxed) {
        return None;
    }
    Some(rdf(ctl + YAW))
}

fn rd32(a: u64) -> u32 {
    unsafe { (a as *const u32).read_volatile() }
}

fn rdf(a: u64) -> f32 {
    unsafe { (a as *const f32).read_volatile() }
}

/// The camera's context: the frame's seconds (0.05 at most). Its controller: how far to the picture's side somebody comes in a frame before the camera hangs from the nearest point it may (0.3 m,
/// one of the console's frames), and how much of what is wrong about its distance it makes up in a frame (0.4). By themselves the first had it turn after a runner more slowly in short frames, a circle a
/// sixth wider, and the second had it look ahead wrongly where the frames' lengths jump about, 5 to 30 cm too near in narrow places.
/// (Found 2026-12-26 by running the camera's own code by itself at several rates: docs/native/ENGINE.md, "What goes by the frame".)
const CTX_SECONDS: u64 = 0x44;
const SIDEWAYS: u64 = 0x160;
const CHASE: u64 = 0x1AC;
/// For how long no mouse count came, in the game's seconds (f32 bits).
static QUIET: AtomicU32 = AtomicU32::new(0x3F80_0000);

/// The play camera's controller: its angle of view (from top to bottom, radians), set once when it is made. Everything goes by it from then on: the picture, how far the lens keeps from walls
/// (0x196d40 works that out in every frame), the sun's shadows (0x9e15c0 fits them to any angle, a degree at a time). The context: how far the camera wants to be from the player (metres, 4 as a
/// rule), new in every frame.
const VIEW: u64 = 0x50;
const CTX_WANTED: u64 = 0x13C;
/// The player's choices: the angle (f32 bits, 0: the game's own), the distance as a part of the game's. What the game's own angle is, and what was put in its place.
static ANGLE: AtomicU32 = AtomicU32::new(0);
static FARTHER: AtomicU32 = AtomicU32::new(0x3F80_0000);
static OWN: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

/// Field of View in degrees from side to side of a 16:9 picture (on wider screens the same from top to bottom, and more at the sides), Camera Distance in percent. None: the game's own.
pub fn choose(degrees: Option<u32>, percent: Option<u32>) {
    let angle = degrees.map_or(0.0, |d| 2.0 * (((d as f32).to_radians() * 0.5).tan() * 9.0 / 16.0).atan());
    ANGLE.store(angle.to_bits(), Ordering::Relaxed);
    FARTHER.store((percent.unwrap_or(100) as f32 / 100.0).to_bits(), Ordering::Relaxed);
}

/// At eboot+0x18b739, `mov rax,[rdi]; mov rbx,rdi`: where the play camera goes towards its distance (rdi the context), once a frame. The aim's camera, a talk's close one and the cutscenes' have
/// numbers of their own.
pub extern "sysv64" fn lens_hook(regs: *const u64, _arg: u32) {
    // SAFETY: the registers the hook puts back; the game's camera context and its controller.
    unsafe {
        let ctx = *regs.add(7);
        let ctl = (ctx as *const u64).read_volatile();
        if ctl == 0 {
            return;
        }
        let farther = f32::from_bits(FARTHER.load(Ordering::Relaxed));
        if farther != 1.0 {
            ((ctx + CTX_WANTED) as *mut f32).write_volatile(rdf(ctx + CTX_WANTED) * farther);
        }
        let (now, want) = (rd32(ctl + VIEW), ANGLE.load(Ordering::Relaxed));
        // (Not what was put there last: a camera just made, with the game's own.)
        if now != OWN[1].load(Ordering::Relaxed) {
            OWN[0].store(now, Ordering::Relaxed);
        }
        let own = OWN[0].load(Ordering::Relaxed);
        let to = if want == 0 { own } else { want };
        if to != now && (0.1..2.5).contains(&f32::from_bits(own)) {
            ((ctl + VIEW) as *mut u32).write_volatile(to);
            OWN[1].store(to, Ordering::Relaxed);
        }
    }
}

/// How long ago the eight frames a talk's close camera looks back on went on by one (f32 bits, the game's seconds).
static TALK: AtomicU32 = AtomicU32::new(0);

/// Before eboot+0x181326, `shl eax,4; or eax,r13d`: the last eight frames' hints of a talk (four bits each, eax), this frame's (r13d) going in at the end. One place stands for a frame of the
/// console's here: until that has gone by this frame's hint joins the newest.
pub extern "sysv64" fn talk_hook(regs: *const u64, _arg: u32) {
    let t = f32::from_bits(TALK.load(Ordering::Relaxed)) + crate::rates::step();
    if !crate::rates::on() || t + crate::rates::step() * 0.5 >= crate::rates::CONSOLE {
        TALK.store(0, Ordering::Relaxed);
        return;
    }
    TALK.store(t.to_bits(), Ordering::Relaxed);
    // SAFETY: the registers the hook puts back.
    unsafe {
        let regs = regs as *mut u64;
        let old = *regs as u32;
        *regs = (old >> 4) as u64;
        *regs.add(13) |= (old & 15) as u64;
    }
}

/// In the stick reader (eboot+0x18bd99, after it loaded the stick: rdx its
/// two axes as f32 bits, rbx the context).
pub extern "sysv64" fn stick_hook(regs: *const u64, _arg: u32) {
    let regs = regs as *mut u64;
    let ctx = unsafe { *regs.add(3) };
    let ctl = unsafe { (ctx as *const u64).read_volatile() };
    STATS[0].fetch_add(1, Ordering::Relaxed);
    let free = ctl != 0 && unsafe { ((ctl + DEVICE) as *const u8).read_volatile() } == 1 && rd32(ctx + CTX_FLAGS) & 0x200 != 0;
    FREE.store(free, Ordering::Relaxed);
    LAST_MS.store(now_ms(), Ordering::Relaxed);
    LAST_FLIP.store(crate::host::FRAMES.load(Ordering::Relaxed), Ordering::Relaxed);
    if free {
        crate::host::window::plays();
    }
    let dt = rdf(ctx + CTX_SECONDS);
    if ctl != 0 {
        says(ctx, ctl);
        films(ctx, ctl);
    }
    if ctl != 0 && dt > 0.0 {
        // Two of its numbers stand for a frame of the console's, and are read later in this frame (`rates`).
        let k = if crate::rates::on() { dt / crate::rates::CONSOLE } else { 1.0 };
        // SAFETY: fields of the game's camera controller, set once when it is made.
        unsafe {
            ((ctl + SIDEWAYS) as *mut f32).write_volatile(crate::rates::added(k, 0.3));
            ((ctl + CHASE) as *mut f32).write_volatile(crate::rates::share(k, 0.4));
        }
    }
    if !free {
        return;
    }
    STATS[1].fetch_add(1, Ordering::Relaxed);
    LAST_CTL.store(ctl, Ordering::Relaxed);
    {
        let mut g = SEEN.lock();
        if !g.contains(&ctl) && g.len() < 16 {
            g.push(ctl);
            crate::info!(
                "camhook: controller {ctl:#x}: pitch {:.4} yaw {:.4} (limits {:.4} {:.4}), speeds pitch {:.4} yaw {:.4} fast yaw {:.4} rad/s",
                rdf(ctl + PITCH),
                rdf(ctl + YAW),
                rdf(ctl + PITCH_MIN),
                rdf(ctl + PITCH_MAX),
                rdf(ctl + PITCH_SPEED),
                rdf(ctl + YAW_SPEED),
                rdf(ctl + YAW_SPEED_FAST)
            );
        }
    }
    let stick = unsafe { *regs.add(2) };
    // (A slow mouse has no counts in many of the short frames. The game would take the camera for let go in those and stop its own turning after a runner: the mouse counts as moving for as long as
    // a frame of the console's after its last count.)
    let waits = crate::input::camera_motion_pending();
    let quiet = if waits { 0.0 } else { f32::from_bits(QUIET.load(Ordering::Relaxed)) + dt.max(0.0) };
    QUIET.store(quiet.min(1.0).to_bits(), Ordering::Relaxed);
    if stick & 0x7FFF_FFFF_7FFF_FFFF == 0 && (waits || quiet < crate::rates::CONSOLE * 0.995) {
        // x (the pitch's axis) tiny, y unchanged.
        unsafe { *regs.add(2) = (stick & 0xFFFF_FFFF_0000_0000) | TINY_TILT as u64 };
        STATS[2].fetch_add(1, Ordering::Relaxed);
    }
}

/// `DS_CAMDEBUG=1`: frames left to log after manual input (`apply_hook`).
static DEBUG_LEFT: AtomicU64 = AtomicU64::new(0);

fn debug() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DS_CAMDEBUG").is_some())
}

/// Diagnosis line: the frame's angles and the controller's position vectors
/// (x, z of +0xD0, +0xE0, +0x100).
fn debug_line(ctx: u64, ctl: u64, what: &str) {
    let v = |o: u64| format!("({:.3} {:.3})", rdf(ctl + o), rdf(ctl + o + 8));
    crate::info!(
        "camhook dbg: {what} manual {} flags {:#x} pitch {:.5} yaw {:.5} D0 {} E0 {} 100 {}",
        unsafe { ((ctx + CTX_STICK_MOVED) as *const u8).read_volatile() },
        rd32(ctx + CTX_FLAGS),
        rdf(ctl + PITCH),
        rdf(ctl + YAW),
        v(0xD0),
        v(0xE0),
        v(0x100)
    );
}

/// At the end of the stick stage (eboot+0x18d1c4, every path; rbx the
/// context): the mouse counts as angles, when the frame took manual input
/// freely.
pub extern "sysv64" fn apply_hook(regs: *const u64, _arg: u32) {
    let ctx = unsafe { *regs.add(3) };
    let ctl = unsafe { (ctx as *const u64).read_volatile() };
    if ctl == 0 {
        return;
    }
    let manual = unsafe { ((ctx + CTX_STICK_MOVED) as *const u8).read_volatile() } == 1;
    if debug() {
        if manual {
            DEBUG_LEFT.store(12, Ordering::Relaxed);
        }
        if DEBUG_LEFT.load(Ordering::Relaxed) > 0 {
            DEBUG_LEFT.fetch_sub(1, Ordering::Relaxed);
            debug_line(ctx, ctl, "stage end");
        }
    }
    if rd32(ctx + CTX_FLAGS) & 0x200 == 0 || !manual {
        return;
    }
    let Some((dx, dy)) = crate::input::take_camera_motion().map(as_shown) else { return };
    if dx == 0 && dy == 0 {
        return;
    }
    if debug() {
        crate::info!("camhook dbg: mouse {dx} {dy}");
    }
    STATS[3].fetch_add(1, Ordering::Relaxed);
    STATS[4].fetch_add(dx.unsigned_abs(), Ordering::Relaxed);
    STATS[5].fetch_add(dy.unsigned_abs(), Ordering::Relaxed);
    let (yaw_per, pitch_per) = crate::input::camera_radians_per_count(rdf(ctl + YAW_SPEED));
    swings(dx as f32 * yaw_per, dy as f32 * pitch_per);
    let pi = std::f32::consts::PI;
    let mut yaw = rdf(ctl + YAW) + dx as f32 * yaw_per;
    yaw -= (yaw / (2.0 * pi)).round() * 2.0 * pi;
    let told = f32::from_bits(TURN.swap(0x7FC0_0000, Ordering::Relaxed));
    if told.is_finite() {
        yaw = told - (told / (2.0 * pi)).round() * 2.0 * pi;
    }
    let mut pitch = rdf(ctl + PITCH) + dy as f32 * pitch_per;
    let (lo, hi) = (rdf(ctl + PITCH_MIN), rdf(ctl + PITCH_MAX));
    if lo.is_finite() && hi.is_finite() && lo <= hi {
        pitch = pitch.clamp(lo, hi);
    }
    unsafe {
        ((ctl + YAW) as *mut f32).write_volatile(yaw);
        ((ctl + PITCH) as *mut f32).write_volatile(pitch);
        // The stage copied the pitch for manual input before.
        ((ctl + MANUAL_PITCH) as *mut f32).write_volatile(pitch);
    }
    if debug() {
        debug_line(ctx, ctl, "mouse applied");
    }
}

/// After the aim controller's stick stage stored its angles (eboot+0x176936, `vmovss
/// xmm1,[rbx+9Ch]`; rbx the controller): the mouse counts as angles.
pub extern "sysv64" fn aim_hook(regs: *const u64, _arg: u32) {
    let ctl = unsafe { *regs.add(3) };
    if ctl == 0 {
        return;
    }
    AIM_MS.store(now_ms(), Ordering::Relaxed);
    AIM_FLIP.store(crate::host::FRAMES.load(Ordering::Relaxed), Ordering::Relaxed);
    STATS[6].fetch_add(1, Ordering::Relaxed);
    let Some((dx, dy)) = crate::input::take_camera_motion().map(as_shown) else { return };
    if dx == 0 && dy == 0 {
        return;
    }
    STATS[7].fetch_add(1, Ordering::Relaxed);
    STATS[4].fetch_add(dx.unsigned_abs(), Ordering::Relaxed);
    STATS[5].fetch_add(dy.unsigned_abs(), Ordering::Relaxed);
    let zoom = rdf(ctl + AIM_FOV) / rdf(ctl + AIM_FOV_BASE);
    let zoom = if zoom.is_finite() && zoom > 0.0 && zoom <= 4.0 { zoom } else { 1.0 };
    let (yaw_per, pitch_per) = crate::input::camera_radians_per_count(rdf(ctl + AIM_YAW_SPEED) * zoom);
    swings(dx as f32 * yaw_per, dy as f32 * pitch_per);
    let pi = std::f32::consts::PI;
    let mut yaw = rdf(ctl + AIM_YAW) + dx as f32 * yaw_per;
    yaw -= (yaw / (2.0 * pi)).round() * 2.0 * pi;
    let mut pitch = rdf(ctl + AIM_PITCH) + AIM_PITCH_SIGN * dy as f32 * pitch_per;
    let (lo, hi) = (rdf(ctl + AIM_PITCH_MIN).to_radians(), rdf(ctl + AIM_PITCH_MAX).to_radians());
    if lo.is_finite() && hi.is_finite() && lo <= hi {
        pitch = pitch.clamp(lo, hi);
    }
    pitch -= (pitch / (2.0 * pi)).round() * 2.0 * pi;
    unsafe {
        ((ctl + AIM_YAW) as *mut f32).write_volatile(yaw);
        ((ctl + AIM_PITCH) as *mut f32).write_volatile(pitch);
    }
    if debug() {
        crate::info!("camhook dbg: aim mouse {dx} {dy}: pitch {pitch:.5} yaw {yaw:.5} (zoom {zoom:.3}, yaw speed {:.4}, limits {lo:.4} {hi:.4})", rdf(ctl + AIM_YAW_SPEED));
    }
}

/// Camera rigs seen at their update's entry (`DS_CAMDEBUG=1`): (rig, calls).
static RIGS: parking_lot::Mutex<Vec<(u64, u64)>> = parking_lot::Mutex::new(Vec::new());

/// Diagnosis hook at the camera rig update's entry (rdi the rig).
pub extern "sysv64" fn rig_hook(regs: *const u64, _arg: u32) {
    let rig = unsafe { *regs.add(7) };
    let mut g = RIGS.lock();
    if let Some(r) = g.iter_mut().find(|r| r.0 == rig) {
        r.1 += 1;
    } else if g.len() < 8 {
        g.push((rig, 1));
    }
}

/// The controllers seen and their pitch and yaw now, and with
/// `DS_CAMDEBUG=1` the rigs: mode, controllers (+0x60, +0x68) and their
/// fields +0x124..+0x13c (debug `cam`).
pub fn describe() -> String {
    let q = |a: u64| unsafe { (a as *const u64).read_volatile() };
    let parts: Vec<String> = SEEN.lock().iter().map(|&c| format!("{c:#x} pitch {:.5} yaw {:.5}, sees {:.2} degrees from top to bottom, {:.3} m from the player (wants {:.3})", rdf(c + PITCH), rdf(c + YAW), rdf(c + VIEW).to_degrees(), rdf(c + 0x174), rdf(c + 0x178))).collect();
    let rigs: Vec<String> = RIGS
        .lock()
        .iter()
        .map(|&(r, n)| {
            let ctl = |c: u64| if c == 0 { "0".to_string() } else { format!("{c:#x} [124] {:.4} [128] {:.4} [130] {:.4} [134] {:.4} [138] {:.4} [13c] {:.4}", rdf(c + 0x124), rdf(c + 0x128), rdf(c + 0x130), rdf(c + 0x134), rdf(c + 0x138), rdf(c + 0x13c)) };
            format!("rig {r:#x} ({n} updates) mode {} ctl60 {} ctl68 {}", rd32(r + 0x84), ctl(q(r + 0x60)), ctl(q(r + 0x68)))
        })
        .collect();
    format!("{} (live {}); {}", parts.join(", "), live(), rigs.join("; "))
}

/// Diagnosis (`camdump`, `DS_CAMDEBUG=1`): each rig's mode and its controllers' (+0x60, +0x68)
/// floats from +0x40 to +0x280, one line each (diffed between moments to find the fields a mode
/// turns).
pub fn dump() -> String {
    let q = |a: u64| unsafe { (a as *const u64).read_volatile() };
    let floats = |c: u64| -> String {
        (0x40..0x280u64).step_by(4).map(|o| format!("{o:x}:{:.4}", rdf(c + o))).collect::<Vec<_>>().join(" ")
    };
    RIGS.lock()
        .iter()
        .map(|&(r, n)| {
            let (c60, c68) = (q(r + 0x60), q(r + 0x68));
            format!(
                "rig {r:#x} ({n} updates) mode {}
  ctl60 {c60:#x}: {}
  ctl68 {c68:#x}: {}",
                rd32(r + 0x84),
                if c60 != 0 { floats(c60) } else { String::new() },
                if c68 != 0 { floats(c68) } else { String::new() }
            )
        })
        .collect::<Vec<_>>()
        .join("
")
}

/// Status line.
pub fn status() -> String {
    if !READY.load(Ordering::Acquire) {
        return String::new();
    }
    let v: Vec<u64> = STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    format!(
        "    raw mouse look (camera hooks, {}): {} camera updates, {} with free stick input, {} given a tiny tilt, {} took mouse motion; bow aim: {} updates, {} took mouse motion ({} / {} counts x / y); controllers {:x?}\n",
        if crate::input::raw_mouse_look() { "on" } else { "off" },
        v[0],
        v[1],
        v[2],
        v[3],
        v[6],
        v[7],
        v[4],
        v[5],
        SEEN.lock().as_slice()
    )
}
