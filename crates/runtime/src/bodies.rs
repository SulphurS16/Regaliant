//! Characters on steps, slopes and ladders as they are on the console, at any frame rate.
//!
//! What was read in the game's code on 2026-12-26 (docs/native/ENGINE.md, "What goes by the frame"), each at 60 frames a second as on the console:
//! - **Steps** (0x3861a0): a body goes up by a whole step in one frame, and is drawn on an eased line. That is given up for a moment where the height changes too fast (a fall, a leap), told by
//!   the way made in one frame over what the frame lasts, 12 m/s up and 6 to 8 down: above 70 frames a second every step of a stair counted as a leap, and whoever went up was drawn jumping.
//!   The easing itself looks at the last eight frames, and its spring grows by a share a frame.
//! - **Slides** (0xe6260): on ground steeper than 35 degrees a body got half a metre a second downwards more in every frame, eight times as fast after a quarter of a second at 450.
//! - **Stuck in a wall** (0xe6fc0): for its way in a frame a body is lifted by a step's height, 0.3 m, and then let down onto the ground below. A search for the ground that begins inside
//!   something says that it is right there, so the body kept the whole lift, in every frame, until it was pushed out sideways (which goes by the time): 18 metres a second on the console,
//!   72 at 240. (Found at the start of 4-2, in a save that came there while the door behind it was still shut: above 80 frames a second he stood on the roof.)
//! - **Feet** (0x1a48670): how firmly a foot is put on the ground, and how it is tilted with it, take a fifth of the way a frame.
//! - **Ladders** (0x3273c0): the glide to one takes the frame's share of the time that is left.
//! - **The ballista** (0x286300, 0x172760): it turned by so much, and zoomed by so much, in every frame.

use crate::own::{rd, wr};
use crate::rates::{CONSOLE, k, on};
use iced_x86::code_asm::*;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// How many of the console's frames this one lasts, and how much faster a way of one frame may be here before it counts as a leap (f32 bits).
/// The ballista's zoom in a frame.
static OF: [AtomicU32; 3] = [AtomicU32::new(0x3F80_0000), AtomicU32::new(0x3F80_0000), AtomicU32::new(0x3DCC_CCCD)];

/// A frame of the game's begins.
pub fn frame() {
    OF[0].store(k().to_bits(), Relaxed);
    OF[1].store((1.0 / k().min(1.0)).to_bits(), Relaxed);
    OF[2].store((0.1 * k()).to_bits(), Relaxed);
}

/// Code that needs rax for the address of a number of ours, with everything else as it was. (The console's rules let a function keep values below its stack.)
fn with_number(which: usize, f: impl FnOnce(&mut CodeAssembler) -> Result<(), IcedError>) -> Vec<u8> {
    with(&OF[which], f)
}
pub(crate) fn with(number: &'static std::sync::atomic::AtomicU32, f: impl FnOnce(&mut CodeAssembler) -> Result<(), IcedError>) -> Vec<u8> {
    let mut a = CodeAssembler::new(64).unwrap();
    let all = || -> Result<Vec<u8>, IcedError> {
        a.lea(rsp, ptr(rsp - 0x80))?;
        a.push(rax)?;
        a.mov(rax, number.as_ptr() as u64)?;
        f(&mut a)?;
        a.pop(rax)?;
        a.lea(rsp, ptr(rsp + 0x80))?;
        a.assemble(0)
    };
    all().unwrap_or_default()
}

/// Before eboot+0x386b22, `vucomiss xmm1,xmm0`: how fast a body goes down against how fast it may before it counts as a fall (xmm0, set anew right after).
pub fn step_down_code(_: u64) -> Vec<u8> {
    with_number(1, |a| a.vmulss(xmm0, xmm0, dword_ptr(rax)))
}

/// After eboot+0xe6700, `vmovaps [rbp-0E0h],xmm0`: the speed a slide gains in this frame (xmm3 is set anew before its next use).
pub fn slide_code(_: u64) -> Vec<u8> {
    with_number(0, |a| {
        a.vmovss(xmm3, dword_ptr(rax))?;
        a.vmulss(xmm3, xmm3, dword_ptr(rbp - 0xE0))?;
        a.vmovss(dword_ptr(rbp - 0xE0), xmm3)
    })
}

/// Before eboot+0x2868ca and +0x2868ef, `vfmadd213ss xmm1,xmm0,[...]`: the ballista's turning by the stick (xmm0) times its speed (xmm1).
pub fn ballista_code(_: u64) -> Vec<u8> {
    with_number(0, |a| a.vmulss(xmm1, xmm1, dword_ptr(rax)))
}

/// Before eboot+0x18286c: the zoom of the ballista's camera (r14 the rig, its camera at +0x78, the zoom in a frame at +0xAC; xmm0, xmm1 and rax are set anew before their next use).
pub fn ballista_zoom_code(_: u64) -> Vec<u8> {
    with_number(2, |a| {
        a.vmovss(xmm1, dword_ptr(rax))?;
        a.mov(rax, qword_ptr(r14 + 0x78))?;
        a.vmovss(dword_ptr(rax + 0xAC), xmm1)
    })
}

/// A register's four numbers as they were at a hook, and will be after it (`patch::Patcher::hook` keeps them below the others).
/// # Safety
/// `regs` as a hook gets them.
unsafe fn xmm(regs: *const u64, n: u64) -> *mut f32 {
    (((regs as u64 - 8) & !15) - 512 + 160 + 16 * n) as *mut f32
}
const RBX: usize = 3;
const RSI: usize = 6;

/// Before eboot+0xeb0531, `inc eax`: how many frames ago the wet and the dirt on a body last dried by a step (every ninth, one for each body): only frames that stand for one of the console's count.
/// # Safety
/// `regs` as a hook gets them.
pub extern "sysv64" fn wet_count_hook(regs: *const u64, _arg: u32) {
    if !crate::rates::a_console_frame() {
        // SAFETY: rax, which goes back into the register.
        unsafe { *(regs as *mut u64) = (*regs as u32).wrapping_sub(1) as u64 };
    }
}

/// Before eboot+0xa4aa85, `vmulss xmm0,xmm1,[r12+204h]`: how many seconds (xmm1) what is wet (+0x204 a second) and dirty (+0x208) on a body changes for, in a picture with 255 steps in all. Where it
/// dries (below 0), a short frame's came to less than half of one of them, which is none: above 128 frames a second nobody ever got dry, above 67 nobody clean.
/// # Safety
/// `regs` as a hook gets them.
pub extern "sysv64" fn wet_step_hook(regs: *const u64, _arg: u32) {
    if crate::rates::on() {
        // SAFETY: as `xmm` says; r12 is what this function reads those two of right behind this.
        unsafe {
            let of = *regs.add(12) as *const u8;
            if [0x204, 0x208].iter().any(|&o| (of.add(o) as *const f32).read_unaligned() < 0.0) {
                let x = xmm(regs, 1);
                *x = x.read().max(crate::rates::CONSOLE);
            }
        }
    }
}

/// Before eboot+0xe76bc, `vmovss [rbp-270h],xmm2`: how far a body comes down onto the ground (xmm2) that was lifted by a step's height ([rbp-244h]) for its way in this frame. Nothing: it
/// sticks in something, and keeps as much of the lift as the frame lasts of the console's.
/// # Safety
/// `regs` as a hook gets them.
pub extern "sysv64" fn lift_hook(regs: *const u64, _arg: u32) {
    let k = k();
    if k < 1.0 {
        // SAFETY: as `xmm` says; rbp is this function's frame.
        unsafe {
            let down = xmm(regs, 2);
            if *down < 0.001 {
                *down = ((*regs.add(5) - 0x244) as *const f32).read_unaligned() * (1.0 - k);
            }
        }
    }
}

/// Tests (`DS_BODYTRACE=1`, control command `where`): at eboot+0xe6ade, what the player's body is given for this frame. rbx the body, r14 the step (its seconds at +8), xmm1 the speed.
/// # Safety
/// `regs` as a hook gets them.
pub extern "sysv64" fn speed_hook(regs: *const u64, _arg: u32) {
    if !crate::camhook::saying() {
        return;
    }
    // SAFETY: as `xmm` says; the game's body, its proxy and the step, which this function reads itself around here.
    unsafe {
        let (hk, step) = (*regs.add(3), *regs.add(14));
        let f = |a: u64| (a as *const f32).read_unaligned();
        let three = |a: u64| format!("{:.3} {:.3} {:.3}", f(a), f(a + 4), f(a + 8));
        let proxy = ((hk + 0x78) as *const u64).read_unaligned();
        let at = [f(proxy + 0x80), f(proxy + 0x84), f(proxy + 0x88)];
        if !crate::camhook::near_player(at) {
            return;
        }
        let v = xmm(regs, 1);
        let b = |o: u64| ((hk + o) as *const u8).read_volatile();
        crate::info!(
            "body: at {:.3} {:.3} {:.3}, step {:.2} ms, had {}, gets {:.3} {:.3} {:.3}; extra {}, push {}, way {}, slide {}, own way {}; air {} slope {} free {} {} {}{}",
            at[0],
            at[1],
            at[2],
            f(step + 8) * 1000.0,
            three(proxy + 0xB0),
            v.read(),
            v.add(1).read(),
            v.add(2).read(),
            three(hk + 0xB30),
            three(hk + 0xB40),
            three(hk + 0xB50),
            three(hk + 0xB20),
            three(hk + 0xA70),
            b(0xBF0),
            b(0x53),
            b(0x52),
            b(0xA6D),
            b(0xBF2),
            b(0xBF3)
        );
    }
}

/// So much of the way in this frame, of what is made in one of the console's.
fn share(x: f32) -> f32 {
    if (0.0..=1.0).contains(&x) { 1.0 - (1.0 - x).powf(k()) } else { x }
}

/// Before eboot+0x386e23: the easing's spring goes a share (xmm3) of the way to how stiff it should be.
pub extern "sysv64" fn spring_hook(regs: *const u64, _: u32) {
    if on() {
        // SAFETY: as `xmm`.
        unsafe {
            let x = xmm(regs, 3);
            *x = share(*x);
        }
    }
}

/// What went into the newest of the last eight rises of a body so far: seconds, rise and rise by way.
static RISES: Mutex<Option<HashMap<u64, [f32; 3]>>> = Mutex::new(None);

/// Before eboot+0x386fe4: the frame's rise was written into the ring of the last eight (rbx the body: which is the newest +0x208, the rises +0x1C4, by the way +0x1E4), and the ring goes on.
/// Here a place in it stands for a frame of the console's, as there: until that has gone by, the newest holds the mean of what came since, and stays the newest.
pub extern "sysv64" fn rises_hook(regs: *const u64, _: u32) {
    if !on() {
        return;
    }
    // SAFETY: the game's registers at the hook, and its body.
    unsafe {
        let body = *regs.add(RBX);
        let dt = *xmm(regs, 8);
        let at = rd::<i32>(body + 0x208);
        if !(dt > 0.0) || !(0..8).contains(&at) {
            return;
        }
        let (rise, by_way) = (body + 0x1C4 + 4 * at as u64, body + 0x1E4 + 4 * at as u64);
        let mut g = RISES.lock();
        let m = g.get_or_insert_default();
        if m.len() > 400 {
            m.clear();
        }
        let s = m.entry(body).or_default();
        *s = [s[0] + dt, s[1] + rd::<f32>(rise) * dt, s[2] + rd::<f32>(by_way) * dt];
        wr(rise, s[1] / s[0]);
        wr(by_way, s[2] / s[0]);
        if s[0] + dt * 0.5 >= CONSOLE {
            *s = [0.0; 3];
        } else {
            // (One before: what follows goes on by one.)
            wr(body + 0x208, at - 1);
        }
    }
}

/// Before eboot+0x3b7da0, `movsxd rax,edx; mov [rbx+1A4h],edx`: which of the last two frames' ways a body wanted to go is written next (edx). More than 105 degrees between them is a sharp turn.
/// They are the console's frames here: between those the newest is written over.
pub extern "sysv64" fn turn_hook(regs: *const u64, _: u32) {
    if !crate::rates::a_console_frame() {
        // SAFETY: the game's registers at the hook, put back after it.
        unsafe {
            let at = rd::<u32>(*regs.add(RBX) + 0x1A4);
            *(regs as *mut u64).add(2) = at as u64;
        }
    }
}

/// At eboot+0x1a48670, Havok's placing of a foot (rsi: what it is to do, made anew for each foot): how firmly (+0x80) and how much it is tilted (+0x98) in this frame, by its seconds (+0xA4,
/// 0 where the game's old way asks, which has it done at once).
pub extern "sysv64" fn foot_hook(regs: *const u64, _: u32) {
    if !on() {
        return;
    }
    // SAFETY: the function's own argument.
    unsafe {
        let a = *regs.add(RSI);
        if rd::<f32>(a + 0xA4) > 0.0 {
            for o in [0x80, 0x98] {
                wr(a + o, share(rd::<f32>(a + o)));
            }
        }
    }
}

/// Before eboot+0x32742d: xmm1, how much of the time for a glide is left, is what stays of the way that is left.
pub extern "sysv64" fn glide_hook(regs: *const u64, _: u32) {
    if on() {
        // SAFETY: as `xmm`.
        unsafe {
            let x = xmm(regs, 1);
            if *x > 0.0 && *x < 1.0 {
                *x = x.read().powf(k());
            }
        }
    }
}
