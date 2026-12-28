//! The game's makers of descriptors, and its clears, taken over for the full-native renderer (docs/
//! native/DESCRIPTORS.md, docs/native/AGC.md section 15): every texture and sampler descriptor the
//! game forms goes through one of these functions, so each carries the number of exactly what it says,
//! and no program has to look anything up.
//!
//! - The engine's one maker of samplers (eboot+0x902550).
//! - The linked library's three makers of texture descriptors: from a description (0x1d19a80), of a
//!   colour target (0x1d1ca60), of a depth target's depth or stencil plane (0x1d1cbf0). The library's
//!   passes, the engine's block compressor and the movie player make theirs with them.
//! - The engine's textures over another's memory (0x8ff4e0: some slices or levels, another format, the
//!   stencil plane), and its small textures of one value, filled by the processor (0x8fef40).
//! - The movie player: its planes' sampled descriptors are copies it changes, once when a movie is
//!   opened (0x97ee90) and at every picture (0x9808a0).
//! - What is compressed while the game runs (0x91f540): the colours of a face and body it put together
//!   itself. One that is sRGB is to be read as the plain numbers it holds, and the engine writes that
//!   into a copy of its descriptor by hand (0x91dab0).
//! - A texture given up (its destructor, 0x900bd0).
//! - The clears of colour and depth targets (0x1d237c0, 0x1d25310), which the library makes by writing
//!   the console's compression data or the target's memory: one command of ours each.
//! - The copy of a display buffer's compression data for the console's display (0x1d234d0): nothing.
//!
//! Only with `DS_RENDERER=new`: the table is not put in otherwise.

use crate::hle::libs::fiber::with_room;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

fn number_at(at: u64, what: &str, make: bool) {
    with_room(|| super::textures::number_at(at, what, make));
}

/// Samplers asked for; descriptors formed by the library's makers; textures over another's memory;
/// textures of one value; textures given up; movies opened, pictures decoded; clears of colour and
/// depth targets.
static COUNTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

fn rd<T: Copy>(a: u64) -> Option<T> {
    crate::mem::readable(a, std::mem::size_of::<T>() as u64).then(|| unsafe { std::ptr::read_unaligned(a as *const T) })
}

/// Sixteen bytes as the game's functions return them (two registers).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Sixteen {
    lo: u64,
    hi: u64,
}

/// The engine's sampler maker: level bias, (unused), filter, the three axes' wrapping, anisotropy,
/// comparison, border colour, the anisotropy's threshold.
#[allow(clippy::too_many_arguments)]
extern "sysv64" fn sampler(bias: f32, x: u64, filter: u32, u: u32, v: u32, w: u32, aniso: u32, compare: u32, border: u32, threshold: u32) -> Sixteen {
    let Some(game) = own::sampler() else { return Sixteen { lo: 0, hi: 0 } };
    let s = game(bias, x, filter, u, v, w, aniso, compare, border, threshold);
    COUNTS[0].fetch_add(1, Relaxed);
    let words = [s.lo as u32, (s.lo >> 32) as u32, s.hi as u32, (s.hi >> 32) as u32];
    let Some(all) = super::samplers() else { return s };
    match with_room(|| all.number_for(&words)) {
        Ok(n) => {
            let w = agc::samplers::numbered(&words, n);
            Sixteen { lo: s.lo, hi: w[2] as u64 | (w[3] as u64) << 32 }
        }
        Err(e) => {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Relaxed) < 4 {
                crate::error!("render: a sampler ({words:x?}) without a number: {e}");
            }
            s
        }
    }
}

extern "sysv64" fn described(to: u64, from: u64) -> i32 {
    let Some(game) = own::described() else { return -1 };
    let r = game(to, from);
    if r == 0 {
        COUNTS[1].fetch_add(1, Relaxed);
        // (An image is made for memory no maker made one of: the movie player's planes.)
        number_at(to, "a texture the library describes", true);
    }
    r
}

extern "sysv64" fn of_target(to: u64, target: u64, part: u32, compression: u32) -> i32 {
    let Some(game) = own::of_target() else { return -1 };
    let r = game(to, target, part, compression);
    if r == 0 {
        number_at(to, "a colour target's texture", false);
    }
    r
}

extern "sysv64" fn of_depth(to: u64, target: u64, part: u32, compression: u32) -> i32 {
    let Some(game) = own::of_depth() else { return -1 };
    let r = game(to, target, part, compression);
    if r == 0 {
        number_at(to, if part == 0 { "a depth target's texture" } else { "a stencil plane's texture" }, false);
    }
    r
}

/// A texture goes through the block compressor: how, the descriptors of what it becomes and of what it is, the commands. (Until 2026-12-28 the copy the engine had changed kept the number of the sRGB view.
/// The colours came out of it as light, went into the compressed texture as they were, and were taken for sRGB there once more: the player's skin was dark and red as after a day in the sun, in the character
/// creation and everywhere else, his paint too rough.)
extern "sysv64" fn compressed(how: u64, to: u64, from: u64, cb: u64) -> u64 {
    number_at(from, "a texture to be compressed", false);
    own::compressed().map_or(0, |game| game(how, to, from, cb))
}

extern "sysv64" fn alias(parent: u64, how: u64) -> u64 {
    let Some(game) = own::alias() else { return 0 };
    let t = game(parent, how);
    if t != 0 {
        COUNTS[2].fetch_add(1, Relaxed);
        number_at(t + super::textures::DESCRIPTOR, "a texture over another's memory", false);
    }
    t
}

extern "sysv64" fn default_texture(kind: u32) -> u64 {
    let Some(game) = own::default_texture() else { return 0 };
    let t = game(kind);
    if t != 0 {
        COUNTS[3].fetch_add(1, Relaxed);
        with_room(|| super::textures::filled(t));
    }
    t
}

extern "sysv64" fn gone(t: u64) {
    COUNTS[4].fetch_add(1, Relaxed);
    with_room(|| super::textures::gone(t));
    if let Some(game) = own::gone() {
        game(t);
    }
}

/// The movie player's sampled descriptors in its object: Y, colour, alpha, brightness.
const MOVIE_PLANES: [u64; 4] = [0xa8, 0xc8, 0xe8, 0x108];

extern "sysv64" fn movie_made(a: u64, info: u64, c: u64) -> u64 {
    let Some(game) = own::movie_made() else { return 0 };
    let m = game(a, info, c);
    if m != 0 {
        COUNTS[5].fetch_add(1, Relaxed);
        crate::info!("render: makers: a movie opened at {m:#x}, frame {}", crate::host::FRAMES.load(Relaxed));
        for p in MOVIE_PLANES {
            number_at(m + p, "a movie's plane", false);
        }
    }
    m
}

extern "sysv64" fn movie_picture(m: u64) {
    let Some(game) = own::movie_picture() else { return };
    // (The first ones of each movie are said, with whether there was one to make at all: its player's +0x210.)
    let there = rd::<u32>(m + 0x210).unwrap_or(0) != 0;
    game(m);
    COUNTS[6].fetch_add(1, Relaxed);
    static LAST: AtomicU64 = AtomicU64::new(0);
    static SAID: AtomicU64 = AtomicU64::new(0);
    if LAST.swap(m, Relaxed) != m {
        SAID.store(0, Relaxed);
    }
    if SAID.fetch_add(1, Relaxed) < 6 {
        crate::info!("render: makers: the movie at {m:#x}: {}, frame {}", if there { "a picture made" } else { "no picture to make yet" }, crate::host::FRAMES.load(Relaxed));
    }
    // (The planes of the picture just decoded: the player changed the copies' addresses.)
    for p in MOVIE_PLANES {
        number_at(m + p, "a movie's plane", false);
    }
}

/// The value of register pair `k` of a target's description ({register, value} pairs).
fn pair(target: u64, k: u64) -> Option<u32> {
    rd(target + 8 * k + 4)
}

/// The slices and levels a clear reaches: those asked for, inside the description's own (as the
/// library limits them).
fn reach(asked: [u32; 4], slices: (u32, u32), levels: (u32, u32)) -> [u32; 4] {
    let part = |a: u32, b: u32, (lo, hi): (u32, u32)| {
        let first = a.min(hi).max(lo);
        (first, b.max(first).min(hi.max(first)))
    };
    let (s, m) = (part(asked[0], asked[1], slices), part(asked[2], asked[3], levels));
    [s.0, s.1, m.0, m.1]
}

/// A depth target's clear as the command's words (`agc::tape::CLEAR_DEPTH`); None: nothing to clear.
/// The description's pairs: 0 DB_Z_INFO, 1 DB_STENCIL_INFO, 2 and 6 the depth plane's address, 11
/// DB_DEPTH_VIEW, 14 DB_DEPTH_SIZE_XY, 15 DB_DEPTH_CLEAR, 16 DB_STENCIL_CLEAR.
fn depth_words(p: &[u32; 17], parts: u32, asked: [u32; 4]) -> Option<[u32; 11]> {
    let (z, s, view, size) = (p[0], p[1], p[11], p[14]);
    let has = (z & 3 != 0) as u32 | ((s & 1 != 0) as u32) << 1;
    // (4: every part it has.)
    let parts = if parts & 4 != 0 { has } else { parts & 3 & has };
    if parts == 0 {
        return None;
    }
    let base = (p[2] as u64) << 8 | ((p[6] & 0xFF) as u64) << 40;
    let r = reach(asked, (view & 0x1FFF, (view >> 19) & 0x1800 | (view >> 13) & 0x7FF), ((view >> 26) & 0xF, (z >> 16) & 0xF));
    Some([base as u32, (base >> 32) as u32, (size & 0x3FFF) + 1, ((size >> 16) & 0x3FFF) + 1, r[0], r[1], r[2], r[3], parts, p[15], p[16] & 0xFF])
}

/// A colour target's clear as the command's words (`agc::tape::CLEAR_COLOR`). The description's pairs:
/// 0 and 10 its address, 1 CB_COLOR_VIEW, 2 CB_COLOR_INFO, 14 CB_COLOR_ATTRIB2.
fn color_words(p: &[u32; 16], color: [f64; 4], asked: [u32; 4]) -> [u32; 13] {
    let (view, info, a2) = (p[1], p[2], p[14]);
    let base = (p[0] as u64) << 8 | ((p[10] & 0xFF) as u64) << 40;
    let r = reach(asked, (view & 0x1FFF, (view >> 13) & 0x1FFF), ((view >> 26) & 0xF, a2 >> 28));
    let c = color.map(|x| (x as f32).to_bits());
    [base as u32, (base >> 32) as u32, ((a2 >> 14) & 0x3FFF) + 1, (a2 & 0x3FFF) + 1, r[0], r[1], r[2], r[3], c[0], c[1], c[2], c[3], info]
}

fn pairs<const N: usize>(target: u64) -> Option<[u32; N]> {
    let mut p = [0u32; N];
    for (k, v) in p.iter_mut().enumerate() {
        *v = pair(target, k as u64)?;
    }
    Some(p)
}

/// The library's clear of a depth target: command buffer, description (its pairs hold the clear
/// values), parts (1 depth, 2 stencil, 4 all), how (its choice among its own ways), slices, levels. What
/// it returns names the waits its own way would need: none here.
#[allow(clippy::too_many_arguments)]
extern "sysv64" fn clear_depth(cb: u64, target: u64, parts: u32, how: u32, s0: u32, s1: u32, m0: u32, m1: u32) -> u64 {
    let Some(p) = pairs::<17>(target).filter(|_| cb != 0) else {
        return own::clear_depth().map_or(0, |game| game(cb, target, parts, how, s0, s1, m0, m1));
    };
    if let Some(w) = depth_words(&p, parts, [s0, s1, m0, m1]) {
        crate::hle::libs::agc_cmd::renderer_command(cb, agc::tape::CLEAR_DEPTH, &w);
        COUNTS[8].fetch_add(1, Relaxed);
    }
    0
}

/// The library's clear of a colour target: command buffer, description, the colour (four doubles at
/// +0x10; words of the target's own format where +0x30 says so), two of its own choices, slices, levels.
#[allow(clippy::too_many_arguments)]
extern "sysv64" fn clear_color(cb: u64, target: u64, color: u64, x: u32, y: u32, s0: u32, s1: u32, m0: u32, m1: u32) -> u64 {
    let own_way = || own::clear_color().map_or(0, |game| game(cb, target, color, x, y, s0, s1, m0, m1));
    let (Some(p), Some(c), Some(raw)) = (pairs::<16>(target).filter(|_| cb != 0), rd::<[f64; 4]>(color + 0x10), rd::<u8>(color + 0x30)) else { return own_way() };
    if raw != 0 {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 4 {
            crate::warn!("render: a colour target cleared to words of its own format: left to the library's own way");
        }
        return own_way();
    }
    crate::hle::libs::agc_cmd::renderer_command(cb, agc::tape::CLEAR_COLOR, &color_words(&p, c, [s0, s1, m0, m1]));
    COUNTS[7].fetch_add(1, Relaxed);
    0
}

extern "sysv64" fn no_display_copy(_cb: u64, _target: u64, _to: u64) -> u64 {
    0
}

crate::own::own! {
    sampler (also): 0x902550, fn(f32, u64, u32, u32, u32, u32, u32, u32, u32, u32) -> Sixteen, sampler;
    described (also): 0x1d19a80, fn(u64, u64) -> i32, described;
    of_target (also): 0x1d1ca60, fn(u64, u64, u32, u32) -> i32, of_target;
    of_depth (also): 0x1d1cbf0, fn(u64, u64, u32, u32) -> i32, of_depth;
    compressed (also): 0x91f540, fn(u64, u64, u64, u64) -> u64, compressed;
    alias (also): 0x8ff4e0, fn(u64, u64) -> u64, alias;
    default_texture (also): 0x8fef40, fn(u32) -> u64, default_texture;
    gone (also): 0x900bd0, fn(u64), gone;
    movie_made (also): 0x97ee90, fn(u64, u64, u64) -> u64, movie_made;
    movie_picture (also): 0x9808a0, fn(u64), movie_picture;
    clear_depth (also): 0x1d25310, fn(u64, u64, u32, u32, u32, u32, u32, u32) -> u64, clear_depth;
    clear_color (also): 0x1d237c0, fn(u64, u64, u64, u32, u32, u32, u32, u32, u32) -> u64, clear_color;
    no_display_copy: 0x1d234d0, fn(u64, u64, u64) -> u64, no_display_copy;
}

pub fn status() -> String {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    format!(
        "    render: makers: {} samplers asked for ({}); {} descriptors by the library's makers, {} textures over another's memory, {} of one value, {} given up; {} movies opened, {} pictures; clears: {} colour, {} depth\n",
        c(0),
        super::samplers().map(|s| s.line()).unwrap_or_default(),
        c(1),
        c(2),
        c(3),
        c(4),
        c(5),
        c(6),
        c(7),
        c(8)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The clears' words from the descriptions' pairs: the address, the size, the slices and levels
    /// inside the target's own.
    #[test]
    fn a_clear_reaches_what_its_target_has() {
        // A 1024x1024 depth array, slices 0 to 3, no stencil, cleared whole.
        let mut p = [0u32; 17];
        (p[0], p[2], p[6]) = (3, 0x10c5_3f00, 0);
        p[11] = 3 << 13;
        p[14] = 1023 | 1023 << 16;
        p[15] = 0f32.to_bits();
        let w = depth_words(&p, 3, [0, 0x1FFF, 0, 0xF]).unwrap();
        assert_eq!((w[0] as u64 | (w[1] as u64) << 32, w[2], w[3]), (0x10_c53f_0000, 1024, 1024));
        assert_eq!((&w[4..8], w[8]), (&[0, 3, 0, 0][..], 1));
        assert_eq!(depth_words(&p, 2, [0, 0x1FFF, 0, 0xF]), None);
        // One slice of it (an alias's view), and a stencil plane with everything it has.
        p[11] = 2 | 2 << 13;
        p[1] = 1;
        let w = depth_words(&p, 4, [0, 0x1FFF, 0, 0xF]).unwrap();
        assert_eq!((&w[4..8], w[8]), (&[2, 2, 0, 0][..], 3));
        // A colour target of 4 levels, from its second on.
        let mut c = [0u32; 16];
        (c[0], c[1], c[2], c[14]) = (0x10bf_9000, 1 << 26, 12 << 2 | 7 << 8, 1079 | 1919 << 14 | 3 << 28);
        let w = color_words(&c, [0.0, 0.5, 0.0, 1.0], [0, 0x1FFF, 0, 0xF]);
        assert_eq!((w[2], w[3], &w[4..8]), (1920, 1080, &[0, 0, 1, 3][..]));
        assert_eq!((f32::from_bits(w[9]), f32::from_bits(w[11]), w[12]), (0.5, 1.0, 12 << 2 | 7 << 8));
    }
}
