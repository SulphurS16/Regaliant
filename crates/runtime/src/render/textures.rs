//! The engine's textures as the full-native renderer's images (`agc::images`), from the makers the
//! new half takes over (`half::textures`, `half::streaming`): made and numbered the moment the engine
//! makes them, their pixels detiled and uploaded where they arrive. Nothing reads a texture's pixels
//! from memory later, and nothing watches it.
//!
//! The number goes into the descriptor the engine's object keeps (`CTexture` +0xbc, T# word 1 bits
//! 0-19), before the game has the object back: every copy of it carries the number.

use agc::images::{Images, Tex, TDesc};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

/// Textures made, refused; descriptors numbered, found numbered by something else; uploads
/// left out (layouts not detiled here).
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn images() -> Option<&'static Images> {
    super::images()
}

fn rd<T: Copy>(a: u64) -> Option<T> {
    crate::mem::readable(a, std::mem::size_of::<T>() as u64).then(|| unsafe { std::ptr::read_unaligned(a as *const T) })
}

/// Makes the image of the T# at game address `at` (an object of the engine's, made for `kind`) and
/// writes its number into it.
fn make_at(at: u64, kind: agc::images::Kind, what: &str) -> Option<Arc<Tex>> {
    let im = images()?;
    let w: [u32; 8] = rd(at)?;
    if TDesc::decode(&w).base == 0 {
        return None;
    }
    match im.make(&w, kind) {
        Ok(tex) => {
            match agc::images::numbered(&w, tex.first) {
                Some(v) => {
                    // SAFETY: the engine's object, readable (above) and its own memory to change: the descriptor's words 1 and 5.
                    unsafe {
                        std::ptr::write_unaligned((at + 4) as *mut u32, v[1]);
                        std::ptr::write_unaligned((at + 20) as *mut u32, v[5]);
                    }
                    COUNTS[2].fetch_add(1, Relaxed);
                }
                None => {
                    let n = COUNTS[3].fetch_add(1, Relaxed);
                    if n < 8 {
                        crate::error!("render: textures: {what}'s descriptor at {at:#x} holds {:#x} where its number goes: left unnumbered", agc::images::number(&w));
                    }
                }
            }
            COUNTS[0].fetch_add(1, Relaxed);
            Some(tex)
        }
        Err(e) => {
            let n = COUNTS[1].fetch_add(1, Relaxed);
            if n < 16 {
                crate::warn!("render: textures: {what} at {:#x} has no image: {e}", TDesc::decode(&w).base);
            }
            None
        }
    }
}

/// A texture `CTexture::Create` made (`half::textures`): its object `t`, the GPU writing it when
/// `usage` is not 0.
pub fn created(t: u64, usage: u32, name: &str) {
    if !super::on() {
        return;
    }
    make_at(t + 0xbc, agc::images::Kind::of_usage(usage), if name.is_empty() { "a texture" } else { name });
}

/// The descriptor of a texture object `tex` the engine changed (a streamed part raised or lowered):
/// its number written again where the engine cleared the bits.
fn renumber(tex: u64) {
    let (Some(im), Some(w)) = (images(), rd::<[u32; 8]>(tex + 0xbc)) else { return };
    let t = TDesc::decode(&w);
    if agc::images::number(&w) != 0 {
        return;
    }
    if let Some(x) = im.at(t.base) {
        if let Some(v) = agc::images::numbered(&w, x.first) {
            // SAFETY: as in `make_at`.
            unsafe {
                std::ptr::write_unaligned((tex + 0xc0) as *mut u32, v[1]);
                std::ptr::write_unaligned((tex + 0xd0) as *mut u32, v[5]);
            }
        }
    }
}

/// A texture file's object `tex` (`half::streaming`, eboot+0x8fe750): its image made and numbered,
/// its resident pixels (its memory's first `resident` bytes) uploaded.
pub fn filed(tex: u64) {
    if !super::on() {
        return;
    }
    let Some(x) = make_at(tex + 0xbc, agc::images::Kind::Sampled, "a texture file") else { return };
    let resident = rd::<u32>(tex + 0x27c).unwrap_or(0) as u64;
    upload(&x, 0, resident, None);
}

/// A streamed texture's part raised (`half::streaming`, `SetCurrentStreamingChunk`): the levels in
/// its memory's [off, off + size) uploaded, all of [0, off + size) being resident now.
pub fn raised(tex: u64, base: u64, off: u64, size: u64) {
    if !super::on() {
        return;
    }
    renumber(tex);
    let Some(x) = images().and_then(|im| im.at(base)) else { return };
    upload(&x, off, off + size, None);
}

/// A part lowered: the descriptor kept numbered.
pub fn lowered(tex: u64) {
    if super::on() {
        renumber(tex);
    }
}

/// A texture file put into slices [slice, slice + faces) of the array object `pool` (`half::
/// streaming`, eboot+0x8fedc0).
pub fn into_pool(pool: u64, slice: u32, faces: u32) {
    if !super::on() {
        return;
    }
    let Some(w) = rd::<[u32; 8]>(pool + 0xbc) else { return };
    let base = TDesc::decode(&w).base;
    let Some(x) = images().and_then(|im| im.at(base)) else { return };
    upload(&x, 0, u64::MAX, Some((slice, faces)));
}

/// Uploads the levels of `x` whose bytes lie in [from, to) of its memory (all slices, or `slices`),
/// read from the game's memory (only [0, to) of it may be read).
fn upload(x: &Tex, from: u64, to: u64, slices: Option<(u32, u32)>) {
    let t = &x.t;
    let Some(el) = crate::gpu::images::elem_log2(t.format) else { return };
    let block = rdna::format::gfx10(t.format).is_some_and(|f| f.block);
    if t.three_d() || t.sw_mode == 0 {
        let n = COUNTS[4].fetch_add(1, Relaxed);
        if n < 8 {
            crate::warn!("render: textures: the pixels of a {} texture at {:#x} (swizzle mode {}) are not detiled here yet", if t.three_d() { "3D" } else { "linear" }, t.base, t.sw_mode);
        }
        return;
    }
    let Some(lay) = crate::gpu::tiling::layout(t.sw_mode, el, t.width, t.height, x.levels, block) else {
        COUNTS[4].fetch_add(1, Relaxed);
        return;
    };
    let total = lay.size(x.layers);
    let to = to.min(total);
    if to == 0 || !crate::mem::readable(t.base, to) {
        return;
    }
    // SAFETY: readable memory of the game's (checked above), read while its maker holds it.
    let src = unsafe { std::slice::from_raw_parts(t.base as *const u8, to as usize) };
    let (s0, s1) = match slices {
        Some((s, n)) => (s, (s + n).min(x.layers)),
        None => (0, x.layers),
    };
    // A level's bytes in a slice: from its offset to the next larger level's (the chain is laid out
    // smallest first, the largest last).
    let end_of = |k: usize| -> u64 { lay.mips[..k].iter().map(|m| m.offset).filter(|&o| o > lay.mips[k].offset).min().unwrap_or(lay.slice_size) };
    let mut pixels: Vec<(u32, u32, Vec<u8>)> = Vec::new();
    for s in s0..s1 {
        let at = s as u64 * lay.slice_size;
        for k in 0..lay.mips.len() {
            let (a, b) = (at + lay.mips[k].offset, at + end_of(k));
            // (Whole levels inside [from, to): a slice's levels when the slices were named.)
            if (slices.is_none() && (b > to || b <= from)) || b > to {
                continue;
            }
            let m = &lay.mips[k];
            let mut px = vec![0u8; (m.width as usize * m.height as usize) << el];
            lay.detile_into(src, k, s, &mut px);
            pixels.push((k as u32, s, px));
        }
    }
    if pixels.is_empty() {
        return;
    }
    let l: Vec<(u32, u32, u32, &[u8])> = pixels.iter().map(|(k, s, p)| (*k, *s, 1, &p[..])).collect();
    if let Err(e) = images().unwrap().upload(x, &l) {
        crate::warn!("render: textures: an upload to the texture at {:#x}: {e}", t.base);
    }
}

pub fn status() -> String {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    let im = images().map(|i| i.line()).unwrap_or_default();
    format!("    render: textures: {im}; {} made from the makers, {} refused, {} numbered, {} found holding something else, {} uploads left out\n", c(0), c(1), c(2), c(3), c(4))
}
