//! The engine's textures as the full-native renderer's images (`agc::images`), from the makers the
//! new half takes over (`half::textures`, `half::streaming`): made and numbered the moment the engine
//! makes them, their pixels detiled and uploaded where they arrive. Nothing reads a texture's pixels
//! from memory later, and nothing watches it.
//!
//! The number goes into the descriptor the engine's object keeps (`CTexture` +0xbc, T# words 1 and 5
//! bits 8-19), before the game has the object back: every copy of it carries the number. Descriptors
//! formed elsewhere (`makers`) get the number of the entries that are exactly what they say
//! (`number_at`).

use agc::images::{How, Images, Kind, Tex, TDesc};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

/// Textures made, refused; descriptors numbered, found numbered by something else; uploads
/// left out (layouts not detiled here).
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Descriptors formed outside the makers of textures: numbered, left without (no image fits), images
/// made for one.
static FORMED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Where a `CTexture` keeps its descriptor, its depth target's registers and its memory.
pub const DESCRIPTOR: u64 = 0xbc;
const DEPTH_TARGET: u64 = 0x1dc;
const MEMORY: u64 = 0x98;

thread_local! {
    /// Inside `CTexture::Create`: the library describes a texture whose image comes after.
    static CREATING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs the game's own `CTexture::Create`.
pub fn creating<T>(f: impl FnOnce() -> T) -> T {
    let before = CREATING.with(|c| c.replace(true));
    let r = f();
    CREATING.with(|c| c.set(before));
    r
}

fn images() -> Option<&'static Images> {
    super::images()
}

fn rd<T: Copy>(a: u64) -> Option<T> {
    crate::mem::readable(a, std::mem::size_of::<T>() as u64).then(|| unsafe { std::ptr::read_unaligned(a as *const T) })
}

/// Writes descriptor `w`'s number words into the one at game address `at`.
///
/// # Safety
/// `at` is a descriptor of the game's that is its maker's to change now.
unsafe fn put_number(at: u64, w: &[u32; 8]) {
    unsafe {
        std::ptr::write_unaligned((at + 4) as *mut u32, w[1]);
        std::ptr::write_unaligned((at + 20) as *mut u32, w[5]);
    }
}

/// The descriptor just formed at `at` (its maker holds it) gets the number of what it says, over the
/// image made at its memory; with `make`, an image is made for memory that has none.
pub fn number_at(at: u64, what: &str, make: bool) {
    let (Some(im), false) = (images(), CREATING.with(|c| c.get())) else { return };
    let Some(w) = rd::<[u32; 8]>(at) else { return };
    let t = TDesc::decode(&w);
    if t.base == 0 {
        return;
    }
    let n = match im.number_for(&w) {
        Some(Ok(n)) => n,
        None if make => match im.make(&w, How { kind: Kind::Sampled, written: true, stencil: None }) {
            Ok(x) => {
                FORMED[2].fetch_add(1, Relaxed);
                x.first
            }
            Err(e) => {
                let k = FORMED[1].fetch_add(1, Relaxed);
                if k < 32 {
                    crate::warn!("render: textures: {what} at {:#x} ({}x{}, format {}) has no image: {e}", t.base, t.width, t.height, t.format);
                }
                return;
            }
        },
        r => {
            let k = FORMED[1].fetch_add(1, Relaxed);
            if k < 32 {
                let why = r.map_or("no texture was made there".to_string(), |e| e.err().unwrap_or_default());
                crate::warn!("render: textures: {what} at {:#x} ({}x{}, format {}, type {}, levels {}-{}, slices {}-{}) keeps no number of its own: {why}", t.base, t.width, t.height, t.format, t.ty, t.base_level, t.last_level, t.base_array, t.depth - 1);
            }
            return;
        }
    };
    if agc::images::number(&w) != n {
        // SAFETY: the maker's own descriptor, readable (above).
        unsafe { put_number(at, &agc::images::renumbered(&w, n)) };
    }
    FORMED[0].fetch_add(1, Relaxed);
}

/// The pixels of a texture `CTexture::Create` made and the processor filled since (`t`: its object).
pub fn filled(t: u64) {
    let Some(w) = rd::<[u32; 8]>(t + DESCRIPTOR) else { return };
    let Some(x) = images().and_then(|im| im.at(TDesc::decode(&w).base)) else { return };
    upload(&x, 0, u64::MAX, None);
}

/// The engine gives up texture object `t`: its image goes with its memory (a texture over another's
/// memory has none of its own: the image stays).
pub fn gone(t: u64) {
    let (Some(im), Some(w), Some(memory)) = (images(), rd::<[u32; 8]>(t + DESCRIPTOR), rd::<u64>(t + MEMORY)) else { return };
    if memory != 0 {
        im.gone(&w);
    }
}

/// Makes the image of the T# at game address `at` (an object of the engine's, made as `how` says) and
/// writes its number into it.
fn make_at(at: u64, how: How, what: &str) -> Option<Arc<Tex>> {
    let im = images()?;
    let w: [u32; 8] = rd(at)?;
    if TDesc::decode(&w).base == 0 {
        return None;
    }
    match im.make(&w, how) {
        Ok(tex) => {
            match agc::images::numbered(&w, tex.first) {
                Some(v) => {
                    // SAFETY: the engine's object, readable (above), its maker's to change.
                    unsafe { put_number(at, &v) };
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
    let kind = Kind::of_usage(usage);
    // (A depth target's stencil plane, by its description's register pairs: 1 DB_STENCIL_INFO, 3 and 7 the plane's address.)
    let pair = |k: u64| rd::<u32>(t + DEPTH_TARGET + 8 * k + 4).unwrap_or(0);
    let stencil = (kind == Kind::Depth && pair(1) & 1 != 0).then(|| (pair(3) as u64) << 8 | ((pair(7) & 0xFF) as u64) << 40).filter(|&b| b != 0);
    make_at(t + DESCRIPTOR, How { kind, written: true, stencil }, if name.is_empty() { "a texture" } else { name });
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
            unsafe { put_number(tex + DESCRIPTOR, &v) };
        }
    }
}

/// A texture file's object `tex` (`half::streaming`, eboot+0x8fe750): its image made and numbered,
/// its resident pixels (its memory's first `resident` bytes) uploaded.
pub fn filed(tex: u64) {
    if !super::on() {
        return;
    }
    let Some(x) = make_at(tex + DESCRIPTOR, How { kind: Kind::Sampled, written: false, stencil: None }, "a texture file") else { return };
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
    if t.three_d() {
        return upload_3d(x, to, el, block);
    }
    if t.sw_mode == 0 {
        let n = COUNTS[4].fetch_add(1, Relaxed);
        if n < 8 {
            crate::warn!("render: textures: the pixels of a linear texture at {:#x} ({}x{}, format {}) are not read here yet", t.base, t.width, t.height, t.format);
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

/// The bytes the memory of texture `t` takes, by its layout (0: a layout not known here).
pub fn bytes(t: &TDesc) -> u64 {
    let Some(el) = crate::gpu::images::elem_log2(t.format) else { return 0 };
    if t.three_d() {
        return if t.levels() == 1 { crate::gpu::tiling::layout_3d(t.sw_mode, el, t.width, t.height, t.depth).map_or(0, |l| l.size()) } else { 0 };
    }
    let block = rdna::format::gfx10(t.format).is_some_and(|f| f.block);
    crate::gpu::tiling::layout(t.sw_mode, el, t.width, t.height, t.levels(), block).map_or(0, |l| l.size(t.layers()))
}

/// The pixels of a 3D texture (one level, in thick blocks: the game's look-up tables and volumes),
/// once all of them are there.
fn upload_3d(x: &Tex, to: u64, el: u32, block: bool) {
    let t = &x.t;
    let lay = (x.levels == 1 && !block && crate::gpu::tiling::is_thick_3d(t.sw_mode)).then(|| crate::gpu::tiling::layout_3d(t.sw_mode, el, t.width, t.height, t.depth)).flatten();
    let Some(lay) = lay else {
        let n = COUNTS[4].fetch_add(1, Relaxed);
        if n < 8 {
            crate::warn!("render: textures: the pixels of a 3D texture at {:#x} ({}x{}x{}, {} levels, format {}, swizzle mode {}) are not read here yet", t.base, t.width, t.height, t.depth, x.levels, t.format, t.sw_mode);
        }
        return;
    };
    let size = lay.size();
    if to < size || !crate::mem::readable(t.base, size) {
        COUNTS[4].fetch_add(1, Relaxed);
        return;
    }
    // SAFETY: readable memory of the game's (checked above), read while its maker holds it.
    let src = unsafe { std::slice::from_raw_parts(t.base as *const u8, size as usize) };
    let mut px = Vec::new();
    lay.detile(src, &mut px);
    if let Err(e) = images().unwrap().upload(x, &[(0, 0, 1, &px)]) {
        crate::warn!("render: textures: an upload to the 3D texture at {:#x}: {e}", t.base);
    }
}

pub fn status() -> String {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    let f = |i: usize| FORMED[i].load(Relaxed);
    let im = images().map(|i| i.line()).unwrap_or_default();
    format!("    render: textures: {im}; {} made from the makers, {} refused, {} numbered, {} found holding something else, {} uploads left out; formed elsewhere: {} numbered, {} left without a number, {} images made for them\n", c(0), c(1), c(2), c(3), c(4), f(0), f(1), f(2))
}
