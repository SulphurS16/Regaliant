//! The engine's textures from its files, where their pixels arrive:
//!
//! - eboot+0x8fe750 makes a texture file's CTexture (called by `CTexture::FTextureFactory`): its descriptor read from the file, its memory
//!   taken (a streamed texture's reserved whole, its first part committed), the resident pixels read into it.
//! - `CTexture::SetCurrentStreamingChunk` (eboot+0x901330; texture, part): raising the part commits that part's memory and copies its
//!   pixels in from the loaded file; lowering it decommits the parts above.
//! - eboot+0x8fedc0 puts a texture file into a slice of a texture array the engine made before (the particle and light-gobo arrays): read
//!   straight into the slice when the formats match, else into a buffer and converted into it by the library's tiler.
//! - eboot+0x901110 gives back the memory of a slice whose slot is free again (`TextureArrayManager`, 0xac4e00: once the card is done with it; 0x901030 takes it when a slot is used).
//!
//! Each calls the game's own, then tells `textures` what came or went.
//!
//! A CTexture keeps (0x288 bytes): its parts at +0x70 (begin) and +0x78 (end), 0x48 bytes each (+4 size, +8 offset from the texture's
//! memory), its memory at +0x98, the part in effect at +0xb8, its descriptor at +0xbc, its sizes at +0x264, the bytes resident at +0x27c.

use crate::hle::libs::fiber::with_room;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Textures made from files; parts raised, bytes; parts lowered; files put into a slice of an array; such slices given up.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

fn rd<T: Copy>(a: u64) -> Option<T> {
    // SAFETY: readable memory of the game's.
    crate::mem::readable(a, std::mem::size_of::<T>() as u64).then(|| unsafe { std::ptr::read_unaligned(a as *const T) })
}

/// A part's (offset from the texture's memory, size).
fn part(tex: u64, k: i32) -> Option<(u64, u64)> {
    let (begin, end) = (rd::<u64>(tex + 0x70)?, rd::<u64>(tex + 0x78)?);
    let p = begin.checked_add(k as u64 * 0x48)?;
    if k < 0 || p + 0x48 > end {
        return None;
    }
    Some((rd::<u64>(p + 8)?, rd::<u32>(p + 4)? as u64))
}

extern "sysv64" fn from_file(build: u64, end: u64, x: u64, tag: u64) -> u64 {
    let Some(game) = own::from_file() else { return 0 };
    let tex = game(build, end, x, tag);
    if tex != 0 {
        COUNTS[0].fetch_add(1, Relaxed);
        with_room(|| super::textures::filed(tex));
    }
    tex
}

/// A texture file into slice `slice` of the texture array `pool` (`desc` the new texture's descriptor).
extern "sysv64" fn into_pool(pool: u64, stream: u64, slice: i32, desc: u64) {
    let Some(game) = own::into_pool() else { return };
    game(pool, stream, slice, desc);
    // (A cube's slice counts six faces.)
    let Some(kind) = rd::<u8>(pool + 0x61) else { return };
    let faces = if kind & 3 == 1 { 6 } else { 1 };
    if slice >= 0 {
        with_room(|| super::textures::into_pool(pool, slice as u32 * faces, faces));
        COUNTS[4].fetch_add(1, Relaxed);
    }
}

/// The engine gives slot `slice` of the texture array `pool` its memory back: what was in it is gone, and the card is done with it.
extern "sysv64" fn slot_gone(pool: u64, slice: i32) {
    let Some(game) = own::slot_gone() else { return };
    game(pool, slice);
    let Some(kind) = rd::<u8>(pool + 0x61) else { return };
    let faces = if kind & 3 == 1 { 6 } else { 1 };
    if slice >= 0 {
        with_room(|| super::textures::out_of_pool(pool, slice as u32 * faces, faces));
        COUNTS[5].fetch_add(1, Relaxed);
    }
}

extern "sysv64" fn set_chunk(tex: u64, k: i32) {
    let Some(game) = own::set_chunk() else { return };
    let before = rd::<i32>(tex + 0xb8);
    game(tex, k);
    let (Some(before), Some(after), Some(base)) = (before, rd::<i32>(tex + 0xb8), rd::<u64>(tex + 0x98)) else { return };
    let Some((off, size)) = part(tex, after) else { return };
    if after > before {
        // Raised: the part `after` was committed and its pixels copied in.
        with_room(|| super::textures::raised(tex, base, off, size));
        COUNTS[1].fetch_add(1, Relaxed);
        COUNTS[2].fetch_add(size, Relaxed);
    } else if after < before {
        // Lowered: the memory above the new part's end is gone.
        with_room(|| super::textures::lowered(tex, base, off + size));
        COUNTS[3].fetch_add(1, Relaxed);
    }
}

pub fn status() -> String {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    format!("    render: textures from files: {} made, {} put into a slice of an array, {} slices given up; parts raised {} ({} MiB), lowered {}\n", c(0), c(4), c(5), c(1), c(2) >> 20, c(3))
}

crate::own::own! {
    from_file (also): 0x8fe750, fn(u64, u64, u64, u64) -> u64, from_file;
    set_chunk (also): 0x901330, fn(u64, i32), set_chunk;
    into_pool (also): 0x8fedc0, fn(u64, u64, i32, u64), into_pool;
    slot_gone (also): 0x901110, fn(u64, i32), slot_gone;
}
