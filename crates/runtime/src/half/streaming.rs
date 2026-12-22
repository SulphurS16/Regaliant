//! The engine's textures from its files, where their pixels arrive (SURVEY.md, "The makers of
//! memory read next"): the new half takes them from the makers instead of finding them in memory.
//!
//! - eboot+0x8fe750 makes a texture file's CTexture (called by `CTexture::FTextureFactory`): its
//!   descriptor read from the file, its memory taken (a streamed texture's reserved whole, its
//!   first part committed), the resident pixels read from the file into it.
//! - `CTexture::SetCurrentStreamingChunk` (eboot+0x901330; texture, part): raising the part
//!   commits that part's memory and copies its pixels in from the loaded file; lowering it
//!   decommits the parts above.
//!
//! - eboot+0x8fedc0 puts a texture file into a slice of a texture array the engine made before
//!   (the particle and light-gobo arrays): read straight into the slice when the formats match,
//!   else read into a buffer and converted into it by the linked Agc's tiler.
//!
//! All go through the table with thunks to the game's own. While one of them runs, the engine's
//! stream read (eboot+0x813130, `Read(destination, bytes)`, 1,191 callers) tells where file data
//! lands; after each, the bytes that arrived (or went) are told to the native textures' tracker
//! (`native_rt::watch::maker_write`, `maker_gone`), so a texture's new mips are known the moment
//! they land.
//!
//! A CTexture keeps (0x288 bytes): its parts at +0x70 (begin) and +0x78 (end), 0x48 bytes each
//! (+4 size, +8 offset from the texture's memory), its memory at +0x98, the part in effect at
//! +0xb8, its descriptor at +0xbc, its sizes at +0x264, the bytes resident at +0x27c.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Textures made from files, the bytes their stream reads took; parts raised, bytes; parts
/// lowered, bytes; files put into a slice of an array; bytes of stream reads told.
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// The descriptor of the texture whose fields begin with it at `a`.
fn desc_at(a: u64) -> Option<[u32; 8]> {
    rd::<[u32; 8]>(a)
}

fn rd<T: Copy>(a: u64) -> Option<T> {
    crate::gpu::cp::guest_readable(a, std::mem::size_of::<T>() as u64).then(|| unsafe { std::ptr::read_unaligned(a as *const T) })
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

thread_local! {
    /// Inside a texture maker: the stream reads' destinations are its pixels (`read`), and the
    /// bytes read so far.
    static IN_MAKER: std::cell::Cell<(u32, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// The texture files made so far: their memory (base, resident bytes at the end of the maker),
/// for the texture check's notes.
static FILES: parking_lot::Mutex<Option<std::collections::BTreeMap<u64, u64>>> = parking_lot::Mutex::new(None);

/// Whether `base` is a texture file's memory, and its resident bytes.
pub fn file_at(base: u64) -> Option<u64> {
    FILES.lock().as_ref()?.get(&base).copied()
}

fn enter() {
    IN_MAKER.with(|c| {
        let (d, n) = c.get();
        c.set((d + 1, if d == 0 { 0 } else { n }));
    });
}

/// Leaves a maker: the bytes its stream reads took.
fn leave() -> u64 {
    IN_MAKER.with(|c| {
        let (d, n) = c.get();
        c.set((d.saturating_sub(1), n));
        n
    })
}

extern "sysv64" fn read(stream: u64, dest: u64, n: u64) {
    let Some(game) = own::read() else { return };
    game(stream, dest, n);
    let inside = IN_MAKER.with(|c| {
        let (d, b) = c.get();
        if d > 0 {
            c.set((d, b + n));
        }
        d > 0
    });
    if inside && dest != 0 && n != 0 {
        crate::native_rt::watch::maker_write(dest, n);
        COUNTS[7].fetch_add(n, Relaxed);
    }
    if super::memcheck::on() && dest != 0 {
        super::memcheck::file_data(dest, n);
    }
}

extern "sysv64" fn from_file(build: u64, end: u64, x: u64, tag: u64) -> u64 {
    let Some(game) = own::from_file() else { return 0 };
    enter();
    let tex = game(build, end, x, tag);
    let read = leave();
    if tex == 0 {
        return 0;
    }
    COUNTS[0].fetch_add(1, Relaxed);
    COUNTS[1].fetch_add(read, Relaxed);
    crate::render::textures::filed(tex);
    if let (Some(base), Some(resident)) = (rd::<u64>(tex + 0x98), rd::<u32>(tex + 0x27c)) {
        if base != 0 {
            FILES.lock().get_or_insert_with(Default::default).insert(base, resident as u64);
            if let Some(d) = desc_at(tex + 0xbc) {
                crate::native_rt::frame::texture_filed(base, d, None);
            }
        }
    }
    tex
}

/// A texture file into slice `slice` of the texture array `pool` (`desc` the new texture's
/// descriptor): the stream read's bytes land in the slice, or in a buffer the tiler converts
/// into the slice; either way the slice's range is told after.
extern "sysv64" fn into_pool(pool: u64, stream: u64, slice: i32, desc: u64) {
    let Some(game) = own::into_pool() else { return };
    enter();
    game(pool, stream, slice, desc);
    let bytes = leave();
    // (The array's memory from its descriptor; a cube's slice counts six faces.)
    let (Some(d0), Some(d1), Some(kind)) = (rd::<u32>(pool + 0xbc), rd::<u64>(pool + 0xc0), rd::<u8>(pool + 0x61)) else { return };
    let base = ((d1 & 0xFF) << 32 | d0 as u64) << 8;
    let faces = if kind & 3 == 1 { 6u64 } else { 1 };
    if base == 0 || bytes == 0 || slice < 0 {
        return;
    }
    let at = base + bytes / faces * faces * slice as u64;
    crate::render::textures::into_pool(pool, slice as u32 * faces as u32, faces as u32);
    crate::native_rt::watch::maker_write(at, bytes);
    // (And whose slice it is: an array the GPU draws into as well, the lamps' kept shadows.)
    if let Some(d) = desc_at(pool + 0xbc) {
        crate::native_rt::frame::texture_filed(base, d, Some((slice as u32 * faces as u32, faces as u32)));
    }
    COUNTS[6].fetch_add(1, Relaxed);
}

extern "sysv64" fn set_chunk(tex: u64, k: i32) {
    let Some(game) = own::set_chunk() else { return };
    let before = rd::<i32>(tex + 0xb8);
    game(tex, k);
    let (Some(before), Some(after), Some(base)) = (before, rd::<i32>(tex + 0xb8), rd::<u64>(tex + 0x98)) else { return };
    if after > before {
        // Raised: the part `after` was committed and its pixels copied in.
        if let Some((off, size)) = part(tex, after) {
            crate::render::textures::raised(tex, base, off, size);
            crate::native_rt::watch::maker_write(base + off, size);
            COUNTS[2].fetch_add(1, Relaxed);
            COUNTS[3].fetch_add(size, Relaxed);
        }
    } else if after < before {
        // Lowered: the memory above the new part's end (to the old part's end, in 64 KiB pages) gone.
        if let (Some((o1, s1)), Some((o0, s0))) = (part(tex, after), part(tex, before)) {
            crate::render::textures::lowered(tex, base, o1 + s1);
            let lo = (base + o1 + s1 + 0xFFFF) & !0xFFFF;
            let hi = base + o0 + s0;
            if hi > lo {
                crate::native_rt::watch::maker_gone(lo, hi - lo);
                COUNTS[4].fetch_add(1, Relaxed);
                COUNTS[5].fetch_add(hi - lo, Relaxed);
            }
        }
    }
}

/// For the status report.
pub fn status() -> String {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    format!(
        "    half: textures from files: {} made ({} MiB read in), {} into a slice of an array; streamed parts raised {} ({} MiB told), lowered {} ({} MiB gone); {} MiB of stream reads told\n",
        c(0),
        c(1) >> 20,
        c(6),
        c(2),
        c(3) >> 20,
        c(4),
        c(5) >> 20,
        c(7) >> 20
    )
}

crate::own::own! {
    from_file (also): 0x8fe750, fn(u64, u64, u64, u64) -> u64, from_file;
    set_chunk (also): 0x901330, fn(u64, i32), set_chunk;
    into_pool (also): 0x8fedc0, fn(u64, u64, i32, u64), into_pool;
    read (also): 0x813130, fn(u64, u64, u64), read;
}
