//! The engine's textures as the full-native renderer's images (`agc::images`), from the makers the
//! port takes over (`made`, `files`): made and numbered the moment the engine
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
/// left out (layouts not detiled here, memory that isn't there).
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

/// `DS_RENDER_MADE=1`, a test's: the log says each texture the engine makes for the card to write, and gives up.
fn told() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_RENDER_MADE").is_ok_and(|v| v.trim() == "1"))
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
        None if make => match im.make(&w, How { kind: Kind::Sampled, written: true, stencil: None, by_slices: false, real: None }, 0) {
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
        if told() && im.at(TDesc::decode(&w).base).is_some_and(|x| x.written) {
            let t = TDesc::decode(&w);
            crate::info!("render: textures: given up {}x{} at {:#x} format {} number {}", t.width, t.height, t.base, t.format, agc::images::number(&w));
        }
        im.gone(&w);
        super::pixels::leaves(t);
    }
    OUTPUT.lock().retain(|x| x.0 != t);
    super::probes::gone(t);
}

/// Makes the image of the T# at game address `at` (an object of the engine's, made as `how` says), without
/// its `missing` largest levels, and writes its number into it.
fn make_at(at: u64, how: How, missing: u32, what: &str) -> Option<Arc<Tex>> {
    let im = images()?;
    let w: [u32; 8] = rd(at)?;
    if TDesc::decode(&w).base == 0 {
        return None;
    }
    let (written, kind) = (how.written, how.kind);
    match im.make(&w, how, missing) {
        Ok(tex) => {
            if told() && written {
                let t = &tex.t;
                crate::info!("render: textures: made '{what}' {kind:?} at {:#x} {}x{}x{} format {} number {}; there: {}", t.base, t.width, t.height, t.layers(), t.format, tex.first, im.all_at(t.base).iter().skip(1).map(|x| format!("{} ({}x{}, format {})", x.first, x.t.width, x.t.height, x.t.format)).collect::<Vec<_>>().join(", "));
            }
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

/// A texture `CTexture::Create` made (`made`): its object `t`, the GPU writing it when
/// `usage` is not 0.
pub fn created(t: u64, usage: u32, name: &str) {
    let kind = Kind::of_usage(usage);
    // (A depth target's stencil plane, by its description's register pairs: 1 DB_STENCIL_INFO, 3 and 7 the plane's address.)
    let pair = |k: u64| rd::<u32>(t + DEPTH_TARGET + 8 * k + 4).unwrap_or(0);
    let stencil = (kind == Kind::Depth && pair(1) & 1 != 0).then(|| (pair(3) as u64) << 8 | ((pair(7) & 0xFF) as u64) << 40).filter(|&b| b != 0);
    // (The arrays the engine fills from files, a slice as an effect or a light comes up: `into_pool`. And its lamps' shadows, a slice for each lamp whose shadow it draws once: room for 80, 320 MiB, of
    // which a place uses some ten.)
    let probes = super::probes::is_ours(name);
    let by_slices = probes || name.strip_prefix("ETextureArrayID::").is_some_and(|n| n.starts_with("Particle") || n.starts_with("LightGobo") || n.starts_with("BakedShadow"));
    // (Where the card has little memory the effects' largest pictures do without their largest level: some 140 of 1024 texels are in use in 1-1, 1.4 MiB each. So they do on an RTX 50 with 8 GB, which has the
    // arrays whole: 352 MiB for the textures of all else.)
    let missing = u32::from(by_slices && kind == Kind::Sampled && (super::small_card() || super::little_and_whole()) && rd::<[u32; 8]>(t + DESCRIPTOR).is_some_and(|w| TDesc::decode(&w).width >= 1024));
    // (What is as large as the game's output and isn't one of the scene's, which are kRTT_ too: the frames for the display and the interface's own, `shown`.)
    let mut real = None;
    if kind == Kind::Color && (!name.starts_with("kRTT") || name.starts_with(INTERFACE)) && rd::<[u32; 8]>(t + DESCRIPTOR).is_some_and(|w| is_output(&TDesc::decode(&w))) {
        real = size_shown(name);
        let mut g = OUTPUT.lock();
        g.retain(|x| x.0 != t);
        g.push((t, name.into(), real));
        crate::info!("render: textures: '{name}', as large as the game's output, is {:?} here", real.unwrap_or(crate::dispmode::output_size()));
    }
    let offscreen = name.starts_with(OFFSCREEN);
    if offscreen && goes_on(t + DESCRIPTOR, name) {
        return;
    }
    let made = make_at(t + DESCRIPTOR, How { kind, written: true, stencil, by_slices, real }, missing, if name.is_empty() { "a texture" } else { name });
    if let Some(x) = made.filter(|_| offscreen) {
        let mut g = GO_ON.lock();
        g.retain(|(n, x)| **n != *name && x.strong_count() > 0);
        g.push((name.into(), Arc::downgrade(&x)));
    }
    if probes {
        super::probes::made(t);
    }
}

/// The image of the engine's texture object `t`.
pub fn of(t: u64) -> Option<Arc<Tex>> {
    images()?.at(TDesc::decode(&rd::<[u32; 8]>(t + DESCRIPTOR)?).base)
}

/// The interface's own layer, by its name.
const INTERFACE: &str = "kRTT_UI";
/// Its images to put things together in, a line of writing at a time.
const OFFSCREEN: &str = "kRTT_UI_Offscreen";
static GO_ON: parking_lot::Mutex<Vec<(Box<str>, std::sync::Weak<Tex>)>> = parking_lot::Mutex::new(Vec::new());

/// Such an image is made anew with all the others for another size of the picture, always as large as before, and the interface goes by the last one's descriptor for two frames more: every text on the screen
/// read as the one that was written last (2026-12-27). The new one is the same image here. False: there was none, or another kind.
fn goes_on(at: u64, name: &str) -> bool {
    let last = GO_ON.lock().iter().find(|x| *x.0 == *name).and_then(|x| x.1.upgrade());
    let (Some(im), Some(w), Some(x)) = (images(), rd::<[u32; 8]>(at), last) else { return false };
    let Some(v) = agc::images::numbered(&w, x.first).filter(|_| TDesc::decode(&w).base != 0 && im.also(&w, &x)) else { return false };
    // SAFETY: the engine's object, readable (above), its maker's to change.
    unsafe { put_number(at, &v) };
    COUNTS[2].fetch_add(1, Relaxed);
    true
}

/// The textures that are as large as the game's output (`created`): the engine's objects, their names, how large their images are where that isn't what the engine knows.
static OUTPUT: parking_lot::Mutex<Vec<(u64, String, Option<(u32, u32)>)>> = parking_lot::Mutex::new(Vec::new());

/// How large the image of the one named so is to be (`super::shown_at`). An interface that is drawn smaller is made so from its whole size, in one step (`resolve::Resolve::output`).
fn size_shown(name: &str) -> Option<(u32, u32)> {
    if name.starts_with(INTERFACE) && crate::pcsettings::ui_size() < 1.0 { None } else { super::shown_at() }
}

fn is_output(d: &TDesc) -> bool {
    (d.width, d.height) == crate::dispmode::output_size() && d.levels() == 1 && d.layers() == 1
}

/// Whether the finished frame and the interface are as large as they are to be (`size_shown`), asked once a frame by the game's own thread: made anew where they aren't. Each is drawn whole in every frame, so
/// that nothing is lost, and work under way keeps the old ones.
pub fn shown() {
    let mut g = OUTPUT.lock();
    for (t, name, real) in g.iter_mut() {
        let now = size_shown(name);
        if *real == now {
            continue;
        }
        *real = now;
        let at = *t + DESCRIPTOR;
        let (Some(im), Some(w)) = (images(), rd::<[u32; 8]>(at).filter(|w| is_output(&TDesc::decode(w)))) else { continue };
        crate::hle::libs::fiber::with_room(|| {
            im.forget(TDesc::decode(&w).base, 1);
            // SAFETY: the engine's object, readable (above): its number's place, empty for the new one's.
            unsafe { put_number(at, &agc::images::renumbered(&w, 0)) };
            make_at(at, How { kind: Kind::Color, written: true, stencil: None, by_slices: false, real: now }, 0, name);
        });
        crate::info!("render: textures: '{name}' is {:?} from here on", now.unwrap_or(crate::dispmode::output_size()));
    }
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

/// A texture file's object `tex` (`files`, eboot+0x8fe750): its image made and numbered, with
/// the levels that are resident (its memory's first `resident` bytes) and their pixels. The engine loads the
/// larger ones only where they are seen from near: whole, the courtyard's textures took 6.7 GiB of the card's
/// memory for 1.3 GiB loaded (until 2026-12-22).
pub fn filed(tex: u64) {
    let resident = rd::<u32>(tex + 0x27c).unwrap_or(0) as u64;
    let missing = rd::<[u32; 8]>(tex + DESCRIPTOR).map_or(0, |w| first_loaded(&TDesc::decode(&w), resident));
    let Some(x) = make_at(tex + DESCRIPTOR, How { kind: Kind::Sampled, written: false, stencil: None, by_slices: false, real: None }, missing, "a texture file") else { return };
    if x.bytes() >= 48 << 20 {
        let t = &x.t;
        crate::info!("render: textures: a large one from a file: {} MiB, {}x{}, {} slices, {} levels ({} not there), format {}, {resident} bytes resident in {} parts", x.bytes() >> 20, t.width, t.height, x.layers, x.levels, x.drop, t.format, rd::<[u64; 2]>(tex + 0x70).map_or(0, |p| p[1].saturating_sub(p[0]) / 0x48));
    }
    upload(&x, 0, resident, None);
    super::memory::uploaded(x.t.base, resident);
}

/// A streamed texture's part raised (`files`, `SetCurrentStreamingChunk`): the levels in
/// its memory's [off, off + size) are resident now, as all before them: its image grows by them.
pub fn raised(tex: u64, base: u64, off: u64, size: u64) {
    renumber(tex);
    let Some(im) = images() else { return };
    let Some(x) = im.at(base) else { return lost("a streamed part", base) };
    let Some(px) = pixels(&x, off, off + size, None) else { return };
    if let Err(e) = im.grow(&x, first_loaded(&x.t, off + size), &px.iter().map(|(k, s, p)| (*k, *s, 1, &p[..])).collect::<Vec<_>>()) {
        crate::warn!("render: textures: the texture at {base:#x} ({}x{}, format {}) could not take its next part: {e}", x.t.width, x.t.height, x.t.format);
        return;
    }
    super::memory::uploaded(base + off, size);
}

/// A part lowered: the first `resident` bytes of its memory at `base` stay. The descriptor kept numbered, the image
/// without the levels that went.
pub fn lowered(tex: u64, base: u64, resident: u64) {
    renumber(tex);
    if let Some((im, x)) = images().and_then(|im| Some((im, im.at(base)?))) {
        im.shrink(&x, first_loaded(&x.t, resident));
    }
}

/// The first level of texture `t` whose bytes lie in the first `resident` of its memory (the chain is laid out smallest
/// first), 0 where its layout isn't known here; the last where none does.
fn first_loaded(t: &TDesc, resident: u64) -> u32 {
    let Some(el) = crate::render::pixelform::elem_log2(t.format).filter(|_| !t.three_d() && t.sw_mode != 0) else { return 0 };
    let block = rdna::format::gfx10(t.format).is_some_and(|f| f.block);
    let Some(lay) = crate::render::tiling::layout(t.sw_mode, el, t.width, t.height, t.levels(), block) else { return 0 };
    // (Of an array the last slice's: they lie one after another.)
    let before = lay.slice_size * t.layers().saturating_sub(1) as u64;
    (0..lay.mips.len()).find(|&k| before + end_of(&lay, k) <= resident).unwrap_or(lay.mips.len().saturating_sub(1)) as u32
}

/// Where level `k`'s bytes end in a slice: at the next larger level's (the chain is laid out smallest first, the largest
/// last).
fn end_of(lay: &crate::render::tiling::Layout, k: usize) -> u64 {
    lay.mips[..k].iter().map(|m| m.offset).filter(|&o| o > lay.mips[k].offset).min().unwrap_or(lay.slice_size)
}

/// A texture file put into slices [slice, slice + faces) of the array object `pool` (`half::
/// streaming`, eboot+0x8fedc0).
pub fn into_pool(pool: u64, slice: u32, faces: u32) {
    let Some(w) = rd::<[u32; 8]>(pool + 0xbc) else { return };
    let base = TDesc::decode(&w).base;
    let Some(x) = images().and_then(|im| im.at(base)) else { return lost("a file put into an array's slice", base) };
    upload(&x, 0, u64::MAX, Some((slice, faces)));
    let n = bytes(&x.t) / x.layers.max(1) as u64;
    super::memory::uploaded(base + slice as u64 * n, faces as u64 * n);
}

/// Slices [slice, slice + faces) of the array object `pool` hold nothing any more.
pub fn out_of_pool(pool: u64, slice: u32, faces: u32) {
    if let Some((im, x)) = images().zip(of(pool)) {
        im.leave(&x, slice, faces);
    }
}

/// Pixels for memory that has no image, said the first times.
fn lost(what: &str, base: u64) {
    let n = COUNTS[4].fetch_add(1, Relaxed);
    if n < 16 {
        crate::warn!("render: textures: {what} came for the memory at {base:#x}, which has no image: left out");
    }
}

/// An upload to `x` left out, said the first times.
fn left_out(x: &Tex, why: &str) {
    let n = COUNTS[4].fetch_add(1, Relaxed);
    if n < 16 {
        let t = &x.t;
        crate::warn!("render: textures: pixels of the texture at {:#x} ({}x{}, format {}, type {}, {} slices, {} levels, swizzle mode {}) left out: {why}", t.base, t.width, t.height, t.format, t.ty, x.layers, x.levels, t.sw_mode);
    }
}

/// Uploads the levels of `x` whose bytes lie in [from, to) of its memory, read from the game's memory
/// (only [0, to) of it may be read), or the slices named, all their levels: only theirs may be read (the
/// engine gives an array's slices their memory one by one, as files go into them).
fn upload(x: &Tex, from: u64, to: u64, slices: Option<(u32, u32)>) {
    let t = &x.t;
    if t.three_d() {
        let Some(el) = crate::render::pixelform::elem_log2(t.format) else { return left_out(x, "a format whose texels' size isn't known") };
        return upload_3d(x, to, el, rdna::format::gfx10(t.format).is_some_and(|f| f.block));
    }
    let Some(px) = pixels(x, from, to, slices) else { return };
    let l: Vec<(u32, u32, u32, &[u8])> = px.iter().map(|(k, s, p)| (*k, *s, 1, &p[..])).collect();
    if let Err(e) = images().unwrap().upload(x, &l) {
        crate::warn!("render: textures: an upload to the texture at {:#x}: {e}", t.base);
    }
}

/// `upload`'s pixels, detiled: (level, slice, its rows). None: left out (said), or nothing there.
#[allow(clippy::type_complexity)]
fn pixels(x: &Tex, from: u64, to: u64, slices: Option<(u32, u32)>) -> Option<Vec<(u32, u32, Vec<u8>)>> {
    let t = &x.t;
    let out = |why: &str| {
        left_out(x, why);
        None
    };
    let Some(el) = crate::render::pixelform::elem_log2(t.format) else { return out("a format whose texels' size isn't known") };
    let block = rdna::format::gfx10(t.format).is_some_and(|f| f.block);
    if t.sw_mode == 0 {
        return out("a linear texture's aren't read here yet");
    }
    let Some(lay) = crate::render::tiling::layout(t.sw_mode, el, t.width, t.height, x.levels, block) else {
        return out("a layout not known here");
    };
    let (s0, s1, to) = match slices {
        Some((s, n)) => (s, (s + n).min(x.layers), u64::MAX),
        None => (0, x.layers, to.min(lay.size(x.layers))),
    };
    // (The slices read: those named, or as many as [0, to) reaches into.)
    let first = s0 as u64 * lay.slice_size;
    let bytes = (s1 as u64 * lay.slice_size).min(to).saturating_sub(first);
    if bytes == 0 {
        return None;
    }
    if !crate::mem::readable(t.base + first, bytes) {
        return out(&format!("{bytes:#x} bytes from {first:#x} on aren't all there"));
    }
    // SAFETY: readable memory of the game's (checked above), read while its maker holds it.
    let src = unsafe { std::slice::from_raw_parts((t.base + first) as *const u8, bytes as usize) };
    let mut l: Vec<(u32, u32, Vec<u8>)> = Vec::new();
    for s in s0..s1 {
        let at = s as u64 * lay.slice_size;
        for k in 0..lay.mips.len() {
            let b = at + end_of(&lay, k);
            // (Whole levels that end inside [from, to).)
            if (slices.is_none() && b <= from) || b > to {
                continue;
            }
            let m = &lay.mips[k];
            let mut px = vec![0u8; (m.width as usize * m.height as usize) << el];
            lay.detile_slice(&src[(at - first) as usize..], k, s, &mut px);
            if x.packed {
                px = packed(px, m.width as usize, m.height as usize);
            }
            l.push((k as u32, s, px));
        }
    }
    (!l.is_empty()).then_some(l)
}

/// Pixels of a texture whose image is packed (`agc::images::Images::packs`). `DS_PACK_CHECK=1`: how far off they are afterwards.
fn packed(px: Vec<u8>, w: usize, h: usize) -> Vec<u8> {
    static CHECK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let t = std::time::Instant::now();
    let p = agc::bc7::packed(&px, w, h);
    if *CHECK.get_or_init(|| std::env::var("DS_PACK_CHECK").is_ok_and(|v| v.trim() == "1")) {
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let now = agc::bc7::unpacked(&p, w, h);
        let (mean, most) = agc::bc7::off(&px, &now);
        // (As it shows: by how much of it is seen.)
        let seen = |l: &[u8]| -> Vec<u8> { l.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2], 255].map(|c| (c as u32 * p[3] as u32 / 255) as u8)).collect() };
        let (a, b) = (seen(&px), seen(&now));
        let far = a.chunks_exact(4).zip(b.chunks_exact(4)).filter(|(x, y)| x.iter().zip(*y).any(|(x, y)| x.abs_diff(*y) > 24)).count();
        crate::info!("render: textures: {w}x{h} packed in {ms:.0} ms, {mean:.2} of 255 off on the mean, {most} at the most; as seen {:.2}, {far} texels by more than 24", agc::bc7::off(&a, &b).0);
    }
    p
}

/// The bytes the memory of texture `t` takes, by its layout (0: a layout not known here).
pub fn bytes(t: &TDesc) -> u64 {
    let Some(el) = crate::render::pixelform::elem_log2(t.format) else { return 0 };
    if t.three_d() {
        return if t.levels() == 1 { crate::render::tiling::layout_3d(t.sw_mode, el, t.width, t.height, t.depth).map_or(0, |l| l.size()) } else { 0 };
    }
    let block = rdna::format::gfx10(t.format).is_some_and(|f| f.block);
    crate::render::tiling::layout(t.sw_mode, el, t.width, t.height, t.levels(), block).map_or(0, |l| l.size(t.layers()))
}

/// The pixels of a 3D texture (one level, in thick blocks: the game's look-up tables and volumes),
/// once all of them are there.
fn upload_3d(x: &Tex, to: u64, el: u32, block: bool) {
    let t = &x.t;
    let lay = (x.levels == 1 && !block && crate::render::tiling::is_thick_3d(t.sw_mode)).then(|| crate::render::tiling::layout_3d(t.sw_mode, el, t.width, t.height, t.depth)).flatten();
    let Some(lay) = lay else { return left_out(x, "a 3D texture of a kind not read here yet") };
    let size = lay.size();
    if to < size || !crate::mem::readable(t.base, size) {
        return left_out(x, "a 3D texture whose memory isn't all there");
    }
    // SAFETY: readable memory of the game's (checked above), read while its maker holds it.
    let src = unsafe { std::slice::from_raw_parts(t.base as *const u8, size as usize) };
    let mut px = Vec::new();
    lay.detile(src, &mut px);
    if let Err(e) = images().unwrap().upload(x, &[(0, 0, 1, &px)]) {
        crate::warn!("render: textures: an upload to the 3D texture at {:#x}: {e}", t.base);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A streamed texture's levels by the bytes that are there: as its parts come in, never one that isn't whole.
    #[test]
    fn the_loaded_levels_follow_the_bytes() {
        // (2048x2048, BC7, 12 levels, the swizzle of the engine's streamed textures; and an array of three.)
        for (ty, depth) in [(9u32, 1u32), (13, 3)] {
            let t = TDesc::decode(&[0x115a0000, 0xcb500000, 0x81ffc1ff, 0x01bb0fac | ty << 28, depth - 1, 0x00b0, 0, 0]);
            assert_eq!((t.width, t.height, t.levels(), t.layers(), t.sw_mode), (2048, 2048, 12, depth, 27));
            let lay = crate::render::tiling::layout(27, 4, 2048, 2048, 12, true).unwrap();
            let before = lay.slice_size * (depth as u64 - 1);
            assert_eq!(first_loaded(&t, bytes(&t)), 0);
            assert_eq!(first_loaded(&t, 0), 11);
            for k in 0..12usize {
                let end = before + end_of(&lay, k);
                // (Levels in the tail share their block: they come together.)
                let k0 = (0..=k).find(|&j| end_of(&lay, j) == end_of(&lay, k)).unwrap() as u32;
                assert_eq!(first_loaded(&t, end), k0, "level {k}");
                assert!(k0 == 11 || first_loaded(&t, end - 1) > k0, "level {k}, a byte short");
            }
        }
    }
}

/// What the images take that programs write or draw into, and how much of the engine's memory they lie at, where several share it (each has an image of its own here).
pub fn shared() -> String {
    let Some(im) = images() else { return String::new() };
    let mut l: Vec<(u64, u64, u64)> = im.all().iter().filter(|x| x.written || x.target).map(|x| (x.t.base, x.t.base + bytes(&x.t), x.bytes())).filter(|x| x.1 > x.0).collect();
    l.sort_unstable();
    let (mut union, mut end, mut own, mut over) = (0, 0, 0, 0);
    for &(a, b, n) in &l {
        union += b.saturating_sub(a.max(end));
        over += b.min(end.max(a)) - a;
        end = end.max(b);
        own += n;
    }
    format!("    render: the memory: {} images that are written: {} MiB, over {} MiB of the engine's; {} MiB of them lie over one another\n", l.len(), own >> 20, union >> 20, over >> 20)
}

pub fn status() -> String {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    let f = |i: usize| FORMED[i].load(Relaxed);
    let im = images().map(|i| i.line()).unwrap_or_default();
    format!("    render: textures: {im}; {} made from the makers, {} refused, {} numbered, {} found holding something else, {} uploads left out; formed elsewhere: {} numbered, {} left without a number, {} images made for them\n", c(0), c(1), c(2), c(3), c(4), f(0), f(1), f(2))
}
