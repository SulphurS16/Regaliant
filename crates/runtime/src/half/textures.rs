//! Every texture and render target the engine makes, from its birth: `CTexture::Create`
//! (eboot+0x8ffed0, PS5CTexture.cpp; its signature is spelled out in the executable:
//! `static CTexture *CTexture::Create(int, int, int, int, int, EFormat, EUsage, EAntiAliasType,
//! const char *, const CreateTextureParams *)`). Ours calls the game's own and keeps what it made:
//! the object, the five sizes, format, usage, anti-aliasing type and the texture's name. The
//! registry is the new half's knowledge of the engine's textures (where each keeps its memory and
//! descriptor comes next, SURVEY.md); nothing the game does changes.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// One texture as the engine made it.
#[derive(Clone, Debug)]
pub struct Made {
    /// The five sizes as given (width, height, and three more: depth, levels, layers as the
    /// signature's order suggests; read as numbers until the object's fields confirm them).
    pub sizes: [i32; 5],
    pub format: u32,
    pub usage: u32,
    pub aa: u32,
    pub name: String,
    /// When it was made: textures made before it.
    pub serial: u64,
    /// Its PS5 texture descriptor as the maker left it (`mTexture`, the object's +0xbc: eight
    /// words), and the memory it names (the descriptor's base address, 256-byte units in word 0
    /// and the low byte of word 1).
    pub desc: [u32; 8],
    pub base: u64,
}

/// Where a CTexture keeps its texture descriptor (`pTexture->mTexture`, CTexture::Create's
/// `sce::Agc::Core::translate(&pTexture->mTexture, ...)` call: the object's +0xbc).
const TEXTURE_DESC: u64 = 0xbc;

static MADE: Mutex<Option<HashMap<u64, Made>>> = Mutex::new(None);
/// How many of them name each memory address, the sampled ones and the ones the GPU writes
/// (`sampled_at`, `target_at`: asked for every image a program reads).
static AT: Mutex<Option<HashMap<u64, [u32; 2]>>> = Mutex::new(None);
/// The textures made so far that the GPU writes (`targets_made`).
static TARGETS: AtomicU64 = AtomicU64::new(0);
/// Calls of the maker, the ones that returned nothing.
static CALLS: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
/// Lines logged for the first textures made (the rest counted).
const LOGGED: u64 = 48;

/// The texture's name: a C string of the game's, at most 128 bytes, empty when none. Some callers
/// pass no name and leave whatever the argument's slot held (0x3d8 in run 20261217-125823, which
/// a read here turned into a crash): only the game's readable memory is read, page by page.
fn name_of(p: u64) -> String {
    if p < 0x10000 || !crate::gpu::cp::guest_readable(p, 1) {
        return String::new();
    }
    let mut v = Vec::new();
    for i in 0..128u64 {
        if i > 0 && (p + i) & 0xFFF == 0 && !crate::gpu::cp::guest_readable(p + i, 1) {
            break;
        }
        // SAFETY: readable memory of the game's (checked above, page by page).
        let b = unsafe { std::ptr::read((p + i) as *const u8) };
        if b == 0 {
            break;
        }
        v.push(b);
    }
    String::from_utf8_lossy(&v).into_owned()
}

#[allow(clippy::too_many_arguments)]
extern "sysv64" fn create(w: i32, h: i32, d: i32, a4: i32, a5: i32, format: u32, usage: u32, aa: u32, name: u64, params: u64) -> u64 {
    let Some(game) = own::create() else { return 0 };
    // (The library's own maker of its descriptor runs inside: the image comes here, `created`.)
    let t = crate::render::textures::creating(|| game(w, h, d, a4, a5, format, usage, aa, name, params));
    let serial = CALLS.fetch_add(1, Ordering::Relaxed);
    if t == 0 {
        FAILED.fetch_add(1, Ordering::Relaxed);
        return 0;
    }
    // SAFETY: the object the game's maker just returned, 0x288 bytes.
    let desc: [u32; 8] = unsafe { std::ptr::read_unaligned((t + TEXTURE_DESC) as *const [u32; 8]) };
    let base = ((desc[1] as u64 & 0xFF) << 32 | desc[0] as u64) << 8;
    let made = Made { sizes: [w, h, d, a4, a5], format, usage, aa, name: name_of(name), serial, desc, base };
    // (The full-native renderer's image of it, numbered in its descriptor before the game has it.)
    crate::render::textures::created(t, usage, &made.name);
    if serial < LOGGED {
        crate::info!("half: texture {:#x} '{}' sizes {:?} format {} usage {:#x} aa {} at {:#x} (descriptor {:08x?})", t, made.name, made.sizes, made.format, made.usage, made.aa, made.base, made.desc);
    }
    let kind = (usage != 0) as usize;
    let before = MADE.lock().get_or_insert_with(HashMap::new).insert(t, made);
    {
        let mut g = AT.lock();
        let at = g.get_or_insert_with(HashMap::new);
        // (An object made again at the address of one the engine gave up.)
        if let Some(b) = before {
            if let Some(n) = at.get_mut(&b.base) {
                let k = (b.usage != 0) as usize;
                n[k] = n[k].saturating_sub(1);
                if *n == [0, 0] {
                    at.remove(&b.base);
                }
            }
        }
        at.entry(base).or_insert([0, 0])[kind] += 1;
    }
    if kind == 1 {
        let nth = TARGETS.fetch_add(1, Ordering::Release) + 1;
        LAST_TARGET.lock().get_or_insert_with(HashMap::new).insert(base, nth);
    }
    t
}

crate::own::own! {
    create (also): 0x8ffed0, fn(i32, i32, i32, i32, i32, u32, u32, u32, u64, u64) -> u64, create;
}

/// The texture the engine made at object `t`, if it did.
/// Whether the engine's maker made a texture the GPU writes (a target or a storage image: usage
/// other than 0) at memory `base`: the new renderer's frame builder never reads its texels from
/// guest memory (stale there), its own image of it given instead.
pub fn target_at(base: u64) -> bool {
    AT.lock().as_ref().is_some_and(|m| m.get(&base).is_some_and(|n| n[1] > 0))
}

/// The targets and storage images the engine's maker made so far: an answer of `target_at` holds
/// while it stays the same.
pub fn targets_made() -> u64 {
    TARGETS.load(Ordering::Acquire)
}

/// Whether the engine's maker made a texture that is only sampled (usage 0) at memory `base`.
pub fn sampled_at(base: u64) -> bool {
    AT.lock().as_ref().is_some_and(|m| m.get(&base).is_some_and(|n| n[0] > 0))
}

/// The name of the texture the engine's maker made at memory `base` (the texture check's notes).
pub fn named(base: u64) -> Option<String> {
    let g = MADE.lock();
    let m = g.as_ref()?.values().find(|e| e.base == base)?;
    Some(format!("'{}' usage {}", m.name, m.usage))
}

/// The newest target or storage image the engine's maker made at memory `base`: how many it had made
/// by then (0: none).
pub fn target_serial(base: u64) -> u64 {
    LAST_TARGET.lock().as_ref().and_then(|m| m.get(&base).copied()).unwrap_or(0)
}

static LAST_TARGET: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);

/// Width, height and slices of the texture the engine's maker made at memory `base`, from its
/// descriptor (the lamps' kept shadows: 1024x1024, 80 slices).
pub fn slices_at(base: u64) -> Option<(u32, u32, u32)> {
    let g = MADE.lock();
    let m = g.as_ref()?.values().find(|e| e.base == base)?;
    let t = crate::gpu::desc::Tsharp::decode(&m.desc);
    Some((t.width, t.height, if matches!(t.ty, 11 | 12 | 13 | 15) { t.depth.max(1) } else { 1 }))
}

#[allow(dead_code)]
pub fn made(t: u64) -> Option<Made> {
    MADE.lock().as_ref().and_then(|m| m.get(&t).cloned())
}

/// For the status report: how many textures the engine made, by usage.
pub fn status() -> String {
    let g = MADE.lock();
    let Some(m) = g.as_ref() else { return "    half: no texture made yet\n".into() };
    let mut by_usage: std::collections::BTreeMap<u32, u32> = Default::default();
    for e in m.values() {
        *by_usage.entry(e.usage).or_insert(0) += 1;
    }
    let placed = m.values().filter(|e| e.base != 0).count();
    let mut bases: Vec<u64> = m.values().map(|e| e.base).filter(|&b| b != 0).collect();
    bases.sort_unstable();
    format!(
        "    half: {} textures made by the engine ({} calls, {} returned none), by usage: {:?}; {} with memory named, from {:#x} to {:#x}\n",
        m.len(),
        CALLS.load(Ordering::Relaxed),
        FAILED.load(Ordering::Relaxed),
        by_usage,
        placed,
        bases.first().copied().unwrap_or(0),
        bases.last().copied().unwrap_or(0)
    )
}
