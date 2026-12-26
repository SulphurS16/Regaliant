//! Every texture and target the engine makes, from its birth: `CTexture::Create` (eboot+0x8ffed0, PS5CTexture.cpp; its signature is
//! spelled out in the executable: `static CTexture *CTexture::Create(int, int, int, int, int, EFormat, EUsage, EAntiAliasType, const char
//! *, const CreateTextureParams *)`). Ours calls the game's own and gives what it made to `textures`: the image of it, numbered in its
//! descriptor before the game has it.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Calls of the maker, those that returned nothing.
static CALLS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The texture's name: a text of the game's, at most 128 bytes, empty when none. (Some callers pass no name and leave whatever the
/// argument's place held: only readable memory is read, page by page.)
fn name_of(p: u64) -> String {
    let mut v = Vec::new();
    for a in p..p.saturating_add(128) {
        if (a == p || a & 0xFFF == 0) && (p < 0x10000 || !crate::mem::readable(a, 1)) {
            break;
        }
        // SAFETY: readable memory of the game's.
        match unsafe { (a as *const u8).read() } {
            0 => break,
            b => v.push(b),
        }
    }
    String::from_utf8_lossy(&v).into_owned()
}

#[allow(clippy::too_many_arguments)]
extern "sysv64" fn create(w: i32, h: i32, d: i32, a4: i32, a5: i32, format: u32, usage: u32, aa: u32, name: u64, params: u64) -> u64 {
    let Some(game) = own::create() else { return 0 };
    // (The library's own maker of its descriptor runs inside: the image comes here.)
    let t = super::textures::creating(|| game(w, h, d, a4, a5, format, usage, aa, name, params));
    CALLS[0].fetch_add(1, Relaxed);
    if t == 0 {
        CALLS[1].fetch_add(1, Relaxed);
        return 0;
    }
    crate::hle::libs::fiber::with_room(|| super::textures::created(t, usage, &name_of(name)));
    t
}

crate::own::own! {
    create (also): 0x8ffed0, fn(i32, i32, i32, i32, i32, u32, u32, u32, u64, u64) -> u64, create;
}

pub fn status() -> String {
    format!("    render: textures: the engine's maker called {} times, {} of them for nothing\n", CALLS[0].load(Relaxed), CALLS[1].load(Relaxed))
}
