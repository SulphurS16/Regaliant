//! An effect has its changing values from its first moment on.
//!
//! An object that shows particles (`ParticleInstance`) starts them in 0xdd3350: it has the particles' manager make the effect and gives it the values the object sets (`Controls`, by 0xdd3630), but only
//! where none of them can change. Changing ones, a variable of the interface's for example, come with the object's next step (0xdd28a0). That is mostly the next thing to happen, but where the manager
//! hands the new effect to the card first (0xa88e70, another job), it is born without them. The loading screens' fog has such a value, `fade_in_time`, 0 until it is set: then its dark backdrop, a card
//! over the whole view that fades in, stands there at full strength, and a picture was black as an area began to load, once in 20 to 30 times (docs/native/ENGINE.md, "Loading a place").
//!
//! Here they get them at once.
//!
//! The object: +0x1b0 and +0x1b8 its effects (16 bytes each, the manager first, 0 for none), +0x280 what it was made from (+0x68 there: the values), +0x288 bit 2 whether any of them can change.

use crate::own::{base, own, rd};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

own! {
    start(also): 0xdd3350, fn(u64) -> u64, start;
}
/// `DS_EFFECTS=0`: as the game does it, to compare.
fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_EFFECTS").map_or(true, |v| v.trim() != "0"))
}
/// Gives the effects of an object (the first) the values listed (the second).
const VALUES: u64 = 0xdd_3630;

/// Effects started with values that can change.
static COUNT: AtomicU64 = AtomicU64::new(0);

extern "sysv64" fn start(object: u64) -> u64 {
    let Some(game) = own::start() else { return 0 };
    let r = game(object);
    // SAFETY: the engine's object, read as its own function just did, and that function called as it calls it itself where no value can change.
    unsafe {
        if on() && r as u8 == 1 && rd::<u8>(object + 0x288) & 4 != 0 && rd::<u64>(object + 0x1b0) != rd::<u64>(object + 0x1b8) {
            let values: extern "sysv64" fn(u64, u64) = std::mem::transmute(base() + VALUES);
            values(object, rd::<u64>(object + 0x280) + 0x68);
            COUNT.fetch_add(1, Relaxed);
        }
    }
    r
}

pub fn status() -> String {
    format!("    effects: {} started with values that change, given at once\n", COUNT.load(Relaxed))
}
