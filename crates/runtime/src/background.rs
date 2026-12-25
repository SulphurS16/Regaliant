//! The game while another window is in front of it: muted, or held where it is (the player's Mute in Background and Pause in Background).
//!
//! Held, the game's main thread waits at the start of its next frame (`wait`, from `gamestep`), so nothing of the game goes on: its clock doesn't either, as a frame never lasts longer than a tenth of a
//! second to it. Its sound dies away and stays where it is (`audio`): nothing more is taken from what the game has ready, and the threads that make it wait as they do for a full queue. A controller stops
//! shaking. The window keeps its last picture.
//!
//! A test's window lies behind the owner's for good and doesn't count as in the background; the control command `background 1|0` says so instead.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::Relaxed};
use std::time::{Duration, Instant};

pub static MUTE: AtomicBool = AtomicBool::new(false);
pub static PAUSE: AtomicBool = AtomicBool::new(false);
/// What a test says: 1 in the background, 2 in front.
pub static SAID: AtomicU8 = AtomicU8::new(0);

/// Whether another window is in front.
fn behind() -> bool {
    match SAID.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static TEST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *TEST.get_or_init(|| ["DS_WINDOW_BEHIND", "DS_NO_DEVICES"].iter().any(|v| std::env::var(v).is_ok_and(|v| v.trim() == "1"))) {
        return false;
    }
    crate::host::window::get().is_some() && !crate::host::window::in_front()
}

/// Its sound isn't to be heard now.
pub fn muted() -> bool {
    MUTE.load(Relaxed) && behind()
}
/// It is held now. (Not while it is ending.)
pub fn held() -> bool {
    PAUSE.load(Relaxed) && behind() && !crate::host::window::CLOSED.load(Relaxed) && !crate::ENDING.load(Relaxed)
}

/// On the game's main thread, as a frame begins: waits while it is held.
pub fn wait() {
    if !held() {
        return;
    }
    crate::info!("background: the game is held while another window is in front");
    crate::input::rumble(0, 0);
    let from = Instant::now();
    let _w = crate::thread::waiting("the window is in the background", 0, None);
    while held() {
        std::thread::sleep(Duration::from_millis(20));
    }
    crate::perfhud::anew();
    crate::info!("background: the game goes on after {:.1} s", from.elapsed().as_secs_f64());
}
