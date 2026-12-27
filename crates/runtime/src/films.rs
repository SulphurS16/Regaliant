//! Films at their own speed, at any frame rate.
//!
//! The engine shows a film's next picture when the last one has stayed for so many drawn frames (0x982360, once a drawn frame for every open film): with the setting for 60 frames a second a film of
//! 30 pictures gets a new one at every second frame, however long those last. Without a frame limit the opening film ran at twice its speed at 120 frames a second and four times at 240 (a player's
//! report, 0.2.3), and so did the pictures on loading screens, the title's background, the credits and the help's little films. Below 60 frames a second they were slow. Only at the engine's own
//! "no limit" does it ask Bink's clock, which counts whole milliseconds.
//!
//! Here a picture is due when its time has come by the PC's clock: two frames each at 60 frames a second, evenly, and at any other rate as near to its time as the frames allow. The engine does the
//! rest as ever (the first picture at once, the pause, reading ahead).
//!
//! A film (0x90 bytes): +0x1C 1 while it plays, +0x24 whether it has a picture, +0x28 Bink's record, +0x84 for which setting +0x88 was worked out, +0x88 how many frames a picture stays beyond the
//! first (below 0: by Bink's clock), +0x8C how many it has stayed. Bink's record: +0x0C the picture it is at, +0x14 and +0x18 its pictures a second, as a fraction.

use crate::own::{own, rd, wr};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

own! {
    step(also): 0x982360, fn(u64, u64), step;
}
/// The engine's settings of the display: a pointer to them, the frames a second it means to show at +0x30.
const DISPLAY: u64 = 0x2f0_a988;

/// An open film: itself, Bink's record, the picture it was at, how long the present one has been due, when it was last looked at.
struct Film {
    film: u64,
    bink: u64,
    at: u32,
    waited: f64,
    seen: Instant,
}
static OPEN: Mutex<Vec<Film>> = Mutex::new(Vec::new());
/// When one was last played (`log::elapsed_ms`, whole).
static PLAYED: AtomicU64 = AtomicU64::new(0);
/// A film plays now: the logos, the title's background, the opening, the credits, a loading screen's.
pub fn playing() -> bool {
    let t = PLAYED.load(Relaxed);
    t != 0 && crate::log::elapsed_ms() as u64 <= t + 100
}
/// Pictures shown, frames that kept the last one.
static DID: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether the next picture is due in a frame that lasts `frame`, `waited` seconds after the last one was (this frame's counted), for a film whose pictures last `each`; and what is left over.
fn due(waited: f64, frame: f64, each: f64) -> (bool, f64) {
    // (Its time comes nearer to this frame than to the next. Frames longer than its pictures show one each, and nothing is saved up for later.)
    if waited + frame * 0.5 >= each { (true, (waited - each).min(each)) } else { (false, waited) }
}

extern "sysv64" fn step(film: u64, context: u64) {
    let Some(f) = own::step() else { return };
    // SAFETY: the engine's film and what it points to, read as its own function does.
    unsafe {
        let bink = rd::<u64>(film + 0x28);
        let display = rd::<u64>(crate::own::base() + DISPLAY);
        if bink != 0 && display != 0 && rd::<i32>(film + 0x1C) == 1 {
            let (at, rate, by) = (rd::<u32>(bink + 0x0C), rd::<u32>(bink + 0x14), rd::<u32>(bink + 0x18));
            let now = Instant::now();
            PLAYED.store(crate::log::elapsed_ms() as u64, Relaxed);
            let mut g = OPEN.lock();
            g.retain(|x| now - x.seen < std::time::Duration::from_secs(2) || x.film == film);
            if rate > 0 && by > 0 && rate < 1000 * by {
                let each = by as f64 / rate as f64;
                let k = match g.iter().position(|x| x.film == film) {
                    // (Another film at the same place, or this one from its beginning.)
                    Some(k) if g[k].bink != bink || at < g[k].at => {
                        g[k] = Film { film, bink, at, waited: each, seen: now };
                        k
                    }
                    Some(k) => k,
                    None => {
                        g.push(Film { film, bink, at, waited: each, seen: now });
                        g.len() - 1
                    }
                };
                let x = &mut g[k];
                // (A test's frames last as long as it says.)
                let frame = crate::speeds::told().unwrap_or((now - x.seen).as_secs_f64()).min(0.25);
                x.seen = now;
                x.at = at;
                let (show, left) = due(x.waited + frame, frame, each);
                x.waited = left;
                drop(g);
                if crate::rates::on() {
                    DID[!show as usize].fetch_add(1, Relaxed);
                    wr(film + 0x84, rd::<u32>(display + 0x30));
                    wr(film + 0x88, if show { 0i32 } else { i32::MAX });
                    wr(film + 0x8C, 0u32);
                } else if rd::<i32>(film + 0x88) == i32::MAX {
                    // (`rates off`: the engine works its own out again.)
                    wr(film + 0x84, u32::MAX);
                }
            }
        }
    }
    f(film, context);
}

pub fn status() -> String {
    let l = OPEN.lock().iter().map(|x| format!("{:#x} at picture {}", x.film, x.at)).collect::<Vec<_>>().join(", ");
    format!("    films: {} pictures shown at their time, {} frames kept the last one{}\n", DID[0].load(Relaxed), DID[1].load(Relaxed), if l.is_empty() { l } else { format!("; open: {l}") })
}

#[cfg(test)]
mod tests {
    use super::due;

    #[test]
    fn a_film_keeps_its_speed() {
        for each in [1.0 / 30.0, 1001.0 / 30000.0, 1.0 / 24.0] {
            for rates in [vec![30.0], vec![45.0], vec![60.0], vec![59.94], vec![75.0], vec![120.0], vec![144.0], vec![165.0], vec![240.0], vec![450.0], vec![90.0, 300.0, 61.0]] {
                let (mut waited, mut shown, mut t, mut k, mut stays, mut longest) = (each, 0, 0.0, 0usize, 0.0f64, 0.0f64);
                while t < 20.0 {
                    let frame = 1.0 / rates[k % rates.len()];
                    k += 1;
                    let (show, left) = due(waited + frame, frame, each);
                    waited = left;
                    if show {
                        shown += 1;
                        if shown > 2 {
                            longest = longest.max(stays);
                        }
                        stays = 0.0;
                    }
                    stays += frame;
                    t += frame;
                }
                let wants = 20.0 / each;
                let most = 20.0 * rates.iter().sum::<f64>() / rates.len() as f64;
                assert!((shown as f64 - wants.min(most)).abs() < 3.0, "{each} at {rates:?}: {shown} of {wants}");
                // No picture stays for more than a frame longer than it should (a little more where the frames jump about: half a frame early, then half a frame late).
                let frame = 1.0 / rates.iter().fold(1e9f64, |a, b| a.min(*b));
                assert!(longest < each.max(frame) + frame * if rates.len() > 1 { 1.3 } else { 1.01 }, "{each} at {rates:?}: {longest}");
            }
        }
        // At 60 frames a second a film of 30 shows each picture for two.
        let (mut waited, mut l) = (1.0 / 30.0, Vec::new());
        for k in 0..20 {
            let (show, left) = due(waited + 1.0 / 60.0, 1.0 / 60.0, 1.0 / 30.0);
            waited = left;
            if show {
                l.push(k);
            }
        }
        assert!(l[1..].windows(2).all(|w| w[1] - w[0] == 2), "{l:?}");
    }
}
