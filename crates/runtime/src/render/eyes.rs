//! For tests (`eyes on`, `eyes off <name>`): where each picture that was shown looks and from where, when it was handed over and what it is; each update of the game's camera; and all movement of the mouse
//! meanwhile. `tools/hand.py` says by that how far the view is behind the hand and how evenly it turns.
//!
//! (After another port of the owner's, its native/eyes.rs: PROVENANCE.md.)

use between::Rows;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::fmt::Write;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::Instant;

static ON: AtomicBool = AtomicBool::new(false);
pub fn on() -> bool {
    ON.load(Relaxed)
}

/// What a picture is drawn from: its camera, how far on from the engine's frame before it (0: that frame's own), the time it has the mouse of (None: it was not asked).
#[derive(Clone, Copy)]
struct Drawn {
    eye: Rows,
    part: f32,
    had: Option<Instant>,
}
#[derive(Default)]
struct Eyes {
    drawn: HashMap<u64, Drawn>,
    text: String,
}
static EYES: Mutex<Option<Eyes>> = Mutex::new(None);

fn ms(t: Instant) -> f64 {
    let now = Instant::now();
    let ago = if now >= t { (now - t).as_secs_f64() } else { -(t - now).as_secs_f64() };
    crate::log::elapsed_ms() - ago * 1e3
}

/// Picture `number` is drawn from this camera.
pub fn drawn(number: u64, eye: Rows, part: f32, had: Option<Instant>) {
    if on() {
        let mut g = EYES.lock();
        let e = g.get_or_insert_default();
        if e.drawn.len() > 4096 {
            e.drawn.clear();
        }
        e.drawn.insert(number, Drawn { eye, part, had });
    }
}
/// It goes to the window. `generated`: one made between two others, whose camera nobody knows.
pub fn shown(number: u64) {
    if on() {
        let now = ms(Instant::now());
        let mut g = EYES.lock();
        let e = g.get_or_insert_default();
        let _ = match e.drawn.remove(&number) {
            Some(d) => {
                let ahead = [0, 1, 2].map(|r| d.eye[r][2] as f64);
                let (yaw, pitch) = (ahead[0].atan2(ahead[2]).to_degrees(), ahead[1].clamp(-1.0, 1.0).asin().to_degrees());
                writeln!(e.text, "p {now:.3} {number} {:.3} {yaw:.4} {pitch:.4} {:.4} {:.4} {:.4} {:.3}", d.part, d.eye[0][3], d.eye[1][3], d.eye[2][3], d.had.map_or(0.0, ms))
            }
            None => writeln!(e.text, "g {now:.3} {number}"),
        };
    }
}
/// The mouse moved: all its counts so far, and how many degrees one is worth.
pub fn mouse(now: Instant, total: [i64; 2]) {
    if on() {
        let _ = writeln!(EYES.lock().get_or_insert_default().text, "m {:.3} {} {}", ms(now), total[0], total[1]);
    }
}
/// Anything else, in words: a line that begins with its kind.
pub fn note(f: impl FnOnce(f64) -> String) {
    if on() {
        let line = f(ms(Instant::now()));
        let mut g = EYES.lock();
        let t = &mut g.get_or_insert_default().text;
        t.push_str(&line);
        t.push('\n');
    }
}

pub fn command(what: Option<&str>, name: Option<&str>) -> Result<(), String> {
    match what {
        Some("on") => {
            *EYES.lock() = None;
            ON.store(true, Relaxed);
            Ok(())
        }
        Some("off") => {
            ON.store(false, Relaxed);
            let e = EYES.lock().take().unwrap_or_default();
            let f = crate::run_dir().ok_or("no folder")?.join(format!("eyes-{}.txt", name.unwrap_or("x")));
            std::fs::write(&f, &e.text).map_err(|e| e.to_string())?;
            crate::info!("eyes: {} lines in {}", e.text.lines().count(), f.display());
            Ok(())
        }
        _ => Err("eyes on | off <name>".into()),
    }
}
