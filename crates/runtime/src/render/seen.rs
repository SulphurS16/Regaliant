//! When each picture really comes onto the screen: a test's, `DS_PRESENT_SEEN=1`. Presents get numbers then, and a thread of its own waits until each has been shown (`VK_KHR_present_wait`). `seen.txt` in
//! the run's folder has a line for each: the log's clock (ms), the time since the one before (ms), `e` for a frame of the engine's or `b` for a picture in between. `tools/pace.py` reads it.
//!
//! (After another port of the owner's, 2026-12-27, which went at half the display's rate under V-Sync for seconds wherever land came in. Nobody had seen it: every run that measured went without V-Sync, and the
//! moments at which pictures are handed over don't tell.)

use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::io::Write;
use std::sync::OnceLock;
use std::time::Duration;

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_PRESENT_SEEN").is_ok_and(|v| v.trim() == "1") && super::gpu().is_some_and(|g| g.caps.present_wait))
}

/// Presents on their way: the window's, the number, whether the engine's.
static LINE: Mutex<VecDeque<(gpulayer::Latency, u64, bool)>> = Mutex::new(VecDeque::new());
static MORE: Condvar = Condvar::new();

/// A present went to the window with this number.
pub fn presented(window: gpulayer::Latency, id: u64, engines: bool) {
    static THREAD: std::sync::Once = std::sync::Once::new();
    THREAD.call_once(|| {
        let _ = std::thread::Builder::new().name("seen".into()).spawn(run);
    });
    LINE.lock().push_back((window, id, engines));
    MORE.notify_one();
}

fn run() {
    let Some(mut out) = crate::run_dir().and_then(|d| std::fs::File::create(d.join("seen.txt")).ok()).map(std::io::BufWriter::new) else { return };
    crate::thread::sampler_priority();
    let (mut last, mut written) = (0.0, 0u32);
    loop {
        let (window, id, engines) = {
            let mut g = LINE.lock();
            while g.is_empty() {
                MORE.wait(&mut g);
            }
            g.pop_front().unwrap()
        };
        // (A picture the window never shows, as one a newer one took the place of, counts as shown with that one.)
        let there = window.wait_shown(id, Duration::from_millis(250));
        let now = crate::log::elapsed_ms();
        let _ = writeln!(out, "{now:.3} {:.3} {}{}", now - last, if engines { 'e' } else { 'b' }, if there { "" } else { "?" });
        last = now;
        written += 1;
        if written % 64 == 0 {
            let _ = out.flush();
        }
    }
}
