//! The game's shaders made ahead for this graphics card and its driver, by the game's own program run without the game (`--prepare`). The game does the same at its start, in its window, where
//! they aren't made yet. Here it can be done before.
//!
//! Whether they are made is asked of the game's program too (`--check`, as the launcher opens and after each game): it knows the card, the driver and what it has kept. All of this runs on the
//! launcher's working threads (`work`).

use crate::sys;
use dsconfig::paths::Paths;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// How the game's program ends: everything made, stopped as asked, it runs already.
pub const DONE: i32 = 0;
pub const STOPPED: i32 = 4;
pub const GAME_RUNS: i32 = 9;

/// The longest the check may take. (It asks the driver for a device: a second or two, more after a driver update. The program itself gives up after 100 s.)
const CHECK: Duration = Duration::from_secs(120);

/// What the game's program says of itself and its shaders.
#[derive(Clone, Default, Debug, PartialEq)]
pub struct Answer {
    pub version: String,
    pub card: String,
    pub ready: bool,
}

/// The program is asked by one at a time, and isn't asked while its file is being replaced.
static BUSY: Mutex<()> = Mutex::new(());
/// Waits for a question under way, for whoever changes the program's files.
pub fn wait_check() {
    drop(BUSY.lock().unwrap_or_else(|e| e.into_inner()));
}

fn read_answer(out: &str) -> Option<Answer> {
    let get = |k: &str| out.lines().find_map(|l| l.trim().strip_prefix(k)?.trim_start().strip_prefix('=')).map(|v| v.trim().to_string());
    Some(Answer { version: get("version")?, card: format!("{}, driver {}", get("device")?, get("driver")?), ready: get("prepared")? == "yes" })
}

/// Asks the game's program.
pub fn ask(p: &Paths) -> Result<Answer, String> {
    let _one = BUSY.lock().unwrap_or_else(|e| e.into_inner());
    let mut cmd = Command::new(dsconfig::paths::game_exe_in(&p.exe_dir));
    cmd.arg("--check").current_dir(&p.exe_dir).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
    let mut child = sys::spawn_quiet(&mut cmd).map_err(|e| e.to_string())?;
    // (Read on a thread of its own: a process left behind that holds the pipe holds nothing up here.)
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    if let Some(mut so) = child.stdout.take() {
        std::thread::spawn(move || {
            use std::io::Read;
            let mut out = String::new();
            let _ = so.read_to_string(&mut out);
            let _ = tx.send(out);
        });
    }
    let t = Instant::now();
    let code = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s.code(),
            Ok(None) if t.elapsed() < CHECK => std::thread::sleep(Duration::from_millis(50)),
            _ => {
                let _ = child.kill();
                return Err(format!("no answer in {} s", CHECK.as_secs()));
            }
        }
    };
    let out = rx.recv_timeout(Duration::from_secs(5)).unwrap_or_default();
    read_answer(&out).ok_or_else(|| format!("no answer (exit code {code:?})"))
}

/// Has them made, from the start of it to its end: how the program ended. `far`: how much is done (0 to 1), and the minutes it may still take. What is made stays when it is stopped.
pub fn make(p: &Paths, far: &dyn Fn(f32, Option<u64>), stop: &AtomicBool) -> Result<i32, String> {
    let _one = BUSY.lock().unwrap_or_else(|e| e.into_inner());
    let file = p.shader_progress();
    let asked = file.with_extension("stop");
    let _ = std::fs::create_dir_all(&p.cache);
    let clean = || {
        let _ = std::fs::remove_file(&file);
        let _ = std::fs::remove_file(&asked);
    };
    clean();
    let mut cmd = Command::new(dsconfig::paths::game_exe_in(&p.exe_dir));
    cmd.arg("--prepare").arg("--progress").arg(&file).current_dir(&p.exe_dir).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    let mut child = sys::spawn_quiet(&mut cmd).map_err(|e| e.to_string())?;
    sys::keep_awake(true);
    let since = Instant::now();
    let mut told = false;
    let code = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s.code().unwrap_or(-1),
            Ok(None) => {}
            Err(_) => break -1,
        }
        if stop.load(Relaxed) && !std::mem::replace(&mut told, true) {
            let _ = std::fs::write(&asked, "stop\n");
        }
        if let Some(k) = std::fs::read_to_string(&file).ok().as_deref().and_then(done) {
            far(k, minutes(k, since.elapsed().as_secs_f32()));
        }
        std::thread::sleep(Duration::from_millis(300));
    };
    sys::keep_awake(false);
    clean();
    Ok(code)
}

/// How far it is ("<done> <of>" in the file's first line).
fn done(s: &str) -> Option<f32> {
    let mut w = s.lines().next()?.split_whitespace().map(|x| x.parse::<u64>());
    let (n, of) = (w.next()?.ok()?, w.next()?.ok()?);
    (of > 0).then(|| n.min(of) as f32 / of as f32)
}

/// What is left to do, in whole minutes, `k` of it done in `secs`; None: too early to tell.
fn minutes(k: f32, secs: f32) -> Option<u64> {
    (k >= 0.05 && secs > 10.0).then(|| (secs * (1.0 - k.min(1.0)) / k / 60.0).ceil() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_programs_answer_is_read() {
        let a = read_answer("version = 0.3.0\r\ndevice = Radeon RX 6700 XT\ndriver = AMD 26.1\nprepared = yes\n").unwrap();
        assert_eq!(a, Answer { version: "0.3.0".into(), card: "Radeon RX 6700 XT, driver AMD 26.1".into(), ready: true });
        assert!(!read_answer("version = 1\ndevice = a\ndriver = b\nprepared = no").unwrap().ready);
        assert_eq!(read_answer("version = 1\n"), None);
    }

    #[test]
    fn progress_and_what_is_left() {
        assert_eq!((done("250 1000\n250 1000\n"), done("0 0\n"), done("")), (Some(0.25), None, None));
        assert_eq!((minutes(0.5, 60.0), minutes(0.25, 60.0), minutes(0.01, 60.0)), (Some(1), Some(3), None));
    }
}
