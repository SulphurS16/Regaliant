//! The Shaders page: the game's shaders made ahead for this graphics card and its driver, by the game's own program run without the
//! game (`--prepare`). The game does the same at its start, in its window, where they aren't made yet. Here it can be done before.
//!
//! Whether they are made is asked of the game's program too (`--check`, on a thread of its own as the launcher opens and after each
//! game): it knows the card, the driver and what it has kept.

use crate::ui::{self, Builder};
use crate::{App, sys};
use std::path::PathBuf;
use std::process::Child;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::UI::WindowsAndMessaging::{KillTimer, SetTimer};

const ID_PREPARE: i32 = 201;
const ID_STOP: i32 = 202;
/// The timers of the preparation's progress and of the check's answer.
pub const TIMER: usize = 3;
pub const CHECK_TIMER: usize = 4;

/// How the game's program ends: everything made, stopped as asked, it runs already.
const DONE: i32 = 0;
const STOPPED: i32 = 4;
const GAME_RUNS: i32 = 9;

/// The longest the check may take. (It asks the driver for a device: a second or two, more after a driver update.)
const CHECK_SECS: u64 = 120;

const NO_WINDOW: u32 = 0x0800_0000;
const BELOW_NORMAL: u32 = 0x0000_4000;

#[derive(Default)]
pub struct Page {
    status: usize,
    bar: usize,
    prepare: usize,
    stop: usize,
    folder: usize,
    child: Option<Child>,
    since: Option<Instant>,
    stopping: bool,
    /// The game starts once they are made (Play was pressed meanwhile).
    then_play: bool,
    /// What the last preparation came to, where it wasn't simply done.
    note: Option<&'static str>,
}

/// What the game's program says of itself and its shaders.
#[derive(Clone, Default, Debug, PartialEq)]
struct Answer {
    version: String,
    card: String,
    ready: bool,
}

static ANSWER: Mutex<Option<Result<Answer, String>>> = Mutex::new(None);
static ASKING: AtomicBool = AtomicBool::new(false);

fn answer() -> Option<Result<Answer, String>> {
    ANSWER.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

fn h(v: usize) -> HWND {
    v as HWND
}

fn read_answer(out: &str) -> Option<Answer> {
    let get = |k: &str| out.lines().find_map(|l| l.trim().strip_prefix(k)?.trim_start().strip_prefix('=')).map(|v| v.trim().to_string());
    Some(Answer { version: get("version")?, card: format!("{}, driver {}", get("device")?, get("driver")?), ready: get("prepared")? == "yes" })
}

/// Asks the game's program, unless it is being asked.
pub fn start_check(app: &App) {
    if !app.game.ok || running(app) || ASKING.swap(true, SeqCst) {
        return;
    }
    *ANSWER.lock().unwrap_or_else(|e| e.into_inner()) = None;
    let (exe, dir) = (dsconfig::paths::game_exe_in(&app.paths.exe_dir), app.paths.exe_dir.clone());
    std::thread::spawn(move || {
        let mut cmd = std::process::Command::new(&exe);
        cmd.arg("--check").current_dir(&dir).stdin(std::process::Stdio::null()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::null());
        let r = sys::spawn_in_job(&mut cmd, NO_WINDOW | BELOW_NORMAL).map_err(|e| e.to_string()).and_then(|mut child| {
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
                    Ok(None) if t.elapsed().as_secs() < CHECK_SECS => std::thread::sleep(Duration::from_millis(50)),
                    _ => {
                        let _ = child.kill();
                        return Err(format!("no answer in {CHECK_SECS} s"));
                    }
                }
            };
            let out = rx.recv_timeout(Duration::from_secs(5)).unwrap_or_default();
            read_answer(&out).ok_or_else(|| format!("no answer (exit code {code:?})"))
        });
        *ANSWER.lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
        ASKING.store(false, SeqCst);
    });
    // SAFETY: the launcher's own window.
    unsafe { SetTimer(app.hwnd, CHECK_TIMER, 300, None) };
}

/// Whether the game's program is being asked now (it writes a log, and its file can't be replaced meanwhile).
pub fn checking() -> bool {
    ASKING.load(SeqCst)
}

/// Waits for that, for whoever changes the program's files.
pub fn wait_check() {
    let t = Instant::now();
    while checking() && t.elapsed().as_secs() < 20 {
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// The check's timer: its answer shown once it is there.
pub fn check_tick(app: &mut App) {
    let Some(a) = answer() else { return };
    // SAFETY: the launcher's own window.
    unsafe { KillTimer(app.hwnd, CHECK_TIMER) };
    match &a {
        Ok(a) => crate::log(app, &format!("check: the game's program {}, {}, shaders {}", a.version, a.card, if a.ready { "made" } else { "to be made" })),
        Err(e) => crate::log(app, &format!("check: {e}")),
    }
    refresh(app);
}

/// The game's program is of another version than the launcher: a new version unpacked while the old game still ran leaves the old
/// program in place.
fn other_version() -> Option<String> {
    let Some(Ok(a)) = answer() else { return None };
    (a.version != crate::VERSION).then(|| format!("The game's program is version {} and the launcher is version {}. Close the game and unpack the whole new version again.", a.version, crate::VERSION))
}

fn text(app: &App) -> String {
    if !app.game.ok {
        return "Choose the game on the Game page first.".into();
    }
    if let Some(t) = other_version() {
        return t;
    }
    match (answer(), app.shaders.note) {
        (Some(Ok(a)), _) if a.ready => "The shaders are ready for this graphics card and driver.".into(),
        (_, Some(n)) => n.into(),
        (Some(_), _) => "The shaders are not made yet. The game makes them when it starts.".into(),
        (None, _) if checking() => "Checking the game.".into(),
        (None, _) => String::new(),
    }
}

pub fn build(app: &mut App) {
    let b: Builder = app.builder();
    // SAFETY: controls of the launcher's own window.
    unsafe {
        let r = (16, 62, 748, 62);
        let about = "Regaliant makes the game's shaders for this PC once, so that nothing stutters later. It takes a few minutes, and again after a graphics driver update. You can do it here, or the game does it when it starts.";
        app.put(2, b.label(about, r, -1), r);
        let r = (16, 134, 748, 40);
        app.shaders.status = app.put(2, b.label("", r, -1), r) as usize;
        let r = (16, 178, 748, 20);
        app.shaders.bar = app.put(2, b.progress(r, -1), r) as usize;
        let r = (16, 210, 140, 30);
        app.shaders.prepare = app.put(2, b.button("Make them now", r, ID_PREPARE), r) as usize;
        let r = (164, 210, 100, 30);
        app.shaders.stop = app.put(2, b.button("Stop", r, ID_STOP), r) as usize;
        let r = (16, 262, 748, 40);
        app.shaders.folder = app.put(2, b.label("", r, -1), r) as usize;
        // (The folder of an installed copy can move to another drive; a portable one keeps its files beside it.)
        if app.paths.layout == dsconfig::paths::Layout::Installed {
            let r = (16, 306, 200, 30);
            app.put(2, b.button("Move to another folder...", r, crate::cachemove::ID_MOVE), r);
        }
    }
    show_folder(app);
    refresh(app);
}

/// The page's line on where shaders and logs are kept (again after a move).
pub fn show_folder(app: &App) {
    // SAFETY: the page's own control.
    unsafe { ui::set_text(h(app.shaders.folder), &format!("Shaders and logs are kept in {}.", ui::short(&app.paths.cache, 90))) };
}

/// The page while its folder is moved (`cachemove::tick`): what it says, how far it is, Stop for the move.
pub fn show_move(app: &App, text: &str, permille: u32) {
    // SAFETY: the page's own controls.
    unsafe {
        ui::set_text(h(app.shaders.status), text);
        ui::show(h(app.shaders.bar), app.page == 2);
        ui::set_progress(h(app.shaders.bar), permille);
        ui::enable(h(app.shaders.prepare), false);
        ui::enable(h(app.shaders.stop), true);
    }
}

/// The page while nothing runs.
pub fn refresh(app: &mut App) {
    if running(app) || crate::cachemove::moving(app) {
        return;
    }
    let ready = matches!(answer(), Some(Ok(a)) if a.ready);
    // SAFETY: the page's own controls.
    unsafe {
        ui::set_text(h(app.shaders.status), &text(app));
        ui::show(h(app.shaders.bar), false);
        ui::enable(h(app.shaders.prepare), app.game.ok && !ready && app.running.is_none() && other_version().is_none());
        ui::enable(h(app.shaders.stop), false);
    }
}

/// They are being made.
pub fn running(app: &App) -> bool {
    app.shaders.child.is_some()
}

fn progress_file(app: &App) -> PathBuf {
    app.paths.shader_progress()
}

fn start(app: &mut App) {
    if running(app) || !app.game.ok || app.running.is_some() || crate::cachemove::moving(app) || crate::game::compressing(app) || crate::update::downloading(app) {
        return;
    }
    wait_check();
    let file = progress_file(app);
    let _ = std::fs::create_dir_all(&app.paths.cache);
    let _ = std::fs::remove_file(&file);
    let _ = std::fs::remove_file(file.with_extension("stop"));
    let mut cmd = std::process::Command::new(dsconfig::paths::game_exe_in(&app.paths.exe_dir));
    cmd.arg("--prepare").arg("--progress").arg(&file).current_dir(&app.paths.exe_dir);
    cmd.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null());
    app.shaders.note = None;
    match sys::spawn_in_job(&mut cmd, NO_WINDOW | BELOW_NORMAL) {
        Ok(c) => {
            crate::log(app, "shaders: being made");
            app.shaders.child = Some(c);
            app.shaders.since = Some(Instant::now());
            app.shaders.stopping = false;
            sys::keep_awake(true);
            // SAFETY: the launcher's own window and controls.
            unsafe {
                SetTimer(app.hwnd, TIMER, 500, None);
                ui::set_text(h(app.shaders.status), "Reading the game's shaders.");
                ui::set_progress(h(app.shaders.bar), 0);
                ui::show(h(app.shaders.bar), app.page == 2);
                ui::enable(h(app.shaders.prepare), false);
                ui::enable(h(app.shaders.stop), true);
            }
            app.update_play();
        }
        Err(e) => {
            crate::log(app, &format!("shaders: the game's program could not be started ({e})"));
            app.shaders.note = Some("The game's program could not be started.");
            refresh(app);
        }
    }
}

/// Play while they are being made: the game starts once they are.
pub fn play_after(app: &mut App) {
    app.shaders.then_play = true;
    app.set_status("The game starts once its shaders are made.");
}

/// Asks the preparation to stop. What is made stays.
pub fn stop(app: &mut App) {
    if !running(app) || std::mem::replace(&mut app.shaders.stopping, true) {
        return;
    }
    app.shaders.then_play = false;
    let _ = std::fs::write(progress_file(app).with_extension("stop"), "stop\n");
    // SAFETY: the page's own controls.
    unsafe {
        ui::set_text(h(app.shaders.status), "Stopping after the shaders being made now.");
        ui::enable(h(app.shaders.stop), false);
    }
}

/// The launcher closes meanwhile: the program is asked to stop, and ended if it takes long.
pub fn end_for_close(app: &mut App) {
    stop(app);
    if let Some(mut c) = app.shaders.child.take() {
        let t = Instant::now();
        while matches!(c.try_wait(), Ok(None)) && t.elapsed().as_secs() < 3 {
            std::thread::sleep(Duration::from_millis(50));
        }
        sys::end_job(3000);
    }
}

/// How far it is, in thousandths ("<done> <of>" in the file's first line).
fn far(s: &str) -> Option<u32> {
    let mut w = s.lines().next()?.split_whitespace().map(|x| x.parse::<u64>());
    let (n, of) = (w.next()?.ok()?, w.next()?.ok()?);
    (of > 0).then(|| (n.min(of) * 1000 / of) as u32)
}

/// What is left to do, in whole minutes, `k` thousandths done in `secs`; None: too early to tell.
fn minutes(k: u32, secs: f64) -> Option<u64> {
    (k >= 50 && secs > 10.0).then(|| (secs * (1000 - k.min(1000)) as f64 / k as f64 / 60.0).ceil() as u64)
}

/// The preparation's timer: how far it is, and its end.
pub fn tick(app: &mut App) {
    let Some(c) = app.shaders.child.as_mut() else { return };
    let ended = match c.try_wait() {
        Ok(None) => None,
        Ok(Some(s)) => Some(s.code().unwrap_or(-1)),
        Err(_) => Some(-1),
    };
    let secs = app.shaders.since.map_or(0.0, |t| t.elapsed().as_secs_f64());
    let Some(code) = ended else {
        if let Some(k) = std::fs::read_to_string(progress_file(app)).ok().as_deref().and_then(far)
            && !app.shaders.stopping
        {
            let left = match minutes(k, secs) {
                Some(1) => ", about a minute more".to_string(),
                Some(n) if n > 1 => format!(", about {n} minutes more"),
                _ => String::new(),
            };
            // SAFETY: the page's own controls.
            unsafe {
                ui::set_text(h(app.shaders.status), &format!("Making the shaders, {}%{left}.", k / 10));
                ui::set_progress(h(app.shaders.bar), k);
            }
        }
        return;
    };
    // SAFETY: the launcher's own window.
    unsafe { KillTimer(app.hwnd, TIMER) };
    app.shaders.child = None;
    sys::keep_awake(false);
    let file = progress_file(app);
    let _ = std::fs::remove_file(&file);
    let _ = std::fs::remove_file(file.with_extension("stop"));
    crate::log(app, &format!("shaders: ended after {secs:.0} s (code {code})"));
    app.shaders.note = match code {
        DONE => None,
        STOPPED => Some("Stopped. The next time it goes on from there."),
        GAME_RUNS => Some("The game is running. Close it first."),
        _ => Some("Not all shaders could be made. The game makes the rest when it starts."),
    };
    let play = std::mem::take(&mut app.shaders.then_play);
    app.set_status("");
    app.update_play();
    if play {
        crate::start_game(app);
    } else {
        start_check(app);
    }
    refresh(app);
}

pub fn command(app: &mut App, id: i32, code: u32) {
    match (id, code) {
        (ID_PREPARE, 0) => start(app),
        (ID_STOP, 0) if crate::cachemove::moving(app) => crate::cachemove::stop(app),
        (ID_STOP, 0) => stop(app),
        (crate::cachemove::ID_MOVE, 0) => crate::cachemove::start(app),
        _ => {}
    }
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
        assert_eq!(far("250 1000\n250 1000\n"), Some(250));
        assert_eq!(far("0 0\n"), None);
        assert_eq!(far(""), None);
        assert_eq!(minutes(500, 60.0), Some(1));
        assert_eq!(minutes(250, 60.0), Some(3));
        assert_eq!(minutes(10, 60.0), None);
    }
}
