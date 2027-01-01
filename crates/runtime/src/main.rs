//! dsport: runs Demon's Souls (PS5, PPSA01341, version 1.07) as a program of the PC's: the game's own code as it is, the port's
//! versions of the system libraries it calls, and the port's own renderer (`render`).

// No console window: players start it from the launcher or Explorer (redirected output still
// reaches development tools).
#![windows_subsystem = "windows"]

#[macro_use]
mod log;
mod achievements;
mod attacks;
mod audio;
mod background;
mod bodies;
mod camhook;
mod cloth;
mod control;
mod cpucheck;
mod display;
mod displayclock;
mod dispmode;
mod effects;
mod ehframe;
mod exception;
mod first_settings;
mod game;
mod fence;
mod fetch;
mod films;
mod gamestep;
mod guestprof;
mod heap;
mod heapsites;
mod heapcount;
mod heapwho;
mod filemap;
mod hle;
mod host;
mod hostload;
mod input;
mod jitter;
mod jobidle;
mod jobsample;
mod jobtrace;
mod languages;
mod latency;
mod loader;
mod loading;
mod mem;
mod own;
mod patch;
mod pcsettings;
mod perfhud;
mod pspad;
mod quit;
mod rates;
mod redzone;
mod rest;
mod render;
mod sample;
mod sections;
mod sound;
mod spatial;
mod scene;
mod speeds;
mod textbox;
mod thread;
mod titlefix;
mod titlemem;
mod tls;
mod turn;
mod uistate;
mod vgdiag;
mod vrr;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub struct Config {
    /// Where the port keeps its files (`dsconfig::paths`: the checkout's local-data, a portable
    /// folder, or the player's AppData folders).
    pub paths: dsconfig::paths::Paths,
    /// Why the game folder cannot be used (told to the player at start), if so.
    pub game_problem: Option<String>,
    /// No game folder chosen yet (`game_problem` says so): a player's start opens the launcher.
    pub game_unset: bool,
    /// Application root (`PPSA01341-app0`): read-only assets mounted at /app0.
    pub app: PathBuf,
    /// The game's files: the application folder, with its update's where that has one of its own, or its `.zar` archive (`game`).
    pub source: dsconfig::zar::Source,
    /// The decrypted executable's folder in `source` ("" or "decrypted").
    pub code_dir: String,
    /// Where the title's own libraries lie in `source`.
    pub modules: Vec<String>,
    pub run_dir: PathBuf,
    pub seconds: Option<u64>,
    /// Development control channel (`control`).
    pub control: Option<PathBuf>,
    /// `--prepare`: the game's programs made ahead for this card and driver, without the game (`render::ahead::prepare`, the launcher's).
    pub prepare: bool,
    /// `--check`: says the version, the card, its driver and whether the programs are made for them (the launcher's).
    pub check: bool,
    /// `--progress <file>`: how far `--prepare` is, for the launcher.
    pub progress: Option<PathBuf>,
    /// `--safe-mode` (the launcher's, for one start): the PC settings' defaults for this session only, in a window, without an upscaler.
    pub safe_mode: bool,
    pub trace: bool,
    pub lenient: bool,
    pub debug: bool,
    pub headless: bool,
    /// Only the settings a first start begins with are picked (`first_settings`).
    first_settings: bool,
    /// Only the device with what DLSS asks for is made (`render::upscale::try_alone`).
    try_dlss: bool,
}

static RUN_DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
static PATHS: std::sync::OnceLock<dsconfig::paths::Paths> = std::sync::OnceLock::new();

/// Where the port keeps its files (set at start).
pub fn paths() -> &'static dsconfig::paths::Paths {
    PATHS.get_or_init(dsconfig::paths::Paths::current)
}

pub fn run_dir() -> Option<&'static Path> {
    RUN_DIR.get().map(|p| p.as_path())
}

/// The host heap (`heap`: mimalloc or the Windows heap) reporting implausibly
/// large requests (almost always a guest value misread as a size) with the
/// requesting host frames, before the request fails and aborts the process.
struct GuardedAlloc;

const HUGE_ALLOC: usize = 4 << 30;

#[cold]
fn report_huge_alloc(size: usize) {
    use std::io::Write;
    let mut frames = [std::ptr::null_mut::<std::ffi::c_void>(); 24];
    let n = unsafe { windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(1, 24, frames.as_mut_ptr(), std::ptr::null_mut()) } as usize;
    let mut err = std::io::stderr().lock();
    let _ = writeln!(err, "huge host allocation of {size} bytes ({size:#x}) requested; frames:");
    for f in &frames[..n] {
        let _ = writeln!(err, "    {}", exception::host_symbol(*f as u64));
    }
}

/// Memory set aside at the start for the end's message and log when the host heap runs out
/// (`heap_refused`), given back first.
static HEAP_RESERVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// The end for want of host memory under way (`heap_refused`).
static HEAP_END: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The player told why the game ends (`fatal_exit`'s message up).
static TOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Sets `HEAP_RESERVE` aside: 32 MiB of commit, never touched.
fn reserve_heap_room() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    let p = unsafe { VirtualAlloc(std::ptr::null(), 32 << 20, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
    HEAP_RESERVE.store(p as usize, std::sync::atomic::Ordering::Relaxed);
}

/// The host heap refused a request: Windows' commit limit reached (a player's log of
/// 2026-12-11, issue #5, ended at a bare abort, 0xc0000409 and no message, after "error
/// 1455"). Tried again for about 3 s while memory frees up, then the game ends with the memory
/// message, as a refused commit of the game's own memory does (`mem::commit_retry`).
#[cold]
#[inline(never)]
fn heap_refused(size: usize, again: impl Fn() -> *mut u8) -> *mut u8 {
    use std::sync::atomic::Ordering::{Relaxed, SeqCst};
    // (A huge request is a misread value, not want of memory: it fails as it would.)
    if size > HUGE_ALLOC {
        return std::ptr::null_mut();
    }
    // (The thread running the end: the room set aside given back, one more try, then the
    // request fails, which aborts: waiting here would wait for itself, the game frozen with no
    // message, the review of 2026-12-12.)
    if ENDER.try_with(|e| e.get()).unwrap_or(false) {
        release_heap_room();
        return again();
    }
    // (The end under way: this thread waits for it, as `fatal_exit`'s later callers do.)
    let wait = || -> ! {
        loop {
            std::thread::sleep(Duration::from_secs(1));
        }
    };
    if ENDING.load(Relaxed) || HEAP_END.load(Relaxed) {
        wait();
    }
    heap::give_back();
    for _ in 0..30 {
        std::thread::sleep(Duration::from_millis(100));
        let p = again();
        if !p.is_null() {
            return p;
        }
    }
    if HEAP_END.swap(true, SeqCst) {
        wait();
    }
    // (This thread runs the end from here: a refused allocation of its own, the reason's below,
    // fails at once instead of waiting for itself, the review of 2026-12-12. It may hold a lock
    // the end needs, the log's: `fatal_exit`'s watchdog then tells the player and ends the game.)
    let _ = ENDER.try_with(|e| e.set(true));
    release_heap_room();
    fatal_exit(EXIT_MEMORY, &format!("out of memory: the host heap refused {size} bytes for 3 s"))
}

thread_local! {
    /// This thread runs the end (`fatal_exit`, `no_gpu_exit`): its refused allocations fail at
    /// once (`heap_refused`).
    static ENDER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Gives `HEAP_RESERVE` back to Windows (once): room for the end's own allocations.
fn release_heap_room() {
    let r = HEAP_RESERVE.swap(0, std::sync::atomic::Ordering::SeqCst);
    if r != 0 {
        unsafe { windows_sys::Win32::System::Memory::VirtualFree(r as _, 0, windows_sys::Win32::System::Memory::MEM_RELEASE) };
    }
}

/// The end begun on this thread (`fatal_exit`, `no_gpu_exit`): the room set aside given back,
/// and a watchdog that tells the player and ends the game if the end has not told them within
/// 15 s (a thread holding a lock the end needs, the log's, while it waits in `heap_refused`;
/// stack walks or a log flush stuck under heavy paging). The message is made here, while the
/// room is free.
fn end_begun(code: u32) -> PreparedMessage {
    let _ = ENDER.try_with(|e| e.set(true));
    release_heap_room();
    let text = fatal_text(code);
    // (The message prepared here, its text in UTF-16 and whether it is shown: the watchdog
    // allocates nothing, and is an ender too, so that memory run out cannot hold it in
    // `heap_refused` after it has claimed the telling, the review of 2026-12-12.)
    let told = player_error_prepare(&text);
    let mine = told.clone();
    let _ = std::thread::Builder::new().name("end watchdog".into()).spawn(move || {
        let _ = ENDER.try_with(|e| e.set(true));
        std::thread::sleep(Duration::from_secs(15));
        if !TOLD.swap(true, std::sync::atomic::Ordering::SeqCst) {
            player_error_show(&told);
            unsafe { windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), code) };
        }
    });
    mine
}

/// Tells the player, unless another thread has (the watchdog: it ends the game once the player
/// has read its message, so the end waits instead of closing that message under them).
fn tell_once(m: &PreparedMessage) {
    if TOLD.swap(true, std::sync::atomic::Ordering::SeqCst) {
        loop {
            std::thread::sleep(Duration::from_secs(1));
        }
    }
    player_error_show(m);
}

unsafe impl std::alloc::GlobalAlloc for GuardedAlloc {
    unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
        if l.size() > HUGE_ALLOC {
            report_huge_alloc(l.size());
        }
        let mut p = unsafe { heap::HostAlloc.alloc(l) };
        if p.is_null() {
            p = heap_refused(l.size(), || unsafe { heap::HostAlloc.alloc(l) });
        }
        if !p.is_null() {
            heapsites::count(p, l.size() as i64);
        }
        if heapsites::tracked(l.size()) {
            heapsites::note_alloc(p, l.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: std::alloc::Layout) -> *mut u8 {
        if l.size() > HUGE_ALLOC {
            report_huge_alloc(l.size());
        }
        let mut p = unsafe { heap::HostAlloc.alloc_zeroed(l) };
        if p.is_null() {
            p = heap_refused(l.size(), || unsafe { heap::HostAlloc.alloc_zeroed(l) });
        }
        if !p.is_null() {
            heapsites::count(p, l.size() as i64);
        }
        if heapsites::tracked(l.size()) {
            heapsites::note_alloc(p, l.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
        heapsites::count(p, -(l.size() as i64));
        if heapsites::tracked(l.size()) {
            heapsites::note_free(p);
        }
        unsafe { heap::HostAlloc.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, new_size: usize) -> *mut u8 {
        if new_size > HUGE_ALLOC {
            report_huge_alloc(new_size);
        }
        if heapsites::tracked(l.size()) {
            heapsites::note_free(p);
        }
        let mut q = unsafe { heap::HostAlloc.realloc(p, l, new_size) };
        if q.is_null() {
            q = heap_refused(new_size, || unsafe { heap::HostAlloc.realloc(p, l, new_size) });
        }
        if !q.is_null() {
            heapsites::count(p, -(l.size() as i64));
            heapsites::count(q, new_size as i64);
        }
        if heapsites::tracked(new_size) {
            heapsites::note_alloc(q, new_size);
        }
        q
    }
}

#[global_allocator]
static ALLOCATOR: GuardedAlloc = GuardedAlloc;

/// A failure before the log exists, written to `early-failure.txt` in a dated folder of its own
/// in the logs folder, as a session's (so the launcher's Open logs selects it), personal paths
/// left out as in the log; that file's place for the player's message, or nothing
/// when it could not be written.
fn early_failure_note(what: &str) -> String {
    let dir = paths().logs().join(utc_stamp());
    let file = dir.join("early-failure.txt");
    let text = format!("{}\n", log::redact(what));
    if std::fs::create_dir_all(&dir).is_ok() && std::fs::write(&file, text).is_ok() {
        format!("\n\n{}", log::redact(&file.display().to_string()))
    } else {
        String::new()
    }
}

pub(crate) fn utc_stamp() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64;
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    // Civil-from-days (Howard Hinnant).
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{:04}{:02}{:02}-{:02}{:02}{:02}", y, m, d, rem / 3600, (rem / 60) % 60, rem % 60)
}

fn parse_args() -> Config {
    let mut paths = dsconfig::paths::Paths::current();
    let mut seconds = None;
    let mut trace = false;
    let mut lenient = false;
    let mut debug = false;
    let mut headless = false;
    let mut control = None;
    let mut app = None;
    let mut prepare = false;
    let mut check = false;
    let mut progress = None;
    let mut safe_mode = false;
    let mut first_settings = false;
    let mut try_dlss = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--seconds" => seconds = args.next().and_then(|s| s.parse().ok()),
            "--trace" => trace = true,
            "--lenient" => lenient = true,
            "--debug" => debug = true,
            "--headless" => headless = true,
            "--root" => {
                // A development checkout's root (its local-data holds everything).
                let root = PathBuf::from(args.next().expect("--root needs a path"));
                let data = root.join("local-data");
                paths = dsconfig::paths::Paths { layout: dsconfig::paths::Layout::Dev, exe_dir: paths.exe_dir.clone(), user: data.clone(), cache: data, root: Some(root) };
            }
            "--control" => control = Some(PathBuf::from(args.next().expect("--control needs a path"))),
            "--app" => app = Some(PathBuf::from(args.next().expect("--app needs a path"))),
            "--progress" => progress = Some(PathBuf::from(args.next().expect("--progress needs a file"))),
            "--safe-mode" => safe_mode = true,
            "--first-settings" => first_settings = true,
            "--try-dlss" => try_dlss = true,
            "--at-once" => render::ahead::AT_ONCE.store(true, std::sync::atomic::Ordering::Relaxed),
            // (The second names are those older launchers call them by: an update may be tried with one still open.)
            "--check" | "--translation-fingerprint" => check = true,
            "--prepare" | "--native-prepare" => prepare = true,
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(2);
            }
        }
    }
    if safe_mode {
        // SAFETY: still the only thread (parse_args runs before any is started).
        unsafe { set_unless_given("DS_UPSCALER", "off") };
    }
    // The game: `--app`, else the folder chosen in the launcher (or the checkout's own copy),
    // checked as the launcher checks it (`dsconfig::game`).
    // (`DS_GAME=<folder or .zar>`: another copy for a development run.)
    let chosen = app.or_else(|| std::env::var_os("DS_GAME").filter(|v| !v.is_empty()).map(PathBuf::from)).or_else(|| paths.chosen_game());
    let (app, source, code_dir, modules, game_problem) = match chosen.as_deref().map(dsconfig::game::check) {
        Some(Ok(g)) => (g.app, g.source, g.code_dir, g.modules, None),
        Some(Err(e)) => {
            let dir = chosen.clone().unwrap_or_default();
            (dir.clone(), dsconfig::zar::Source::Dir(dir.clone()), "decrypted".to_string(), Vec::new(), Some(format!("{e}\n\n{}", dir.display())))
        }
        None => (PathBuf::new(), dsconfig::zar::Source::Dir(PathBuf::new()), String::new(), Vec::new(), Some("Choose the game in the launcher first.".to_string())),
    };
    let game_unset = chosen.is_none();
    // (The launcher's quick checks log apart from the game's sessions: `Paths::check_logs`.)
    let run_dir = if check { paths.check_logs() } else { paths.logs() }.join(utc_stamp());
    Config {
        app,
        source,
        code_dir,
        modules,
        run_dir,
        paths,
        game_problem,
        game_unset,
        seconds,
        trace,
        lenient,
        debug,
        // (Neither shows a window or a message box: the launcher speaks for them.)
        headless: headless || check || prepare || first_settings || try_dlss,
        // (`DS_CONTROL=<file>`: the same for a game the launcher starts, in tests of a package.)
        control: control.or_else(|| std::env::var_os("DS_CONTROL").filter(|v| !v.is_empty()).map(PathBuf::from)),
        prepare,
        check,
        progress,
        safe_mode,
        first_settings,
        try_dlss,
    }
}

/// Keeps the newest `keep` run directories without a KEEP marker
/// (`DS_KEEP_RUNS=<n>` sets the number); those with one are never removed
/// and take no place among them (until 2026-11-05 they did, and with ~170
/// marked the unmarked ones lasted ~30 boots). A run marks itself when its
/// GPU device is lost or it crashes (`keep_run`).
fn prune_runs(runs: &Path, keep: usize) {
    let keep = std::env::var("DS_KEEP_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(keep);
    let Ok(rd) = std::fs::read_dir(runs) else { return };
    // (Run folders are named by their time; the quick checks' `checks` folder is not one.)
    let dated = |p: &Path| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(|c: char| c.is_ascii_digit()));
    let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir() && dated(p) && !p.join("KEEP").exists()).collect();
    dirs.sort();
    let n = dirs.len().saturating_sub(keep);
    // (The burst frames of the runs kept but the newest BURSTS_KEPT go, all but those their
    // picture scan flagged: the tours' bursts are full size since 2026-12-13, ~4 MB a frame, and
    // 100 runs' bursts and dumps had reached ~400 GB by then.)
    const BURSTS_KEPT: usize = 10;
    for d in &dirs[n..dirs.len().saturating_sub(BURSTS_KEPT).max(n)] {
        prune_bursts(d);
    }
    for d in dirs.into_iter().take(n) {
        let _ = std::fs::remove_dir_all(&d);
    }
}

/// A run's burst frames (`<name>_NNNN.png`) removed, but those its picture scan names
/// (`faultshots.txt`, tools/faultshots.py: a line `  <file>: <why>` each).
fn prune_bursts(dir: &Path) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let flagged: std::collections::HashSet<String> = std::fs::read_to_string(dir.join("faultshots.txt"))
        .map(|s| s.lines().filter_map(|l| l.strip_prefix("  ").and_then(|l| l.split(':').next()).map(str::to_string)).collect())
        .unwrap_or_default();
    let burst = |n: &str| n.strip_suffix(".png").and_then(|s| s.rsplit_once('_')).is_some_and(|(a, d)| !a.is_empty() && d.len() == 4 && d.bytes().all(|b| b.is_ascii_digit()));
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if burst(&name) && !flagged.contains(&name) {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

/// Keeps this run's directory from pruning (`prune_runs`): a line naming
/// why, appended to its KEEP marker.
pub fn keep_run(reason: &str) {
    if let Some(dir) = RUN_DIR.get() {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("KEEP")) {
            let _ = writeln!(f, "{reason}");
        }
    }
}

pub fn fatal_report(text: &str) {
    crate::log::write(crate::log::Level::Error, format_args!("{text}"));
    let (missing, first) = hle::kernel::fs::missing_game_files();
    if missing > 0 {
        crate::log::write(crate::log::Level::Error, format_args!("game files: {missing} file(s) the game opened are missing from its folder, the first {first:?}: the copy is incomplete"));
    }
    if let Some(dir) = RUN_DIR.get() {
        let mut t = crate::log::redact(text).into_owned();
        if missing > 0 {
            t.push_str(&format!("\ngame files missing from the game folder: {missing}, the first {first:?}\n"));
        }
        let _ = std::fs::write(dir.join("crash.txt"), t.as_bytes());
    }
    keep_run("crashed (crash.txt)");
}

fn thread_summary() -> String {
    thread_summary_ex(false)
}

/// Every thread's stacks (ours, then the title's and the queues'), taken on a thread of their
/// own and given up after 20 s (a thread stuck inside the driver may not answer a stack walk).
fn stacks_bounded() -> String {
    let (tx, rx) = std::sync::mpsc::channel();
    let _ = std::thread::Builder::new().name("stacks".into()).spawn(move || {
        let _ = tx.send(format!("our threads:\n{}the title's threads and the queues:\n{}", host_thread_stacks(), thread_summary_ex(true)));
    });
    rx.recv_timeout(Duration::from_secs(20)).unwrap_or_else(|_| "the threads' stacks were not taken within 20 s (a thread did not answer)".to_string())
}

/// Guest threads and their states; with `with_stacks`, each running thread is
/// sampled (rip, frame chain, guest return addresses) for hang diagnosis.
/// The stacks of this process's own threads by name (the renderer's, the window's), for the stall watch
/// (`DS_STALL_WATCH`): they are in no other dump.
fn host_thread_stacks() -> String {
    let mut named: Vec<(String, u32)> = thread::own_threads().into_iter().map(|(t, n)| (n, t)).collect();
    named.sort();
    let mut s = String::new();
    for (name, tid) in named {
        if let Some(st) = exception::sample_thread(tid, 0) {
            s.push_str(&format!("    '{name}' ({tid}): {st}\n"));
        }
    }
    s
}

/// Ctrl+F10 in the window: what every thread waits on, then the stacks (the `stacks` report:
/// ours and the title's, the GPU queues, the audio), written to the log, for a player's report
/// of a hang the game still draws through (issue #14: a loading screen that never ends, its fog
/// moving at 60 fps). On a thread of its own, so the window's messages go on meanwhile. The waits
/// come first because they need no thread to answer; the stacks need each thread's context, and
/// a thread stuck inside the driver may never give it (`stacks_bounded` waits 20 s). One report
/// at a time; none after one whose stacks were not taken (its sampling thread may still wait).
pub(crate) fn stacks_hotkey() {
    use std::sync::atomic::{AtomicBool, Ordering};
    static BUSY: AtomicBool = AtomicBool::new(false);
    if BUSY.swap(true, Ordering::SeqCst) {
        info!("Ctrl+F10: the previous report is not finished (or its stacks were not taken): none now");
        return;
    }
    let spawned = std::thread::Builder::new().name("stacks-hotkey".into()).spawn(|| {
        let flip = host::FRAMES.load(Ordering::Relaxed);
        info!("Ctrl+F10 at flip {flip}: every thread and what it waits on:\n{}", thread_summary_ex(false));
        let stacks = stacks_bounded();
        let taken = !stacks.starts_with("the threads' stacks were not taken");
        info!("Ctrl+F10 at flip {flip}: the stacks:\n{stacks}");
        if taken {
            BUSY.store(false, Ordering::SeqCst);
        }
    });
    if spawned.is_err() {
        BUSY.store(false, Ordering::SeqCst);
    }
}

fn thread_summary_ex(with_stacks: bool) -> String {
    let mut s = String::new();
    let list: Vec<&'static thread::GuestThread> = match thread::THREADS.try_lock() {
        Some(threads) => threads.iter().copied().collect(),
        None => return s,
    };
    for t in list {
        let state = match t.exited.try_lock() {
            Some(g) => match *g {
                Some(v) => format!("exited({v:#x}) at {:.3} s", t.exit_ms.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0),
                None => "running".into(),
            },
            None => "?".into(),
        };
        let tid = t.host_tid.load(std::sync::atomic::Ordering::Relaxed);
        s.push_str(&format!("    thread {} '{}' host-tid {} {}\n", t.id, t.name(), tid, state));
        if state == "running" {
            if let Some(w) = thread::describe_wait(t) {
                s.push_str(&format!("        {w}\n"));
            }
        }
        if with_stacks && state == "running" {
            if let Some(st) = exception::sample_thread(tid as u32, 16) {
                s.push_str(&format!("        {st}\n"));
            }
        }
    }
    s.push_str(&format!("    values: {}\n    memory: {}; {} faults that were over when they were looked at\n", host::tune::line(), sections::split_line(), exception::OVER.load(std::sync::atomic::Ordering::Relaxed)));
    s.push_str(&render::status());
    s.push_str(&render::generate::status());
    s.push_str(&titlefix::status());
    s.push_str(&pcsettings::direct::status());
    s.push_str(&turn::status());
    s.push_str(&effects::status());
    s.push_str(&titlemem::status());
    s.push_str(&displayclock::status_line());
    s.push_str(&hle::libs::agc_cmd::emit_status());
    s.push_str(&audio::status());
    s.push_str(&hle::libs::audio2::status());
    s.push_str(&hle::libs::ajm::status());
    s.push_str(&hle::libs::acm_conv::status());
    s.push_str(&sound::status());
    s.push_str(&hle::libs::ampr::stats_line());
    s.push_str(&hle::iostat::status());
    s
}

/// Exit codes the launcher knows (`crates/launcher`): the game files cannot be used (told at
/// start), the processor lacks what the game's code needs, the GPU device was lost.
pub const EXIT_GAME_FILES: u32 = 3;
pub const EXIT_CPU: u32 = 8;
pub const EXIT_DEVICE_LOST: u32 = 5;
/// The game's modules could not be loaded, linked or patched (told by `fatal_exit`).
pub const EXIT_START: u32 = 0xD502;
/// Another session runs with the same data folder (told at start).
pub const EXIT_RUNNING: u32 = 9;
/// The process could not be set up before its log (told at start).
pub const EXIT_EARLY: u32 = 10;
/// Windows ran out of memory for the game (told by `fatal_exit`).
pub const EXIT_MEMORY: u32 = 7;
/// The launcher's check did not end (`hung`).
const EXIT_HUNG: i32 = 14;
/// No usable Vulkan device at start (told by `fatal_exit`): a lost GPU that
/// needs Windows restarted, a missing or old driver.
pub const EXIT_NO_GPU: u32 = 11;

/// Whether this run has no window (`--headless`): no message boxes then.
pub static HEADLESS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tells the player about a failure in a message box (the log alone reaches no one), unless
/// this is a development run (`DS_MESSAGES=1` shows them there too) or a headless one.
pub fn player_error(text: &str) {
    player_error_show(&player_error_prepare(text));
}

/// `player_error`'s message made ready: whether it is shown, its title and text in UTF-16.
#[derive(Clone)]
struct PreparedMessage {
    show: bool,
    title: Vec<u16>,
    text: Vec<u16>,
}

/// (In the player's language, `dsconfig::words`: the texts themselves are English here and in the log.)
fn player_error_prepare(text: &str) -> PreparedMessage {
    textbox::speak();
    let dev = paths().layout == dsconfig::paths::Layout::Dev;
    let show = std::env::var("DS_MESSAGES").map(|v| v == "1").unwrap_or(!dev) && !HEADLESS.load(std::sync::atomic::Ordering::Relaxed);
    let w = |s: &str| s.encode_utf16().chain(std::iter::once(0)).collect::<Vec<u16>>();
    PreparedMessage { show, title: w("Regaliant"), text: w(&dsconfig::words::t(text)) }
}

/// Shows a prepared message (`player_error_prepare`), allocating nothing.
fn player_error_show(m: &PreparedMessage) {
    if !m.show {
        return;
    }
    use windows_sys::Win32::UI::WindowsAndMessaging::{MB_ICONERROR, MB_OK, MB_SETFOREGROUND, MB_TOPMOST, MessageBoxW};
    unsafe { MessageBoxW(std::ptr::null_mut(), m.text.as_ptr(), m.title.as_ptr(), MB_OK | MB_ICONERROR | MB_SETFOREGROUND | MB_TOPMOST) };
}

/// What the player is told when the game has to end (`fatal_exit`; the log has the reason), and its log folder.
fn fatal_text(code: u32) -> String {
    let log = RUN_DIR.get().map(|d| format!("\n\n{}", d.display())).unwrap_or_default();
    let said = dsconfig::exit::said(code).unwrap_or_default();
    match hle::kernel::fs::missing_game_files() {
        // (A copy missing files the game opened: the crash comes from them, issues #56 and #57.)
        (n, first) if n > 0 && said == dsconfig::exit::FAULT => format!("{}\n\n{} is missing.{log}", dsconfig::exit::said(dsconfig::exit::FILES).unwrap_or_default(), first.first().map(|p| p.trim_start_matches('/')).unwrap_or_default()),
        _ => format!("{said}{log}"),
    }
}

/// This program's build as symbol stores name it: its PDB's GUID and age, read from the debug
/// directory of its own image. A player's log names the exact build, and the release's symbols
/// folder (`scripts/package.ps1`: `dist/symbols/<package>-<build id>`) is named by it ("none":
/// no CodeView record, a build without debug information).
fn build_id() -> String {
    unsafe {
        let base = windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(std::ptr::null()) as *const u8;
        if base.is_null() {
            return "none".into();
        }
        let rd32 = |p: *const u8| std::ptr::read_unaligned(p as *const u32);
        let nt = base.add(rd32(base.add(0x3c)) as usize);
        let opt = nt.add(24);
        if std::ptr::read_unaligned(opt as *const u16) != 0x20b {
            return "none".into();
        }
        let (dir, size) = (rd32(opt.add(112 + 6 * 8)) as usize, rd32(opt.add(112 + 6 * 8 + 4)) as usize);
        for i in 0..size / 28 {
            let e = base.add(dir + 28 * i);
            if rd32(e.add(12)) != 2 {
                continue;
            }
            let cv = base.add(rd32(e.add(20)) as usize);
            if std::slice::from_raw_parts(cv, 4) != b"RSDS" {
                continue;
            }
            let g = std::slice::from_raw_parts(cv.add(4), 16);
            let d4: String = g[8..16].iter().map(|b| format!("{b:02X}")).collect();
            return format!(
                "{:08X}{:04X}{:04X}{d4}{:X}",
                u32::from_le_bytes([g[0], g[1], g[2], g[3]]),
                u16::from_le_bytes([g[4], g[5]]),
                u16::from_le_bytes([g[6], g[7]]),
                rd32(cv.add(20))
            );
        }
        "none".into()
    }
}

/// The command line, the memory and Windows' build (the run's log, for a player's report).
fn system_line() -> String {
    let args: Vec<String> = std::env::args().skip(1).collect();
    render::pc_left();
    heapcount::start();
    let mem = {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        let g = |b: u64| b as f64 / (1u64 << 30) as f64;
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 {
            format!("memory {:.1} GiB ({:.1} free), commit limit {:.1} GiB ({:.1} free)", g(m.ullTotalPhys), g(m.ullAvailPhys), g(m.ullTotalPageFile), g(m.ullAvailPageFile))
        } else {
            "memory unknown".to_string()
        }
    };
    // (RtlGetVersion: the real build, not the manifest's.)
    let build = unsafe {
        #[repr(C)]
        struct Ver {
            size: u32,
            major: u32,
            minor: u32,
            build: u32,
            platform: u32,
            csd: [u16; 128],
        }
        let ntdll = windows_sys::Win32::System::LibraryLoader::GetModuleHandleA(c"ntdll.dll".as_ptr() as *const u8);
        match windows_sys::Win32::System::LibraryLoader::GetProcAddress(ntdll, c"RtlGetVersion".as_ptr() as *const u8) {
            Some(f) => {
                let f: unsafe extern "system" fn(*mut Ver) -> i32 = std::mem::transmute(f);
                let mut v: Ver = std::mem::zeroed();
                v.size = std::mem::size_of::<Ver>() as u32;
                if f(&mut v) == 0 { format!("Windows {}.{} build {}", v.major, v.minor, v.build) } else { "Windows build unknown".to_string() }
            }
            None => "Windows build unknown".to_string(),
        }
    };
    // (Mains or battery, and the battery saver: a laptop on battery runs the preparation slower.)
    let power = unsafe {
        use windows_sys::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
        let mut s: SYSTEM_POWER_STATUS = std::mem::zeroed();
        if GetSystemPowerStatus(&mut s) != 0 {
            let source = match s.ACLineStatus {
                0 => "on battery",
                1 => "on mains power",
                _ => "power source unknown",
            };
            let battery = if s.BatteryFlag & 128 != 0 { String::new() } else if s.BatteryLifePercent <= 100 { format!(", battery {}%", s.BatteryLifePercent) } else { ", battery level unknown".to_string() };
            format!("{source}{battery}{}", if s.SystemStatusFlag == 1 { ", battery saver on" } else { "" })
        } else {
            "power unknown".to_string()
        }
    };
    format!("{build}; {mem}; {} logical processors; {power}; args {:?}", gpulayer::processors(), args)
}

/// One game at a time for a data folder (two would share its saves, settings and programs): a second start is told and ends. The
/// preparation (`--prepare`) holds a lock of its own and doesn't begin beside a game. A game started beside it asks it to stop, as
/// the launcher's Stop does, and waits for it: the next one goes on from there. (Each takes its own first and looks at the
/// other's then, so that of two started at once one sees the other.)
fn single_instance(cfg: &Config) {
    use windows_sys::Win32::Foundation::{CloseHandle, ERROR_ALREADY_EXISTS, GetLastError};
    use windows_sys::Win32::System::Threading::{CreateMutexW, OpenMutexW};
    if cfg.check {
        return;
    }
    // (Named by the data folder: a checkout and a player's install don't exclude each other.)
    let key: String = cfg.paths.user.display().to_string().chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' }).collect();
    let name = |what: &str| format!("Local\\Regaliant_{key}{what}").encode_utf16().chain(std::iter::once(0)).collect::<Vec<u16>>();
    let (game, preparation) = (name(""), name("_prepare"));
    // SAFETY: names that end in a zero; a lock taken is kept until the process ends.
    let take = |n: &[u16]| unsafe {
        let h = CreateMutexW(std::ptr::null(), 0, n.as_ptr());
        let theirs = !h.is_null() && GetLastError() == ERROR_ALREADY_EXISTS;
        if theirs {
            CloseHandle(h);
        }
        !theirs
    };
    // SAFETY: as above.
    let held = |n: &[u16]| unsafe {
        const SYNCHRONIZE: u32 = 0x0010_0000;
        let h = OpenMutexW(SYNCHRONIZE, 0, n.as_ptr());
        !h.is_null() && {
            CloseHandle(h);
            true
        }
    };
    if cfg.prepare {
        if !take(&preparation) || held(&game) {
            info!("the game or another preparation runs with this data folder: this one does not begin");
            log::flush();
            std::process::exit(EXIT_RUNNING as i32);
        }
        return;
    }
    if !take(&game) {
        error!("another game session runs with the same data folder: this start ends");
        player_error(dsconfig::exit::said(EXIT_RUNNING).unwrap_or_default());
        log::flush();
        std::process::exit(EXIT_RUNNING as i32);
    }
    if held(&preparation) {
        let t = Instant::now();
        let _ = std::fs::write(cfg.paths.shader_progress().with_extension("stop"), "stop (the game starts)\n");
        while held(&preparation) && t.elapsed() < Duration::from_secs(30) {
            std::thread::sleep(Duration::from_millis(100));
        }
        info!("the preparation of the game's programs was asked to stop for this start: {:.1} s", t.elapsed().as_secs_f64());
    }
}

/// Only the first thread that ends the game tells the player (others wait for the end).
static ENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// No usable graphics device at start (`render::init`): the player is told and the game ends with EXIT_NO_GPU.
pub fn no_gpu_exit(reason: &str) -> ! {
    if ENDING.swap(true, std::sync::atomic::Ordering::SeqCst) {
        loop {
            std::thread::sleep(Duration::from_secs(1));
        }
    }
    let text = end_begun(EXIT_NO_GPU);
    display::restore_on_exit();
    session_ended();
    crate::log::write(crate::log::Level::Error, format_args!("terminating: {reason}"));
    crate::log::try_flush();
    tell_once(&text);
    unsafe {
        windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), EXIT_NO_GPU);
    }
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}

/// The watch after a compile the game went on from when the driver crashed in it
/// (`gpulayer::guard`): a lock one of the abandoned driver frames held could stop anything
/// after it (the next compile, a shader module, a submit, an allocation): the game would freeze
/// for good, with no word, worse than the crash. Once a recovery happened it ends the game as a
/// stopped graphics card when for two minutes the game's frames stand still (where it runs: the
/// walk's flips), or, before the game's first frame and in the preparation, guarded compiles stay
/// in progress and none finishes. Started with the session, idle until then: a thread started
/// after the crash could wait for good on the loader's lock (the review of 2026-12-13). Its time
/// is its own wakes, so a PC's sleep does not count.
fn compile_watch() {
    let _ = std::thread::Builder::new().name("compile watch".into()).spawn(|| {
        use std::sync::atomic::Ordering::Relaxed;
        const WAKE: Duration = Duration::from_secs(5);
        const STILL_WAKES: u32 = 24;
        let (mut done, mut flip, mut still) = (0u64, 0u64, 0u32);
        loop {
            std::thread::sleep(WAKE);
            let (d, f) = (gpulayer::guard::DONE.load(Relaxed), host::FRAMES.load(Relaxed));
            let moved = if background::held() { true } else if f != 0 { f != flip } else { d != done || gpulayer::guard::ACTIVE.load(Relaxed) == 0 };
            (done, flip) = (d, f);
            if moved || gpulayer::guard::RECOVERED.load(Relaxed) == 0 {
                still = 0;
                continue;
            }
            still += 1;
            if still >= STILL_WAKES {
                let what = if f != 0 { "the game's frames stood still for two minutes" } else { "a pipeline compile stood still for two minutes" };
                fatal_exit(EXIT_DEVICE_LOST, &format!("{what} after the graphics driver crashed in an earlier compile the game went on from"));
            }
        }
    });
}

pub fn fatal_exit(code: u32, reason: &str) -> ! {
    if ENDING.swap(true, std::sync::atomic::Ordering::SeqCst) {
        loop {
            std::thread::sleep(Duration::from_secs(1));
        }
    }
    let text = end_begun(code);
    // Exclusive fullscreen's display mode back first (the desktop must not stay changed).
    display::restore_on_exit();
    session_ended();
    // (What is being compiled just now is no sign of a crash, unless this end is one.)
    if reason != "fatal exception"
        && let Some(g) = render::gpu()
    {
        g.ended();
    }
    // After a fault, every thread's frames (what the others were doing:
    // the title's teardown when a job read freed memory).
    // (None at the memory's end: built before the player is told, it could take the room given
    // back for the message, the review of 2026-12-12.)
    let summary = if code == EXIT_MEMORY {
        String::new()
    } else if reason == "fatal exception" {
        thread_summary_ex(true)
    } else {
        thread_summary()
    };
    crate::log::write(crate::log::Level::Error, format_args!("terminating: {reason}\n{summary}"));
    crate::log::try_flush();
    // The player is told (the game's window out of the way of the message).
    if let Some(w) = host::window::get() {
        unsafe { windows_sys::Win32::UI::WindowsAndMessaging::ShowWindow(w.hwnd as _, windows_sys::Win32::UI::WindowsAndMessaging::SW_MINIMIZE) };
    }
    tell_once(&text);
    unsafe {
        windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), code);
    }
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}

/// A profile-instrumented build (`-Cprofile-generate` with `--cfg
/// dsport_pgo_gen`) writes its counters here: TerminateProcess skips the
/// profile runtime's exit hook.
fn pgo_write() {
    #[cfg(dsport_pgo_gen)]
    unsafe {
        unsafe extern "C" {
            fn __llvm_profile_write_file() -> i32;
        }
        let r = __llvm_profile_write_file();
        info!("profile counters written (status {r})");
        crate::log::flush();
    }
}

/// The session ended in an orderly way (`shutdown`, `fatal_exit`): its marker goes.
fn session_ended() {
    let m = paths().running_marker();
    if std::fs::read_to_string(&m).is_ok_and(|t| t.starts_with(&format!("pid {}\n", std::process::id()))) {
        let _ = std::fs::remove_file(m);
    }
}

/// A check found hung: `why` and every thread's stacks into the log, then the process ended at once with `code`, not through
/// `shutdown` (its teardown would wait for the hung work).
fn hung(why: &str, code: i32) -> ! {
    error!("{why}; {}", stacks_bounded());
    crate::log::flush();
    unsafe {
        windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), code as u32);
    }
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}

static STOPPING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The game is ending (`shutdown`): nothing waits for a frame any more.
pub fn stopping() -> bool {
    STOPPING.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn shutdown(code: i32) -> ! {
    STOPPING.store(true, std::sync::atomic::Ordering::Relaxed);
    // (Whatever of this hangs, in the graphics driver most likely: the game is gone all the same.)
    let _ = std::thread::Builder::new().name("end watchdog".into()).spawn(move || {
        std::thread::sleep(Duration::from_secs(12));
        unsafe { windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), code as u32) };
    });
    // (A PlayStation controller keeps its last vibration after the game ends otherwise.)
    pspad::motors_off();
    display::restore_on_exit();
    session_ended();
    hle::libs::videoout::wait_shots();
    render::upscale::leaving();
    // (What is still being compiled is no sign of a crash.)
    if let Some(g) = render::gpu() {
        g.ended();
    }
    info!("shutdown with status {code}\n{}", thread_summary());
    crate::log::flush();
    pgo_write();
    unsafe {
        windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), code as u32);
    }
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}

fn read_proc_param(m: &loader::LoadedModule) -> (u64, String, i32) {
    let mut stack = 0u64;
    let mut name = "GAME_MainThread".to_string();
    let mut prio = hle::kernel::pthread::PRIO_DEFAULT;
    if let Some(pp) = m.proc_param {
        unsafe {
            let size = *(pp as *const u64);
            let magic = *((pp + 8) as *const u32);
            let sdk = *((pp + 0x10) as *const u64);
            hle::kernel::misc::SDK_VERSION.store(sdk, std::sync::atomic::Ordering::Relaxed);
            info!("proc param at {pp:#x}: size {size:#x} magic {magic:#x} sdk {sdk:#x}");
            let field = |off: u64| if off + 8 <= size { *((pp + off) as *const u64) } else { 0 };
            let name_pp = field(0x20);
            if name_pp != 0 && *(name_pp as *const u64) != 0 {
                name = hle::cstr(*(name_pp as *const u64) as *const u8).to_string();
            }
            let prio_p = field(0x28);
            if prio_p != 0 {
                prio = *(prio_p as *const i32);
            }
            let stack_p = field(0x30);
            if stack_p != 0 {
                stack = *(stack_p as *const u32) as u64;
            }
        }
    }
    (stack, name, prio)
}

/// A player's diagnostic switches: the `DS_NAME=value` lines of `diagnostics.txt` in the settings
/// folder (`Paths::diagnostics_file`; `#` comments and other lines ignored), set in this
/// process's environment before anything reads them. A way to try a switch on a player's PC without a new
/// build (issue #4, 2026-11-24: RTX 50-series cards, which no PC here has). Returns what it set.
fn apply_diagnostics() -> Vec<String> {
    let Some(path) = dsconfig::paths::Paths::current().diagnostics_file() else { return Vec::new() };
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Vec::new(),
        Err(e) => return vec![format!("not read ({e})")],
    };
    // (Notepad writes UTF-8, PowerShell 5.1's `>` UTF-16 with a byte-order mark, Out-File
    // UTF-8 with one: all are taken.)
    let text = if bytes.starts_with(&[0xFF, 0xFE]) {
        String::from_utf16_lossy(&bytes[2..].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<u16>>())
    } else {
        String::from_utf8_lossy(&bytes).into_owned()
    };
    let mut notes = Vec::new();
    let mut set = Vec::new();
    for line in text.lines().map(|l| l.trim_matches(|c: char| c.is_whitespace() || c == '\u{feff}')).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let Some((k, v)) = line.split_once('=') else {
            notes.push(format!("'{line}' left (no =)"));
            continue;
        };
        let (k, v) = (k.trim(), v.trim());
        let name_ok = ["DS_", "GPU_", "AGC_", "RDNA_"].iter().any(|p| k.len() > p.len() && k.starts_with(p)) && k.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
        if !name_ok || v.len() > 1024 || v.contains('\0') {
            notes.push(format!("'{k}' left (not one of the port's names)"));
            continue;
        }
        // (Test switches stay out of the players' file: these make the game fail on purpose, and `DS_SIM_MODULE` loads the module it
        // names; the review of 2026-11-25 evening.)
        if k.starts_with("DS_SIM_") || k == "GPU_BREAK_COMPILE" {
            notes.push(format!("'{k}' left (a test switch)"));
            continue;
        }
        // (What the environment already holds wins: the launcher's settings, a developer's.)
        if std::env::var_os(k).is_some() {
            notes.push(format!("{k} left (already set to {:?})", std::env::var(k).unwrap_or_default()));
            continue;
        }
        // SAFETY: at the start of `main`, before any thread of ours: nothing reads the environment
        // concurrently.
        unsafe { std::env::set_var(k, v) };
        set.push((k.to_string(), v.to_string()));
    }
    let mut out: Vec<String> = set.iter().map(|(k, v)| format!("{k}={v}")).collect();
    out.extend(notes);
    DIAGNOSTICS_SET.set(set.into_iter().map(|(k, _)| k).collect()).ok();
    out
}

/// The names `apply_diagnostics` set: safe mode's own settings replace them (`set_unless_given`).
static DIAGNOSTICS_SET: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();

/// Sets `k` to `v` unless the environment gave it a value of its own: a value from the
/// player's diagnostics.txt does not count (safe mode's settings win over it). SAFETY: only before any thread of ours starts.
pub(crate) unsafe fn set_unless_given(k: &str, v: &str) {
    let from_file = DIAGNOSTICS_SET.get().is_some_and(|s| s.iter().any(|n| n == k));
    if std::env::var_os(k).is_none() || from_file {
        unsafe { std::env::set_var(k, v) };
    }
}

fn main() {
    // Per-monitor DPI awareness for the whole process, before any window, monitor or surface is
    // asked about (a player's report, 2026-11-23: at 175% Windows scaling the picture covered the
    // top-left 2194x1234 of a 3840x2160 fullscreen. Only the window's thread was aware; the
    // swapchain, made on the vblank thread, took the surface's size as Windows scales it for an
    // unaware thread).
    let aware = unsafe { windows_sys::Win32::UI::HiDpi::SetProcessDpiAwarenessContext(windows_sys::Win32::UI::HiDpi::DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) } != 0;
    host::window::PROCESS_DPI_AWARE.store(aware, std::sync::atomic::Ordering::Relaxed);
    // A run without a window (the launcher's check and preparation, the drivers' runs) known from the command line before anything
    // can fail: no message box (`player_error`) and none of Windows' own error popups, which a hidden run would leave waiting for a
    // click (the review of 2026-11-20). The preparation keeps the PC from sleeping while it lasts.
    let named = |l: &[&str]| std::env::args().skip(1).any(|a| l.contains(&a.as_str()));
    if named(&["--headless", "--check", "--translation-fingerprint", "--prepare", "--native-prepare", "--first-settings", "--try-dlss"]) {
        HEADLESS.store(true, std::sync::atomic::Ordering::Relaxed);
        unsafe {
            use windows_sys::Win32::System::Diagnostics::Debug::{SetErrorMode, SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX, SEM_NOOPENFILEERRORBOX};
            SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
        }
    }
    if named(&["--prepare", "--native-prepare"]) {
        unsafe {
            use windows_sys::Win32::System::Power::{SetThreadExecutionState, ES_CONTINUOUS, ES_SYSTEM_REQUIRED};
            SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
        }
    }
    // The player's diagnostic switches, before anything reads one.
    let diagnostics = apply_diagnostics();
    // The guest address range must be reserved before the process grows
    // (the first heap allocation reserved it already, see `heap`).
    // (Before the log exists: the player is told, and the launcher shows the code.)
    if let Err(e) = mem::reserve_guest_range() {
        eprintln!("{e}");
        // (Before the log exists, the reason also goes to a file in the logs folder, which the
        // launcher's Open logs shows: a hidden step's player saw only "status 10", issue #15.)
        let note = early_failure_note(&e);
        player_error(&format!("{}{note}", dsconfig::exit::said(EXIT_EARLY).unwrap_or_default()));
        std::process::exit(EXIT_EARLY as i32);
    }
    let slot = match tls::init_slot() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            let note = early_failure_note(&format!("setting up the threads' slot failed: {e}"));
            player_error(&format!("{}{note}", dsconfig::exit::said(EXIT_START).unwrap_or_default()));
            std::process::exit(EXIT_EARLY as i32);
        }
    };
    let cfg = parse_args();
    // (Before its log and everything else the game needs: the one that waits for it has a log.)
    if cfg.first_settings {
        std::process::exit(first_settings::pick(&cfg.paths) as i32);
    }
    if cfg.try_dlss {
        PATHS.set(cfg.paths.clone()).ok();
        std::process::exit(render::upscale::try_alone() as i32);
    }
    // A folder for prepared shaders and logs that the player chose (the launcher's Move) and that
    // is not there now: said, rather than the default folder taking its place in silence, where
    // the shaders would be compiled again (issue #41). The launcher asks about it itself.
    if let Some((said, why)) = cfg.paths.cache_fault() {
        eprintln!("{said} ({why})");
        player_error(&said);
        std::process::exit(EXIT_EARLY as i32);
    }
    // A test run reads none of the system's devices (before the window and the input's threads).
    let no_devices = input::devices_off_for_tests();
    PATHS.set(cfg.paths.clone()).ok();
    // (The language of what the port says, now: a message at the end may have no memory left to look for it.)
    textbox::speak();
    HEADLESS.store(cfg.headless, std::sync::atomic::Ordering::Relaxed);
    // (The run's own logs folder: a check's log lies apart from the sessions'.)
    prune_runs(cfg.run_dir.parent().unwrap_or(&cfg.paths.logs()), cfg.paths.logs_kept());
    if let Err(e) = std::fs::create_dir_all(&cfg.run_dir).and_then(|_| log::init(&cfg.run_dir.join("dsport.log"))) {
        eprintln!("{}: {e}", cfg.run_dir.display());
        player_error(&format!("The port can't write to its folder. The disk may be full.\n\n{}", cfg.run_dir.display()));
        std::process::exit(1);
    }
    RUN_DIR.set(cfg.run_dir.clone()).ok();
    log::set_thread_name("host");
    if !diagnostics.is_empty() {
        crate::warn!("diagnostics.txt in the settings folder: {}", diagnostics.join(", "));
    }
    // Panics (host threads abort the process) are logged with the thread
    // that panicked: the run log is what post-mortems read.
    // A panic ends the game as a crash does (the player told, the display mode back).
    std::panic::set_hook(Box::new(move |info| {
        crate::error!("panic: {info}\n{}", std::backtrace::Backtrace::force_capture());
        crate::fatal_exit(0xD540, "panic");
    }));
    if cfg.debug || cfg.trace {
        log::LEVEL.store(log::Level::Debug as u8, std::sync::atomic::Ordering::Relaxed);
    }
    log::TRACE_HLE.store(cfg.trace, std::sync::atomic::Ordering::Relaxed);
    hle::LENIENT_IMPORTS.store(cfg.lenient, std::sync::atomic::Ordering::Relaxed);
    info!("Regaliant {} (build {}) | run dir {} | TLS slot {} | host heap: {} ", env!("REGALIANT_VERSION"), build_id(), cfg.run_dir.display(), slot, heap::name());
    info!("start: {}", system_line());
    if no_devices {
        info!("input: a test run (DS_NO_DEVICES, DS_WINDOW_BEHIND): no controller, keyboard or mouse of the system is read or sent anything, the window takes no cursor; the control channel's input reaches the game");
    }
    // No settings yet, a first start without the launcher: those that suit this PC, before the renderer reads them and in a process of their own (why: `first_settings`). (Without a game the launcher opens, and
    // picks them itself.)
    if !cfg.headless && !cfg.safe_mode && cfg.game_problem.is_none() && !cfg.paths.settings_file().exists() {
        first_settings::ask(&cfg.paths);
    }
    // The renderer's device and address space, before the game's first mapping of GPU memory. (The launcher's check and preparation open
    // a device of their own, `render::ahead`.)
    if !cfg.prepare && !cfg.check {
        render::init();
    }
    // (`DS_SAMPLE_THREADS`: a flat profile of named native threads, diagnosis.)
    sample::start();
    // (Windows of the guest range other memory of the process held at its reservation, issue #15.)
    mem::note_host_holes();
    mem::note_address_space();
    mem::start_commit_census();
    reserve_heap_room();
    info!("files: {:?} layout, settings and saves in {}, logs and caches in {}", cfg.paths.layout, cfg.paths.user.display(), cfg.paths.cache.display());
    if let Some(p) = &cfg.game_problem {
        error!("game files: {}", p.replace('\n', " "));
        // No game folder chosen yet: a new player who opened the game rather than its launcher.
        // The launcher opens, where choosing the folder is the first step, instead of an error
        // to click away (2026-11-19).
        if cfg.game_unset && !cfg.headless && cfg.paths.layout != dsconfig::paths::Layout::Dev {
            let launcher = cfg.paths.exe_dir.join(dsconfig::paths::LAUNCHER_EXE);
            if launcher.is_file() && std::process::Command::new(&launcher).current_dir(&cfg.paths.exe_dir).spawn().is_ok() {
                info!("game files: no game folder chosen; the launcher opens");
                log::flush();
                std::process::exit(EXIT_GAME_FILES as i32);
            }
        }
        player_error(p);
        log::flush();
        std::process::exit(EXIT_GAME_FILES as i32);
    }
    cpucheck::check();
    single_instance(&cfg);
    // A session in progress (the launcher's: one left behind did not end normally), written once
    // this start holds the data folder (written before the check, a second start replaced the
    // running game's marker and then deleted it: the release review of 2026-11-20 night). Runs
    // of no game write none (the launcher's check left its marker behind, then read as a session
    // that did not end normally, or replaced a running game's).
    if !cfg.check && !cfg.prepare {
        render::ahead::old_stores(&cfg.paths, !cfg.paths.running_marker().exists());
        let _ = std::fs::write(cfg.paths.running_marker(), format!("pid {}\nlog {}\n", std::process::id(), cfg.run_dir.display()));
    }
    // (`DS_ZAR_THREADS=<n>`: threads that decompress one large read of a `.zar` game.)
    if let Some(n) = std::env::var("DS_ZAR_THREADS").ok().and_then(|v| v.parse().ok()) {
        dsconfig::zar::set_threads(n);
    }
    game::set(cfg.source.clone());
    exception::install();
    heapsites::start();
    compile_watch();
    // The launcher's check and preparation: no window, settings or saves.
    if cfg.check {
        // (Seconds at most: one not done by then is a driver call that does not return. The launcher waits a little longer.)
        let _ = std::thread::Builder::new().name("check-watch".into()).spawn(|| {
            std::thread::sleep(Duration::from_secs(100));
            hung("check: not done in 100 s", EXIT_HUNG);
        });
        // (This program's version first: the launcher compares it with its own. A new version's files unpacked over a game still
        // running would leave the old game beside the new launcher.)
        println!("version = {}", std::env::var("DS_SIM_VERSION").unwrap_or_else(|_| env!("REGALIANT_VERSION").to_string()));
        let code = match render::ahead::check() {
            Ok(lines) => {
                lines.iter().for_each(|l| println!("{l}"));
                info!("check: {}", lines.join(", "));
                0
            }
            Err(e) => {
                error!("check: {e}");
                2
            }
        };
        log::flush();
        std::process::exit(code);
    }
    if cfg.prepare {
        let code = render::ahead::prepare(&cfg.code_dir, &cfg.progress.clone().unwrap_or_else(|| cfg.paths.shader_progress()));
        log::flush();
        // (A release build's training: the preparation's counters too, before a teardown the watch below may end.)
        pgo_write();
        // (Its work is done: a teardown that stalls in the driver ends the process 60 s later.)
        let _ = std::thread::Builder::new().name("exit-watch".into()).spawn(move || {
            std::thread::sleep(Duration::from_secs(60));
            unsafe { windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), code as u32) };
        });
        std::process::exit(code);
    }
    if !cfg.headless && render::ahead::over_to_the_launcher() {
        info!("the game isn't prepared for this graphics card yet: the launcher asks whether to do that first");
        let _ = std::fs::remove_file(cfg.paths.running_marker());
        log::flush();
        unsafe { windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), dsconfig::exit::FINE) };
    }
    render::ahead::start(cfg.code_dir.clone());
    guestprof::start();
    hostload::start();
    if std::env::var_os("DS_TEST_FAULT").is_some() {
        info!("DS_TEST_FAULT: writing to an invalid address from host code");
        unsafe { std::ptr::write_volatile(0x32c3be8 as *mut u64, 1) };
    }
    thread::apply_power_optout(host::tune::power_optout() != 0);
    host::cpus::begin();
    hle::kernel::time::init();
    // (Its samples are timed by the process clock.)
    guestprof::start_trace();
    if !cfg.headless && let Err(e) = host::window::open("Regaliant - Demon's Souls") {
        warn!("no window: {e}");
    }
    // (The game's programs, where many are still to be made: before the game, not during it.)
    render::ahead::before_the_game();

    // Guest file system. The supplied game tree is mounted read-only; all
    // writable state lives in the port's own folders (`dsconfig::paths`).
    let rt = cfg.paths.runtime();
    for d in ["temp0", "download0", "data", "devlog"] {
        hle::kernel::fs::ensure_dir(&rt.join(d));
    }
    match game::source() {
        dsconfig::zar::Source::Zar { .. } => info!("application root: the archive {} (read-only, read in place), code in its folder '{}'", game::source().display(), cfg.code_dir),
        s => info!("application root {} (read-only), its program in '{}'", s.display(), cfg.code_dir),
    }
    hle::kernel::fs::mount_game("/app0", game::source());
    hle::kernel::fs::mount_game("/hostapp", game::source());
    hle::kernel::fs::mount("/temp0", vec![rt.join("temp0")], true);
    hle::kernel::fs::mount("/temp", vec![rt.join("temp0")], true);
    hle::kernel::fs::mount("/download0", vec![rt.join("download0")], true);
    hle::kernel::fs::mount("/data", vec![rt.join("data")], true);
    // The title writes its own log files to /devlog/app when it can (useful diagnostics).
    hle::kernel::fs::ensure_dir(&rt.join("devlog").join("logs"));
    hle::kernel::fs::mount("/devlog/app", vec![rt.join("devlog")], true);
    // Keyboard and mouse layout (written with the defaults when missing).
    input::init(&cfg.paths.controls_file());
    // `DS_ACHIEVEMENTS_FILE`: another file (test runs: theirs, apart from a player's).
    let achievements_file = std::env::var_os("DS_ACHIEVEMENTS_FILE").map(PathBuf::from).unwrap_or_else(|| cfg.paths.achievements_file());
    achievements::init(game::source(), achievements_file, "en-GB");
    // Monitors and the PC tab's display choices (before its menu lists are made).
    // Safe mode: the display choices and PC settings at their defaults for this session (a
    // scratch file for the display's, the player's files left as they are).
    if cfg.safe_mode {
        info!("safe mode (the launcher's, for this start): default settings, a window, no upscaler, HDR off");
        let scratch = cfg.paths.cache.join("safe-mode-display.txt");
        let _ = std::fs::remove_file(&scratch);
        display::init(scratch);
    } else {
        display::init(cfg.paths.display_file());
    }
    if !cfg.headless {
        display::apply_test_mode();
    }
    pcsettings::init(cfg.paths.settings_file(), cfg.safe_mode);
    // The saves: the PC tab's Save Folder (the port's own by default), a PS5 import asked for.
    hle::libs::savedata::init(pcsettings::saves::start(&cfg.paths, &hle::libs::savedata::title_id()));

    // Modules: the decrypted executable and the title's own libraries.
    let t0 = Instant::now();
    // (From the folder as before, or read out of the game's archive.)
    let load_module = |full: &str, is_main: bool| -> Result<Arc<loader::LoadedModule>, String> {
        match game::source() {
            src if !src.is_archive() => loader::load(&src.host(full), is_main),
            src => {
                let bytes = src.read(full).map_err(|e| format!("{full} in {}: {e}", src.display()))?;
                loader::load_bytes(bytes, &src.path().join(full.replace('/', "\\")), is_main)
            }
        }
    };
    let eboot = load_module(&game::join(&cfg.code_dir, "eboot.bin"), true).unwrap_or_else(|e| {
        error!("loading eboot failed: {e}");
        fatal_exit(EXIT_START, "load failure");
    });
    let mut libs: Vec<Arc<loader::LoadedModule>> = Vec::new();
    if cfg.modules.len() != dsconfig::game::MODULES.len() {
        error!("the title's libraries weren't found in {}", game::source().display());
        fatal_exit(EXIT_START, "missing title module");
    }
    for name in &cfg.modules {
        match load_module(name, false) {
            Ok(m) => libs.push(m),
            Err(e) => {
                error!("loading {name} failed: {e}");
                fatal_exit(EXIT_START, "load failure");
            }
        }
    }
    let _ = hle::registry();
    let modules: Vec<Arc<loader::LoadedModule>> = loader::MODULES.read().clone();
    for m in &modules {
        match loader::relocate(m) {
            Ok(s) => info!("{}: linked (lle {}, hle {}, unresolved {}, weak-null {})", m.name, s.lle, s.hle, s.unresolved, s.weak_null),
            Err(e) => {
                error!("relocating {} failed: {e}", m.name);
                fatal_exit(EXIT_START, "link failure");
            }
        }
    }
    for m in &modules {
        match loader::finalize(m) {
            Ok(s) => loader::report_patch(m, &s),
            Err(e) => {
                error!("finalizing {} failed: {e}", m.name);
                fatal_exit(EXIT_START, "patch failure");
            }
        }
    }
    let unresolved = hle::UNRESOLVED.read().len();
    {
        // Planning aid: every unresolved function import, by library.
        let mut lines: Vec<String> = hle::UNRESOLVED.read().iter().map(|u| format!("{}\t{}\t{}", u.lib, u.nid, hle::describe_nid(&u.nid))).collect();
        lines.sort();
        let _ = std::fs::write(cfg.run_dir.join("unresolved.txt"), lines.join("\n") + "\n");
    }
    info!("load+link+patch took {:.1} ms; {} distinct unresolved function imports", t0.elapsed().as_secs_f64() * 1000.0, unresolved);

    // Guest main thread.
    let (stack, name, prio) = read_proc_param(&eboot);
    let stack = stack.max(8 << 20);
    let main_t = thread::new_thread(&name, eboot.entry, 0, stack, prio);
    let eboot2 = eboot.clone();
    thread::spawn_host(
        &name,
        stack as usize + (1 << 20),
        Box::new(move || {
            thread::enter(main_t);
            for m in &libs {
                if let Some(init) = m.init {
                    info!("starting module {} at {}", m.name, loader::describe_addr(init));
                    let r = thread::run_entry(main_t, init, 0, 0);
                    info!("module {} start returned {:#x}", m.name, r);
                }
            }
            let params = mem::arena_alloc(40, 8);
            unsafe {
                *(params as *mut u32) = 1;
                *((params + 8) as *mut u64) = mem::arena_cstr("eboot.bin");
            }
            if let Ok(list) = std::env::var("DS_BREAK") {
                for off in list.split(',').filter_map(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()) {
                    match exception::install_breakpoint(eboot2.base + off) {
                        Ok(()) => info!("breakpoint at {}", loader::describe_addr(eboot2.base + off)),
                        Err(e) => warn!("breakpoint {off:#x}: {e}"),
                    }
                }
            }
            info!("entering {} at {}", eboot2.name, loader::describe_addr(eboot2.entry));
            let r = thread::run_entry(main_t, eboot2.entry, params, hle::kernel::misc::rtld_exit_fn());
            info!("eboot entry returned {r:#x}");
            shutdown(r as i32);
        }),
    )
    .expect("spawn main thread");

    let start = Instant::now();
    let mut control = cfg.control.clone().map(|p| (p, 0u64));
    let mut ticks = 0u64;
    // Boot watch (`DS_BOOT_WATCH=<s>`, default 15, 0 off): a boot that has
    // flipped no frame by then dumps the guest thread stacks once (some
    // boots stalled ~40 s early in the title's start-up, FINDINGS.md
    // 2026-10-18 night; a normal boot flips within ~5 s).
    let mut boot_watch = std::env::var("DS_BOOT_WATCH").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(15);
    // Stall watch (`DS_STALL_WATCH=<ms>`, default 10000, 0 off): once frames flip, a gap of that
    // long without a flip logs every thread's stack and wait record while it lasts (at most
    // `DS_STALL_WATCH_MAX` times a run, default 4; once a gap). On by default since 2026-12-15:
    // an RTX 5080 player's picture froze with the title's threads spinning and nothing in the
    // log, and the watch, off and tied to the old renderer's device, said nothing.
    let stall_watch = std::env::var("DS_STALL_WATCH").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(10_000);
    let mut stall_left = std::env::var("DS_STALL_WATCH_MAX").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(4);
    let mut stall_at = (0u64, Instant::now(), false);
    // (Time in which this loop did not run, the PC asleep or the process held: not counted
    // against the time limit; an overnight sleep had ended a preparation's step at its limit.)
    let (mut slept, mut last_tick) = (Duration::ZERO, Instant::now());
    loop {
        std::thread::sleep(Duration::from_millis(250));
        ticks += 1;
        let gap = last_tick.elapsed();
        last_tick = Instant::now();
        if gap > Duration::from_secs(10) {
            slept += gap;
            // (No flip while the PC slept: not a stall.)
            stall_at.1 = Instant::now();
            info!("the process did not run for {:.0} s (the PC asleep or the process held): time limits extended", gap.as_secs_f64());
        }
        if stall_watch > 0 && stall_left > 0 {
            let f = host::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
            if f != stall_at.0 || background::held() {
                stall_at = (f, Instant::now(), false);
            } else if f > 30 && !stall_at.2 && stall_at.1.elapsed() >= Duration::from_millis(stall_watch) {
                stall_at.2 = true;
                stall_left -= 1;
                // (On a thread of its own: sampling a thread suspends it, and in a driver hang it
                // may not come back; this loop handles the window's close and the time limit.)
                let ms = stall_at.1.elapsed().as_millis();
                let _ = std::thread::Builder::new().name("stall-watch".into()).spawn(move || {
                    warn!("stall watch: no flip for {ms} ms after flip {f} (DS_STALL_WATCH); our threads:\n{}the title's threads and the queues:\n{}", host_thread_stacks(), thread_summary_ex(true));
                });
            }
        }
        if boot_watch > 0 && start.elapsed() >= Duration::from_secs(boot_watch) {
            if host::FRAMES.load(std::sync::atomic::Ordering::Relaxed) == 0 {
                warn!("boot watch: no frame flipped {boot_watch} s after start (DS_BOOT_WATCH); guest thread stacks:\n{}", thread_summary_ex(true));
            }
            boot_watch = 0;
        }
        if ticks % 8 == 0 && exception::break_stats_enabled() {
            exception::dump_break_stats();
        }
        if ticks % 4 == 0 {
            titlemem::tick(start.elapsed().as_secs());
            // (Views of the game's memory the card was still reading when they went out of use.)
            sections::retry_deferred(render::memory::imported);
        }
        crate::log::try_flush();
        if let Some((path, offset)) = control.as_mut() {
            control::poll(path, offset);
        }
        if host::window::CLOSED.load(std::sync::atomic::Ordering::SeqCst) {
            info!("window closed by user");
            quit::wait_for_saves();
            shutdown(0);
        }
        if quit::REQUESTED.load(std::sync::atomic::Ordering::SeqCst) {
            info!("quit: the session ends (the player's Exit Game)");
            quit::wait_for_saves();
            shutdown(0);
        }
        if let Some(s) = cfg.seconds {
            if start.elapsed().saturating_sub(slept) >= Duration::from_secs(s) {
                info!("time limit of {s}s reached; {}", stacks_bounded());
                shutdown(0);
            }
        }
    }
}

#[cfg(test)]
mod end_tests {
    use super::*;

    #[test]
    fn heap_refused_tries_again() {
        // (A request that goes through on its third try is answered; a huge one fails at once.)
        let tries = std::sync::atomic::AtomicU32::new(0);
        let mut x = 0u8;
        let px = &mut x as *mut u8;
        let p = heap_refused(4096, || if tries.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 2 { px } else { std::ptr::null_mut() });
        assert_eq!(p, px);
        assert_eq!(tries.load(std::sync::atomic::Ordering::Relaxed), 3);
        assert!(heap_refused(HUGE_ALLOC + 1, || px).is_null());
    }

    #[test]
    fn crash_message_names_missing_game_files() {
        assert!(fatal_text(0xD501).contains("The game crashed."));
        hle::kernel::fs::note_missing_game_file("/savedata0/not-a-game-file");
        assert_eq!(hle::kernel::fs::missing_game_files().0, 0);
        hle::kernel::fs::note_missing_game_file("/app0/levels/a.cmsh");
        hle::kernel::fs::note_missing_game_file("/app0/levels/b.cmsh");
        // (A missing file opened again counts once.)
        hle::kernel::fs::note_missing_game_file("/app0/levels/a.cmsh");
        assert_eq!(hle::kernel::fs::missing_game_files().0, 2);
        let t = fatal_text(0xD501);
        assert!(t.contains("files are incomplete or damaged.\n\napp0/levels/a.cmsh is missing."), "{t}");
        // (The other ends keep their own messages.)
        assert!(fatal_text(EXIT_MEMORY).contains("ran out of memory"));
        // The numbers are the launcher's too.
        use dsconfig::exit::*;
        assert_eq!([EXIT_GAME_FILES, EXIT_CPU, EXIT_DEVICE_LOST, EXIT_START, EXIT_RUNNING, EXIT_EARLY, EXIT_MEMORY, EXIT_NO_GPU], [FILES, PROCESSOR, CARD, START, RUNNING, EARLY, MEMORY, NO_CARD]);
    }
}

