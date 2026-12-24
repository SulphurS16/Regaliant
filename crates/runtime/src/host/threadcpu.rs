//! What the threads cost, by their cycle counters (`QueryThreadCycleTime`: exact, where Windows' thread times go by clock ticks of 15.6 ms,
//! and without the time other programs take): what a frame costs compares from one window to the next whatever else the PC does.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::time::Instant;

/// Thread handles by the system's thread id, kept open (the threads live as long as the process).
static HANDLES: Mutex<Option<HashMap<u32, usize>>> = Mutex::new(None);

fn thread_cycles(tid: u32) -> Option<u64> {
    use windows_sys::Win32::System::Threading::{OpenThread, THREAD_QUERY_LIMITED_INFORMATION};
    use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;
    let mut g = HANDLES.lock();
    let m = g.get_or_insert_with(HashMap::new);
    let h = match m.get(&tid) {
        Some(&h) => h,
        None => {
            let h = unsafe { OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, tid) };
            if h.is_null() {
                return None;
            }
            m.insert(tid, h as usize);
            h as usize
        }
    };
    let mut c = 0u64;
    (unsafe { QueryThreadCycleTime(h as _, &mut c) } != 0).then_some(c)
}

/// The game's live threads: the system's ids and their names.
fn game_threads() -> Vec<(u32, String)> {
    crate::thread::THREADS
        .lock()
        .iter()
        .filter(|t| t.exited.try_lock().is_some_and(|e| e.is_none()))
        .map(|t| (t.host_tid.load(Ordering::Relaxed) as u32, t.name()))
        .filter(|x| x.0 != 0)
        .collect()
}

/// Cycles so far of every thread the port knows, by its id: the game's and its own (the performance overlay's busiest thread, `perfhud`).
pub fn known_thread_cycles() -> Vec<(u32, u64)> {
    let mut tids: Vec<u32> = game_threads().into_iter().map(|x| x.0).collect();
    tids.extend(crate::thread::own_threads().into_iter().map(|x| x.0));
    tids.sort_unstable();
    tids.dedup();
    tids.into_iter().filter_map(|t| thread_cycles(t).map(|c| (t, c))).collect()
}

/// This thread's cycles so far.
pub fn own_cycles() -> u64 {
    use windows_sys::Win32::System::Threading::GetCurrentThread;
    use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;
    let mut c = 0u64;
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c) };
    c
}

/// `DS_IDLE_CENSUS=1`: the job workers' cycles without work are counted (`jobidle`).
pub fn idle_census() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_IDLE_CENSUS").ok().as_deref() == Some("1"))
}

/// Cycles of the time-stamp counter in a second (measured once, over 20 ms).
pub fn tsc_hz() -> f64 {
    static HZ: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *HZ.get_or_init(|| {
        let (c0, t0) = (unsafe { core::arch::x86_64::_rdtsc() }, Instant::now());
        std::thread::sleep(std::time::Duration::from_millis(20));
        let c1 = unsafe { core::arch::x86_64::_rdtsc() };
        (c1.wrapping_sub(c0)) as f64 / t0.elapsed().as_secs_f64()
    })
}

/// Milliseconds of `cycles`.
pub fn ms(cycles: u64) -> f64 {
    cycles as f64 * 1000.0 / tsc_hz()
}

/// Every thread of the process, those that ended too.
fn process_cycles() -> u64 {
    use windows_sys::Win32::System::{Threading::GetCurrentProcess, WindowsProgramming::QueryProcessCycleTime};
    let mut c = 0u64;
    unsafe { QueryProcessCycleTime(GetCurrentProcess(), &mut c) };
    c
}

/// At the window's start: the game's threads (their names, their cycles), the whole process.
type Start = (HashMap<u32, (String, u64)>, u64);
static WINDOW: Mutex<Option<Start>> = Mutex::new(None);

/// What a frame of the window cost the processor (a clause of the frames' line): the game's job workers, its main thread, its other threads,
/// and all that isn't the game's (the port, its renderer, the driver). A new window begins.
pub fn window_clause(flips: u64) -> String {
    let now: Start = (game_threads().into_iter().filter_map(|(tid, name)| thread_cycles(tid).map(|c| (tid, (name, c)))).collect(), process_cycles());
    let Some((t0, p0)) = WINDOW.lock().replace(now.clone()) else { return String::new() };
    let flips = flips.max(1) as f64;
    let (mut job, mut main, mut other) = (0.0, 0.0, 0.0);
    for (tid, (name, c)) in &now.0 {
        let d = ms(c.saturating_sub(t0.get(tid).map_or(*c, |x| x.1))) / flips;
        match name.as_str() {
            n if n.starts_with("BPE JobWorkerThread") => job += d,
            "GAME_MainThread" => main += d,
            _ => other += d,
        }
    }
    let ours = (ms(now.1.saturating_sub(p0)) / flips - job - main - other).max(0.0);
    format!("; the processor's ms a frame: the game's job workers {job:.1}, its main thread {main:.1}, its others {other:.1}, ours {ours:.1}")
}
