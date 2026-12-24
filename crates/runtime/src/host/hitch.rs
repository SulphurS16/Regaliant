//! Long frames: each frame shown far later than the ones before it goes into the log with the long pieces of work that ran meanwhile
//! (pipelines being compiled, files read, textures brought to the card, the window's waits), so that the log says why. The windows' lines
//! (`frametimes`, the scripts' `dsport-frames:` marks) count them and what they cost by cause. The game is judged by its longest frames,
//! not its average.

use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// The driver compiling a pipeline.
    Pipeline = 0,
    /// A program's translation.
    Translate,
    /// Textures' pixels on their way to the card.
    Upload,
    /// A thread of the game's waiting for the card.
    GpuWait,
    /// Files read and written for the game's threads.
    File,
    /// The game's memory: mappings, clearing.
    Memory,
    /// The window: no room in it for the next frame.
    Present,
}

const KINDS: usize = 7;
const NAMES: [&str; KINDS + 1] = ["pipeline", "translation", "upload", "GPU wait", "file", "memory", "present", "unexplained"];

/// Work shorter than `MIN_US` is not kept as an event: its time is added up by kind for the
/// frame it fell in (`ACC`, taken at each presented flip into a hitch's causes) and for the
/// window (`WIN_US`, `WIN_N`: all work noted).
static ACC: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static WIN_US: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static WIN_N: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

/// Short work of `kind` (`us`), added up (`ACC`).
fn accrue(kind: Kind, us: u64) {
    let k = kind as usize;
    ACC[k].fetch_add(us, Ordering::Relaxed);
    WIN_US[k].fetch_add(us, Ordering::Relaxed);
    WIN_N[k].fetch_add(1, Ordering::Relaxed);
}

/// Work shorter than this is not kept (us).
const MIN_US: u64 = 2_000;
/// Recent work kept for the next reports.
const KEEP: usize = 1024;
struct Event {
    start: u64,
    end: u64,
    kind: Kind,
    thread: String,
    what: String,
}

struct State {
    events: VecDeque<Event>,
    /// The last frames' times (us), for the median.
    recent: VecDeque<u32>,
    last_flip: u64,
    /// The window's long frames, what they took over the median (us), and that by the cause that ran most of it.
    hitches: u64,
    excess: u64,
    by_kind: [u64; KINDS + 1],
    worst: Vec<(u64, u64)>,
}

static STATE: Mutex<State> = Mutex::new(State { events: VecDeque::new(), recent: VecDeque::new(), last_flip: 0, hitches: 0, excess: 0, by_kind: [0; KINDS + 1], worst: Vec::new() });

/// The clock the presented flips are timed with (us since start).
pub fn now_us() -> u64 {
    crate::hle::kernel::time::process_time_us()
}

/// Notes work of `kind` from `start` to `end` (us, `now_us`) on this thread
/// for the hitch reports (kept if at least 2 ms long; `what` is called only
/// then).
pub fn note(kind: Kind, start: u64, end: u64, what: impl FnOnce() -> String) {
    let us = end.saturating_sub(start);
    if us < MIN_US {
        accrue(kind, us);
        return;
    }
    WIN_US[kind as usize].fetch_add(us, Ordering::Relaxed);
    WIN_N[kind as usize].fetch_add(1, Ordering::Relaxed);
    let e = Event { start, end, kind, thread: crate::log::thread_name(), what: what() };
    let mut s = STATE.lock();
    if s.events.len() >= KEEP {
        s.events.pop_front();
    }
    s.events.push_back(e);
}

/// How many of a hitch's longest events its line names (`DS_HITCH_TOP=<n>`, diagnosis; 4).
fn shown_top() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_HITCH_TOP").ok().and_then(|v| v.parse().ok()).unwrap_or(4).clamp(1, 200))
}

/// `note` for work that started at `t0` and ends now.
pub fn note_since(kind: Kind, t0: std::time::Instant, what: impl FnOnce() -> String) {
    let end = now_us();
    note(kind, end.saturating_sub(t0.elapsed().as_micros() as u64), end, what);
}

/// A presented flip (`pacing::note_flip`): flip `n` shown at `us`. A frame
/// half again as long as the median of the last 60 and at least a vblank
/// over it is a hitch: logged with the work that overlapped it (from a
/// median before its start, as work just before a frame delays it too).
pub fn flip(n: u64, us: u64) {
    // (The frame's short work by kind, `accrue`.)
    let acc: [u64; KINDS] = std::array::from_fn(|k| ACC[k].swap(0, Ordering::Relaxed));
    let mut s = STATE.lock();
    let prev = s.last_flip;
    s.last_flip = us;
    if prev == 0 || us <= prev {
        return;
    }
    let d = us - prev;
    let median = {
        let mut v: Vec<u32> = s.recent.iter().copied().collect();
        v.sort_unstable();
        v.get(v.len() / 2).copied().unwrap_or(0) as u64
    };
    if s.recent.len() >= 60 {
        s.recent.pop_front();
    }
    s.recent.push_back(d.min(u32::MAX as u64) as u32);
    let hitch = !(s.recent.len() < 9 || d * 2 < median * 3 || d < median + 16_667);
    if !hitch {
        return;
    }
    let lo = prev.saturating_sub(median);
    // Per kind the time any of its work ran (concurrent work on several
    // threads counted once), clipped to the frame and the median before it.
    let mut spans: [Vec<(u64, u64)>; KINDS] = Default::default();
    let mut over: Vec<(u64, &Event)> = Vec::new();
    for e in s.events.iter().filter(|e| e.end > lo && e.start < us) {
        let (a, b) = (e.start.max(lo), e.end.min(us));
        spans[e.kind as usize].push((a, b));
        over.push((b - a, e));
    }
    let mut sum = acc;
    for (k, v) in spans.iter_mut().enumerate() {
        v.sort_unstable();
        let mut end = 0u64;
        for &(a, b) in v.iter() {
            let a = a.max(end);
            if b > a {
                sum[k] += b - a;
                end = b;
            }
        }
    }
    over.sort_by(|a, b| b.0.cmp(&a.0));
    let excess = d - median;
    let top = (0..KINDS).max_by_key(|&k| sum[k]).filter(|&k| sum[k] * 4 >= excess).unwrap_or(KINDS);
    let kinds: Vec<String> = (0..KINDS).filter(|&k| sum[k] > 0).map(|k| format!("{} {:.0} ms", NAMES[k], sum[k] as f64 / 1e3)).collect();
    // (The longest, and the longest that wasn't the renderer's own work ahead of need.)
    let background = |e: &Event| e.thread.starts_with("render-ahead");
    let n_shown = shown_top();
    let mut shown: Vec<&(u64, &Event)> = over.iter().take(n_shown).collect();
    if shown.iter().all(|x| background(x.1)) {
        shown.extend(over.iter().skip(n_shown).find(|x| !background(x.1)));
    }
    let longest: Vec<String> = shown.iter().map(|(o, e)| format!("{} {:.0} ms on {} ({})", NAMES[e.kind as usize], *o as f64 / 1e3, e.thread, e.what)).collect();
    crate::info!(
        "hitch: flip {n} took {:.0} ms (median {:.0}): {}; {}",
        d as f64 / 1e3,
        median as f64 / 1e3,
        if kinds.is_empty() { "no long work noted meanwhile".to_string() } else { kinds.join(", ") },
        if longest.is_empty() { String::new() } else { format!("longest: {}", longest.join("; ")) }
    );
    // The title's main thread meanwhile (`DS_HITCH_TRACE=1`).
    if let Some(t) = crate::guestprof::explain(prev, us) {
        crate::info!("hitch title: flip {n}: {t}");
    }
    if let Some(t) = crate::guestprof::explain_busy(prev, us) {
        crate::info!("hitch workers: flip {n}: {t}");
    }
    s.hitches += 1;
    s.excess += excess;
    s.by_kind[top] += excess;
    s.worst.push((d, n));
}

/// The window's hitches (one line), and a new window.
pub fn window_report_and_reset() -> String {
    let mut s = STATE.lock();
    let line = if s.hitches == 0 {
        "no hitches".to_string()
    } else {
        let by: Vec<String> = (0..=KINDS).filter(|&k| s.by_kind[k] > 0).map(|k| format!("{} {:.0}", NAMES[k], s.by_kind[k] as f64 / 1e3)).collect();
        s.worst.sort_by(|a, b| b.0.cmp(&a.0));
        let w: Vec<String> = s.worst.iter().take(3).map(|&(d, f)| format!("{:.0} ms (flip {f})", d as f64 / 1e3)).collect();
        format!("{} hitches, {:.0} ms over the median (by cause, ms: {}); longest {}", s.hitches, s.excess as f64 / 1e3, by.join(", "), w.join(", "))
    };
    // (All the work noted in the window by kind, hitch or not: ms and pieces.)
    let noted: Vec<String> = (0..KINDS)
        .filter_map(|k| {
            let (t, c) = (WIN_US[k].swap(0, Ordering::Relaxed), WIN_N[k].swap(0, Ordering::Relaxed));
            (c > 0).then(|| format!("{} {:.0} ({c})", NAMES[k], t as f64 / 1e3))
        })
        .collect();
    let line = format!("{line}; work noted (ms, pieces): {}", if noted.is_empty() { "none".to_string() } else { noted.join(", ") });
    s.hitches = 0;
    s.excess = 0;
    s.by_kind = [0; KINDS + 1];
    s.worst.clear();
    line
}
