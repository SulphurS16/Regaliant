//! libSceVideoOut (PS5 API): display buffer sets, flip queue, vblank pacing,
//! output status and color settings.
//!
//! A vblank thread executes queued flips: at each of the display's own vblanks where a
//! window is on a fixed-refresh screen (the frame limit a whole number of them), as soon as
//! the limit allows everywhere else (`vblank_thread`, PACING.md).
//! Until the GPU renders into display buffers, presentation shows black: the
//! guest display memory is not produced by the title's GPU work yet, so
//! nothing else would be truthful. Color settings are recorded, not applied.
//!
//! Structures (PS5 layouts; see docs/PROVENANCE.md): BufferAttribute2 (0x50),
//! FlipStatus, VblankStatus, OutputStatus {u32 resolution, u32 dynamicRange,
//! u64 refreshRate, u64 flags, u64 reserved[3]}, ColorSettings {f32 gamma, ...}.

use crate::hle::Registry;
use crate::{reg, sysv};
use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

const ERR_INVALID_VALUE: i32 = 0x8029_0001u32 as i32;
const ERR_INVALID_ADDRESS: i32 = 0x8029_0002u32 as i32;
const ERR_INVALID_INDEX: i32 = 0x8029_0004u32 as i32;
const ERR_RESOURCE_BUSY: i32 = 0x8029_0009u32 as i32;
const ERR_INVALID_HANDLE: i32 = 0x8029_000Bu32 as i32;
pub const ERR_FLIP_QUEUE_FULL: i32 = 0x8029_0012u32 as i32;

/// Output reported to the title: 1080p SDR at 59.94 Hz (resolution 1 = 1080p,
/// 2 = 2160p; dynamic range 1 = SDR). A lower output keeps GPU emulation cost
/// down during bring-up; it is a choice of this port, not a console default.
const OUTPUT_RESOLUTION: u32 = 1;
/// The vblank rate while the frame rate is uncapped (`tune uncapped`, the PC tab's Frame Rate
/// Limit): well above what the title renders at, so a frame is shown as soon as it is done.
pub const UNCAPPED_HZ: f64 = 240.0;
/// Dynamic range values of the output status: SDR, and HDR (HDR10).
const RANGE_SDR: u32 = 1;
const RANGE_HDR: u32 = 2;

/// The dynamic range reported to the title: HDR while the window's monitor is in Windows' HDR
/// mode (checked at most every 2 s), else SDR; `DS_HDR_STATUS=<n>` reports `n` (tests).
pub fn dynamic_range() -> u32 {
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
    static FORCED: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    if let Some(v) = *FORCED.get_or_init(|| std::env::var("DS_HDR_STATUS").ok().and_then(|v| v.trim().parse().ok())) {
        return if crate::pcsettings::hdr_allowed() { v } else { RANGE_SDR };
    }
    static LAST: AtomicU32 = AtomicU32::new(RANGE_SDR);
    static CHECKED_MS: AtomicU64 = AtomicU64::new(0);
    let now = crate::log::elapsed_ms() as u64;
    let at = CHECKED_MS.load(Ordering::Relaxed);
    if at == 0 || now.saturating_sub(at) >= 2000 {
        CHECKED_MS.store(now.max(1), Ordering::Relaxed);
        let monitor = crate::host::window::current_monitor();
        let hdr_screen = crate::pcsettings::hdr_allowed() && monitor.as_ref().and_then(|(_, dev)| crate::display::hdr_now(dev)).is_some();
        // (The renderer's window shows HDR10 only where its surface offers it: told HDR without, the game would draw values the window
        // shows as an ordinary picture's, a wrong one on an HDR desktop (issues #1, #4 and #6). SDR there.)
        let native_sdr = hdr_screen && !crate::render::present::hdr10_offered();
        if native_sdr {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::info!("videoout: the screen is in HDR, the output reported as SDR (the window offers no HDR10 format)"));
        }
        let hdr = hdr_screen && !native_sdr;
        let v = if hdr { RANGE_HDR } else { RANGE_SDR };
        // The monitor's signal as Windows drives it, logged when it changes (a washed-out
        // picture can be a YCbCr or limited signal the driver chose for a mode).
        if let Some((_, dev)) = monitor {
            static SIGNAL: parking_lot::Mutex<Option<(String, &'static str, u32)>> = parking_lot::Mutex::new(None);
            if let Some((enc, bits)) = dsconfig::display::signal(&dev) {
                let mut g = SIGNAL.lock();
                if g.as_ref() != Some(&(dev.clone(), enc, bits)) {
                    crate::info!("display: {dev} receives {enc} at {bits} bits per channel");
                    *g = Some((dev, enc, bits));
                }
            }
        }
        if LAST.swap(v, Ordering::Relaxed) != v || at == 0 {
            crate::info!("videoout: output reported as {}", if hdr { "HDR" } else { "SDR" });
        }
        return v;
    }
    LAST.load(Ordering::Relaxed)
}
const REFRESH_59_94HZ: u64 = 3;

#[derive(Clone, Copy, Debug, Default)]
pub struct BufferAttr {
    pub pixel_format: u64,
    pub tiling: u32,
    pub aspect: u32,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub option: u64,
    pub dcc_control: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct DisplayBuffer {
    pub addr: u64,
    pub metadata: u64,
    pub set: i32,
}

struct Flip {
    index: i32,
    arg: i64,
    submit_tsc: u64,
    /// The GPU work before it completed (`reserve_flip` queues it before,
    /// `commit_flip` marks it): only a ready flip at the front is shown.
    ready: bool,
    /// Unique per reserved flip (0: submitted ready).
    ticket: u64,
    /// The native line's tag of the flip packet (`native_rt::compare`; 0: none).
    tag: u64,
}

pub struct Port {
    pub buffers: [Option<DisplayBuffer>; 16],
    pub sets: [Option<BufferAttr>; 16],
    flip_rate: u32,
    pending: VecDeque<Flip>,
    count: u64,
    process_time: u64,
    tsc: u64,
    flip_arg: i64,
    submit_tsc: u64,
    current: i32,
    last_flip_vblank: u64,
    vblanks: u64,
    vblank_time: u64,
    vblank_tsc: u64,
}

static PORT: Mutex<Option<Port>> = Mutex::new(None);

/// The flips shown lately, for the game's step (`gamestep`): each one's number and the
/// instant of the vblank it was shown at (the tick's own time on a grid: the display's
/// vblank or the timer's; the moment itself off the grid).
static FLIP_TIMES: Mutex<VecDeque<(u64, Instant)>> = Mutex::new(VecDeque::new());
/// Wakes the vblank thread when a flip is queued ready or becomes ready (off the grid it
/// shows a ready frame without waiting for a tick).
static FLIP_READY: std::sync::LazyLock<crate::thread::Waker> = std::sync::LazyLock::new(crate::thread::Waker::new);
/// What the game asks of the display's colours (`sceVideoOutAdjustColor_`, 0.1 to 2; f32 bits): every colour goes to this power, so less is brighter.
static GAMMA: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0x3F80_0000);
pub fn gamma() -> f32 {
    f32::from_bits(GAMMA.load(std::sync::atomic::Ordering::Relaxed))
}
/// The time between flips the frame limit asks for now (ns; 0: none, the frame rate uncapped).
pub static PACE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// By so much a flip may come later than that on the display's grid, where the limit isn't a whole number of its refreshes (ns; 0: never).
pub static UNEVEN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The last flip shown: its number and instant, and the time since the flip before it.
pub fn latest_flip() -> Option<(u64, Instant, Duration)> {
    let g = FLIP_TIMES.lock();
    let &(n, at) = g.back()?;
    let before = g.iter().rev().nth(1).map_or(Duration::ZERO, |&(_, b)| at.saturating_duration_since(b));
    Some((n, at, before))
}

/// When flip `n` was shown (the last 256 flips are kept).
pub fn flip_time(n: u64) -> Option<Instant> {
    let g = FLIP_TIMES.lock();
    let &(last, _) = g.back()?;
    let back = last.checked_sub(n)? as usize;
    g.iter().rev().nth(back).filter(|e| e.0 == n).map(|e| e.1)
}
static FLIP_CV: Condvar = Condvar::new();
static VBLANK_CV: Condvar = Condvar::new();

/// Where the next flip belongs while V-Sync doesn't hold the frames to the display (`present::free`), in the display's refreshes: at one of them while the engine keeps up with the limit, so that no tear is
/// seen, and between two after a frame that came late. That one is shown as it is done. (Until 2026-12-28 it waited for the next refresh with V-Sync off too: a frame of 18 ms was one of 33 on a display of
/// 60 Hz, most of the late frames in a tester's log, and 1-1 showed 84 of the 100 frames a second it makes at 165 Hz.)
#[derive(Clone, Copy, Debug, PartialEq)]
struct Seat {
    at: f64,
    /// At a refresh.
    on: bool,
    /// Its place on the limit's line, which goes on from there.
    line: f64,
}
impl Seat {
    /// By so much of a refresh a frame between two moves towards the nearer one, each time.
    const EASE: f64 = 0.1;
    /// After a flip at `x` (`on`: at a refresh) whose place on the line was `line`; `pace`: how many refreshes apart the limit wants them.
    fn after(x: f64, on: bool, line: f64, pace: f64) -> Seat {
        if on {
            // (A frame later than its place starts the line again there.)
            let line = if x > line + 0.5 || x < line - 0.5 { x } else { line } + pace;
            return Seat { at: line.round().clamp(x + pace.floor(), x + pace.ceil()), on: true, line };
        }
        let line = x + pace;
        let near = line.round();
        if (near - line).abs() <= Self::EASE * 1.5 {
            return Seat { at: near, on: true, line: near };
        }
        let at = line + Self::EASE * (near - line).signum();
        Seat { at, on: false, line: at }
    }
}

fn vblank_thread() {
    crate::log::set_thread_name("vblank");
    // (`DS_SIM_HANG_AT=<s>`, a test: this thread stops that long after it began, no flip from
    // then on: a hung session for the hang watches.)
    let hang_at = std::env::var("DS_SIM_HANG_AT").ok().and_then(|v| v.parse::<u64>().ok()).map(|s| Instant::now() + Duration::from_secs(s));
    // DS_VBLANK_HZ=<hz> (diagnosis, 30-1000): vblanks at another rate, so
    // flips are not quantized to 16.7 ms steps and A/Bs see frame cost below
    // a vblank (the title flips at every vblank, `sceVideoOutSetFlipRate(0)`;
    // it may pace or time its frames by them: not for behavior checks).
    let hz = std::env::var("DS_VBLANK_HZ").ok().and_then(|v| v.parse::<f64>().ok()).filter(|h| (30.0..=1000.0).contains(h));
    let base = match hz {
        Some(h) => {
            crate::info!("vblank at {h} Hz (DS_VBLANK_HZ, diagnosis)");
            Duration::from_nanos((1e9 / h) as u64)
        }
        None => Duration::from_nanos(16_683_333), // 59.94 Hz
    };
    // The uncapped frame rate (`tune uncapped`): on the thread's own timer the vblanks come at
    // UNCAPPED_HZ while it is on (an explicit DS_VBLANK_HZ stays the rate).
    let uncapped_period = Duration::from_nanos((1e9 / UNCAPPED_HZ) as u64);
    let period_now = || if hz.is_none() && crate::host::tune::uncapped() != 0 { uncapped_period } else { base };
    let mut period = period_now();
    if period != base {
        crate::info!("vblank at {:.2} Hz (the frame rate uncapped)", 1.0 / period.as_secs_f64());
    }
    // How the flips are paced (PACING.md):
    // - On the display's grid (a window on a fixed-refresh screen, `displayclock::lock`): the
    //   title's vblank ticks just after each of the display's (the frame flipped then is
    //   presented at once and shown at the next refresh), and flips stay a whole number of
    //   them apart (`displayclock::refreshes_for` the frame limit; uncapped: one). A frame
    //   done late shows at the next refresh after its due one.
    // - Off the grid (variable refresh, `vrr::active`; no steady second of the display's vblanks; a
    //   limit from outside, `render::outside`; or `tune flip_grid` 0): a ready flip is
    //   shown as soon as the frame limit's time has passed since the last one, on a line of
    //   exact multiples of it while frames are on time; the title's vblanks keep the thread's
    //   own timer.
    // - On the thread's own timer (a diagnosis rate, `DS_VBLANK_HZ`): at its ticks, as the title's
    //   flip rate and `tune frame_cap` ask. (Until 0.3.0 wherever the display's vblanks weren't
    //   known. The pictures between the engine's frames had no share in the limit there: 60 let 90
    //   through for a player, 2026-12-29.)
    const LOCK_DELAY: Duration = Duration::from_micros(300);
    let mut next = Instant::now() + period;
    // The last flip's own time: its tick's on a grid, its place on the limit's line off it.
    let mut last_flip = Instant::now();
    let mut last_cap = u64::MAX;
    // On the display's grid: the display's vblank the thread ticks at next (0: at the start)
    // and the display's period as last measured (None: not on that grid).
    let mut lock_target: u64 = 0;
    let mut locked: Option<Duration> = None;
    // The pacing as last logged: (kind, refreshes or 0, the limit's time in microseconds).
    let mut logged: (u8, u32, u64) = (0, 0, 0);
    // On the display's grid with a mix of two whole numbers of refreshes between flips
    // (`displayclock::mixed_refreshes`): the average (0: no mix), the next flip's ideal place
    // in the title's vblanks and the refreshes to the vblank nearest it (0: none yet).
    let (mut mix_r, mut mix_ideal, mut mix_next) = (0.0f64, 0.0f64, 0u64);
    // The next flip's place while V-Sync doesn't hold it to the display (None: none yet), and when the last refresh was.
    let mut seat: Option<Seat> = None;
    let mut last_tick = Instant::now();
    let mut ticked = true;
    crate::displayclock::start();
    crate::vrr::start();
    loop {
        if hang_at.is_some_and(|t| Instant::now() >= t) {
            crate::warn!("DS_SIM_HANG_AT: the vblank thread stops (a test)");
            loop {
                std::thread::sleep(Duration::from_secs(3600));
            }
        }
        // Once a vblank: the PC settings' console variables (changed values, objects the title
        // builds later) and the other per-vblank work.
        if std::mem::take(&mut ticked) {
            crate::input::motion_tick();
            crate::pcsettings::motion_blur_tick();
            crate::languages::tick();
            crate::render::pool::tick();
            crate::pcsettings::convar::tick();
            crate::pcsettings::popup::tick();
            crate::pcsettings::pointer::tick();
            crate::dispmode::tick();
        }
        // The rate changed (`tune uncapped`): the next vblank one new period from now.
        let p_now = period_now();
        if p_now != period {
            period = p_now;
            next = Instant::now() + period;
            crate::info!("vblank timer at {:.2} Hz ({})", 1.0 / period.as_secs_f64(), if period == uncapped_period { "the frame rate uncapped" } else { "the frame rate limited" });
        }
        let uncapped = period == uncapped_period;
        let vrr = hz.is_none() && crate::vrr::active();
        let lock = if hz.is_none() && !vrr { crate::displayclock::lock() } else { None };
        match lock {
            Some(s) => {
                if locked.is_none() {
                    crate::displayclock::LOCKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    lock_target = 0;
                }
                locked = Some(s.period);
                // (At the start, or behind by two or more: the display's next vblank.)
                if lock_target == 0 || lock_target + 2 <= s.count {
                    lock_target = s.count + 1;
                }
                let due = s.last + s.period * lock_target.saturating_sub(s.count) as u32;
                // (`tune tick_lead`: that long before the vblank instead, so the flip made at
                // the tick can be shown at it; PACING.md "Open" 3.)
                let lead = crate::host::tune::tick_lead();
                next = if lead == 0 { due + LOCK_DELAY } else { due.checked_sub(Duration::from_micros(lead)).unwrap_or(due) };
            }
            None if locked.is_some() => {
                locked = None;
                next = Instant::now() + period;
            }
            None => {}
        }
        // (Without any limit a frame is shown when it is done: until 2026-12-25 at the next tick of the game's 240 a second, so that a frame of 8.4 ms took 12.5. A limit above the display's rate goes
        // by the clock too where V-Sync doesn't hold it to the display: until 2026-12-28 it was the display's rate whatever the player had chosen.)
        let above = crate::render::present::free() && uncapped && crate::render::between::display().is_some_and(|hz| crate::host::tune::frame_cap() as f64 > hz * 1.01);
        // (Nor is there a grid to keep where the display's refreshes aren't known, or somebody outside lets the pictures go at moments of their own.)
        let outside = crate::render::outside::each();
        let grid = crate::host::tune::flip_grid() != 0 && !vrr && !above && !(uncapped && crate::render::present::unlimited()) && outside.is_none() && (locked.is_some() || hz.is_some());
        // On the grid, but a frame that is late for its refresh doesn't wait for the next (`Seat`).
        let loose = locked.filter(|_| grid && crate::render::present::free());
        if loose.is_none() {
            seat = None;
        }
        // The frame limit off the grid: the least time between flips (the title's flip rate
        // and `tune frame_cap` count there as on the timer's grid).
        // (The limit is what the player sees (the owner, 2026-12-28): the engine's frames have their share of it, with those between them and the generated ones. Until then those came on top: a limit of 60
        // showed 120.)
        let share = crate::render::between::shown_for_each();
        let limit_gap = |flip_rate: u32| -> Duration {
            let cap = crate::host::tune::frame_cap();
            // (Sixty is the title's own rate, with no cap beside it.)
            let least = if cap > 0 { Duration::from_secs_f64(share as f64 / cap as f64) } else { base * share };
            let own = if uncapped {
                // (A limit above the title's own, 90 frames a second and more, the display's rate, or none. With none nothing is held back: until 2026-12-28 a generated picture beside each frame held
                // them at half the display's rate, 30 a second on a display of 60 Hz.)
                if cap > 0 { least } else { crate::render::between::least_apart() }
            } else {
                (base * (flip_rate + 1)).max(least)
            };
            // (One from outside counts every picture, as the player's own does.)
            outside.map_or(own, |each| own.max(each * share))
        };
        // The next flip's place off the grid: the limit's time after the last one, a moment sooner or later by how long the one outside held that.
        let by = if grid { 0 } else { crate::render::outside::shift(share) };
        let place = |last: Instant, gap: Duration| if by < 0 { last + gap.saturating_sub(Duration::from_nanos(-by as u64)) } else { last + gap + Duration::from_nanos(by as u64) };
        let now = Instant::now();
        if let Some(refresh) = loose {
            let (ready, vblanks) = PORT.lock().as_ref().map_or((false, 0), |p| (p.pending.front().is_some_and(|f| f.ready), p.vblanks));
            if !ready {
                if next > now {
                    crate::thread::sleep_or_wake(next - now, &FLIP_READY);
                }
            } else {
                let wake = match seat {
                    Some(s) if s.at > vblanks as f64 && s.on => next,
                    Some(s) if s.at > vblanks as f64 => next.min(last_tick + refresh.mul_f64(s.at - vblanks as f64)),
                    _ => now,
                };
                if wake > now {
                    crate::thread::short_sleep(wake - now);
                }
            }
        } else if grid {
            if next > now {
                crate::thread::short_sleep(next - now);
            }
        } else {
            // Off the grid: a flip that waits ready is shown at its place on the limit's line
            // (now, when that has passed); with none ready the thread sleeps to its next
            // vblank or until one becomes ready (`FLIP_READY`).
            let (ready, gap) = PORT.lock().as_ref().map_or((false, Duration::ZERO), |p| (p.pending.front().is_some_and(|f| f.ready), limit_gap(p.flip_rate)));
            let line = place(last_flip, gap);
            if ready {
                let wake = next.min(line);
                if wake > now {
                    crate::thread::short_sleep(wake - now);
                }
            } else if next > now {
                crate::thread::sleep_or_wake(next - now, &FLIP_READY);
            }
        }
        let now = Instant::now();
        let tick = now >= next;
        // The tick's own time: the flip shown at it counts from there, not from this wake. A
        // thread woken a grid step or more late (held up by the presenter) is at a later
        // tick's time: on the display's grid the one whose next vblank shows what is
        // presented now.
        let tick_at = {
            let step = locked.unwrap_or(period);
            let late = now.saturating_duration_since(next) + if locked.is_some() { LOCK_DELAY } else { Duration::ZERO };
            next + step * (late.as_secs_f64() / step.as_secs_f64()) as u32
        };
        if tick {
            ticked = true;
            last_tick = tick_at;
            if locked.is_some() {
                lock_target += 1;
                // (Recomputed from the display's vblanks at the next pass.)
                next = now + period;
            } else {
                next += period;
                // Uncapped, a thread held up (the presenter waiting for the display) skips
                // the vblanks it missed instead of ticking them in a burst.
                if uncapped && next < now {
                    next = now + period;
                }
            }
        }
        let mut show: Option<DisplayBuffer> = None;
        let (mut show_tag, mut ticket) = (0u64, 0);
        {
            let mut g = PORT.lock();
            let Some(p) = g.as_mut() else { continue };
            if tick {
                p.vblanks += 1;
                p.vblank_time = crate::hle::kernel::time::process_time_us();
                p.vblank_tsc = unsafe { core::arch::x86_64::_rdtsc() };
            }
            let cap = crate::host::tune::frame_cap();
            // The frame limit in frames a second (None: uncapped): the title's own flip rate
            // (every vblank of its 59.94 Hz, or every second or third), `tune frame_cap` under it.
            let limit_fps: Option<f64> = if uncapped {
                (cap > 0).then(|| cap as f64 / share as f64)
            } else {
                let hz = |frames: u32| 1.0 / (base * frames).as_secs_f64();
                Some(hz(p.flip_rate + 1).min(if cap > 0 { cap as f64 / share as f64 } else { hz(share) }))
            };
            // Flips apart in ticks on a grid, and the time between flips the limit asks for.
            let (interval, pace): (u64, Duration) = match locked {
                Some(display) if grid => {
                    let hz = 1.0 / display.as_secs_f64();
                    let forced = crate::displayclock::forced_refreshes();
                    match limit_fps.filter(|_| forced.is_none()).and_then(|f| crate::displayclock::mixed_refreshes(hz, f)) {
                        // (The pace stays the limit's own time: the game's physics step.)
                        Some(r) => {
                            if (r - mix_r).abs() > 0.01 {
                                (mix_ideal, mix_next) = (0.0, 0);
                            }
                            mix_r = r;
                            (if mix_next > 0 { mix_next } else { r.floor() as u64 }, display.mul_f64(r))
                        }
                        None => {
                            mix_r = 0.0;
                            let n = forced.unwrap_or_else(|| limit_fps.map_or(share, |f| crate::displayclock::refreshes_for(hz, f))) as u64;
                            (n, display * n as u32)
                        }
                    }
                }
                _ if !grid => (1, limit_gap(p.flip_rate)),
                _ => {
                    // The thread's own timer: the title's flip rate in its vblanks, and under
                    // a frame cap the whole number of them that keeps under it.
                    let mut interval = (p.flip_rate as u64 + 1).max(share as u64);
                    let min_gap = if cap > 0 { Duration::from_secs_f64(share as f64 / cap as f64) } else { Duration::ZERO };
                    if cap > 0 {
                        interval = interval.max((min_gap.as_secs_f64() / period.as_secs_f64() - 0.01).ceil().max(1.0) as u64);
                    }
                    (interval, if uncapped && cap == 0 || hz.is_some() { Duration::ZERO } else { period * interval as u32 })
                }
            };
            // (The limit's time to the tenth of a millisecond: a display's measured period wanders.)
            let mixed = grid && locked.is_some() && mix_r > 0.0;
            let kind = (if !grid { 3 } else if locked.is_some() { 2 } else { 1 }, if mixed { mix_r.floor() as u32 } else if locked.is_some() && grid { interval as u32 } else { 0 }, (pace.as_micros() as u64 + 50) / 100);
            // (And by a fiftieth no other one: at 165 Hz the measured period lies on the border between two tenths, and every tick had its line.)
            if (kind.0, kind.1) != (logged.0, logged.1) || kind.2.abs_diff(logged.2) > 1 + logged.2 / 50 || cap != last_cap {
                logged = kind;
                last_cap = cap;
                crate::displayclock::FLIPS_APART.store(kind.1, std::sync::atomic::Ordering::Relaxed);
                let limit = match (limit_fps, crate::render::outside::rate()) {
                    (own, Some(o)) if kind.0 == 3 && own.is_none_or(|f| o / share as f64 <= f) => format!("a limit of {o} pictures a second from outside, {share} for each frame"),
                    (Some(f), _) => format!("a limit of {f:.2} frames a second"),
                    _ => "uncapped".to_string(),
                };
                match (kind.0, locked) {
                    (2, Some(display)) => {
                        let rhz = 1.0 / display.as_secs_f64();
                        if mixed {
                            crate::info!("pacing: the display's grid ({rhz:.3} Hz measured): the title's vblank at each of its vblanks, flips {} or {} apart, {mix_r:.3} on average ({:.2} frames a second at most; {limit})", mix_r.floor(), mix_r.ceil(), rhz / mix_r);
                        } else {
                            crate::info!("pacing: the display's grid ({rhz:.3} Hz measured): the title's vblank at each of its vblanks, flips at least {interval} apart ({:.2} frames a second at most; {limit})", rhz / interval as f64);
                        }
                    }
                    (3, _) => crate::info!("pacing: off the grid ({}): a ready frame is shown {}; the title's vblank on its own {:.2} Hz timer", match () {
                        _ if outside.is_some() => "somebody outside holds the pictures",
                        _ if vrr => "variable refresh",
                        _ if locked.is_none() => "the display's refreshes aren't known",
                        _ if above => "a limit above the display's rate",
                        _ if crate::host::tune::flip_grid() != 0 => "no limit",
                        _ => "`tune flip_grid` 0",
                    }, if pace.is_zero() { "at once".to_string() } else { format!("{:.3} ms after the last at the earliest ({limit})", pace.as_secs_f64() * 1e3) }, 1.0 / period.as_secs_f64()),
                    _ => crate::info!("pacing: the vblank thread's own {:.2} Hz timer: flips at least {interval} vblank(s) apart ({limit}{})", 1.0 / period.as_secs_f64(), if cap > 0 { format!(", `tune frame_cap` {cap}") } else { String::new() }),
                }
            }
            // On a grid: at a tick, `interval` ticks after the last flip. Off it: once the
            // limit's time has passed since the last flip's place on the line.
            // (Where this moment is among the display's refreshes.)
            let here = loose.map_or(0.0, |r| p.vblanks as f64 + if tick { 0.0 } else { (now.saturating_duration_since(last_tick).as_secs_f64() / r.as_secs_f64()).min(0.999) });
            let due = match (loose, seat) {
                (Some(r), Some(s)) => here + 5e-5 / r.as_secs_f64() * (!s.on) as u32 as f64 >= s.at,
                (Some(_), None) => true,
                _ if grid => tick && p.vblanks - p.last_flip_vblank >= interval,
                _ => now + Duration::from_micros(50) >= place(last_flip, pace),
            };
            if p.pending.front().is_some_and(|f| f.ready) && due {
                let f = p.pending.pop_front().unwrap();
                p.current = f.index;
                p.count += 1;
                p.flip_arg = f.arg;
                p.submit_tsc = f.submit_tsc;
                if tick {
                    p.process_time = p.vblank_time;
                    p.tsc = p.vblank_tsc;
                } else {
                    p.process_time = crate::hle::kernel::time::process_time_us();
                    p.tsc = unsafe { core::arch::x86_64::_rdtsc() };
                }
                p.last_flip_vblank = p.vblanks;
                if loose.is_some() {
                    seat = Some(Seat::after(here, tick, seat.map_or(here, |s| s.line), if mix_r > 0.0 { mix_r } else { interval as f64 }));
                }
                // (The mix's next flip: at the vblank nearest the ideal place one average on.
                // A flip later than its ideal place starts the line again there: a late frame
                // is not made up for by shorter ones.)
                if mixed {
                    let v = p.vblanks as f64;
                    let from = if mix_ideal == 0.0 || v > mix_ideal + 0.5 { v } else { mix_ideal };
                    mix_ideal = from + mix_r;
                    mix_next = ((mix_ideal - v).round().max(0.0) as u64).clamp(mix_r.floor() as u64, mix_r.ceil() as u64);
                } else {
                    (mix_ideal, mix_next) = (0.0, 0);
                }
                // The flip's own time: the tick's on a grid; off it the next place on the
                // limit's line while the frame is on time (within a millisecond), else now.
                last_flip = if grid && (tick || loose.is_none()) {
                    tick_at
                } else if loose.is_some() {
                    now
                } else if !pace.is_zero() && now.saturating_duration_since(place(last_flip, pace)) < Duration::from_millis(1) {
                    place(last_flip, pace)
                } else {
                    now
                };
                crate::render::outside::flipped();
                {
                    let mut t = FLIP_TIMES.lock();
                    t.push_back((p.count, last_flip));
                    while t.len() > 256 {
                        t.pop_front();
                    }
                }
                PACE_NS.store(pace.as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                UNEVEN_NS.store(locked.filter(|_| mixed).map_or(0, |d| d.as_nanos() as u64), std::sync::atomic::Ordering::Relaxed);
                if p.count <= 3 || p.count % 600 == 0 {
                    use std::sync::atomic::Ordering::Relaxed;
                    crate::info!("flip #{} -> buffer {} (arg {:#x}); flips queued now {}, at most {} since the last line, the queue full {} times so far", p.count, f.index, f.arg, p.pending.len(), PENDING_MAX.swap(0, Relaxed), QUEUE_FULL.load(Relaxed));
                }
                if f.index >= 0 {
                    show = p.buffers[f.index as usize];
                    (show_tag, ticket) = (f.tag, f.ticket);
                }
                crate::host::FRAMES.store(p.count, std::sync::atomic::Ordering::Relaxed);
                crate::render::heat::frame();
                crate::host::pacing::note_flip(p.count as u64, p.process_time);
                FLIP_CV.notify_all();
            }
            if tick {
                VBLANK_CV.notify_all();
            }
        }
        if let Some(b) = show {
            let n = PORT.lock().as_ref().map_or(0, |p| p.count);
            maybe_screenshot(&b, n);
            crate::displayclock::note_present();
            // (The renderer drew it into the window's image already: `render::present`.)
            crate::latency::shown(ticket);
            crate::render::present::show(show_tag);
            crate::render::between::shown(show_tag);
        }
    }
}

fn port<R>(handle: i32, f: impl FnOnce(&mut Port) -> R) -> Result<R, i32> {
    if handle != 1 {
        return Err(ERR_INVALID_HANDLE);
    }
    let mut g = PORT.lock();
    match g.as_mut() {
        Some(p) => Ok(f(p)),
        None => Err(ERR_INVALID_HANDLE),
    }
}

/// The flip count the last queued flip will be shown as (`p.count` then; diagnosis traces name
/// the flip the work they record belongs to by it: the next one).
pub static QUEUED_FLIP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The most flips queued at once since the last `flip #` line, and the times a flip found the
/// queue full (diagnosis).
static PENDING_MAX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static QUEUE_FULL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Queues a flip of `index` (-1 = blank). Used by sceVideoOutSubmitFlip and by
/// GPU flips (sceAgcDcbSetFlip) when the command processor reaches them.
pub fn submit_flip(handle: i32, index: i32, arg: i64, tag: u64) -> i32 {
    port(handle, |p| {
        if index >= 16 || (index >= 0 && p.buffers[index as usize].is_none()) {
            return ERR_INVALID_INDEX;
        }
        if p.pending.len() >= 16 {
            QUEUE_FULL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return ERR_FLIP_QUEUE_FULL;
        }
        p.pending.push_back(Flip { index, arg, submit_tsc: unsafe { core::arch::x86_64::_rdtsc() }, ready: true, ticket: 0, tag });
        PENDING_MAX.fetch_max(p.pending.len() as u64, std::sync::atomic::Ordering::Relaxed);
        QUEUED_FLIP.store(p.count as u64 + p.pending.len() as u64, std::sync::atomic::Ordering::Relaxed);
        FLIP_READY.wake();
        0
    })
    .unwrap_or_else(|e| e)
}

/// A flip queued now and shown only once `commit_flip` marks it ready (a
/// GPU queue's FLIP packet, `tune flip_async`: the GPU work before it is
/// still running). It counts towards the queue's limit and keeps its buffer
/// busy at once. Ok(ticket), or the error `submit_flip` would give.
pub fn reserve_flip(handle: i32, index: i32, arg: i64, tag: u64) -> Result<u64, i32> {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    port(handle, |p| {
        if index >= 16 || (index >= 0 && p.buffers[index as usize].is_none()) {
            return Err(ERR_INVALID_INDEX);
        }
        if p.pending.len() >= 16 {
            QUEUE_FULL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Err(ERR_FLIP_QUEUE_FULL);
        }
        let ticket = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        p.pending.push_back(Flip { index, arg, submit_tsc: unsafe { core::arch::x86_64::_rdtsc() }, ready: false, ticket, tag });
        PENDING_MAX.fetch_max(p.pending.len() as u64, std::sync::atomic::Ordering::Relaxed);
        QUEUED_FLIP.store(p.count as u64 + p.pending.len() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(ticket)
    })
    .unwrap_or_else(Err)
}

/// The GPU work before a reserved flip completed: it may be shown.
pub fn commit_flip(ticket: u64) {
    let mut g = PORT.lock();
    if let Some(p) = g.as_mut() {
        if let Some(f) = p.pending.iter_mut().find(|f| f.ticket == ticket) {
            f.ready = true;
            FLIP_READY.wake();
        }
    }
}

/// How long the flip reserved last waits for its moment at least: as many of the limit's steps as there are flips in line, from the one shown last.
pub fn line() -> Duration {
    let pace = Duration::from_nanos(PACE_NS.load(std::sync::atomic::Ordering::Relaxed));
    latest_flip().map_or(Duration::ZERO, |(_, at, _)| (at + pace * queued() as u32).saturating_duration_since(Instant::now()))
}

/// Flips reserved or ready and not shown yet.
pub fn queued() -> usize {
    PORT.lock().as_ref().map_or(0, |p| p.pending.len())
}

/// Whether display buffer `index` is scanned out or waiting in the flip
/// queue (GPU `WaitUntilSafeForRendering` waits until it is neither).
pub fn buffer_busy(handle: i32, index: i32) -> bool {
    port(handle, |p| p.current == index || p.pending.iter().any(|f| f.index == index)).unwrap_or(false)
}

/// Whether one of them lies at `a`.
pub fn is_display_buffer(a: u64) -> bool {
    PORT.lock().as_ref().is_some_and(|p| p.buffers.iter().flatten().any(|b| b.addr == a))
}

pub fn display_buffer(index: i32) -> Option<(DisplayBuffer, BufferAttr)> {
    let g = PORT.lock();
    let p = g.as_ref()?;
    let b = p.buffers.get(index as usize).copied().flatten()?;
    let a = p.sets.get(b.set as usize).copied().flatten()?;
    Some((b, a))
}

unsafe fn read_attr(attr: *const u8) -> BufferAttr {
    unsafe {
        let r32 = |o: usize| *(attr.add(o) as *const u32);
        let r64 = |o: usize| *(attr.add(o) as *const u64);
        BufferAttr {
            tiling: r32(0x04),
            aspect: r32(0x08),
            width: r32(0x0C),
            height: r32(0x10),
            pitch: r32(0x14),
            option: r64(0x18),
            pixel_format: r64(0x20),
            dcc_control: r32(0x30),
        }
    }
}

sysv! {
    fn sceVideoOutOpen(user: i32, bus: i32, index: i32, param: *const u8) -> i32 {
        if bus != 0 { return ERR_INVALID_VALUE; }
        let mut g = PORT.lock();
        if g.is_some() { return ERR_RESOURCE_BUSY; }
        *g = Some(Port {
            buffers: [None; 16],
            sets: [None; 16],
            flip_rate: 0,
            pending: VecDeque::new(),
            count: 0,
            process_time: 0,
            tsc: 0,
            flip_arg: 0,
            submit_tsc: 0,
            current: -1,
            last_flip_vblank: 0,
            vblanks: 0,
            vblank_time: 0,
            vblank_tsc: 0,
        });
        drop(g);
        crate::thread::spawn_host("vblank", 1 << 20, Box::new(vblank_thread)).expect("vblank thread");
        crate::info!("sceVideoOutOpen -> 1");
        1
    }
    fn sceVideoOutClose(h: i32) -> i32 { port(h, |_| 0).unwrap_or_else(|e| e) }
    fn sceVideoOutSetFlipRate(h: i32, rate: i32) -> i32 {
        port(h, |p| {
            p.flip_rate = rate.clamp(0, 2) as u32;
            crate::info!("sceVideoOutSetFlipRate({rate})");
            0
        }).unwrap_or_else(|e| e)
    }
    fn sceVideoOutColorSettingsSetGamma_(settings: *mut f32, gamma: f32, size: u64) -> i32 {
        if settings.is_null() { return ERR_INVALID_ADDRESS; }
        if !(0.1..=2.0).contains(&gamma) { return ERR_INVALID_VALUE; }
        *settings = gamma;
        0
    }
    fn sceVideoOutAdjustColor_(h: i32, settings: *const f32, size: u64) -> i32 {
        if settings.is_null() { return ERR_INVALID_ADDRESS; }
        let gamma = *settings;
        port(h, |_| {
            // (The picture gets it as its last step on the way to the window: `render::present`.)
            if GAMMA.swap(gamma.to_bits(), std::sync::atomic::Ordering::Relaxed) != gamma.to_bits() {
                crate::info!("video: the display's gamma is {gamma}, by the game");
            }
            0
        }).unwrap_or_else(|e| e)
    }
    fn sceVideoOutGetOutputStatus(h: i32, st: *mut u8) -> i32 {
        if st.is_null() { return ERR_INVALID_ADDRESS; }
        port(h, |_| {
            std::ptr::write_bytes(st, 0, 0x30);
            *(st as *mut u32) = OUTPUT_RESOLUTION;
            *(st.add(4) as *mut u32) = dynamic_range();
            *(st.add(8) as *mut u64) = REFRESH_59_94HZ;
            0
        }).unwrap_or_else(|e| e)
    }
    fn sceVideoOutSetBufferAttribute2(attr: *mut u8, pixel_format: u64, tiling: u32, width: u32, height: u32, option: u64, dcc_control: u32, dcc_clear: u64) {
        if attr.is_null() { return; }
        std::ptr::write_bytes(attr, 0, 0x50);
        *(attr.add(0x04) as *mut u32) = tiling;
        *(attr.add(0x08) as *mut u32) = 0; // aspect ratio 16:9
        *(attr.add(0x0C) as *mut u32) = width;
        *(attr.add(0x10) as *mut u32) = height;
        *(attr.add(0x14) as *mut u32) = width; // pitch in pixels
        *(attr.add(0x18) as *mut u64) = option;
        *(attr.add(0x20) as *mut u64) = pixel_format;
        *(attr.add(0x28) as *mut u64) = dcc_clear;
        *(attr.add(0x30) as *mut u32) = dcc_control;
    }
    fn sceVideoOutRegisterBuffers2(h: i32, set: i32, start: i32, bufs: *const u64, num: i32, attr: *const u8, category: i32, option: u64) -> i32 {
        if bufs.is_null() || attr.is_null() { return ERR_INVALID_ADDRESS; }
        if !(0..16).contains(&set) || start < 0 || num <= 0 || start + num > 16 { return ERR_INVALID_INDEX; }
        let a = read_attr(attr);
        port(h, |p| {
            p.sets[set as usize] = Some(a);
            let mut addrs = Vec::new();
            for i in 0..num as usize {
                // SceVideoOutBuffers entries: {data, metadata, reserved[2]}
                // (32 bytes; the title fills them at eboot+0x90a99b/0x90a9c6).
                let data = *bufs.add(i * 4);
                let meta = *bufs.add(i * 4 + 1);
                p.buffers[start as usize + i] = Some(DisplayBuffer { addr: data, metadata: meta, set });
                addrs.push((data, meta));
            }
            crate::info!(
                "sceVideoOutRegisterBuffers2 set {set} [{start}..{}) {}x{} pitch {} format {:#x} tiling {} option {:#x} dcc {:#x} category {category} buffers {:x?}",
                start + num, a.width, a.height, a.pitch, a.pixel_format, a.tiling, a.option, a.dcc_control, addrs
            );
            0
        }).unwrap_or_else(|e| e)
    }
    fn sceVideoOutSubmitChangeBufferAttribute2(h: i32, set: i32, attr: *const u8, option: u64) -> i32 {
        if attr.is_null() { return ERR_INVALID_ADDRESS; }
        if !(0..16).contains(&set) { return ERR_INVALID_INDEX; }
        let a = read_attr(attr);
        port(h, |p| {
            p.sets[set as usize] = Some(a);
            crate::info!("sceVideoOutSubmitChangeBufferAttribute2 set {set}: {}x{} format {:#x}", a.width, a.height, a.pixel_format);
            0
        }).unwrap_or_else(|e| e)
    }
    fn sceVideoOutUnregisterBuffers(h: i32, set: i32) -> i32 {
        if !(0..16).contains(&set) { return ERR_INVALID_INDEX; }
        port(h, |p| {
            p.sets[set as usize] = None;
            for b in p.buffers.iter_mut() {
                if b.is_some_and(|x| x.set == set) { *b = None; }
            }
            0
        }).unwrap_or_else(|e| e)
    }
    fn sceVideoOutSubmitFlip(h: i32, index: i32, mode: u32, arg: i64) -> i32 {
        submit_flip(h, index, arg, 0)
    }
    fn sceVideoOutIsFlipPending(h: i32) -> i32 {
        let _c = crate::hle::waitcensus::scope(|| "flip pending poll".into(), 0);
        port(h, |p| p.pending.len() as i32).unwrap_or_else(|e| e)
    }
    fn sceVideoOutWaitVblank(h: i32) -> i32 {
        if h != 1 { return ERR_INVALID_HANDLE; }
        let _c = crate::hle::waitcensus::scope(|| "wait vblank".into(), 0);
        let mut g = PORT.lock();
        let Some(start) = g.as_ref().map(|p| p.vblanks) else { return ERR_INVALID_HANDLE };
        while g.as_ref().is_some_and(|p| p.vblanks == start) {
            VBLANK_CV.wait_for(&mut g, Duration::from_millis(50));
        }
        0
    }
    fn sceVideoOutGetFlipStatus(h: i32, st: *mut u8) -> i32 {
        if st.is_null() { return ERR_INVALID_ADDRESS; }
        let _c = crate::hle::waitcensus::scope(|| "flip status poll".into(), 0);
        port(h, |p| {
            std::ptr::write_bytes(st, 0, 0x88);
            *(st as *mut u64) = p.count;
            *(st.add(0x08) as *mut u64) = p.process_time;
            *(st.add(0x18) as *mut i64) = p.flip_arg;
            *(st.add(0x28) as *mut u64) = p.tsc;
            *(st.add(0x30) as *mut i32) = 0; // gcQueueNum
            *(st.add(0x34) as *mut i32) = p.pending.len() as i32;
            *(st.add(0x38) as *mut i32) = p.current;
            *(st.add(0x40) as *mut u64) = p.submit_tsc;
            0
        }).unwrap_or_else(|e| e)
    }
    fn sceVideoOutSetWindowModeMargins(h: i32, top: i32, bottom: i32) -> i32 {
        port(h, |_| {
            crate::info!("sceVideoOutSetWindowModeMargins(top {top}, bottom {bottom}) (recorded only)");
            0
        }).unwrap_or_else(|e| e)
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceVideoOut", [
        sceVideoOutOpen, sceVideoOutClose, sceVideoOutSetFlipRate, sceVideoOutColorSettingsSetGamma_,
        sceVideoOutAdjustColor_, sceVideoOutGetOutputStatus, sceVideoOutSetBufferAttribute2,
        sceVideoOutRegisterBuffers2, sceVideoOutSubmitChangeBufferAttribute2, sceVideoOutUnregisterBuffers,
        sceVideoOutSubmitFlip, sceVideoOutIsFlipPending, sceVideoOutWaitVblank, sceVideoOutGetFlipStatus,
        sceVideoOutSetWindowModeMargins,
    ]);
}

/// Whether a display buffer format holds HDR values (PQ-encoded BT.2020: color space bits set;
/// the title's SDR format 0x8100000022000000 has none, its HDR one 0x8100070422000000).
pub fn is_hdr_format(f: u64) -> bool {
    (f >> 32) & 0xFFFF != 0
}

/// Screenshot requested through the control channel (file name stem).
pub static SHOT_REQUEST: Mutex<Option<String>> = Mutex::new(None);

/// A burst of shots of consecutive flips (`burst`: diagnosis of one-frame glitches): the name
/// stem, the shots left, the next index and a crop (x, y, width, height) of the frame.
pub struct Burst {
    pub name: String,
    pub left: u32,
    pub index: u32,
    pub crop: Option<(u32, u32, u32, u32)>,
    /// Saved at half the size (2x2 pixels averaged).
    pub half: bool,
}

/// F10 (the window): the next 60 presented frames saved at half size as `f10_<time>_NNN.png` in
/// the run directory, to show a glitch as it happens.
pub fn burst_hotkey() {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let name = format!("f10_{secs}");
    crate::info!("F10: the next 60 frames saved at half size as {name}_NNN.png in the run directory");
    *BURST.lock() = Some(Burst { name, left: 60, index: 0, crop: None, half: true });
}

/// An RGBA8 frame at half its size (each 2x2 block averaged; an odd last row or column dropped).
pub(crate) fn half_rgba(rgba: &[u8], w: u32, h: u32) -> (Vec<u8>, u32, u32) {
    let (hw, hh) = (w / 2, h / 2);
    let mut out = Vec::with_capacity((hw * hh * 4) as usize);
    for y in 0..hh {
        let (r0, r1) = (((2 * y) * w * 4) as usize, ((2 * y + 1) * w * 4) as usize);
        for x in 0..hw as usize {
            for c in 0..4 {
                let s = rgba[r0 + 8 * x + c] as u32 + rgba[r0 + 8 * x + 4 + c] as u32 + rgba[r1 + 8 * x + c] as u32 + rgba[r1 + 8 * x + 4 + c] as u32;
                out.push(((s + 2) / 4) as u8);
            }
        }
    }
    (out, hw, hh)
}
pub static BURST: Mutex<Option<Burst>> = Mutex::new(None);

/// A crop of an RGBA8 frame (clamped to it).
pub(crate) fn crop_rgba(rgba: &[u8], w: u32, h: u32, c: (u32, u32, u32, u32)) -> (Vec<u8>, u32, u32) {
    let (x, y) = (c.0.min(w), c.1.min(h));
    let (cw, ch) = (c.2.min(w - x), c.3.min(h - y));
    let mut out = Vec::with_capacity((cw * ch * 4) as usize);
    for row in y..y + ch {
        let a = ((row * w + x) * 4) as usize;
        out.extend_from_slice(&rgba[a..a + (cw * 4) as usize]);
    }
    (out, cw, ch)
}

/// Waits for the pictures still being written.
pub fn wait_shots() {
    crate::render::present::wait_files();
}

fn maybe_screenshot(b: &DisplayBuffer, flip: u64) {
    let mut requested = SHOT_REQUEST.lock().take();
    let mut crop = None;
    let mut half = false;
    if requested.is_none() {
        let mut g = BURST.lock();
        if let Some(b) = g.as_mut() {
            requested = Some(format!("{}_{:03}", b.name, b.index));
            crop = b.crop;
            half = b.half;
            b.index += 1;
            b.left = b.left.saturating_sub(1);
            if b.left == 0 {
                *g = None;
            }
        }
    }
    let listed = std::env::var("DS_SCREENSHOT").is_ok_and(|list| list.split([',', '+']).any(|s| s.trim().parse::<u64>().ok() == Some(flip)));
    if requested.is_none() && !listed {
        return;
    }
    if let Some(dir) = crate::run_dir() {
        let name = match &requested {
            Some(n) if !n.is_empty() => format!("{n}.png"),
            _ => format!("screenshot-{flip}.png"),
        };
        crate::render::present::shot(b.addr, dir.join(name), crop, half, flip);
    }
}

#[cfg(test)]
mod seats {
    use super::Seat;

    /// An engine that takes `takes` refreshes for each frame, two of them under way at once, under a limit of one frame every `pace` refreshes: when each was shown, and how many at a refresh.
    fn play(takes: impl Fn(usize) -> f64, pace: f64) -> (Vec<f64>, usize) {
        let (mut shown, mut on, mut done, mut seat) = (vec![0.0f64], 0, 0.0f64, Seat::after(0.0, true, 0.0, pace));
        for k in 1..600 {
            // (The engine begins a frame once the one before the last is shown.)
            done = f64::max(done, if k > 1 { shown[k - 2] } else { 0.0 }) + takes(k);
            let at = done.max(seat.at);
            let tick = seat.on && at == seat.at;
            on += tick as usize;
            shown.push(at);
            seat = Seat::after(at, tick, seat.line, pace);
        }
        (shown, on)
    }
    fn mean(shown: &[f64]) -> f64 {
        (shown[shown.len() - 1] - shown[100]) / (shown.len() - 101) as f64
    }

    #[test]
    fn frames_in_time_stand_at_the_refreshes_and_keep_the_limit() {
        for (takes, pace) in [(0.8, 1.0), (0.99, 1.0), (1.5, 2.0), (2.0, 2.75), (1.0, 1.375), (3.0, 5.508)] {
            let (shown, on) = play(|_| takes, pace);
            assert_eq!(on, shown.len() - 1, "{takes} under {pace}");
            assert!((mean(&shown) - pace).abs() < 0.01, "{takes} under {pace}: {}", mean(&shown));
        }
    }

    #[test]
    fn a_frame_that_is_late_isnt_held_for_the_next_refresh() {
        // (60 Hz and frames of 18 ms: 55 a second, not 30. 165 Hz and frames of 10 ms: 100, not 82.)
        for (takes, pace) in [(1.08, 1.0), (1.65, 1.0), (1.3, 1.0), (2.9, 2.75), (1.05, 1.0)] {
            let m = mean(&play(|_| takes, pace).0);
            assert!(m >= takes - 0.01 && m <= takes + 0.12, "{takes} under {pace}: {m}");
        }
    }

    #[test]
    fn after_one_late_frame_the_others_find_the_refreshes_again() {
        for late in [1.1, 1.3, 1.5, 1.7, 2.2, 5.45] {
            for pace in [1.0, 2.0, 2.75] {
                let (shown, _) = play(|k| if k == 200 { 2.0 * pace + late } else { 0.7 * pace }, pace);
                assert!(shown[210..].iter().all(|x| x.fract() == 0.0), "{late} under {pace}: {:?}", &shown[198..212]);
                assert!(shown.windows(2).all(|w| w[1] - w[0] >= pace.floor() - 0.15), "{late} under {pace}");
                assert!(mean(&shown) >= pace - 0.01);
            }
        }
    }
}
