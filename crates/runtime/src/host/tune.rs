//! Values that can be changed while the game runs, by tests (`tune <name> <value>` on the control channel; each has a variable for the
//! start) and by the settings.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const UNSET: u64 = u64::MAX;

struct Value {
    name: &'static str,
    env: &'static str,
    default: u64,
    now: AtomicU64,
}

macro_rules! values {
    ($($(#[$doc:meta])* $name:ident = $env:literal, $default:expr;)*) => {
        #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
        #[derive(Clone, Copy)]
        enum At { $($name),* }
        static ALL: [Value; 0 $(+ { let _ = At::$name; 1 })*] = [$(Value { name: stringify!($name), env: $env, default: $default, now: AtomicU64::new(UNSET) }),*];
        $($(#[$doc])* #[inline] pub fn $name() -> u64 { get(At::$name as usize) })*
    };
}

values! {
    /// A cap on the frames shown in a second (0: none): at least 1/cap apart, on the display's grid a whole number of its refreshes
    /// (`hle::libs::videoout`). The game's time follows real time, so its speed stays.
    frame_cap = "DS_FRAME_CAP", 0;
    /// Frames as fast as they come (Frame Rate Limit's Uncapped and all limits above 60): the game's display ticks at
    /// `videoout::UNCAPPED_HZ` instead of 59.94 Hz, and the game shows a frame at every tick.
    uncapped = "DS_UNCAPPED", 0;
    /// Frames only at the display's refreshes; 0: when they are ready and the game's own rate allows them.
    flip_grid = "DS_FLIP_GRID", 1;
    /// The game's ticks this many microseconds before the refresh they are due at (0: 300 after it).
    tick_lead = "DS_TICK_LEAD", 0;
    /// A limit on the frames from outside (RivaTuner's and the like, `render::outside`) is kept as the game's own; 0: it holds the pictures as it does.
    outside = "DS_OUTSIDE", 1;
    /// Whether the display takes frames when they come (G-SYNC, FreeSync): 2 as the driver or the display's clock says (`vrr`), 1 always, 0 never.
    vrr = "DS_VRR", 2;
    /// The game's step a frame: 1 the port's, from the frames shown (`gamestep`), 0 the game's own (1/59.94 s at least, too fast above 60).
    pace_step = "DS_PACE_STEP", 1;
    /// Over how many frames that step is averaged (1 to 32).
    pace_smooth = "DS_PACE_SMOOTH", 8;
    /// The physics' step: 0 the game's (1/59.94 s), 1 the limit's time for a frame, 2 the game's step.
    pace_phys = "DS_PACE_PHYS", 1;
    /// Microseconds one of the game's job workers finds nothing before it sleeps between looks (0: the game's own polling, `jobidle`).
    job_idle = "DS_JOB_IDLE", 50;
    /// Microseconds it sleeps then.
    job_sleep = "DS_JOB_SLEEP", 200;
    /// How long idle job workers sleep while the main thread waits for its moment, us (`jobidle::quiet`; 0: as ever).
    job_quiet = "DS_JOB_QUIET", 2000;
    /// Microseconds one of them at a time looks without sleeping (0: none).
    job_watch = "DS_JOB_WATCH", 0;
    /// Out of Windows' power throttling, with a timer of 1 ms (`thread::apply_power_optout`).
    power_optout = "DS_POWER_OPTOUT", 1;
    /// Short sleeps on a timer each thread keeps; 0: one made for each.
    timer_sleep = "DS_TIMER_SLEEP", 1;
    /// The game's convolution reverb is worked out; 0: left out.
    acm_reverb = "DS_ACM_REVERB", 1;
    /// The library's plans of descriptor tables from their last use.
    plan_fast = "DS_PLAN_FAST", 1;
}

#[inline(always)]
fn get(i: usize) -> u64 {
    let v = ALL[i].now.load(Relaxed);
    if v != UNSET { v } else { first(i) }
}

/// The first look at a value: its variable, or what it is without.
#[cold]
#[inline(never)]
fn first(i: usize) -> u64 {
    let t = &ALL[i];
    let v = std::env::var(t.env).ok().and_then(|x| x.trim().parse().ok()).unwrap_or(t.default);
    t.now.store(v, Relaxed);
    v
}

/// Sets a value by its name; false: there is none.
pub fn set(name: &str, v: u64) -> bool {
    ALL.iter().find(|t| t.name == name).inspect(|t| t.now.store(v, Relaxed)).is_some()
}

/// Sets a value unless its variable is set (what a player's setting gives, which a test's variable still overrides).
pub fn set_default(name: &str, v: u64) -> bool {
    ALL.iter().find(|t| t.name == name).inspect(|t| {
        if std::env::var_os(t.env).is_none() {
            t.now.store(v, Relaxed);
        }
    }).is_some()
}

/// Their names and what they are now.
pub fn line() -> String {
    (0..ALL.len()).map(|i| format!("{} {}", ALL[i].name, get(i) as i64)).collect::<Vec<_>>().join(", ")
}

#[cfg(test)]
mod tests {
    #[test]
    fn values_are_set_by_name() {
        assert_eq!(super::frame_cap(), 0);
        assert!(super::set("frame_cap", 30) && super::frame_cap() == 30);
        assert!(super::set_default("frame_cap", 0) && super::frame_cap() == 0);
        assert!(!super::set("no such", 1));
    }
}
