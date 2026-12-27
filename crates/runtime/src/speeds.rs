//! Finding what goes by the frame instead of by time (tests only).
//!
//! `pretend <n>` on the control channel tells the game that its frames last exactly 1/n s, however long they really take (0: as measured), so that any rate can be looked at
//! without reaching it. `pretend steps [low] [high]` follows every number in the game's own memory (nearly all of it may be seen by the card too) and the program's variables: what grows
//! steadily over a second of the game's time at the low rate is followed over a second at the high one. What goes by time moves as far at both, what goes by the frame
//! high / low times as far. `steps.txt` in the run's folder: each of those, where it lies, and the class of the object it is in, as far as its table of functions tells.
//! (After two other ports of the owner's, their `steps.rs` and `bytime.rs`.)

use parking_lot::Mutex;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

static PRETEND: AtomicU32 = AtomicU32::new(0);

/// How long the frames are that the game is told of, one after another.
#[derive(Clone, Debug, PartialEq)]
pub enum Lengths {
    /// All 1/n s.
    Even(u32),
    /// 1/n s each, in turns.
    Turns(Vec<u32>),
    /// From 1/450 to 1/25 s without any order, as on a PC that other programs hold up, the same ones each time.
    Rough,
}
impl Lengths {
    /// `165`, `90/300`, `rough`.
    pub fn parse(s: &str) -> Option<Lengths> {
        if s == "rough" {
            return Some(Lengths::Rough);
        }
        let l: Vec<u32> = s.split('/').map(|v| v.parse().ok().filter(|n| (5..=2000).contains(n))).collect::<Option<_>>()?;
        Some(if l.len() == 1 { Lengths::Even(l[0]) } else { Lengths::Turns(l) })
    }
    /// The `k`th frame's, in seconds.
    pub fn at(&self, k: u64) -> f64 {
        match self {
            Lengths::Even(n) => 1.0 / *n as f64,
            Lengths::Turns(l) => 1.0 / l[k as usize % l.len()] as f64,
            Lengths::Rough => {
                // (Numbers mixed from the frame's own; their logarithms lie evenly.)
                let mut z = k.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                let u = ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64;
                (1.0 / 450.0) * 18f64.powf(u)
            }
        }
    }
    /// For a file's name.
    pub fn name(&self) -> String {
        self.to_string().replace('/', "_")
    }
}
impl std::fmt::Display for Lengths {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Lengths::Even(n) => write!(f, "{n}"),
            Lengths::Turns(l) => f.write_str(&l.iter().map(|n| n.to_string()).collect::<Vec<_>>().join("/")),
            Lengths::Rough => f.write_str("rough"),
        }
    }
}

/// The lengths under way and how many frames of them there were (a scene's, or `pretend 90/300`).
static LENGTHS: Mutex<Option<(Lengths, u64)>> = Mutex::new(None);
pub fn lengths(l: Option<Lengths>) {
    *LENGTHS.lock() = l.map(|l| (l, 0));
}

pub fn pretend(n: u32) {
    PRETEND.store(n, Relaxed);
    crate::info!("speeds: {}", if n == 0 { "the frames last as long as they take".into() } else { format!("the game is told its frames last 1/{n} s") });
}

/// What the game is told of the length of the frame that begins, in seconds. (Asked once a frame.)
pub fn told() -> Option<f64> {
    if let Some((l, k)) = LENGTHS.lock().as_mut() {
        *k += 1;
        return Some(l.at(*k - 1));
    }
    match PRETEND.load(Relaxed) {
        0 => None,
        n => Some(1.0 / n as f64),
    }
}

/// So much of memory at a time (a copy of it is held for half a second of the game's), frames to settle after the rate changed, threads that look.
const PART: u64 = 512 << 20;
const SETTLE: u32 = 24;
const THREADS: usize = 6;

/// A number that grew steadily: where, its value at the first look, whether it is a whole number, how much in a second at the low rate.
struct Grew {
    at: u64,
    first: f64,
    whole: bool,
    low: f64,
    looks: [f64; 3],
}

struct Search {
    rates: [u32; 2],
    before: u32,
    /// The parts still to be looked at; the one under way.
    left: Vec<Vec<(u64, u64)>>,
    part: Vec<(u64, u64)>,
    /// Frames since the rate changed, and which rate.
    frame: u32,
    high: bool,
    copy: Vec<Vec<u32>>,
    grew: Vec<Grew>,
    done: Vec<(Grew, f64)>,
    /// Numbers that kept time.
    kept: u64,
    bytes: u64,
}
static SEARCH: Mutex<Option<Search>> = Mutex::new(None);

/// The game's memory that its processor code writes, and its variables.
fn ranges() -> Vec<(u64, u64)> {
    const CPU_WRITE: u32 = 2;
    let l: Vec<(u64, u64)> = {
        let m = crate::mem::MEM.lock();
        let mut kinds: std::collections::BTreeMap<String, (u64, u32)> = Default::default();
        for v in m.vmas.values() {
            let e = kinds.entry(format!("{:?} prot {:#x} type {}", v.kind, v.prot, v.mtype)).or_default();
            (e.0, e.1) = (e.0 + v.size, e.1 + 1);
        }
        kinds.iter().for_each(|(k, (b, n))| crate::info!("speeds: memory {k}: {} MiB in {n}", b >> 20));
        m.vmas.values().filter(|v| v.prot & CPU_WRITE != 0 && !matches!(v.kind, crate::mem::VmaKind::Internal | crate::mem::VmaKind::Reserved)).map(|v| (v.start, v.start + v.size)).collect()
    };
    l.into_iter().flat_map(|(a, b)| there(a, b)).collect()
}

/// What of a range can be read now.
fn there(lo: u64, hi: u64) -> Vec<(u64, u64)> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    let (mut out, mut a) = (Vec::new(), lo);
    while a < hi {
        // SAFETY: a query, nothing of it read.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(a as *const _, &mut m, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let end = (m.BaseAddress as u64 + m.RegionSize as u64).min(hi);
        if m.State == MEM_COMMIT && m.Protect != 0 && m.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0 {
            out.push((a, end));
        }
        a = end;
    }
    out
}

fn read(a: u64) -> u32 {
    // SAFETY: found readable just now; the game may change it meanwhile, which is what is measured.
    unsafe { std::ptr::read_volatile(a as *const u32) }
}

/// Whether a number changed steadily: two changes alike, not too small.
fn steady(v: [f64; 3]) -> Option<f64> {
    let (a, b) = (v[1] - v[0], v[2] - v[1]);
    (v.iter().all(|x| x.is_finite() && x.abs() < 1e7) && a.abs() > 1e-4 && (a - b).abs() <= 0.12 * a.abs()).then_some(a + b)
}

pub fn search(low: u32, high: u32) {
    let l = ranges();
    let bytes = l.iter().map(|r| r.1 - r.0).sum();
    let mut left: Vec<Vec<(u64, u64)>> = vec![Vec::new()];
    let mut room = PART;
    for (mut a, b) in l {
        while a < b {
            let n = (b - a).min(room);
            left.last_mut().unwrap().push((a, a + n));
            (a, room) = (a + n, room - n);
            if room == 0 {
                left.push(Vec::new());
                room = PART;
            }
        }
    }
    left.retain(|p| !p.is_empty());
    crate::info!("speeds: {} MiB in {} parts are looked through for what goes by the frame, at {low} and at {high} frames a second", bytes >> 20, left.len());
    let part = left.remove(0);
    let before = PRETEND.swap(low, Relaxed);
    *SEARCH.lock() = Some(Search { rates: [low.max(2), high.max(2)], before, left, part, frame: 0, high: false, copy: Vec::new(), grew: Vec::new(), done: Vec::new(), kept: 0, bytes });
}

/// Pieces of a part for the threads.
fn pieces(part: &[(u64, u64)]) -> Vec<(u64, u64)> {
    part.iter().flat_map(|&(a, b)| (0..(b - a).div_ceil(1 << 22)).map(move |k| (a + (k << 22), (a + ((k + 1) << 22)).min(b)))).collect()
}

fn all_at_once<T: Send, R: Send>(l: Vec<T>, f: impl Fn(T) -> R + Sync) -> Vec<R> {
    let n = l.len();
    let (work, out) = (Mutex::new(l.into_iter().enumerate().collect::<Vec<_>>()), Mutex::new((0..n).map(|_| None).collect::<Vec<Option<R>>>()));
    std::thread::scope(|s| {
        for _ in 0..THREADS {
            s.spawn(|| {
                loop {
                    let Some((k, x)) = work.lock().pop() else { return };
                    let r = f(x);
                    out.lock()[k] = Some(r);
                }
            });
        }
    });
    out.into_inner().into_iter().flatten().collect()
}

/// Once a frame, behind the frame's step.
pub fn frame() {
    let mut g = SEARCH.lock();
    let Some(s) = g.as_mut() else { return };
    s.frame += 1;
    let n = s.rates[s.high as usize];
    let at = [SETTLE, SETTLE + n / 2, SETTLE + n / 2 * 2];
    let Some(k) = at.iter().position(|a| *a == s.frame) else { return };
    match (s.high, k) {
        (false, 0) => {
            s.copy = all_at_once(pieces(&s.part), |(a, b)| {
                if there(a, b) != [(a, b)] {
                    return Vec::new();
                }
                (a..b).step_by(4).map(read).collect()
            });
        }
        (false, 1) => {
            let l: Vec<_> = pieces(&s.part).into_iter().zip(std::mem::take(&mut s.copy)).collect();
            s.grew = all_at_once(l, |((a, b), old)| {
                let mut out = Vec::new();
                if old.is_empty() || there(a, b) != [(a, b)] {
                    return out;
                }
                for (i, o) in old.iter().enumerate() {
                    let v = read(a + 4 * i as u64);
                    if v == *o {
                        continue;
                    }
                    let (x, y) = (f32::from_bits(*o) as f64, f32::from_bits(v) as f64);
                    let plain = |x: f64| x.is_finite() && x.abs() < 1e7 && (x == 0.0 || x.abs() > 1e-5);
                    if plain(x) && plain(y) && (y - x).abs() > 1e-4 {
                        out.push(Grew { at: a + 4 * i as u64, first: x, whole: false, low: 0.0, looks: [x, y, 0.0] });
                    } else if (1..4096).contains(&(v as i32 as i64 - *o as i32 as i64).abs()) && (*o as i32).abs() < 1 << 24 {
                        out.push(Grew { at: a + 4 * i as u64, first: *o as i32 as f64, whole: true, low: 0.0, looks: [*o as i32 as f64, v as i32 as f64, 0.0] });
                    }
                }
                out
            }).into_iter().flatten().collect();
        }
        (false, _) => {
            s.grew = std::mem::take(&mut s.grew).into_iter().filter_map(|mut c| {
                c.looks[2] = value(&c)?;
                c.low = steady(c.looks)?;
                Some(c)
            }).collect();
            (s.high, s.frame) = (true, 0);
            PRETEND.store(s.rates[1], Relaxed);
        }
        (true, k) => {
            for c in &mut s.grew {
                c.looks[k] = value(c).unwrap_or(f64::NAN);
            }
            if k < 2 {
                return;
            }
            for c in std::mem::take(&mut s.grew) {
                let Some(high) = steady(c.looks) else { continue };
                if (high / c.low - 1.0).abs() < 0.08 { s.kept += 1 } else { s.done.push((c, high)) }
            }
            if s.left.is_empty() {
                PRETEND.store(s.before, Relaxed);
                let s = g.take().unwrap();
                drop(g);
                written(&s);
                return;
            }
            s.part = s.left.remove(0);
            (s.high, s.frame) = (false, 0);
            PRETEND.store(s.rates[0], Relaxed);
        }
    }
}

/// A number's value now (None: its memory is gone).
fn value(c: &Grew) -> Option<f64> {
    let v = crate::mem::readable(c.at, 4).then(|| read(c.at))?;
    Some(if c.whole { v as i32 as f64 } else { f32::from_bits(v) as f64 })
}

/// The object a number lies in: its table of functions (in the program) and how far behind that pointer the number is.
fn object(at: u64, program: (u64, u64)) -> Option<(u64, u64)> {
    let (base, end) = program;
    (0..0x400u64).map(|k| (at & !7) - 8 * k).take_while(|a| crate::mem::readable(*a, 8)).find_map(|a| {
        let v = read(a) as u64 | (read(a + 4) as u64) << 32;
        let inside = |x: u64| (base..end).contains(&x);
        (v & 7 == 0 && inside(v) && crate::mem::readable(v, 8)).then(|| read(v) as u64 | (read(v + 4) as u64) << 32).filter(|f| inside(*f) && *f < base + 0x1e7_848c).map(|_| (v - base, at - a))
    })
}

fn written(s: &Search) {
    use std::fmt::Write;
    let base = crate::gamestep::base();
    let program = (base, base + 0x300_0000);
    let by = s.rates[1] as f64 / s.rates[0] as f64;
    let mut out = format!("at {} and {} frames a second; {} MiB; {} numbers kept time; {} didn't\n# address, where, whole or not, value, in a second at the low rate, at the high, by the frame's share (1: all by the frame, 0: by time)\n", s.rates[0], s.rates[1], s.bytes >> 20, s.kept, s.done.len());
    for (c, high) in &s.done {
        let r = high / c.low;
        let share = (r - 1.0) / (by - 1.0);
        let place = if (program.0..program.1).contains(&c.at) { format!("program+{:#x}", c.at - base) } else { object(c.at, program).map_or("-".into(), |(t, o)| format!("table {t:#x} +{o:#x}")) };
        let _ = writeln!(out, "{:#x} {place} {} {:.6} {:.6} {:.6} {share:.3}", c.at, if c.whole { "whole" } else { "part" }, c.first, c.low, high);
    }
    crate::info!("speeds: {} numbers kept time, {} went otherwise (steps.txt)", s.kept, s.done.len());
    if let Some(d) = crate::run_dir() {
        let _ = std::fs::write(d.join("steps.txt"), out);
    }
}
