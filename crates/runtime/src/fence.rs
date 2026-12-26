//! A fence round the frames' memory (tests only, `DS_FRAME_FENCE=<arenas>`: 1 the small pieces, 2 the large ones, 3 both).
//!
//! The engine takes what lasts a frame or two from arenas in pieces (8 KiB, 1 MiB), each under the tag of its frame, and gives a tag's pieces back all at once at a frame's end (0xb26030), whoever
//! may still be at them. With the fence a piece can't be touched from that moment until it is handed out again, so whatever still reads or writes there stops at that very instruction,
//! named by the report of the crash. What happens without it depends on who gets the piece next: mostly nothing, now and then a pointer in the middle of nowhere. (Such a crash:
//! run 20261225-235944, three workers at once, as a saved game was loaded beside three other games.)
//!
//! `DS_FRAME_TURN=<microseconds>`: the other way it could come about. At a frame's end the engine empties what every worker still had of a frame's memory (0x811860, a place for each, no lock): a job
//! that takes memory at that very moment (0x811f60) writes its worker's place back as it was, and that worker goes on taking from a piece that was given back and soon is somebody else's. Each
//! such moment is held open for that long here, and whatever job takes memory meanwhile is named, with the functions it came from.

use crate::own::own;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, VirtualProtect};

own! {
    small(also): 0x7fcb50, fn(u64, u64, u64, u64, u64, u64) -> u64, small;
    small_back(also): 0x7fcd50, fn(u64, u64) -> u64, small_back;
    large(also): 0x7fe350, fn(u64, u64, u64, u64, u64, u64) -> u64, large;
    large_back(also): 0x7fe540, fn(u64, u64) -> u64, large_back;
    turn(also): 0x811860, fn(u64), turn;
    take(also): 0x811f60, fn(u64, u64, u32) -> u64, take;
}

/// How long the turn of a frame's memory is held open, in microseconds (0: as ever).
pub fn held() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_FRAME_TURN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}
/// Which of the frames' memories is being turned over. How many turns there were, and how often something was taken meanwhile.
static TURNING: AtomicU64 = AtomicU64::new(0);
static TURNS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static SAID: Mutex<Vec<Vec<u64>>> = Mutex::new(Vec::new());

/// The frames' own memories among all that are turned over that way (hundreds of small ones a frame): those the main thread turns over at a frame's end (0xb26030). Each is asked about once.
static FRAMES: Mutex<Option<HashMap<u64, (bool, u32)>>> = Mutex::new(None);
fn of_a_frame(memory: u64) -> bool {
    // (Asked about three times: one of the small ones may have lain there before.)
    if let Some(x) = FRAMES.lock().get_or_insert_default().get(&memory).filter(|x| x.0 || x.1 > 2) {
        return x.0;
    }
    let is = crate::jobtrace::callers().iter().any(|a| (0xb2_6030..0xb2_6362).contains(a));
    if is {
        crate::info!("fence: a frame's memory at {memory:#x}");
    }
    let mut g = FRAMES.lock();
    let x = g.get_or_insert_default().entry(memory).or_default();
    (x.0, x.1) = (is, x.1 + 1);
    is
}

extern "sysv64" fn turn(memory: u64) {
    let Some(f) = own::turn() else { return };
    if held() == 0 || !of_a_frame(memory) {
        return f(memory);
    }
    TURNS[0].fetch_add(1, Relaxed);
    let t = std::time::Instant::now();
    TURNING.store(memory, std::sync::atomic::Ordering::SeqCst);
    f(memory);
    while t.elapsed().as_micros() < held() as u128 {
        std::hint::spin_loop();
    }
    TURNING.store(0, std::sync::atomic::Ordering::SeqCst);
}
extern "sysv64" fn take(memory: u64, size: u64, align: u32) -> u64 {
    let before = TURNING.load(std::sync::atomic::Ordering::SeqCst) == memory;
    let at = own::take().map_or(0, |f| f(memory, size, align));
    if held() != 0 && (before || TURNING.load(std::sync::atomic::Ordering::SeqCst) == memory) {
        TURNS[1].fetch_add(1, Relaxed);
        let l = crate::jobtrace::callers().to_vec();
        let mut g = SAID.lock();
        if g.len() < 60 && !g.contains(&l) {
            crate::info!(
                "fence: {size:#x} bytes of the frame's memory at {:#x} (eboot+{:#x}) were taken while it was turned over, by {}: {}",
                memory,
                memory.wrapping_sub(crate::own::base()),
                crate::log::thread_name(),
                l.iter().take_while(|a| **a != 0).map(|a| format!("{a:x}")).collect::<Vec<_>>().join(" ")
            );
            g.push(l);
        }
    }
    at
}

pub fn wanted() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_FRAME_FENCE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// What each tag of each arena has: where and how large.
type Pieces = HashMap<(u64, u64), Vec<(u64, u64)>>;
static OUT: Mutex<Option<Pieces>> = Mutex::new(None);
/// Pieces behind the fence: where, how large, the protection they had.
static SHUT: Mutex<Option<HashMap<u64, (u64, u32)>>> = Mutex::new(None);
/// Pieces handed out, given back, reads of ours let through.
static DID: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn protect(a: u64, n: u64, to: u32) -> u32 {
    let mut old = 0;
    // SAFETY: whole pages of the game's memory (the pieces are 8 KiB at least), changed back before anybody is given them.
    unsafe { VirtualProtect(a as *const _, n as usize, to, &mut old) };
    old
}

fn out(arena: u64, tag: u64, at: u64, size: u64) -> u64 {
    if at == 0 {
        return 0;
    }
    DID[0].fetch_add(1, Relaxed);
    let mut open = Vec::new();
    // (Held until the pages are open: `pass` must not find them half way.)
    let mut g = SHUT.lock();
    if let Some(m) = g.as_mut() {
        // (What is handed out may be several pieces that came back one by one, or a part of one.)
        let l: Vec<u64> = m.iter().filter(|(a, s)| **a < at + size && **a + s.0 > at).map(|x| *x.0).collect();
        for a in l {
            let (n, was) = m.remove(&a).unwrap();
            open.push((a, n, was));
            // (Its parts outside stay shut.)
            if a < at {
                m.insert(a, (at - a, was));
            }
            if a + n > at + size {
                m.insert(at + size, (a + n - at - size, was));
            }
        }
    }
    for (a, n, was) in open {
        let (from, to) = (a.max(at), (a + n).min(at + size));
        protect(from, to - from, was);
    }
    drop(g);
    OUT.lock().get_or_insert_default().entry((arena, tag)).or_default().push((at, size));
    at
}

fn back(arena: u64, tag: u64) {
    let l = OUT.lock().get_or_insert_default().remove(&(arena, tag)).unwrap_or_default();
    DID[1].fetch_add(l.len() as u64, Relaxed);
    let mut g = SHUT.lock();
    for (a, n) in l {
        let was = protect(a, n, PAGE_NOACCESS);
        if was != PAGE_NOACCESS && was != 0 {
            g.get_or_insert_default().insert(a, (n, was));
        }
    }
}

extern "sysv64" fn small(arena: u64, who: u64, size: u64, align: u64, tag: u64, info: u64) -> u64 {
    let at = own::small().map_or(0, |f| f(arena, who, size, align, tag, info));
    if wanted() & 1 != 0 { out(arena, tag, at, size) } else { at }
}
extern "sysv64" fn small_back(arena: u64, tag: u64) -> u64 {
    if wanted() & 1 != 0 {
        back(arena, tag);
    }
    own::small_back().map_or(0, |f| f(arena, tag))
}
extern "sysv64" fn large(arena: u64, who: u64, size: u64, align: u64, tag: u64, info: u64) -> u64 {
    let at = own::large().map_or(0, |f| f(arena, who, size, align, tag, info));
    if wanted() & 2 != 0 { out(arena, tag, at, size) } else { at }
}
extern "sysv64" fn large_back(arena: u64, tag: u64) -> u64 {
    if wanted() & 2 != 0 {
        back(arena, tag);
    }
    own::large_back().map_or(0, |f| f(arena, tag))
}

/// Whether [a, ..) lies behind the fence (for a crash's report): since when is told by nobody, but whose it was.
pub fn shut(a: u64) -> bool {
    SHUT.try_lock().is_some_and(|g| g.as_ref().is_some_and(|m| m.iter().any(|(b, s)| (*b..*b + s.0).contains(&a))))
}

/// A read of ours behind the fence (the search for the menus' elements goes through all of the game's memory, whoever has it, and changes nothing): that page can be read from now on, and the read goes
/// on. Everything else there ends the run.
pub fn pass(a: u64, write: bool, ours: bool) -> bool {
    if write || !ours || wanted() == 0 {
        return false;
    }
    let g = SHUT.lock();
    if !g.as_ref().is_some_and(|m| m.iter().any(|(b, s)| (*b..*b + s.0).contains(&a))) {
        // (Handed out again since the read was stopped: it goes on.)
        return crate::mem::readable(a, 1);
    }
    if DID[2].fetch_add(1, Relaxed) < 40 {
        crate::info!("fence: {a:#x}, given back by the engine, is read by the port's thread {}", crate::log::thread_name());
    }
    protect(a & !0xFFF, 0x1000, windows_sys::Win32::System::Memory::PAGE_READONLY);
    true
}

pub fn status() -> String {
    if held() != 0 {
        return format!("    the frames' memory was turned over {} times, held open for {} us each, and {} times something was taken meanwhile\n", TURNS[0].load(Relaxed), held(), TURNS[1].load(Relaxed));
    }
    if wanted() == 0 {
        return String::new();
    }
    format!("    the frames' memory has a fence: {} pieces handed out, {} given back\n", DID[0].load(Relaxed), DID[1].load(Relaxed))
}
