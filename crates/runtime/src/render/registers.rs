//! The library's lists of registers, straight into the renderer's list of commands.
//!
//! Sony's library gathers the registers the engine sets between two draws in lists in memory (three of them: the context's, SH, uconfig), names each by one command in the buffer, and raises that
//! command's count with every few that come (0x1d182f0, 0x1d18460, 0x1d185d0). A draw binds its programs so (0x1d108a0: 34 registers worked out from the two programs, then each one's own), and
//! the engine's states come through the same three. That made 53,000 changes a frame to commands already kept (`agc::tape::patch`), and all of it was read back from the game's memory at the
//! submission: half of the time of every pass's job, and of the job that hands the frame over (world 1-1, 2026-12-25). Ours keep the registers in the list of commands as they come, in a command
//! of their own.
//!
//! **What is the same and what isn't**: on the console a list's registers are there from its command on, whenever they were added. Here they are where they were added. Between the two lie only
//! commands of the same draw (a list is closed behind each, 0x1d18770), and none sets a register a list sets as well (`DS_REGISTERS=check` looks).

use agc::tape::{self, Op, Space, Span};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

/// `DS_REGISTERS`: 1 ours, 0 the library's own way, 2 ours with a look at what lies between (`check`).
static HOW: AtomicU8 = AtomicU8::new(9);

fn how() -> u8 {
    match HOW.load(Relaxed) {
        9 => {
            let v = match std::env::var("DS_REGISTERS").unwrap_or_default().trim() {
                "0" => 0,
                "check" => 2,
                _ => 1,
            };
            HOW.store(v, Relaxed);
            v
        }
        v => v,
    }
}

/// The control command `registers <0|1|check>`, to compare in one run.
pub fn choose(v: &str) {
    HOW.store(match v { "0" => 0, "check" => 2, _ => 1 }, Relaxed);
}

/// Puts `words` behind what the command buffer of the library's lists `lists` holds. (Two words of the buffer give the entry its place. Nobody reads them: they stay as they are.)
#[inline]
fn put(lists: u64, op: Op, words: &[u32]) {
    // SAFETY: the engine's own record of its lists, which begins with the command buffer.
    let cb = unsafe { std::ptr::read(lists as *const u64) };
    let at = crate::hle::libs::agc::alloc_dw(cb, 2);
    if at != 0 {
        tape::put(cb, at, 2, op, words);
    }
}

/// Where the lists' records keep the command they are at.
fn list(space: Space) -> u64 {
    match space {
        Space::Sh => 0x10,
        Space::Context => 0x20,
        _ => 0x30,
    }
}

#[inline]
fn append(lists: u64, pairs: *const u32, n: u32, space: Space) -> u64 {
    if n != 0 {
        // SAFETY: the caller's pairs, as the library's own would copy them.
        let words = unsafe { std::slice::from_raw_parts(pairs, 2 * n as usize) };
        if how() == 2 {
            check(lists, space, words);
        }
        put(lists, Op::Regs { space, words: Span::default() }, words);
    }
    lists
}

extern "sysv64" fn context(lists: u64, pairs: *const u32, n: u32) -> u64 {
    if let (0, Some(f)) = (how(), own::context()) { f(lists, pairs, n) } else { append(lists, pairs, n, Space::Context) }
}
extern "sysv64" fn sh(lists: u64, pairs: *const u32, n: u32) -> u64 {
    if let (0, Some(f)) = (how(), own::sh()) { f(lists, pairs, n) } else { append(lists, pairs, n, Space::Sh) }
}
extern "sysv64" fn uconfig(lists: u64, pairs: *const u32, n: u32) -> u64 {
    if let (0, Some(f)) = (how(), own::uconfig()) { f(lists, pairs, n) } else { append(lists, pairs, n, Space::Uconfig) }
}

/// Where a program's object keeps its context and SH registers, and how many of each.
const OBJECT: [(u64, u64); 2] = [(0x18, 0x5B), (0x20, 0x5C)];

/// One program's registers of one kind, as pairs.
#[inline]
fn of(object: u64, kind: usize) -> &'static [u32] {
    if object == 0 {
        return &[];
    }
    // SAFETY: a program's object of the engine's, which the library reads just so.
    unsafe {
        let n = std::ptr::read((object + OBJECT[kind].1) as *const u8) as usize;
        if n == 0 { &[] } else { std::slice::from_raw_parts(std::ptr::read((object + OBJECT[kind].0) as *const u64) as *const u32, 2 * n) }
    }
}

/// The registers a set of programs is bound with (`Op::Bound`'s words), and what they were made of.
#[derive(Default)]
struct Bound {
    programs: [u64; 3],
    prim: u32,
    words: &'static [u32],
    /// Where in `words` each program's own lie: the context's, the SH ones.
    own: [[(u32, u32); 2]; 3],
}

impl Bound {
    /// Whether it still is what the programs' objects say (one may have made way for another).
    fn holds(&self) -> bool {
        self.programs.iter().zip(&self.own).all(|(&p, o)| (0..2).all(|k| of(p, k) == &self.words[o[k].0 as usize..o[k].1 as usize]))
    }
}

/// Each thread's sets of programs, by a number made of their addresses. (Of 512 places two hundred a frame made way for each other, of 2,048 a hundred, 2026-12-25.)
const SETS: usize = 8192;
thread_local! {
    static KNOWN: RefCell<Vec<Option<Box<Bound>>>> = const { RefCell::new(Vec::new()) };
}
/// Sets worked out so far: each one's number.
static MADE: AtomicU64 = AtomicU64::new(0);

/// 0x1d108a0: binds the programs of a draw: hull (or none), geometry, pixel (or none), and what the draw draws.
extern "sysv64" fn bind(ctx: u64, hs: u64, gs: u64, ps: u64, prim: u32) -> u64 {
    let Some(theirs) = own::bind() else { return ctx };
    if how() == 0 || gs == 0 {
        return theirs(ctx, hs, gs, ps, prim);
    }
    let base = crate::own::base();
    // SAFETY: functions of the library's by their address: 0x1d18200 works out the registers the programs share, 0x1d0ed60 tells the binder of the new programs.
    let (share, told) = unsafe {
        (
            std::mem::transmute::<u64, extern "sysv64" fn(*mut u32, *mut u32, u64, u64, u64, u32) -> u64>(base + 0x1d18200),
            std::mem::transmute::<u64, extern "sysv64" fn(u64, u64, u64, u64)>(base + 0x1d0ed60),
        )
    };
    let lists = ctx + 0x1f8;
    let key = (gs >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (ps >> 4).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ (hs >> 4) ^ (prim as u64) << 40;
    let at = (key >> 32 ^ key) as usize % SETS;
    KNOWN.with(|k| {
        let mut g = k.borrow_mut();
        if g.is_empty() {
            g.resize_with(SETS, || None);
        }
        if !g[at].as_ref().is_some_and(|b| b.programs == [hs, gs, ps] && b.prim == prim && b.holds()) {
            // (Two more words each: the library's own buffers for them are that much larger.)
            let (mut cx, mut uc) = ([0u32; 0x22 * 2], [0u32; 6]);
            share(cx.as_mut_ptr(), uc.as_mut_ptr(), hs, gs, ps, prim);
            let mut b = Bound { programs: [hs, gs, ps], prim, ..Default::default() };
            let mut w = vec![0; tape::BOUND];
            w.extend_from_slice(&cx);
            for (p, o) in [hs, gs, ps].into_iter().zip(&mut b.own) {
                let from = w.len() as u32;
                w.extend_from_slice(of(p, 0));
                o[0] = (from, w.len() as u32);
            }
            if ps == 0 {
                // (Without a pixel program the library sets two registers in its place, from two constants of its own.)
                // SAFETY: the program's own data.
                w.extend((0..2).flat_map(|k| unsafe { std::ptr::read_unaligned((base + [0x278_3068, 0x278_2ff8][k]) as *const [u32; 2]) }));
            }
            let uconfig = w.len();
            w.extend_from_slice(&uc);
            let from = w.len();
            for (p, o) in [hs, gs, ps].into_iter().zip(&mut b.own) {
                let from = w.len() as u32;
                w.extend_from_slice(of(p, 1));
                o[1] = (from, w.len() as u32);
            }
            MADE.fetch_add(1, Relaxed);
            b.words = tape::bound_set(&w[tape::BOUND..uconfig], &w[uconfig..from], &w[from..]);
            g[at] = Some(Box::new(b));
        }
        let b = g[at].as_ref().unwrap();
        if how() == 2 {
            if let Some((_, l)) = tape::bound(b.words) {
                [Space::Context, Space::Uconfig, Space::Sh].into_iter().zip(l).for_each(|(s, w)| check(lists, s, w));
            }
        }
        put(lists, Op::Bound(b.words), &[]);
    });
    told(ctx + 0x38, hs, gs, ps);
    ctx
}

/// `DS_REGISTERS=check`: whether a command since the last draw set one of these registers by itself (on the console that one counts, here the list's).
#[cold]
fn check(lists: u64, space: Space, words: &[u32]) {
    static SEEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let _ = list(space);
    SEEN[0].fetch_add(1, Relaxed);
    let over = tape::since_draw(&mut |e, w| match e.op {
        Op::Set { space: s, reg, .. } if s == space => words.chunks_exact(2).find(|p| (reg..reg + w.len().max(1) as u32).contains(&(p[0] & 0xFFFF))).map(|p| p[0] & 0xFFFF),
        Op::ClearState | Op::Private { op: tape::CONTEXT_STATE, .. } if space == Space::Context => Some(u32::MAX),
        _ => None,
    });
    if let Some(r) = over {
        let n = SEEN[1].fetch_add(1, Relaxed) + 1;
        if n <= 40 || n.is_power_of_two() {
            crate::warn!("render: registers: {space:?} register {r:#x} set by a command since the last draw and by a list too ({n} of {} looks), at {lists:#x}, for {}", SEEN[0].load(Relaxed), crate::exception::current_guest_frames(8).join(" <- "));
        }
    }
}

crate::own::own! {
    bind (also): 0x1d108a0, fn(u64, u64, u64, u64, u32) -> u64, bind;
    context (also): 0x1d182f0, fn(u64, *const u32, u32) -> u64, context;
    sh (also): 0x1d18460, fn(u64, *const u32, u32) -> u64, sh;
    uconfig (also): 0x1d185d0, fn(u64, *const u32, u32) -> u64, uconfig;
}

pub fn status() -> String {
    format!("    render: registers: {} sets of programs worked out\n", MADE.load(Relaxed))
}
