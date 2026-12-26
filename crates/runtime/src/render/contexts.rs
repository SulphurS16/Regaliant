//! The memory of the engine's render contexts.
//!
//! Each of the 20 to 30 jobs that draw a frame gets a context of its own out of the frame's memory: 5 MiB for its commands and the data beside them, 8 for the larger ones, all of it at once, and nothing for
//! a context that needs more (`eboot+0x9110d0` says no, and the engine writes to address 0). In the courtyard the fullest used 389 KiB, most of them less than 64 (2026-12-26), yet the 57 of three frames
//! kept 360 MiB, in the PC's memory and again on the card (`memory`: the frame's memory has a copy there). Here they begin with a quarter or less (`first`), and one that is full goes on elsewhere (`full`):
//! another piece of the frame's memory becomes its buffer, and what is submitted from there has the commands before it in front (`agc::tape::goes_on`).
//!
//! `DS_CONTEXT_KIB=<n>`: so many KiB at first, to see them all go on elsewhere (32 is enough for that), 0 as the engine asks for them.

use crate::own::rd;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// What a context calls that is full, and the engine's answer.
const FULL: u64 = 0x9110d0;
/// The engine's stack of allocators: one put on top, and taken off again; its allocate (bytes, a note of who asks, alignment, flags).
const PUSH: u32 = 0x7f9350;
const POP: u32 = 0x7f9490;
const ALLOCATE: u32 = 0x7f9cf0;
/// Where the backend has the frame's allocator.
const FRAME: u64 = 0x3d8;

/// The backend, once it has asked for a context.
static BACKEND: AtomicU64 = AtomicU64::new(0);
/// Contexts asked for; those that went on elsewhere, how often; the most dwords one had submitted.
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

crate::own::own! {
    request (also): 0x903690, fn(u64, u64, u64, u64) -> u64, request;
    begin: 0x1d0a4d0, fn(u64, u64, u64, u64, u64) -> u64, begin;
}

/// How many bytes one begins with that the engine wants `asked` for (0: its usual).
fn first(asked: u64) -> u64 {
    static SET: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let asked = if asked == 0 { 5 << 20 } else { asked };
    match *SET.get_or_init(|| std::env::var("DS_CONTEXT_KIB").ok().and_then(|v| v.trim().parse().ok())) {
        Some(0) => asked,
        Some(n) => asked.min(n << 10),
        None if asked >= 6 << 20 => 2 << 20,
        None if asked >= 4 << 20 => 1 << 20,
        None => asked.min(512 << 10),
    }
}

/// `CRenderBackend::PerFrameRenderContexts::RequestNewRenderContext`.
extern "sysv64" fn request(of: u64, bytes: u64, more: u64, backend: u64) -> u64 {
    BACKEND.store(backend, Relaxed);
    COUNTS[0].fetch_add(1, Relaxed);
    own::request().map_or(0, |game| game(of, first(bytes), more, backend))
}

/// A command buffer begins (`sce::Agc::CommandBuffer`, in the game's own code): the object {its memory from, to, the next command, the last data, what it calls when it is full, with what, dwords kept back}.
extern "sysv64" fn begin(object: u64, memory: u64, bytes: u64, called: u64, with: u64) -> u64 {
    let base = crate::own::base();
    let (called, with) = match called {
        0 => (base + 0x1d0a510, 0),
        // (Of the engine's contexts only: its other buffers are kept for more than a frame.)
        c if c == base + FULL => (full as extern "sysv64" fn(u64, u64, u64) -> u64 as usize as u64, 0),
        c => (c, with),
    };
    lay(object, memory, bytes & !3);
    // SAFETY: the engine's object, as its own function fills it.
    unsafe {
        let p = object as *mut u64;
        p.add(4).write_unaligned(called);
        p.add(5).write_unaligned(with);
        (p.add(6) as *mut u32).write_unaligned(0);
    }
    crate::hle::libs::fiber::with_room(|| agc::tape::begins(memory, bytes & !3));
    crate::heapwho::commands(object, memory, bytes, called);
    object
}

fn lay(object: u64, memory: u64, bytes: u64) {
    // SAFETY: the engine's object.
    unsafe {
        let p = object as *mut u64;
        [memory, memory + bytes, memory, memory + bytes].into_iter().enumerate().for_each(|(k, v)| p.add(k).write_unaligned(v));
    }
}

/// A context is full: `dwords` more are wanted. It goes on in another piece of the frame's memory.
extern "sysv64" fn full(object: u64, dwords: u64, _: u64) -> u64 {
    // SAFETY: the engine's object.
    let (from, up) = unsafe { (rd::<u64>(object), rd::<u64>(object + 0x10)) };
    let bytes = ((dwords & 0xFFFF_FFFF) * 4 + (64 << 10)).next_multiple_of(64 << 10).max(first(0));
    let base = crate::own::base();
    let who = [c"contexts".as_ptr() as u64, c"full".as_ptr() as u64, 1];
    let any = [0u64, 0, 1];
    // SAFETY: the engine's own functions, called as its contexts' constructor (eboot+0x911100) calls them.
    let memory = unsafe {
        let push: extern "sysv64" fn(u64, u64) = std::mem::transmute(base + PUSH as u64);
        let pop: extern "sysv64" fn() = std::mem::transmute(base + POP as u64);
        let allocate: extern "sysv64" fn(u64, u64, u32, u32) -> u64 = std::mem::transmute(base + ALLOCATE as u64);
        push(BACKEND.load(Relaxed) + FRAME, who.as_ptr() as u64);
        let m = allocate(bytes, any.as_ptr() as u64, 0x80, 0);
        pop();
        m
    };
    if memory == 0 {
        crate::error!("render: contexts: no more of the frame's memory for a full one ({dwords} dwords)");
        return 0;
    }
    lay(object, memory, bytes);
    crate::hle::libs::fiber::with_room(|| {
        agc::tape::begins(memory, bytes);
        agc::tape::goes_on(memory, (from, ((up - from) / 4) as u32));
        // (Never empty: the engine leaves out one without a command.)
        // SAFETY: the engine's object.
        unsafe { ((object + 0x10) as *mut u64).write_unaligned(memory + 8) };
        agc::tape::put(object, memory, 2, agc::tape::Op::Nop, &[]);
        let n = COUNTS[1].fetch_add(1, Relaxed);
        if n < 3 {
            crate::info!("render: contexts: one with {} KiB of commands goes on in {} KiB elsewhere", (up - from) >> 10, bytes >> 10);
        }
    });
    1
}

/// So many dwords were submitted in one.
pub fn submitted(dwords: u32) {
    COUNTS[2].fetch_max(dwords as u64, Relaxed);
}

pub fn status() -> String {
    let c = COUNTS.each_ref().map(|c| c.load(Relaxed));
    format!("    render: contexts: {} asked for, {} went on elsewhere, the longest submission {} KiB\n", c[0], c[1], c[2] >> 8)
}
