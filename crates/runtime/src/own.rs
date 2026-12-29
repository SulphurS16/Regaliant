//! Our functions in place of the game's: a jump at the start of each, and a way to the game's own
//! where ours goes on with it. The game's functions follow the System V calling convention, so ours
//! are `extern "sysv64"`.
//!
//! The port's changes to the game's code stand in tables, which a recompiler for another processor
//! (Apple's, docs/rebuild/PLAN.md section 3) reads as well:
//! - `own!` tables (this module): a whole function of the game replaced by ours, with its
//!   signature: which function, its arguments, ours. The new renderer takes over the engine's PS5
//!   half this way (PLAN.md section 2).
//! - Tables of calls (`Call`): one call among the game's code goes to ours, the function it called
//!   stays for everyone else.
//! - `titlefix::FIXES`: code of ours run before some instructions of the game (hooks with the
//!   registers, inserted code), each with the bytes it expects.
//!
//! The rest is not per function and stays out of the tables by design: the instruction rewrites
//! every function gets on x86 (the thread pointer's segment, `patch::Patcher::patch_functions`;
//! SSE4A on processors without it, `cpucheck`) and diagnostics (text hooks, breakpoints).
//!
//! Everything here that depends on x86 is in this file and in `patch`. From the author's earlier
//! native ports (2026-12-17), adapted to `patch::Patcher`.

use std::sync::atomic::{AtomicU64, Ordering::*};

/// One of the game's functions and ours.
pub struct Replace {
    /// Offset in the game's main module.
    pub at: u32,
    pub name: &'static str,
    /// The function's signature as the table gives it (`fn(u64, u32) -> u64`).
    pub sig: &'static str,
    pub ours: usize,
    /// Where the game's own can be called from (0 when it does nothing); None: it is replaced
    /// for good.
    pub own: Option<&'static AtomicU64>,
}

/// Every `own!` table of the port, in the order they go in.
pub fn all() -> Vec<Replace> {
    let mut t = crate::render::tables();
    t.extend(crate::cloth::table());
    t.extend(crate::rest::table());
    t.extend(crate::attacks::table());
    t.extend(crate::rates::table());
    t.extend(crate::films::table());
    t.extend(crate::pcsettings::direct::table());
    t.extend(crate::turn::table());
    t.extend(crate::effects::table());
    t.extend(crate::sound::table());
    t.extend(crate::heapwho::hooks());
    t.extend(crate::filemap::functions());
    // (Tests only.)
    if crate::fence::wanted() != 0 || crate::fence::held() != 0 {
        t.extend(crate::fence::table());
    }
    t
}

/// Every table of calls, likewise.
pub fn all_calls() -> Vec<Call> {
    let mut t = crate::render::calls();
    t.extend(crate::rates::calls());
    t
}

/// Puts the table's functions in; how many it were.
pub fn install(p: &mut crate::patch::Patcher, table: &[Replace]) -> usize {
    BASE.store(p.base, Release);
    let mut n = 0;
    for r in table {
        match one(p, r) {
            Ok(()) => {
                n += 1;
                crate::info!("own: {} (eboot+{:#x}, {}) is ours", r.name, r.at, r.sig);
            }
            Err(e) => crate::error!("own: {} (eboot+{:#x}) not replaced: {e}", r.name, r.at),
        }
    }
    n
}

/// One call among the game's code, and what it calls instead.
pub struct Call {
    /// Offset of the call in the game's main module.
    pub at: u32,
    /// The function it calls, checked before it is changed.
    pub of: u32,
    pub name: &'static str,
    pub ours: usize,
}

/// Puts the calls in; how many it were.
pub fn calls(p: &mut crate::patch::Patcher, table: &[Call]) -> usize {
    let mut n = 0;
    for c in table {
        match call(p, c) {
            Ok(()) => {
                n += 1;
                crate::info!("own: {} (the call at eboot+{:#x} of eboot+{:#x}) is ours", c.name, c.at, c.of);
            }
            Err(e) => crate::error!("own: {} (the call at eboot+{:#x}) not replaced: {e}", c.name, c.at),
        }
    }
    n
}

/// The jump to one of ours, wherever it lies; the wide registers' upper halves empty from there on (`hle::rest_wide` says why).
fn hop(ours: usize) -> Vec<u8> {
    let mut c = vec![0xC5, 0xF8, 0x77, 0xFF, 0x25, 0, 0, 0, 0]; // vzeroupper; jmp [rip]
    c.extend_from_slice(&(ours as u64).to_le_bytes());
    c
}

fn call(p: &mut crate::patch::Patcher, c: &Call) -> Result<(), String> {
    let o = c.at as usize;
    let Some(code) = p.image.get(o..o + 5) else { return Err("past the module's end".into()) };
    let to = c.at as i64 + 5 + i32::from_le_bytes(code[1..5].try_into().unwrap()) as i64;
    if code[0] != 0xE8 || to != c.of as i64 {
        return Err(format!("another instruction is there ({code:02x?})"));
    }
    let hop = p.emit_trampoline(&hop(c.ours)).ok_or("no room near the game's code")?;
    let rel = i32::try_from(hop as i64 - (p.base as i64 + c.at as i64 + 5)).map_err(|_| "out of reach")?;
    p.image[o + 1..o + 5].copy_from_slice(&rel.to_le_bytes());
    Ok(())
}

fn one(p: &mut crate::patch::Patcher, r: &Replace) -> Result<(), String> {
    let o = r.at as usize;
    if o + 5 > p.image.len() {
        return Err("past the module's end".into());
    }
    let ip = p.base + r.at as u64;
    let code = p.image[o..(o + 64).min(p.image.len())].to_vec();
    // (A function of a lone `ret`: they start at multiples of 16, the rest is padding.)
    let len = match r.own {
        Some(own) if code[0] != 0xC3 => {
            let (ins, len) = prologue(&code, ip)?;
            let at = p.next_trampoline();
            let thunk = thunk_code(&ins, ip + len as u64, at)?;
            p.emit_trampoline(&thunk).ok_or("no room near the game's code")?;
            own.store(at, Release);
            len
        }
        Some(own) => {
            own.store(0, Release);
            5
        }
        None => 5,
    };
    let hop = p.emit_trampoline(&hop(r.ours)).ok_or("no room near the game's code")?;
    let rel = i32::try_from(hop as i64 - (ip as i64 + 5)).map_err(|_| "out of reach")?;
    p.image[o] = 0xE9;
    p.image[o + 1..o + 5].copy_from_slice(&rel.to_le_bytes());
    for b in &mut p.image[o + 5..o + len] {
        *b = 0xCC;
    }
    Ok(())
}

/// Makes the code in [lo, hi) of the game's module use the word or pointer at `to` wherever it
/// names `from` (RIP-relative operands; both module offsets); how often it did.
#[allow(dead_code)]
pub fn redirect(p: &mut crate::patch::Patcher, lo: u32, hi: u32, from: u64, to: u64) -> usize {
    use iced_x86::{Decoder, DecoderOptions};
    let code = p.image[lo as usize..hi as usize].to_vec();
    let mut dec = Decoder::with_ip(64, &code, p.base + lo as u64, DecoderOptions::NONE);
    let mut n = 0;
    while dec.can_decode() {
        let i = dec.decode();
        if !i.is_invalid() && i.is_ip_rel_memory_operand() && i.ip_rel_memory_address() == p.base + from {
            let at = (i.ip() - p.base) as usize + dec.get_constant_offsets(&i).displacement_offset();
            let d = i32::from_le_bytes(p.image[at..at + 4].try_into().unwrap()) + (to as i64 - from as i64) as i32;
            p.image[at..at + 4].copy_from_slice(&d.to_le_bytes());
            n += 1;
        }
    }
    n
}

/// The first whole instructions of the function at `ip` (in `code`) that cover a jump (5 bytes),
/// and their length.
fn prologue(code: &[u8], ip: u64) -> Result<(Vec<iced_x86::Instruction>, usize), String> {
    use iced_x86::{Decoder, DecoderOptions, FlowControl};
    let mut dec = Decoder::with_ip(64, code, ip, DecoderOptions::NONE);
    let (mut list, mut n) = (Vec::new(), 0usize);
    while n < 5 {
        if !dec.can_decode() {
            return Err("its first bytes run past the module".into());
        }
        let i = dec.decode();
        if i.is_invalid() {
            return Err("its first bytes are not valid instructions".into());
        }
        n += i.len();
        let ends = matches!(i.flow_control(), FlowControl::Return | FlowControl::UnconditionalBranch | FlowControl::IndirectBranch | FlowControl::Interrupt | FlowControl::Exception);
        list.push(i);
        if ends && n < 5 {
            return Err("the function is shorter than the jump".into());
        }
    }
    Ok((list, n))
}

/// The function's first instructions at `thunk_ip`, then a jump back.
fn thunk_code(prologue: &[iced_x86::Instruction], back: u64, thunk_ip: u64) -> Result<Vec<u8>, String> {
    use iced_x86::{BlockEncoder, BlockEncoderOptions, Code, Instruction, InstructionBlock};
    let mut list = prologue.to_vec();
    list.push(Instruction::with_branch(Code::Jmp_rel32_64, back).map_err(|e| e.to_string())?);
    let block = InstructionBlock::new(&list, thunk_ip);
    BlockEncoder::encode(64, block, BlockEncoderOptions::NONE).map(|r| r.code_buffer).map_err(|e| format!("its first instructions cannot be moved: {e}"))
}

/// # Safety
/// `a` is readable memory of the game.
#[inline]
#[allow(dead_code)]
pub unsafe fn rd<T: Copy>(a: u64) -> T {
    unsafe { std::ptr::read_unaligned(a as *const T) }
}
/// # Safety
/// `a` is memory of the game that may be written now.
#[inline]
#[allow(dead_code)]
pub unsafe fn wr<T: Copy>(a: u64, v: T) {
    unsafe { std::ptr::write_unaligned(a as *mut T, v) }
}

static BASE: AtomicU64 = AtomicU64::new(0);
/// Where the game's main module lies.
#[inline]
#[allow(dead_code)]
pub fn base() -> u64 {
    BASE.load(Relaxed)
}

/// A table of the game's functions that ours stand in for: name, offset in the main module,
/// signature, ours. Makes `table()`, and `own::<name>()`, the game's own function, for those
/// marked `also`:
/// ```ignore
/// own! {
///     submit (also): 0x911c90, fn(u64, u32) -> u64, ours::submit;
///     flush: 0x912000, fn(u64), ours::flush;
/// }
/// ```
#[allow(unused_macros)]
macro_rules! own {
    ($($name:ident $(($also:ident))?: $at:literal, fn($($t:ty),*) $(-> $r:ty)?, $ours:path;)*) => {
        #[allow(non_upper_case_globals, dead_code)]
        mod own {
            #[allow(unused_imports)]
            use super::*;
            pub mod at {
                $(pub static $name: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);)*
            }
            $($crate::own::own_one!([$($also)?] $name fn($($t),*) $(-> $r)?);)*
        }
        pub fn table() -> Vec<$crate::own::Replace> {
            vec![$($crate::own::Replace {
                at: $at,
                name: stringify!($name),
                sig: stringify!(fn($($t),*) $(-> $r)?),
                ours: $ours as extern "sysv64" fn($($t),*) $(-> $r)? as usize,
                own: $crate::own::own_place!([$($also)?] $name),
            }),*]
        }
    };
}
#[allow(unused_macros)]
macro_rules! own_one {
    ([] $($rest:tt)*) => {};
    ([also] $name:ident fn($($t:ty),*) $(-> $r:ty)?) => {
        /// The game's own function; None where it does nothing.
        pub fn $name() -> Option<extern "sysv64" fn($($t),*) $(-> $r)?> {
            let a = at::$name.load(std::sync::atomic::Ordering::Acquire);
            // SAFETY: the thunk `install` made for this function.
            (a != 0).then(|| unsafe { std::mem::transmute::<u64, extern "sysv64" fn($($t),*) $(-> $r)?>(a) })
        }
    };
}
#[allow(unused_macros)]
macro_rules! own_place {
    ([] $name:ident) => { None };
    ([also] $name:ident) => { Some(&own::at::$name) };
}
#[allow(unused_imports)]
pub(crate) use {own, own_one, own_place};

#[cfg(test)]
mod tests {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};

    // A stand-in for one of the game's functions: `push rbp; mov rbp,rsp; lea eax,[rdi+rsi*2];
    // pop rbp; ret`, padded.
    const GAME_FN: [u8; 16] = [0x55, 0x48, 0x89, 0xE5, 0x8D, 0x04, 0x77, 0x5D, 0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC];

    extern "sysv64" fn ours(a: u32, b: u32) -> u32 {
        // The game's own through its thunk, plus our part.
        own::twice().map(|f| f(a, b)).unwrap_or(0) + 1000
    }

    extern "sysv64" fn ours_alone(a: u32, b: u32) -> u32 {
        a * 100 + b
    }

    own! {
        twice (also): 0x10, fn(u32, u32) -> u32, ours;
        alone: 0x20, fn(u32, u32) -> u32, ours_alone;
    }

    /// The table's functions put into a module made here, called where the game would call them.
    #[test]
    fn replaced_functions_run_ours_and_reach_the_games_own() {
        let table = table();
        assert_eq!(table[0].sig, "fn(u32, u32) -> u32");
        assert!(table[0].own.is_some() && table[1].own.is_none());
        // SAFETY: memory of this test's own, executable, released at the end.
        unsafe {
            let size = 0x2000usize;
            let mem = VirtualAlloc(std::ptr::null(), size, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as *mut u8;
            assert!(!mem.is_null());
            let base = mem as u64;
            let (img, tramp) = std::slice::from_raw_parts_mut(mem, size).split_at_mut(0x1000);
            img[0x10..0x20].copy_from_slice(&GAME_FN);
            img[0x20..0x30].copy_from_slice(&GAME_FN);
            let game = |off: u64| std::mem::transmute::<u64, extern "sysv64" fn(u32, u32) -> u32>(base + off);
            assert_eq!(game(0x10)(3, 4), 11, "the game's function as it is");
            let mut p = crate::patch::Patcher { image: img, base, tls_slot_disp: 0, tramp_base: base + 0x1000, tramp, tramp_used: 0 };
            assert_eq!(super::install(&mut p, &table), 2);
            assert_eq!(super::base(), base);
            // A call of the game's function lands in ours, which calls the game's own (3 + 2 * 4).
            assert_eq!(game(0x10)(3, 4), 1011);
            assert_eq!(own::twice().expect("the game's own")(5, 6), 17);
            assert_eq!(game(0x20)(3, 4), 304, "replaced for good");
            VirtualFree(mem.cast(), 0, MEM_RELEASE);
        }
    }

    /// One call goes to ours, the function it called stays; a call of something else is left alone.
    #[test]
    fn a_replaced_call_leaves_its_function() {
        // SAFETY: memory of this test's own, executable, released at the end.
        unsafe {
            let size = 0x2000usize;
            let mem = VirtualAlloc(std::ptr::null(), size, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as *mut u8;
            assert!(!mem.is_null());
            let base = mem as u64;
            let (img, tramp) = std::slice::from_raw_parts_mut(mem, size).split_at_mut(0x1000);
            img[0x10..0x20].copy_from_slice(&GAME_FN);
            // push rbp; mov rbp,rsp; call 0x10; pop rbp; ret, twice.
            for at in [0x40usize, 0x60] {
                img[at..at + 4].copy_from_slice(&[0x55, 0x48, 0x89, 0xE5]);
                img[at + 4] = 0xE8;
                img[at + 5..at + 9].copy_from_slice(&(0x10 - (at as i32 + 9)).to_le_bytes());
                img[at + 9..at + 11].copy_from_slice(&[0x5D, 0xC3]);
            }
            let game = |off: u64| std::mem::transmute::<u64, extern "sysv64" fn(u32, u32) -> u32>(base + off);
            assert_eq!((game(0x40)(3, 4), game(0x60)(3, 4)), (11, 11));
            let mut p = crate::patch::Patcher { image: img, base, tls_slot_disp: 0, tramp_base: base + 0x1000, tramp, tramp_used: 0 };
            let ours = ours_alone as extern "sysv64" fn(u32, u32) -> u32 as usize;
            let c = |at, of| super::Call { at, of, name: "a call", ours };
            assert_eq!(super::calls(&mut p, &[c(0x44, 0x10), c(0x64, 0x20), c(0x40, 0x10), c(0xFFE, 0x10)]), 1);
            assert_eq!((game(0x40)(3, 4), game(0x60)(3, 4), game(0x10)(3, 4)), (304, 11, 11));
            VirtualFree(mem.cast(), 0, MEM_RELEASE);
        }
    }

    /// A function shorter than the jump is refused rather than broken.
    #[test]
    fn short_function_refused() {
        let mut img = vec![0xCCu8; 0x100];
        img[0x40] = 0x90; // nop
        img[0x41] = 0xC3; // ret
        let mut tramp = vec![0u8; 0x100];
        static OWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let r = super::Replace { at: 0x40, name: "short", sig: "fn()", ours: 0x1234, own: Some(&OWN) };
        let mut p = crate::patch::Patcher { image: &mut img, base: 0x10_0000, tls_slot_disp: 0, tramp_base: 0x10_0100, tramp: &mut tramp, tramp_used: 0 };
        assert!(super::one(&mut p, &r).is_err());
        assert_eq!(p.image[0x40], 0x90, "left as it was");
    }
}
