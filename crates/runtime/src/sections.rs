//! Section-backed guest memory (`DS_SECTIONS=1`, boot; `mem` uses it).
//!
//! Direct memory is one pagefile section (offset = physical address) and the
//! other guest memory (flexible, modules, runtime-owned) a second one with an
//! offset allocator; every guest mapping is a view of its section, mapped into
//! a placeholder of the reserved guest range. So, as on the console, physical
//! pages keep their contents while unmapped and show them wherever they are
//! mapped next, and two mappings of the same pages share them. Each guest
//! mapping also gets an alias view at `va + alias_delta(slot)`: GPU imports
//! are made of the alias (never protected), so the guest view may be
//! protected for CPU-write tracking (protecting imported pages lost the
//! device on the RTX 4090). Alias slots: an alias view still referenced or
//! still imported keeps its range; a later mapping at the same guest address
//! takes the next free slot. Views and placeholders work at 16 KiB
//! granularity, and one import may span adjacent views (boot test,
//! `gpu::resident::section_test`).

use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use windows_sys::Win32::Foundation::{GetLastError, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFile3, UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2, VirtualFree, VirtualProtect, VirtualQuery, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS,
    MEM_COMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS,
    PAGE_READWRITE, SEC_RESERVE,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// VirtualFree's MEM_COALESCE_PLACEHOLDERS (not named by windows-sys).
const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;

/// Alias slots and their distance from the guest addresses they mirror.
pub const ALIAS_SLOTS: usize = 3;
const ALIAS_BASE_DELTA: u64 = 0x800_0000_0000;

/// The address an alias of guest address `va` has in `slot`.
pub fn alias_of(va: u64, slot: u8) -> u64 {
    va + ALIAS_BASE_DELTA * (slot as u64 + 1)
}

/// Which section a view maps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sec {
    /// Direct memory (offset = physical address).
    Dmem,
    /// Everything else (offsets from `anon_alloc`).
    Anon,
}

struct State {
    dmem: HANDLE,
    anon: HANDLE,
    anon_size: u64,
    /// Free anon offsets: start -> size (made on first use: `reserve` may
    /// not allocate).
    anon_free: BTreeMap<u64, u64>,
    anon_init: bool,
    /// Alias views by (slot, guest start): (size, section, offset, guest
    /// bytes still mapped through it, imported or deferred: kept).
    aliases: BTreeMap<(u8, u64), Alias>,
    /// Section ranges that may hold data, start -> end: direct memory mapped
    /// since it was last zeroed, anonymous offsets freed after use.
    dirty: [BTreeMap<u64, u64>; 2],
    /// Direct memory allocated again over dirty ranges: zeroed when it is
    /// next mapped (`map_new_view`).
    zero_next: BTreeMap<u64, u64>,
}

/// Adds [a, e) to the range set `m` (start -> end), coalescing.
fn rs_add(m: &mut BTreeMap<u64, u64>, mut a: u64, mut e: u64) {
    if a >= e {
        return;
    }
    if let Some((&s, &t)) = m.range(..=a).next_back() {
        if t >= a {
            m.remove(&s);
            a = s;
            e = e.max(t);
        }
    }
    while let Some((&s, &t)) = m.range(a..=e).next() {
        m.remove(&s);
        e = e.max(t);
    }
    m.insert(a, e);
}

/// Removes [a, e) from the range set `m`; returns the pieces removed.
fn rs_take(m: &mut BTreeMap<u64, u64>, a: u64, e: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let first = m.range(..a).next_back().filter(|(_, t)| **t > a).map(|(&s, _)| s).unwrap_or(a);
    let keys: Vec<u64> = m.range(first..e).map(|(&s, _)| s).collect();
    for s in keys {
        let t = m.remove(&s).unwrap();
        if s < a {
            m.insert(s, a);
        }
        if t > e {
            m.insert(e, t);
        }
        let (x, y) = (s.max(a), t.min(e));
        if x < y {
            out.push((x, y));
        }
    }
    out
}

/// Bytes zeroed by `map_new_view` (reused anonymous offsets, direct memory
/// allocated again).
static ZEROED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Direct memory [start, start+len) was allocated: what of it was mapped
/// before is zeroed at its next mapping, as private pages were before
/// sections (a mapping over the same pages without a new allocation keeps
/// their contents, as on the console).
pub fn dmem_allocated(start: u64, len: u64) {
    let mut g = STATE.lock();
    let Some(st) = g.as_mut() else { return };
    for (a, e) in rs_take(&mut st.dirty[0], start, start + len) {
        rs_add(&mut st.zero_next, a, e);
    }
}

#[derive(Clone, Copy, Debug)]
struct Alias {
    size: u64,
    refs: u64,
}

unsafe impl Send for State {}

static ON: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<Option<State>> = Mutex::new(None);
/// Alias views no longer referenced but possibly imported: (slot, guest start).
static DEFERRED: Mutex<Vec<(u8, u64)>> = Mutex::new(Vec::new());

/// Section-backed guest memory is on (set by `reserve`).
pub fn on() -> bool {
    ON.load(Ordering::Acquire)
}

fn err<T>(what: &str) -> Result<T, String> {
    Err(format!("{what}: error {}", unsafe { GetLastError() }))
}

/// Creates the sections and reserves the guest range [base, base+size) and
/// its alias ranges as placeholders. Allocates nothing (it may run inside
/// the first heap allocation, `mem::reserve_guest_range_early`); the error is
/// the Win32 error.
pub fn reserve(base: u64, size: u64, dmem_size: u64, anon_size: u64) -> Result<(), u32> {
    reserve_with(base, size, dmem_size, anon_size, true)
}

/// `reserve` without the guest range (a placeholder of the mixed range's
/// already: its views, `mem::view_rules`) and without turning section-backed
/// memory on.
pub fn reserve_aliases(base: u64, size: u64, dmem_size: u64, anon_size: u64) -> Result<(), u32> {
    reserve_with(base, size, dmem_size, anon_size, false)
}

/// The sections are made (`reserve`, `reserve_aliases`).
pub fn ready() -> bool {
    STATE.lock().is_some()
}

fn reserve_with(base: u64, size: u64, dmem_size: u64, anon_size: u64, guest: bool) -> Result<(), u32> {
    unsafe {
        let dmem = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_EXECUTE_READWRITE | SEC_RESERVE, (dmem_size >> 32) as u32, dmem_size as u32, std::ptr::null());
        if dmem.is_null() {
            return Err(GetLastError());
        }
        let anon = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_EXECUTE_READWRITE | SEC_RESERVE, (anon_size >> 32) as u32, anon_size as u32, std::ptr::null());
        if anon.is_null() {
            return Err(GetLastError());
        }
        for slot in (if guest { 0 } else { 1 })..=ALIAS_SLOTS as u64 {
            let at = if slot == 0 { base } else { alias_of(base, (slot - 1) as u8) };
            let p = VirtualAlloc2(std::ptr::null_mut(), at as _, size as usize, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0);
            if p.is_null() {
                return Err(GetLastError());
            }
        }
        *STATE.lock() = Some(State {
            dmem,
            anon,
            anon_size,
            anon_free: BTreeMap::new(),
            anon_init: false,
            aliases: BTreeMap::new(),
            dirty: [BTreeMap::new(), BTreeMap::new()],
            zero_next: BTreeMap::new(),
        });
    }
    if guest {
        ON.store(true, Ordering::Release);
    }
    Ok(())
}

/// Guest range being split right now (`split_begin`): faults inside it wait
/// for the split (`wait_split`) instead of being taken for crashes.
static SPLIT_LO: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SPLIT_HI: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Splits made, and the last one's range and time (`log::elapsed_ms`):
/// diagnostics of kernel-mode accesses that failed (`mem::kernel_io`).
static SPLITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static LAST_SPLIT: Mutex<(u64, u64, f64)> = Mutex::new((0, 0, 0.0));
/// Causes of splits (`split_begin`): a mapping made over part of a view, a
/// part unmapped, a part's protection changed.
pub const SPLIT_MAP_OVER: usize = 0;
pub const SPLIT_UNMAP: usize = 1;
pub const SPLIT_PROTECT: usize = 2;

/// A view over [lo, hi) is about to be unmapped and mapped again in parts
/// (`why`: SPLIT_*).
pub fn split_begin(lo: u64, hi: u64, why: usize) {
    SPLITS[why.min(2)].fetch_add(1, Ordering::Relaxed);
    *LAST_SPLIT.lock() = (lo, hi, crate::log::elapsed_ms());
    SPLIT_LO.store(lo, Ordering::SeqCst);
    SPLIT_HI.store(hi, Ordering::SeqCst);
    // (The host retries faults inside it: handled here they would
    // overwrite the guest's red zone.)
    crate::hosted::splitting(lo, hi);
}

/// Waits while a split overlapping [lo, hi) is in progress (kernel-mode
/// accesses cannot fault into `wait_split`); whether one was.
pub fn wait_split_range(lo: u64, hi: u64) -> bool {
    if !on() {
        return false;
    }
    let mut waited = false;
    loop {
        let (a, b) = (SPLIT_LO.load(Ordering::SeqCst), SPLIT_HI.load(Ordering::SeqCst));
        if b == 0 || hi <= a || b <= lo {
            return waited;
        }
        waited = true;
        std::thread::yield_now();
    }
}

/// Bytes zeroed for new mappings (diagnostics): direct, anonymous.
pub fn zeroed() -> (u64, u64) {
    (ZEROED[0].load(Ordering::Relaxed), ZEROED[1].load(Ordering::Relaxed))
}

/// Splits so far and the last one (diagnostics).
pub fn split_line() -> String {
    let (lo, hi, at) = *LAST_SPLIT.lock();
    let n: Vec<u64> = SPLITS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    format!("{} view splits (mappings over a part {}, parts unmapped {}, parts protected {}; last {lo:#x}..{hi:#x} at {at:.0} ms)", n.iter().sum::<u64>(), n[0], n[1], n[2])
}

/// The split is done.
pub fn split_end() {
    SPLIT_HI.store(0, Ordering::SeqCst);
    SPLIT_LO.store(0, Ordering::SeqCst);
    crate::hosted::splitting(0, 0);
}

/// A fault at `addr` inside a range being split: waits for the split to end
/// (the access is then retried). Asked by the exception handler.
pub fn wait_split(addr: u64) -> bool {
    if !on() {
        return false;
    }
    let (lo, hi) = (SPLIT_LO.load(Ordering::SeqCst), SPLIT_HI.load(Ordering::SeqCst));
    if hi == 0 || addr < lo || addr >= hi {
        return false;
    }
    while SPLIT_HI.load(Ordering::SeqCst) != 0 {
        std::hint::spin_loop();
    }
    true
}

/// Allocates `size` bytes of the anonymous section (16 KiB units).
pub fn anon_alloc(size: u64) -> Option<u64> {
    let mut g = STATE.lock();
    let st = g.as_mut()?;
    if !st.anon_init {
        st.anon_init = true;
        st.anon_free.insert(0, st.anon_size);
    }
    let (&off, &n) = st.anon_free.iter().find(|(_, n)| **n >= size)?;
    st.anon_free.remove(&off);
    if n > size {
        st.anon_free.insert(off + size, n - size);
    }
    Some(off)
}

/// Returns [off, off+size) of the anonymous section (coalescing); its pages
/// are zeroed when the offsets are mapped again (`map_new_view`).
pub fn anon_free(off: u64, size: u64) {
    let mut g = STATE.lock();
    let Some(st) = g.as_mut() else { return };
    rs_add(&mut st.dirty[1], off, off + size);
    let (mut s, mut e) = (off, off + size);
    if let Some((&p, &n)) = st.anon_free.range(..s).next_back() {
        if p + n == s {
            st.anon_free.remove(&p);
            s = p;
        }
    }
    if let Some(&n) = st.anon_free.get(&e) {
        st.anon_free.remove(&e);
        e += n;
    }
    st.anon_free.insert(s, e - s);
}

/// The placeholder or view containing `a`: (allocation start, end, is a
/// placeholder: reserved and not a mapped view).
fn region(a: u64) -> Option<(u64, u64, bool)> {
    use windows_sys::Win32::System::Memory::MEM_MAPPED;
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    if unsafe { VirtualQuery(a as _, &mut m, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
        return None;
    }
    let start = m.AllocationBase as u64;
    // RegionSize runs from BaseAddress while the attributes stay the same:
    // for a placeholder, to its end.
    let end = m.BaseAddress as u64 + m.RegionSize as u64;
    Some((start, end, m.State == MEM_RESERVE && m.Type != MEM_MAPPED))
}

/// Makes [a, a+n) exactly one placeholder, splitting the placeholders at its
/// ends and coalescing the ones inside. Fails when part of it is mapped.
pub fn isolate(a: u64, n: u64) -> Result<(), String> {
    let end = a + n;
    unsafe {
        // Every region inside must be a placeholder.
        let mut p = a;
        while p < end {
            let Some((_, e, ph)) = region(p) else { return Err(format!("{p:#x}: no region")) };
            if !ph {
                return Err(format!("{p:#x} is mapped"));
            }
            p = e;
        }
        let (s0, e0, _) = region(a).ok_or("no region at the start")?;
        if s0 < a && VirtualFree(a as _, (e0.min(end) - a) as usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) == 0 {
            return err(&format!("splitting at {a:#x}"));
        }
        let (s1, e1, _) = region(end - 1).ok_or("no region at the end")?;
        if e1 > end {
            let from = s1.max(a);
            if VirtualFree(from as _, (end - from) as usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) == 0 {
                return err(&format!("splitting at {end:#x}"));
            }
        }
        let (_, e2, _) = region(a).ok_or("no region after splitting")?;
        if e2 < end && VirtualFree(a as _, n as usize, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) == 0 {
            return err(&format!("coalescing {a:#x}+{n:#x}"));
        }
    }
    Ok(())
}

fn handle(sec: Sec) -> Option<HANDLE> {
    STATE.lock().as_ref().map(|s| match sec {
        Sec::Dmem => s.dmem,
        Sec::Anon => s.anon,
    })
}

/// Maps a view of `sec` at [va, va+n) (offset `off`) into placeholders,
/// commits its pages and gives it protection `prot`.
pub fn map_view(va: u64, n: u64, sec: Sec, off: u64, prot: u32) -> Result<(), String> {
    map_view_with(va, n, sec, off, prot, false)
}

/// `map_view` for a new guest mapping: its pages read as zeros where the
/// section's pages are stale (anonymous offsets used before, direct memory
/// allocated again: fresh flexible memory is zero-filled on the console).
pub fn map_new_view(va: u64, n: u64, sec: Sec, off: u64, prot: u32) -> Result<(), String> {
    map_view_with(va, n, sec, off, prot, true)
}

fn map_view_with(va: u64, n: u64, sec: Sec, off: u64, prot: u32, fresh: bool) -> Result<(), String> {
    let h = handle(sec).ok_or("sections not set up")?;
    isolate(va, n)?;
    unsafe {
        let v = MapViewOfFile3(h, GetCurrentProcess(), va as _, off, n as usize, MEM_REPLACE_PLACEHOLDER, PAGE_EXECUTE_READWRITE, std::ptr::null_mut(), 0);
        if v.Value.is_null() {
            return err(&format!("mapping a view at {va:#x}+{n:#x} (offset {off:#x})"));
        }
        if VirtualAlloc(va as _, n as usize, MEM_COMMIT, PAGE_EXECUTE_READWRITE).is_null() {
            let e = GetLastError();
            UnmapViewOfFile2(GetCurrentProcess(), v, MEM_PRESERVE_PLACEHOLDER);
            return Err(format!("committing {va:#x}+{n:#x}: error {e}"));
        }
        if fresh {
            let stale = match STATE.lock().as_mut() {
                Some(st) if sec == Sec::Dmem => {
                    let z = rs_take(&mut st.zero_next, off, off + n);
                    rs_add(&mut st.dirty[0], off, off + n);
                    z
                }
                Some(st) => rs_take(&mut st.dirty[1], off, off + n),
                None => Vec::new(),
            };
            for (a, e) in stale {
                clear(va + (a - off), (e - a) as usize);
                ZEROED[(sec == Sec::Anon) as usize].fetch_add(e - a, Ordering::Relaxed);
            }
        }
        let mut old = 0u32;
        if prot != PAGE_EXECUTE_READWRITE && VirtualProtect(va as _, n as usize, prot, &mut old) == 0 {
            return err(&format!("protecting the view at {va:#x}"));
        }
    }
    Ok(())
}

/// Zeros at [a, a + n), new pages of a view: each is put there by the system at its first touch, 9 us a page of 4 KiB on a busy PC. A movie's 80 MiB took a single thread 185 ms, and
/// the game stood still for it (2026-12-24, the title's second movie): so several do it from 8 MiB on.
unsafe fn clear(a: u64, n: usize) {
    const PIECE: usize = 2 << 20;
    let few = std::thread::available_parallelism().map_or(2, |k| k.get() / 2).clamp(2, 8).min(n / (4 << 20));
    if few < 2 {
        // SAFETY: the caller's range.
        return unsafe { std::ptr::write_bytes(a as *mut u8, 0, n) };
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let some = || loop {
        let at = next.fetch_add(PIECE, Ordering::Relaxed);
        if at >= n {
            break;
        }
        // SAFETY: a piece of the caller's range, each taken once.
        unsafe { std::ptr::write_bytes((a + at as u64) as *mut u8, 0, PIECE.min(n - at)) };
    };
    std::thread::scope(|s| {
        for _ in 1..few {
            // (One that can't be had now leaves its share to the others.)
            let _ = std::thread::Builder::new().name("clear".into()).spawn_scoped(s, &some);
        }
        some();
    });
}

/// Unmaps the view starting at `va` (its range becomes a placeholder).
pub fn unmap_view(va: u64) -> Result<(), String> {
    unsafe {
        if UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: va as _ }, MEM_PRESERVE_PLACEHOLDER) == 0 {
            return err(&format!("unmapping the view at {va:#x}"));
        }
    }
    Ok(())
}

/// Maps the alias of the guest mapping [va, va+n) (`sec` at `off`) in the
/// first slot whose range is free, preferring a slot whose alias views
/// adjoin it (one import may then span both: a binding over two mappings
/// whose aliases lie in different slots cannot be imported). Returns the
/// slot.
pub fn map_alias(va: u64, n: u64, sec: Sec, off: u64) -> Result<u8, String> {
    let adjoins = |slot: u8| {
        STATE.lock().as_ref().is_some_and(|s| {
            s.aliases.range(..(slot, va)).next_back().is_some_and(|(&(sl, st), a)| sl == slot && st + a.size == va) || s.aliases.contains_key(&(slot, va + n))
        })
    };
    let (mut order, rest): (Vec<u8>, Vec<u8>) = (0..ALIAS_SLOTS as u8).partition(|&sl| adjoins(sl));
    order.extend(rest);
    for slot in order {
        if map_alias_in(va, n, sec, off, slot).is_ok() {
            return Ok(slot);
        }
    }
    Err(format!("no free alias slot for {va:#x}+{n:#x}"))
}

/// Maps the alias of guest [va, va+n) (`sec` at `off`) in `slot`, when no
/// alias view there overlaps it.
pub fn map_alias_in(va: u64, n: u64, sec: Sec, off: u64, slot: u8) -> Result<(), String> {
    if !alias_free(va, n, slot) {
        return Err(format!("alias slot {slot} is taken at {va:#x}+{n:#x}"));
    }
    map_view(alias_of(va, slot), n, sec, off, PAGE_READWRITE)?;
    if let Some(s) = STATE.lock().as_mut() {
        s.aliases.insert((slot, va), Alias { size: n, refs: n });
    }
    Ok(())
}

/// In `mem`'s alias slots of a mapping: it has no views, it is private memory (`map_loose`).
pub const LOOSE: u8 = 0x80;
/// The private ranges, start -> end; whether there are any (asked at every fault).
static LOOSE_RANGES: parking_lot::RwLock<BTreeMap<u64, u64>> = parking_lot::RwLock::new(BTreeMap::new());
static ANY_LOOSE: AtomicBool = AtomicBool::new(false);
/// Pages promised after all because something touched them (64 KiB each), the last address; bytes given back.
pub static LOOSE_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Guest addresses [va, va+n) as private memory of the process in place of a view of direct memory: for what stands behind the
/// card's images and buffers only (`render::memory::images_only`, `render::pixels`, `render::buffers`), which nobody maps a
/// second time. It is there only once something touches it (`loose_touch`), as zeros, and no more once it was given back
/// (`loose_done`). (Pages of a section can't be given back while it lives.)
pub fn map_loose(va: u64, n: u64) -> Result<(), String> {
    isolate(va, n)?;
    // SAFETY: a placeholder of the reserved guest range, exactly as large.
    if unsafe { VirtualAlloc2(GetCurrentProcess(), va as _, n as usize, MEM_RESERVE | MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0) }.is_null() {
        return err(&format!("private memory at {va:#x}+{n:#x}"));
    }
    LOOSE_RANGES.write().insert(va, va + n);
    ANY_LOOSE.store(true, Ordering::Release);
    Ok(())
}

/// In `mem`'s alias slots of a mapping: it has no views, it is private memory whose written pages the system knows
/// (`map_watched`).
pub const WATCHED: u8 = 0x40;

/// Guest addresses [va, va+n) as private memory of the process, there at once: for what the processor fills anew all the
/// time and the card has a copy of that follows it (`render::memory`). (A view of a section can't be watched.)
pub fn map_watched(va: u64, n: u64) -> Result<(), String> {
    const MEM_WRITE_WATCH: u32 = 0x0020_0000;
    isolate(va, n)?;
    // SAFETY: a placeholder of the reserved guest range, exactly as large.
    if unsafe { VirtualAlloc2(GetCurrentProcess(), va as _, n as usize, MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER | MEM_WRITE_WATCH, PAGE_READWRITE, std::ptr::null_mut(), 0) }.is_null() {
        return err(&format!("watched memory at {va:#x}+{n:#x}"));
    }
    Ok(())
}

/// The pages of [a, a+n), memory of `map_watched`, written since they were asked for last: (address, bytes) in order,
/// neighbours as one.
pub fn written(a: u64, n: u64, out: &mut Vec<(u64, u64)>) {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const RESET: u32 = 1;
    const MOST: usize = 2048;
    let mut l = [std::ptr::null_mut::<std::ffi::c_void>(); MOST];
    let (mut at, end) = (a, a + n);
    while at < end {
        let (mut count, mut page) = (MOST, 0u32);
        // SAFETY: a stretch of watched memory; as many places as said. (Those told of are watched anew.)
        if unsafe { GetWriteWatch(RESET, at as _, (end - at) as usize, l.as_mut_ptr(), &mut count, &mut page) } != 0 {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| crate::error!("sections: what was written in {a:#x}+{n:#x} can't be told: error {}", unsafe { GetLastError() }));
            // (All of it, then.)
            out.push((at, end - at));
            return;
        }
        let page = page.max(0x1000) as u64;
        for &p in &l[..count] {
            match out.last_mut() {
                Some(x) if x.0 + x.1 == p as u64 => x.1 += page,
                _ => out.push((p as u64, page)),
            }
        }
        if count < MOST {
            return;
        }
        at = l[MOST - 1] as u64 + page;
    }
}

/// The private memory at `va` becomes a placeholder again.
pub fn unmap_loose(va: u64, n: u64) -> Result<(), String> {
    LOOSE_RANGES.write().remove(&va);
    // SAFETY: `map_loose`'s allocation.
    if unsafe { VirtualFree(va as _, n as usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) } == 0 {
        return err(&format!("giving back the private memory at {va:#x}"));
    }
    Ok(())
}

/// What lies in [a, a+n) is needed no more: the whole pages of it in private ranges are given back.
pub fn loose_done(a: u64, n: u64) {
    let (lo, hi) = (a.next_multiple_of(0x1000), (a + n) & !0xFFF);
    let g = LOOSE_RANGES.read();
    let first = g.range(..=lo).next_back().map_or(lo, |r| *r.0);
    for (&s, &e) in g.range(first..hi.max(first)) {
        let (x, y) = (s.max(lo), e.min(hi));
        // SAFETY: pages of `map_loose`'s, whose contents the caller has no more use for.
        if x < y && unsafe { VirtualFree(x as _, (y - x) as usize, windows_sys::Win32::System::Memory::MEM_DECOMMIT) } != 0 {
            LOOSE_COUNTS[2].fetch_add(y - x, Ordering::Relaxed);
        }
    }
}

/// [a, a+n) is about to be read or written by the system itself (a file read into it), whose accesses come to no handler
/// of ours: what private memory lies there is put there first.
pub fn loose_here(a: u64, n: u64) {
    if !ANY_LOOSE.load(Ordering::Acquire) {
        return;
    }
    let g = LOOSE_RANGES.read();
    let first = g.range(..=a).next_back().map_or(a, |r| *r.0);
    for (&s, &e) in g.range(first..(a + n).max(first)) {
        let (x, y) = (s.max(a) & !0xFFF, e.min(a + n));
        if x < y {
            // SAFETY: inside `map_loose`'s range; pages that are there stay as they are.
            unsafe { VirtualAlloc(x as _, (y - x) as usize, MEM_COMMIT, PAGE_READWRITE) };
        }
    }
}

/// A fault at `addr`: in private memory that isn't there, 64 KiB of it are put there (zeros) and the access is tried again.
/// Asked by the exception handler.
pub fn loose_touch(addr: u64) -> bool {
    if !ANY_LOOSE.load(Ordering::Acquire) {
        return false;
    }
    let Some((s, e)) = LOOSE_RANGES.read().range(..=addr).next_back().map(|(&s, &e)| (s, e)).filter(|r| addr < r.1) else { return false };
    let (lo, hi) = ((addr & !0xFFFF).max(s), ((addr & !0xFFFF) + 0x10000).min(e));
    LOOSE_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    LOOSE_COUNTS[1].store(addr, Ordering::Relaxed);
    // SAFETY: inside `map_loose`'s range; pages that are there stay as they are.
    !unsafe { VirtualAlloc(lo as _, (hi - lo) as usize, MEM_COMMIT, PAGE_READWRITE) }.is_null()
}

/// Memory for addresses of the port's own that otherwise have nothing behind them (`mem::alloc_addresses`), for a while: a
/// section by itself, gone altogether with this. Two views: its alias in slot 0, where the card finds it and where it can
/// be filled before anyone sees it, and, once `show`n, the guest address: all of it at once.
pub struct Loan {
    section: HANDLE,
    va: u64,
    n: u64,
    shown: bool,
}

// SAFETY: a handle and addresses, used by one thread at a time (`&mut`).
unsafe impl Send for Loan {}

impl Loan {
    /// Zeros at first. `va` and `n`: whole 64 KiB.
    pub fn new(va: u64, n: u64) -> Result<Loan, String> {
        // SAFETY: a new section of ours.
        let section = unsafe { CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, (n >> 32) as u32, n as u32, std::ptr::null()) };
        if section.is_null() {
            return err(&format!("a section of {n:#x} bytes"));
        }
        let l = Loan { section, va, n, shown: false };
        l.view(l.host())?;
        Ok(l)
    }

    /// The alias, for the card and for filling it.
    pub fn host(&self) -> u64 {
        Self::host_of(self.va)
    }

    pub fn host_of(va: u64) -> u64 {
        alias_of(va, 0)
    }

    pub fn size(&self) -> u64 {
        self.n
    }

    fn view(&self, at: u64) -> Result<(), String> {
        isolate(at, self.n)?;
        // SAFETY: a placeholder of the reserved ranges, exactly as large as the section.
        let v = unsafe { MapViewOfFile3(self.section, GetCurrentProcess(), at as _, 0, self.n as usize, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0) };
        if v.Value.is_null() {
            return err(&format!("a view of {:#x} bytes at {at:#x}", self.n));
        }
        Ok(())
    }

    /// The guest address shows it from now on.
    pub fn show(&mut self) -> Result<(), String> {
        if !self.shown {
            self.view(self.va)?;
            self.shown = true;
        }
        Ok(())
    }

    /// Nothing is behind the guest address any more: an access there faults.
    pub fn hide(&mut self) -> Result<(), String> {
        if self.shown {
            unmap_view(self.va)?;
            self.shown = false;
        }
        Ok(())
    }
}

impl Drop for Loan {
    fn drop(&mut self) {
        let r = self.hide().and_then(|_| unmap_view(self.host()));
        if let Err(e) = r {
            crate::warn!("sections: {e}");
        }
        // SAFETY: our handle; its views are gone.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(self.section) };
    }
}

/// Whether no alias view in `slot` overlaps guest [a, a+n).
pub fn alias_free(a: u64, n: u64, slot: u8) -> bool {
    STATE.lock().as_ref().is_none_or(|s| !s.aliases.range(..(slot, a + n)).next_back().is_some_and(|(&(sl, st), al)| sl == slot && st + al.size > a))
}

/// Whether alias views in `slot` cover guest [a, a+n) without a gap.
pub fn alias_covers(a: u64, n: u64, slot: u8) -> bool {
    STATE.lock().as_ref().is_some_and(|s| covers(s, slot, a, n))
}

fn covers(s: &State, slot: u8, a: u64, n: u64) -> bool {
    let mut p = a;
    while p < a + n {
        match s.aliases.range(..=(slot, p)).next_back() {
            Some((&(sl, st), al)) if sl == slot && st <= p && p < st + al.size => p = st + al.size,
            _ => return false,
        }
    }
    true
}

/// The guest bytes [va, va+n) no longer map through their alias in `slot`:
/// once an alias view has none left it is unmapped, unless `imported(slot,
/// alias guest range)` says a GPU import may still use it (`retry_deferred`
/// later). The full-native renderer is told first (`render::memory::
/// alias_done`): it lets its import of the view go.
pub fn alias_unref(va: u64, n: u64, slot: u8, imported: impl Fn(u8, u64, u64) -> bool) {
    let done = {
        let mut g = STATE.lock();
        let Some(s) = g.as_mut() else { return };
        let Some((&key, a)) = s.aliases.range_mut(..=(slot, va)).next_back().filter(|((sl, st), a)| *sl == slot && *st + a.size > va) else { return };
        a.refs = a.refs.saturating_sub(n);
        (a.refs == 0).then_some((key, a.size))
    };
    if let Some(((sl, st), size)) = done {
        crate::render::memory::alias_done(sl, st);
        if imported(sl, st, size) {
            DEFERRED.lock().push((sl, st));
        } else {
            drop_alias(sl, st);
        }
    }
}

fn drop_alias(slot: u8, va: u64) {
    let _ = unmap_view(alias_of(va, slot));
    if let Some(s) = STATE.lock().as_mut() {
        s.aliases.remove(&(slot, va));
    }
}

/// Unmaps deferred alias views no import covers any more.
pub fn retry_deferred(imported: impl Fn(u8, u64, u64) -> bool) {
    let list = std::mem::take(&mut *DEFERRED.lock());
    let mut keep = Vec::new();
    for (slot, va) in list {
        let size = STATE.lock().as_ref().and_then(|s| s.aliases.get(&(slot, va)).map(|a| a.size)).unwrap_or(0);
        if size > 0 && imported(slot, va, size) {
            keep.push((slot, va));
        } else {
            drop_alias(slot, va);
        }
    }
    DEFERRED.lock().extend(keep);
}

/// The alias slot whose adjacent alias views cover guest [a, a+n) without
/// a gap (one import may span them), if any.
pub fn alias_slot_for(a: u64, n: u64) -> Option<u8> {
    let g = STATE.lock();
    let s = g.as_ref()?;
    (0..ALIAS_SLOTS as u8).find(|&slot| covers(s, slot, a, n))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mixed guest range (FINDINGS.md 2026-10-29): placeholders replaced
    /// by private memory that keeps write watching beside a section view and
    /// its alias, so that mappings GPU work writes and the CPU leaves alone
    /// could be views (their guest pages armed behind never-protected alias
    /// imports) while the rest keeps write watching. Raw calls in a private
    /// range of their own (no `reserve`).
    #[test]
    fn write_watch_beside_views() {
        use windows_sys::Win32::System::Memory::GetWriteWatch;
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        const WRITE_WATCH_FLAG_RESET: u32 = 1;
        let base = 0x6100_0000_0000u64;
        let m = 4u64 << 20;
        unsafe {
            // Three placeholders: [private][private][view].
            let p = VirtualAlloc2(std::ptr::null_mut(), base as _, (3 * m) as usize, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0);
            assert!(!p.is_null(), "placeholder: error {}", GetLastError());
            assert!(VirtualFree(base as _, m as usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0, "split 1: error {}", GetLastError());
            assert!(VirtualFree((base + m) as _, m as usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0, "split 2: error {}", GetLastError());
            for k in 0..2 {
                let q = VirtualAlloc2(std::ptr::null_mut(), (base + k * m) as _, m as usize, MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER | MEM_WRITE_WATCH, PAGE_READWRITE, std::ptr::null_mut(), 0);
                assert!(!q.is_null(), "private write-watched memory in placeholder {k}: error {}", GetLastError());
            }
            let sec = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, m as u32, std::ptr::null());
            assert!(!sec.is_null());
            let v = MapViewOfFile3(sec, GetCurrentProcess(), (base + 2 * m) as _, 0, m as usize, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert!(!v.Value.is_null(), "view: error {}", GetLastError());
            // Writes in the first private part are reported there alone.
            std::ptr::write_volatile((base + 0x1000) as *mut u32, 1);
            std::ptr::write_volatile((base + 0x5000) as *mut u32, 2);
            std::ptr::write_volatile((base + m + 0x3000) as *mut u32, 3);
            std::ptr::write_volatile((base + 2 * m + 0x2000) as *mut u32, 4);
            let mut addrs = [std::ptr::null_mut::<std::ffi::c_void>(); 16];
            let (mut count, mut gran) = (addrs.len(), 0u32);
            let r = GetWriteWatch(WRITE_WATCH_FLAG_RESET, base as _, m as usize, addrs.as_mut_ptr(), &mut count, &mut gran);
            assert_eq!(r, 0, "query of the first part: error {}", GetLastError());
            let got: Vec<u64> = addrs[..count].iter().map(|&a| a as u64 - base).collect();
            assert_eq!(got, vec![0x1000, 0x5000], "pages written in the first part");
            // The second part on its own.
            let (mut count, mut gran) = (addrs.len(), 0u32);
            let r = GetWriteWatch(WRITE_WATCH_FLAG_RESET, (base + m) as _, m as usize, addrs.as_mut_ptr(), &mut count, &mut gran);
            assert_eq!(r, 0, "query of the second part: error {}", GetLastError());
            assert_eq!(count, 1);
            // A query across both private parts (two allocations): whether
            // one query may span them (takes would otherwise split).
            std::ptr::write_volatile((base + 0x2000) as *mut u32, 5);
            let (mut count, mut gran) = (addrs.len(), 0u32);
            let r = GetWriteWatch(0, base as _, (2 * m) as usize, addrs.as_mut_ptr(), &mut count, &mut gran);
            eprintln!("write_watch_beside_views: a query across two write-watched allocations returned {r} (error {}), {count} pages", if r != 0 { GetLastError() } else { 0 });
            // The view is protectable while its alias is not (the scheme's
            // premise), and its pages report nothing to write watching.
            let mut old = 0u32;
            assert!(VirtualProtect((base + 2 * m) as _, 0x1000, windows_sys::Win32::System::Memory::PAGE_READONLY, &mut old) != 0);
            assert!(VirtualProtect((base + 2 * m) as _, 0x1000, PAGE_READWRITE, &mut old) != 0);
            UnmapViewOfFile2(GetCurrentProcess(), v, 0);
            windows_sys::Win32::Foundation::CloseHandle(sec);
            VirtualFree(base as _, 0, MEM_RELEASE);
            VirtualFree((base + m) as _, 0, MEM_RELEASE);
        }
    }

    /// The same at the guest's 16 KiB granularity: a placeholder split at
    /// 16 KiB, a 16 KiB private write-watched allocation in it beside a 16
    /// KiB view, and an allocation released back to a placeholder and
    /// coalesced (a mapping unmapped).
    #[test]
    fn write_watch_at_16k() {
        use windows_sys::Win32::System::Memory::GetWriteWatch;
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let base = 0x6200_0000_0000u64;
        let k = 16u64 << 10;
        unsafe {
            let p = VirtualAlloc2(std::ptr::null_mut(), base as _, (4 * k) as usize, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0);
            assert!(!p.is_null(), "placeholder: error {}", GetLastError());
            for i in 0..3 {
                assert!(VirtualFree((base + i * k) as _, k as usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0, "split at {i}: error {}", GetLastError());
            }
            let q = VirtualAlloc2(std::ptr::null_mut(), (base + k) as _, k as usize, MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER | MEM_WRITE_WATCH, PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert!(!q.is_null(), "a 16 KiB private write-watched allocation: error {}", GetLastError());
            let sec = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, k as u32, std::ptr::null());
            let v = MapViewOfFile3(sec, GetCurrentProcess(), (base + 2 * k) as _, 0, k as usize, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert!(!v.Value.is_null(), "a 16 KiB view: error {}", GetLastError());
            std::ptr::write_volatile((base + k + 0x2000) as *mut u32, 1);
            let mut addrs = [std::ptr::null_mut::<std::ffi::c_void>(); 8];
            let (mut count, mut gran) = (addrs.len(), 0u32);
            assert_eq!(GetWriteWatch(1, (base + k) as _, k as usize, addrs.as_mut_ptr(), &mut count, &mut gran), 0, "query: error {}", GetLastError());
            assert_eq!((count, addrs[0] as u64), (1, base + k + 0x2000));
            // Unmapped: back to a placeholder, coalesced with its neighbour.
            assert!(VirtualFree((base + k) as _, k as usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0, "release to a placeholder: error {}", GetLastError());
            assert!(VirtualFree(base as _, (2 * k) as usize, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) != 0, "coalesce: error {}", GetLastError());
            UnmapViewOfFile2(GetCurrentProcess(), v, 0);
            windows_sys::Win32::Foundation::CloseHandle(sec);
            VirtualFree(base as _, 0, MEM_RELEASE);
            VirtualFree((base + 3 * k) as _, 0, MEM_RELEASE);
        }
    }

    /// The mixed range's private part (`mem`, `DS_MIXED=1`): a placeholder
    /// whose windows are replaced at first use by reserve-only private
    /// write-watched allocations, pages committed, written, decommitted and
    /// protected inside them; which calls may span two such allocations; a
    /// partly committed allocation released back to a placeholder (a window
    /// given to a view later).
    #[test]
    fn windowed_private_allocations() {
        use windows_sys::Win32::System::Memory::{GetWriteWatch, MEM_DECOMMIT, PAGE_READONLY};
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let base = 0x6300_0000_0000u64;
        let w = 1u64 << 20;
        unsafe {
            let p = VirtualAlloc2(std::ptr::null_mut(), base as _, (3 * w) as usize, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0);
            assert!(!p.is_null(), "placeholder: error {}", GetLastError());
            for k in 0..2 {
                isolate(base + k * w, w).expect("isolating a window");
                let q = VirtualAlloc2(std::ptr::null_mut(), (base + k * w) as _, w as usize, MEM_RESERVE | MEM_REPLACE_PLACEHOLDER | MEM_WRITE_WATCH, PAGE_NOACCESS, std::ptr::null_mut(), 0);
                assert!(!q.is_null(), "a reserve-only write-watched allocation in window {k}: error {}", GetLastError());
            }
            let (a, n) = (base + w - 0x4000, 0x8000usize);
            // Calls across the two allocations.
            let commit = !VirtualAlloc(a as _, n, MEM_COMMIT, PAGE_READWRITE).is_null();
            let commit_err = if commit { 0 } else { GetLastError() };
            for k in 0..2 {
                let (s, e) = (a.max(base + k * w), (a + n as u64).min(base + (k + 1) * w));
                assert!(!VirtualAlloc(s as _, (e - s) as usize, MEM_COMMIT, PAGE_READWRITE).is_null(), "commit inside window {k}: error {}", GetLastError());
            }
            let mut old = 0u32;
            let protect = VirtualProtect(a as _, n, PAGE_READONLY, &mut old) != 0;
            let protect_err = if protect { 0 } else { GetLastError() };
            for k in 0..2 {
                let (s, e) = (a.max(base + k * w), (a + n as u64).min(base + (k + 1) * w));
                assert!(VirtualProtect(s as _, (e - s) as usize, PAGE_READWRITE, &mut old) != 0, "protect inside window {k}: error {}", GetLastError());
            }
            // Committing reads as no write; writes are reported per window.
            let take = |at: u64| -> Vec<u64> {
                let mut addrs = [std::ptr::null_mut::<std::ffi::c_void>(); 64];
                let (mut count, mut gran) = (addrs.len(), 0u32);
                assert_eq!(GetWriteWatch(1, at as _, w as usize, addrs.as_mut_ptr(), &mut count, &mut gran), 0, "query at {at:#x}: error {}", GetLastError());
                addrs[..count].iter().map(|&x| x as u64 - at).collect()
            };
            assert_eq!((take(base), take(base + w)), (vec![], vec![]), "marks after committing");
            std::ptr::write_volatile((a + 0x1000) as *mut u32, 1);
            std::ptr::write_volatile((a + 0x5000) as *mut u32, 2);
            assert_eq!((take(base), take(base + w)), (vec![w - 0x3000], vec![0x1000]), "pages written");
            let decommit = VirtualFree(a as _, n, MEM_DECOMMIT) != 0;
            let decommit_err = if decommit { 0 } else { GetLastError() };
            eprintln!("windowed_private_allocations: across two allocations commit {commit} (error {commit_err}), protect {protect} (error {protect_err}), decommit {decommit} (error {decommit_err})");
            for k in 0..2 {
                let (s, e) = (a.max(base + k * w), (a + n as u64).min(base + (k + 1) * w));
                assert!(VirtualFree(s as _, (e - s) as usize, MEM_DECOMMIT) != 0, "decommit inside window {k}: error {}", GetLastError());
            }
            // Committed again: zeros, and no marks.
            assert!(!VirtualAlloc((a + 0x4000) as _, 0x4000, MEM_COMMIT, PAGE_READWRITE).is_null());
            assert_eq!(std::ptr::read_volatile((a + 0x5000) as *const u32), 0, "a decommitted page committed again");
            let again = take(base + w);
            eprintln!("windowed_private_allocations: marks after decommitting and committing again {again:x?}");
            // A partly committed allocation back to a placeholder, coalesced
            // with the untouched third window; a view could go there.
            assert!(VirtualFree((base + w) as _, w as usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0, "releasing a partly committed allocation to a placeholder: error {}", GetLastError());
            assert!(VirtualFree((base + w) as _, (2 * w) as usize, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) != 0, "coalescing: error {}", GetLastError());
            let sec = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, (2 * w) as u32, std::ptr::null());
            let v = MapViewOfFile3(sec, GetCurrentProcess(), (base + w) as _, 0, (2 * w) as usize, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert!(!v.Value.is_null(), "a view where the allocation was: error {}", GetLastError());
            UnmapViewOfFile2(GetCurrentProcess(), v, 0);
            windows_sys::Win32::Foundation::CloseHandle(sec);
            VirtualFree(base as _, 0, MEM_RELEASE);
            VirtualFree((base + w) as _, 0, MEM_RELEASE);
        }
    }

    /// The system tells which pages were written since the last look, each once, however many.
    #[test]
    fn written_pages_are_told_once() {
        let (va, n) = (0x5400_0000_0000u64, 40u64 << 20);
        // SAFETY: an address range nothing else here uses.
        unsafe {
            let p = VirtualAlloc2(std::ptr::null_mut(), va as _, n as usize, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0);
            assert!(!p.is_null(), "a placeholder: error {}", GetLastError());
            map_watched(va, n).unwrap();
            let put = |a: u64| (a as *mut u32).write_volatile(1);
            let told = || {
                let mut l = Vec::new();
                written(va, n, &mut l);
                l
            };
            told();
            assert_eq!(told(), vec![]);
            [0x10, 0x1FFC, 0x5000, 0x3_0008].map(|o| put(va + o));
            assert_eq!(told(), vec![(va, 0x2000), (va + 0x5000, 0x1000), (va + 0x3_0000, 0x1000)]);
            assert_eq!(told(), vec![], "each once");
            // More than one call's worth, every other page, then all of them.
            for k in 0..5000 {
                put(va + k * 0x2000);
            }
            let l = told();
            assert_eq!((l.len(), l[4999]), (5000, (va + 4999 * 0x2000, 0x1000)));
            for k in 0..n >> 12 {
                put(va + (k << 12));
            }
            assert_eq!(told(), vec![(va, n)]);
            VirtualFree(va as _, 0, MEM_RELEASE);
        }
    }

    /// Watched memory taken apart: two of its kind with what was in it, each of which can go by itself.
    #[test]
    fn watched_memory_in_two_pieces() {
        let (va, n, at) = (0x5600_0000_0000u64, 4u64 << 20, 0x5600_0010_0000u64);
        // SAFETY: an address range nothing else here uses.
        unsafe {
            let p = VirtualAlloc2(std::ptr::null_mut(), va as _, n as usize, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0);
            assert!(!p.is_null(), "a placeholder: error {}", GetLastError());
            map_watched(va, n).unwrap();
            let there = [va + 8, at - 4, at, va + n - 4];
            there.iter().enumerate().for_each(|(k, &a)| (a as *mut u32).write_volatile(k as u32 + 7));
            let v = crate::mem::Vma { start: va, size: n, kind: crate::mem::VmaKind::Direct, prot: 0xf3, phys: 0, mtype: 0, name: "test".into(), slots: WATCHED, off: 0, born: 0 };
            crate::mem::watched_split(&v, at).unwrap();
            assert_eq!(there.map(|a| (a as *const u32).read_volatile()), [7, 8, 9, 10]);
            unmap_loose(va, at - va).unwrap();
            let mut l = Vec::new();
            written(at, va + n - at, &mut l);
            assert_eq!(l, vec![(at, va + n - at)], "all of it is new to the card's copy");
            (at as *mut u32).write_volatile(11);
            l.clear();
            written(at, va + n - at, &mut l);
            assert_eq!((l, (there[3] as *const u32).read_volatile()), (vec![(at, 0x1000)], 10));
            unmap_loose(at, va + n - at).unwrap();
            VirtualFree(va as _, 0, MEM_RELEASE);
            VirtualFree(at as _, 0, MEM_RELEASE);
        }
    }

    /// Memory lent for addresses with nothing behind them: filled at its alias, there for the guest in one step, away again
    /// with what it holds, and gone.
    #[test]
    fn a_loan_appears_whole_and_goes() {
        const K64: u64 = 0x1_0000;
        let (va, n) = (0x5200_0000_0000u64 + 2 * K64, 4 * K64);
        let there = |a: u64| unsafe {
            let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(a as _, &mut m, std::mem::size_of_val(&m)) != 0 && m.State == MEM_COMMIT
        };
        // SAFETY: address ranges nothing else here uses, read and written only while memory is there.
        unsafe {
            for at in [va - 2 * K64, alias_of(va - 2 * K64, 0)] {
                let p = VirtualAlloc2(std::ptr::null_mut(), at as _, (16 * K64) as usize, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0);
                assert!(!p.is_null(), "a placeholder at {at:#x}: error {}", GetLastError());
            }
            let word = |a: u64| (a as *const u64).read_volatile();
            let put = |a: u64, v: u64| (a as *mut u64).write_volatile(v);
            let mut l = Loan::new(va, n).unwrap();
            put(l.host() + 0x2_1000, 0x1234);
            assert!(there(l.host()) && !there(va), "nobody sees it yet");
            l.show().unwrap();
            assert!(there(va) && there(va + n - 1) && !there(va - 1) && !there(va + n));
            assert_eq!((word(va + 0x2_1000), word(va)), (0x1234, 0));
            put(va + 8, 77);
            l.hide().unwrap();
            assert!(!there(va) && word(l.host() + 8) == 77, "hidden, not lost");
            // Another right behind it, meanwhile.
            let mut m = Loan::new(va + n, K64).unwrap();
            m.show().unwrap();
            put(va + n, 5);
            l.show().unwrap();
            assert_eq!((word(va + 8), word(va + n)), (77, 5));
            drop(m);
            assert!(!there(va + n) && there(va + n - 1));
            drop(l);
            assert!(!there(va) && !there(alias_of(va, 0)));
            let mut l = Loan::new(va, 2 * n).unwrap();
            l.show().unwrap();
            assert_eq!((word(va + 8), word(va + 0x2_1000), word(va + n)), (0, 0, 0), "zeros again, whatever lay there");
        }
    }

    /// Views, splits, aliases and contents that follow the section pages,
    /// in a private test range.
    #[test]
    fn views_follow_section_pages() {
        let base = 0x6000_0000_0000u64;
        reserve(base, 1 << 30, 64 << 20, 64 << 20).expect("reserving the test range");
        let k = 16u64 << 10;
        // A view at offset 0, written; unmapped; mapped elsewhere: same data.
        map_view(base, 4 * k, Sec::Dmem, 0, PAGE_READWRITE).unwrap();
        unsafe { std::ptr::write_volatile((base + k) as *mut u32, 0xDEAD_BEEF) };
        unmap_view(base).unwrap();
        map_view(base + (1 << 20), 4 * k, Sec::Dmem, 0, PAGE_READWRITE).unwrap();
        assert_eq!(unsafe { std::ptr::read_volatile((base + (1 << 20) + k) as *const u32) }, 0xDEAD_BEEF);
        // Its alias shows the same pages; writes through either show in both.
        let slot = map_alias(base + (1 << 20), 4 * k, Sec::Dmem, 0).unwrap();
        let al = alias_of(base + (1 << 20), slot);
        assert_eq!(unsafe { std::ptr::read_volatile((al + k) as *const u32) }, 0xDEAD_BEEF);
        unsafe { std::ptr::write_volatile((al + 2 * k) as *mut u32, 7) };
        assert_eq!(unsafe { std::ptr::read_volatile((base + (1 << 20) + 2 * k) as *const u32) }, 7);
        // Splitting a view: unmap it, map two views over the same offsets.
        unmap_view(base + (1 << 20)).unwrap();
        map_view(base + (1 << 20), k, Sec::Dmem, 0, PAGE_READWRITE).unwrap();
        map_view(base + (1 << 20) + k, 3 * k, Sec::Dmem, k, PAGE_READWRITE).unwrap();
        assert_eq!(unsafe { std::ptr::read_volatile((base + (1 << 20) + k) as *const u32) }, 0xDEAD_BEEF);
        // A new mapping where an alias is still referenced takes another slot.
        let slot2 = map_alias(base + (1 << 20), k, Sec::Dmem, 0).unwrap();
        assert_ne!(slot, slot2);
        assert_eq!(alias_slot_for(base + (1 << 20), 4 * k), Some(slot));
        assert_eq!(alias_slot_for(base + (1 << 20), k), Some(slot.min(slot2)));
        assert_eq!(alias_slot_for(base + (1 << 20), 5 * k), None);
        // Bridging: an alias of the next view in the first one's slot makes
        // that slot cover both.
        assert!(!alias_free(base + (1 << 20), k, slot));
        assert!(alias_free(base + (1 << 20) + 4 * k, k, slot));
        map_alias_in(base + (1 << 20) + 4 * k, k, Sec::Dmem, 4 * k, slot).unwrap();
        assert!(alias_covers(base + (1 << 20) + 4 * k, k, slot));
        assert!(map_alias_in(base + (1 << 20) + 4 * k, k, Sec::Dmem, 4 * k, slot).is_err(), "taken");
        assert_eq!(alias_slot_for(base + (1 << 20), 5 * k), Some(slot));
        // Unmapped placeholders coalesce for a larger view.
        unmap_view(base + (1 << 20)).unwrap();
        unmap_view(base + (1 << 20) + k).unwrap();
        map_view(base + (1 << 20), 4 * k, Sec::Anon, 0, PAGE_READWRITE).unwrap();
        unmap_view(base + (1 << 20)).unwrap();
        // The anonymous allocator coalesces.
        let a = anon_alloc(k).unwrap();
        let b = anon_alloc(2 * k).unwrap();
        anon_free(a, k);
        anon_free(b, 2 * k);
        assert_eq!(anon_alloc(64 << 20), Some(0));
        // A new view of anonymous offsets freed after use reads zeros.
        let at = base + (2 << 20);
        map_new_view(at, 4 * k, Sec::Anon, 0, PAGE_READWRITE).unwrap();
        unsafe { std::ptr::write_volatile((at + k) as *mut u32, 5) };
        unmap_view(at).unwrap();
        anon_free(0, 64 << 20);
        assert_eq!(anon_alloc(4 * k), Some(0));
        map_new_view(at, 4 * k, Sec::Anon, 0, PAGE_READWRITE).unwrap();
        assert_eq!(unsafe { std::ptr::read_volatile((at + k) as *const u32) }, 0);
        unmap_view(at).unwrap();
        // Direct memory keeps its contents across mappings until it is
        // allocated again; then its next mapping reads zeros.
        let at = base + (3 << 20);
        map_new_view(at, 4 * k, Sec::Dmem, 8 * k, PAGE_READWRITE).unwrap();
        unsafe { std::ptr::write_volatile(at as *mut u32, 9) };
        unmap_view(at).unwrap();
        map_new_view(at, 4 * k, Sec::Dmem, 8 * k, PAGE_READWRITE).unwrap();
        assert_eq!(unsafe { std::ptr::read_volatile(at as *const u32) }, 9);
        unmap_view(at).unwrap();
        dmem_allocated(8 * k, 4 * k);
        map_new_view(at, 4 * k, Sec::Dmem, 8 * k, PAGE_READWRITE).unwrap();
        assert_eq!(unsafe { std::ptr::read_volatile(at as *const u32) }, 0);
        unmap_view(at).unwrap();
    }

    #[test]
    fn range_sets() {
        let mut m = BTreeMap::new();
        rs_add(&mut m, 10, 20);
        rs_add(&mut m, 30, 40);
        rs_add(&mut m, 20, 25);
        assert_eq!(m.iter().map(|(&a, &b)| (a, b)).collect::<Vec<_>>(), vec![(10, 25), (30, 40)]);
        rs_add(&mut m, 5, 35);
        assert_eq!(m.iter().map(|(&a, &b)| (a, b)).collect::<Vec<_>>(), vec![(5, 40)]);
        assert_eq!(rs_take(&mut m, 10, 20), vec![(10, 20)]);
        assert_eq!(m.iter().map(|(&a, &b)| (a, b)).collect::<Vec<_>>(), vec![(5, 10), (20, 40)]);
        assert_eq!(rs_take(&mut m, 0, 30), vec![(5, 10), (20, 30)]);
        assert_eq!(m.iter().map(|(&a, &b)| (a, b)).collect::<Vec<_>>(), vec![(30, 40)]);
        assert_eq!(rs_take(&mut m, 50, 60), vec![]);
        assert_eq!(rs_take(&mut m, 35, 45), vec![(35, 40)]);
        assert_eq!(m.iter().map(|(&a, &b)| (a, b)).collect::<Vec<_>>(), vec![(30, 35)]);
    }
}
