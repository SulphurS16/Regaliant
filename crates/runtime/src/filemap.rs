//! Files the game keeps whole in its memory lie there as the disk has them.
//!
//! The engine reads most of its files whole into a piece of its heap (`ResourceFactoryResourceLoader::PrepareForLoad`, 0x8ae3f0) and what it makes of them often keeps that piece for good: 71 sound banks with
//! 622 MiB and 2,100 animations with 380 MiB in 1-1, of which 8 were touched in eight seconds (2026-12-26, `heapwho`). They were copied into memory the card shared, which the system can't take back.
//!
//! So such a piece is an address of ours, and the read shows the file itself there: a view of it, read only. The system brings in what is touched, and has it from the file again whenever it needs the
//! room for something else; none of it has to be promised. What the game writes into such a file (addresses put in, a zero behind a text) becomes a copy of that page alone (`touch`).
//! After a place has been put together the views leave the program's memory once (`rest`), and what is used comes back by itself, from the system's own store as long as nobody else wants that memory.
//!
//! **Meshes** are copied out of such a file into pieces of their own: their sections (`CMesh`, 0xaa1f70) and their indices (0xac26c0), which the card has copies of from then on. They are another view of
//! the same file, from where they stand in it (`again`), and only the page with the sections' addresses is a copy.
//!
//! What can't be shown so (files of the port's own, a game in an archive, a part of a file) is read as ever, into memory of the process alone.
//!
//! `DS_FILE_VIEWS=0`: every file is read into the engine's own heap, as until 2026-12-26.

use parking_lot::{Mutex, RwLock};
use std::collections::{BTreeMap, VecDeque};
use std::os::windows::io::AsRawHandle;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::CloseHandle;
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3, PAGE_READONLY, PAGE_WRITECOPY, PrefetchVirtualMemory, UnmapViewOfFile2, VirtualProtect,
    VirtualUnlock, WIN32_MEMORY_RANGE_ENTRY,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Where they lie: behind the textures' addresses (`render::pixels`), where neither the game's own mappings nor the card's table reach.
const FROM: u64 = 0x40_0000_0000;
const UPTO: u64 = 0x60_0000_0000;
const GRAIN: u64 = 64 << 10;
const PAGE: u64 = 4 << 10;
/// Smaller ones share the engine's heap: a view takes whole pieces of 64 KiB of addresses, and the system's own books for each.
const LEAST: u64 = 64 << 10;

/// The engine's allocate (size, tag, alignment, flags), and where a file's piece is asked for.
const ALLOCATE: u32 = 0x7f9cf0;
const SITE: u32 = 0x8aea89;
type Allocate = extern "sysv64" fn(u64, u64, u32, u32) -> u64;

/// A view is written into page by page; from so many on all of it may be (the system promises memory for the whole of it then).
const MANY: u32 = 16;
/// So long after it came a view leaves the program's memory; looked after again after a while.
const NEW: Duration = Duration::from_secs(8);
const AGAIN: Duration = Duration::from_secs(45);
/// So long an address given up shows what it did, for whoever still looks there.
const REST: Duration = Duration::from_millis(500);

enum Shows {
    /// Nothing so far: addresses.
    Nothing,
    /// A file, so many bytes of addresses of it (whole pages); its number; how many bytes of it, from where in it; pages written into; when it leaves next.
    File { len: u64, id: u32, size: u64, from: u64, written: Written, next: Instant },
    /// Memory of the process alone (`sections::map_loose`).
    Plain,
}

/// What of a view was written into: how many times a page was, and from where to where (addresses; none: from the last to the first).
struct Written([AtomicU64; 3]);
impl Written {
    fn new() -> Written {
        Written([AtomicU64::new(0), AtomicU64::new(u64::MAX), AtomicU64::new(0)])
    }
    fn note(&self, a: u64, n: u64) {
        self.0[1].fetch_min(a, Relaxed);
        self.0[2].fetch_max(a + n, Relaxed);
    }
    /// What of [a, b) may have been.
    fn of(&self, a: u64, b: u64) -> Option<(u64, u64)> {
        let (x, y) = (self.0[1].load(Relaxed).max(a), self.0[2].load(Relaxed).min(b));
        (x < y).then_some((x, y))
    }
}

struct Piece {
    /// Its addresses, whole 64 KiB; what was asked for; the address the engine was given.
    size: u64,
    asked: u64,
    given: u64,
    shows: Shows,
    /// Memory behind the view's last page, where more was asked for than the file has.
    tail: Option<(u64, u64)>,
}

static PIECES: RwLock<BTreeMap<u64, Piece>> = RwLock::new(BTreeMap::new());
/// Given up: until when they stay.
static RESTING: Mutex<VecDeque<(Instant, u64)>> = Mutex::new(VecDeque::new());
/// One past the last address of theirs (0: there are none).
static END: AtomicU64 = AtomicU64::new(0);
/// Views made, their bytes, those not possible, pages written into, touches where nothing lies any more, times views left the program's memory, their bytes; parts not shown again because they were
/// changed, those that are, those that lie elsewhere.
static COUNTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

fn ours(a: u64) -> bool {
    a >= FROM && a < END.load(Relaxed)
}

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_FILE_VIEWS").map_or(true, |v| v.trim() != "0"))
}

fn why(what: &str) -> String {
    format!("{what}: {}", std::io::Error::last_os_error())
}

/// In place of the engine's allocate at `SITE`: addresses for a file.
extern "sysv64" fn allocate(size: u64, tag: u64, align: u32, flags: u32) -> u64 {
    if size >= LEAST && align as u64 <= GRAIN {
        if let Some(at) = crate::hle::libs::fiber::with_room(|| take(size)) {
            return at;
        }
    }
    // SAFETY: the engine's function at its place in the module, as this call names it.
    let game: Allocate = unsafe { std::mem::transmute(crate::own::base() + ALLOCATE as u64) };
    game(size, tag, align, flags)
}

/// The calls answered here (`own::calls`).
pub fn calls() -> Vec<crate::own::Call> {
    if !on() {
        return Vec::new();
    }
    vec![crate::own::Call { at: SITE, of: ALLOCATE, name: "a file's memory", ours: allocate as Allocate as usize }]
}

fn take(asked: u64) -> Option<u64> {
    static TEND: std::sync::Once = std::sync::Once::new();
    TEND.call_once(|| {
        let _ = std::thread::Builder::new().name("file-views".into()).spawn(tend);
    });
    let size = asked.next_multiple_of(GRAIN);
    let at = match crate::mem::MEM.lock().alloc_addresses(FROM, UPTO, size, false, "a file of the game's") {
        Ok(at) => at,
        Err(e) => {
            crate::warn!("files: no addresses for {size:#x} bytes ({e:?}): the engine's own heap");
            return None;
        }
    };
    END.fetch_max(at + size, Relaxed);
    PIECES.write().insert(at, Piece { size, asked, given: at, shows: Shows::Nothing, tail: None });
    Some(at)
}

/// [offset, offset + size) of a file of `whole` bytes, number `id`, is to stand at `dest`. True: it does, the file itself is shown there. `file` opens it (none: it isn't a file by itself).
pub fn read(id: u32, whole: u64, dest: u64, size: u64, offset: u64, file: &dyn Fn() -> Option<std::sync::Arc<std::fs::File>>) -> bool {
    if !ours(dest) {
        return false;
    }
    let came = shown(id, whole, dest, size, offset, file);
    if let Some(len) = came.filter(|&n| n > 0) {
        // (Read now, in large pieces, by whoever asked for it, and with nobody waiting: page by page as it is touched would take many times as long.)
        let r = WIN32_MEMORY_RANGE_ENTRY { VirtualAddress: dest as _, NumberOfBytes: len as usize };
        // SAFETY: a stretch of our own addresses; it only asks for what lies there.
        unsafe { PrefetchVirtualMemory(GetCurrentProcess(), 1, &r, 0) };
    }
    came.is_some()
}

/// `read`, and how many bytes were put there just now (0: they were there before).
fn shown(id: u32, whole: u64, dest: u64, size: u64, offset: u64, file: &dyn Fn() -> Option<std::sync::Arc<std::fs::File>>) -> Option<u64> {
    let fits = |at: u64, asked: u64| dest == at && offset == 0 && whole >= LEAST && whole <= asked;
    // (Opened before the lock is taken: whoever watches over files, as Windows' own guard does, may take a while with each, and one after another they'd hold up every load. Seen on 2026-12-27: 2.5 s before the
    // first logo.)
    let of = |f: std::sync::Arc<std::fs::File>| Section::of(&f);
    let ready = {
        let g = PIECES.read();
        let (&at, p) = g.range(..=dest).next_back().filter(|x| dest < x.0 + x.1.size)?;
        fits(at, p.asked) && !matches!(p.shows, Shows::File { id: has, .. } if has == id)
    };
    let mut ready = ready.then(|| file().map(of));
    let mut g = PIECES.write();
    let (&at, p) = g.range_mut(..=dest).next_back().filter(|x| dest < x.0 + x.1.size)?;
    if let Shows::File { id: has, .. } = p.shows {
        // (Another part of the same one.)
        if has == id && p.given == at && dest - at == offset && offset + size <= whole {
            return Some(0);
        }
        // (The engine uses the piece again, for the next file.)
        if let Err(e) = clear(at, p) {
            crate::error!("files: the view at {at:#x} can't be taken away: {e}");
            return None;
        }
    }
    if matches!(p.shows, Shows::Nothing) && fits(at, p.asked) {
        match ready.take().unwrap_or_else(|| file().map(of)).unwrap_or_else(|| Err(String::new())).and_then(|f| show(at, p, &f, 0, whole)) {
            Ok(len) => {
                p.shows = Shows::File { len, id, size: whole, from: 0, written: Written::new(), next: Instant::now() + NEW };
                COUNTS[0].fetch_add(1, Relaxed);
                COUNTS[1].fetch_add(len, Relaxed);
                return Some(len);
            }
            Err(e) => {
                if COUNTS[2].fetch_add(1, Relaxed) < 8 && !e.is_empty() {
                    crate::warn!("files: a file of {whole:#x} bytes can't be shown at {at:#x}, it is read: {e}");
                }
            }
        }
    }
    if let Err(e) = plain(at, p) {
        crate::error!("files: no memory at {at:#x}: {e}");
    }
    None
}

/// What views of an open file are made of.
struct Section(windows_sys::Win32::Foundation::HANDLE);
impl Section {
    fn of(f: &std::fs::File) -> Result<Section, String> {
        // SAFETY: a file that is open.
        let s = unsafe { CreateFileMappingW(f.as_raw_handle() as _, std::ptr::null(), PAGE_READONLY, 0, 0, std::ptr::null()) };
        if s.is_null() { Err(why("a section of it")) } else { Ok(Section(s)) }
    }
}
impl Drop for Section {
    fn drop(&mut self) {
        // SAFETY: our own handle, which isn't needed beside its views.
        unsafe { CloseHandle(self.0) };
    }
}

/// The view of `size` bytes of a file from `from` on (whole 64 KiB) at `at`, with memory behind it where more was asked for. How many bytes of addresses it takes.
fn show(at: u64, p: &mut Piece, f: &Section, from: u64, size: u64) -> Result<u64, String> {
    let len = size.next_multiple_of(PAGE);
    crate::sections::isolate(at, len)?;
    // SAFETY: a view of a section into a placeholder just as large.
    unsafe {
        // (Its bytes, not whole pages: a view may not reach beyond the file's end. The rest of the last page is there all the same.)
        let v = MapViewOfFile3(f.0, GetCurrentProcess(), at as _, from, size as usize, MEM_REPLACE_PLACEHOLDER, PAGE_READONLY, std::ptr::null_mut(), 0);
        if v.Value.is_null() {
            return Err(why("its view"));
        }
    }
    if p.asked > len {
        behind(at, p, len)?;
    }
    Ok(len)
}

/// Memory of the process behind a view of `len` bytes, to the piece's end.
fn behind(at: u64, p: &mut Piece, len: u64) -> Result<(), String> {
    if p.tail.is_none() && p.size > len {
        crate::sections::map_loose(at + len, p.size - len)?;
        p.tail = Some((at + len, p.size - len));
    }
    Ok(())
}

/// The `n` bytes at `src`, which lie in a file shown here, once more by themselves, to be written into without the file's own view seeing it: where. None: they aren't as the file has them.
pub fn again(src: u64, n: u64) -> Option<u64> {
    // (At any byte: what lies in it was put there for addresses of eight, and lies as well at others for this processor.)
    if n < LEAST {
        return None;
    }
    if !ours(src) {
        COUNTS[9].fetch_add(1, Relaxed);
        return None;
    }
    let (id, at, changed) = {
        let g = PIECES.read();
        let (&a, p) = g.range(..=src).next_back().filter(|x| src < x.0 + x.1.size)?;
        match &p.shows {
            Shows::File { id, size, from, written, .. } if src - a + n <= *size => (*id, from + (src - a), written.of(src, src + n)),
            _ => return None,
        }
    };
    let f = crate::hle::libs::ampr::opened(id)?;
    // (Pages written into: a zero behind the file's last byte is all there is as a rule. What stands there has to be what the file has.)
    if let Some((x, y)) = changed {
        use std::os::windows::fs::FileExt;
        let mut b = vec![0u8; (y - x) as usize];
        // SAFETY: a part of the view, readable.
        let same = f.seek_read(&mut b, at + (x - src)).is_ok_and(|n| n == b.len()) && unsafe { std::slice::from_raw_parts(x as *const u8, b.len()) } == &b[..];
        if !same {
            COUNTS[7].fetch_add(1, Relaxed);
            return None;
        }
    }
    let (from, into) = (at & !(GRAIN - 1), at & (GRAIN - 1));
    let asked = into + n;
    let base = take(asked)?;
    let f = Section::of(&f);
    let mut g = PIECES.write();
    let p = g.get_mut(&base)?;
    match f.and_then(|f| show(base, p, &f, from, asked)) {
        Ok(len) => {
            p.given = base + into;
            p.shows = Shows::File { len, id, size: asked, from, written: Written::new(), next: Instant::now() + NEW };
            COUNTS[0].fetch_add(1, Relaxed);
            COUNTS[1].fetch_add(len, Relaxed);
            COUNTS[8].fetch_add(1, Relaxed);
            Some(base + into)
        }
        Err(e) => {
            if COUNTS[2].fetch_add(1, Relaxed) < 8 {
                crate::warn!("files: {n:#x} bytes at {src:#x} can't be shown again: {e}");
            }
            drop(g);
            RESTING.lock().push_back((Instant::now(), base));
            None
        }
    }
}

/// What a stream of the engine's (over memory, as a file's piece is read through) has at hand: where the next byte lies, how many follow. (The next one's place +0x108, how many there are +0x110, their
/// memory +0x120, how many were read in all +0x130: 0x813130.)
unsafe fn at_hand(stream: u64) -> (u64, u64) {
    use crate::own::rd;
    // SAFETY: the caller's stream.
    unsafe {
        let (pos, end) = (rd::<u64>(stream + 0x108), rd::<u64>(stream + 0x110));
        (rd::<u64>(stream + 0x120) + pos, end.saturating_sub(pos))
    }
}
/// It has read so many bytes more.
unsafe fn went(stream: u64, n: u64) {
    // SAFETY: the caller's stream.
    unsafe {
        for at in [0x108, 0x130] {
            let p = (stream + at) as *mut u64;
            p.write(p.read() + n);
        }
    }
}

/// A mesh's sections: how many bytes (u32), then these: how many sections, for each 24 bytes with where it begins at +0x10 (from the first byte on: made an address here), a mark at +0xe.
extern "sysv64" fn sections(this: u64, stream: u64) -> u64 {
    let shown = || -> Option<u64> {
        // SAFETY: the engine's stream, and what it says lies in it.
        unsafe {
            let (at, left) = at_hand(stream);
            let n = (left >= 4).then(|| (at as *const u32).read_unaligned() as u64)?;
            let m = again(at + 4, n).filter(|_| left - 4 >= n)?;
            let count = (m as *const u32).read_unaligned() as u64;
            system(m, 8 + 24 * count);
            for e in (0..count).map(|k| m + 24 * k) {
                let (p, mark) = ((e + 0x10) as *mut u64, (e + 0xe) as *mut u8);
                p.write_unaligned((p as *const u32).read_unaligned() as u64 + m);
                mark.write(mark.read() & 0xfd);
            }
            went(stream, 4 + n);
            Some(m)
        }
    };
    match crate::hle::libs::fiber::with_room(shown) {
        Some(m) => {
            // SAFETY: the engine's object, one address.
            unsafe { (this as *mut u64).write(m) };
            this
        }
        None => own::sections().map_or(this, |f| f(this, stream)),
    }
}

/// A mesh's indices: their kind (u32; 1: of two bytes), how many (u32), then these.
extern "sysv64" fn indices(this: u64, stream: u64) -> u64 {
    let shown = || -> Option<()> {
        // SAFETY: as `sections`.
        unsafe {
            let (at, left) = at_hand(stream);
            let w = (left >= 8).then(|| (at as *const [u32; 2]).read_unaligned())?;
            // (As 0x813130 is told there: whichever kind isn't 1 takes four bytes; what 0 asks memory for is the same.)
            let n = (w[1] as u64) << if w[0] == 1 { 1 } else { 2 };
            let m = again(at + 8, n).filter(|_| w[0] <= 1 && left - 8 >= n)?;
            (this as *mut [u32; 2]).write(w);
            ((this + 8) as *mut u64).write(m);
            went(stream, 8 + n);
            Some(())
        }
    };
    if crate::hle::libs::fiber::with_room(shown).is_none() {
        own::indices().map(|f| f(this, stream));
    }
    0
}

crate::own::own! {
    sections (also): 0xaa1f70, fn(u64, u64) -> u64, sections;
    indices (also): 0xac26c0, fn(u64, u64) -> u64, indices;
}

/// The functions answered here (`own::all`).
pub fn functions() -> Vec<crate::own::Replace> {
    if on() { table() } else { Vec::new() }
}

/// Nothing is shown at `at` any more.
fn clear(at: u64, p: &mut Piece) -> Result<(), String> {
    if let Some((a, n)) = p.tail.take() {
        crate::sections::unmap_loose(a, n)?;
    }
    match std::mem::replace(&mut p.shows, Shows::Nothing) {
        Shows::Nothing => {}
        Shows::Plain => crate::sections::unmap_loose(at, p.size)?,
        Shows::File { .. } => {
            // SAFETY: the view made by `show`.
            if unsafe { UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: at as _ }, MEM_PRESERVE_PLACEHOLDER) } == 0 {
                return Err(why("taking its view away"));
            }
        }
    }
    Ok(())
}

/// Memory of the process alone for all of the piece, or behind the file in it, there where it is touched.
fn plain(at: u64, p: &mut Piece) -> Result<(), String> {
    match p.shows {
        Shows::Nothing => {
            crate::sections::map_loose(at, p.size)?;
            p.shows = Shows::Plain;
        }
        Shows::File { len, .. } => behind(at, p, len)?,
        Shows::Plain => {}
    }
    Ok(())
}

/// Somebody touches `addr`, and there was no memory for it, or none to be written to. True: there is now, the access is tried again. (Asked by the exception handler.)
pub fn touch(addr: u64, write: bool) -> bool {
    if !ours(addr) {
        return false;
    }
    if let Some((&at, p)) = PIECES.read().range(..=addr).next_back().filter(|x| addr < x.0 + x.1.size)
        && let Shows::File { len, written, .. } = &p.shows
        && addr < at + len
    {
        if !write {
            return false;
        }
        let n = written.0[0].fetch_add(1, Relaxed) + 1;
        let (a, n) = if n >= MANY as u64 { (at, *len) } else { (addr & !(PAGE - 1), PAGE) };
        written.note(a, n);
        COUNTS[3].fetch_add(1, Relaxed);
        return writable(a, n);
    }
    // (Memory of the process: `sections::loose_touch` brings it. Where nothing is yet, or nothing any more, that needs it made first.)
    let mut g = PIECES.write();
    match g.range_mut(..=addr).next_back().filter(|x| addr < x.0 + x.1.size) {
        Some((&at, p)) => plain(at, p).is_ok() && crate::sections::loose_touch(addr),
        None => {
            // (A stale pointer: harmless on the console, where the memory stays. Zeros here.)
            let at = addr & !(GRAIN - 1);
            if COUNTS[4].fetch_add(1, Relaxed) < 8 {
                crate::warn!("files: {addr:#x} is {} where no file is shown any more", if write { "written" } else { "read" });
            }
            crate::sections::map_loose(at, GRAIN).is_ok() && crate::sections::loose_touch(addr)
        }
    }
}

/// Pages of a view become copies as they are written.
fn writable(a: u64, n: u64) -> bool {
    let mut old = 0;
    // SAFETY: pages of a view of ours.
    unsafe { VirtualProtect(a as _, n as usize, PAGE_WRITECOPY, &mut old) != 0 }
}

/// The system itself is about to read or write [a, a + n) (a file read into it): no fault would come to us, so what `touch` does for everybody else is done before. Where nothing is yet the piece gets its memory
/// (`sections::loose_here`, asked next, puts the pages there), and a view's pages may be written into.
/// (Until 0.3.0 the first was left out. What is unpacked from an archive is written by the port and brought its memory page by page, but a block the archive keeps as it is goes from the disk straight to its
/// place: error 998, a file of the game's not loaded, a black window at every start, GitHub issue 83.)
pub fn system(a: u64, n: u64) {
    if n == 0 || !ours(a) {
        return;
    }
    let bare = PIECES.read().range(..=a).next_back().filter(|x| a < x.0 + x.1.size).is_some_and(|(&at, p)| match p.shows {
        Shows::Nothing => true,
        Shows::File { len, .. } => a + n > at + len && p.tail.is_none(),
        Shows::Plain => false,
    });
    if bare
        && let Some((&at, p)) = PIECES.write().range_mut(..=a).next_back().filter(|x| a < x.0 + x.1.size)
        && let Err(e) = plain(at, p)
    {
        crate::error!("files: no memory at {at:#x}: {e}");
    }
    let g = PIECES.read();
    if let Some((&at, p)) = g.range(..=a).next_back().filter(|x| a < x.0 + x.1.size)
        && let Shows::File { len, written, .. } = &p.shows
    {
        let (x, y) = (a & !(PAGE - 1), (a + n).next_multiple_of(PAGE).min(at + len));
        if x < y {
            written.note(x, y - x);
            writable(x, y - x);
        }
    }
}

/// Whether `a` lies in one of these: the card sees nothing there.
pub fn is_ours(a: u64) -> bool {
    ours(a)
}

/// The engine gives `memory` up: whether it was one of these.
pub fn gone(memory: u64) -> bool {
    if !ours(memory) {
        return false;
    }
    let Some(at) = PIECES.read().range(..=memory).next_back().filter(|x| x.1.given == memory).map(|x| *x.0) else { return false };
    RESTING.lock().push_back((Instant::now() + REST, at));
    true
}

/// Looks after them for as long as the game runs: what was given up goes, and views that have been there for a while leave the program's memory.
fn tend() {
    loop {
        std::thread::sleep(Duration::from_millis(50));
        let now = Instant::now();
        let due: Vec<u64> = {
            let mut l = RESTING.lock();
            let n = l.iter().take_while(|x| x.0 <= now).count();
            l.drain(..n).map(|x| x.1).collect()
        };
        for at in due {
            let gone = PIECES.write().remove(&at);
            let Some(mut p) = gone else { continue };
            match clear(at, &mut p) {
                Ok(()) => crate::mem::MEM.lock().free_addresses(at, p.size),
                // (Its addresses aren't used again.)
                Err(e) => crate::error!("files: what lay at {at:#x} can't be taken away: {e}"),
            }
        }
        // (A few at a time: the system's books on the program's memory are locked meanwhile.)
        const AT_ONCE: u64 = 64 << 20;
        let mut left = AT_ONCE;
        let mut out = Vec::new();
        for (&at, p) in PIECES.write().iter_mut() {
            if let Shows::File { len, next, .. } = &mut p.shows
                && *next <= now
            {
                *next = now + AGAIN;
                out.push((at, *len));
                left = left.saturating_sub(*len);
                if left == 0 {
                    break;
                }
            }
        }
        for (at, len) in out {
            // SAFETY: takes nothing away: pages that aren't locked leave the working set, and come back when they are touched.
            unsafe { VirtualUnlock(at as _, len as usize) };
            COUNTS[5].fetch_add(1, Relaxed);
            COUNTS[6].fetch_add(len, Relaxed);
        }
    }
}

pub fn status() -> String {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    if c(0) + c(2) == 0 {
        return String::new();
    }
    let g = PIECES.read();
    let (mut n, mut bytes, mut plain) = (0u64, 0u64, 0u64);
    for p in g.values() {
        match &p.shows {
            Shows::File { size, .. } => (n, bytes) = (n + 1, bytes + size),
            Shows::Plain => plain += p.size,
            Shows::Nothing => {}
        }
    }
    format!(
        "    files: {n} of the game's lie in its memory as the disk has them, {} MiB ({} in all, {} MiB); {} could not be shown so, {} MiB of those there now; written into {} times; {} touches where none is any more; {} times one left the program's memory, {} MiB; {} parts shown again, {} not for having been changed, {} as they don't lie in one\n",
        bytes >> 20,
        c(0),
        c(1) >> 20,
        c(2),
        plain >> 20,
        c(3),
        c(4),
        c(5),
        c(6) >> 20,
        c(8),
        c(7),
        c(9)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::windows::fs::FileExt;

    /// The system reads into a piece that has nothing behind it yet, and into one behind the file it shows: both arrive. (No handler of faults runs in tests, as none hears of the system's own.)
    #[test]
    fn what_the_system_reads_itself_has_a_place_to_go() {
        crate::mem::reserve_guest_range().unwrap();
        let path = std::env::temp_dir().join(format!("regaliant-filemap-{}", std::process::id()));
        let what: Vec<u8> = (0..0x2_155cu32).map(|i| (i * 7 >> 3) as u8).collect();
        std::fs::write(&path, &what).unwrap();
        let f = std::sync::Arc::new(std::fs::File::open(&path).unwrap());
        // SAFETY: addresses of a piece just taken, as many as it has.
        let into = |at: u64, n: usize| unsafe { std::slice::from_raw_parts_mut(at as *mut u8, n) };
        let read = |at: u64, from: usize| {
            let to = into(at, what.len() - from);
            crate::mem::kernel_io(&|| "a test".into(), at, to.len() as u64, || f.seek_read(to, from as u64)).unwrap()
        };
        // (From the second 64 KiB on first, as in the report: none of it was touched before.)
        let at = take(what.len() as u64).unwrap();
        assert_eq!(read(at + GRAIN, GRAIN as usize), what.len() - GRAIN as usize);
        assert_eq!(read(at, 0), what.len());
        assert!(into(at, what.len()) == &what[..]);
        // One that shows the file, with more asked for than that has.
        let at = take(what.len() as u64 + 3 * GRAIN).unwrap();
        let mut p = PIECES.write().remove(&at).unwrap();
        p.asked = what.len() as u64;
        let len = show(at, &mut p, &Section::of(&f).unwrap(), 0, what.len() as u64).unwrap();
        p.shows = Shows::File { len, id: 7, size: what.len() as u64, from: 0, written: Written::new(), next: Instant::now() + AGAIN };
        PIECES.write().insert(at, p);
        assert!(into(at, what.len()) == &what[..]);
        assert_eq!(read(at + len, 0x100), what.len() - 0x100);
        assert!(into(at + len, what.len() - 0x100) == &what[0x100..]);
        let _ = std::fs::remove_file(&path);
    }
}
