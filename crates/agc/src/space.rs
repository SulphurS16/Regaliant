//! The game's addresses as the card sees them (docs/native/PLAN.md section 3, "Memory": draw first).
//!
//! Every block of the game's GPU memory is imported where it lies, the moment the system maps it and
//! before the game touches it (`import`): the card reads what the processor wrote and the processor
//! reads what the card wrote, nothing is copied and nothing is watched. (The released renderer's random
//! crashes came from importing pages already in use.)
//!
//! Programs find a game address in a table of 64 KiB windows, one look for each buffer or pointer they use
//! (`rdna::translate::NUMBERS_WINDOWS`): where the window lies for the card, and how far from there on the
//! game's memory lies in one piece. The game maps each of its resources and pools by itself, so everything
//! a buffer reaches lies in one import, and accesses only add to what the look said. The processor finds a
//! place with `find`.
//!
//! What the game maps and unmaps reaches the table in order with the card's work (`settle`): work already
//! submitted never sees a change. Programs under way may come to addresses the game has let go of (a stale
//! pointer, harmless on the console), and memory that has only just been imported isn't there for the card
//! yet, whatever a table says. (Entries written at once, where programs under way could read them, are the
//! likely end of run 20261221-233940: a read of an import's 4 KiB, while a level's memory was streamed in,
//! stopped the card.)
//!
//! (Not one range of the card's addresses with the imports bound into it, which would need no look at all:
//! NVIDIA's driver lets a buffer with empty parts hold the card's own memory only, 621.40, 2026-12-22.)
//!
//! Imports follow the host memory they are made of (the system's views of the game's memory), the
//! table follows the game's mappings of it: a mapping may show part of an import, and an import may
//! outlive the mappings that showed it while the card still has work that reads it. Once nothing holds
//! an import its buffer goes back to the device, and only when the device has really let it go
//! (`gpu::Gpu::freed_through`) is its memory no longer `imported`: the system's view of it may go then.

use gpu::{Access, Buffer, Gpu, Submission};
use parking_lot::{Mutex, RwLock};
use rdna::translate::{PT_BASE, PT_END, PT_FEEDBACK, PT_PAGE_SHIFT, WINDOWS, WINDOWS_MOST, WINDOW_SHIFT};
use std::collections::BTreeMap;
use std::sync::Arc;

const PAGE: u64 = 1 << PT_PAGE_SHIFT;

/// Bytes the zero page's buffer holds: the page, programs' LOD statistics past it
/// (`rdna::translate::native::NATIVE_LOD_STATS_AT`), rounded up.
const ZERO_BYTES: u64 = (rdna::translate::native::NATIVE_LOD_STATS_AT as u64 + rdna::translate::LOD_STATS_DWORDS as u64 * 4).next_multiple_of(64 << 10);

/// Game addresses programs that lie outside the table's span are seen at (`Space::shadow`): the last
/// 64 MiB of the span, which the game's memory never reaches (its highest address seen: 0x14_7810_0000).
const SHADOW: u64 = PT_END - SHADOW_BYTES;
const SHADOW_BYTES: u64 = 64 << 20;
/// Copied a piece at a time.
const SHADOW_PIECE: u64 = 1 << 20;

/// Memory of the process the card sees where it lies.
pub struct Import {
    pub host: u64,
    pub size: u64,
    buffer: std::mem::ManuallyDrop<Buffer>,
    gpu: &'static Gpu,
    graves: Arc<Mutex<Vec<(u64, u64, u64)>>>,
}

impl Import {
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }
    /// The card's address of host address `h` inside it.
    pub fn device(&self, h: u64) -> u64 {
        self.buffer.address + (h - self.host)
    }
}

impl Drop for Import {
    fn drop(&mut self) {
        // SAFETY: dropped once, here; the device frees it after the work recorded so far.
        unsafe { std::mem::ManuallyDrop::drop(&mut self.buffer) };
        // (The buffer went with the submissions counted before this read: the device has let its memory go once it
        // has freed what went 8 submissions past it, `Gpu::retire`.)
        let at = self.gpu.next_submission() - 1 + 8;
        self.graves.lock().push((self.host, self.size, at));
    }
}

/// A stretch of the game's addresses and the import that holds it.
#[derive(Clone)]
pub struct Place {
    pub guest: u64,
    pub size: u64,
    pub import: Arc<Import>,
    /// Where the stretch begins in the import's buffer.
    pub offset: u64,
}

impl Place {
    /// The card's address of game address `g` in it.
    pub fn device(&self, g: u64) -> u64 {
        self.import.buffer.address + self.offset + (g - self.guest)
    }
}

/// How programs come to a game address.
enum Way {
    /// One look for each buffer or pointer, in the table of 64 KiB windows.
    Windows(Buffer),
    /// A look for each access, in a table of 4 KiB pages; and where programs count what it did not map
    /// (`rdna::translate::PT_FEEDBACK`). To compare with.
    Pages(Buffer, Buffer),
}

/// What the game mapped or unmapped (offsets from `PT_BASE`) and the card does not know yet.
struct Change {
    at: u64,
    size: u64,
    /// The import that lies there now and where in it; None: nothing any more.
    to: Option<(Arc<Import>, u64)>,
    /// What lay there: it stays until the card is told.
    _was: Option<Arc<Import>>,
}

pub struct Space {
    gpu: &'static Gpu,
    way: Way,
    changes: Mutex<Vec<Change>>,
    zero: Buffer,
    /// Where programs store what goes nowhere (the table of windows: `mem::place_store`); never read.
    sink: Buffer,
    /// Live imports by host start; they never overlap.
    imports: Mutex<BTreeMap<u64, Arc<Import>>>,
    /// Imports no longer wanted, until nothing else holds them (`collect`).
    released: Mutex<Vec<Arc<Import>>>,
    /// Imports dropped: (host start, size, the submission whose garbage being freed frees them).
    graves: Arc<Mutex<Vec<(u64, u64, u64)>>>,
    /// The game's mappings the table holds, by guest start.
    places: RwLock<BTreeMap<u64, Place>>,
    /// Copies of memory outside the span, by their piece of the shadow: the address copied.
    shadows: Mutex<BTreeMap<u64, u64>>,
    /// Counts: imports made, bytes, failed; mappings put in the table, taken out; times the
    /// card was told of them, what it was told, the microseconds that took; mappings the table can't show.
    pub counts: [std::sync::atomic::AtomicU64; 9],
}

/// What could not be imported or entered, said by the caller.
pub type Said = String;

impl Space {
    /// `pages`: every access through the table of 4 KiB pages (to compare with).
    pub fn new(gpu: &'static Gpu, pages: bool) -> Result<Space, String> {
        if gpu.caps.import == 0 {
            return Err("the device can't use the process's own memory (VK_EXT_external_memory_host)".into());
        }
        let mut c = gpu.commands()?;
        let way = if pages {
            let (t, misses) = (gpu.buffer(PT_FEEDBACK + 64)?, gpu.readback_buffer(64)?);
            // SAFETY: ours, mapped, as large, not yet in use.
            unsafe { std::ptr::write_bytes(misses.ptr(), 0, 64) };
            c.fill_buffer(&t, 0, PT_FEEDBACK, 0);
            c.write_buffer(&t, PT_FEEDBACK, &[misses.address as u32, (misses.address >> 32) as u32, 0, 0]);
            Way::Pages(t, misses)
        } else {
            let t = gpu.buffer((WINDOWS as u64 + 1) * 8)?;
            c.fill_buffer(&t, 0, t.size, 0);
            Way::Windows(t)
        };
        c.buffers(Access::CopyTo, Access::All);
        c.barriers();
        gpu.submit(vec![c.finish()], &[], None)?;
        let zero = gpu.upload_buffer(ZERO_BYTES)?;
        // SAFETY: ours, mapped, as large, not yet in use.
        unsafe { std::ptr::write_bytes(zero.ptr(), 0, ZERO_BYTES as usize) };
        Ok(Space {
            gpu,
            way,
            changes: Mutex::new(Vec::new()),
            zero,
            sink: gpu.buffer(64 << 10)?,
            imports: Mutex::new(BTreeMap::new()),
            released: Mutex::new(Vec::new()),
            graves: Arc::new(Mutex::new(Vec::new())),
            places: RwLock::new(BTreeMap::new()),
            shadows: Mutex::new(BTreeMap::new()),
            counts: Default::default(),
        })
    }

    pub fn gpu(&self) -> &'static Gpu {
        self.gpu
    }

    /// The address block's header programs read (`rdna::translate::ADDR_HEADER_DWORDS`): the zero
    /// page's address, and the sink's or the table's of pages.
    pub fn header(&self) -> [u32; 4] {
        let z = self.zero.address;
        let t = match &self.way {
            Way::Windows(_) => self.sink.address,
            Way::Pages(t, _) => t.address,
        };
        [z as u32, (z >> 32) as u32, t as u32, (t >> 32) as u32]
    }

    /// The table of windows, where programs come to the game's addresses through it (`Spec::pt_linear`).
    pub fn windows(&self) -> Option<&Buffer> {
        match &self.way {
            Way::Windows(t) => Some(t),
            Way::Pages(..) => None,
        }
    }

    /// The table, and what its entries stand for: 1 << shift bytes each.
    fn table(&self) -> (&Buffer, u32) {
        match &self.way {
            Way::Windows(t) => (t, WINDOW_SHIFT),
            Way::Pages(t, _) => (t, PT_PAGE_SHIFT),
        }
    }

    /// Records changes that don't overlap into the table, with their entries in `from` from `at` on.
    fn enter(&self, c: &mut gpu::Commands, l: &[Change], from: &Buffer, at: &mut u64) {
        let (table, shift) = self.table();
        for x in l {
            let (to, n) = ((x.at >> shift) * 8, x.size >> shift);
            let Some((imp, offset)) = &x.to else {
                c.fill_buffer(table, to, n * 8, 0);
                continue;
            };
            let first = imp.buffer.address + offset;
            for k in 0..n {
                // (How many windows from this one on lie in one piece: `rdna::translate::NUMBERS_WINDOWS`.)
                let more = if shift == WINDOW_SHIFT { (n - k).min(WINDOWS_MOST) << 48 } else { 0 };
                // SAFETY: the staging buffer, mapped, with room for every entry (`settle`), not yet in use.
                unsafe { (from.ptr() as *mut u64).add((*at + k) as usize).write(first + (k << shift) | more) };
            }
            c.copy_buffer(from, *at * 8, table, to, n * 8);
            *at += n;
        }
    }

    /// What was mapped and unmapped since the last call, for the card's table: to be submitted in front of the
    /// next programs, in one call with them. None: nothing changed.
    pub fn settle(&self) -> Result<Option<Submission>, Said> {
        use std::sync::atomic::Ordering::Relaxed;
        let l = std::mem::take(&mut *self.changes.lock());
        if l.is_empty() {
            return Ok(None);
        }
        let t = std::time::Instant::now();
        let shift = self.table().1;
        let n: u64 = l.iter().filter(|c| c.to.is_some()).map(|c| c.size >> shift).sum();
        let from = self.gpu.staging_buffer((n * 8).max(16))?;
        let mut c = self.gpu.commands()?;
        c.buffers(Access::All, Access::CopyTo);
        c.barriers();
        let (mut rest, mut at) = (&l[..], 0);
        while !rest.is_empty() {
            // (Copies to one place have an order only across a barrier: a part ends before a change that comes back
            // to a place.)
            let mut taken = BTreeMap::new();
            let n = rest
                .iter()
                .position(|c| {
                    let over = taken.range(..c.at + c.size).next_back().is_some_and(|(&a, &n): (&u64, &u64)| a + n > c.at);
                    taken.insert(c.at, c.size);
                    over
                })
                .unwrap_or(rest.len());
            self.enter(&mut c, &rest[..n], &from, &mut at);
            c.buffers(Access::CopyTo, Access::All);
            c.barriers();
            rest = &rest[n..];
        }
        self.counts[5].fetch_add(1, Relaxed);
        self.counts[6].fetch_add(l.len() as u64, Relaxed);
        self.counts[7].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        Ok(Some(c.finish()))
    }

    /// The zero page's buffer (its LOD statistics past the page).
    pub fn zero(&self) -> &Buffer {
        &self.zero
    }

    /// Imports host memory [host, host + size), new and untouched (the system's view of a mapping
    /// just made). The alignment the device asks for is the caller's (`Caps::import`).
    ///
    /// # Safety
    /// The memory stays mapped while `imported` says so, and nothing writes it during the call.
    pub unsafe fn import(&self, host: u64, size: u64) -> Result<(), Said> {
        use std::sync::atomic::Ordering::Relaxed;
        let a = self.gpu.caps.import;
        if host % a != 0 || size % a != 0 {
            return Err(format!("{host:#x}+{size:#x} is not aligned to the device's {a:#x}"));
        }
        // SAFETY: the caller's promise.
        let b = match unsafe { self.gpu.import(host as *mut u8, size) } {
            Ok(b) => b,
            Err(e) => {
                self.counts[2].fetch_add(1, Relaxed);
                return Err(e);
            }
        };
        let imp = Arc::new(Import { host, size, buffer: std::mem::ManuallyDrop::new(b), gpu: self.gpu, graves: self.graves.clone() });
        let mut g = self.imports.lock();
        if let Some((&s, x)) = g.range(..host + size).next_back() {
            if s + x.size > host {
                return Err(format!("{host:#x}+{size:#x} overlaps the import {s:#x}+{:#x}", x.size));
            }
        }
        g.insert(host, imp);
        self.counts[0].fetch_add(1, Relaxed);
        self.counts[1].fetch_add(size, Relaxed);
        Ok(())
    }

    /// Game addresses [guest, guest + size) now show host memory [host, ..): the card finds them at
    /// the import that holds it. False: no import holds all of it, or the card can't have it there.
    pub fn map(&self, guest: u64, host: u64, size: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if guest < PT_BASE || guest + size > PT_END || guest % PAGE != 0 || size % PAGE != 0 {
            return false;
        }
        let imp = {
            let g = self.imports.lock();
            match g.range(..=host).next_back() {
                Some((&s, x)) if s + x.size >= host + size => x.clone(),
                _ => return false,
            }
        };
        let offset = host - imp.host;
        let fits = self.show(guest - PT_BASE, size, &imp, offset);
        self.places.write().insert(guest, Place { guest, size, import: imp, offset });
        self.counts[3].fetch_add(1, Relaxed);
        fits
    }

    /// Bytes [at, at + size) of the span show `imp` from `offset` on. False: the table can't say so.
    fn show(&self, at: u64, size: u64, imp: &Arc<Import>, offset: u64) -> bool {
        let grain = 1u64 << self.table().1;
        // (An entry has 48 bits for the device's address.)
        if (at | size) % grain != 0 || imp.buffer.address + offset + size > 1 << 48 {
            self.counts[8].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return false;
        }
        self.changes.lock().push(Change { at, size, to: Some((imp.clone(), offset)), _was: None });
        true
    }

    /// Game addresses [guest, guest + size) show nothing any more: reads there give zeros, writes are
    /// dropped. Mappings partly inside keep the rest.
    pub fn unmap(&self, guest: u64, size: u64) {
        let (lo, hi) = (guest.max(PT_BASE), (guest + size).min(PT_END));
        if lo >= hi {
            return;
        }
        let mut g = self.places.write();
        let keys: Vec<u64> = g.range(..hi).rev().take_while(|(_, x)| x.guest + x.size > lo).map(|(&k, _)| k).collect();
        for k in keys {
            let x = g.remove(&k).unwrap();
            let (a, z) = (x.guest.max(lo) - PT_BASE, (x.guest + x.size).min(hi) - PT_BASE);
            if (a | z) % (1u64 << self.table().1) == 0 {
                self.changes.lock().push(Change { at: a, size: z - a, to: None, _was: Some(x.import.clone()) });
            } else {
                self.counts[8].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            if x.guest < lo {
                // (Shown again, shorter: its entries say how far it goes on.)
                self.show(x.guest - PT_BASE, lo - x.guest, &x.import, x.offset);
                g.insert(x.guest, Place { size: lo - x.guest, ..x.clone() });
            }
            if x.guest + x.size > hi {
                g.insert(hi, Place { guest: hi, size: x.guest + x.size - hi, offset: x.offset + (hi - x.guest), import: x.import.clone() });
            }
        }
        self.counts[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// The import of host memory beginning at `host` is not wanted any more (nothing maps through it):
    /// it goes once nothing holds it, and the memory stays `imported` until the device has let it go.
    pub fn release(&self, host: u64) {
        if let Some(x) = self.imports.lock().remove(&host) {
            self.released.lock().push(x);
        }
        self.collect();
    }

    /// Drops released imports nothing else holds, and forgets the graves the device is through with.
    pub fn collect(&self) {
        let freed = self.gpu.freed_through();
        self.released.lock().retain(|x| Arc::strong_count(x) > 1);
        self.graves.lock().retain(|g| g.2 > freed);
    }

    /// Whether any of host memory [a, a + n) is imported, or may still be held by the device.
    pub fn imported(&self, a: u64, n: u64) -> bool {
        let over = |s: u64, sz: u64| s < a + n && a < s + sz;
        if self.imports.lock().range(..a + n).next_back().is_some_and(|(&s, x)| over(s, x.size)) {
            return true;
        }
        self.collect();
        self.released.lock().iter().any(|x| over(x.host, x.size)) || self.graves.lock().iter().any(|g| over(g.0, g.1))
    }

    /// Every stretch the table holds, by address (each keeps its import while the caller has it).
    pub fn places(&self) -> Vec<Place> {
        self.places.read().values().cloned().collect()
    }

    /// Where game address `g` lies for the card: its place (whose import the caller may hold while
    /// recorded work uses it).
    pub fn find(&self, g: u64) -> Option<Place> {
        let p = self.places.read();
        let (_, x) = p.range(..=g).next_back()?;
        (g < x.guest + x.size).then(|| x.clone())
    }

    /// The address a program at `a` is told it lies at: its own where the table shows it; for one outside
    /// the span (the executable's: the linked library's passes, the block compressor, the movie player's),
    /// that of a copy, so that the constants beside its code are there for the card. The copy is made
    /// once, of the megabyte `a` is in and the next: such programs never change. `read` reads the
    /// process's memory, false where it can't.
    pub fn shadow(&self, a: u64, read: &dyn Fn(u64, &mut [u32]) -> bool) -> Result<u64, Said> {
        if (PT_BASE..PT_END).contains(&a) {
            return Ok(a);
        }
        let mut g = self.shadows.lock();
        let first = a & !(SHADOW_PIECE - 1);
        for from in [first, first + SHADOW_PIECE] {
            let at = from % SHADOW_BYTES;
            if let Some(was) = g.get(&at) {
                if *was != from {
                    return Err(format!("{from:#x} and {was:#x} would share one place"));
                }
                continue;
            }
            let layout = std::alloc::Layout::from_size_align(SHADOW_PIECE as usize, self.gpu.caps.import.max(PAGE) as usize).map_err(|e| e.to_string())?;
            // SAFETY: a layout of some size; it stays for good, as programs and their copies do.
            let p = unsafe { std::alloc::alloc_zeroed(layout) } as *mut u32;
            if p.is_null() {
                return Err(format!("no memory for a copy of {from:#x}"));
            }
            // SAFETY: just allocated, zeroed, ours alone.
            let words = unsafe { std::slice::from_raw_parts_mut(p, SHADOW_PIECE as usize / 4) };
            // (Page by page: what can't be read stays zeros.)
            let mut any = false;
            for (k, p) in words.chunks_mut(PAGE as usize / 4).enumerate() {
                any |= read(from + k as u64 * PAGE, p);
            }
            if any {
                let host = p as u64;
                // SAFETY: filled already, never written or freed again.
                unsafe { self.import(host, SHADOW_PIECE) }?;
                let imp = self.imports.lock().get(&host).cloned().ok_or("the copy's import is gone")?;
                self.show(SHADOW + at - PT_BASE, SHADOW_PIECE, &imp, 0);
            }
            g.insert(at, from);
        }
        Ok(SHADOW + a % SHADOW_BYTES)
    }

    /// The card's address of game address `g`, if a mapping shows it.
    pub fn device(&self, g: u64) -> Option<u64> {
        self.find(g).map(|x| x.device(g))
    }

    /// Reads through pages the table did not map, and the last such address (the table's feedback
    /// words, where programs count them; none are counted with the table of windows).
    pub fn misses(&self) -> (u32, u64) {
        let Way::Pages(_, misses) = &self.way else { return (0, 0) };
        // SAFETY: the words' own buffer, mapped; the device may write them meanwhile.
        unsafe {
            let w = misses.ptr() as *const u32;
            (w.read_volatile(), w.add(2).read_volatile() as u64 | (w.add(3).read_volatile() as u64) << 32)
        }
    }

    /// For the status report: imports, their bytes, failures, mappings in the table.
    pub fn line(&self) -> String {
        use std::sync::atomic::Ordering::Relaxed;
        let c = |i: usize| self.counts[i].load(Relaxed);
        let live: u64 = self.imports.lock().values().map(|x| x.size).sum();
        let told = format!("through the table of {}, told {} times of {} changes in {} ms ({} it can't show)", if self.windows().is_some() { "windows" } else { "pages" }, c(5), c(6), c(7) / 1000, c(8));
        format!(
            "{} imports live ({} MiB), {} made in all ({} MiB), {} failed; {} mappings ({} entered, {} taken out) {told}; {} imports waiting to go",
            self.imports.lock().len(),
            live >> 20,
            c(0),
            c(1) >> 20,
            c(2),
            self.places.read().len(),
            c(3),
            c(4),
            self.released.lock().len() + self.graves.lock().len()
        )
    }
}
