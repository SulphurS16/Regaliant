//! The game's addresses as the card sees them (docs/native/PLAN.md section 3, "Memory": draw first).
//!
//! Every block of the game's GPU memory is imported where it lies, the moment the system maps it and
//! before the game touches it (`import`): the card reads what the processor wrote and the processor
//! reads what the card wrote, nothing is copied and nothing is watched. (The released renderer's random
//! crashes came from importing pages already in use.) Programs find a game address in a table of 4 KiB
//! pages from the game's addresses to the card's (`rdna::translate::PT_BASE`, the translator's
//! `Spec::numbers`); the processor finds it with `find`.
//!
//! Imports follow the host memory they are made of (the system's views of the game's memory), the
//! table follows the game's mappings of it: a mapping may show part of an import, and an import may
//! outlive the mappings that showed it while the card still has work that reads it. Once nothing holds
//! an import its buffer goes back to the device, and only when the device has really let it go
//! (`gpu::Gpu::freed_through`) is its memory no longer `imported`: the system's view of it may go then.

use gpu::{Buffer, Gpu};
use parking_lot::{Mutex, RwLock};
use rdna::translate::{PT_BASE, PT_END, PT_FEEDBACK, PT_PAGE_SHIFT};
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

pub struct Space {
    gpu: &'static Gpu,
    table: Buffer,
    zero: Buffer,
    /// Live imports by host start; they never overlap.
    imports: Mutex<BTreeMap<u64, Arc<Import>>>,
    /// Imports no longer wanted, until nothing else holds them (`collect`).
    released: Mutex<Vec<Arc<Import>>>,
    /// Imports dropped: (host start, size, the submission whose garbage being freed frees them).
    graves: Arc<Mutex<Vec<(u64, u64, u64)>>>,
    /// The game's mappings the table holds, by guest start.
    places: RwLock<BTreeMap<u64, Place>>,
    /// Copies of memory outside the span, by their piece of the shadow: the address copied, its buffer
    /// (None: nothing readable there).
    shadows: Mutex<BTreeMap<u64, (u64, Option<Buffer>)>>,
    /// Counts: imports made, bytes, failed; mappings put in the table, taken out.
    pub counts: [std::sync::atomic::AtomicU64; 5],
}

/// What could not be imported or entered, said by the caller.
pub type Said = String;

impl Space {
    pub fn new(gpu: &'static Gpu) -> Result<Space, String> {
        if gpu.caps.import == 0 {
            return Err("the device can't use the process's own memory (VK_EXT_external_memory_host)".into());
        }
        let entries = (PT_END - PT_BASE) >> PT_PAGE_SHIFT;
        let table = gpu.upload_buffer(PT_FEEDBACK + 64)?;
        let zero = gpu.upload_buffer(ZERO_BYTES)?;
        // SAFETY: both are ours, mapped and not yet in use.
        unsafe {
            std::ptr::write_bytes(table.ptr(), 0, (entries * 8 + 64) as usize);
            std::ptr::write_bytes(zero.ptr(), 0, ZERO_BYTES as usize);
        }
        Ok(Space {
            gpu,
            table,
            zero,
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
    /// page's address, the page table's.
    pub fn header(&self) -> [u32; 4] {
        let (z, t) = (self.zero.address, self.table.address);
        [z as u32, (z >> 32) as u32, t as u32, (t >> 32) as u32]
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

    /// Game addresses [guest, guest + size) now show host memory [host, ..): the table points them at
    /// the import that holds it. False: no import holds all of it.
    pub fn map(&self, guest: u64, host: u64, size: u64) -> bool {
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
        let base = imp.device(host);
        let entries = self.table.ptr() as *mut u64;
        let first = (guest - PT_BASE) >> PT_PAGE_SHIFT;
        for k in 0..size >> PT_PAGE_SHIFT {
            // SAFETY: inside the table (the span is checked above); programs under way see the old or the new entry.
            unsafe { entries.add((first + k) as usize).write_volatile(base + (k << PT_PAGE_SHIFT)) };
        }
        let offset = host - imp.host;
        self.places.write().insert(guest, Place { guest, size, import: imp, offset });
        self.counts[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Game addresses [guest, guest + size) show nothing any more: their entries cleared (reads there
    /// give the zero page's zeros, writes are dropped). Mappings partly inside keep the rest.
    pub fn unmap(&self, guest: u64, size: u64) {
        let (lo, hi) = (guest.max(PT_BASE), (guest + size).min(PT_END));
        if lo >= hi {
            return;
        }
        let entries = self.table.ptr() as *mut u64;
        for p in (lo & !(PAGE - 1)..hi).step_by(PAGE as usize) {
            // SAFETY: inside the table.
            unsafe { entries.add(((p - PT_BASE) >> PT_PAGE_SHIFT) as usize).write_volatile(0) };
        }
        let mut g = self.places.write();
        let keys: Vec<u64> = g.range(..hi).rev().take_while(|(_, x)| x.guest + x.size > lo).map(|(&k, _)| k).collect();
        for k in keys {
            let x = g.remove(&k).unwrap();
            if x.guest < lo {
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
            if let Some((was, _)) = g.get(&at) {
                if *was != from {
                    return Err(format!("{from:#x} and {was:#x} would share one place"));
                }
                continue;
            }
            // (Page by page: what can't be read stays zeros.)
            let mut words = vec![0u32; SHADOW_PIECE as usize / 4];
            let mut any = false;
            for (k, p) in words.chunks_mut(PAGE as usize / 4).enumerate() {
                any |= read(from + k as u64 * PAGE, p);
            }
            let b = if any {
                let b = self.gpu.upload_buffer(SHADOW_PIECE)?;
                // SAFETY: ours, mapped, as large, not yet in use.
                unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), b.ptr() as *mut u32, words.len()) };
                let entries = self.table.ptr() as *mut u64;
                let page = (SHADOW + at - PT_BASE) >> PT_PAGE_SHIFT;
                for k in 0..SHADOW_PIECE >> PT_PAGE_SHIFT {
                    // SAFETY: inside the table: the shadow is the span's last part.
                    unsafe { entries.add((page + k) as usize).write_volatile(b.address + (k << PT_PAGE_SHIFT)) };
                }
                Some(b)
            } else {
                None
            };
            g.insert(at, (from, b));
        }
        Ok(SHADOW + a % SHADOW_BYTES)
    }

    /// The card's address of game address `g`, if a mapping shows it.
    pub fn device(&self, g: u64) -> Option<u64> {
        self.find(g).map(|x| x.device(g))
    }

    /// Reads through pages the table did not map, and the last such address (the table's feedback
    /// words, where programs count them).
    pub fn misses(&self) -> (u32, u64) {
        // SAFETY: inside the table's buffer; the device may write them meanwhile.
        unsafe {
            let w = (self.table.ptr() as *const u8).add(PT_FEEDBACK as usize) as *const u32;
            (w.read_volatile(), w.add(1).read_volatile() as u64 | (w.add(2).read_volatile() as u64) << 32)
        }
    }

    /// For the status report: imports, their bytes, failures, mappings in the table.
    pub fn line(&self) -> String {
        use std::sync::atomic::Ordering::Relaxed;
        let c = |i: usize| self.counts[i].load(Relaxed);
        let live: u64 = self.imports.lock().values().map(|x| x.size).sum();
        format!(
            "{} imports live ({} MiB), {} made in all ({} MiB), {} failed; {} mappings in the table ({} entered, {} taken out); {} imports waiting to go",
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
