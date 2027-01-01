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

use gpu::{Access, Buffer, Gpu, Queue, Submission};
use parking_lot::{Mutex, RwLock};
use rdna::translate::{PT_BASE, PT_END, PT_FEEDBACK, PT_PAGE_SHIFT, WINDOWS, WINDOWS_MOST, WINDOW_SHIFT};
use std::collections::BTreeMap;
use std::sync::Arc;

const PAGE: u64 = 1 << PT_PAGE_SHIFT;
/// The bits an entry of the table has for an address of the device's.
const LOW: u64 = (1 << 48) - 1;

/// Bytes the zero page's buffer holds: the page, programs' LOD statistics past it
/// (`rdna::translate::native::NATIVE_LOD_STATS_AT`), rounded up; and which of the card's own buffers they came to (`HEAT_AT`), where they tell.
const ZERO_BYTES: u64 = {
    use rdna::translate::native::{LOD_PHASE_DWORDS, LOD_PHASES, NATIVE_LOD_STATS_AT};
    (NATIVE_LOD_STATS_AT as u64 + (LOD_PHASES * LOD_PHASE_DWORDS) as u64 * 4).next_multiple_of(64 << 10)
};
const HEAT_BYTES: u64 = rdna::translate::native::HEAT_WINDOWS as u64 * 4;
const _: () = assert!(ZERO_BYTES <= rdna::translate::native::HEAT_AT as u64);

/// Whether programs tell which of the card's own buffers they come to (`rdna::translate::Spec::heat`).
pub fn heat() -> bool {
    rdna::translate::native::HEAT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Game addresses programs that lie outside the table's span are seen at (`Space::shadow`): the last
/// 64 MiB of the span, which the game's memory never reaches (its highest address seen: 0x14_7810_0000).
const SHADOW: u64 = PT_END - SHADOW_BYTES;
const SHADOW_BYTES: u64 = 64 << 20;
/// Copied a piece at a time.
const SHADOW_PIECE: u64 = 1 << 20;

/// Memory of the process the card sees where it lies; or memory of the card's own in its place (`Space::own`).
pub struct Import {
    /// 0: the card's own.
    pub host: u64,
    pub size: u64,
    buffer: std::mem::ManuallyDrop<Buffer>,
    gpu: &'static Gpu,
    graves: Arc<Mutex<Vec<(u64, u64, u64)>>>,
    /// How many recordings on their way write here at the card's own address, not through the table (`Writes`).
    writers: std::sync::atomic::AtomicU32,
    /// Somebody waits for those to be through: no new ones meanwhile (`Space::share`).
    closing: std::sync::atomic::AtomicU32,
    /// Where only a part of it has memory (`Space::own_part`).
    grown: Mutex<Option<gpu::Grown>>,
    /// In the PC's memory though only the card uses it (`Space::piece`): programs always tell that they come to it.
    far: bool,
}

/// Memory of the card's own stays where it is while this is there: whoever records something that writes to it at the card's own address holds one until that is on its way (`Space::to_write`). What
/// `moved` copies has all of it then. (Until 2026-12-25 it was enough that nobody had written so for two seconds: the first such write after that could be recorded in the very moment the memory moved,
/// went to the old place, and what programs read at the new one was from before.)
pub struct Writes(Arc<Import>);

/// So long writes on their way are waited for, and new ones wait for that: they last as long as a recording takes to be sent. (Not for good: one may stand behind the other in the card's queue.)
const CLOSING: std::time::Duration = std::time::Duration::from_millis(8);

impl Writes {
    pub fn new(i: &Arc<Import>) -> Writes {
        if i.closing.load(std::sync::atomic::Ordering::SeqCst) != 0 {
            let t = std::time::Instant::now();
            while i.closing.load(std::sync::atomic::Ordering::SeqCst) != 0 && t.elapsed() < CLOSING {
                std::thread::yield_now();
            }
        }
        i.writers.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Writes(i.clone())
    }
    pub fn of(&self, i: &Arc<Import>) -> bool {
        Arc::ptr_eq(&self.0, i)
    }
}

impl Clone for Writes {
    fn clone(&self) -> Writes {
        self.0.writers.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Writes(self.0.clone())
    }
}

impl Drop for Writes {
    fn drop(&mut self) {
        self.0.writers.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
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
        if self.host == 0 {
            return;
        }
        // (The buffer went with the submissions counted before this read: the device has let its memory go once it
        // has freed what went `REST` submissions past it, `Gpu::retire`.)
        let at = self.gpu.next_submission() - 1 + gpu::REST;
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

/// Where in the card's own memory a stretch of the game's has its place while it is lent to the processor
/// (`Space::share`, `Space::back`).
#[derive(Clone)]
pub struct Home(Arc<Import>, u64);

/// What the game mapped or unmapped (offsets from `PT_BASE`) and the card does not know yet.
struct Change {
    at: u64,
    size: u64,
    /// The import that lies there now and where in it; None: nothing any more.
    to: Option<(Arc<Import>, u64)>,
    /// What lay there and where in it, copied into what lies there now (`own`).
    from: Option<(Arc<Import>, u64)>,
    /// What lay there: it stays until the card is told.
    _was: Option<Arc<Import>>,
}

/// What goes into the card's own memory next (`Space::put`, `Space::clear`), in one submission (`Space::flush`).
#[derive(Default)]
struct Pending {
    /// Zeros: which memory, from where, how many bytes.
    zeros: Vec<(Arc<Import>, u64, u64, u32)>,
    /// Bytes: which memory, where in it, in which of `from`, where in that, how many.
    bytes: Vec<(Arc<Import>, u64, usize, u64, u64)>,
    from: Vec<Buffer>,
    /// Bytes of the last of `from` taken, and of all of them.
    at: u64,
    all: u64,
    /// How many of them are still being copied there (`Filling`).
    filling: Arc<std::sync::atomic::AtomicU32>,
}

/// Room for bytes that go into the card's own memory next (`Space::room`), in the order it was asked for: whoever has it copies them there without holding anybody up, and nothing of them goes over before.
pub struct Filling {
    /// Where, and how many bytes: the first part, those after it.
    to: (*mut u8, u64),
    more: Vec<(*mut u8, u64)>,
    under_way: Arc<std::sync::atomic::AtomicU32>,
}

impl Filling {
    /// # Safety
    /// [from, from + the size asked for) is readable, and reading it asks nothing of this space.
    pub unsafe fn fill(self, from: *const u8) {
        let mut from = from;
        for &(to, n) in std::iter::once(&self.to).chain(&self.more) {
            // SAFETY: the caller's bytes; room of ours in mapped buffers, which stay until this is gone (`Space::flushed`).
            unsafe {
                std::ptr::copy_nonoverlapping(from, to, n as usize);
                from = from.add(n as usize);
            }
        }
    }
}

impl Drop for Filling {
    fn drop(&mut self) {
        self.under_way.fetch_sub(1, std::sync::atomic::Ordering::Release);
    }
}

/// `Pending`'s bytes are gathered in buffers of this size, larger ones for more, but none larger than `PART`: what doesn't fit into the blocks the PC's memory comes in (`gpu`) is asked of the driver by itself, in
/// the middle of play. From so many on they go over without waiting for the next submission.
const GATHERED: u64 = 4 << 20;
const PART: u64 = 16 << 20;
const MOST: u64 = 64 << 20;

/// Memory of the process the card has a copy of, which its programs use (`Space::twin`): what the processor writes there goes
/// over before the next submission.
struct Twin {
    guest: u64,
    size: u64,
    /// The process's, to copy from.
    here: Arc<Import>,
    there: Arc<Import>,
    /// How many times in a row nobody said which pieces of it are in use.
    whole: std::sync::atomic::AtomicU32,
}

/// Bytes of the memory for what programs leave for the processor (`Space::results`).
pub const RESULTS: u64 = 16 << 20;

/// What the processor wrote in [address, address + bytes) of the process's memory since it was asked last, as stretches
/// (address, bytes) in order: the system's own knowledge (Windows' write watch).
pub type Watch = Box<dyn Fn(u64, u64, &mut Vec<(u64, u64)>) + Send + Sync>;

/// Which pieces of the twins are in use now, by who hands them out: a twin's game address, a piece's bytes, a bit for each piece. No work reads
/// the others, and what is written there before it is in use is told once it is. A twin that isn't named is asked about whole: asking takes as long as
/// the stretch is large, 0.2 ms for 120 MiB, before every submission.
pub type InUse = Box<dyn Fn(&mut Vec<(u64, u64, u128)>) + Send + Sync>;

/// The stretches of set bits, each its first and how many.
fn stretches(mut bits: u128) -> impl Iterator<Item = (u64, u64)> {
    let mut at = 0;
    std::iter::from_fn(move || {
        if bits == 0 {
            return None;
        }
        let skip = bits.trailing_zeros();
        bits >>= skip;
        let n = bits.trailing_ones();
        bits = bits.checked_shr(n).unwrap_or(0);
        let first = at + skip as u64;
        at = first + n as u64;
        Some((first, n as u64))
    })
}

pub struct Space {
    gpu: &'static Gpu,
    way: Way,
    changes: Mutex<Vec<Change>>,
    pending: Mutex<Pending>,
    /// Held from the changes' recording to their submission (`Space::submit`).
    order: Mutex<()>,
    twins: RwLock<Vec<Twin>>,
    /// What the processor writes for the twins goes over after this submission: a picture in between reads a frame's memory longer than the
    /// engine knows of.
    hold: std::sync::atomic::AtomicU64,
    left: std::sync::OnceLock<(Arc<Import>, Arc<Import>)>,
    watch: std::sync::OnceLock<Watch>,
    in_use: std::sync::OnceLock<InUse>,
    /// `heat`: whose windows' turn it is to be told of, and the windows the recorder itself hands to the card since the last look.
    heat_turn: std::sync::atomic::AtomicU32,
    handed: Vec<std::sync::atomic::AtomicU8>,
    /// (A test, `frame --needs`: the 64 KiB windows of the game's addresses the recorder itself hands to the card; None: nobody asks.)
    pub used: Mutex<Option<std::collections::HashSet<u64>>>,
    asks: std::sync::atomic::AtomicBool,
    /// Stretches and bytes sent over for the twins, how often there were any, the microseconds to find and record them.
    pub sent: [std::sync::atomic::AtomicU64; 4],
    /// The twin nobody has said anything about for long (0: none).
    pub nobodys: std::sync::atomic::AtomicU64,
    /// Times that was looked for, microseconds, stretches of memory, bytes (`told_looks`).
    looked: [std::sync::atomic::AtomicU64; 4],
    /// Bytes of the twins' pieces in use at the last look, and the most since it was asked for (`Space::pieces`).
    pieces: [std::sync::atomic::AtomicU64; 2],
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
    /// How often they changed (`version`).
    version: std::sync::atomic::AtomicU64,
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
        // (In the card's own memory: nearly every program that reads a texture counts what level it needed behind the
        // zeros, with atomics, which wait for the bus elsewhere.)
        let zero = gpu.buffer(if heat() { rdna::translate::native::HEAT_AT as u64 + HEAT_BYTES } else { ZERO_BYTES })?;
        c.fill_buffer(&zero, 0, zero.size, 0);
        c.buffers(Access::CopyTo, Access::Work);
        c.barriers();
        gpu.submit(vec![c.finish()], &[], None)?;
        Ok(Space {
            gpu,
            way,
            changes: Mutex::new(Vec::new()),
            pending: Mutex::default(),
            order: Mutex::new(()),
            twins: RwLock::new(Vec::new()),
            left: std::sync::OnceLock::new(),
            watch: std::sync::OnceLock::new(),
            in_use: std::sync::OnceLock::new(),
            heat_turn: Default::default(),
            handed: if heat() { (0..rdna::translate::native::HEAT_WINDOWS).map(|_| Default::default()).collect() } else { Vec::new() },
            used: Mutex::new(None),
            asks: Default::default(),
            sent: Default::default(),
            nobodys: Default::default(),
            looked: Default::default(),
            pieces: Default::default(),
            hold: Default::default(),
            zero,
            sink: gpu.buffer(64 << 10)?,
            imports: Mutex::new(BTreeMap::new()),
            released: Mutex::new(Vec::new()),
            graves: Arc::new(Mutex::new(Vec::new())),
            places: RwLock::new(BTreeMap::new()),
            version: Default::default(),
            shadows: Mutex::new(BTreeMap::new()),
            counts: Default::default(),
        })
    }

    pub fn gpu(&self) -> &'static Gpu {
        self.gpu
    }

    /// From now on `used` is filled in.
    pub fn ask(&self) {
        *self.used.lock() = Some(Default::default());
        self.asks.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// The recorder hands the card `bytes` at `guest` (`used`, `heat`).
    pub fn uses(&self, guest: u64, bytes: u64) {
        use rdna::translate::native::{HEAT_FROM, HEAT_WINDOWS};
        if guest >= HEAT_FROM && !self.handed.is_empty() {
            let (a, b) = ((guest - HEAT_FROM) >> WINDOW_SHIFT, (guest + bytes.max(1) - 1 - HEAT_FROM) >> WINDOW_SHIFT);
            for w in a..=b.min(a + 8).min(HEAT_WINDOWS as u64 - 1) {
                self.handed[w as usize].store(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        if self.asks.load(std::sync::atomic::Ordering::Relaxed)
            && let Some(l) = self.used.lock().as_mut()
        {
            l.extend(guest >> WINDOW_SHIFT..=(guest + bytes.max(1) - 1) >> WINDOW_SHIFT);
        }
    }

    /// `heat`: which 64th of the windows programs tell of in the frame that begins.
    pub fn next_heat_turn(&self) {
        self.heat_turn.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    pub(crate) fn heat_turn(&self) -> u32 {
        self.heat_turn.load(std::sync::atomic::Ordering::Relaxed) % rdna::translate::native::HEAT_TURNS
    }

    /// `heat`: what programs came to since the last look, on its way into memory of the processor's, and the submission that brings it: a dword for each window from `HEAT_FROM` on. It begins anew.
    pub fn look_at_heat(&self) -> Result<(Buffer, u64), Said> {
        let at = rdna::translate::native::HEAT_AT as u64;
        let back = self.gpu.readback_buffer(HEAT_BYTES)?;
        let mut c = self.gpu.commands()?;
        c.buffers(Access::Work, Access::CopyFrom);
        c.buffers(Access::Work, Access::CopyTo);
        c.barriers();
        c.copy_buffer(&self.zero, at, &back, 0, HEAT_BYTES);
        c.buffers(Access::CopyFrom, Access::CopyTo);
        c.barriers();
        c.fill_buffer(&self.zero, at, HEAT_BYTES, 0);
        c.buffers(Access::CopyTo, Access::Work);
        c.barriers();
        let n = self.gpu.submit(vec![c.finish()], &[], None)?;
        Ok((back, n))
    }
    /// The same for what the recorder handed over itself: the windows, each once.
    pub fn handed(&self, came: &mut dyn FnMut(usize)) {
        for (k, w) in self.handed.iter().enumerate() {
            if w.load(std::sync::atomic::Ordering::Relaxed) != 0 {
                w.store(0, std::sync::atomic::Ordering::Relaxed);
                came(k);
            }
        }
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
            // (The lowest bit: `rdna::translate::native::HEAT_AT`.)
            let first = imp.buffer.address + offset | (imp.far && heat()) as u64;
            for k in 0..n {
                // (How many windows from this one on lie in one piece: `rdna::translate::NUMBERS_WINDOWS`.)
                let more = if shift == WINDOW_SHIFT { (n - k).min(WINDOWS_MOST) << 48 } else { 0 };
                // SAFETY: the staging buffer, mapped, with room for every entry (`settle`), not yet in use.
                unsafe { (from.ptr() as *mut u64).add((*at + k) as usize).write(first + (k << shift) & LOW | more) };
            }
            c.copy_buffer(from, *at * 8, table, to, n * 8);
            *at += n;
        }
    }

    /// Submits `l` with what changed since the last time in front of it: whoever submits after this finds it done (`share` reads
    /// back what the changes before it put there), and all that was submitted before comes before it. What of that failed goes to
    /// `say`.
    pub fn submit(&self, l: Vec<Submission>, say: &mut dyn FnMut(Said)) -> Result<u64, Said> {
        self.submit_to(Queue::Main, self.gpu.next_submission() - 1, l, &mut || true, Default::default(), say)
    }

    /// The same for a queue of the card's, once submission `after` is done as far as the others go. `follow` (asked with nobody else submitting): what the processor
    /// wrote into the twins' memory goes over (looked for in all of it: a third of a millisecond). Without it the caller knows that
    /// nothing `l` reads there is newer than the last time. `meets`: of the window's images `l` draws.
    pub fn submit_to(&self, queue: Queue, after: u64, mut l: Vec<Submission>, follow: &mut dyn FnMut() -> bool, meets: gpu::Meets, say: &mut dyn FnMut(Said)) -> Result<u64, Said> {
        let _order = self.order.lock();
        if !self.gpu.caps.beside {
            // (One queue: all in one go.)
            let work = l.len();
            match self.settle() {
                Ok(Some(s)) => l.insert(0, s),
                Ok(None) => {}
                Err(e) => say(e),
            }
            match if follow() { self.follow() } else { Ok(None) } {
                // (Behind the changes, in front of the work.)
                Ok(Some(s)) => l.insert(l.len() - work, s),
                Ok(None) => {}
                Err(e) => say(e),
            }
            return self.gpu.submit(l, &meets.waits, meets.signals);
        }
        // (What changes in the table comes after all work so far, in whatever queue, and before all that is submitted from now on.)
        match self.settle() {
            Ok(Some(s)) => drop(self.gpu.submit_for_all(Queue::Main, vec![s], self.gpu.next_submission() - 1)?),
            Ok(None) => {}
            Err(e) => say(e),
        }
        // (What the processor wrote is in memory no work under way uses: the engine gives it out anew only once that is done. So
        // it waits for nothing but `hold`.)
        match if follow() { self.follow() } else { Ok(None) } {
            Ok(Some(s)) => drop(self.gpu.submit_for_all(Queue::Copies, vec![s], self.hold.load(std::sync::atomic::Ordering::Acquire))?),
            Ok(None) => {}
            Err(e) => say(e),
        }
        self.gpu.submit_on(queue, l, after, &meets)
    }

    /// `Space::hold`.
    pub fn hold(&self, submission: u64) {
        self.hold.fetch_max(submission, std::sync::atomic::Ordering::AcqRel);
    }

    /// How the process's own writes are found out (`twin` needs it).
    pub fn watch(&self, w: Watch) {
        let _ = self.watch.set(w);
    }

    /// Who knows which pieces of the twins are in use.
    pub fn in_use(&self, f: InUse) {
        let _ = self.in_use.set(f);
    }

    /// Game addresses [guest, guest + size), whole windows where nothing is mapped, show memory of the card's own that follows
    /// the process's memory at `host`: for what the processor fills anew all the time and programs only read, over and
    /// over. (What a program writes there stays with the card; labels go to both, `behind`.)
    ///
    /// # Safety
    /// As `import`, and `Watch` has to know that memory.
    pub unsafe fn twin(&self, guest: u64, host: u64, size: u64) -> Result<(), Said> {
        if self.watch.get().is_none() {
            return Err("nobody tells what the processor writes".into());
        }
        // SAFETY: the caller's promise.
        unsafe { self.import(host, size) }?;
        let here = self.imports.lock().get(&host).cloned().ok_or("the import went at once")?;
        if let Err(e) = self.own_new(guest, size) {
            self.release(host);
            return Err(e);
        }
        let (there, _) = self.owned(guest, size)?;
        self.twins.write().push(Twin { guest, size, here, there, whole: Default::default() });
        Ok(())
    }

    /// Where the twins lie: from, to.
    pub fn twins(&self) -> Vec<(u64, u64)> {
        self.twins.read().iter().map(|t| (t.guest, t.guest + t.size)).collect()
    }

    /// The process's memory behind a twin at `guest`, and where in it.
    pub fn behind(&self, guest: u64) -> Option<(Arc<Import>, u64)> {
        self.twins.read().iter().find(|t| guest >= t.guest && guest < t.guest + t.size).map(|t| (t.here.clone(), guest - t.guest))
    }

    /// `RESULTS` bytes of the process's memory at `host`, game address `guest`, get a second side in the card's own memory, which
    /// its programs write: what a dispatch leaves there comes over before the next label (`build::leaves`). (Nothing the processor
    /// writes there goes the other way.)
    ///
    /// # Safety
    /// As `import`; for good.
    pub unsafe fn results(&self, guest: u64, host: u64) -> Result<(), Said> {
        // SAFETY: the caller's promise.
        unsafe { self.import(host, RESULTS) }?;
        let here = self.imports.lock().get(&host).cloned().ok_or("the import went at once")?;
        self.own_new(guest, RESULTS)?;
        let (there, at) = self.owned(guest, RESULTS)?;
        if at != 0 {
            return Err("its place on the card begins elsewhere".into());
        }
        self.left.set((here, there)).map_err(|_| "there are some already".to_string())
    }

    /// The two sides of the results' memory: the process's, the card's.
    pub fn left(&self) -> Option<&(Arc<Import>, Arc<Import>)> {
        self.left.get()
    }

    /// The twins in [guest, guest + size) are no more (with `unmap`).
    pub fn untwin(&self, guest: u64, size: u64) {
        let mut l = Vec::new();
        self.twins.write().retain(|t| {
            let gone = t.guest < guest + size && guest < t.guest + t.size;
            if gone {
                l.push(t.here.host);
            }
            !gone
        });
        for host in l {
            self.release(host);
        }
    }

    /// What the processor wrote into the twins' memory since the last time, for the card's copies.
    fn follow(&self) -> Result<Option<Submission>, Said> {
        use std::sync::atomic::Ordering::Relaxed;
        let from = std::time::Instant::now();
        // (Before the twins' lock: who answers may wait for the engine, which may be making a twin.)
        let mut named = Vec::new();
        if let Some(f) = self.in_use.get() {
            f(&mut named);
        }
        let used: u64 = named.iter().map(|x| x.1 * x.2.count_ones() as u64).sum();
        self.pieces[0].store(used, Relaxed);
        self.pieces[1].fetch_max(used, Relaxed);
        let g = self.twins.read();
        let (Some(watch), false) = (self.watch.get(), g.is_empty()) else { return Ok(None) };
        let (mut all, mut runs) = (Vec::new(), Vec::new());
        for t in g.iter() {
            runs.clear();
            match named.iter().find(|x| x.0 == t.guest) {
                Some(&(_, piece, bits)) => {
                    t.whole.store(0, Relaxed);
                    for (first, n) in stretches(bits) {
                        let (a, b) = (first * piece, ((first + n) * piece).min(t.size));
                        if a < b {
                            self.looked[2].fetch_add(1, Relaxed);
                            self.looked[3].fetch_add(b - a, Relaxed);
                            watch(t.here.host + a, b - a, &mut runs);
                        }
                    }
                }
                None => {
                    // (A block that was just made. One that stays so was given back and nobody noticed: what the engine lends out of it then is another's.)
                    if t.whole.fetch_add(1, Relaxed) + 1 == 2000 {
                        self.nobodys.store(t.guest, Relaxed);
                    }
                    self.looked[2].fetch_add(1, Relaxed);
                    self.looked[3].fetch_add(t.size, Relaxed);
                    watch(t.here.host, t.size, &mut runs)
                }
            }
            if runs.is_empty() {
                continue;
            }
            let parts: Vec<(u64, u64, u64)> = runs.iter().map(|&(a, n)| (a - t.here.host, a - t.here.host, n)).collect();
            self.sent[0].fetch_add(parts.len() as u64, Relaxed);
            self.sent[1].fetch_add(parts.iter().map(|p| p.2).sum::<u64>(), Relaxed);
            all.push((&t.here.buffer, &t.there.buffer, parts));
        }
        self.looked[0].fetch_add(1, Relaxed);
        self.looked[1].fetch_add(from.elapsed().as_micros() as u64, Relaxed);
        if all.is_empty() {
            return Ok(None);
        }
        // (Nobody says a second time what was written: it has to go through, `Gpu::surely`.)
        let s = self.gpu.surely(Queue::Copies, &|c| {
            if c.queue() == Queue::Main {
                c.buffers(Access::Work, Access::CopyTo);
                c.barriers();
            }
            for (here, there, parts) in &all {
                c.copy_buffer_parts(here, there, parts);
            }
            if c.queue() == Queue::Main {
                c.buffers(Access::CopyTo, Access::Work);
                c.barriers();
            }
        })?;
        self.sent[2].fetch_add(1, Relaxed);
        self.sent[3].fetch_add(from.elapsed().as_micros() as u64, Relaxed);
        Ok(Some(s))
    }

    /// Bytes of the twins' pieces in use now, and the most since this was asked last.
    pub fn pieces(&self) -> (u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        (self.pieces[0].load(Relaxed), self.pieces[1].swap(0, Relaxed))
    }

    /// What was mapped and unmapped since the last call, for the card's table: to be submitted in front of the
    /// next programs, in one call with them. None: nothing changed.
    pub fn settle(&self) -> Result<Option<Submission>, Said> {
        use std::sync::atomic::Ordering::Relaxed;
        // (Submitted at once: whoever reads that memory back finds it there, `share`.)
        self.flush()?;
        let l = std::mem::take(&mut *self.changes.lock());
        if l.is_empty() {
            return Ok(None);
        }
        let t = std::time::Instant::now();
        let shift = self.table().1;
        let n: u64 = l.iter().filter(|c| c.to.is_some()).map(|c| c.size >> shift).sum();
        let from = self.gpu.staging_buffer((n * 8).max(16))?;
        // (It has to go through, `Gpu::surely`: the memory the table shows without it goes away.)
        let s = self.gpu.surely(Queue::Main, &|c| {
            c.buffers(Access::Work, Access::CopyTo);
            c.barriers();
            // (What moves into the card's own memory first.)
            if l.iter().any(|x| x.from.is_some()) {
                c.buffers(Access::Work, Access::CopyFrom);
                c.barriers();
            }
            // (And one move after another that brought there what it takes away.)
            let mut came: Vec<(*const Import, u64, u64)> = Vec::new();
            for x in &l {
                if let (Some((to, a)), Some((from, b))) = (&x.to, &x.from) {
                    let over = |i: &Arc<Import>, at: u64| came.iter().any(|c| c.0 == Arc::as_ptr(i) && c.1 < at + x.size && at < c.1 + c.2);
                    if over(from, *b) || over(to, *a) {
                        c.buffers(Access::CopyTo, Access::CopyFrom);
                        c.buffers(Access::CopyTo, Access::CopyTo);
                        c.barriers();
                        came.clear();
                    }
                    came.push((Arc::as_ptr(to), *a, x.size));
                    c.copy_buffer(&from.buffer, *b, &to.buffer, *a, x.size);
                }
            }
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
                self.enter(c, &rest[..n], &from, &mut at);
                c.buffers(Access::CopyTo, Access::Work);
                c.barriers();
                rest = &rest[n..];
            }
        });
        let s = match s {
            Ok(s) => s,
            Err(e) => {
                // (Still to come, before whatever changed since.)
                let mut g = self.changes.lock();
                let since = std::mem::replace(&mut *g, l);
                g.extend(since);
                return Err(e);
            }
        };
        self.counts[5].fetch_add(1, Relaxed);
        self.counts[6].fetch_add(l.len() as u64, Relaxed);
        self.counts[7].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        Ok(Some(s))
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
        let imp = Arc::new(Import { host, size, buffer: std::mem::ManuallyDrop::new(b), gpu: self.gpu, graves: self.graves.clone(), writers: Default::default(), closing: Default::default(), grown: Default::default(), far: false });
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
        self.change().insert(guest, Place { guest, size, import: imp, offset });
        self.counts[3].fetch_add(1, Relaxed);
        fits
    }

    /// Bytes [at, at + size) of the span show `imp` from `offset` on. False: the table can't say so.
    fn show(&self, at: u64, size: u64, imp: &Arc<Import>, offset: u64) -> bool {
        let grain = 1u64 << self.table().1;
        // (An entry has 48 bits for the device's address. Intel's go on above them with the highest one, which programs fill in again: until 2027-01-02 nothing of the game's could be shown to such a card, and the
        // screen stayed black, GitHub issue 104.)
        let fits = |a: u64| if self.gpu.caps.signed { (a << 16) as i64 >> 16 == a as i64 } else { a <= LOW };
        if (at | size) % grain != 0 || !fits(imp.buffer.address + offset) || !fits(imp.buffer.address + offset + size - 1) {
            self.counts[8].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return false;
        }
        self.changes.lock().push(Change { at, size, to: Some((imp.clone(), offset)), from: None, _was: None });
        true
    }

    /// Game addresses [guest, guest + size), whole windows where nothing is mapped, show memory of the card's own from the
    /// next submission on, zeros at first: for buffers only the card uses. The processor has nothing there.
    pub fn own_new(&self, guest: u64, size: u64) -> Result<(), Said> {
        let grain = 1u64 << self.table().1;
        if size == 0 || (guest | size) % grain != 0 || guest < PT_BASE || guest + size > SHADOW {
            return Err(format!("{guest:#x}+{size:#x} is not in whole windows of the table"));
        }
        let new = Arc::new(Import { host: 0, size, buffer: std::mem::ManuallyDrop::new(self.gpu.buffer(size)?), gpu: self.gpu, graves: self.graves.clone(), writers: Default::default(), closing: Default::default(), grown: Default::default(), far: false });
        let mut g = self.change();
        if let Some(x) = g.range(..guest + size).next_back().map(|p| p.1).filter(|x| x.guest + x.size > guest) {
            return Err(format!("{guest:#x}+{size:#x}: {:#x}+{:#x} is mapped there", x.guest, x.size));
        }
        self.pending.lock().zeros.push((new.clone(), 0, size, 0));
        if !self.show(guest - PT_BASE, size, &new, 0) {
            return Err(format!("{guest:#x}+{size:#x}: the table can't show memory at {:#x}", new.buffer.address));
        }
        g.insert(guest, Place { guest, size, import: new, offset: 0 });
        Ok(())
    }

    /// Memory for what only the card uses, in one piece, shown nowhere yet (`lay`): the card's own, zeros, or `far` from it, the PC's, which the card reads over the bus, with whatever is there.
    pub fn piece(&self, size: u64, far: bool) -> Result<Arc<Import>, Said> {
        let buffer = if far { self.gpu.staging_buffer(size)? } else { self.gpu.buffer(size)? };
        let new = Arc::new(Import { host: 0, size, buffer: std::mem::ManuallyDrop::new(buffer), gpu: self.gpu, graves: self.graves.clone(), writers: Default::default(), closing: Default::default(), grown: Default::default(), far });
        if !far {
            self.pending.lock().zeros.push((new.clone(), 0, size, 0));
        }
        Ok(new)
    }

    /// Game addresses [guest, guest + size), whole windows where nothing is mapped, show `piece` from `at` on from the next submission on, with what it holds.
    pub fn lay(&self, guest: u64, size: u64, piece: &Arc<Import>, at: u64) -> Result<(), Said> {
        let grain = 1u64 << self.table().1;
        if size == 0 || (guest | size | at) % grain != 0 || guest < PT_BASE || guest + size > SHADOW || at + size > piece.size {
            return Err(format!("{guest:#x}+{size:#x} at {at:#x} of {:#x} is not in whole windows of the table", piece.size));
        }
        let mut g = self.change();
        if let Some(x) = g.range(..guest + size).next_back().map(|p| p.1).filter(|x| x.guest + x.size > guest) {
            return Err(format!("{guest:#x}+{size:#x}: {:#x}+{:#x} is mapped there", x.guest, x.size));
        }
        if !self.show(guest - PT_BASE, size, piece, at) {
            return Err(format!("{guest:#x}+{size:#x}: the table can't show memory at {:#x}", piece.buffer.address));
        }
        g.insert(guest, Place { guest, size, import: piece.clone(), offset: at });
        Ok(())
    }

    /// What never changes is copied from one piece to another beside the frame's work, for `moved` without contents: (from, where in it, to, where in it, bytes). The submission after which it is there.
    pub fn copied(&self, l: &[(Arc<Import>, u64, Arc<Import>, u64, u64)]) -> Result<u64, Said> {
        // (What waits to go there comes first: `put`.)
        self.flush()?;
        let s = self.gpu.surely(Queue::Copies, &|c| {
            // (Behind the copies before it: what they brought is read here, and zeros of theirs written over.)
            let before = if c.queue() == Queue::Main { Access::Work } else { Access::CopyTo };
            c.buffers(before, Access::CopyFrom);
            c.buffers(before, Access::CopyTo);
            c.barriers();
            for (from, a, to, b, n) in l {
                c.copy_buffer(&from.buffer, *a, &to.buffer, *b, *n);
            }
            c.buffers(Access::CopyTo, if c.queue() == Queue::Main { Access::Work } else { Access::CopyTo });
            c.barriers();
        })?;
        self.gpu.submit_on(Queue::Copies, vec![s], 0, &Default::default())
    }

    /// The same for what may need `size` bytes and hardly ever does (a list as long as its longest): only the first `first` have memory of their own, until `grow`. (`gpu::Gpu::buffer_in_pages`.)
    pub fn own_part(&self, guest: u64, size: u64, first: u64) -> Result<(), Said> {
        let grain = 1u64 << self.table().1;
        if size == 0 || (guest | size) % grain != 0 || guest < PT_BASE || guest + size > SHADOW {
            return Err(format!("{guest:#x}+{size:#x} is not in whole windows of the table"));
        }
        let (buffer, grown) = self.gpu.buffer_in_pages(size, first)?;
        let has = grown.has;
        let new = Arc::new(Import { host: 0, size, buffer: std::mem::ManuallyDrop::new(buffer), gpu: self.gpu, graves: self.graves.clone(), writers: Default::default(), closing: Default::default(), grown: Mutex::new(Some(grown)), far: false });
        let mut g = self.change();
        if let Some(x) = g.range(..guest + size).next_back().map(|p| p.1).filter(|x| x.guest + x.size > guest) {
            return Err(format!("{guest:#x}+{size:#x}: {:#x}+{:#x} is mapped there", x.guest, x.size));
        }
        self.pending.lock().zeros.push((new.clone(), 0, has.min(size), 0));
        if !self.show(guest - PT_BASE, size, &new, 0) {
            return Err(format!("{guest:#x}+{size:#x}: the table can't show memory at {:#x}", new.buffer.address));
        }
        g.insert(guest, Place { guest, size, import: new, offset: 0 });
        Ok(())
    }

    /// How much of what `own_part` made at `guest` has memory of its own.
    pub fn has(&self, guest: u64) -> Option<u64> {
        self.find(guest)?.import.grown.lock().as_ref().map(|g| g.has)
    }

    /// The first `upto` bytes of it have, from now on; how many it is then. `clean`: what comes is zeros before the next submission, for memory nothing under way uses yet.
    pub fn grow(&self, guest: u64, upto: u64, clean: bool) -> Result<u64, Said> {
        let p = self.find(guest).ok_or("nothing is there")?;
        let mut g = p.import.grown.lock();
        let g = g.as_mut().ok_or("it has all of its memory")?;
        let had = g.has;
        self.gpu.more(&p.import.buffer, g, upto)?;
        if clean && g.has > had {
            self.pending.lock().zeros.push((p.import.clone(), had, g.has - had, 0));
        }
        Ok(g.has)
    }

    /// What waits to go into the card's own memory, submitted now. (Zeros first: nothing is cleared and filled in one go,
    /// what was given up rests for some frames before it is used again.)
    fn flush(&self) -> Result<(), Said> {
        let mut p = self.pending.lock();
        self.flushed(&mut p)
    }

    fn flushed(&self, p: &mut Pending) -> Result<(), Said> {
        if p.zeros.is_empty() && p.bytes.is_empty() {
            return Ok(());
        }
        // (All of it is there: who still copies has its room already and needs nothing of this.)
        let mut n = 0u32;
        while p.filling.load(std::sync::atomic::Ordering::Acquire) != 0 {
            n += 1;
            if n < 200 { std::hint::spin_loop() } else { std::thread::yield_now() }
        }
        // (It has to go through, `Gpu::surely`: nobody asks for it a second time.)
        let s = self.gpu.surely(Queue::Copies, &|c| {
            // (Copies have an order only across a barrier: those of the last time come before these, zeros before what goes in their
            // place, and what goes to one place twice in the order it was asked for.)
            c.buffers(if c.queue() == Queue::Main { Access::Work } else { Access::CopyTo }, Access::CopyTo);
            c.barriers();
            for (own, at, n, with) in &p.zeros {
                c.fill_buffer(&own.buffer, *at, *n, *with);
            }
            if !p.bytes.is_empty() {
                if !p.zeros.is_empty() {
                    c.buffers(Access::CopyTo, Access::CopyTo);
                    c.barriers();
                }
                let mut taken: BTreeMap<(usize, u64), u64> = BTreeMap::new();
                for &(ref own, at, from, o, n) in &p.bytes {
                    let who = Arc::as_ptr(own) as usize;
                    if taken.range(..(who, at + n)).next_back().is_some_and(|(k, m)| k.0 == who && k.1 + m > at) {
                        c.buffers(Access::CopyTo, Access::CopyTo);
                        c.barriers();
                        taken.clear();
                    }
                    taken.insert((who, at), n);
                    c.copy_buffer(&p.from[from], o, &own.buffer, at, n);
                }
            }
            if c.queue() == Queue::Main {
                c.buffers(Access::CopyTo, Access::Work);
                c.barriers();
            }
        })?;
        // (Submitted under the lock: in the order it was asked for. Nothing under way uses that memory.)
        let r = self.gpu.submit_for_all(Queue::Copies, vec![s], 0).map(|_| ());
        (p.at, p.all) = (0, 0);
        p.zeros.clear();
        p.bytes.clear();
        p.from.clear();
        r
    }

    /// Bytes into the card's own memory at `guest`, there for the next `settle`'s submission and all after it.
    ///
    /// # Safety
    /// [from, from + size) is readable.
    pub unsafe fn put(&self, guest: u64, from: *const u8, size: u64) -> Result<(), Said> {
        // SAFETY: the caller's promise.
        self.room(guest, size).map(|r| unsafe { r.fill(from) })
    }

    /// The same in two steps: the room for the bytes, whose place among all that goes over is taken with this. (The copy itself under a lock held up every other thread that made a buffer, 2026-12-28.)
    pub fn room(&self, guest: u64, size: u64) -> Result<Filling, Said> {
        let (own, at) = self.owned(guest, size)?;
        let mut p = self.pending.lock();
        // (Before any of this has its place: what goes over waits until all that has one is there.)
        if p.all > 0 && p.all + size > MOST {
            self.flushed(&mut p)?;
        }
        // (Copies in multiples of 4 bytes, from places that are.)
        let parts: Vec<(u64, u64)> = (0..size.div_ceil(PART).max(1)).map(|k| (k * PART, (size - k * PART).min(PART))).collect();
        let fits = p.from.last().is_some_and(|b| p.at + parts[0].1.next_multiple_of(4) <= b.size);
        let new = parts[fits as usize..].iter().map(|x| self.gpu.staging_buffer(x.1.next_multiple_of(4).max(GATHERED))).collect::<Result<Vec<_>, _>>()?;
        let mut new = new.into_iter();
        let mut to = Vec::with_capacity(parts.len());
        for (k, &(o, n)) in parts.iter().enumerate() {
            if k > 0 || !fits {
                p.from.extend(new.next());
                p.at = 0;
            }
            let (which, from) = (p.from.len() - 1, p.at);
            // SAFETY: a mapped buffer of ours with room for them (above), which nothing reads yet.
            to.push((unsafe { p.from[which].ptr().add(from as usize) }, n));
            let whole = n.next_multiple_of(4);
            p.at += whole;
            p.all += whole;
            p.bytes.push((own.clone(), at + o, which, from, whole.min(own.size - at - o)));
        }
        p.filling.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Filling { to: to.remove(0), more: to, under_way: p.filling.clone() })
    }

    /// The card's own memory holding all of [guest, guest + size), and where in it that begins.
    fn owned(&self, guest: u64, size: u64) -> Result<(Arc<Import>, u64), Said> {
        match self.find(guest) {
            Some(x) if x.import.host == 0 && guest + size <= x.guest + x.size => Ok((x.import.clone(), x.offset + (guest - x.guest))),
            _ => Err(format!("{guest:#x}+{size:#x} is no memory of the card's own")),
        }
    }

    /// The card's own memory at [guest, guest + size) holds zeros for the next `settle`'s submission and all after it (dwords).
    pub fn clear(&self, guest: u64, size: u64) -> Result<(), Said> {
        self.fill(guest, size, 0)
    }

    /// The same with another number in every dword.
    pub fn fill(&self, guest: u64, size: u64, with: u32) -> Result<(), Said> {
        let (own, at) = self.owned(guest, size)?;
        self.pending.lock().zeros.push((own, at, size, with));
        Ok(())
    }

    /// The card's own memory at [guest, guest + size), whole windows, becomes memory of the process at `host`: with `contents` what it holds then, all work submitted before done with it. `ready` puts the
    /// memory there, and once this returns the processor may use it. Its place on the card is kept for it (`back`).
    ///
    /// The card copies it in the same step that changes the table: what programs write goes to one place or the other, and nothing in between is lost. What is on its way and writes at the card's own address
    /// (`Writes`) is waited for, a few milliseconds at most. (Until 2026-12-25 it was read back first and the table changed with the next submission; what was written meanwhile was lost.)
    ///
    /// Without `contents` nothing of anybody's lies there and nothing under way uses it: the table says so from the next submission on, and nobody waits for anything. (Until 2026-12-28 every new buffer the
    /// processor fills waited for the card twice, under its maker's lock: 1-1 stood still for up to a quarter of a second whenever a part of it came in.)
    ///
    /// # Safety
    /// [host, host + size) belongs to the caller from `ready` on, and stays until `imported` says no more.
    pub unsafe fn share(&self, guest: u64, host: u64, size: u64, contents: bool, ready: &dyn Fn() -> bool) -> Result<Home, Said> {
        use std::sync::atomic::Ordering::SeqCst;
        let (own, at) = self.owned(guest, size)?;
        if size == 0 || (guest | size) % (1u64 << self.table().1) != 0 {
            return Err(format!("{guest:#x}+{size:#x} is not in whole windows"));
        }
        if !ready() {
            return Err(format!("no memory at {host:#x}+{size:#x}"));
        }
        // SAFETY: the caller's promise.
        unsafe { self.import(host, size) }?;
        let imp = self.imports.lock().get(&host).cloned().ok_or("the import went at once")?;
        if !contents {
            let mut g = self.change();
            self.cut(&mut g, guest, size)?;
            self.changes.lock().push(Change { at: guest - PT_BASE, size, to: Some((imp.clone(), 0)), from: None, _was: None });
            g.insert(guest, Place { guest, size, import: imp, offset: 0 });
            return Ok(Home(own, at));
        }
        // (What waits to go into it comes first: `put`, `clear`.)
        self.flush()?;
        own.closing.fetch_add(1, SeqCst);
        let t = std::time::Instant::now();
        while own.writers.load(SeqCst) != 0 && t.elapsed() < CLOSING {
            std::thread::sleep(std::time::Duration::from_micros(50));
        }
        let changed = || -> Result<(), Said> {
            let mut g = self.change();
            self.cut(&mut g, guest, size)?;
            self.changes.lock().push(Change { at: guest - PT_BASE, size, to: Some((imp.clone(), 0)), from: Some((own.clone(), at)), _was: None });
            g.insert(guest, Place { guest, size, import: imp.clone(), offset: 0 });
            Ok(())
        };
        let r = changed();
        own.closing.fetch_sub(1, SeqCst);
        r?;
        let n = self.now()?;
        if !self.gpu.wait(n) {
            return Err("the card stopped answering".into());
        }
        Ok(Home(own, at))
    }

    /// Memory of the process lent for [guest, guest + size) goes back to its place on the card from the next submission on,
    /// with what it holds then. The caller sees to it that the processor writes nothing there any more; the memory has to
    /// stay until `imported` says no more. Before anything else is put there: `now`.
    pub fn back(&self, guest: u64, size: u64, home: &Home) -> Result<(), Said> {
        let mut g = self.change();
        match g.get(&guest) {
            Some(x) if x.size == size && x.import.host != 0 => {}
            _ => return Err(format!("{guest:#x}+{size:#x} is not lent")),
        }
        let x = self.cut(&mut g, guest, size)?;
        self.changes.lock().push(Change { at: guest - PT_BASE, size, to: Some((home.0.clone(), home.1)), from: Some((x.import.clone(), x.offset)), _was: None });
        g.insert(guest, Place { guest, size, import: home.0.clone(), offset: home.1 });
        self.join(&mut g, guest);
        drop(g);
        self.release(x.import.host);
        Ok(())
    }

    /// The mapping at `guest` is one again with those before and after it that go on in the same memory (`cut` for what was lent
    /// from among them), and the table's entries say so: a buffer made later may reach over all of them.
    fn join(&self, g: &mut BTreeMap<u64, Place>, guest: u64) {
        let Some(x) = g.get(&guest).cloned() else { return };
        let goes_on = |a: &Place, b: &Place| Arc::ptr_eq(&a.import, &b.import) && a.guest + a.size == b.guest && a.offset + a.size == b.offset;
        let mut all = x.clone();
        if let Some(p) = g.range(..guest).next_back().map(|p| p.1.clone()).filter(|p| goes_on(p, &all)) {
            g.remove(&guest);
            all = Place { size: p.size + all.size, ..p };
        }
        if let Some(n) = g.range(guest + x.size..).next().map(|p| p.1.clone()).filter(|n| goes_on(&all, n)) {
            g.remove(&n.guest);
            all.size += n.size;
        }
        if all.size != x.size {
            self.show(all.guest - PT_BASE, all.size, &all.import, all.offset);
            g.insert(all.guest, all);
        }
    }

    /// Takes [guest, guest + size) out of the mapping that holds all of it; the parts before and after stay.
    fn cut(&self, g: &mut BTreeMap<u64, Place>, guest: u64, size: u64) -> Result<Place, Said> {
        let end = guest + size;
        let Some(x) = g.range(..=guest).next_back().map(|p| p.1.clone()).filter(|x| end <= x.guest + x.size) else {
            return Err(format!("{guest:#x}+{size:#x} is not inside one mapping"));
        };
        g.remove(&x.guest);
        if x.guest < guest {
            // (Shown again, shorter: its entries say how far it goes on. Those after it say so already.)
            self.show(x.guest - PT_BASE, guest - x.guest, &x.import, x.offset);
            g.insert(x.guest, Place { size: guest - x.guest, ..x.clone() });
        }
        if x.guest + x.size > end {
            g.insert(end, Place { guest: end, size: x.guest + x.size - end, offset: x.offset + (end - x.guest), import: x.import.clone() });
        }
        Ok(x)
    }

    /// Game memory [guest, guest + size), whole windows inside one mapping, lies in the card's own memory from the next
    /// submission on, with what it holds then: for what only the card uses. The processor sees nothing of what the card
    /// writes there, nor the card what the processor writes.
    pub fn own(&self, guest: u64, size: u64) -> Result<(), Said> {
        let grain = 1u64 << self.table().1;
        if size == 0 || (guest | size) % grain != 0 {
            return Err(format!("{guest:#x}+{size:#x} is not in whole windows"));
        }
        let new = Arc::new(Import { host: 0, size, buffer: std::mem::ManuallyDrop::new(self.gpu.buffer(size)?), gpu: self.gpu, graves: self.graves.clone(), writers: Default::default(), closing: Default::default(), grown: Default::default(), far: false });
        let mut g = self.change();
        let x = self.cut(&mut g, guest, size)?;
        self.changes.lock().push(Change { at: guest - PT_BASE, size, to: Some((new.clone(), 0)), from: Some((x.import.clone(), x.offset + (guest - x.guest))), _was: None });
        g.insert(guest, Place { guest, size, import: new, offset: 0 });
        Ok(())
    }

    /// What changed so far goes to the card now, ahead of whatever is put there from here on. Needed after `back` and `moved`: they copy whole windows, and with the next submission only. What was `put` into
    /// one of those in between went ahead of that, and the copy laid the window's old contents over it (found 2026-12-25: a small buffer made in a window just given back held what was there before, a
    /// mesh's table of buffers for one, and programs went round in endless loops until the watchdog stopped them).
    ///
    /// Back comes the submission it is done with.
    pub fn now(&self) -> Result<u64, Said> {
        let _order = self.order.lock();
        match self.settle()? {
            Some(s) => self.gpu.submit_for_all(Queue::Main, vec![s], self.gpu.next_submission() - 1),
            None => Ok(self.gpu.next_submission() - 1),
        }
    }

    /// Stretches of the game's memory (address, size, a piece, where in it), whole windows of the card's own, each mapped by itself (`lay`), lie there from the next submission on: with what they hold then
    /// (`contents`), or with what is there already (`copied`). All or none: false where something on its way writes to one of them at the card's own address (`Writes`). All work submitted before is done
    /// with them by then, in every queue. (Work recorded with the card's address and submitted later still reads the old place: the caller keeps that for a while.) Before anything else is put there: `now`.
    pub fn moved(&self, l: &[(u64, u64, Arc<Import>, u64)], contents: bool) -> Result<bool, Said> {
        // (What waits to go into them comes first: `put`, `clear`.)
        self.flush()?;
        let grain = 1u64 << self.table().1;
        let mut g = self.change();
        let place = |a: u64, n: u64| match g.range(..=a).next_back().map(|p| p.1).filter(|x| x.import.host == 0 && a + n <= x.guest + x.size) {
            Some(x) => Ok((x.import.clone(), x.offset + (a - x.guest))),
            None => Err(format!("{a:#x}+{n:#x} is no memory of the card's own")),
        };
        let mut from = Vec::with_capacity(l.len());
        for (guest, size, to, at) in l {
            if *size == 0 || (guest | size | at) % grain != 0 || at + size > to.size {
                return Err(format!("{guest:#x}+{size:#x} to {at:#x} of {:#x}: not whole windows", to.size));
            }
            let own = place(*guest, *size)?;
            if own.0.writers.load(std::sync::atomic::Ordering::SeqCst) != 0 {
                return Ok(false);
            }
            from.push(own);
        }
        for ((guest, size, to, at), own) in l.iter().zip(from) {
            self.cut(&mut g, *guest, *size)?;
            self.changes.lock().push(Change { at: guest - PT_BASE, size: *size, to: Some((to.clone(), *at)), from: contents.then(|| own.clone()), _was: Some(own.0) });
            g.insert(*guest, Place { guest: *guest, size: *size, import: to.clone(), offset: *at });
        }
        Ok(true)
    }

    /// Whether something writes at the card's own address into the memory `g` lies in (`to_write`), so that nothing in there can move now.
    pub fn held(&self, g: u64) -> bool {
        self.find(g).is_some_and(|x| x.import.writers.load(std::sync::atomic::Ordering::SeqCst) != 0)
    }

    /// Where game address `g` lies, for something that writes there at the card's own address: it stays there as long as the second is kept.
    pub fn to_write(&self, g: u64) -> Option<(Place, Writes)> {
        loop {
            let v = self.version();
            let p = self.find(g)?;
            let w = Writes::new(&p.import);
            // (Moved in between: looked up again. `moved` changes the version first and asks for writers then.)
            if self.version() == v {
                return Some((p, w));
            }
        }
    }

    /// An experiment (`frame --flat`): all of the game's memory in one buffer of the card's as large as the table's span, each
    /// address where it lies in that; the windows `not` stay where they were for whoever asks `find`.
    pub fn flat(&self, not: &std::collections::HashSet<u64>) -> Result<u64, Said> {
        let g = self.places();
        let all = Arc::new(Import { host: 0, size: PT_END - PT_BASE, buffer: std::mem::ManuallyDrop::new(self.gpu.span(PT_END - PT_BASE)?), gpu: self.gpu, graves: self.graves.clone(), writers: Default::default(), closing: Default::default(), grown: Default::default(), far: false });
        let parts: Vec<(u64, u64)> = g.iter().map(|p| (p.guest - PT_BASE, p.size.next_multiple_of(64 << 10))).collect();
        self.gpu.fill(&all.buffer, &parts)?;
        let mut c = self.gpu.commands()?;
        for p in &g {
            c.copy_buffer(p.import.buffer(), p.offset, &all.buffer, p.guest - PT_BASE, p.size);
        }
        c.buffers(Access::CopyTo, Access::Work);
        c.barriers();
        let n = self.gpu.submit(vec![c.finish()], &[], None)?;
        self.gpu.wait(n);
        let mut w = self.change();
        for p in g {
            let (mut at, end) = (p.guest, p.guest + p.size);
            w.remove(&p.guest);
            while at < end {
                // (Runs of windows that stay, and of those that don't.)
                let stays = not.contains(&(at >> 16));
                let mut to = at;
                while to < end && not.contains(&(to >> 16)) == stays {
                    to = ((to >> 16) + 1) << 16;
                }
                let to = to.min(end);
                let (import, offset) = if stays { (p.import.clone(), p.offset + (at - p.guest)) } else { (all.clone(), at - PT_BASE) };
                w.insert(at, Place { guest: at, size: to - at, import, offset });
                at = to;
            }
        }
        Ok(all.buffer.address)
    }

    /// Game addresses [guest, guest + size) show nothing any more: reads there give zeros, writes are
    /// dropped. Mappings partly inside keep the rest.
    pub fn unmap(&self, guest: u64, size: u64) {
        let (lo, hi) = (guest.max(PT_BASE), (guest + size).min(PT_END));
        if lo >= hi {
            return;
        }
        let mut g = self.change();
        let keys: Vec<u64> = g.range(..hi).rev().take_while(|(_, x)| x.guest + x.size > lo).map(|(&k, _)| k).collect();
        for k in keys {
            let x = g.remove(&k).unwrap();
            let (a, z) = (x.guest.max(lo) - PT_BASE, (x.guest + x.size).min(hi) - PT_BASE);
            if (a | z) % (1u64 << self.table().1) == 0 {
                self.changes.lock().push(Change { at: a, size: z - a, to: None, from: None, _was: Some(x.import.clone()) });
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

    /// The places, to change them.
    fn change(&self) -> parking_lot::RwLockWriteGuard<'_, BTreeMap<u64, Place>> {
        let g = self.places.write();
        self.version.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        g
    }

    /// Changes whenever a place does: what `find` said before is right as long as this, read before it, stays.
    pub fn version(&self) -> u64 {
        self.version.load(std::sync::atomic::Ordering::SeqCst)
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

    /// A megabyte of the port's own memory that the game's programs can be pointed to: the address they know it by, and where the
    /// processor writes it (what is there when a submission runs is what they read). It stays for good.
    pub fn mine(&self) -> Result<(u64, *mut u8), Said> {
        let mut g = self.shadows.lock();
        let at = (0..SHADOW_BYTES / SHADOW_PIECE).rev().map(|k| k * SHADOW_PIECE).find(|at| !g.contains_key(at)).ok_or("no place left for memory of the port's own")?;
        let layout = std::alloc::Layout::from_size_align(SHADOW_PIECE as usize, self.gpu.caps.import.max(PAGE) as usize).map_err(|e| e.to_string())?;
        // SAFETY: a layout of some size; it stays for good.
        let p = unsafe { std::alloc::alloc_zeroed(layout) };
        if p.is_null() {
            return Err("no memory of the port's own for the game's programs".into());
        }
        let host = p as u64;
        // SAFETY: never freed; its owner writes only what no submission under way reads.
        unsafe { self.import(host, SHADOW_PIECE) }?;
        let imp = self.imports.lock().get(&host).cloned().ok_or("its import is gone")?;
        if !self.show(SHADOW + at - PT_BASE, SHADOW_PIECE, &imp, 0) {
            return Err("the table can't show memory of the port's own".into());
        }
        // (No code lies there: whatever would share the place says so.)
        g.insert(at, u64::MAX - at);
        Ok((SHADOW + at, p))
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
    /// How what the processor wrote was looked for (`follow`) since this was asked last.
    pub fn told_looks(&self) -> String {
        let n = [0, 1, 2, 3].map(|k| self.looked[k].swap(0, std::sync::atomic::Ordering::Relaxed));
        let each = |v: u64| v as f64 / n[0].max(1) as f64;
        format!("looked {} times for what the processor wrote, {:.0} us each, in {:.1} stretches of {:.1} MiB", n[0], each(n[1]), each(n[2]), each(n[3]) / 1048576.0)
    }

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_in_use_as_stretches() {
        let l = |b: u128| stretches(b).collect::<Vec<_>>();
        assert_eq!(l(0), vec![]);
        assert_eq!(l(0b1101_1100), vec![(2, 3), (6, 2)]);
        assert_eq!(l(1 | 1 << 63 | 1 << 64 | 1 << 127), vec![(0, 1), (63, 2), (127, 1)]);
        assert_eq!(l(u128::MAX), vec![(0, 128)]);
    }
}
