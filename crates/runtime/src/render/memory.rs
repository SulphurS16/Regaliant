//! The game's GPU memory handed to the card (`agc::space`), from the kernel stand-in's mappings
//! (`mem`, `sections`).
//!
//! A new mapping of direct memory the card may use (protection with GPU access) is imported at once,
//! inside the call that maps it: the system's second view of its pages (the alias view `sections`
//! makes for every mapping, never protected) is new and untouched then, and the game gets the address
//! only after. The page table follows the mappings; an import follows its alias view, released once
//! no mapping shows it, and the alias view stays until the device has let the import go
//! (`imported`, asked by `sections::alias_unref` and `retry_deferred`).

use crate::sections::alias_of;
use std::sync::atomic::{AtomicU64, Ordering, Ordering::Relaxed};

/// Mappings imported, refused (not direct memory, no GPU access, outside the table's span) and
/// failed; alias views released.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Mappings that stand behind images only (`images_only`), and their bytes.
static BEHIND: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// What a mapping being made is for, by who asks for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum For {
    /// Anything: shared with the card.
    Any,
    /// It stands behind the engine's images as long as it is mapped and is read and written by nothing else: the two pools
    /// of its render targets (asked for at eboot+0x91c82e and 0x91c965, 1.6 GiB). The images are ours, so the card gets
    /// none of it (what it gets is held in the PC's memory whole), and the process has it only where something writes
    /// (`sections::map_loose`). Its textures' own memory never comes here (`pixels`).
    Images,
    /// The frame allocators' blocks (asked for in `block`, three or four of 120 MiB): each frame's constants, descriptors and
    /// lists, filled anew by the processor and read by the card's programs over and over, which out of the PC's memory
    /// took 25 of 121 ms of two frames' work in the courtyard (`frame --own`, 2026-12-22). The card has a copy that
    /// follows (`twin`). What programs write there (particles) lies in pages of its own and stays with the card.
    Frames,
}

/// `DS_RENDER_IMPORT_ALL=1`: always any, to compare.
pub fn asked_for(size: u64) -> For {
    let base = crate::own::base();
    if size < 64 << 20 || import_all() || base == 0 {
        return For::Any;
    }
    if BLOCK.get() {
        return if enough() { For::Any } else { For::Frames };
    }
    // (The memory map's lock is held here: the system's own word on what can be read.)
    for a in crate::exception::current_guest_returns(12, &crate::exception::readable) {
        match a.wrapping_sub(base) {
            0x91c82e | 0x91c965 => {
                BEHIND[0].fetch_add(1, Relaxed);
                BEHIND[1].fetch_add(size, Relaxed);
                return For::Images;
            }
            _ => {}
        }
    }
    For::Any
}

/// Whether the frame allocators' blocks have copies enough on the card: four hold what its frames take, more of them come of moments when many pile up and stay from then on. Where the card's
/// memory is short its programs read those later ones out of the PC's.
fn enough() -> bool {
    let small = super::gpu().and_then(|g| g.memory_share()).is_some_and(|m| m.1 < 10 << 30);
    small && super::space().is_some_and(|s| s.twins().len() >= 4)
}

thread_local! {
    /// The engine asks for a frame allocator's block on this thread now (`block`).
    static BLOCK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The one place where the frame allocators ask for a block, and the engine's region allocator it asks (the allocator, bytes, alignment,
/// kind; what comes back: a record with the bytes at +0x58, the address at +0x60, or 0).
///
/// **Here and not where memory is mapped** (`asked_for`), which until 2026-12-23 was all there was: the region allocator keeps what was given
/// back to it mapped and hands it on where it is large enough. A block that came out of a loader's old buffer (135 MiB, in every kept frame)
/// was missed, and each frame that used it read its constants, its lights and two tables of 4 and 8 MiB out of the PC's memory: 8-1's two kept
/// frames took the card 34 ms with it there and 13.4 with it on the card.
const ASKS: u32 = 0x7ff16b;
const REGION: u32 = 0x801d00;

/// Where they give a block back that no frame uses any more, and the region allocator's function that takes it (the allocator, the record).
///
/// The engine hands such a stretch on in pieces, or as part of a larger one, to whoever asks next. So none may go back as it is, memory of the
/// process alone with a copy on the card: until 2026-12-23 it did, and when a new block lay half over an old one the old one's other half was gone
/// (run 20261223-110809, at the start of the Tower Knight's fight). What comes back is kept for the next that is asked for (`Spare`), which
/// spares mapping it anew in play; more than that becomes shared memory again first.
///
/// (There are two such calls in 0x7fe540. The one at 0x7fe6c4 gives back the record of a group of blocks, 64 KiB, and that one was ours until 2026-12-25: no block was ever kept. Each place loaded left one or two
/// behind with their copies on the card, looked through before every submission, while the engine had long lent their memory to others. This one has the block's address, record +0x10.)
const GIVES: u32 = 0x7fe762;
const TAKES: u32 = 0x801a10;

/// Blocks given out by the engine, those that came out of memory mapped before; given back and kept, given out again, given back for good; times
/// an allocator didn't say which pieces are in use.
static BLOCKS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Blocks no frame uses, for the next that is asked for: whose they are (each allocator asks for its own size), their records, their bytes.
/// To the engine they are still given out.
struct Spare(Vec<(u64, u64, u64)>);

static SPARE: parking_lot::Mutex<Spare> = parking_lot::Mutex::new(Spare(Vec::new()));

impl Spare {
    /// So many are kept. (120 MiB each. Of the four or five in use in a fight one or two come and go.)
    const MOST: usize = 2;

    /// `DS_RENDER_SPARE_BLOCKS=<n>`: so many instead (0: each goes back to the engine, to see that way at work).
    fn most() -> usize {
        static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *N.get_or_init(|| std::env::var("DS_RENDER_SPARE_BLOCKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(Self::MOST))
    }

    /// One comes back: whether it is kept.
    fn keep(&mut self, allocator: u64, record: u64, size: u64) -> bool {
        let room = self.0.len() < Self::most();
        if room {
            self.0.push((allocator, record, size));
        }
        room
    }

    /// One of the allocator's with at least `size` bytes.
    fn take(&mut self, allocator: u64, size: u64) -> Option<u64> {
        let k = self.0.iter().position(|s| s.0 == allocator && s.2 >= size)?;
        Some(self.0.swap_remove(k).1)
    }
}

extern "sysv64" fn back(allocator: u64, record: u64) {
    if record != 0 {
        // SAFETY: a record of the engine's region allocator, found by it just now.
        let (at, size) = unsafe { (crate::own::rd::<u64>(record + 0x60), crate::own::rd::<u64>(record + 0x58)) };
        if crate::mem::MEM.lock().find(at).is_some_and(|v| v.slots & crate::sections::WATCHED != 0) {
            if SPARE.lock().keep(allocator, record, size) {
                BLOCKS[2].fetch_add(1, Relaxed);
                return;
            }
            BLOCKS[4].fetch_add(1, Relaxed);
            anew(at, size, "a block the frame allocators gave back");
        }
    }
    // SAFETY: the engine's function at its place in the module, as the call names it.
    let f: extern "sysv64" fn(u64, u64) = unsafe { std::mem::transmute(crate::own::base() + TAKES as u64) };
    f(allocator, record);
}

/// The control command `wholeblocks 1`: every block is asked about whole again, to compare within one run.
pub static WHOLE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The frame allocators that asked for blocks.
static ALLOCATORS: parking_lot::Mutex<Vec<u64>> = parking_lot::Mutex::new(Vec::new());

/// Which pieces of the blocks are in use now (`agc::space::InUse`), read off the allocators under their own lock. An allocator: its lock's
/// address at +0x80 (0 free, -1 taken), a piece's bytes at +0x88, its groups of blocks from +0x518 on (a list's head: the next at +0, itself at the end); a
/// group: its blocks from +0x10 on; a block: the next one at +0, its address at +0x10, a bit for each of its 120 pieces in use at +0x18 (0x7fea60 looks for
/// a clear one there, 0x7fe540 clears a frame's).
pub fn in_use(out: &mut Vec<(u64, u64, u128)>) {
    use crate::own::rd;
    if WHOLE.load(Relaxed) {
        return;
    }
    match super::space().map_or(0, |s| s.nobodys.swap(0, Relaxed)) {
        0 => {}
        at => crate::warn!("render: memory: the block at {at:#x}, which has a copy on the card, stands in none of the engine's lists any more: it was given back unnoticed"),
    }
    // SAFETY: records of the engine's, given out as it knows; its allocators, which live as long as it does, read while nobody changes them.
    unsafe {
        out.extend(SPARE.lock().0.iter().map(|s| (rd::<u64>(s.1 + 0x60), 1, 0)));
        // (Its own lock isn't held meanwhile: the engine asks for a block, `block`, with the allocator's taken.)
        let l = ALLOCATORS.lock().clone();
        for a in l {
            let lock = rd::<u64>(a + 0x80) as *const std::sync::atomic::AtomicI64;
            // (Taken by the engine all the while, for a new block: its blocks are asked about whole this once.)
            if lock.is_null() || !(0..4000).any(|_| {
                std::hint::spin_loop();
                (*lock).load(Relaxed) == 0 && (*lock).compare_exchange(0, -1, Ordering::Acquire, Relaxed).is_ok()
            }) {
                BLOCKS[5].fetch_add(1, Relaxed);
                continue;
            }
            let (piece, head) = (rd::<u64>(a + 0x88), a + 0x518);
            let mut group = rd::<u64>(head);
            while group != head {
                let list = group + 0x10;
                let mut b = rd::<u64>(list);
                while b != list {
                    out.push((rd(b + 0x10), piece, rd::<u64>(b + 0x18) as u128 | (rd::<u64>(b + 0x20) as u128) << 64));
                    b = rd(b);
                }
                group = rd(group);
            }
            (*lock).store(0, Ordering::Release);
        }
    }
}

extern "sysv64" fn block(allocator: u64, size: u64, align: u32, kind: u32) -> u64 {
    {
        let mut l = ALLOCATORS.lock();
        if !l.contains(&allocator) {
            l.push(allocator);
        }
    }
    if let Some(r) = SPARE.lock().take(allocator, size) {
        BLOCKS[3].fetch_add(1, Relaxed);
        return r;
    }
    BLOCK.set(true);
    let (r, at, size) = region(allocator, size, align, kind);
    if r != 0 {
        BLOCKS[0].fetch_add(1, Relaxed);
        let ours = |a: u64| super::space().is_some_and(|s| s.behind(a).is_some());
        if super::space().is_some() && !(ours(at) && ours(at + size - 1)) && !enough() && anew(at, size, "a block of the frame allocators") {
            BLOCKS[1].fetch_add(1, Relaxed);
        }
    }
    BLOCK.set(false);
    r
}

/// The engine's region allocator: what it gives back, and where and how large that stretch is.
fn region(allocator: u64, size: u64, align: u32, kind: u32) -> (u64, u64, u64) {
    // SAFETY: the engine's function at its place in the module, as the calls name it.
    let f: extern "sysv64" fn(u64, u64, u32, u32) -> u64 = unsafe { std::mem::transmute(crate::own::base() + REGION as u64) };
    let r = f(allocator, size, align, kind);
    if r == 0 {
        return (0, 0, 0);
    }
    // SAFETY: the record it just gave.
    unsafe { (r, crate::own::rd(r + 0x60), crate::own::rd::<u64>(r + 0x58).max(1)) }
}

/// [at, at + size), a stretch the engine keeps mapped and has just given to nobody but the one who asks, is mapped again as what it is
/// for now.
fn anew(at: u64, size: u64, what: &str) -> bool {
    let mut m = crate::mem::MEM.lock();
    let Some(v) = m.find(at).cloned().filter(|v| v.kind == crate::mem::VmaKind::Direct) else {
        crate::warn!("render: memory: {what} at {at:#x}+{size:#x} is no direct memory: it stays as it is");
        return false;
    };
    match m.map(at, size, v.kind, v.prot, v.phys + (at - v.start), v.mtype, &v.name) {
        Ok(_) => {
            crate::info!("render: memory: {at:#x}+{size:#x}: {what} out of memory mapped before ({:#x}+{:#x}), mapped anew", v.start, v.size);
            true
        }
        Err(e) => {
            crate::error!("render: memory: {what} at {at:#x}+{size:#x} could not be mapped anew: {e:?}");
            false
        }
    }
}

/// The engine's page allocator, which the region allocator asks: where its state's address lies, and the lock around it (0 free, -1 taken).
/// Two pools of 0xa0 bytes, flexible memory and direct: at +0x00 the head of the list of stretches given out, at +0x28 of those it keeps mapped
/// for nobody (a head: 0, the first at +0x10; a stretch: itself at +0x20, the next one's list part at +0x30, whose it is at +0x40, its bytes at
/// +0x58, its address at +0x60). Whose it is: an allocator of the engine's, its name at +0x10.
const PAGES: u64 = 0x2ee_4d60;
const PAGES_LOCK: u64 = 0x2ee_4b60;

/// What it holds, by who has it; and what it keeps for nobody: bytes, stretches, the largest.
fn pages() -> Option<(Vec<(String, u64, u64)>, [(u64, u64, u64); 2])> {
    use crate::own::rd;
    let base = crate::own::base();
    if base == 0 {
        return None;
    }
    // SAFETY: the engine's state and its lock, taken as the engine takes it (0x80d640), given back below; nothing in between waits for it.
    unsafe {
        let state = rd::<u64>(base + PAGES);
        if state == 0 {
            return None;
        }
        let lock = &*((base + PAGES_LOCK) as *const AtomicU64);
        let since = std::time::Instant::now();
        while lock.compare_exchange(0, u64::MAX, std::sync::atomic::Ordering::Acquire, Relaxed).is_err() {
            if since.elapsed().as_millis() > 100 {
                return None;
            }
            std::hint::spin_loop();
        }
        let list = |head: u64| {
            let (mut l, mut at) = (Vec::new(), rd::<u64>(head + 0x10));
            while l.len() < 1 << 16 {
                let r = rd::<u64>(at);
                if r == 0 {
                    break;
                }
                l.push((rd::<u64>(r + 0x40), rd::<u64>(r + 0x58), rd::<u64>(r + 0x60)));
                at = rd::<u64>(r + 0x30);
            }
            l
        };
        let pools = [state, state + 0xa0].map(|p| (list(p), list(p + 0x28)));
        lock.store(0, std::sync::atomic::Ordering::Release);
        let mut by = std::collections::BTreeMap::<u64, (u64, u64)>::new();
        for &(who, n, _) in pools.iter().flat_map(|p| &p.0) {
            let e = by.entry(who).or_default();
            (e.0, e.1) = (e.0 + n, e.1 + 1);
        }
        let name = |who: u64| {
            let at = if who == 0 { 0 } else { rd::<u64>(who + 0x10) };
            let text = if at < base || at >= base + 0x300_0000 { String::new() } else { (0..32).map(|k| rd::<u8>(at + k)).take_while(|&c| c != 0).map(char::from).collect() };
            format!("{text} at {:#x}", who.wrapping_sub(base))
        };
        let mut l: Vec<_> = by.into_iter().map(|(who, (n, k))| (name(who), n, k)).collect();
        l.sort_by_key(|x| std::cmp::Reverse(x.1));
        Some((l, pools.map(|p| (p.1.iter().map(|x| x.1).sum(), p.1.len() as u64, p.1.iter().map(|x| x.1).max().unwrap_or(0)))))
    }
}

/// The calls answered here (`own::calls`).
pub fn calls() -> Vec<crate::own::Call> {
    vec![
        crate::own::Call { at: ASKS, of: REGION, name: "the frame allocators' blocks", ours: block as *const () as usize },
        crate::own::Call { at: GIVES, of: TAKES, name: "a frame allocators' block given back", ours: back as *const () as usize },
    ]
}

/// The card gets a copy of [guest, guest + size), memory of `sections::map_watched`, that follows it. False: it has nothing
/// there.
pub fn twin(guest: u64, size: u64) -> bool {
    let Some(sp) = super::space() else { return false };
    // SAFETY: mapped just now, nothing has its address yet; it stays the frame allocators' (`back`) until it is mapped anew, which
    // `unmapped` tells the card's side first.
    match unsafe { sp.twin(guest, guest, size) } {
        Ok(()) => {
            crate::info!("render: memory: {guest:#x}+{size:#x}: the frame allocators', with a copy on the card");
            true
        }
        Err(e) => {
            crate::warn!("render: memory: no copy on the card for the frame allocators' {guest:#x}+{size:#x}: {e}");
            false
        }
    }
}

/// `DS_RENDER_IMPORT_ALL=1`: every mapping the card may use is given to it, whoever asked for it.
pub fn import_all() -> bool {
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ALL.get_or_init(|| std::env::var("DS_RENDER_IMPORT_ALL").is_ok_and(|v| v.trim() == "1"))
}

/// The pixels in game memory [a, a + n) are in the card's image now (a file's texture, `textures`): memory behind images
/// is given back.
pub fn uploaded(a: u64, n: u64) {
    crate::sections::loose_done(a, n);
}

/// `DS_MAP_CHAINS=1` (diagnosis): who asked for the mappings imported, by the game's call chain: how many, their bytes,
/// how many are mapped now and their bytes, one of their addresses. Whose memory holds nothing but images needs no import.
/// (By return addresses, named only when told: named at each mapping, a start took minutes.)
static CHAINS: parking_lot::Mutex<Option<std::collections::HashMap<Chain, [u64; 5]>>> = parking_lot::Mutex::new(None);
type Chain = [u64; 12];
/// The mappings of `CHAINS`: address -> (size, chain).
static WHOSE: parking_lot::Mutex<std::collections::BTreeMap<u64, (u64, Chain)>> = parking_lot::Mutex::new(std::collections::BTreeMap::new());

fn chains() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_MAP_CHAINS").is_ok_and(|v| v.trim() == "1"))
}

fn note(guest: u64, size: u64) {
    // (The memory map's lock is held here, as in `asked_for`.)
    let l = crate::exception::current_guest_returns(12, &crate::exception::readable);
    let chain: Chain = std::array::from_fn(|k| l.get(k).copied().unwrap_or(0));
    let mut g = CHAINS.lock();
    let e = g.get_or_insert_with(Default::default).entry(chain).or_insert([0, 0, 0, 0, guest]);
    e[0] += 1;
    e[1] += size;
    e[2] += 1;
    e[3] += size;
    WHOSE.lock().insert(guest, (size, chain));
}

fn named(c: &Chain) -> String {
    c.iter().filter(|&&a| a != 0).map(|&a| crate::exception::describe(a)).collect::<Vec<_>>().join(" <- ")
}

fn note_gone(guest: u64, size: u64) {
    let mut w = WHOSE.lock();
    let l: Vec<u64> = w.range(guest..guest + size).map(|x| *x.0).collect();
    let mut g = CHAINS.lock();
    for a in l {
        if let Some((n, c)) = w.remove(&a) {
            if let Some(e) = g.as_mut().and_then(|g| g.get_mut(&c)) {
                e[2] = e[2].saturating_sub(1);
                e[3] = e[3].saturating_sub(n);
            }
        }
    }
}

/// `tables` (control command): the next draws' tables, by who made the memory they lie in: the heap's allocation where it was
/// kept (`DS_HALF_ALLOCS=1`), else the mapping (`DS_MAP_CHAINS=1`).
pub fn tables(draws: i64) {
    use agc::build::{LOOK, SEEN};
    SEEN.lock().clear();
    LOOK.store(draws, Relaxed);
    std::thread::spawn(move || {
        for _ in 0..100 {
            std::thread::sleep(std::time::Duration::from_millis(100));
            if LOOK.load(Relaxed) <= 0 {
                break;
            }
        }
        let seen = std::mem::take(&mut *SEEN.lock());
        let mut by: std::collections::BTreeMap<String, (u32, u32, std::collections::BTreeSet<u64>, u64)> = Default::default();
        for (a, n) in seen {
            let who = if super::buffers::is_ours(a) {
                "the card's own memory".into()
            } else if let Some((b, (s, c))) = WHOSE.lock().range(..=a).next_back().filter(|x| a < x.0 + x.1 .0).map(|(b, x)| (*b, x.clone())) {
                format!("mapping {b:#x}+{s:#x} by {}", named(&c))
            } else {
                format!("nobody known, the MiB {:#x}", a >> 20 << 20)
            };
            let e = by.entry(who).or_insert((0, 0, Default::default(), a));
            e.0 += n;
            e.1 += 1;
            e.2.insert(a >> 16);
        }
        let mut l: Vec<_> = by.into_iter().collect();
        l.sort_by_key(|x| std::cmp::Reverse(x.1 .0));
        crate::info!("render: tables of {draws} draws, {} makers:", l.len());
        for (who, (n, places, windows, a)) in l.iter().take(60) {
            crate::info!("render: tables: read by {n}, {places} places of 256 bytes in {} windows, one at {a:#x}: {who}", windows.len());
        }
    });
}

/// A new mapping [guest, guest + size), its alias view in `slot` (`mem::section_commit`): imported and
/// entered in the page table when the card may use it (direct or flexible memory with GPU access:
/// the compute queues' command buffers and labels lie in flexible memory).
pub fn mapped(guest: u64, size: u64, slot: u8, kind: crate::mem::VmaKind, prot: u32) {
    use crate::mem::VmaKind;
    let Some(sp) = super::space() else { return };
    let gpu_access = prot & (crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE) != 0;
    if !gpu_access {
        return;
    }
    if !matches!(kind, VmaKind::Direct | VmaKind::Flexible) || guest < rdna::translate::PT_BASE || guest + size > rdna::translate::PT_END {
        let n = COUNTS[1].fetch_add(1, Relaxed);
        if n < 16 {
            crate::warn!("render: memory: {kind:?} memory {guest:#x}+{size:#x} (prot {prot:#x}) the card may use is not imported (outside the page table's span, or not direct or flexible memory)");
        }
        return;
    }
    if chains() {
        note(guest, size);
    }
    let direct = kind == VmaKind::Direct;
    let host = alias_of(guest, slot);
    let t = std::time::Instant::now();
    // SAFETY: the alias view was mapped just now and nothing has its address yet; it stays while
    // `imported` says so.
    match unsafe { sp.import(host, size) } {
        Ok(()) => {
            if !sp.map(guest, host, size) {
                crate::error!("render: memory: {guest:#x}+{size:#x} imported but not entered in the page table");
            }
            let n = COUNTS[0].fetch_add(1, Relaxed);
            if n < 64 || size >= 64 << 20 || !direct {
                crate::info!("render: memory: {} memory {guest:#x}+{size:#x} (prot {prot:#x}) imported in {:.1} ms", if direct { "direct" } else { "flexible" }, t.elapsed().as_secs_f64() * 1e3);
            }
        }
        Err(e) => {
            COUNTS[2].fetch_add(1, Relaxed);
            crate::error!("render: memory: {kind:?} memory {guest:#x}+{size:#x} could not be imported: {e}");
        }
    }
}

/// [guest, guest + size) is unmapped (`mem::section_release`, each piece): its entries cleared, the
/// images of textures there forgotten.
pub fn unmapped(guest: u64, size: u64) {
    if chains() {
        note_gone(guest, size);
    }
    if let Some(sp) = super::space() {
        sp.unmap(guest, size);
        sp.untwin(guest, size);
    }
    if let Some(im) = super::images() {
        im.forget(guest, size);
    }
}

/// The alias view of guest [guest, ..) in `slot` has no mapping left (`sections::alias_unref`): its
/// import goes once nothing holds it.
pub fn alias_done(slot: u8, guest: u64) {
    if let Some(sp) = super::space() {
        sp.release(alias_of(guest, slot));
        COUNTS[3].fetch_add(1, Relaxed);
    }
}

/// Whether the alias view of guest [guest, guest + size) in `slot` may still be imported.
pub fn imported(slot: u8, guest: u64, size: u64) -> bool {
    super::space().is_some_and(|sp| sp.imported(alias_of(guest, slot), size))
}

pub fn status() -> String {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    let l = |i: usize| crate::sections::LOOSE_COUNTS[i].load(Relaxed);
    let mut s = format!(
        "    render: memory: {} mappings imported, {} out of the table's reach, {} failed; {} alias views released; {} behind images only ({} MiB): {} MiB given back after their upload, {} times touched later (last at {:#x})\n",
        c(0), c(1), c(2), c(3), BEHIND[0].load(Relaxed), BEHIND[1].load(Relaxed) >> 20, l(2) >> 20, l(0), l(1)
    );
    let b = |i: usize| BLOCKS[i].load(Relaxed);
    s += &format!(
        "    render: memory: {} blocks of the frame allocators, {} of them out of memory mapped before; {} given back and kept ({} there now), {} given out again, {} given back for good; {} times not told which pieces are in use\n",
        b(0),
        b(1),
        b(2),
        SPARE.lock().0.len(),
        b(3),
        b(4),
        b(5)
    );
    if let Some((by, idle)) = pages() {
        let l: Vec<String> = by.iter().take(12).map(|(who, n, k)| format!("{who} {} MiB in {k}", n >> 20)).collect();
        s += &format!("    render: memory: the engine's page allocator has given out {} MiB: {}\n", by.iter().map(|x| x.1).sum::<u64>() >> 20, l.join(", "));
        let l: Vec<String> = idle.iter().zip(["flexible", "direct"]).map(|(x, k)| format!("{} MiB of {k} memory in {} stretches (the largest {} MiB)", x.0 >> 20, x.1, x.2 >> 20)).collect();
        s += &format!("    render: memory: it keeps mapped for nobody: {}\n", l.join(", "));
    }
    if let Some(sp) = super::space() {
        let c = |i: usize| sp.sent[i].load(Relaxed);
        if c(2) > 0 {
            s += &format!("    render: memory: the frame allocators' copies on the card: {} MiB in {} stretches sent before {} submissions, {:.0} us each to find and record\n", c(1) >> 20, c(0), c(2), c(3) as f64 / c(2) as f64);
        }
    }
    if let Some(g) = CHAINS.lock().as_ref() {
        let mut l: Vec<_> = g.iter().collect();
        l.sort_by_key(|x| std::cmp::Reverse(x.1[3]));
        // (Every mapping with its chain's place in the list below: beside what a kept frame's work needs, `frame --needs`.)
        if let Some(d) = crate::run_dir() {
            let at: std::collections::HashMap<&Chain, usize> = l.iter().enumerate().map(|(k, x)| (x.0, k)).collect();
            let t: String = WHOSE.lock().iter().map(|(a, (n, c))| format!("{a:x} {n:x} {}\n", at.get(c).map_or(-1, |&k| k as i64))).collect();
            let _ = std::fs::write(d.join("maps.txt"), t);
        }
        for (who, e) in l.iter().take(60) {
            s += &format!("    render: memory: mapped for {}: {} now ({:.1} MiB), {} in all ({:.1} MiB), one at {:#x}\n", named(who), e[2], e[3] as f64 / 1048576.0, e[0], e[1] as f64 / 1048576.0, e[4]);
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A block given back goes to the next who asks for one as large, if it is the same allocator; two are kept.
    #[test]
    fn blocks_given_back_are_used_again() {
        let (a, b, n) = (0x8_4158_f790, 0x8_4157_0ce0, 120u64 << 20);
        let mut s = Spare(Vec::new());
        assert_eq!(s.take(a, n), None);
        assert!(s.keep(a, 0x100, n) && s.keep(b, 0x200, n) && !s.keep(a, 0x300, n), "the third goes back to the engine");
        assert_eq!((s.take(a, n + 0x1_0000), s.take(a, n), s.take(a, n)), (None, Some(0x100), None));
        assert!(s.keep(a, 0x300, n));
        assert_eq!((s.take(b, n), s.take(b, n), s.take(a, n)), (Some(0x200), None, Some(0x300)));
    }
}
