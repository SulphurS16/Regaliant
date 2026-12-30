//! Device memory in blocks, handed out in pieces: best fit in an ordered list of holes.
//!
//! Images come and go all the time, in sizes from kilobytes to many megabytes. In blocks of 128 MiB for all of them a run through the game's places ended with 3.8 GiB of images in 5.5 GiB of
//! blocks, the holes the large ones leave filled by small ones that stay. With blocks of half that size, each for images of about one size, and the fullest block first, the same images in the
//! same order end in 4.0 GiB (2026-12-25, local-data/scripts/newr/memsim.py on what `GPU_MEMORY_LOG` notes).

use super::err;
use crate::gpu_log;
use ash::vk;
use parking_lot::Mutex;
use std::time::{Duration, Instant};

/// How large a block is, and from how many bytes on a piece has one of its own: data, in the card's memory and in the PC's; images that are only read, which come and go with the player's way; those the
/// device writes.
///
/// (On 2026-12-26 blocks of 64 MiB for images, those of a quarter of it and more by themselves, held 5,440 MiB for 3,230 in the first area, and a gigabyte too much as on a small card. Large ones lie alone now
/// and go when they are given up, small ones leave small holes. After two other ports of the owner's, which do it so on small cards, and found by trying it on what a run asked
/// for: local-data/scripts/newr/memsim.py on `GPU_MEMORY_LOG`.)
fn shares(linear: bool, card: bool, written: bool) -> (u64, u64) {
    if ALONE.load(std::sync::atomic::Ordering::Relaxed) && card {
        return (32 << 20, 0);
    }
    match (linear, card, written) {
        (true, true, _) => (32 << 20, 8 << 20),
        // (What the processor fills for the card to copy: whole blocks for the largest only. Those of 16 MiB and more had one each until 2026-12-28, asked of the driver in the middle of play.)
        (true, false, _) => (32 << 20, 32 << 20),
        (false, _, false) => (8 << 20, 1 << 20),
        (false, _, true) => (16 << 20, 2 << 20),
    }
}
/// Test runs (`GPU_ALONE=1`): each image and each of the card's buffers has memory of its own, and that goes back to the system the moment it is let go of for good. So whatever still reads there stops the
/// card at once, where else it would find what lay there before (`graves` sees late writes, `resources::names` what the table still names).
pub(crate) static ALONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What shares a block: data; images of about one size, and those the device writes apart from those it only reads.
fn class(size: u64, linear: bool, written: bool) -> u8 {
    let size = match size {
        _ if linear => return 0,
        0..0x4_0000 => 1,
        0x4_0000..0x20_0000 => 2,
        _ => 3,
    };
    size + if written { 3 } else { 0 }
}
/// How much it matters that it lies in the card's own memory, where that has not enough room for all: the system moves what matters least out first, and the card reads it over the bus. What is
/// drawn into comes first, then data, then textures.
fn priority(class: u8) -> f32 {
    match class {
        0 => 0.75,
        1..=3 => 0.4,
        _ => 1.0,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Fastest for the device.
    Device,
    /// Written by the processor in order, read by the device: in video memory where that can be written directly.
    Upload,
    /// The same, for the device to copy from: never in video memory's directly written part, which is small on many PCs.
    Staging,
    /// Written by the device, read by the processor.
    Readback,
}

#[derive(Clone, Copy, Debug)]
pub struct Memory {
    pub(crate) raw: vk::DeviceMemory,
    pub(crate) offset: u64,
    pub(crate) size: u64,
    pub(crate) ptr: *mut u8,
    pub(super) block: u32,
}

impl Memory {
    /// Which block it is in, where it shares one.
    pub(crate) fn block(&self) -> Option<u32> {
        (self.block < u32::MAX - 1).then_some(self.block)
    }
    pub(crate) const NONE: Memory = Memory { raw: vk::DeviceMemory::null(), offset: 0, size: 0, ptr: std::ptr::null_mut(), block: u32::MAX };
    /// An allocation of its own, outside the blocks.
    pub(crate) fn own(raw: vk::DeviceMemory, size: u64, ptr: *mut u8) -> Memory {
        Memory { raw, offset: 0, size, ptr, block: u32::MAX - 1 }
    }
}

unsafe impl Send for Memory {}
unsafe impl Sync for Memory {}

/// A piece of memory the processor can write.
#[derive(Clone, Copy, Debug)]
pub struct MappedRange {
    pub ptr: *mut u8,
    pub size: u64,
}

struct Block {
    raw: vk::DeviceMemory,
    size: u64,
    ptr: *mut u8,
    ty: u32,
    /// Images laid out for speed and plain data never share a block.
    linear: bool,
    /// (offset, size), by offset.
    holes: Vec<(u64, u64)>,
    whole: bool,
    /// What it is for (`class`), and its bytes not in use.
    class: u8,
    left: u64,
    /// What lies in it is to go elsewhere (`Allocator::closing`): nothing new comes.
    closing: bool,
    /// Nothing has lain in it since then.
    empty: Option<Instant>,
}

/// How long a block with nothing in it rests before the system gets it back (the PC's memory, the card's, what is written directly into the card's): a call into the driver for one
/// takes milliseconds, and it is often wanted again soon. (After another port of the owner's. Until 2026-12-24 it went back at once, with everybody who needed memory waiting.)
const REST: [Duration; 3] = [Duration::from_secs(5), Duration::from_secs(5), Duration::from_secs(3)];

pub(crate) struct Allocator {
    props: vk::PhysicalDeviceMemoryProperties,
    blocks: Mutex<Vec<Option<Block>>>,
    direct: u64,
    /// How many blocks with nothing in them stay, of what the processor fills for the card to copy from (`stock`).
    kept: std::sync::atomic::AtomicUsize,
    /// So many bytes of images that had a block each rest for as long as nobody needs them (`stock`).
    images: std::sync::atomic::AtomicU64,
    /// Buffers may be asked for their addresses; the system is told what matters most (`priority`).
    addresses: bool,
    ranked: bool,
    used: std::sync::atomic::AtomicU64,
    direct_used: std::sync::atomic::AtomicU64,
    /// `GPU_MEMORY_LOG=<file>`: every piece taken and given back, a line each, to try other ways of placing them on; and every call into the driver for a block (`+`) or to give one back (`-`): when it was
    /// over, how many microseconds it took, the bytes, the kind of memory, who asked.
    log: Option<Mutex<(Instant, std::io::BufWriter<std::fs::File>)>>,
}

unsafe impl Send for Allocator {}
unsafe impl Sync for Allocator {}

impl Allocator {
    pub fn new(props: vk::PhysicalDeviceMemoryProperties, addresses: bool, ranked: bool, direct: u64) -> Allocator {
        let log = std::env::var_os("GPU_MEMORY_LOG").and_then(|p| std::fs::File::create(p).ok()).map(|f| Mutex::new((Instant::now(), std::io::BufWriter::new(f))));
        Allocator { props, blocks: Mutex::new(Vec::new()), direct, kept: 1.into(), images: 0.into(), addresses, ranked, used: Default::default(), direct_used: Default::default(), log }
    }

    fn note(&self, what: char, m: &Memory, ty: u32, linear: bool, align: u64) {
        use std::io::Write;
        if let Some(l) = &self.log {
            let mut g = l.lock();
            let t = g.0.elapsed().as_millis();
            let _ = writeln!(g.1, "{what} {t} {} {} {} {ty} {} {align}", m.block, m.offset, m.size, linear as u8);
        }
    }

    pub fn called(&self, what: char, began: Instant, bytes: u64, ty: u32) {
        use std::io::Write;
        if let Some(l) = &self.log {
            let mut g = l.lock();
            let t = g.0.elapsed().as_millis();
            let _ = writeln!(g.1, "{what} {t} {} {bytes} {ty} {}", began.elapsed().as_micros(), std::thread::current().name().unwrap_or("?").replace(' ', "_"));
        }
    }

    pub fn used(&self) -> (u64, u64) {
        let reserved = self.blocks.lock().iter().flatten().map(|b| b.size).sum();
        (self.used.load(std::sync::atomic::Ordering::Relaxed), reserved)
    }

    /// The blocks by what they are: the card's own, the card's written directly, the PC's; for images or for data; their number, bytes, and the bytes in use.
    pub fn census(&self) -> Vec<(&'static str, &'static str, usize, u64, u64)> {
        use vk::MemoryPropertyFlags as F;
        let mut l: std::collections::BTreeMap<(&'static str, &'static str), (usize, u64, u64)> = Default::default();
        for b in self.blocks.lock().iter().flatten() {
            let f = self.props.memory_types[b.ty as usize].property_flags;
            let whose = match (f.contains(F::DEVICE_LOCAL), f.contains(F::HOST_VISIBLE)) {
                (true, false) => "the card's",
                (true, true) => "the card's, written directly",
                _ => "the PC's",
            };
            let e = l.entry((whose, if b.linear { "data" } else { "images" })).or_default();
            *e = (e.0 + 1, e.1 + b.size, e.2 + b.size - b.holes.iter().map(|h| h.1).sum::<u64>());
        }
        l.into_iter().map(|((a, b), (n, all, used))| (a, b, n, all, used)).collect()
    }

    /// Memory types fit for a kind, best first.
    fn types(&self, kind: Kind, bits: u32) -> Vec<u32> {
        use vk::MemoryPropertyFlags as F;
        let direct_left = self.direct.saturating_sub(self.direct_used.load(std::sync::atomic::Ordering::Relaxed)) > self.direct / 4;
        let mut l: Vec<(i32, u32)> = self
            .props
            .memory_types_as_slice()
            .iter()
            .enumerate()
            .filter(|(i, _)| bits & 1 << i != 0)
            .filter_map(|(i, t)| {
                let f = t.property_flags;
                let has = |x: F| f.contains(x);
                let s = match kind {
                    Kind::Device => has(F::DEVICE_LOCAL) as i32 * 4 - has(F::HOST_VISIBLE) as i32,
                    Kind::Upload if has(F::HOST_VISIBLE | F::HOST_COHERENT) => (has(F::DEVICE_LOCAL) && direct_left) as i32 * 4 - has(F::HOST_CACHED) as i32 - (has(F::DEVICE_LOCAL) && !direct_left) as i32 * 2,
                    Kind::Staging if has(F::HOST_VISIBLE | F::HOST_COHERENT) => 4 - has(F::DEVICE_LOCAL) as i32 * 4 - has(F::HOST_CACHED) as i32,
                    Kind::Readback if has(F::HOST_VISIBLE | F::HOST_COHERENT) => has(F::HOST_CACHED) as i32 * 4 - has(F::DEVICE_LOCAL) as i32,
                    _ => return None,
                };
                // (Memory for special uses comes after everything else.)
                let odd = (f & !(F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED)).is_empty();
                Some((if odd { s } else { s - 100 }, i as u32))
            })
            .collect();
        l.sort_by_key(|x| std::cmp::Reverse(x.0));
        l.into_iter().map(|x| x.1).collect()
    }

    /// Whether the system is told what matters most.
    pub fn ranked(&self) -> bool {
        self.ranked
    }

    /// The kind of memory among `bits` that is fastest for the device.
    pub fn device_type(&self, bits: u32) -> Option<u32> {
        self.types(Kind::Device, bits).first().copied()
    }

    /// The kind of memory among `bits` that both sides see at once, cached by the processor if there is a choice.
    pub fn shared_type(&self, bits: u32) -> Option<u32> {
        use vk::MemoryPropertyFlags as F;
        let l = self.props.memory_types_as_slice();
        (0..l.len() as u32).filter(|i| bits >> i & 1 != 0 && l[*i as usize].property_flags.contains(F::HOST_VISIBLE | F::HOST_COHERENT)).max_by_key(|&i| l[i as usize].property_flags.contains(F::HOST_CACHED))
    }

    /// `written`: an image the device draws into or writes.
    pub fn alloc(&self, dev: &ash::Device, req: vk::MemoryRequirements, kind: Kind, linear: bool, written: bool) -> Result<Memory, String> {
        let types = self.types(kind, req.memory_type_bits);
        for &ty in &types {
            if let Some(m) = self.alloc_from(dev, req, ty, linear, written)? {
                self.note('a', &m, ty, linear, req.alignment);
                self.used.fetch_add(m.size, std::sync::atomic::Ordering::Relaxed);
                return Ok(m);
            }
        }
        Err(format!("out of memory for {} bytes ({kind:?})", req.size))
    }

    fn alloc_from(&self, dev: &ash::Device, req: vk::MemoryRequirements, ty: u32, linear: bool, written: bool) -> Result<Option<Memory>, String> {
        let align = req.alignment.max(1);
        let size = req.size.next_multiple_of(align.min(4096));
        let mut blocks = self.blocks.lock();
        let card = self.props.memory_types[ty as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let ((block, alone), class) = (shares(linear, card, written), class(size, linear, written));
        let big = size >= alone;
        if big {
            // One of about that size that rests: the smallest.
            let fits = |x: &Block| x.whole && x.empty.is_some() && x.ty == ty && x.class == class && x.size >= size && x.size - size <= size / 4;
            let found = blocks.iter().enumerate().filter_map(|(i, x)| x.as_ref().filter(|x| fits(x)).map(|x| (x.size, i))).min();
            if let Some((_, i)) = found {
                let x = blocks[i].as_mut().unwrap();
                x.empty = None;
                x.holes = if x.size > size { vec![(size, x.size - size)] } else { vec![] };
                x.left = x.size - size;
                return Ok(Some(Memory { raw: x.raw, offset: 0, size, ptr: x.ptr, block: i as u32 }));
            }
        } else {
            // The smallest hole that fits; an image's in the block with the least room, so that the others run empty.
            let mut best: Option<((u64, u64), usize, usize, u64)> = None;
            for (b, x) in blocks.iter().enumerate() {
                let Some(x) = x else { continue };
                if x.ty != ty || x.whole || x.class != class || x.left < size || x.closing {
                    continue;
                }
                for (h, &(o, n)) in x.holes.iter().enumerate() {
                    let at = o.next_multiple_of(align);
                    let key = (if linear { 0 } else { x.left }, n);
                    if at + size <= o + n && best.is_none_or(|y| key < y.0) {
                        best = Some((key, b, h, at));
                    }
                }
            }
            if let Some((_, b, h, at)) = best {
                let x = blocks[b].as_mut().unwrap();
                x.empty = None;
                x.left -= size;
                let (o, n) = x.holes.remove(h);
                let mut i = h;
                if at > o {
                    x.holes.insert(i, (o, at - o));
                    i += 1;
                }
                if at + size < o + n {
                    x.holes.insert(i, (at + size, o + n - at - size));
                }
                return Ok(Some(Memory { raw: x.raw, offset: at, size, ptr: if x.ptr.is_null() { x.ptr } else { x.ptr.wrapping_add(at as usize) }, block: b as u32 }));
            }
        }
        // (From here on without the others waiting: the driver takes its time.)
        drop(blocks);
        let t = self.props.memory_types[ty as usize];
        let heap = self.props.memory_heaps[t.heap_index as usize].size;
        let bytes = if big { size } else { block.min(heap / 16).max(size) };
        let Some((raw, ptr)) = self.block(dev, ty, linear, class, bytes)? else { return Ok(None) };
        let holes = if bytes > size { vec![(size, bytes - size)] } else { vec![] };
        let i = self.put(Block { raw, size: bytes, ptr, ty, linear, holes, whole: big, class, left: bytes - size, closing: false, empty: None });
        Ok(Some(Memory { raw, offset: 0, size, ptr, block: i }))
    }

    /// Memory of the driver's, mapped for its whole life where it can be. None: refused.
    fn block(&self, dev: &ash::Device, ty: u32, linear: bool, class: u8, bytes: u64) -> Result<Option<(vk::DeviceMemory, *mut u8)>, String> {
        let t = self.props.memory_types[ty as usize];
        let mappable = t.property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        let direct = mappable && t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let t0 = std::time::Instant::now();
        // SAFETY: a plain allocation.
        unsafe {
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut info = vk::MemoryAllocateInfo::default().allocation_size(bytes).memory_type_index(ty);
            if linear && self.addresses {
                info = info.push_next(&mut flags);
            }
            let mut rank = vk::MemoryPriorityAllocateInfoEXT::default().priority(priority(class));
            if self.ranked && t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                info = info.push_next(&mut rank);
            }
            let mut r = dev.allocate_memory(&info, None);
            // (Refused: what rests there goes at once, then once more.)
            if r.is_err() && self.give_back(dev, t.heap_index) > 0 {
                r = dev.allocate_memory(&info, None);
            }
            let raw = match r {
                Ok(m) => m,
                Err(e) => {
                    // (Memory written directly is a small window every program shares: full is as good as not there, the next type does.)
                    gpu_log!(!direct as u8, "memory type {ty}: {} MiB refused ({e})", bytes >> 20);
                    return Ok(None);
                }
            };
            let ptr = if mappable { err("map", dev.map_memory(raw, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()))? as *mut u8 } else { std::ptr::null_mut() };
            self.called('+', t0, bytes, ty);
            if t0.elapsed().as_micros() > 2000 {
                gpu_log!(0, "a block of {} MiB (type {ty}) took {:.1} ms", bytes >> 20, t0.elapsed().as_secs_f64() * 1e3);
            }
            if direct {
                self.direct_used.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(Some((raw, ptr)))
        }
    }

    /// Its place among the blocks.
    fn put(&self, b: Block) -> u32 {
        let mut blocks = self.blocks.lock();
        let i = blocks.iter().position(|b| b.is_none()).unwrap_or_else(|| {
            blocks.push(None);
            blocks.len() - 1
        });
        blocks[i] = Some(b);
        i as u32
    }

    /// An empty block in advance of what the processor writes, for the card to read (where its memory can be written directly and is large) and to copy from: whoever needs more memory of the kind finds
    /// it there. A call into the driver for one takes 2 ms as a rule and 10 to 50 now and then, and at a change of the picture's size the frame waited for that. (After another port of the owner's,
    /// 2026-12-27. Called again and again by the cleaner's thread, which nobody waits for.) False: the driver has none.
    /// `tight`: none of the card's, which is nearly full.
    pub fn ahead(&self, dev: &ash::Device, tight: bool) -> bool {
        const DIRECT: u64 = 4 << 30;
        let written = self.types(Kind::Upload, u32::MAX).first().copied().filter(|&t| self.on_card(t) && self.direct >= DIRECT && !tight);
        [self.copied_from(), written].into_iter().flatten().all(|ty| self.empty(ty) > 0 || self.one_more(dev, ty))
    }

    /// **`n` empty blocks of what the processor fills for the card to copy from stay from now on**, made at once: before anything is drawn nobody waits for them. A part of a level that comes in takes
    /// several within moments, and gives them back as soon. With one of them kept 1-1 asked the driver 80 times in two and a half minutes for what it had let go of seconds before; one call in ten took 10
    /// to 44 ms, and whoever else needs the driver stands meanwhile, the frame first of all (2026-12-28, `GPU_MEMORY_LOG`, local-data/scripts/newr/memcalls.py. After another port of the owner's.)
    ///
    /// **And `images` bytes of what large images leave stay**, the oldest going first beyond that. Textures come in a few sizes, so the next one fits where one has gone: with 512 MiB, about what five seconds of
    /// rest left there at the most, a fifth of the calls remain (`restsim2.py` on the same run). One of those, for 5 MiB, had taken 49 ms.
    pub fn stock(&self, dev: &ash::Device, n: usize, images: u64) {
        self.kept.store(n, std::sync::atomic::Ordering::Relaxed);
        self.images.store(images, std::sync::atomic::Ordering::Relaxed);
        if let Some(ty) = self.copied_from() {
            while self.empty(ty) < n && self.one_more(dev, ty) {}
        }
    }

    fn on_card(&self, ty: u32) -> bool {
        self.props.memory_types[ty as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
    }

    /// The kind of the PC's memory for copying to the card. None: the card has none of its own.
    fn copied_from(&self) -> Option<u32> {
        self.types(Kind::Staging, u32::MAX).first().copied().filter(|&t| !self.on_card(t))
    }

    /// How many shared blocks of data of that kind have nothing in them.
    fn empty(&self, ty: u32) -> usize {
        self.blocks.lock().iter().flatten().filter(|b| b.ty == ty && b.linear && !b.whole && b.empty.is_some()).count()
    }

    fn one_more(&self, dev: &ash::Device, ty: u32) -> bool {
        let bytes = shares(true, self.on_card(ty), false).0;
        let Ok(Some((raw, ptr))) = self.block(dev, ty, true, 0, bytes) else { return false };
        self.put(Block { raw, size: bytes, ptr, ty, linear: true, holes: vec![(0, bytes)], whole: false, class: 0, left: bytes, closing: false, empty: Some(Instant::now()) });
        true
    }

    pub fn free(&self, dev: &ash::Device, m: Memory) {
        if m.block == u32::MAX {
            return;
        }
        if m.block == u32::MAX - 1 {
            let t0 = Instant::now();
            // SAFETY: its one buffer is gone.
            unsafe { dev.free_memory(m.raw, None) };
            self.called('-', t0, m.size, 99);
            return;
        }
        self.note('f', &m, 0, false, 0);
        self.used.fetch_sub(m.size, std::sync::atomic::Ordering::Relaxed);
        let mut blocks = self.blocks.lock();
        let b = blocks[m.block as usize].as_mut().unwrap();
        let i = b.holes.partition_point(|h| h.0 < m.offset);
        b.holes.insert(i, (m.offset, m.size));
        b.left += m.size;
        if i + 1 < b.holes.len() && b.holes[i].0 + b.holes[i].1 == b.holes[i + 1].0 {
            b.holes[i].1 += b.holes[i + 1].1;
            b.holes.remove(i + 1);
        }
        if i > 0 && b.holes[i - 1].0 + b.holes[i - 1].1 == b.holes[i].0 {
            b.holes[i - 1].1 += b.holes[i].1;
            b.holes.remove(i);
        }
        if b.holes == [(0, b.size)] {
            b.empty = Some(Instant::now());
            b.closing = false;
            if b.whole && ALONE.load(std::sync::atomic::Ordering::Relaxed) {
                let b = blocks[m.block as usize].take().unwrap();
                drop(blocks);
                self.drop_block(dev, b);
            }
        }
    }

    /// The kind of memory a piece of a block is of.
    pub fn type_of(&self, m: &Memory) -> Option<u32> {
        let b = m.block()?;
        self.blocks.lock().get(b as usize)?.as_ref().map(|b| b.ty)
    }

    /// The block of images the device only reads that has the least in it, where the others of its kind have room for that: from now on nothing new comes into it. Its number, and the bytes in
    /// it. (One at a time: it is over once the block is empty, or `keep`.)
    pub fn closing(&self) -> Option<(u32, u64)> {
        let mut blocks = self.blocks.lock();
        if blocks.iter().flatten().any(|b| b.closing) {
            return None;
        }
        let used = |b: &Block| b.size - b.left;
        let fit = |b: &Block| (1..=3).contains(&b.class) && !b.whole && b.empty.is_none();
        let room = |b: &Block| blocks.iter().flatten().filter(|x| fit(x) && x.class == b.class && x.ty == b.ty).map(|x| x.left).sum::<u64>() - b.left;
        // (Twice as much room as it takes: the holes are of all sizes. And not one that is nearly full.)
        let found = blocks.iter().enumerate().filter_map(|(i, b)| b.as_ref().filter(|b| fit(b) && used(b) < b.size / 4 * 3 && room(b) >= 2 * used(b)).map(|b| (used(b), i))).min();
        let (n, i) = found?;
        blocks[i].as_mut().unwrap().closing = true;
        Some((i as u32, n))
    }

    /// The block stays after all.
    pub fn keep(&self, block: u32) {
        if let Some(b) = self.blocks.lock().get_mut(block as usize).and_then(|b| b.as_mut()) {
            b.closing = false;
        }
    }

    /// Gives one block back that has rested long enough (called again and again by the cleaner's thread, which nobody waits for). One of each kind always stays, and more of what is copied from (`stock`).
    /// `tight`: with most of the card in use none of its own rests longer than that asks for. `full`: with nearly all of it none rests at all.
    pub fn tidy(&self, dev: &ash::Device, tight: bool, full: bool) {
        let copied_from = self.copied_from();
        let gone = {
            let mut blocks = self.blocks.lock();
            let long = |x: &Block| {
                let f = self.props.memory_types[x.ty as usize].property_flags;
                let card = f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
                let rest = if card && tight { Duration::ZERO } else { REST[if !card { 0 } else if f.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) { 2 } else { 1 }] };
                x.empty.is_some_and(|t| t.elapsed() >= rest)
            };
            let resting: u64 = blocks.iter().flatten().filter(|y| y.whole && !y.linear && y.empty.is_some()).map(|y| y.size).sum();
            let spare = |x: &Block| {
                if x.whole {
                    return !full && !x.linear && resting <= self.images.load(std::sync::atomic::Ordering::Relaxed);
                }
                let stay = if full && self.on_card(x.ty) { 0 } else if Some(x.ty) == copied_from && x.linear { self.kept.load(std::sync::atomic::Ordering::Relaxed) } else { 1 };
                blocks.iter().flatten().filter(|y| y.ty == x.ty && y.class == x.class && !y.whole && y.empty.is_some()).count() <= stay
            };
            // (What has rested longest.)
            let found = blocks.iter().enumerate().filter_map(|(i, b)| b.as_ref().filter(|x| long(x) && !spare(x)).map(|x| (x.empty, i))).min();
            found.and_then(|(_, i)| blocks[i].take())
        };
        if let Some(b) = gone {
            self.drop_block(dev, b);
        }
    }

    /// Bytes of the card's memory that rest: whoever needs some takes these first.
    pub fn resting(&self) -> u64 {
        self.blocks.lock().iter().flatten().filter(|b| b.empty.is_some() && self.on_card(b.ty)).map(|b| b.size).sum()
    }

    /// Whether something rests that `tidy` may give back soon.
    pub fn rests(&self) -> bool {
        self.blocks.lock().iter().flatten().filter(|b| b.empty.is_some()).count() > 0
    }

    /// Gives back every block that rests on a heap: there is no room for more. How many.
    fn give_back(&self, dev: &ash::Device, heap: u32) -> usize {
        let l: Vec<Block> = {
            let mut blocks = self.blocks.lock();
            let here = |x: &Block| x.empty.is_some() && self.props.memory_types[x.ty as usize].heap_index == heap;
            blocks.iter_mut().filter(|b| b.as_ref().is_some_and(here)).filter_map(|b| b.take()).collect()
        };
        let n = l.len();
        l.into_iter().for_each(|b| self.drop_block(dev, b));
        n
    }

    fn drop_block(&self, dev: &ash::Device, b: Block) {
        let t = self.props.memory_types[b.ty as usize].property_flags;
        if t.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE) {
            self.direct_used.fetch_sub(b.size, std::sync::atomic::Ordering::Relaxed);
        }
        let t0 = Instant::now();
        // SAFETY: nothing lies in it, and nobody finds it any more.
        unsafe { dev.free_memory(b.raw, None) };
        self.called('-', t0, b.size, b.ty);
    }
}
