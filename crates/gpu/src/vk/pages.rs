//! Images whose memory comes in pages of 64 KiB, level by level and slice by slice, as a console's textures get theirs: one image for life, nothing copied when a larger level comes, nothing left
//! behind when one goes, a slice nobody fills takes nothing, and no holes between images (Vulkan's sparse residency, an extra of some devices: `Gpu::image_in_pages` says so where it can't).
//!
//! The driver is told of new pages by a call of its own (`fill_image`): on a queue nobody else uses where the device has one, and waited for by the caller. What a page holds comes after, as for any
//! image. Pages an image no longer needs stay named by it until others take their place there: nobody reads them any more, as the caller promises when it drops `Pages`, and they go to another image
//! once the device is done with all that was recorded before (`Garbage::Pages`).
//!
//! **What lies behind a part of an image or a buffer changes only while the device stands still** (`Gpu::still`). Vulkan forbids work to come to such a part meanwhile, whatever it makes of what it finds,
//! and programs may look at any slice of an array at any time. Until 2026-12-30 pages came and went under the frame's work. An RTX 4090 doesn't mind (`examples/pagerace.rs`), others stop with a read
//! where nothing is: NVIDIA says so of an RTX A4000 in its forum, and an RTX 5060 Ti with 8 GB was lost at every arrival in 1-1, where such an array gets most of its pictures. So it costs a frame each
//! time, and only cards that can't do without have images in pages at all (`MOST`).

use super::{Buffer, Garbage, Gpu, Memory, err};
use crate::{Image, ImageDesc, ImageKind, gpu_log, usage};
use ash::vk;
use parking_lot::Mutex;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

const PAGE: u64 = 64 << 10;
/// Pages of a block of the device's memory: 8 MiB, as the other images' blocks are (`memory::shares`). With 64 MiB a few slices of a place left long ago held a block each: 589 MiB in 832 in the
/// Nexus after nine other places (run 20261226-172856).
const BLOCK: u32 = 128;
/// How much the images in pages may come to in all, by their whole size: none, unless whoever makes the device says so before the first image. What comes after that gets ordinary memory for all of it.
/// (400 MiB on every card until 2026-12-30: a card reads so much of small pages as fast as any other memory, and 1 GiB 17 times slower. `examples/pagetime.rs`, an RTX 4090.)
pub static MOST: AtomicU64 = AtomicU64::new(0);
/// How long a block without a page in use rests before the system gets it back.
const REST: Duration = Duration::from_secs(10);

/// What an image in pages is made of.
pub(crate) struct Paged {
    /// The texels of a page.
    tile: [u32; 2],
    /// The first of the smallest levels, which lie together (the tail): where a slice's begins for the driver, its bytes, from one slice's to the next; one for all slices.
    tail: u32,
    tail_at: u64,
    tail_bytes: u64,
    tail_stride: u64,
    tail_once: bool,
    /// Whether each slice's is there.
    tails: Mutex<Vec<bool>>,
    /// The kind of memory it takes; what its texels are.
    ty: u32,
    aspect: vk::ImageAspectFlags,
    /// Counted among all of them (`MOST`).
    _whole: Counted,
}

/// So many bytes of the images in pages there are, as long as this is.
struct Counted(&'static Gpu, u64);
impl Drop for Counted {
    fn drop(&mut self) {
        self.0.paged.fetch_sub(self.1, Relaxed);
    }
}

/// Pages in a row: of block `block`, from `first` on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Run {
    block: u32,
    first: u32,
    count: u32,
}

/// The memory behind some levels and slices of an image. Dropped: they aren't read any more by work recorded from now on.
pub struct Pages {
    gpu: &'static Gpu,
    runs: Vec<Run>,
}
impl Pages {
    pub fn bytes(&self) -> u64 {
        self.runs.iter().map(|r| r.count as u64 * PAGE).sum()
    }
}
impl Drop for Pages {
    fn drop(&mut self) {
        if !self.runs.is_empty() {
            self.gpu.retire(Garbage::Pages(std::mem::take(&mut self.runs)));
        }
    }
}

/// What of a buffer made by `buffer_in_pages` has memory of its own: so many bytes from its beginning.
pub struct Grown {
    pub has: u64,
    ty: u32,
    _own: Vec<Pages>,
    _spare: Pages,
}

/// The memory all the rest of such a buffer lies over, again and again.
pub const SPARE: u64 = 4 << 20;

struct Block {
    raw: vk::DeviceMemory,
    ty: u32,
    pages: u32,
    /// (first, count), by the first.
    free: Vec<(u32, u32)>,
    left: u32,
    empty: Option<Instant>,
}

/// The blocks all pages come from.
#[derive(Default)]
pub(crate) struct Pool {
    blocks: Mutex<Vec<Option<Block>>>,
}

unsafe impl Send for Pool {}
unsafe impl Sync for Pool {}

impl Pool {
    /// Takes up to `n` free pages from blocks of kind `ty`, the fullest block first (so that the emptier ones run empty), of each its longest rows first.
    fn take(&self, ty: u32, n: u32) -> Vec<Run> {
        let mut g = self.blocks.lock();
        let mut order: Vec<(u32, usize)> = g.iter().enumerate().filter_map(|(i, b)| b.as_ref().filter(|b| b.ty == ty && b.left > 0).map(|b| (b.left, i))).collect();
        order.sort_unstable();
        let (mut out, mut want) = (Vec::new(), n);
        for (_, i) in order {
            let b = g[i].as_mut().unwrap();
            while want > 0 && b.left > 0 {
                let k = (0..b.free.len()).max_by_key(|&k| b.free[k].1.min(want)).unwrap();
                let (first, have) = b.free[k];
                let count = have.min(want);
                if count == have {
                    b.free.remove(k);
                } else {
                    b.free[k] = (first + count, have - count);
                }
                (b.left, b.empty, want) = (b.left - count, None, want - count);
                out.push(Run { block: i as u32, first, count });
            }
            if want == 0 {
                break;
            }
        }
        out
    }

    fn add(&self, raw: vk::DeviceMemory, ty: u32, pages: u32) {
        let b = Block { raw, ty, pages, free: vec![(0, pages)], left: pages, empty: Some(Instant::now()) };
        let mut g = self.blocks.lock();
        match g.iter().position(|b| b.is_none()) {
            Some(i) => g[i] = Some(b),
            None => g.push(Some(b)),
        }
    }

    /// Pages nobody uses any more.
    pub fn give(&self, runs: &[Run]) {
        let mut g = self.blocks.lock();
        for r in runs {
            let b = g[r.block as usize].as_mut().unwrap();
            let i = b.free.partition_point(|f| f.0 < r.first);
            b.free.insert(i, (r.first, r.count));
            if i + 1 < b.free.len() && b.free[i].0 + b.free[i].1 == b.free[i + 1].0 {
                b.free[i].1 += b.free.remove(i + 1).1;
            }
            if i > 0 && b.free[i - 1].0 + b.free[i - 1].1 == b.free[i].0 {
                b.free[i - 1].1 += b.free.remove(i).1;
            }
            b.left += r.count;
            if b.left == b.pages {
                b.empty = Some(Instant::now());
            }
        }
    }

    /// Where such a run lies, and the kind of memory it is of.
    pub fn memory_of(&self, r: &Run) -> (Memory, u32) {
        let g = self.blocks.lock();
        let b = g[r.block as usize].as_ref().unwrap();
        (Memory { raw: b.raw, offset: r.first as u64 * PAGE, size: r.count as u64 * PAGE, ..Memory::NONE }, b.ty)
    }

    fn raw(&self, block: u32) -> vk::DeviceMemory {
        self.blocks.lock()[block as usize].as_ref().unwrap().raw
    }

    /// A block that rested long enough, or any that rests where the device's memory is `tight` (one a call). One always stays where others of its kind are in use (`wants`).
    pub fn rested(&self, tight: bool) -> Option<vk::DeviceMemory> {
        let mut g = self.blocks.lock();
        let last = |b: &Block| g.iter().flatten().filter(|x| x.ty == b.ty && x.empty.is_some()).count() == 1 && g.iter().flatten().any(|x| x.ty == b.ty && x.empty.is_none());
        let i = g.iter().position(|b| b.as_ref().is_some_and(|b| b.empty.is_some_and(|t| tight || t.elapsed() >= REST) && !last(b)))?;
        g[i].take().map(|b| b.raw)
    }

    /// The kind of memory whose blocks all have pages in use: one more is to be made ahead, or whoever brings a slice next, often a thread that draws, waits for the driver (3 to 5 ms with
    /// other games on the card).
    pub fn wants(&self) -> Option<u32> {
        let g = self.blocks.lock();
        g.iter().flatten().map(|b| b.ty).find(|&t| !g.iter().flatten().any(|b| b.ty == t && b.empty.is_some()))
    }

    /// Whether a block rests that `rested` may give back.
    pub fn rests(&self) -> bool {
        self.blocks.lock().iter().flatten().filter(|b| b.empty.is_some()).count() > 1
    }

    /// Blocks, their bytes, those in use.
    pub fn told(&self) -> (usize, u64, u64) {
        let g = self.blocks.lock();
        let l = || g.iter().flatten();
        (l().count(), l().map(|b| b.pages as u64 * PAGE).sum(), l().map(|b| (b.pages - b.left) as u64 * PAGE).sum())
    }
}

/// `count` pages of a level of `cols` by any number of rows, from the one numbered `from` on (row by row), as rectangles (x, y, width, height).
fn rectangles(cols: u32, mut from: u32, mut count: u32) -> Vec<[u32; 4]> {
    let mut l = Vec::new();
    while count > 0 {
        let (x, y) = (from % cols, from / cols);
        let r = if x == 0 && count >= cols { [0, y, cols, count / cols] } else { [x, y, count.min(cols - x), 1] };
        l.push(r);
        (from, count) = (from + r[2] * r[3], count - r[2] * r[3]);
    }
    l
}

impl Gpu {
    /// Whether images can have their memory in pages at all, and may (`MOST`).
    pub fn has_pages(&self) -> bool {
        self.pages_on && MOST.load(Relaxed) > 0
    }

    /// An image like `image` makes, without memory: `fill_image` brings it, for the levels and slices named. What has none reads as zeros. Err: not for such an image, or not on this device.
    pub fn image_in_pages(&'static self, d: &ImageDesc) -> Result<Image, String> {
        crate::entered("an image in pages");
        // (Depths as well, but without a stencil plane, which would have pages of its own.)
        let depth = d.usage & usage::DEPTH != 0;
        if !self.has_pages() || d.kind != ImageKind::D2 || d.samples > 1 || d.usage & usage::COLOR != 0 || depth && !matches!(d.format.depth().0, 40 | 55) {
            return Err("no memory in pages for such an image".into());
        }
        let mut i = self.made_image(d, true)?;
        // SAFETY: the image just made; as many answers as it says there are.
        let (req, parts) = unsafe { (self.dev.get_image_memory_requirements(i.raw), self.dev.get_image_sparse_memory_requirements(i.raw)) };
        let aspect = if depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
        let part = parts.iter().find(|p| p.format_properties.aspect_mask.contains(aspect));
        let refused = |why: &str| Err(format!("no memory in pages for {d:?}: {why}"));
        let Some(p) = part else { return refused("the device says nothing of its pages") };
        let g = p.format_properties.image_granularity;
        if req.alignment != PAGE || g.width == 0 || g.height == 0 || g.depth > 1 {
            return refused(&format!("pages of {} bytes, {}x{}x{} texels", req.alignment, g.width, g.height, g.depth));
        }
        let Some(ty) = self.memory.device_type(req.memory_type_bits) else { return refused("no kind of memory fits") };
        let whole = Counted(self, req.size);
        let all = self.paged.fetch_add(req.size, Relaxed) + req.size;
        if all > MOST.load(Relaxed) {
            return refused(&format!("{} MiB in pages would be more than the card reads fast", all >> 20));
        }
        let once = p.format_properties.flags.contains(vk::SparseImageFormatFlags::SINGLE_MIPTAIL);
        i.paged = Some(Box::new(Paged {
            tile: [g.width, g.height],
            tail: p.image_mip_tail_first_lod.min(d.mips.max(1)),
            tail_at: p.image_mip_tail_offset,
            tail_bytes: p.image_mip_tail_size,
            tail_stride: p.image_mip_tail_stride,
            tail_once: once,
            tails: Mutex::new(vec![false; if once { 1 } else { d.layers.max(1) as usize }]),
            ty,
            aspect,
            _whole: whole,
        }));
        Ok(i)
    }

    /// Nothing is behind these slices of an image in pages from now on, before their `Pages` are dropped: whatever still comes there reads zeros and writes nowhere, never what the pages hold by then.
    /// Err: they keep them (an image whose slices have their smallest levels in one place all together can't give a slice's back).
    pub fn empty_image(&'static self, i: &Image, slices: Range<u32>) -> Result<(), String> {
        let p = i.paged.as_ref().ok_or("an image whose memory doesn't come in pages")?;
        let (mips, slices) = (i.desc.mips.max(1), slices.start..slices.end.min(i.desc.layers.max(1)));
        let ends = mips > p.tail && p.tail_bytes > 0;
        if ends && p.tail_once {
            return Err("one tail for all slices".into());
        }
        let mut tails = p.tails.lock();
        let binds: Vec<vk::SparseImageMemoryBind> = slices
            .clone()
            .flat_map(|s| (0..mips.min(p.tail)).map(move |m| (m, s)))
            .map(|(m, s)| {
                vk::SparseImageMemoryBind::default()
                    .subresource(vk::ImageSubresource { aspect_mask: p.aspect, mip_level: m, array_layer: s })
                    .extent(vk::Extent3D { width: (i.desc.width >> m).max(1), height: (i.desc.height >> m).max(1), depth: 1 })
            })
            .collect();
        let opaque: Vec<vk::SparseMemoryBind> =
            slices.clone().filter(|_| ends).map(|s| vk::SparseMemoryBind::default().resource_offset(p.tail_at + s as u64 * p.tail_stride).size(p.tail_bytes)).collect();
        self.lay_image(i, &binds, &opaque)?;
        if ends {
            slices.for_each(|s| tails[s as usize] = false);
        }
        Ok(())
    }

    /// `n` pages of kind `ty`.
    fn pages(&'static self, ty: u32, n: u32) -> Result<Pages, String> {
        let mut p = Pages { gpu: self, runs: Vec::new() };
        let mut left = n;
        while left > 0 {
            p.runs.extend(self.pool.take(ty, left));
            left = n - p.runs.iter().map(|r| r.count).sum::<u32>();
            if left == 0 {
                break;
            }
            self.block_of_pages(ty)?;
        }
        Ok(p)
    }

    /// One more block for pages of kind `ty`.
    pub(crate) fn block_of_pages(&self, ty: u32) -> Result<(), String> {
        let mut rank = vk::MemoryPriorityAllocateInfoEXT::default().priority(0.4);
        // (For buffers as well, which programs read by address.)
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut info = vk::MemoryAllocateInfo::default().allocation_size(BLOCK as u64 * PAGE).memory_type_index(ty).push_next(&mut flags);
        if self.memory.ranked() {
            info = info.push_next(&mut rank);
        }
        // SAFETY: a plain allocation.
        let t = std::time::Instant::now();
        let raw = err("memory for pages", unsafe { self.dev.allocate_memory(&info, None) })?;
        self.memory.called('+', t, BLOCK as u64 * PAGE, ty);
        self.pool.add(raw, ty, BLOCK);
        Ok(())
    }

    /// A buffer for what may take `size` bytes and hardly ever does, filled from its beginning: the first `first` have memory of their own, more once `more` is called, and all behind them lies over the same
    /// `SPARE` bytes. So what suddenly needs more than it has finds that much room at once. Err: not on this device.
    pub fn buffer_in_pages(&'static self, size: u64, first: u64) -> Result<(Buffer, Grown), String> {
        use vk::BufferUsageFlags as U;
        if !self.aliased || size % PAGE != 0 {
            return Err("no such buffers on this device, or not of that size".into());
        }
        let usage = U::TRANSFER_DST | U::TRANSFER_SRC | U::SHADER_DEVICE_ADDRESS | U::STORAGE_BUFFER | U::INDEX_BUFFER | U::UNIFORM_BUFFER | U::INDIRECT_BUFFER;
        let sparse = vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY | vk::BufferCreateFlags::SPARSE_ALIASED;
        // SAFETY: plain object creation; the buffer just made.
        let (raw, req) = unsafe {
            let raw = err("a buffer in pages", self.dev.create_buffer(&self.buffer_info().size(size).usage(usage).flags(sparse), None))?;
            (raw, self.dev.get_buffer_memory_requirements(raw))
        };
        let b = self.made(raw, Memory::NONE, size, "in pages");
        let ty = self.memory.device_type(req.memory_type_bits).filter(|_| req.alignment == PAGE).ok_or_else(|| format!("pages of {} bytes", req.alignment))?;
        let mut g = Grown { has: 0, ty, _own: Vec::new(), _spare: self.pages(ty, (SPARE / PAGE) as u32)? };
        let mut binds = Vec::new();
        while binds.iter().map(|b: &vk::SparseMemoryBind| b.size).sum::<u64>() < size {
            let at = binds.iter().map(|b: &vk::SparseMemoryBind| b.size).sum();
            binds.extend(self.behind(&g._spare, at, size));
        }
        self.lay(&b, &binds)?;
        self.more(&b, &mut g, first)?;
        Ok((b, g))
    }

    /// The first `upto` bytes of it have memory of their own from now on (what lay there is lost).
    pub fn more(&'static self, b: &Buffer, g: &mut Grown, upto: u64) -> Result<(), String> {
        let upto = upto.next_multiple_of(PAGE).min(b.size);
        if upto <= g.has {
            return Ok(());
        }
        let p = self.pages(g.ty, ((upto - g.has) / PAGE) as u32)?;
        self.lay(b, &self.behind(&p, g.has, b.size))?;
        g._own.push(p);
        g.has = upto;
        Ok(())
    }

    /// These pages one after another behind a buffer of `size` bytes, from `at` on.
    fn behind(&self, p: &Pages, mut at: u64, size: u64) -> Vec<vk::SparseMemoryBind> {
        let mut l = Vec::new();
        for r in &p.runs {
            let n = (r.count as u64 * PAGE).min(size - at);
            if n > 0 {
                l.push(vk::SparseMemoryBind::default().resource_offset(at).size(n).memory(self.pool.raw(r.block)).memory_offset(r.first as u64 * PAGE));
                at += n;
            }
        }
        l
    }

    fn lay(&self, b: &Buffer, binds: &[vk::SparseMemoryBind]) -> Result<(), String> {
        crate::entered("pages behind a buffer");
        let buffers = [vk::SparseBufferMemoryBindInfo::default().buffer(b.raw).binds(binds)];
        // SAFETY: a buffer made for it, whole pages inside it, memory of ours; the call waited for.
        unsafe {
            let fence = err("fence", self.dev.create_fence(&Default::default(), None))?;
            let r = self.still(|q| self.dev.queue_bind_sparse(q, &[vk::BindSparseInfo::default().buffer_binds(&buffers)], fence).and_then(|_| self.dev.wait_for_fences(&[fence], true, 10_000_000_000)));
            self.dev.destroy_fence(fence, None);
            if r == Err(vk::Result::ERROR_DEVICE_LOST) {
                self.lost();
            }
            err("pages put behind a buffer", r)
        }
    }

    /// Memory of its own behind the levels and slices named of an image made by `image_in_pages`, whatever lay there before; the device sees it when this returns. (The smallest levels lie together
    /// and come with the first of them.)
    pub fn fill_image(&'static self, i: &Image, levels: Range<u32>, slices: Range<u32>) -> Result<Pages, String> {
        crate::entered("pages behind an image");
        let p = i.paged.as_ref().ok_or("an image whose memory doesn't come in pages")?;
        let (levels, slices) = (levels.start..levels.end.min(i.desc.mips.max(1)), slices.start..slices.end.min(i.desc.layers.max(1)));
        let size = |m: u32| [(i.desc.width >> m).max(1), (i.desc.height >> m).max(1)];
        let grid = |m: u32| [size(m)[0].div_ceil(p.tile[0]), size(m)[1].div_ceil(p.tile[1])];
        // (Which tails are wanted and not there.)
        let mut tails = p.tails.lock();
        let ends: Vec<u32> = if levels.end <= p.tail || p.tail_bytes == 0 {
            vec![]
        } else if p.tail_once {
            (0..1).filter(|_| !tails[0]).collect()
        } else {
            slices.clone().filter(|&s| !tails[s as usize]).collect()
        };
        let whole: Vec<(u32, u32)> = slices.clone().flat_map(|s| (levels.start..levels.end.min(p.tail)).map(move |m| (m, s))).collect();
        let tail_pages = p.tail_bytes.div_ceil(PAGE) as u32;
        let n = whole.iter().map(|&(m, _)| grid(m)[0] * grid(m)[1]).sum::<u32>() + ends.len() as u32 * tail_pages;
        if n == 0 {
            return Ok(Pages { gpu: self, runs: Vec::new() });
        }
        let pages = self.pages(p.ty, n)?;
        // One page after another is handed out.
        let (mut run, mut at) = (0usize, 0u32);
        let mut next = |most: u32| {
            let r = pages.runs[run];
            let count = most.min(r.count - at);
            let from = (self.pool.raw(r.block), (r.first + at) as u64 * PAGE, count);
            at += count;
            if at == r.count {
                (run, at) = (run + 1, 0);
            }
            from
        };
        let mut binds: Vec<vk::SparseImageMemoryBind> = Vec::new();
        for (m, s) in whole {
            let ([w, h], [cols, rows]) = (size(m), grid(m));
            let mut done = 0;
            while done < cols * rows {
                let (memory, mut offset, count) = next(cols * rows - done);
                for [x, y, cw, ch] in rectangles(cols, done, count) {
                    let (x0, y0) = (x * p.tile[0], y * p.tile[1]);
                    binds.push(
                        vk::SparseImageMemoryBind::default()
                            .subresource(vk::ImageSubresource { aspect_mask: p.aspect, mip_level: m, array_layer: s })
                            .offset(vk::Offset3D { x: x0 as i32, y: y0 as i32, z: 0 })
                            .extent(vk::Extent3D { width: (cw * p.tile[0]).min(w - x0), height: (ch * p.tile[1]).min(h - y0), depth: 1 })
                            .memory(memory)
                            .memory_offset(offset),
                    );
                    offset += (cw * ch) as u64 * PAGE;
                }
                done += count;
            }
        }
        let mut opaque: Vec<vk::SparseMemoryBind> = Vec::new();
        for &s in &ends {
            let mut done = 0;
            while done < tail_pages {
                let (memory, offset, count) = next(tail_pages - done);
                let from = p.tail_at + s as u64 * p.tail_stride + done as u64 * PAGE;
                opaque.push(vk::SparseMemoryBind::default().resource_offset(from).size((count as u64 * PAGE).min(p.tail_bytes - done as u64 * PAGE)).memory(memory).memory_offset(offset));
                done += count;
            }
        }
        let t = Instant::now();
        self.lay_image(i, &binds, &opaque)?;
        if t.elapsed() > Duration::from_millis(8) {
            gpu_log!(0, "{} pages put behind an image took {:.1} ms", n, t.elapsed().as_secs_f64() * 1e3);
        }
        ends.iter().for_each(|&s| tails[s as usize] = true);
        Ok(pages)
    }

    /// Tells the driver what lies behind an image in pages, and waits until that is so.
    fn lay_image(&'static self, i: &Image, binds: &[vk::SparseImageMemoryBind], opaque: &[vk::SparseMemoryBind]) -> Result<(), String> {
        let images = [vk::SparseImageMemoryBindInfo::default().image(i.raw).binds(binds)];
        let ends_of = [vk::SparseImageOpaqueMemoryBindInfo::default().image(i.raw).binds(opaque)];
        let mut info = vk::BindSparseInfo::default();
        if !binds.is_empty() {
            info = info.image_binds(&images);
        }
        if !opaque.is_empty() {
            info = info.image_opaque_binds(&ends_of);
        }
        // SAFETY: an image made for it, whole pages inside it, memory of ours that nothing uses, or none; the call waited for.
        unsafe {
            let fence = err("fence", self.dev.create_fence(&Default::default(), None))?;
            let r = self.still(|q| self.dev.queue_bind_sparse(q, &[info], fence).and_then(|_| self.dev.wait_for_fences(&[fence], true, 10_000_000_000)));
            self.dev.destroy_fence(fence, None);
            if r == Err(vk::Result::ERROR_DEVICE_LOST) {
                self.lost();
            }
            err("pages put behind an image", r)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool(blocks: usize) -> Pool {
        let p = Pool::default();
        (0..blocks).for_each(|_| p.add(vk::DeviceMemory::null(), 0, BLOCK));
        p
    }

    #[test]
    fn pages_are_handed_out_once_and_come_back_whole() {
        let p = pool(2);
        let mut seen = std::collections::HashSet::new();
        let l: Vec<Vec<Run>> = [1u32, 3, 8, 87, 1, 38, 125].iter().map(|&n| p.take(0, n)).collect();
        for r in l.iter().flatten() {
            (r.first..r.first + r.count).for_each(|k| assert!(seen.insert((r.block, k)), "page {k} of block {} twice", r.block));
        }
        // (More was asked for than there is: the last one gets what is left.)
        assert_eq!((seen.len() as u32, p.told().2), (2 * BLOCK, 2 * BLOCK as u64 * PAGE));
        assert!(p.take(0, 1).is_empty() && p.take(1, 1).is_empty() && p.rested(true).is_none());
        l.iter().for_each(|r| p.give(r));
        let g = p.blocks.lock();
        assert!(g.iter().flatten().all(|b| b.free == [(0, BLOCK)] && b.left == BLOCK && b.empty.is_some()));
        drop(g);
        assert!(p.rested(false).is_none() && p.rested(true).is_some() && p.told().0 == 1);
        // (The last one goes too while no page of its kind is in use, and stays once there is: it is there for the next to come.)
        assert!(p.wants().is_none() && p.rested(true).is_some() && p.told().0 == 0);
        p.add(vk::DeviceMemory::null(), 0, BLOCK);
        let r = p.take(0, 5);
        assert_eq!(p.wants(), Some(0));
        p.add(vk::DeviceMemory::null(), 0, BLOCK);
        assert!(p.wants().is_none() && p.rested(true).is_none());
        p.give(&r);
        assert!(p.rested(true).is_some() && p.told().0 == 1);
    }

    #[test]
    fn the_fullest_block_is_filled_first() {
        let p = pool(2);
        let (a, b) = (p.take(0, 125), p.take(0, 125));
        assert_eq!((a[0].block, b.iter().map(|r| r.count).sum::<u32>()), (0, 125));
        // (Two pages go back to each: the next go into the one with less room, and one of them runs empty in the end.)
        p.give(&b);
        let c = p.take(0, 9);
        assert_eq!(c.iter().map(|r| (r.block, r.count)).collect::<Vec<_>>(), [(0, 3), (1, 6)]);
    }

    #[test]
    fn rows_of_pages_as_rectangles() {
        assert_eq!(rectangles(8, 0, 64), [[0, 0, 8, 8]]);
        assert_eq!(rectangles(8, 5, 20), [[5, 0, 3, 1], [0, 1, 8, 2], [0, 3, 1, 1]]);
        assert_eq!(rectangles(1, 2, 3), [[0, 2, 1, 3]]);
        for (cols, from, n) in [(3u32, 1u32, 11u32), (7, 13, 40), (16, 0, 5)] {
            let mut l: Vec<u32> = rectangles(cols, from, n).iter().flat_map(|r| (r[1]..r[1] + r[3]).flat_map(|y| (r[0]..r[0] + r[2]).map(move |x| y * cols + x))).collect();
            l.sort_unstable();
            assert_eq!(l, (from..from + n).collect::<Vec<_>>());
        }
    }
}
