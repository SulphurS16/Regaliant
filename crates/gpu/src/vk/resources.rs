//! Images, buffers, views, samplers, and the one table of descriptors every program indexes.

use super::memory::{Kind, Memory};
use super::{Garbage, Gpu, err};
use crate::{Compare, Filter, Format, FormatClass, ImageDesc, ImageKind, SamplerDesc, ViewDesc, ViewKind, Wrap, usage};
use ash::vk;
use parking_lot::Mutex;
use std::any::Any;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Vulkan's format of each DXGI number.
#[rustfmt::skip]
pub fn vk_format(f: Format) -> vk::Format {
    use vk::Format as V;
    match f.0 {
        1 | 2 => V::R32G32B32A32_SFLOAT, 3 => V::R32G32B32A32_UINT, 4 => V::R32G32B32A32_SINT,
        5 | 6 => V::R32G32B32_SFLOAT, 7 => V::R32G32B32_UINT, 8 => V::R32G32B32_SINT,
        9 | 10 => V::R16G16B16A16_SFLOAT, 11 => V::R16G16B16A16_UNORM, 12 => V::R16G16B16A16_UINT, 13 => V::R16G16B16A16_SNORM, 14 => V::R16G16B16A16_SINT,
        15 | 16 => V::R32G32_SFLOAT, 17 => V::R32G32_UINT, 18 => V::R32G32_SINT,
        19..=22 | 44..=47 => V::D32_SFLOAT_S8_UINT,
        23 | 24 => V::A2B10G10R10_UNORM_PACK32, 25 => V::A2B10G10R10_UINT_PACK32, 26 => V::B10G11R11_UFLOAT_PACK32,
        27 | 28 => V::R8G8B8A8_UNORM, 29 => V::R8G8B8A8_SRGB, 30 => V::R8G8B8A8_UINT, 31 => V::R8G8B8A8_SNORM, 32 => V::R8G8B8A8_SINT,
        33 | 34 => V::R16G16_SFLOAT, 35 => V::R16G16_UNORM, 36 => V::R16G16_UINT, 37 => V::R16G16_SNORM, 38 => V::R16G16_SINT,
        39 | 41 => V::R32_SFLOAT, 40 => V::D32_SFLOAT, 42 => V::R32_UINT, 43 => V::R32_SINT,
        48 | 49 => V::R8G8_UNORM, 50 => V::R8G8_UINT, 51 => V::R8G8_SNORM, 52 => V::R8G8_SINT,
        53 | 56 => V::R16_UNORM, 54 => V::R16_SFLOAT, 55 => V::D16_UNORM, 57 => V::R16_UINT, 58 => V::R16_SNORM, 59 => V::R16_SINT,
        60 | 61 | 65 => V::R8_UNORM, 62 => V::R8_UINT, 63 => V::R8_SNORM, 64 => V::R8_SINT,
        67 => V::E5B9G9R9_UFLOAT_PACK32,
        70 | 71 => V::BC1_RGBA_UNORM_BLOCK, 72 => V::BC1_RGBA_SRGB_BLOCK, 73 | 74 => V::BC2_UNORM_BLOCK, 75 => V::BC2_SRGB_BLOCK,
        76 | 77 => V::BC3_UNORM_BLOCK, 78 => V::BC3_SRGB_BLOCK, 79 | 80 => V::BC4_UNORM_BLOCK, 81 => V::BC4_SNORM_BLOCK,
        82 | 83 => V::BC5_UNORM_BLOCK, 84 => V::BC5_SNORM_BLOCK, 85 => V::R5G6B5_UNORM_PACK16, 86 => V::A1R5G5B5_UNORM_PACK16,
        87 | 88 | 90 | 92 => V::B8G8R8A8_UNORM, 91 | 93 => V::B8G8R8A8_SRGB,
        94 | 95 => V::BC6H_UFLOAT_BLOCK, 96 => V::BC6H_SFLOAT_BLOCK, 97 | 98 => V::BC7_UNORM_BLOCK, 99 => V::BC7_SRGB_BLOCK,
        _ => V::UNDEFINED,
    }
}

pub struct Image {
    gpu: &'static Gpu,
    pub(crate) raw: vk::Image,
    memory: Memory,
    pub desc: ImageDesc,
    /// The format it was made with.
    pub(crate) format: vk::Format,
    pub(crate) aspect: vk::ImageAspectFlags,
    /// Its memory comes in pages (`Gpu::image_in_pages`).
    pub(crate) paged: Option<Box<super::pages::Paged>>,
}

/// A view of an image.
pub struct View {
    gpu: &'static Gpu,
    pub(crate) raw: vk::ImageView,
    pub desc: ViewDesc,
}

/// Entries of the table of images in a row, one for each level of a texture. Each entry names an image to be read and one to
/// be written; programs find them by `first` + the level.
pub struct Slots {
    gpu: &'static Gpu,
    pub first: u32,
    pub count: u32,
}

pub struct Buffer {
    pub(super) gpu: &'static Gpu,
    pub(crate) raw: vk::Buffer,
    pub(super) memory: Memory,
    pub size: u64,
    /// Where it lies for programs, which read every buffer by address.
    pub address: u64,
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Drop for Image {
    fn drop(&mut self) {
        if super::graves::on() {
            self.gpu.graves.name(vk::Handle::as_raw(self.raw), format!("an image, {:?}", self.desc));
        }
        self.gpu.retire(Garbage::Image(self.raw, self.memory));
    }
}
impl Drop for View {
    fn drop(&mut self) {
        self.gpu.retire(Garbage::View(self.raw));
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        self.gpu.retire(Garbage::Buffer(self.raw, self.memory, self.address));
    }
}
impl Drop for Slots {
    fn drop(&mut self) {
        self.gpu.retire(Garbage::Slots(self.first, self.count));
    }
}

impl Image {
    /// An image owned by something else (a swapchain).
    pub(crate) fn borrowed(gpu: &'static Gpu, raw: vk::Image, desc: ImageDesc, format: vk::Format) -> Image {
        Image { gpu, raw, memory: Memory::NONE, desc, format, aspect: vk::ImageAspectFlags::COLOR, paged: None }
    }
    pub fn bytes(&self) -> u64 {
        self.memory.size
    }
    /// Which block of the card's memory it lies in with others (`Gpu::closing`).
    pub fn block(&self) -> Option<u32> {
        self.memory.block()
    }
    pub fn gpu(&self) -> &'static Gpu {
        self.gpu
    }
    /// For the vendors' libraries.
    pub fn raw(&self) -> (vk::Image, vk::Format) {
        (self.raw, self.format)
    }
}

impl View {
    /// For the vendors' libraries.
    pub fn raw(&self) -> vk::ImageView {
        self.raw
    }
}

impl Buffer {
    /// The processor's view of it; null for device memory.
    pub fn ptr(&self) -> *mut u8 {
        self.memory.ptr
    }
}

/// The table's bindings (what `shaders` expects): images that are read, images that are written (the same numbers), samplers,
/// one uniform buffer, then the images of both kinds seen as arrays.
const IMAGES: u32 = 0;
const STORAGE: u32 = 1;
const SAMPLERS: u32 = 2;
const GLOBALS: u32 = 3;
const IMAGES_ARRAYS: u32 = 4;
const STORAGE_ARRAYS: u32 = 5;
/// Storage buffers every program sees, set once before any work (`Gpu::set_shared`): bindings `SHARED` on.
const SHARED: u32 = 6;
pub const SHARED_BUFFERS: u32 = 3;
/// Bytes of the uniform buffer every program sees.
pub const GLOBALS_BYTES: u64 = 4096;
const MAX_SAMPLERS: u32 = 2048;

/// Entries of the table's upper end, for rows a program knows by their numbers (`Gpu::slots_high`).
pub const HIGH_ENTRIES: u32 = 4096;

/// Free runs of entries by size, those that were freed first in front, where all of them begin, and the end of those ever used.
struct Places {
    from: u32,
    next: u32,
    max: u32,
    free: HashMap<u32, VecDeque<u32>>,
}

impl Places {
    /// One never used yet, as long as three quarters of them last, then the one that is free the longest: a descriptor may name a texture for a while after the engine gave it up, and finds nothing at its
    /// number, not another texture that is being written there. (The one freed last until 2026-12-30.) The last quarter is for lengths nobody had so many of before, and after that a longer one is cut:
    /// after hours of play every number has been given out once, and no texture may go without one while there are free ones.
    fn take(&mut self, count: u32) -> Option<u32> {
        let new = |p: &mut Places, max: u32| {
            let fits = p.next + count <= max;
            p.next += if fits { count } else { 0 };
            fits.then(|| p.next - count)
        };
        if let Some(x) = new(self, self.from + (self.max - self.from) / 4 * 3) {
            return Some(x);
        }
        if let Some(x) = self.free.get_mut(&count).and_then(|l| l.pop_front()).or_else(|| new(self, self.max)) {
            return Some(x);
        }
        let longer = self.free.iter().filter(|x| *x.0 > count && !x.1.is_empty()).map(|x| *x.0).min()?;
        let x = self.free.get_mut(&longer)?.pop_front()?;
        self.free.entry(longer - count).or_default().push_back(x + count);
        Some(x)
    }
}

/// Views and their entries as they go into the table: (entry, view, binding).
fn told(l: &[(u32, &View, bool)]) -> Vec<(u32, vk::ImageView, u32)> {
    l.iter()
        .map(|x| {
            let array = matches!(x.1.desc.kind, ViewKind::D2Array | ViewKind::CubeArray);
            (x.0, x.1.raw, [[IMAGES, IMAGES_ARRAYS], [STORAGE, STORAGE_ARRAYS]][x.2 as usize][array as usize])
        })
        .collect()
}

/// Entries that get other views while programs may be reading them (`Gpu::replace`), or none any more (`Gpu::goes`).
#[derive(Default)]
struct Change {
    /// (Entry, view, binding.)
    puts: Vec<(u32, vk::ImageView, u32)>,
    /// What holds those views, and what they replace.
    _new: Option<Arc<dyn Any + Send + Sync>>,
    _old: Option<Arc<dyn Any + Send + Sync>>,
    /// Rows (first, count) that name nothing from then on, and are free after that; the images, views and pages that go with them.
    empty: Vec<(u32, u32)>,
    gone: Vec<Garbage>,
}

/// What `Gpu::replace` was asked for: in neither copy of the table yet; in the one now bound, not in the other.
#[derive(Default)]
struct Changes {
    waiting: Vec<Change>,
    half: Vec<Change>,
}

impl Changes {
    /// These entries get something else by other means: nothing asked for them before comes after it.
    fn over(&mut self, gone: impl Fn(u32, u32) -> bool) {
        for c in self.waiting.iter_mut().chain(&mut self.half) {
            c.puts.retain(|p| !gone(p.0, p.2));
        }
    }
}

/// The table is there twice, where the device takes that many entries. An entry the device may be reading must not be written. So what replaces something goes into the copy no work under way has
/// bound, the recordings from then on bind that one, and once the last with the other is over it gets the same: from then on nothing reads what was there before.
pub(crate) struct Table {
    pub layout: vk::DescriptorSetLayout,
    sets: Vec<vk::DescriptorSet>,
    /// Which one recordings bind now; the last submission of each.
    now: AtomicUsize,
    last: [AtomicU64; 2],
    images: Mutex<Places>,
    /// The entries from `size - HIGH_ENTRIES` on.
    high: Mutex<Places>,
    samplers: Mutex<(u32, HashMap<SamplerDesc, u32>)>,
    /// Entries of the table of images.
    pub size: u32,
    /// Held while the table's entries are written: a set is one object, written from several
    /// threads (textures made on the game's, entries emptied on the cleaner's).
    writes: Mutex<Changes>,
    /// What went where there is one copy only, by the submission it stays for (`Gpu::goes`).
    later: Mutex<VecDeque<(u64, Change)>>,
}

impl Table {
    /// `most`: how many images the device takes in one table; `all`: how many entries in all its tables.
    pub fn new(dev: &ash::Device, most: u32, all: u32, twice: bool) -> Result<Table, String> {
        let n = (most / 2).min(1 << 17);
        let mut kinds = vec![
            (vk::DescriptorType::SAMPLED_IMAGE, n),
            (vk::DescriptorType::STORAGE_IMAGE, n),
            (vk::DescriptorType::SAMPLER, MAX_SAMPLERS),
            (vk::DescriptorType::UNIFORM_BUFFER, 1),
            (vk::DescriptorType::SAMPLED_IMAGE, n),
            (vk::DescriptorType::STORAGE_IMAGE, n),
        ];
        let f = vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING;
        // (The shared buffers are set before any work, but may stay unset: partly bound.)
        let none = vk::DescriptorBindingFlags::empty();
        let mut flags = vec![f, f, f, none, f, f];
        for _ in 0..SHARED_BUFFERS {
            kinds.push((vk::DescriptorType::STORAGE_BUFFER, 1));
            flags.push(vk::DescriptorBindingFlags::PARTIALLY_BOUND);
        }
        let binds: Vec<_> = kinds.iter().enumerate().map(|(i, k)| vk::DescriptorSetLayoutBinding::default().binding(i as u32).descriptor_type(k.0).descriptor_count(k.1).stage_flags(vk::ShaderStageFlags::ALL)).collect();
        let mut bf = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        // SAFETY: plain object creation.
        unsafe {
            let layout = err("table layout", dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds).flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL).push_next(&mut bf), None))?;
            let sum: u64 = kinds.iter().map(|k| k.1 as u64).sum();
            let copies = if twice && 2 * sum <= all as u64 { 2 } else { 1 };
            let sizes: Vec<_> = kinds.iter().map(|k| vk::DescriptorPoolSize { ty: k.0, descriptor_count: copies * k.1 }).collect();
            let pool = err("table pool", dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(copies).pool_sizes(&sizes).flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND), None))?;
            let layouts = vec![layout; copies as usize];
            let sets = err("table", dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts)))?;
            Ok(Table { layout, sets, now: AtomicUsize::new(0), last: Default::default(), images: Mutex::new(Places { from: 0, next: 0, max: n - HIGH_ENTRIES.min(n / 2), free: HashMap::new() }), high: Mutex::new(Places { from: n - HIGH_ENTRIES.min(n / 2), next: n - HIGH_ENTRIES.min(n / 2), max: n, free: HashMap::new() }), samplers: Mutex::new((0, HashMap::new())), size: n, writes: Mutex::default(), later: Mutex::default() })
        }
    }

    pub fn free(&self, first: u32, count: u32) {
        self.of(first).lock().free.entry(count).or_default().push_back(first);
    }

    /// Whether anything is on its way out of the table (`Gpu::goes`).
    pub fn goes(&self) -> bool {
        let w = self.writes.lock();
        w.waiting.iter().chain(&w.half).any(|c| !c.empty.is_empty() || !c.gone.is_empty()) || !self.later.lock().is_empty()
    }

    fn of(&self, first: u32) -> &Mutex<Places> {
        if first >= self.size - HIGH_ENTRIES.min(self.size / 2) { &self.high } else { &self.images }
    }

    /// The copy recordings bind now, and its number (`used`).
    pub fn set(&self) -> (vk::DescriptorSet, usize) {
        let k = self.now.load(Ordering::Acquire);
        (self.sets[k], k)
    }

    /// Copy `k`.
    pub fn copy(&self, k: usize) -> vk::DescriptorSet {
        self.sets[k]
    }

    /// Submission `n` has copy `k` bound. (With the queues held.)
    pub fn used(&self, k: usize, n: u64) {
        self.last[k].fetch_max(n, Ordering::AcqRel);
    }
}

/// Which view each entry of the table names, in each of its copies, and which image each view is of (test runs, `GPU_NAMES=1`): what is destroyed while an entry still names it is said, whether a program
/// reads it or not. A late read of memory let go of shows nothing on one card and stops the next (`graves` sees late writes only).
pub(crate) mod names {
    use super::*;
    use std::collections::HashSet;
    use std::sync::atomic::AtomicBool;

    pub static ON: AtomicBool = AtomicBool::new(false);
    /// Entries stay as they are when their images go (`GPU_STALE=1`, with `GPU_ALONE=1`): a program that still reads one, through a number a descriptor kept, stops the card at once.
    pub static STALE: AtomicBool = AtomicBool::new(false);
    #[derive(Default)]
    struct All {
        /// (Copy, entry, binding) and the view there; the other way round.
        at: HashMap<(u64, u32, u32), u64>,
        of: HashMap<u64, HashSet<(u64, u32, u32)>>,
        /// The views of each image, and what it is.
        views: HashMap<u64, (String, HashSet<u64>)>,
        /// The image of each view. (A view's handle is given out again as soon as it is destroyed.)
        whose: HashMap<u64, u64>,
        said: u32,
        looked: u64,
    }
    static ALL: Mutex<Option<All>> = Mutex::new(None);

    pub fn on() -> bool {
        ON.load(Ordering::Relaxed)
    }
    fn with<R>(f: impl FnOnce(&mut All) -> R) -> R {
        f(ALL.lock().get_or_insert_with(All::default))
    }
    pub fn view(image: &Image, view: vk::ImageView) {
        use vk::Handle;
        with(|a| {
            let x = a.views.entry(image.raw.as_raw()).or_insert_with(|| (format!("{:?}, {:#x}", image.desc, image.raw.as_raw()), HashSet::new()));
            x.1.insert(view.as_raw());
            a.whose.insert(view.as_raw(), image.raw.as_raw());
        });
    }
    pub fn put(set: vk::DescriptorSet, l: &[(u32, vk::ImageView, u32)]) {
        use vk::Handle;
        with(|a| {
            for x in l {
                let k = (set.as_raw(), x.0, x.2);
                if let Some(v) = a.at.insert(k, x.1.as_raw()) && let Some(s) = a.of.get_mut(&v) {
                    s.remove(&k);
                }
                a.of.entry(x.1.as_raw()).or_default().insert(k);
            }
        })
    }
    pub fn empty(sets: &[vk::DescriptorSet], first: u32, count: u32) {
        use vk::Handle;
        with(|a| {
            for s in sets {
                for e in first..first + count {
                    for b in [IMAGES, STORAGE, IMAGES_ARRAYS, STORAGE_ARRAYS] {
                        let k = (s.as_raw(), e, b);
                        if let Some(v) = a.at.remove(&k) && let Some(s) = a.of.get_mut(&v) {
                            s.remove(&k);
                        }
                    }
                }
            }
        })
    }
    fn say(a: &mut All, view: u64, what: &str) {
        if let Some(s) = a.of.get(&view).filter(|s| !s.is_empty()) {
            a.said += 1;
            if a.said <= 40 {
                let mut l: Vec<_> = s.iter().map(|k| format!("{}.{} of copy {:x}", k.1, k.2, k.0)).collect();
                l.sort();
                crate::gpu_log!(2, "names: {what} is destroyed while the table names it: entries {}", l.join(", "));
            }
        }
    }
    pub fn view_gone(view: vk::ImageView) {
        use vk::Handle;
        with(|a| {
            a.looked += 1;
            say(a, view.as_raw(), "a view");
            a.of.remove(&view.as_raw());
            if let Some(i) = a.whose.remove(&view.as_raw()) && let Some(x) = a.views.get_mut(&i) {
                x.1.remove(&view.as_raw());
            }
        })
    }
    pub fn image_gone(image: vk::Image) {
        use vk::Handle;
        with(|a| {
            a.looked += 1;
            let (what, l) = a.views.remove(&image.as_raw()).unwrap_or_default();
            for v in l {
                say(a, v, &format!("an image ({what}) with its view {v:x}"));
            }
        })
    }
    /// How many views and images went so far, and how many of them were still named.
    pub fn told() -> (u64, u32) {
        with(|a| (a.looked, a.said))
    }
}

impl Gpu {
    /// What `GPU_NAMES=1` saw so far: views and images destroyed, those the table still named then.
    pub fn names_told(&self) -> Option<(u64, u32)> {
        names::on().then(names::told)
    }

    /// A row of `count` entries of the table of images, empty.
    pub fn slots(&'static self, count: u32) -> Result<Slots, String> {
        crate::entered("places in the table");
        let mut p = self.table.images.lock();
        let first = p.take(count).ok_or_else(|| format!("the table of images is full ({} entries)", p.max))?;
        Ok(Slots { gpu: self, first, count })
    }

    /// The same among the last `HIGH_ENTRIES` of the table (elsewhere once those are taken).
    pub fn slots_high(&'static self, count: u32) -> Result<Slots, String> {
        match self.table.high.lock().take(count) {
            Some(first) => Ok(Slots { gpu: self, first, count }),
            None => self.slots(count),
        }
    }

    /// The row of `count` entries from `first` on, free or never used yet (a kept frame's images made again under their
    /// numbers, before any other).
    pub fn slots_at(&'static self, first: u32, count: u32) -> Result<Slots, String> {
        let mut p = self.table.of(first).lock();
        if first + count > p.max {
            return Err(format!("entries {first} to {} are past the table's {}", first + count, p.max));
        }
        p.next = p.next.max(first + count);
        Ok(Slots { gpu: self, first, count })
    }

    /// Entries that name no image: reads of them give zeros, writes are lost (`Caps::robust`). Every entry is made so
    /// when the device is made, and again when its image's entries are freed: an entry that names nothing, or a destroyed
    /// view, is undefined for a program that reads it anyway, through a number a descriptor kept (a device lost).
    pub fn empty_slots(&self, first: u32, count: u32) {
        let mut w = self.table.writes.lock();
        w.over(|e, _| (first..first + count).contains(&e));
        self.empty_in(&self.table.sets, first, count);
    }

    /// The same in these copies of the table. (With `writes` held.)
    fn empty_in(&self, sets: &[vk::DescriptorSet], first: u32, count: u32) {
        if !self.caps.robust || names::STALE.load(Ordering::Relaxed) {
            return;
        }
        if names::on() {
            names::empty(sets, first, count);
        }
        let none = vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::GENERAL };
        let infos = vec![none; count.min(4096) as usize];
        let mut at = first;
        while at < first + count {
            let n = (first + count - at).min(4096) as usize;
            let kinds = [(IMAGES, vk::DescriptorType::SAMPLED_IMAGE), (STORAGE, vk::DescriptorType::STORAGE_IMAGE), (IMAGES_ARRAYS, vk::DescriptorType::SAMPLED_IMAGE), (STORAGE_ARRAYS, vk::DescriptorType::STORAGE_IMAGE)];
            let w: Vec<_> = sets
                .iter()
                .flat_map(|&s| kinds.map(|k| (s, k)))
                .map(|(s, (b, t))| vk::WriteDescriptorSet::default().dst_set(s).dst_binding(b).dst_array_element(at).descriptor_type(t).image_info(&infos[..n]))
                .collect();
            // SAFETY: the entries are the caller's.
            unsafe { self.dev.update_descriptor_sets(&w, &[]) };
            at += n as u32;
        }
    }

    /// Addresses with nothing behind them, which programs may read (zeros) and write (lost) without harm. None: the device
    /// can't promise that.
    pub fn nothing(&'static self, size: u64) -> Option<Buffer> {
        if !self.sparse {
            return None;
        }
        let info = self.buffer_info().size(size).usage(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::STORAGE_BUFFER).flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY);
        // SAFETY: plain object creation; the device reads memory that isn't there as zeros (checked when it was opened).
        let raw = unsafe { self.dev.create_buffer(&info, None) }.ok()?;
        Some(self.made(raw, Memory::NONE, size, "nothing"))
    }

    /// Addresses with nothing behind them, into which memory of the card's own can be put (`fill`).
    pub fn span(&'static self, size: u64) -> Result<Buffer, String> {
        use vk::BufferUsageFlags as U;
        if !self.sparse {
            return Err("the device can't leave parts of a buffer empty".into());
        }
        let usage = U::TRANSFER_DST | U::TRANSFER_SRC | U::SHADER_DEVICE_ADDRESS | U::STORAGE_BUFFER | U::INDEX_BUFFER | U::UNIFORM_BUFFER | U::INDIRECT_BUFFER;
        let info = self.buffer_info().size(size).usage(usage).flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY);
        // SAFETY: plain object creation; the device reads memory that isn't there as zeros (checked when it was opened).
        let raw = unsafe { err("a buffer of empty addresses", self.dev.create_buffer(&info, None)) }?;
        Ok(self.made(raw, Memory::NONE, size, "a span"))
    }

    /// Memory of the card's own behind the parts (from, bytes) of a `span`, whole pages of it, for good.
    pub fn fill(&'static self, b: &Buffer, parts: &[(u64, u64)]) -> Result<(), String> {
        // SAFETY: plain object creation, the binding waited for.
        unsafe {
            let req = self.dev.get_buffer_memory_requirements(b.raw);
            if parts.iter().any(|p| p.0 % req.alignment != 0 || p.1 % req.alignment != 0) {
                return Err(format!("parts of such a buffer are {} bytes", req.alignment));
            }
            let ty = req.memory_type_bits.trailing_zeros();
            let mut l = parts.iter();
            loop {
                let (mut some, mut n) = (Vec::new(), 0);
                for &p in l.by_ref() {
                    some.push((p, n));
                    n += p.1;
                    if n >= 512 << 20 {
                        break;
                    }
                }
                if some.is_empty() {
                    return Ok(());
                }
                let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
                let m = err("memory for a span", self.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(n).memory_type_index(ty).push_next(&mut flags), None))?;
                let binds: Vec<_> = some.iter().map(|&((at, n), o)| vk::SparseMemoryBind::default().resource_offset(at).size(n).memory(m).memory_offset(o)).collect();
                let buffers = [vk::SparseBufferMemoryBindInfo::default().buffer(b.raw).binds(&binds)];
                let fence = err("fence", self.dev.create_fence(&Default::default(), None))?;
                let r = self.with_queue(|q| self.dev.queue_bind_sparse(q, &[vk::BindSparseInfo::default().buffer_binds(&buffers)], fence)).and_then(|_| self.dev.wait_for_fences(&[fence], true, 10_000_000_000));
                self.dev.destroy_fence(fence, None);
                err("memory put into a span", r)?;
            }
        }
    }

    /// How many entries the table of images has.
    pub fn table_size(&self) -> u32 {
        self.table.size
    }

    /// Sets shared storage buffer `i` (below `SHARED_BUFFERS`) every program sees (binding 6 + `i`), before any work that
    /// uses it: recordings under way on other threads must not (those begun ahead are begun again).
    pub fn set_shared(&self, i: u32, b: &Buffer) {
        assert!(i < SHARED_BUFFERS);
        let info = [vk::DescriptorBufferInfo { buffer: b.raw, offset: 0, range: b.size }];
        self.set_fixed(vk::WriteDescriptorSet::default().dst_binding(SHARED + i).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&info));
    }

    /// Sets the uniform buffer every program sees (binding 3), as `set_shared`.
    pub fn set_globals(&self, b: &Buffer) {
        let info = [vk::DescriptorBufferInfo { buffer: b.raw, offset: 0, range: b.size.min(GLOBALS_BYTES) }];
        self.set_fixed(vk::WriteDescriptorSet::default().dst_binding(GLOBALS).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&info));
    }

    /// Writes a binding that isn't `UPDATE_AFTER_BIND`, once the device is done with all submitted. (Recordings bind the set when they are taken, `Gpu::recording`. Until 2026-12-22 those begun ahead kept
    /// it as it was bound: on NVIDIA's driver their draws read the uniform buffer it had then, none.)
    fn set_fixed(&self, w: vk::WriteDescriptorSet) {
        self.wait(self.next_submission() - 1);
        let _w = self.table.writes.lock();
        // SAFETY: the device has finished what uses the table.
        self.table.sets.iter().for_each(|&s| unsafe { self.dev.update_descriptor_sets(&[w.dst_set(s)], &[]) });
    }

    /// Whether the device can make images of format `f` for every use in `use_` (`usage` bits), with optimal tiling.
    pub fn supports(&self, f: Format, use_: u32) -> bool {
        let format = if use_ & usage::DEPTH != 0 { vk_format(f.depth()) } else { vk_format(f) };
        if format == vk::Format::UNDEFINED {
            return false;
        }
        // SAFETY: a query of the device's own.
        let p = unsafe { self.instance.get_physical_device_format_properties(self.pdev, format) }.optimal_tiling_features;
        use vk::FormatFeatureFlags as F;
        [(usage::SAMPLED, F::SAMPLED_IMAGE), (usage::STORAGE, F::STORAGE_IMAGE), (usage::COLOR, F::COLOR_ATTACHMENT), (usage::DEPTH, F::DEPTH_STENCIL_ATTACHMENT)].iter().all(|&(bit, need)| use_ & bit == 0 || p.contains(need))
    }

    pub fn image(&'static self, d: &ImageDesc) -> Result<Image, String> {
        crate::entered("an image");
        self.made_image(d, false)
    }

    /// `in_pages`: without memory, for `pages`.
    pub(crate) fn made_image(&'static self, d: &ImageDesc, in_pages: bool) -> Result<Image, String> {
        let depth = d.usage & usage::DEPTH != 0;
        let f = if depth { d.format.depth() } else { d.format };
        let format = vk_format(f);
        if format == vk::Format::UNDEFINED {
            return Err(format!("no format for {:?}", d.format));
        }
        let mut u = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        for (bit, flag) in [(usage::SAMPLED, vk::ImageUsageFlags::SAMPLED), (usage::STORAGE, vk::ImageUsageFlags::STORAGE), (usage::COLOR, vk::ImageUsageFlags::COLOR_ATTACHMENT), (usage::DEPTH, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)] {
            if d.usage & bit != 0 {
                u |= flag;
            }
        }
        let mut flags = vk::ImageCreateFlags::empty();
        if d.cube {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        let recast = d.recast && !depth;
        // Other members of the family its views may name: the sRGB twin alone where that is all there is to expect.
        let list: Vec<vk::Format> = if depth || recast {
            vec![]
        } else if let (Some((a, b)), false) = (d.format.srgb_pair(), d.format.is_typeless() && d.usage & usage::STORAGE != 0) {
            vec![vk_format(a), vk_format(b)]
        } else {
            vec![]
        };
        let mutable = !depth && (d.format.is_typeless() || !list.is_empty() || recast);
        if mutable {
            flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
        }
        if recast {
            // (Written through a view of another format, where the image's own can't be.)
            flags |= vk::ImageCreateFlags::EXTENDED_USAGE;
            if d.format.is_block() {
                flags |= vk::ImageCreateFlags::BLOCK_TEXEL_VIEW_COMPATIBLE;
            }
        }
        if !list.is_empty() && d.usage & usage::STORAGE != 0 {
            flags |= vk::ImageCreateFlags::EXTENDED_USAGE; // (no device stores to sRGB)
        }
        let mut fl = vk::ImageFormatListCreateInfo::default().view_formats(&list);
        let mut info = self.image_info()
            .flags(flags)
            .image_type(if d.kind == ImageKind::D3 { vk::ImageType::TYPE_3D } else { vk::ImageType::TYPE_2D })
            .format(format)
            .extent(vk::Extent3D { width: d.width.max(1), height: d.height.max(1), depth: d.depth.max(1) })
            .mip_levels(d.mips.max(1))
            .array_layers(d.layers.max(1))
            .samples(vk::SampleCountFlags::from_raw(d.samples.max(1)))
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(u)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if in_pages {
            use vk::ImageCreateFlags as C;
            info.flags |= C::SPARSE_BINDING | C::SPARSE_RESIDENCY;
            // SAFETY: questions of the device's own.
            let (parts, takes) = unsafe {
                (
                    self.instance.get_physical_device_sparse_image_format_properties(self.pdev, format, info.image_type, info.samples, info.usage, info.tiling),
                    self.instance.get_physical_device_image_format_properties(self.pdev, format, info.image_type, info.tiling, info.usage, info.flags),
                )
            };
            if parts.is_empty() || takes.is_err() {
                return Err(format!("no memory in pages for {d:?}: the device doesn't do that"));
            }
        }
        if mutable && !list.is_empty() {
            info = info.push_next(&mut fl);
        }
        let aspect = match f.class() {
            FormatClass::DepthStencil => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            FormatClass::Depth if depth => vk::ImageAspectFlags::DEPTH,
            _ => vk::ImageAspectFlags::COLOR,
        };
        // SAFETY: plain object creation, the memory bound before anything uses the image.
        unsafe {
            let raw = self.dev.create_image(&info, None).map_err(|e| format!("image {d:?}: {e}"))?;
            if in_pages {
                return Ok(Image { gpu: self, raw, memory: Memory::NONE, desc: *d, format, aspect, paged: None });
            }
            let req = self.dev.get_image_memory_requirements(raw);
            let memory = match self.memory.alloc(&self.dev, req, Kind::Device, false, d.usage & (usage::COLOR | usage::DEPTH | usage::STORAGE) != 0) {
                Ok(m) => m,
                Err(e) => {
                    self.dev.destroy_image(raw, None);
                    return Err(e);
                }
            };
            err("bind image", self.dev.bind_image_memory(raw, memory.raw, memory.offset))?;
            Ok(Image { gpu: self, raw, memory, desc: *d, format, aspect, paged: None })
        }
    }

    pub fn view(&'static self, i: &Image, d: &ViewDesc) -> Result<View, String> {
        crate::entered("a view");
        let depth = i.desc.usage & usage::DEPTH != 0;
        let format = if depth { i.format } else { vk_format(d.format) };
        if format == vk::Format::UNDEFINED {
            return Err(format!("no format for a view of {:?}", d.format));
        }
        let target = d.usage & (usage::COLOR | usage::DEPTH) != 0;
        let aspect = match (depth, target, d.stencil) {
            (false, ..) => vk::ImageAspectFlags::COLOR,
            (true, true, _) => i.aspect,
            (true, false, true) => vk::ImageAspectFlags::STENCIL,
            (true, false, false) => vk::ImageAspectFlags::DEPTH,
        };
        let c = |k: usize| match d.swizzle[k] {
            0 => vk::ComponentSwizzle::R,
            1 => vk::ComponentSwizzle::G,
            2 => vk::ComponentSwizzle::B,
            3 => vk::ComponentSwizzle::A,
            5 => vk::ComponentSwizzle::ONE,
            _ => vk::ComponentSwizzle::ZERO,
        };
        let plain = target || d.usage & usage::STORAGE != 0;
        let mut u = vk::ImageUsageFlags::empty();
        for (bit, flag) in [(usage::SAMPLED, vk::ImageUsageFlags::SAMPLED), (usage::STORAGE, vk::ImageUsageFlags::STORAGE), (usage::COLOR, vk::ImageUsageFlags::COLOR_ATTACHMENT), (usage::DEPTH, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)] {
            if d.usage & bit != 0 {
                u |= flag;
            }
        }
        let mut vu = vk::ImageViewUsageCreateInfo::default().usage(u);
        let info = vk::ImageViewCreateInfo::default()
            .image(i.raw)
            .view_type(match d.kind {
                ViewKind::D2 => vk::ImageViewType::TYPE_2D,
                ViewKind::D2Array => vk::ImageViewType::TYPE_2D_ARRAY,
                ViewKind::Cube => vk::ImageViewType::CUBE,
                ViewKind::CubeArray => vk::ImageViewType::CUBE_ARRAY,
                ViewKind::D3 => vk::ImageViewType::TYPE_3D,
            })
            .format(format)
            .components(if plain { vk::ComponentMapping::default() } else { vk::ComponentMapping { r: c(0), g: c(1), b: c(2), a: c(3) } })
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: d.mip, level_count: d.mips.max(1), base_array_layer: d.layer, layer_count: d.layers.max(1) })
            .push_next(&mut vu);
        // SAFETY: plain object creation; the table's free place belongs to this view until it is freed.
        unsafe {
            let raw = self.dev.create_image_view(&info, None).map_err(|e| format!("view {d:?} of {:?}: {e}", i.desc))?;
            if names::on() {
                names::view(i, raw);
            }
            Ok(View { gpu: self, raw, desc: *d })
        }
    }

    /// Puts views into entries of the table: (entry, view, to be written). An entry must not be in use by the device with
    /// another view.
    pub fn put(&self, l: &[(u32, &View, bool)]) {
        crate::entered("the table");
        let l = told(l);
        let mut w = self.table.writes.lock();
        w.over(|e, b| l.iter().any(|x| (x.0, x.2) == (e, b)));
        self.table.sets.iter().for_each(|&s| self.write(s, &l));
    }

    /// The same for entries programs may be reading, for good: work recorded from some later moment on finds the new views, and `old`, what holds those there now, is let go once nothing reads
    /// them. `new` holds the views given. False: this device can't, nothing was done.
    pub fn replace(&self, l: &[(u32, &View, bool)], new: Arc<dyn Any + Send + Sync>, old: Arc<dyn Any + Send + Sync>) -> bool {
        if self.table.sets.len() < 2 {
            return false;
        }
        self.table.writes.lock().waiting.push(Change { puts: told(l), _new: Some(new), _old: Some(old), ..Default::default() });
        true
    }

    /// These rows of entries name nothing from some later moment on, and what went with them (`gone`: images, views, pages) is destroyed once no work can have found it there. Nothing recorded before names
    /// any of it any more, but programs do come to a texture the engine gave up, through a number a descriptor kept. So it is taken out of the table as one is that another replaces: out of the copy no
    /// work under way has bound, then out of the other once the last with that is over.
    ///
    /// (Until 2026-12-30 the entries were emptied under whatever was being drawn, and the images were destroyed at once, now and then before their entries. On a roomy card nobody noticed, since memory rests
    /// for a while. One that is 70 hundredths full gives it back to the system at once, and a program that read there stopped the card: an RTX 5060 Ti with 8 GB at every arrival in 1-1.)
    pub(crate) fn goes(&'static self, rows: Vec<(u32, u32)>, gone: Vec<Garbage>) {
        if self.table.sets.len() < 2 {
            // (One copy: emptied as it is, and what went stays until all work so far is over.)
            rows.iter().for_each(|&(first, count)| self.empty_slots(first, count));
            self.table.later.lock().push_back((self.submitted.load(Ordering::Acquire), Change { empty: rows, gone, ..Default::default() }));
            return;
        }
        let mut w = self.table.writes.lock();
        w.over(|e, _| rows.iter().any(|&(first, count)| (first..first + count).contains(&e)));
        w.waiting.push(Change { empty: rows, gone, ..Default::default() });
    }

    /// Nothing reads what this change took out of the table any more.
    fn left(&'static self, c: Change) {
        c.gone.into_iter().for_each(|g| self.destroy(g));
        c.empty.iter().for_each(|&(first, count)| self.table.free(first, count));
    }

    /// Whether `replace` works here.
    pub fn replaces(&self) -> bool {
        self.table.sets.len() > 1
    }

    /// Carries out what `replace` was asked for, as far as the device allows now (the cleaner, once a frame). True: recordings bind the other copy from now on.
    pub(crate) fn turn(&'static self) -> bool {
        if self.table.sets.len() < 2 {
            let done = self.finished();
            let l: Vec<Change> = {
                let mut g = self.table.later.lock();
                let n = g.iter().take_while(|x| x.0 <= done).count();
                g.drain(..n).map(|x| x.1).collect()
            };
            l.into_iter().for_each(|c| self.left(c));
            return false;
        }
        if { let w = self.table.writes.lock(); w.waiting.is_empty() && w.half.is_empty() } {
            return false;
        }
        let mut let_go = Vec::new();
        let turned = {
            // (Nothing is submitted meanwhile: the copy that isn't bound now stays out of use.)
            let _q = self.queue.lock();
            let mut w = self.table.writes.lock();
            let other = 1 - self.table.now.load(Ordering::Acquire);
            if self.table.last[other].load(Ordering::Acquire) > self.finished() {
                return false;
            }
            let set = self.table.sets[other];
            let change = |c: &Change| {
                self.write(set, &c.puts);
                c.empty.iter().for_each(|&(first, count)| self.empty_in(&[set], first, count));
            };
            for c in std::mem::take(&mut w.half) {
                change(&c);
                let_go.push(c);
            }
            let turned = !w.waiting.is_empty();
            if turned {
                w.half = std::mem::take(&mut w.waiting);
                w.half.iter().for_each(change);
                self.table.now.store(other, Ordering::Release);
            }
            turned
        };
        // (What nothing reads any more, freed with nothing held. What one texture's place was taken by another for goes the way of all that is dropped.)
        let_go.into_iter().for_each(|c| self.left(c));
        turned
    }

    /// Writes entries of one copy of the table. (With `writes` held.)
    fn write(&self, set: vk::DescriptorSet, l: &[(u32, vk::ImageView, u32)]) {
        if names::on() {
            names::put(set, l);
        }
        for l in l.chunks(64) {
            let infos: Vec<_> = l.iter().map(|x| [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: x.1, image_layout: vk::ImageLayout::GENERAL }]).collect();
            let w: Vec<_> = l
                .iter()
                .zip(&infos)
                .map(|(x, i)| {
                    let kind = if matches!(x.2, STORAGE | STORAGE_ARRAYS) { vk::DescriptorType::STORAGE_IMAGE } else { vk::DescriptorType::SAMPLED_IMAGE };
                    vk::WriteDescriptorSet::default().dst_set(set).dst_binding(x.2).dst_array_element(x.0).descriptor_type(kind).image_info(i)
                })
                .collect();
            // SAFETY: the entries are the caller's; the table takes changes to entries not in use at any time.
            unsafe { self.dev.update_descriptor_sets(&w, &[]) };
        }
    }

    /// (Every queue uses every buffer and image, in whatever order their work gives.)
    pub(super) fn buffer_info(&self) -> vk::BufferCreateInfo<'_> {
        let i = vk::BufferCreateInfo::default();
        if self.sharing.len() > 1 { i.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.sharing) } else { i }
    }
    fn image_info(&self) -> vk::ImageCreateInfo<'_> {
        let i = vk::ImageCreateInfo::default();
        if self.sharing.len() > 1 { i.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.sharing) } else { i }
    }

    fn buffer_in(&'static self, size: u64, kind: Kind) -> Result<Buffer, String> {
        crate::entered("a buffer");
        use vk::BufferUsageFlags as U;
        let mut usage = U::TRANSFER_DST | U::TRANSFER_SRC | U::SHADER_DEVICE_ADDRESS | U::STORAGE_BUFFER;
        if kind != Kind::Readback {
            usage |= U::INDEX_BUFFER | U::UNIFORM_BUFFER | U::INDIRECT_BUFFER;
        }
        let size = size.max(16).next_multiple_of(16);
        // SAFETY: as for images.
        unsafe {
            let raw = err("buffer", self.dev.create_buffer(&self.buffer_info().size(size).usage(usage), None))?;
            let req = self.dev.get_buffer_memory_requirements(raw);
            let memory = match self.memory.alloc(&self.dev, req, kind, true, false) {
                Ok(m) => m,
                Err(e) => {
                    self.dev.destroy_buffer(raw, None);
                    return Err(e);
                }
            };
            err("bind buffer", self.dev.bind_buffer_memory(raw, memory.raw, memory.offset))?;
            Ok(self.made(raw, memory, size, ["device", "upload", "staging", "readback"][kind as usize]))
        }
    }

    pub(super) fn made(&'static self, raw: vk::Buffer, memory: Memory, size: u64, what: &'static str) -> Buffer {
        // SAFETY: the buffer was made for it.
        let address = unsafe { self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(raw)) };
        self.fault.made(address, size, what, self.next_submission() - 1);
        Buffer { gpu: self, raw, memory, size, address }
    }

    /// Device memory for `size` bytes.
    pub fn buffer(&'static self, size: u64) -> Result<Buffer, String> {
        self.buffer_in(size, Kind::Device)
    }
    /// Memory the processor fills in order and the device reads.
    pub fn upload_buffer(&'static self, size: u64) -> Result<Buffer, String> {
        self.buffer_in(size, Kind::Upload)
    }
    /// The same for what is only copied from.
    pub fn staging_buffer(&'static self, size: u64) -> Result<Buffer, String> {
        self.buffer_in(size, Kind::Staging)
    }
    pub fn readback_buffer(&'static self, size: u64) -> Result<Buffer, String> {
        self.buffer_in(size, Kind::Readback)
    }

    /// The device's own look at memory of this process, which it reads and writes where it lies (`Caps::import`: the
    /// alignment both the address and the size need). The memory must stay while the buffer does, and must not be written
    /// while this runs: the system may set the first byte of each page back (seen on NVIDIA's driver).
    ///
    /// # Safety
    /// `ptr` is valid for `size` bytes for the buffer's whole life.
    pub unsafe fn import(&'static self, ptr: *mut u8, size: u64) -> Result<Buffer, String> {
        crate::entered("an import");
        use vk::BufferUsageFlags as U;
        let f = self.host_memory.as_ref().ok_or("the device can't use the process's own memory")?;
        let kind = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        // SAFETY: the caller's promise; the rest is plain object creation.
        unsafe {
            let mut p = vk::MemoryHostPointerPropertiesEXT::default();
            err("memory of the process", f.get_memory_host_pointer_properties(kind, ptr as *const _, &mut p))?;
            let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(kind);
            let usage = U::TRANSFER_DST | U::TRANSFER_SRC | U::SHADER_DEVICE_ADDRESS | U::STORAGE_BUFFER | U::INDEX_BUFFER | U::UNIFORM_BUFFER | U::INDIRECT_BUFFER;
            let raw = err("buffer over the process's memory", self.dev.create_buffer(&self.buffer_info().size(size).usage(usage).push_next(&mut ext), None))?;
            let req = self.dev.get_buffer_memory_requirements(raw);
            let ty = self.memory.shared_type(req.memory_type_bits & p.memory_type_bits).ok_or("no kind of memory fits the process's own")?;
            let mut imp = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(kind).host_pointer(ptr as *mut _);
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let t = std::time::Instant::now();
            let m = match self.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty).push_next(&mut imp).push_next(&mut flags), None) {
                Ok(m) => {
                    self.memory.called('+', t, size, 99);
                    m
                }
                Err(e) => {
                    self.dev.destroy_buffer(raw, None);
                    return Err(format!("the process's memory ({} MiB) refused: {e}", size >> 20));
                }
            };
            err("bind buffer", self.dev.bind_buffer_memory(raw, m, 0))?;
            Ok(self.made(raw, Memory::own(m, size, ptr), size, "the process's memory"))
        }
    }

    /// A buffer of `size` bytes that begins with memory of this process and goes on with nothing: programs may reach for any
    /// byte of it, where nothing lies they read zeros and what they write is lost. Err: the device can't do that.
    ///
    /// # Safety
    /// As for `import`.
    pub unsafe fn import_padded(&'static self, ptr: *mut u8, n: u64, size: u64) -> Result<Buffer, String> {
        crate::entered("an import with nothing behind");
        use vk::BufferUsageFlags as U;
        let f = self.host_memory.as_ref().ok_or("the device can't use the process's own memory")?;
        if !self.sparse {
            return Err("the device can't leave parts of a buffer empty".into());
        }
        let kind = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        // SAFETY: the caller's promise; the rest is plain object creation, the binding waited for.
        unsafe {
            let mut p = vk::MemoryHostPointerPropertiesEXT::default();
            err("memory of the process", f.get_memory_host_pointer_properties(kind, ptr as *const _, &mut p))?;
            let usage = U::TRANSFER_DST | U::TRANSFER_SRC | U::SHADER_DEVICE_ADDRESS | U::STORAGE_BUFFER | U::INDEX_BUFFER | U::UNIFORM_BUFFER | U::INDIRECT_BUFFER;
            let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(kind);
            let info = self.buffer_info().size(size).usage(usage).flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY).push_next(&mut ext);
            let raw = err("a buffer with empty parts", self.dev.create_buffer(&info, None))?;
            let req = self.dev.get_buffer_memory_requirements(raw);
            let give_up = |e: String| {
                self.dev.destroy_buffer(raw, None);
                Err(e)
            };
            let Some(ty) = self.memory.shared_type(req.memory_type_bits & p.memory_type_bits) else { return give_up(format!("no kind of memory fits a buffer with empty parts (it takes {:#b}, the process's is {:#b})", req.memory_type_bits, p.memory_type_bits)) };
            if n % req.alignment != 0 {
                return give_up(format!("parts of such a buffer are {} bytes", req.alignment));
            }
            let mut imp = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(kind).host_pointer(ptr as *mut _);
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let m = match self.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(n).memory_type_index(ty).push_next(&mut imp).push_next(&mut flags), None) {
                Ok(m) => m,
                Err(e) => return give_up(format!("the process's memory ({} MiB) refused: {e}", n >> 20)),
            };
            // (In pieces: some drivers take no more than 2 GiB in one.)
            let binds: Vec<_> = (0..n.div_ceil(1 << 30)).map(|i| vk::SparseMemoryBind::default().resource_offset(i << 30).size((n - (i << 30)).min(1 << 30)).memory(m).memory_offset(i << 30)).collect();
            let buffers = [vk::SparseBufferMemoryBindInfo::default().buffer(raw).binds(&binds)];
            let fence = err("fence", self.dev.create_fence(&Default::default(), None))?;
            let r = self.with_queue(|q| self.dev.queue_bind_sparse(q, &[vk::BindSparseInfo::default().buffer_binds(&buffers)], fence)).and_then(|_| self.dev.wait_for_fences(&[fence], true, 10_000_000_000));
            self.dev.destroy_fence(fence, None);
            if let Err(e) = r {
                self.dev.free_memory(m, None);
                return give_up(format!("the process's memory can't be put into such a buffer: {e}"));
            }
            Ok(self.made(raw, Memory::own(m, n, ptr), size, "the process's memory"))
        }
    }

    /// The table's place of a sampler, made on first use and kept.
    pub fn sampler(&self, d: &SamplerDesc) -> Result<u32, String> {
        crate::entered("a sampler");
        let mut g = self.table.samplers.lock();
        if let Some(&i) = g.1.get(d) {
            return Ok(i);
        }
        if g.0 == MAX_SAMPLERS {
            return Err("the table of samplers is full".into());
        }
        let at = g.0;
        self.sampler_into(at, d)?;
        g.0 += 1;
        g.1.insert(*d, at);
        Ok(at)
    }

    /// A sampler put at entry `at` of the table of samplers, whatever was there (a device that places its samplers itself,
    /// by numbers of its own, and never asks `sampler`). The one it replaces lives on: programs under way may use it.
    pub fn sampler_at(&self, at: u32, d: &SamplerDesc) -> Result<(), String> {
        if at >= MAX_SAMPLERS {
            return Err(format!("sampler {at} is past the table's {MAX_SAMPLERS}"));
        }
        let _g = self.table.samplers.lock();
        self.sampler_into(at, d)
    }

    /// How many entries the table of samplers has.
    pub fn samplers_size(&self) -> u32 {
        MAX_SAMPLERS
    }

    /// Every entry of the table of samplers set to `ds[entry % ds.len()]`, one sampler made for each (samplers can't be
    /// null): an entry no sampler was put in is undefined for a program that reads it anyway. For a device that places
    /// its samplers itself, before any work.
    pub fn samplers_fill(&self, ds: &[SamplerDesc]) -> Result<(), String> {
        if ds.is_empty() {
            return Ok(());
        }
        let _g = self.table.samplers.lock();
        let made: Vec<vk::Sampler> = ds.iter().map(|d| self.make_sampler(d)).collect::<Result<_, _>>()?;
        let _w = self.table.writes.lock();
        for first in (0..MAX_SAMPLERS).step_by(256) {
            let ii: Vec<_> = (first..(first + 256).min(MAX_SAMPLERS)).map(|at| [vk::DescriptorImageInfo { sampler: made[at as usize % made.len()], image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED }]).collect();
            let wr: Vec<_> = self.table.sets.iter().flat_map(|&s| ii.iter().enumerate().map(move |(k, i)| (s, k, i))).map(|(s, k, i)| vk::WriteDescriptorSet::default().dst_set(s).dst_binding(SAMPLERS).dst_array_element(first + k as u32).descriptor_type(vk::DescriptorType::SAMPLER).image_info(i)).collect();
            // SAFETY: nothing uses the table yet.
            unsafe { self.dev.update_descriptor_sets(&wr, &[]) };
        }
        Ok(())
    }

    fn sampler_into(&self, at: u32, d: &SamplerDesc) -> Result<(), String> {
        let s = self.make_sampler(d)?;
        let ii = [vk::DescriptorImageInfo { sampler: s, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED }];
        let wr: Vec<_> = self.table.sets.iter().map(|&s| vk::WriteDescriptorSet::default().dst_set(s).dst_binding(SAMPLERS).dst_array_element(at).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&ii)).collect();
        let _w = self.table.writes.lock();
        // SAFETY: the entry is the caller's to change; the table takes changes to entries not in use at any time.
        unsafe { self.dev.update_descriptor_sets(&wr, &[]) };
        Ok(())
    }

    /// A sampler for `d`; it lives as long as the device.
    fn make_sampler(&self, d: &SamplerDesc) -> Result<vk::Sampler, String> {
        let f = |x: Filter| if x == Filter::Linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
        let w = |x: Wrap| match x {
            Wrap::Repeat => vk::SamplerAddressMode::REPEAT,
            Wrap::Mirror => vk::SamplerAddressMode::MIRRORED_REPEAT,
            Wrap::Clamp | Wrap::MirrorOnce => vk::SamplerAddressMode::CLAMP_TO_EDGE,
            Wrap::Border => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        };
        let an = (d.anisotropy as f32).min(self.caps.anisotropy);
        let border = d.border.map(f32::from_bits);
        let fixed = match border {
            [0.0, 0.0, 0.0, 0.0] => Some(vk::BorderColor::FLOAT_TRANSPARENT_BLACK),
            [0.0, 0.0, 0.0, 1.0] => Some(vk::BorderColor::FLOAT_OPAQUE_BLACK),
            [1.0, 1.0, 1.0, 1.0] => Some(vk::BorderColor::FLOAT_OPAQUE_WHITE),
            _ => None,
        };
        let mut custom = vk::SamplerCustomBorderColorCreateInfoEXT::default().custom_border_color(vk::ClearColorValue { float32: border });
        let mut info = vk::SamplerCreateInfo::default()
            .min_filter(f(d.min))
            .mag_filter(f(d.mag))
            .mipmap_mode(if d.mip == Filter::Linear { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST })
            .address_mode_u(w(d.wrap[0]))
            .address_mode_v(w(d.wrap[1]))
            .address_mode_w(w(d.wrap[2]))
            .mip_lod_bias(f32::from_bits(d.bias).clamp(-15.0, 15.0))
            .anisotropy_enable(an > 1.0)
            .max_anisotropy(an.max(1.0))
            .compare_enable(d.compare.is_some())
            .compare_op(compare(d.compare.unwrap_or(Compare::Never)))
            .min_lod(f32::from_bits(d.min_lod))
            .max_lod(f32::from_bits(d.max_lod))
            .border_color(fixed.unwrap_or(if border[0] + border[1] + border[2] > 1.5 { vk::BorderColor::FLOAT_OPAQUE_WHITE } else { vk::BorderColor::FLOAT_TRANSPARENT_BLACK }));
        if fixed.is_none() && d.wrap.contains(&Wrap::Border) && self.caps.custom_border {
            info = info.border_color(vk::BorderColor::FLOAT_CUSTOM_EXT).push_next(&mut custom);
        }
        // SAFETY: plain object creation; samplers live as long as the device.
        unsafe { err("sampler", self.dev.create_sampler(&info, None)) }
    }
}

pub(crate) fn compare(c: Compare) -> vk::CompareOp {
    vk::CompareOp::from_raw(c as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_freed_row_rests_as_long_as_it_can() {
        let mut p = Places { from: 100, next: 100, max: 116, free: HashMap::new() };
        assert_eq!([p.take(3), p.take(3)], [Some(100), Some(103)]);
        p.free.entry(3).or_default().push_back(103);
        // (There are some nobody has had yet, three quarters of them for everybody.)
        assert_eq!([p.take(3), p.take(3)], [Some(106), Some(109)]);
        p.free.entry(3).or_default().push_back(100);
        // The one that went first comes first, then what was kept back.
        assert_eq!([p.take(3), p.take(3), p.take(3)], [Some(103), Some(100), Some(112)]);
        assert_eq!([p.take(1), p.take(1)], [Some(115), None]);
    }

    /// Hours into a session: every number was given out once, and a length that was rare until then is still to be had.
    #[test]
    fn no_texture_goes_without_a_number_while_there_are_free_ones() {
        let mut p = Places { from: 0, next: 0, max: 64, free: HashMap::new() };
        let l: Vec<u32> = (0..8).map(|_| p.take(8).unwrap()).collect();
        assert_eq!((l[7], p.take(8), p.take(1)), (56, None, None));
        l[2..4].iter().for_each(|&x| p.free.entry(8).or_default().push_back(x));
        assert_eq!([p.take(5), p.take(3), p.take(2), p.take(6), p.take(1)], [Some(16), Some(21), Some(24), Some(26), None]);
    }
}
