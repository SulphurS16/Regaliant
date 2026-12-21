//! The game's textures as native images (docs/native/PLAN.md section 3, docs/native/DESCRIPTORS.md).
//!
//! A texture becomes an image of the `gpu` layer when the engine makes it, with one entry of the one
//! table per level: entry `first + k` holds level k (sampled: a plain view of levels k and up and an
//! array view of them; storage: level k alone, plain and as an array). The texture's number, `first`,
//! goes into its descriptor (T# word 1 bits 8-19 and word 5 bits 8-19, never set by the game), so
//! every copy the engine makes carries it and translated programs find the image by it
//! (`rdna::translate::Spec::numbers`: the number plus the T#'s base level, plus the instruction's
//! level).
//!
//! **One image, several descriptors.** The engine and the library also make descriptors that read an
//! image another way: some of its slices or levels, another format of the same size, a depth image's
//! stencil plane, a compressed image as whole texels. Each such way (`Look`) gets a row of entries of
//! its own over the same image the first time a descriptor asks for it (`Images::number_for`), so a
//! number always names exactly what its descriptor says.
//!
//! Pixels the engine loads from files arrive in its memory tiled as the console's GPU lays them
//! out; the caller detiles them and hands each level here (`upload`). Images the GPU writes start
//! cleared.

use gpu::{Access, Format, Gpu, Image, ImageDesc, ImageKind, Region, Slots, View, ViewDesc, ViewKind, usage};
use parking_lot::Mutex;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Weak};

/// A T#'s fields (RDNA 2), as the renderer reads them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TDesc {
    pub base: u64,
    pub format: u16,
    pub width: u32,
    pub height: u32,
    /// Depth (3D) or the last slice and one (arrays, cubes: six a cube).
    pub depth: u32,
    pub base_level: u32,
    pub last_level: u32,
    pub sw_mode: u32,
    /// 8 1D, 9 2D, 10 3D, 11 cube, 12 1D array, 13 2D array, 14 2D multisampled, 15 its array.
    pub ty: u32,
    pub base_array: u32,
    /// Levels of the resource, less one (word 5 bits 4-7).
    pub max_mip: u32,
    pub dst_sel: u32,
}

fn bits(w: u32, at: u32, n: u32) -> u32 {
    (w >> at) & ((1u32 << n) - 1)
}

impl TDesc {
    pub fn decode(w: &[u32; 8]) -> TDesc {
        TDesc {
            base: ((w[0] as u64) << 8) | ((bits(w[1], 0, 8) as u64) << 40),
            format: bits(w[1], 20, 9) as u16,
            width: (bits(w[1], 30, 2) | (bits(w[2], 0, 12) << 2)) + 1,
            height: bits(w[2], 14, 14) + 1,
            dst_sel: bits(w[3], 0, 12),
            base_level: bits(w[3], 12, 4),
            last_level: bits(w[3], 16, 4),
            sw_mode: bits(w[3], 20, 5),
            ty: bits(w[3], 28, 4),
            depth: bits(w[4], 0, 13) + 1,
            base_array: bits(w[4], 16, 13),
            max_mip: bits(w[5], 4, 4),
        }
    }

    /// Levels of the resource.
    pub fn levels(&self) -> u32 {
        (self.max_mip + 1).max(self.last_level + 1).clamp(1, 16)
    }

    /// Its swizzle names no channel: it reads as constants, whatever its memory holds.
    pub fn constant(&self) -> bool {
        (0..4).all(|k| (self.dst_sel >> (3 * k)) & 7 < 2)
    }

    /// Slices of the resource (1 for 2D and 3D textures).
    pub fn layers(&self) -> u32 {
        match self.ty {
            11..=13 | 15 => self.depth.max(1),
            _ => 1,
        }
    }

    pub fn cube(&self) -> bool {
        self.ty == 11
    }

    pub fn three_d(&self) -> bool {
        self.ty == 10
    }
}

/// The number a T# carries (`Spec::numbers`, `rdna::translate::native::texture_number`), 0 where it
/// carries none.
pub fn number(w: &[u32; 8]) -> u32 {
    rdna::translate::native::texture_number(w)
}

/// The T# with number `n` written in, if its bits were clear (else None: they hold something of the
/// game's, which DESCRIPTORS.md found never to happen). Words 1 and 5 change.
pub fn numbered(w: &[u32; 8], n: u32) -> Option<[u32; 8]> {
    let mut v = *w;
    rdna::translate::native::set_texture_number(&mut v, n).then_some(v)
}

/// The T# with number `n` in place of the one it carries (a copy of another texture's descriptor,
/// changed since).
pub fn renumbered(w: &[u32; 8], n: u32) -> [u32; 8] {
    let mut v = *w;
    rdna::translate::native::clear_texture_number(&mut v);
    rdna::translate::native::set_texture_number(&mut v, n);
    v
}

/// The `gpu` layer's format (DXGI's numbering) of an RDNA 2 image format.
pub fn format_of(f: u16) -> Option<Format> {
    Some(Format(match f {
        1 => 61,
        2 => 63,
        5 => 62,
        6 => 64,
        7 => 56,
        8 => 58,
        11 => 57,
        12 => 59,
        13 => 54,
        14 => 49,
        15 => 51,
        18 => 50,
        19 => 52,
        20 => 42,
        21 => 43,
        22 => 41,
        23 => 35,
        24 => 37,
        27 => 36,
        28 => 38,
        29 => 34,
        36 => 26,
        50 => 24,
        54 => 25,
        56 => 28,
        57 => 31,
        60 => 30,
        61 => 32,
        62 => 17,
        63 => 18,
        64 => 16,
        65 => 11,
        66 => 13,
        69 => 12,
        70 => 14,
        71 => 10,
        75 => 3,
        76 => 4,
        77 => 2,
        // (8- and 16-bit sRGB have no twin in this numbering: their UNORM form.)
        128 => 61,
        129 => 49,
        130 => 29,
        132 => 67,
        133 => 85,
        169 => 71,
        170 => 72,
        171 => 74,
        172 => 75,
        173 => 77,
        174 => 78,
        175 => 80,
        176 => 81,
        177 => 83,
        178 => 84,
        179 => 95,
        180 => 96,
        181 => 98,
        182 => 99,
        _ => return None,
    }))
}

/// The `gpu` layer's format of a colour target by CB_COLOR_INFO: its FORMAT, NUMBER_TYPE and
/// COMP_SWAP fields (the released renderer's `cb_format`). None: one not drawn into here.
pub fn target_format(info: u32) -> Option<Format> {
    let (format, number, swap) = (bits(info, 2, 5), bits(info, 8, 3), bits(info, 11, 2));
    // (NUMBER_TYPE: 0 unorm, 1 snorm, 4 uint, 5 sint, 6 srgb, 7 float.)
    let f = match (format, number) {
        (1, 0 | 6) => 61,
        (1, 1) => 63,
        (1, 4) => 62,
        (1, 5) => 64,
        (2, 0) => 56,
        (2, 1) => 58,
        (2, 4) => 57,
        (2, 5) => 59,
        (2, 7) => 54,
        (3, 0 | 6) => 49,
        (3, 1) => 51,
        (3, 4) => 50,
        (3, 5) => 52,
        (4, 4) => 42,
        (4, 5) => 43,
        (4, 7) => 41,
        (5, 0) => 35,
        (5, 1) => 37,
        (5, 4) => 36,
        (5, 5) => 38,
        (5, 7) => 34,
        (6, 7) => 26,
        (9, 0) => 24,
        (9, 4) => 25,
        (10, 0) => 28,
        (10, 1) => 31,
        (10, 4) => 30,
        (10, 5) => 32,
        (10, 6) => 29,
        (11, 4) => 17,
        (11, 5) => 18,
        (11, 7) => 16,
        (12, 0) => 11,
        (12, 1) => 13,
        (12, 4) => 12,
        (12, 5) => 14,
        (12, 7) => 10,
        (14, 4) => 3,
        (14, 5) => 4,
        (14, 7) => 2,
        (16, 0) => 85,
        _ => return None,
    };
    Some(Format(match (f, swap) {
        (_, 0) => f,
        (28, 1) => 87,
        (29, 1) => 91,
        _ => return None,
    }))
}

/// A texture's swizzle (T# DST_SEL: 0 zero, 1 one, 4-7 the channels) as the layer's (0-3 the
/// channels, 4 zero, 5 one).
fn swizzle(dst_sel: u32) -> [u8; 4] {
    [0, 1, 2, 3].map(|k| match (dst_sel >> (3 * k)) & 7 {
        4 => 0,
        5 => 1,
        6 => 2,
        7 => 3,
        1 => 5,
        _ => 4,
    })
}

/// What the engine made a texture for (its maker's usage: 0 sampled, 1 a colour target, 2 a depth
/// target, 3 the display's buffers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Sampled,
    Color,
    Depth,
}

impl Kind {
    pub fn of_usage(u: u32) -> Kind {
        match u {
            0 => Kind::Sampled,
            2 => Kind::Depth,
            _ => Kind::Color,
        }
    }
}

/// How a texture is made (`Images::make`).
#[derive(Clone, Copy, Debug)]
pub struct How {
    pub kind: Kind,
    /// Programs may write it, and descriptors may read it in another format: every texture the engine
    /// makes itself, whatever it says it is for (it writes textures made to be sampled with its compute
    /// programs); not the ones it loads from files.
    pub written: bool,
    /// The memory of a depth target's stencil plane.
    pub stencil: Option<u64>,
}

/// One way to read or write an image: what tells the entries a descriptor needs from another's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Look {
    format: Format,
    /// The T#'s type, 1D as 2D.
    ty: u32,
    last_level: u32,
    first_slice: u32,
    slices: u32,
    dst_sel: u32,
    stencil: bool,
}

impl Look {
    fn of(t: &TDesc, stencil: bool) -> Option<Look> {
        let ty = match t.ty {
            8 => 9,
            12 => 13,
            9..=11 | 13 => t.ty,
            _ => return None,
        };
        let (first_slice, slices) = match ty {
            10 => (0, 1),
            9 => (t.base_array, 1),
            _ => (t.base_array, t.depth.saturating_sub(t.base_array).max(1)),
        };
        Some(Look { format: format_of(t.format)?, ty, last_level: t.last_level, first_slice, slices, dst_sel: t.dst_sel, stencil })
    }
}

/// A look's entries of the table, one a level from level 0 on.
struct Entries {
    first: u32,
    _views: Vec<View>,
    _slots: Slots,
}

/// A texture as an image, its views and its entries of the table.
pub struct Tex {
    pub image: Image,
    pub t: TDesc,
    /// Its own number: the one its maker's descriptor carries.
    pub first: u32,
    pub levels: u32,
    pub layers: u32,
    pub kind: Kind,
    /// The GPU may write it (storage views made).
    pub storage: bool,
    /// It can be drawn into (a colour or depth attachment).
    pub target: bool,
    /// The memory of its stencil plane, where it has one.
    pub stencil: Option<u64>,
    /// Its programs may write it (`How::written`).
    pub written: bool,
    /// Largest levels its image lacks: a kept frame's file textures made small (`restore`). Always 0 in
    /// the game.
    pub drop: u32,
    /// Its maker's descriptor (its number's place empty).
    words: [u32; 8],
    look: Look,
    _own: Entries,
    /// Its other looks, by what a descriptor asked for, with the first such descriptor.
    looks: Mutex<HashMap<Look, (Entries, [u32; 8])>>,
    /// Views to draw into, by (level, slice, format), made when a draw first asks.
    targets: Mutex<HashMap<(u32, u32, Format), Arc<View>>>,
}

impl Tex {
    /// A view of level `mip`, slice `slice` to draw into, as `format` (a colour target's own where
    /// None or where the image has no texels of that size), and the view's format.
    pub fn target_view(&self, mip: u32, slice: u32, format: Option<Format>) -> Result<(Arc<View>, Format), String> {
        if !self.target {
            return Err("not made to be drawn into".into());
        }
        if mip >= self.levels || slice >= self.layers.max(1) {
            return Err(format!("level {mip} slice {slice} of {} and {}", self.levels, self.layers));
        }
        let own = self.image.desc.format;
        let depth = self.kind == Kind::Depth;
        let f = format.filter(|f| !depth && self.image.desc.recast && f.bytes() == own.bytes() && self.image.gpu().supports(*f, usage::COLOR)).unwrap_or(own);
        let mut g = self.targets.lock();
        if let Some(v) = g.get(&(mip, slice, f)) {
            return Ok((v.clone(), f));
        }
        let usage = if depth { usage::DEPTH } else { usage::COLOR };
        let d = ViewDesc { kind: ViewKind::D2, format: f, mip, mips: 1, layer: slice, layers: 1, stencil: false, swizzle: gpu::IDENTITY, usage };
        let v = Arc::new(self.image.gpu().view(&self.image, &d)?);
        g.insert((mip, slice, f), v.clone());
        Ok((v, f))
    }

    /// The size of level `mip`.
    pub fn size(&self, mip: u32) -> (u32, u32) {
        ((self.t.width >> mip).max(1), (self.t.height >> mip).max(1))
    }

    /// Its texels are whole numbers (a clear takes them as such).
    pub fn whole(&self) -> bool {
        rdna::format::gfx10(self.t.format).is_some_and(|f| !f.num.is_float())
    }

    /// Whether number `n` is one of its own (its descriptor's or another look's).
    pub fn has_number(&self, n: u32) -> bool {
        self.first == n || self.looks.lock().values().any(|e| e.0.first == n)
    }

    /// Whether a descriptor `t` of its memory reads this image: the same size and texels as large, or a
    /// compressed image's blocks as texels.
    fn fits(&self, t: &TDesc) -> bool {
        let (Some(mine), Some(asked)) = (rdna::format::gfx10(self.t.format), rdna::format::gfx10(t.format)) else { return false };
        if mine.bytes() != asked.bytes() || t.three_d() != self.t.three_d() || (t.three_d() && t.depth != self.t.depth) {
            return false;
        }
        if mine.block && !asked.block { (t.width, t.height) == (self.t.width.div_ceil(4), self.t.height.div_ceil(4)) } else { (t.width, t.height) == (self.t.width, self.t.height) }
    }

    /// What makes it again (`keep`).
    pub(crate) fn keep(&self) -> crate::keep::KeptImage {
        crate::keep::KeptImage {
            t: self.words,
            kind: match self.kind {
                Kind::Sampled => 0,
                Kind::Color => 1,
                Kind::Depth => 2,
            },
            written: self.written,
            stencil: self.stencil.unwrap_or(0),
            first: self.first,
            looks: self.looks.lock().iter().map(|(l, (e, w))| (*w, l.stencil, e.first)).collect(),
        }
    }

    /// The number whose entries are what descriptor `w` says (of its stencil plane where `stencil`):
    /// its own, or another look's, made now where nothing asked for it before (at entry `at`, a kept
    /// frame's).
    fn number(&self, w: &[u32; 8], stencil: bool, at: Option<u32>) -> Result<u32, String> {
        let t = &TDesc::decode(w);
        let look = Look::of(t, stencil).ok_or_else(|| format!("type {} or format {} is not read here", t.ty, t.format))?;
        if look == self.look {
            return Ok(self.first);
        }
        let mut g = self.looks.lock();
        if let Some(e) = g.get(&look) {
            return Ok(e.0.first);
        }
        if g.len() >= 512 {
            return Err("more than 512 ways to read one image".into());
        }
        let e = entries(self.image.gpu(), &self.image, &look, self.levels, self.layers, at, self.drop)?;
        let n = e.first;
        g.insert(look, (e, renumbered(w, 0)));
        Ok(n)
    }
}

/// The entries of `look` over `image` (`levels` and `layers` of it): one for each level from 0 to the
/// look's last, with its views to be read (from that level on) and to be written (that level alone);
/// from entry `at` on where a number asks for it. `drop`: the image lacks that many of its largest
/// levels: their entries begin at the largest there is.
fn entries(gpu: &'static Gpu, image: &Image, look: &Look, levels: u32, layers: u32, at: Option<u32>, drop: u32) -> Result<Entries, String> {
    let d = &image.desc;
    let last = look.last_level.min(levels - 1);
    if look.first_slice >= layers {
        return Err(format!("slice {} of {layers}", look.first_slice));
    }
    let slices = look.slices.min(layers - look.first_slice);
    let three_d = d.kind == ImageKind::D3;
    if three_d != (look.ty == 10) {
        return Err("a 3D image read as another kind, or the other way round".into());
    }
    // (A compressed image's blocks as texels: one level and one slice a view.)
    let blocks = d.format.is_block() && !look.format.is_block();
    let depth = d.usage & usage::DEPTH != 0;
    let cube = look.ty == 11 && d.cube && look.first_slice % 6 == 0 && slices >= 6;
    let (plain, array) = match look.ty {
        10 => ((ViewKind::D3, 1), None),
        11 if cube => ((ViewKind::Cube, 6), Some((ViewKind::CubeArray, slices / 6 * 6))),
        9 => ((ViewKind::D2, 1), Some((ViewKind::D2Array, 1))),
        _ => ((ViewKind::D2, 1), Some((ViewKind::D2Array, if blocks { 1 } else { slices }))),
    };
    // To be written: in the linear twin of an sRGB format, never a depth image.
    let write = match look.format.srgb_pair() {
        Some((linear, srgb)) if srgb == look.format => linear,
        _ => look.format,
    };
    let stored = d.usage & usage::STORAGE != 0 && !depth && !look.stencil && !write.is_block() && gpu.supports(write, usage::STORAGE);
    let slots = match at {
        Some(first) => gpu.slots_at(first, last + 1)?,
        None => gpu.slots(last + 1)?,
    };
    let first = slots.first;
    let sw = swizzle(look.dst_sel);
    let mut views = Vec::new();
    let mut put: Vec<(u32, usize, bool)> = Vec::new();
    for k in 0..=last {
        let mip = k.saturating_sub(drop);
        let mips = if blocks { 1 } else { (last + 1).saturating_sub(drop + mip).max(1) };
        let v = |kind: ViewKind, format: Format, layers: u32, mips: u32, usage: u32, swizzle: [u8; 4]| ViewDesc { kind, format, mip, mips, layer: look.first_slice, layers, stencil: look.stencil, swizzle, usage };
        for (kind, n) in std::iter::once(plain).chain(array) {
            views.push(gpu.view(image, &v(kind, look.format, n, mips, usage::SAMPLED, sw))?);
            put.push((first + k, views.len() - 1, false));
        }
        if stored {
            let two = [(ViewKind::D2, 1), (ViewKind::D2Array, if blocks { 1 } else { slices })];
            for &(kind, n) in if three_d { &[(ViewKind::D3, 1)][..] } else { &two[..] } {
                views.push(gpu.view(image, &v(kind, write, n, 1, usage::STORAGE, gpu::IDENTITY))?);
                put.push((first + k, views.len() - 1, true));
            }
        }
    }
    let l: Vec<(u32, &View, bool)> = put.iter().map(|&(e, i, s)| (e, &views[i], s)).collect();
    gpu.put(&l);
    Ok(Entries { first, _views: views, _slots: slots })
}

pub struct Images {
    gpu: &'static Gpu,
    /// By the memory they stand for, the newest first (targets may share memory: the engine makes
    /// several over the same memory and uses one at a time).
    by_base: Mutex<BTreeMap<u64, Vec<Arc<Tex>>>>,
    /// Depth textures by the memory of their stencil planes, the newest first.
    by_stencil: Mutex<BTreeMap<u64, Vec<Weak<Tex>>>>,
    /// The first entries of the table, kept empty: number 0 (a descriptor nobody numbered) and the
    /// levels after it name nothing.
    _none: Option<Slots>,
    /// Images made, failed; levels uploaded, bytes; descriptors found no image for; images let go.
    pub counts: [AtomicU64; 6],
}

impl Images {
    pub fn new(gpu: &'static Gpu) -> Images {
        let none = gpu.slots(16).ok().filter(|s| s.first == 0);
        if none.is_none() {
            gpu::say(1, "images: the table's first entries were taken before: a descriptor without a number may name an image");
        }
        Images { gpu, by_base: Mutex::new(BTreeMap::new()), by_stencil: Mutex::new(BTreeMap::new()), _none: none, counts: Default::default() }
    }

    /// The image of the texture whose memory begins at `base` (the newest of those there).
    pub fn at(&self, base: u64) -> Option<Arc<Tex>> {
        self.by_base.lock().get(&base).and_then(|v| v.first().cloned())
    }

    /// Every image whose memory begins at `base`, the newest first (a stencil plane's: its depth
    /// texture).
    pub fn all_at(&self, base: u64) -> Vec<Arc<Tex>> {
        let mut v = self.by_base.lock().get(&base).cloned().unwrap_or_default();
        v.extend(self.by_stencil.lock().get(&base).into_iter().flatten().filter_map(Weak::upgrade));
        v
    }

    /// Every image, for a look at them all (diagnosis, a frame kept).
    pub fn all(&self) -> Vec<Arc<Tex>> {
        self.by_base.lock().values().flatten().cloned().collect()
    }

    /// The image at `base` of size `width` by `height` that can be drawn into as `kind` (the newest
    /// such; any there of that kind when none has the size).
    pub fn target_at(&self, base: u64, width: u32, height: u32, kind: Kind) -> Option<Arc<Tex>> {
        let g = self.by_base.lock();
        let v = g.get(&base)?;
        let fit = |x: &&Arc<Tex>| x.target && x.kind == kind;
        v.iter().filter(fit).find(|x| x.t.width == width && x.t.height == height).or_else(|| v.iter().find(fit)).cloned()
    }

    /// The number of the entries that are what descriptor `w` says, over the image made at its memory
    /// (whatever number it carries): None where no image is there, Err where the image can't be read
    /// so.
    pub fn number_for(&self, w: &[u32; 8]) -> Option<Result<u32, String>> {
        let t = TDesc::decode(w);
        if t.base == 0 {
            return None;
        }
        let there = self.by_base.lock().get(&t.base).cloned().unwrap_or_default();
        // (One that reads as constants takes any image's entries: the movie player's stand-in for a plane a movie doesn't
        // have, 1x1 over another plane's memory.)
        if let Some(x) = there.iter().find(|x| x.fits(&t)).or_else(|| there.iter().find(|x| t.constant() && !x.t.three_d())) {
            return Some(x.number(w, false, None));
        }
        // (A depth texture's stencil plane: 8-bit integers in memory of its own.)
        let planes: Vec<Arc<Tex>> = self.by_stencil.lock().get(&t.base).into_iter().flatten().filter_map(Weak::upgrade).collect();
        if let Some(x) = planes.iter().find(|x| matches!(t.format, 1 | 5) && (x.t.width, x.t.height) == (t.width, t.height)) {
            return Some(x.number(w, true, None));
        }
        self.counts[4].fetch_add(1, Relaxed);
        let near = there.first().or(planes.first())?;
        Some(Err(format!("a {}x{} texture of format {} read as {}x{} of format {}, type {}", near.t.width, near.t.height, near.t.format, t.width, t.height, t.format, t.ty)))
    }

    /// The images whose memory begins in [a, a + n) are forgotten (their memory unmapped): they go
    /// once nothing holds them, their entries with them.
    pub fn forget(&self, a: u64, n: u64) {
        let mut g = self.by_base.lock();
        let keys: Vec<u64> = g.range(a..a + n).map(|(&k, _)| k).collect();
        for k in keys {
            if let Some(v) = g.remove(&k) {
                self.counts[5].fetch_add(v.len() as u64, Relaxed);
            }
        }
        drop(g);
        self.by_stencil.lock().retain(|_, v| {
            v.retain(|x| x.strong_count() > 0);
            !v.is_empty()
        });
    }

    /// The engine gives up the texture whose descriptor is `w`: its image goes once nothing holds it
    /// (an alias's descriptor names entries of the image it was made from: that one stays).
    pub fn gone(&self, w: &[u32; 8]) {
        let (t, n) = (TDesc::decode(w), number(w));
        if n == 0 {
            return;
        }
        let mut g = self.by_base.lock();
        let Some(v) = g.get_mut(&t.base) else { return };
        let before = v.len();
        v.retain(|x| x.first != n);
        self.counts[5].fetch_add((before - v.len()) as u64, Relaxed);
        if v.is_empty() {
            g.remove(&t.base);
        }
    }

    /// The image for T# `w` (a texture the engine made, `how`), made now and cleared, beside any
    /// image of the same memory. Its number is `Tex::first`.
    pub fn make(&self, w: &[u32; 8], how: How) -> Result<Arc<Tex>, String> {
        self.make_at(w, how, None, 0)
    }

    /// A kept frame's image made again, with its numbers (`keep`; its pixels come after). `drop`: a file's
    /// texture without that many of its largest levels, where it has more and is large.
    pub fn restore(&self, k: &crate::keep::KeptImage, drop: u32) -> Result<Arc<Tex>, String> {
        let t = TDesc::decode(&k.t);
        let small = k.written || t.three_d() || t.levels() <= drop + 2 || (t.width >> drop).min(t.height >> drop) < 64;
        let drop = if small { 0 } else { drop };
        let kind = [Kind::Sampled, Kind::Color, Kind::Depth][k.kind.min(2) as usize];
        let x = self.make_at(&k.t, How { kind, written: k.written, stencil: (k.stencil != 0).then_some(k.stencil) }, Some(k.first), drop)?;
        for (w, stencil, n) in &k.looks {
            x.number(w, *stencil, Some(*n))?;
        }
        Ok(x)
    }

    fn make_at(&self, w: &[u32; 8], how: How, at: Option<u32>, drop: u32) -> Result<Arc<Tex>, String> {
        let t = TDesc::decode(w);
        let r = self.make_tex(w, &t, how, at, drop);
        self.counts[if r.is_ok() { 0 } else { 1 }].fetch_add(1, Relaxed);
        let tex = Arc::new(r?);
        {
            let mut g = self.by_base.lock();
            let v = g.entry(t.base).or_default();
            v.insert(0, tex.clone());
            // (Made again and again over the same memory: the oldest let go.)
            v.truncate(16);
        }
        if let Some(s) = tex.stencil {
            let mut g = self.by_stencil.lock();
            let v = g.entry(s).or_default();
            v.retain(|x| x.strong_count() > 0);
            v.insert(0, Arc::downgrade(&tex));
        }
        Ok(tex)
    }

    fn make_tex(&self, w: &[u32; 8], t: &TDesc, how: How, at: Option<u32>, drop: u32) -> Result<Tex, String> {
        let mut format = format_of(t.format).ok_or_else(|| format!("format {} has no image format here", t.format))?;
        if matches!(t.ty, 14 | 15) {
            return Err("multisampled textures are not made yet".into());
        }
        let (levels, layers) = (t.levels(), t.layers());
        let block = format.is_block();
        let mut use_ = usage::SAMPLED;
        let mut recast = false;
        // (A depth target: with a stencil plane as one image of both.)
        let stencil = how.stencil.filter(|_| how.kind == Kind::Depth);
        if how.kind == Kind::Depth && self.gpu.supports(format, usage::SAMPLED | usage::DEPTH) {
            use_ |= usage::DEPTH;
            if stencil.is_some() {
                format = Format(20);
            }
        } else if how.written || how.kind != Kind::Sampled {
            // (Written through views whose format can be, where its own can't: sRGB, compressed.)
            recast = true;
            let linear = format.srgb_pair().map_or(format, |p| if p.1 == format { p.0 } else { format });
            if block || self.gpu.supports(linear, usage::STORAGE) {
                use_ |= usage::STORAGE;
            }
            if how.kind == Kind::Color && !block && self.gpu.supports(format, usage::SAMPLED | usage::COLOR) {
                use_ |= usage::COLOR;
            }
        }
        let depth = use_ & usage::DEPTH != 0;
        if !self.gpu.supports(format, use_ & !usage::STORAGE) {
            return Err(format!("the device can't sample format {}", t.format));
        }
        // (A square array of six slices and more may be read as cubes later.)
        let cubes = !t.three_d() && layers >= 6 && t.width == t.height;
        let d = ImageDesc {
            kind: if t.three_d() { ImageKind::D3 } else { ImageKind::D2 },
            format,
            width: (t.width >> drop).max(1),
            height: (t.height >> drop).max(1),
            depth: if t.three_d() { t.depth.max(1) } else { 1 },
            layers,
            mips: levels - drop,
            samples: 1,
            usage: use_,
            cube: cubes && (t.cube() || how.written),
            recast,
        };
        let image = match self.gpu.image(&d) {
            Ok(i) => i,
            // (A device that can't write a compressed image's blocks: read only.)
            Err(_) if block && recast => self.gpu.image(&ImageDesc { usage: usage::SAMPLED, recast: false, ..d })?,
            Err(e) => return Err(e),
        };
        let use_ = image.desc.usage;
        let look = Look { format, last_level: levels - 1, first_slice: 0, slices: layers, ..Look::of(t, false).ok_or("a type not read here")? };
        let own = entries(self.gpu, &image, &look, levels, layers, at, drop)?;
        // (Its descriptor's look, as `Tex::number` compares: the T#'s own format.)
        let look = Look { format: format_of(t.format).unwrap_or(format), slices: if look.ty == 9 { 1 } else { layers }, ..look };
        // Into the general layout, cleared.
        let mut c = self.gpu.commands()?;
        c.image(&image, Access::Nothing, Access::CopyTo);
        c.barriers();
        // (Compressed images can't be cleared: their pixels come by upload.)
        for m in (0..levels - drop).filter(|_| !block) {
            if depth {
                c.clear_depth(&image, m, 0, layers, Some(0.0), stencil.map(|_| 0));
            } else {
                c.clear_image(&image, m, 0, layers, [0.0; 4], false);
            }
        }
        c.image(&image, Access::CopyTo, Access::All);
        self.gpu.submit(vec![c.finish()], &[], None)?;
        let target = use_ & (usage::COLOR | usage::DEPTH) != 0;
        Ok(Tex { image, t: *t, first: own.first, levels, layers, kind: how.kind, storage: use_ & usage::STORAGE != 0, target, stencil: stencil.filter(|_| depth), written: how.written, drop, words: renumbered(w, 0), look, _own: own, looks: Mutex::new(HashMap::new()), targets: Mutex::new(HashMap::new()) })
    }

    /// Level `mip` of slices [layer, layer + layers) of `tex`, as tightly packed rows of elements
    /// (texels, or 4x4 blocks of compressed formats) in `pixels`, written into its image after
    /// everything submitted before.
    pub fn upload(&self, tex: &Tex, levels: &[(u32, u32, u32, &[u8])]) -> Result<(), String> {
        let bytes: u64 = levels.iter().map(|l| l.3.len() as u64).sum();
        if bytes == 0 {
            return Ok(());
        }
        let staging = self.gpu.staging_buffer(bytes)?;
        let mut at = 0u64;
        let mut c = self.gpu.commands()?;
        c.image(&tex.image, Access::All, Access::CopyTo);
        c.barriers();
        for &(mip, layer, layers, px) in levels {
            // SAFETY: inside the staging buffer, ours and not in use.
            unsafe { std::ptr::copy_nonoverlapping(px.as_ptr(), staging.ptr().add(at as usize), px.len()) };
            let (w, h) = ((tex.t.width >> mip).max(1), (tex.t.height >> mip).max(1));
            let depth = if tex.t.three_d() { (tex.t.depth >> mip).max(1) } else { 1 };
            c.copy_to_image(&staging, at, 0, 0, &tex.image, &Region { mip, layer, layers, offset: [0, 0, 0], size: [w, h, depth] }, false);
            at += px.len() as u64;
            self.counts[2].fetch_add(1, Relaxed);
        }
        c.image(&tex.image, Access::CopyTo, Access::All);
        self.gpu.submit(vec![c.finish()], &[], None)?;
        self.counts[3].fetch_add(bytes, Relaxed);
        Ok(())
    }

    pub fn line(&self) -> String {
        let c = |i: usize| self.counts[i].load(Relaxed);
        let (live, looks) = {
            let g = self.by_base.lock();
            (g.values().map(|v| v.len()).sum::<usize>(), g.values().flatten().map(|x| x.looks.lock().len()).sum::<usize>())
        };
        format!("{} images made ({live} live, {} let go), {} refused; {looks} other ways to read them; {} descriptors that fit no image at their memory; {} levels uploaded ({} MiB)", c(0), c(5), c(1), c(4), c(2), c(3) >> 20)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_display_buffer_reads_as_the_engine_made_it() {
        // (The census's DisplayBuffer, 3840x2160 10:10:10:2.)
        let w = [0x1017f000, 0xc3200000, 0x021bc3bf, 0x91b00fac, 0, 0x00700000, 0, 0];
        let t = TDesc::decode(&w);
        assert_eq!((t.base, t.format, t.width, t.height, t.ty), (0x10_17f0_0000, 50, 3840, 2160, 9));
        assert_eq!(format_of(t.format), Some(Format(24)));
        assert_eq!(number(&w), 0);
        let n = numbered(&w, 0x1234).unwrap();
        assert_eq!(number(&n), 0x1234);
        assert_eq!(TDesc::decode(&n).format, 50);
        assert_eq!(numbered(&n, 7), None);
        // A copy of it that reads another way takes a number of its own in place of the first.
        let r = renumbered(&n, 0x5432_1);
        assert_eq!((number(&r), TDesc::decode(&r)), (0x5432_1, t));
        assert_eq!(renumbered(&r, 0), w);
        assert_eq!(swizzle(0xFAC), [0, 1, 2, 3]);
        assert_eq!(swizzle(0x249), [5, 5, 5, 5]);
    }

    /// What a descriptor reads tells its look: the slices, the levels and the format; not the level it
    /// starts at (the entry's), nor the number it carries.
    #[test]
    fn a_descriptors_look() {
        // (An array of 256 slices and 8 levels, 128x128.)
        let w = [0x10815000, 0xcae00000, 0x001fc01f, 0xd0970fac, 0x000000ff, 0x00700070, 0, 0];
        let l = |w: &[u32; 8]| Look::of(&TDesc::decode(w), false).unwrap();
        let own = l(&w);
        assert_eq!((own.ty, own.first_slice, own.slices, own.last_level), (13, 0, 256, 7));
        assert_eq!(l(&renumbered(&w, 77)), own);
        let mut m = w;
        m[3] |= 3 << 12;
        assert_eq!(l(&m), own, "the base level chooses the entry");
        // Slices 4 to 9 of it, then its fourth level alone.
        let mut s = w;
        s[4] = 4 << 16 | 9;
        assert_eq!((l(&s).first_slice, l(&s).slices), (4, 6));
        let mut one = w;
        one[3] = (one[3] & !0xFF000) | 3 << 12 | 3 << 16;
        assert_eq!(l(&one).last_level, 3);
        assert_ne!(l(&one), own);
        // A stencil plane's look is never a colour texture's.
        assert_ne!(Look::of(&TDesc::decode(&w), true).unwrap(), own);
    }

    #[test]
    fn a_colour_targets_format() {
        // RGBA8 as sRGB, and with its channels swapped; 16-bit floats; a swap nothing here draws.
        assert_eq!(target_format(10 << 2 | 6 << 8), Some(Format(29)));
        assert_eq!(target_format(10 << 2 | 1 << 11), Some(Format(87)));
        assert_eq!(target_format(12 << 2 | 7 << 8), Some(Format(10)));
        assert_eq!(target_format(12 << 2 | 7 << 8 | 1 << 11), None);
        assert_eq!(target_format(0), None);
    }
}
