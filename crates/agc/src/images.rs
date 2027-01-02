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
//!
//! **Arrays filled slice by slice.** The engine makes some arrays with hundreds of slices and gives each its memory only as a file goes into it. So does the image (`Tex::bring`,
//! `gpu::Gpu::image_in_pages`), where the device can: a slice nobody filled takes nothing and reads as zeros. (Not for every texture: spread over 64 KiB pages, 1 GiB of them was read 17 times as
//! slowly as in the driver's large ones on an RTX 4090, 400 MiB as fast, 2026-12-25, `gpu/examples/pagetime.rs`.)

use gpu::{Access, Format, Gpu, Image, ImageDesc, ImageKind, Pages, Region, Slots, View, ViewDesc, ViewKind, usage};
use parking_lot::Mutex;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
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
    /// Its slices get their memory one by one, as something is put into them.
    pub by_slices: bool,
    /// How large its image is, where that isn't what its descriptor says: a colour target that is read by shares of its size only (`image_sample`) and drawn into without a program that goes by its place in
    /// it. Views into it are smaller by as much (`Tex::scale`).
    pub real: Option<(u32, u32)>,
}

/// The books of an array whose slices get their memory one by one.
struct Slices {
    /// Whether each has memory, and whether it is in use (`Tex::bring`, `Tex::leave`).
    there: Vec<bool>,
    wanted: Vec<bool>,
    /// The memory, a step of slices each.
    pages: Vec<(std::ops::Range<u32>, Pages)>,
}

/// Slices get their memory so many at a time: the driver takes milliseconds each time it is told. Large ones (the lamps' shadows, 4 MiB each) fewer.
const SLICES: u32 = 8;
const LARGE: (u64, u32) = (4 << 20, 2);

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

/// A look's entries of the table, one a level from level 0 on, and the views of one image that stand in them. (**The entries first**: what is let go of last goes last, `gpu::Gpu::goes`.)
struct Entries {
    slots: Arc<Slots>,
    first: u32,
    views: Vec<View>,
    /// (Entry, its view, to be written.)
    put: Vec<(u32, usize, bool)>,
}

impl Entries {
    /// Puts the views of the levels below `upto` into their entries, which no work under way may be reading.
    fn stand(&self, gpu: &Gpu, upto: u32) {
        let l: Vec<(u32, &View, bool)> = self.put.iter().filter(|p| p.0 - self.first < upto).map(|&(e, i, s)| (e, &self.views[i], s)).collect();
        gpu.put(&l);
    }
}

/// A texture's other looks; the texture that took its place, once one did: what is asked of this one is that one's then.
#[derive(Default)]
struct Looks {
    all: HashMap<Look, (Entries, [u32; 8])>,
    moved: Option<Arc<Tex>>,
}

/// A texture as an image, its views and its entries of the table. (**Its entries first, its image last**: as `Entries`.)
pub struct Tex {
    own: Entries,
    /// Its other looks, by what a descriptor asked for, with the first such descriptor.
    looks: Mutex<Looks>,
    /// Views to draw into, by (level, slice, format), made when a draw first asks.
    targets: Mutex<HashMap<(u32, u32, Format), Arc<View>>>,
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
    /// Its image is packed, though its descriptor names four bytes a texel (`Images::packs`): so must its pixels be (`bc7::packed`).
    pub packed: bool,
    /// Its image's own size (`How::real`).
    pub real: Option<(u32, u32)>,
    /// Largest levels its image lacks: those of a file's texture the game hasn't loaded (`Images::grow` brings them),
    /// or that a test run leaves out.
    pub drop: u32,
    /// The smaller image this one grew from: the entries of the levels it holds are still its own.
    under: Option<Arc<Tex>>,
    /// Which slices have memory, and that memory, where it comes slice by slice.
    slices: Option<Mutex<Slices>>,
    /// Its first pixels came.
    filled: AtomicBool,
    /// Its maker's descriptor (its number's place empty).
    words: [u32; 8],
    look: Look,
    /// What goes along with it as long as anybody has it (`with`).
    beside: Mutex<Vec<Arc<dyn std::any::Any + Send + Sync>>>,
    /// The memory of each of the engine's textures this is the image of: one as a rule, more where the engine made the same one again before it gave the last one up (`Images::same`, `Images::also`).
    owners: Mutex<Vec<u64>>,
}

impl Tex {
    /// `x` lives as long as this does: whoever holds this for work of the card's holds that too.
    pub(crate) fn with(&self, x: Arc<dyn std::any::Any + Send + Sync>) {
        self.beside.lock().push(x);
    }

    /// A view of level `mip`, slice `slice` to draw into, as `format` (a colour target's own where
    /// None or where the image has no texels of that size), and the view's format.
    pub fn target_view(&self, mip: u32, slice: u32, format: Option<Format>) -> Result<(Arc<View>, Format), String> {
        if !self.target {
            return Err("not made to be drawn into".into());
        }
        if mip >= self.levels || slice >= self.layers.max(1) {
            return Err(format!("level {mip} slice {slice} of {} and {}", self.levels, self.layers));
        }
        self.bring(slice, 1)?;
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

    /// The card's memory it takes, with the smaller images it grew from.
    pub fn bytes(&self) -> u64 {
        let slices = self.slices.as_ref().map_or(0, |s| s.lock().pages.iter().map(|p| p.1.bytes()).sum());
        self.image.bytes() + slices + self.under.as_ref().map_or(0, |u| u.bytes())
    }

    /// How many of its slices have memory, where that comes slice by slice.
    pub fn slices_there(&self) -> Option<usize> {
        self.slices.as_ref().map(|s| s.lock().there.iter().filter(|x| **x).count())
    }

    /// Memory for slices [first, first + n), where it comes slice by slice. Those of a depth target, and of what programs fill bit by bit, are cleared, ahead of what is submitted from now on: what was
    /// there isn't its own.
    pub fn bring(&self, first: u32, n: u32) -> Result<(), String> {
        let Some(s) = &self.slices else { return Ok(()) };
        let mut g = s.lock();
        let each = self.image.desc.width as u64 * self.image.desc.height as u64 * self.image.desc.format.bytes() as u64;
        let step = if self.kind == Kind::Depth && each >= LARGE.0 { LARGE.1 } else { SLICES };
        let (from, to) = (first / step * step, (first + n).next_multiple_of(step).min(self.layers));
        g.wanted[first as usize..(first + n).min(self.layers) as usize].fill(true);
        let mut k = from;
        while k < to {
            let end = (k..to).find(|&j| g.there[j as usize]).unwrap_or(to);
            if end > k {
                // (Step by step, as they go again: `leave`. What programs fill bit by bit never does, and comes at once: the card stands still for each time.)
                let step = if self.storage && !self.image.desc.format.is_block() { end - k } else { step };
                for a in (k..end).step_by(step as usize) {
                    let b = (a + step).min(end);
                    let p = self.image.gpu().fill_image(&self.image, 0..self.levels, a..b)?;
                    g.pages.push((a..b, p));
                    g.there[a as usize..b as usize].fill(true);
                }
                if self.kind == Kind::Depth || self.storage && !self.image.desc.format.is_block() {
                    self.image.gpu().soon(|c| {
                        c.image(&self.image, Access::Work, Access::CopyTo);
                        c.barriers();
                        for m in 0..self.levels {
                            if self.kind == Kind::Depth { c.clear_depth(&self.image, m, k, end - k, Some(0.0), None) } else { c.clear_image(&self.image, m, k, end - k, [0.0; 4], false) }
                        }
                        c.image(&self.image, Access::CopyTo, Access::Work);
                    })?;
                }
            }
            k = end.max(k + 1);
        }
        Ok(())
    }

    /// `Images::settle`: the steps slices [first, first + n) lie in, where nothing of them is in use, have no memory any more.
    fn empty(&self, first: u32, n: u32) {
        let Some(s) = &self.slices else { return };
        let g = &mut *s.lock();
        let (there, wanted) = (&mut g.there, &g.wanted);
        g.pages.retain(|(r, _)| {
            let of = r.start as usize..r.end as usize;
            let stays = r.start >= first + n || r.end <= first || wanted[of.clone()].iter().any(|w| *w) || self.image.gpu().empty_image(&self.image, r.clone()).is_err();
            if !stays {
                there[of].fill(false);
            }
            stays
        });
    }

    /// Which of slices [first, first + n) a clear has to clear: where they get their memory one by one, those without read as zeros already (`zero`: so are they to be); else they get it now.
    pub fn to_clear(&self, first: u32, n: u32, zero: bool) -> Vec<(u32, u32)> {
        let Some(s) = &self.slices else { return vec![(first, n)] };
        if !zero && self.bring(first, n).is_ok() {
            return vec![(first, n)];
        }
        let g = s.lock();
        (first..(first + n).min(self.layers)).filter(|&k| g.there[k as usize]).map(|k| (k, 1)).collect()
    }

    /// The size of level `mip`.
    pub fn size(&self, mip: u32) -> (u32, u32) {
        let (w, h) = self.real.unwrap_or((self.t.width, self.t.height));
        ((w >> mip).max(1), (h >> mip).max(1))
    }

    /// How much smaller its image is than its descriptor says (`How::real`), across and down. None: it isn't.
    pub fn scale(&self) -> Option<(f32, f32)> {
        self.real.map(|(w, h)| (w as f32 / self.t.width as f32, h as f32 / self.t.height as f32))
    }

    /// Its texels are whole numbers (a clear takes them as such).
    pub fn whole(&self) -> bool {
        rdna::format::gfx10(self.t.format).is_some_and(|f| !f.num.is_float())
    }

    /// Whether number `n` is one of its own (its descriptor's or another look's).
    pub fn has_number(&self, n: u32) -> bool {
        self.first == n || self.looks.lock().all.values().any(|e| e.0.first == n)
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
            looks: self.looks.lock().all.iter().map(|(l, (e, w))| (*w, l.stencil, e.first)).collect(),
            drop: self.drop,
            real: self.real,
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
        if let Some(x) = g.moved.clone() {
            drop(g);
            return x.number(w, stencil, at);
        }
        if let Some(e) = g.all.get(&look) {
            return Ok(e.0.first);
        }
        if g.all.len() >= 512 {
            return Err("more than 512 ways to read one image".into());
        }
        if self.packed && packed_as(look.format).is_none() {
            return Err(format!("a packed texture as {:?}", look.format));
        }
        let gpu = self.image.gpu();
        let slots = slots(gpu, look.last_level.min(self.levels - 1) + 1, at, self.kind == Kind::Depth && !stencil)?;
        let e = entries(&self.image, &look, self.levels, self.layers, slots, self.drop, u32::MAX)?;
        e.stand(gpu, u32::MAX);
        let n = e.first;
        g.all.insert(look, (e, renumbered(w, 0)));
        Ok(n)
    }
}

const _: () = assert!(rdna::translate::native::NUMBERS_IMAGE_ENTRIES - rdna::translate::native::NUMBERS_DEPTH_FROM == gpu::HIGH_ENTRIES);

/// A row of `count` entries, from entry `at` on where a number asks for it. A `depth` image's lie at the table's upper end: a
/// program knows by that that the card compares its texels itself (`rdna::translate::native::NUMBERS_DEPTH_FROM`).
fn slots(gpu: &'static Gpu, count: u32, at: Option<u32>, depth: bool) -> Result<Arc<Slots>, String> {
    match at {
        Some(first) => gpu.slots_at(first, count),
        None if depth => gpu.slots_high(count),
        None => gpu.slots(count),
    }
    .map(Arc::new)
}

/// The entries of `look` over `image` (`levels` and `layers` of the texture) in the row `slots`: one for each level from
/// 0 to the look's last, those below `upto` here, with its views to be read (from that level on) and to be written (that
/// level alone). `drop`: the image lacks that many of its largest levels: their entries begin at the largest there is.
/// (`Entries::stand` puts them into the table.)
fn entries(image: &Image, look: &Look, levels: u32, layers: u32, slots: Arc<Slots>, drop: u32, upto: u32) -> Result<Entries, String> {
    let gpu = image.gpu();
    let d = &image.desc;
    // (A packed one, `Images::packs`: read as what it is. No other has the one format and is asked for as the other: a block is as large as four of these texels.)
    let look = &match packed_as(look.format) {
        Some(p) if d.format.is_block() => Look { format: p, ..*look },
        _ => *look,
    };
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
    let first = slots.first;
    let sw = swizzle(look.dst_sel);
    let mut views = Vec::new();
    let mut put: Vec<(u32, usize, bool)> = Vec::new();
    for k in drop.min(last)..=last.min(upto.saturating_sub(1)) {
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
    // (The levels that aren't there: the views of the largest that is.)
    let largest: Vec<_> = put.iter().filter(|p| p.0 == first + drop.min(last)).copied().collect();
    for k in 0..drop.min(last) {
        put.extend(largest.iter().map(|&(_, i, s)| (first + k, i, s)));
    }
    Ok(Entries { first, views, put, slots })
}

/// What a texture of this format is packed as (`Images::packs`): of four bytes a texel, a quarter of its memory.
fn packed_as(f: Format) -> Option<Format> {
    match f {
        Format::RGBA8 => Some(Format(98)),
        Format::RGBA8_SRGB => Some(Format(99)),
        _ => None,
    }
}

pub struct Images {
    gpu: &'static Gpu,
    /// By the memory they stand for, the newest first (targets may share memory: the engine makes
    /// several over the same memory and uses one at a time).
    by_base: Mutex<BTreeMap<u64, Vec<Arc<Tex>>>>,
    /// Targets the engine gave up lately, and when: work that came before and is recorded only now finds them here (`target_at`).
    past: Mutex<std::collections::VecDeque<(std::time::Instant, u64, Arc<Tex>)>>,
    /// Depth textures by the memory of their stencil planes, the newest first.
    by_stencil: Mutex<BTreeMap<u64, Vec<Weak<Tex>>>>,
    /// The first entries of the table, kept empty: number 0 (a descriptor nobody numbered) and the
    /// levels after it name nothing.
    _none: Option<Slots>,
    /// Images made, failed; levels uploaded, bytes; descriptors found no image for; images let go; grown, shrunk; targets found that had been given up, targets not found of their size; moved.
    pub counts: [AtomicU64; 11],
    /// Slices given up, since when (`leave`).
    leaving: Mutex<Vec<(std::time::Instant, Arc<Tex>, u32, u32)>>,
    /// How often what can be drawn into was made, replaced or let go (`version`).
    version: AtomicU64,
    /// How many of their largest levels textures from files are made without (test runs beside other
    /// programs: a quarter of the card's memory for each), 0 none.
    pub without: std::sync::atomic::AtomicU32,
    /// The most bytes one of them may take (its largest levels are left out), where the card has little memory; 0 any.
    pub most: AtomicU64,
    /// Textures from files that come with four bytes a texel are packed (`bc7`), where the card has little memory: the interface's sheets take 320 MiB as they are.
    pub packs: AtomicBool,
}

/// How many of its largest levels texture `t` is made without where `drop` are to go: none of what the card
/// writes, of volumes, of small ones. And as many as it takes for no more than `most` bytes (0: whatever it is), where that is little one of a cube of 512 texels too: what shines reflects some seventy
/// of them in a place, 2 MiB each.
fn left_out(t: &TDesc, written: bool, drop: u32, most: u64) -> u32 {
    let stays = |drop: u32| written || t.three_d() || t.levels() <= drop + 2 || (t.width >> drop).min(t.height >> drop) < 64;
    let drop = if most > 0 && t.cube() && t.width >= 512 { drop.max(1) } else { drop };
    let mut drop = if stays(drop) { 0 } else { drop };
    if let (Some(f), true) = (format_of(t.format), most > 0) {
        // (Four thirds of the largest level it has, for each slice. A block of a compressed one is 4x4 texels.)
        let each = if f.is_block() { 16 } else { 1 };
        let bytes = |d: u32| (t.width as u64 >> d) * (t.height as u64 >> d) * t.layers() as u64 * f.bytes() as u64 / each * 4 / 3;
        while bytes(drop) > most && !stays(drop + 1) {
            drop += 1;
        }
    }
    drop
}

impl Images {
    pub fn new(gpu: &'static Gpu) -> Images {
        let none = gpu.slots(16).ok().filter(|s| s.first == 0);
        if none.is_none() {
            gpu::say(1, "images: the table's first entries were taken before: a descriptor without a number may name an image");
        }
        Images { gpu, by_base: Mutex::new(BTreeMap::new()), past: Default::default(), by_stencil: Mutex::new(BTreeMap::new()), _none: none, counts: Default::default(), leaving: Default::default(), version: Default::default(), without: Default::default(), most: Default::default(), packs: Default::default() }
    }

    /// Changes whenever a target is made, replaced or let go: what `target_at` said before is right as long as this, read
    /// before it, stays.
    pub fn version(&self) -> u64 {
        self.version.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Nothing is in slices [first, first + n) of `x` any more, and the card is done with what was (the engine gives their memory back): so does the image, a little later (`settle`), step by step, where
    /// nothing else of a step is in use. Whoever keeps a view into it asks anew (`version`): what is drawn there next wants memory again. (Without that a state the recorder had kept drew a lamp's shadow
    /// into pages that were the driver's by then, and the card was lost: run 20261226-170717.)
    pub fn leave(&self, x: &Arc<Tex>, first: u32, n: u32) {
        let Some(s) = &x.slices else { return };
        s.lock().wanted[first.min(x.layers) as usize..(first + n).min(x.layers) as usize].fill(false);
        self.version.fetch_add(1, std::sync::atomic::Ordering::Release);
        self.leaving.lock().push((std::time::Instant::now(), x.clone(), first, n));
    }

    /// What was left at least `after` ago and hasn't been wanted since has no memory from now on. (The driver may take milliseconds to be told: on a thread nobody waits for.)
    pub fn settle(&self, after: std::time::Duration) {
        let l: Vec<_> = self.leaving.lock().extract_if(.., |l| l.0.elapsed() >= after).collect();
        l.iter().for_each(|(_, x, first, n)| x.empty(*first, *n));
    }

    /// (With the images held.)
    fn changed(&self, l: &[Arc<Tex>]) {
        if l.iter().any(|x| x.target) {
            self.version.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    /// The image of the texture whose memory begins at `base` (the newest of those there).
    pub fn at(&self, base: u64) -> Option<Arc<Tex>> {
        self.by_base.lock().get(&base).and_then(|v| v.first().cloned())
    }

    /// The image a descriptor of the game's names: by its number, else the newest one at its memory.
    pub fn named(&self, w: &[u32; 8]) -> Option<Arc<Tex>> {
        let (all, n) = (self.all_at(TDesc::decode(w).base), number(w));
        all.iter().find(|x| n != 0 && x.has_number(n)).or(all.first()).cloned()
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

    /// The image at `base` of size `width` by `height` that can be drawn into as `kind`: the newest such, one the engine has given up since the work asked for it, or one that is nearly
    /// as large. (Until 2026-12-24 any there, of whatever size: a character's map of blood, 512x512, was drawn into the picture's upper left corner for one frame, since the engine had
    /// given it up before a busy PC came to record that frame, and the picture's memory begins at the same place. Run 20261224-172236.)
    pub fn target_at(&self, base: u64, width: u32, height: u32, kind: Kind) -> Option<Arc<Tex>> {
        let fit = |x: &Arc<Tex>| x.target && x.kind == kind;
        let own = |x: &Arc<Tex>| fit(x) && (x.t.width, x.t.height) == (width, height);
        let v = self.by_base.lock().get(&base).cloned().unwrap_or_default();
        if let Some(x) = v.iter().find(|x| own(x)) {
            return Some(x.clone());
        }
        let past = self.past.lock().iter().rev().find(|(_, b, x)| *b == base && own(x)).map(|(t, _, x)| (t.elapsed(), x.clone()));
        if let Some((since, x)) = past {
            if self.counts[8].fetch_add(1, Relaxed) < 6 {
                gpu::say(0, &format!("images: a target at {base:#x} ({width}x{height}) is drawn into {:.1} ms after the engine gave it up", since.as_secs_f64() * 1e3));
            }
            return Some(x);
        }
        let near = |x: &&Arc<Tex>| fit(x) && x.t.width.abs_diff(width) < 64 && x.t.height.abs_diff(height) < 64;
        let x = v.iter().find(near).cloned();
        if let Some(o) = v.iter().find(|x| fit(x))
            && self.counts[9].fetch_add(1, Relaxed) < 6
        {
            gpu::say(1, &format!("images: no target of {width}x{height} at {base:#x}, one of {}x{} is there: {}", o.t.width, o.t.height, if x.is_some() { "taken" } else { "left alone" }));
        }
        x
    }

    /// What of these at `base` can be drawn into stays findable for work that came before.
    fn passed(&self, base: u64, l: impl Iterator<Item = Arc<Tex>>) {
        let now = std::time::Instant::now();
        let mut g = self.past.lock();
        g.extend(l.filter(|x| x.target).map(|x| (now, base, x)));
        while g.front().is_some_and(|p| now - p.0 > std::time::Duration::from_secs(2)) || g.len() > 256 {
            g.pop_front();
        }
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
                self.changed(&v);
                self.counts[5].fetch_add(v.len() as u64, Relaxed);
                v.iter().for_each(|x| x.owners.lock().retain(|b| *b != k));
                self.passed(k, v.into_iter());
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
        let Some(i) = v.iter().position(|x| x.first == n) else { return };
        {
            // (Another of the engine's textures over the same memory has it too: it stays.)
            let mut o = v[i].owners.lock();
            if let Some(k) = o.iter().position(|b| *b == t.base) {
                o.swap_remove(k);
            }
            if o.contains(&t.base) {
                return;
            }
        }
        self.changed(v);
        let x = v.remove(i);
        self.passed(t.base, std::iter::once(x));
        self.counts[5].fetch_add(1, Relaxed);
        if v.is_empty() {
            g.remove(&t.base);
        }
    }

    /// The image of this very texture, where one was made at this memory before and is there still, or was given up a moment ago. On the console both are the same memory laid out the same way: work
    /// that goes by the one finds what was put into the other. (Until 2026-12-27 the new one had an image of its own at once. The engine makes all its targets anew for another size of the picture, twice,
    /// and its depths come to lie where they lay before: what was still to be recorded of the frame before was drawn into the new depths, was read from the old ones, and hardly anything of the
    /// scene passed its test of depth. A few pictures of fog without a world, once in some eighty changes.)
    fn same(&self, w: &[u32; 8], t: &TDesc, how: &How) -> Option<Arc<Tex>> {
        if !how.written || how.by_slices {
            return None;
        }
        let words = renumbered(w, 0);
        let real = how.real.filter(|_| how.kind == Kind::Color && t.levels() == 1 && t.layers() == 1 && !t.three_d());
        let stencil = how.stencil.filter(|_| how.kind == Kind::Depth);
        let is = |x: &Arc<Tex>| x.words == words && x.kind == how.kind && x.written && x.slices.is_none() && x.real == real && x.stencil == stencil;
        let mut g = self.by_base.lock();
        let there = g.get(&t.base).and_then(|v| v.iter().position(is));
        let x = match there {
            Some(i) => g.get_mut(&t.base).unwrap().remove(i),
            None => {
                let mut past = self.past.lock();
                let i = past.iter().rposition(|p| p.1 == t.base && is(&p.2))?;
                past.remove(i)?.2
            }
        };
        x.owners.lock().push(t.base);
        let v = g.entry(t.base).or_default();
        v.insert(0, x.clone());
        self.changed(v);
        Some(x)
    }

    /// `x` is the image of the texture the engine made now with descriptor `w` as well, which has the same size and format at other memory: whoever still goes by the last one's descriptor sees what is
    /// put into this one. False: they aren't alike.
    pub fn also(&self, w: &[u32; 8], x: &Arc<Tex>) -> bool {
        let t = TDesc::decode(w);
        if !x.written || x.slices.is_some() || (TDesc { base: 0, ..t }) != (TDesc { base: 0, ..x.t }) {
            return false;
        }
        x.owners.lock().push(t.base);
        let mut g = self.by_base.lock();
        let v = g.entry(t.base).or_default();
        v.retain(|o| !Arc::ptr_eq(o, x));
        v.insert(0, x.clone());
        self.changed(v);
        true
    }

    /// The image for T# `w` (a texture the engine made, `how`), made now and cleared, beside any
    /// image of the same memory. Its number is `Tex::first`. `missing`: so many of its largest levels aren't loaded
    /// (a file's texture): the image is made without them, and `grow` brings them.
    pub fn make(&self, w: &[u32; 8], how: How, missing: u32) -> Result<Arc<Tex>, String> {
        let t = TDesc::decode(w);
        if let Some(x) = self.same(w, &t, &how) {
            return Ok(x);
        }
        let drop = left_out(&t, how.written, self.without.load(Relaxed), self.most.load(Relaxed)).max(missing).min(t.levels().saturating_sub(1));
        self.make_at(w, how, None, drop)
    }

    /// More of a file's texture is loaded: its levels from `drop` on, the pixels of the new ones in `levels` (as `upload`
    /// takes them). A larger image under the same numbers: the new levels' entries name it, which nothing read before
    /// (the engine's descriptors begin at a loaded level); the entries of the levels `old` holds stay with it, since work
    /// under way may be reading them, so that `old` stays too.
    pub fn grow(&self, old: &Arc<Tex>, drop: u32, levels: &[(u32, u32, u32, &[u8])]) -> Result<Arc<Tex>, String> {
        let drop = drop.max(left_out(&old.t, old.written, self.without.load(Relaxed), self.most.load(Relaxed)));
        // (Whole levels only, one after another from those it holds.)
        let whole = |m: &u32| levels.iter().filter(|l| l.0 == *m).map(|l| l.2).sum::<u32>() >= old.layers.max(1);
        let drop = (drop..old.drop).rev().take_while(whole).last().unwrap_or(old.drop);
        if drop >= old.drop || old.written || old.t.three_d() {
            self.upload(old, levels)?;
            return Ok(old.clone());
        }
        if self.gpu.replaces() {
            let tex = self.again(old, Some(drop), levels)?;
            self.counts[6].fetch_add(1, Relaxed);
            return Ok(tex);
        }
        let d = ImageDesc { width: (old.t.width >> drop).max(1), height: (old.t.height >> drop).max(1), mips: old.levels - drop, ..old.image.desc };
        let image = self.gpu.image(&d)?;
        let more = |look: &Look, e: &Entries| entries(&image, look, old.levels, old.layers, e.slots.clone(), drop, old.drop);
        let own = more(&Look { format: d.format, slices: old.layers, ..old.look }, &old.own)?;
        let looks = old.looks.lock().all.iter().map(|(l, (e, w))| Ok((*l, (more(l, e)?, *w)))).collect::<Result<HashMap<_, _>, String>>()?;
        // What the smaller one holds from it, the new levels from their pixels.
        let new: Vec<_> = levels.iter().filter(|l| (drop..old.drop).contains(&l.0)).collect();
        let staging = self.gpu.staging_buffer(new.iter().map(|l| l.3.len() as u64).sum::<u64>().max(16))?;
        let mut c = self.gpu.commands()?;
        c.image(&image, Access::Nothing, Access::CopyTo);
        c.image(&old.image, Access::Work, Access::CopyFrom);
        c.barriers();
        for m in old.drop..old.levels {
            let (w, h) = old.size(m);
            let r = |d: u32| Region { mip: m - d, layer: 0, layers: old.layers.max(1), offset: [0; 3], size: [w, h, 1] };
            c.copy_image(&old.image, &r(old.drop), &image, &r(drop));
        }
        let mut at = 0u64;
        for &&(m, layer, layers, px) in &new {
            // SAFETY: inside the staging buffer, ours and not in use.
            unsafe { std::ptr::copy_nonoverlapping(px.as_ptr(), staging.ptr().add(at as usize), px.len()) };
            let (w, h) = old.size(m);
            c.copy_to_image(&staging, at, 0, 0, &image, &Region { mip: m - drop, layer, layers, offset: [0; 3], size: [w, h, 1] }, false);
            at += px.len() as u64;
        }
        c.image(&old.image, Access::CopyFrom, Access::Work);
        c.image(&image, Access::CopyTo, Access::Work);
        self.gpu.submit(vec![c.finish()], &[], None)?;
        // (After the copies in the queue: work that reads these entries comes later still.)
        own.stand(self.gpu, old.drop);
        for (e, _) in looks.values() {
            e.stand(self.gpu, old.drop);
        }
        self.counts[2].fetch_add(new.len() as u64, Relaxed);
        self.counts[3].fetch_add(at, Relaxed);
        self.counts[6].fetch_add(1, Relaxed);
        let tex = Arc::new(Tex { image, t: old.t, first: old.first, levels: old.levels, layers: old.layers, kind: old.kind, storage: old.storage, target: old.target, stencil: old.stencil, written: old.written, packed: old.packed, real: old.real, drop, under: Some(old.clone()), slices: None, filled: AtomicBool::new(true), words: old.words, look: old.look, own, looks: Mutex::new(Looks { all: looks, moved: None }), targets: Mutex::new(HashMap::new()), beside: Mutex::default(), owners: Mutex::new(old.owners.lock().clone()) });
        self.replace(old, &tex);
        Ok(tex)
    }

    /// A file's texture in an image of its own size anew, with its levels from `drop` on: those `old` holds copied, the larger ones out of `more`. It takes the old one's place under the same
    /// numbers, for work recorded a few frames from now on, and the old one goes once nothing reads it (`gpu::Gpu::replace`). `drop` None: with those it has, unless it is another by now.
    fn again(&self, old: &Arc<Tex>, drop: Option<u32>, more: &[(u32, u32, u32, &[u8])]) -> Result<Arc<Tex>, String> {
        // (Held until the new one is there: a look asked for meanwhile is the new one's. One that was moved meanwhile, `tidy`: from where it is now.)
        let mut held = old.looks.lock();
        if let Some(x) = held.moved.clone() {
            std::mem::drop(held);
            return if drop.is_some() { self.again(&x, drop, more) } else { Ok(x) };
        }
        let drop = drop.unwrap_or(old.drop);
        let d = ImageDesc { width: (old.t.width >> drop).max(1), height: (old.t.height >> drop).max(1), mips: old.levels - drop, ..old.image.desc };
        let image = self.gpu.image(&d)?;
        let all = |look: &Look, e: &Entries| entries(&image, look, old.levels, old.layers, e.slots.clone(), drop, u32::MAX);
        let own = all(&Look { format: d.format, slices: old.layers, ..old.look }, &old.own)?;
        let looks = held.all.iter().map(|(l, (e, w))| Ok((*l, (all(l, e)?, *w)))).collect::<Result<HashMap<_, _>, String>>()?;
        let new: Vec<_> = more.iter().filter(|l| (drop..old.drop).contains(&l.0)).collect();
        let staging = self.staged(&new)?;
        let at: u64 = new.iter().map(|l| l.3.len() as u64).sum();
        self.gpu.soon(|c| {
            c.image(&image, Access::Nothing, Access::CopyTo);
            c.image(&old.image, Access::Work, Access::CopyFrom);
            c.barriers();
            for m in drop.max(old.drop)..old.levels {
                let (w, h) = old.size(m);
                let r = |d: u32| Region { mip: m - d, layer: 0, layers: old.layers.max(1), offset: [0; 3], size: [w, h, 1] };
                c.copy_image(&old.image, &r(old.drop), &image, &r(drop));
            }
            let mut at = 0u64;
            for &&(m, layer, layers, px) in &new {
                let (w, h) = old.size(m);
                c.copy_to_image(&staging, at, 0, 0, &image, &Region { mip: m - drop, layer, layers, offset: [0; 3], size: [w, h, 1] }, false);
                at += px.len() as u64;
            }
            c.image(&old.image, Access::CopyFrom, Access::Work);
            c.image(&image, Access::CopyTo, Access::Work);
        })?;
        self.counts[2].fetch_add(new.len() as u64, Relaxed);
        self.counts[3].fetch_add(at, Relaxed);
        let tex = Arc::new(Tex {
            image,
            t: old.t,
            first: old.first,
            levels: old.levels,
            layers: old.layers,
            kind: old.kind,
            storage: old.storage,
            target: old.target,
            stencil: old.stencil,
            written: old.written,
            packed: old.packed,
            real: old.real,
            drop,
            under: None,
            slices: None,
            filled: AtomicBool::new(true),
            words: old.words,
            look: old.look,
            own,
            looks: Mutex::new(Looks { all: looks, moved: None }),
            targets: Mutex::new(HashMap::new()),
            beside: Mutex::default(),
            owners: Mutex::new(old.owners.lock().clone()),
        });
        // (After the copies in the queue: work that finds the new entries comes later still.)
        {
            let g = tex.looks.lock();
            let puts: Vec<(u32, &View, bool)> = std::iter::once(&tex.own).chain(g.all.values().map(|e| &e.0)).flat_map(|e| e.put.iter().map(|&(k, i, s)| (k, &e.views[i], s))).collect();
            self.gpu.replace(&puts, tex.clone(), old.clone());
        }
        self.replace(old, &tex);
        held.moved = Some(tex.clone());
        Ok(tex)
    }

    /// The pixels of these levels one after another where the card can copy from.
    fn staged(&self, l: &[&(u32, u32, u32, &[u8])]) -> Result<gpu::Buffer, String> {
        let b = self.gpu.staging_buffer(l.iter().map(|l| l.3.len() as u64).sum::<u64>().max(16))?;
        let mut at = 0;
        for l in l {
            // SAFETY: inside the buffer, ours and not in use.
            unsafe { std::ptr::copy_nonoverlapping(l.3.as_ptr(), b.ptr().add(at), l.3.len()) };
            at += l.3.len();
        }
        Ok(b)
    }

    /// Where the card's memory is nearly full: the textures of the block that has the least in it are made again in the holes of others, and the block goes back to the system. Some every now and
    /// then, on a thread nobody waits for. How many, and their bytes.
    pub fn tidy(&self) -> Option<(usize, u64)> {
        if !self.gpu.replaces() || !self.gpu.tight() {
            return None;
        }
        let (block, n) = self.gpu.closing()?;
        let l: Vec<Arc<Tex>> = self.all().into_iter().filter(|x| x.image.block() == Some(block)).collect();
        // (Something else lies in it, or one that can't be made again so: it stays.)
        let there: u64 = l.iter().map(|x| x.image.bytes()).sum();
        let can = |x: &Arc<Tex>| x.filled.load(Relaxed) && !x.written && !x.target && x.slices.is_none() && x.under.is_none() && !x.t.three_d();
        if there < n || !l.iter().all(can) || l.iter().any(|x| self.again(x, None, &[]).is_err()) {
            self.gpu.keep_block(block);
            return None;
        }
        self.counts[10].fetch_add(l.len() as u64, Relaxed);
        Some((l.len(), there))
    }

    /// Textures from files do without their `drop` largest levels from now on (`without`), those that are there as well. How many gave some up.
    pub fn lessen(&self, drop: u32) -> usize {
        self.without.store(drop, Relaxed);
        let most = self.most.load(Relaxed);
        let file = |x: &Arc<Tex>| x.filled.load(Relaxed) && !x.written && !x.target && x.slices.is_none() && !x.t.three_d();
        self.all().into_iter().filter(file).filter(|x| {
            let to = left_out(&x.t, false, drop, most);
            to > x.drop && self.shrink(x, to).drop > x.drop
        }).count()
    }

    /// The engine lets go of a file texture's largest levels: those from `drop` on stay, and nothing reads the others any
    /// more. The image goes back to the smaller one it grew from, as long as that holds them all.
    pub fn shrink(&self, tex: &Arc<Tex>, drop: u32) -> Arc<Tex> {
        if self.gpu.replaces() && drop > tex.drop && drop < tex.levels && !tex.written && !tex.t.three_d() {
            // (Where the card has no room for the smaller one beside it, it stays as it is.)
            return match self.again(tex, Some(drop), &[]) {
                Ok(x) => {
                    self.counts[7].fetch_add(1, Relaxed);
                    x
                }
                Err(_) => tex.clone(),
            };
        }
        let mut x = tex.clone();
        while let Some(u) = x.under.clone().filter(|u| u.drop <= drop) {
            {
                let (mine, its) = (x.looks.lock(), u.looks.lock());
                // (A way to read it that came since has its entries here alone.)
                if mine.all.keys().any(|l| !its.all.contains_key(l)) {
                    break;
                }
                u.own.stand(self.gpu, u.drop);
                for (e, _) in its.all.values() {
                    e.stand(self.gpu, u.drop);
                }
            }
            self.counts[7].fetch_add(1, Relaxed);
            x = u;
        }
        if !Arc::ptr_eq(&x, tex) {
            self.replace(tex, &x);
        }
        x
    }

    /// `new` takes the place of `old` among the images of its memory.
    fn replace(&self, old: &Arc<Tex>, new: &Arc<Tex>) {
        if let Some(x) = self.by_base.lock().get_mut(&old.t.base).and_then(|v| v.iter_mut().find(|x| Arc::ptr_eq(x, old))) {
            *x = new.clone();
            self.changed(std::slice::from_ref(new));
        }
    }

    /// A kept frame's image made again, with its numbers (`keep`; its pixels come after). `drop`: a file's
    /// texture without that many of its largest levels, where it has more and is large.
    pub fn restore(&self, k: &crate::keep::KeptImage, drop: u32) -> Result<Arc<Tex>, String> {
        let drop = left_out(&TDesc::decode(&k.t), k.written, drop, 0).max(k.drop);
        let kind = [Kind::Sampled, Kind::Color, Kind::Depth][k.kind.min(2) as usize];
        let x = self.make_at(&k.t, How { kind, written: k.written, stencil: (k.stencil != 0).then_some(k.stencil), by_slices: false, real: k.real }, Some(k.first), drop)?;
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
            self.changed(v);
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
        let packed = packed_as(format).filter(|p| {
            // (Pictures: large and with one level. The smaller ones with four bytes a texel hold numbers, noise or directions, which come out coarser.)
            let picture = levels == 1 && t.width as u64 * t.height as u64 >= 1 << 21;
            picture && self.packs.load(Relaxed) && how.kind == Kind::Sampled && !how.written && !t.three_d() && self.gpu.supports(*p, usage::SAMPLED)
        });
        format = packed.unwrap_or(format);
        let packed = packed.is_some();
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
        let real = how.real.filter(|_| how.kind == Kind::Color && levels == 1 && layers == 1 && !t.three_d());
        let (wide, high) = real.unwrap_or((t.width, t.height));
        if !self.gpu.supports(format, use_ & !usage::STORAGE) {
            return Err(format!("the device can't sample format {}", t.format));
        }
        // (A square array of six slices and more may be read as cubes later.)
        let cubes = !t.three_d() && layers >= 6 && t.width == t.height;
        let d = ImageDesc {
            kind: if t.three_d() { ImageKind::D3 } else { ImageKind::D2 },
            format,
            width: (wide >> drop).max(1),
            height: (high >> drop).max(1),
            depth: if t.three_d() { t.depth.max(1) } else { 1 },
            layers,
            mips: levels - drop,
            samples: 1,
            usage: use_,
            cube: cubes && (t.cube() || how.written),
            recast,
        };
        // (Not of small ones: each slice's smallest levels take pages of their own.)
        let by_slices = how.by_slices && (how.kind == Kind::Sampled || depth && stencil.is_none()) && layers > SLICES && t.width.min(t.height) >> drop >= if levels == 1 { 256 } else { 512 };
        let less = |e| if depth { Err(e) } else { self.gpu.image_in_pages(&ImageDesc { usage: usage::SAMPLED, recast: false, ..d }) };
        let in_pages = by_slices.then(|| self.gpu.image_in_pages(&d).or_else(less)).and_then(|r| {
            // (Not on this device, or not wanted on it: all slices at once.)
            r.inspect_err(|e| if self.gpu.has_pages() { gpu::say(0, &format!("images: an array of {layers} slices whole: {e}")) }).ok()
        });
        if by_slices && in_pages.is_none() && !depth {
            // (And where the card has little memory without the largest levels of so many pictures.)
            let less = left_out(t, false, drop, self.most.load(Relaxed));
            if less > drop {
                return self.make_tex(w, t, How { by_slices: false, ..how }, at, less);
            }
        }
        let slices = in_pages.as_ref().map(|_| Mutex::new(Slices { there: vec![false; layers as usize], wanted: vec![false; layers as usize], pages: Vec::new() }));
        let image = match in_pages.map_or_else(|| self.gpu.image(&d), Ok) {
            Ok(i) => i,
            // (A device that can't write a compressed image's blocks: read only.)
            Err(_) if block && recast => self.gpu.image(&ImageDesc { usage: usage::SAMPLED, recast: false, ..d })?,
            Err(e) => return Err(e),
        };
        let use_ = image.desc.usage;
        let look = Look { format, last_level: levels - 1, first_slice: 0, slices: layers, ..Look::of(t, false).ok_or("a type not read here")? };
        let own = entries(&image, &look, levels, layers, slots(self.gpu, levels, at, depth)?, drop, u32::MAX)?;
        // (Its descriptor's look, as `Tex::number` compares: the T#'s own format.)
        let look = Look { format: format_of(t.format).unwrap_or(format), slices: if look.ty == 9 { 1 } else { layers }, ..look };
        // Into the general layout, cleared.
        self.gpu.soon(|c| {
            c.image(&image, Access::Nothing, Access::CopyTo);
            c.barriers();
            // (Compressed images can't be cleared: their pixels come by upload.)
            for m in (0..levels - drop).filter(|_| !block && slices.is_none()) {
                if depth {
                    c.clear_depth(&image, m, 0, layers, Some(0.0), stencil.map(|_| 0));
                } else {
                    c.clear_image(&image, m, 0, layers, [0.0; 4], false);
                }
            }
            c.image(&image, Access::CopyTo, Access::Work);
        })?;
        own.stand(self.gpu, u32::MAX);
        let target = use_ & (usage::COLOR | usage::DEPTH) != 0;
        Ok(Tex { image, t: *t, first: own.first, levels, layers, kind: how.kind, storage: use_ & usage::STORAGE != 0, target, stencil: stencil.filter(|_| depth), written: how.written, packed, real, drop, under: None, slices, filled: AtomicBool::new(false), words: renumbered(w, 0), look, own, looks: Mutex::default(), targets: Mutex::new(HashMap::new()), beside: Mutex::default(), owners: Mutex::new(vec![t.base]) })
    }

    /// Level `mip` of slices [layer, layer + layers) of `tex`, as tightly packed rows of elements
    /// (texels, or 4x4 blocks of compressed formats) in `pixels`, written into its image after
    /// everything submitted before.
    pub fn upload(&self, tex: &Tex, levels: &[(u32, u32, u32, &[u8])]) -> Result<(), String> {
        // (A file's texture may be moving, `tidy`: then where it goes, and not while it goes.)
        let held = (!tex.written).then(|| tex.looks.lock());
        if let Some(x) = held.as_ref().and_then(|h| h.moved.clone()) {
            drop(held);
            return self.upload(&x, levels);
        }
        tex.filled.store(true, Relaxed);
        // (Not those the image was made without.)
        let bytes: u64 = levels.iter().filter(|l| l.0 >= tex.drop).map(|l| l.3.len() as u64).sum();
        if bytes == 0 {
            return Ok(());
        }
        for l in levels {
            tex.bring(l.1, l.2)?;
        }
        let new: Vec<_> = levels.iter().filter(|l| l.0 >= tex.drop).collect();
        let staging = self.staged(&new)?;
        self.gpu.soon(|c| {
            let mut at = 0u64;
            c.image(&tex.image, Access::Work, Access::CopyTo);
            c.barriers();
            for &&(mip, layer, layers, px) in &new {
                let (w, h) = ((tex.t.width >> mip).max(1), (tex.t.height >> mip).max(1));
                let depth = if tex.t.three_d() { (tex.t.depth >> mip).max(1) } else { 1 };
                c.copy_to_image(&staging, at, 0, 0, &tex.image, &Region { mip: mip - tex.drop, layer, layers, offset: [0, 0, 0], size: [w, h, depth] }, false);
                at += px.len() as u64;
            }
            c.image(&tex.image, Access::CopyTo, Access::Work);
        })?;
        self.counts[2].fetch_add(new.len() as u64, Relaxed);
        self.counts[3].fetch_add(bytes, Relaxed);
        Ok(())
    }

    /// The images that aren't files' by what they are (size, slices, levels, format), the most memory first: how many, MiB, and the memory they lie at (how many places: the engine lays several
    /// over one another, each has an image of its own here).
    pub fn largest(&self, most: usize) -> Vec<String> {
        type What = (u32, u32, u32, u32, u32, u32);
        let mut l: HashMap<What, (usize, u64, std::collections::HashSet<u64>, Option<usize>)> = HashMap::new();
        for x in self.all().iter().filter(|x| x.written || x.target) {
            let d = &x.image.desc;
            let e = l.entry((d.width, d.height, d.depth, d.layers, d.mips, x.t.format as u32)).or_default();
            e.0 += 1;
            e.1 += x.bytes();
            e.2.insert(x.t.base);
            // (Those that have memory, or were drawn into.)
            let drawn = || (x.layers > 1 && x.target).then(|| x.targets.lock().keys().map(|k| k.1).collect::<std::collections::HashSet<_>>().len());
            e.3 = x.slices_there().or_else(drawn).map(|n| n + e.3.unwrap_or(0)).or(e.3);
        }
        let mut l: Vec<_> = l.into_iter().collect();
        l.sort_by_key(|x| std::cmp::Reverse(x.1.1));
        l.iter()
            .take(most)
            .map(|((w, h, d, layers, mips, f), (n, bytes, places, there))| {
                let deep = if *d > 1 { format!("x{d}") } else if *layers > 1 { format!(" {layers} slices") } else { String::new() };
                let there = there.map_or(String::new(), |k| format!(" ({k} slices used)"));
                format!("{w}x{h}{deep}, {mips} levels, format {f}: {n} at {} places, {:.0} MiB{there}", places.len(), *bytes as f64 / 1048576.0)
            })
            .collect()
    }

    /// The files' textures by the longer side they have here (their largest levels may be missing): how many, MiB.
    pub fn files(&self) -> String {
        let mut l = std::collections::BTreeMap::<u32, (u32, u64)>::new();
        for x in self.all().iter().filter(|x| !x.written && !x.target) {
            let e = l.entry(x.image.desc.width.max(x.image.desc.height)).or_default();
            *e = (e.0 + 1, e.1 + x.bytes());
        }
        l.iter().rev().map(|(w, (n, b))| format!("{w}: {n} with {} MiB", b >> 20)).collect::<Vec<_>>().join(", ")
    }

    /// The files' textures that hold the most, `n` kinds of them: as large as they are now, of how large, format, levels, slices, how many and their bytes, and where one lies.
    pub fn kinds(&self, n: usize) -> Vec<String> {
        let mut l = std::collections::BTreeMap::<(u32, u32, u32, u32, u16, u32, u32), (u32, u64, u64)>::new();
        for x in self.all().iter().filter(|x| !x.written && !x.target) {
            let (d, t) = (&x.image.desc, &x.t);
            let e = l.entry((d.width, d.height, t.width, t.height, t.format, x.levels, x.layers)).or_default();
            *e = (e.0 + 1, e.1 + x.bytes(), t.base);
        }
        let mut l: Vec<_> = l.into_iter().collect();
        l.sort_by_key(|x| std::cmp::Reverse(x.1.1));
        l.iter().take(n).map(|((w, h, ow, oh, f, m, s), (k, b, at))| format!("{w}x{h} of {ow}x{oh}, format {f}, {m} levels, {s} slices: {k} with {} MiB, one at {at:#x}", b >> 20)).collect()
    }

    pub fn line(&self) -> String {
        let c = |i: usize| self.counts[i].load(Relaxed);
        let (mut live, mut looks, mut bytes) = (0, 0, [0u64; 2]);
        for x in self.all() {
            live += 1;
            looks += x.looks.lock().all.len();
            bytes[(x.written || x.target) as usize] += x.bytes();
        }
        format!(
            "{} images made ({live} live: {} MiB of files' textures, {} MiB of others; {} let go), {} refused; {} grown as more of them came, {} shrunk, {} moved; {looks} other ways to read them; {} descriptors that fit no image at their memory; {} levels uploaded ({} MiB)",
            c(0), bytes[0] >> 20, bytes[1] >> 20, c(5), c(1), c(6), c(7), c(10), c(4), c(2), c(3) >> 20
        )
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
    fn a_texture_too_large_for_a_small_card_does_without_its_largest_levels() {
        // (4096x4096 in BC7, 15 slices with all levels: 320 MiB; a 2048 one of its own: 5.3.)
        let t = |width: u32, height: u32, slices: u32, levels: u32| {
            let mut w = [0u32; 8];
            w[1] = 182 << 20 | ((width - 1) & 3) << 30;
            w[2] = (width - 1) >> 2 | (height - 1) << 14;
            w[3] = 0xFAC | (levels - 1) << 16 | 13 << 28;
            w[4] = slices - 1;
            TDesc::decode(&w)
        };
        let large = t(4096, 4096, 15, 13);
        assert_eq!((large.width, large.height, large.layers(), large.levels()), (4096, 4096, 15, 13));
        assert!(format_of(large.format).is_some_and(|f| f.is_block() && f.bytes() == 16));
        assert_eq!([0, 400 << 20, 96 << 20, 48 << 20].map(|most| left_out(&large, false, 0, most)), [0, 0, 1, 2]);
        assert_eq!((left_out(&t(2048, 2048, 1, 12), false, 0, 96 << 20), left_out(&t(2048, 2048, 1, 12), false, 1, 96 << 20)), (0, 1));
        // (A reflection's cube loses one where the card has little memory, a small one doesn't.)
        let cube = |side: u32, levels: u32| TDesc { ty: 11, ..t(side, side, 6, levels) };
        assert_eq!([(512, 7, 96), (512, 7, 0), (256, 6, 96)].map(|(side, levels, most)| left_out(&cube(side, levels), false, 0, most << 20)), [1, 0, 0]);
        // What the card writes and what has one level stay whole.
        assert_eq!((left_out(&large, true, 0, 96 << 20), left_out(&t(4096, 4096, 15, 1), false, 0, 96 << 20)), (0, 0));
    }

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
