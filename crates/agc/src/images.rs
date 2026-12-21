//! The game's textures as native images (docs/native/PLAN.md section 3, docs/native/DESCRIPTORS.md).
//!
//! A texture becomes an image of the `gpu` layer when the engine makes it, with one entry of the one
//! table per level: entry `first + k` holds level k (sampled: a plain view of levels k and up and an
//! array view of them; storage: level k alone, plain and as an array). The texture's number, `first`,
//! goes into its descriptor (T# word 1 bits 0-19, never set by the game), so every copy the engine
//! makes carries it and translated programs find the image by it (`rdna::translate::Spec::numbers`:
//! the number plus the T#'s base level, plus the instruction's level).
//!
//! Pixels the engine loads from files arrive in its memory tiled as the console's GPU lays them
//! out; the caller detiles them and hands each level here (`upload`). Images the GPU writes start
//! cleared.

use gpu::{Access, Format, Gpu, Image, ImageDesc, ImageKind, Region, Slots, View, ViewDesc, ViewKind, usage};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// A T#'s fields (RDNA 2), as the renderer reads them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TDesc {
    pub base: u64,
    pub format: u16,
    pub width: u32,
    pub height: u32,
    /// Depth (3D) or slices (arrays, cubes: six a cube).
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

/// A texture as an image, its views and its entries of the table.
pub struct Tex {
    pub image: Image,
    pub t: TDesc,
    pub first: u32,
    pub levels: u32,
    pub layers: u32,
    pub kind: Kind,
    /// The GPU may write it (storage views made).
    pub storage: bool,
    /// It can be drawn into (a colour or depth attachment).
    pub target: bool,
    _views: Vec<View>,
    _slots: Slots,
    /// Views to draw into, by (level, slice), made when a draw first asks.
    targets: Mutex<std::collections::HashMap<(u32, u32), Arc<View>>>,
}

impl Tex {
    /// A view of level `mip`, slice `slice` to draw into.
    pub fn target_view(&self, mip: u32, slice: u32) -> Result<Arc<View>, String> {
        if !self.target {
            return Err("not made to be drawn into".into());
        }
        if mip >= self.levels || slice >= self.layers.max(1) {
            return Err(format!("level {mip} slice {slice} of {} and {}", self.levels, self.layers));
        }
        let mut g = self.targets.lock();
        if let Some(v) = g.get(&(mip, slice)) {
            return Ok(v.clone());
        }
        let usage = if self.kind == Kind::Depth { usage::DEPTH } else { usage::COLOR };
        let d = ViewDesc { kind: ViewKind::D2, format: self.image.desc.format, mip, mips: 1, layer: slice, layers: 1, stencil: false, swizzle: gpu::IDENTITY, usage };
        let v = Arc::new(self.image.gpu().view(&self.image, &d)?);
        g.insert((mip, slice), v.clone());
        Ok(v)
    }

    /// The size of level `mip`.
    pub fn size(&self, mip: u32) -> (u32, u32) {
        ((self.t.width >> mip).max(1), (self.t.height >> mip).max(1))
    }
}

pub struct Images {
    gpu: &'static Gpu,
    /// By the memory they stand for, the newest first (targets may share memory: the engine makes
    /// several over the same memory and uses one at a time).
    by_base: Mutex<BTreeMap<u64, Vec<Arc<Tex>>>>,
    /// Images made, failed; levels uploaded, bytes.
    pub counts: [AtomicU64; 4],
}

impl Images {
    pub fn new(gpu: &'static Gpu) -> Images {
        Images { gpu, by_base: Mutex::new(BTreeMap::new()), counts: Default::default() }
    }

    /// The image of the texture whose memory begins at `base` (the newest of those there).
    pub fn at(&self, base: u64) -> Option<Arc<Tex>> {
        self.by_base.lock().get(&base).and_then(|v| v.first().cloned())
    }

    /// Every image whose memory begins at `base`, the newest first.
    pub fn all_at(&self, base: u64) -> Vec<Arc<Tex>> {
        self.by_base.lock().get(&base).cloned().unwrap_or_default()
    }

    /// The image at `base` of size `width` by `height` that can be drawn into as `kind` (the newest
    /// such; any there of that kind when none has the size).
    pub fn target_at(&self, base: u64, width: u32, height: u32, kind: Kind) -> Option<Arc<Tex>> {
        let g = self.by_base.lock();
        let v = g.get(&base)?;
        let fit = |x: &&Arc<Tex>| x.target && x.kind == kind;
        v.iter().filter(fit).find(|x| x.t.width == width && x.t.height == height).or_else(|| v.iter().find(fit)).cloned()
    }

    /// The images whose memory begins in [a, a + n) are forgotten (their memory unmapped): they go
    /// once nothing holds them, their entries with them.
    pub fn forget(&self, a: u64, n: u64) {
        let mut g = self.by_base.lock();
        let keys: Vec<u64> = g.range(a..a + n).map(|(&k, _)| k).collect();
        for k in keys {
            g.remove(&k);
        }
    }

    /// The image for T# `w` (a texture the engine made for `kind`), made now and cleared, beside any
    /// image of the same memory. Its number is `Tex::first`.
    pub fn make(&self, w: &[u32; 8], kind: Kind) -> Result<Arc<Tex>, String> {
        let t = TDesc::decode(w);
        let r = self.make_tex(&t, kind);
        self.counts[if r.is_ok() { 0 } else { 1 }].fetch_add(1, Relaxed);
        let tex = Arc::new(r?);
        let mut g = self.by_base.lock();
        let v = g.entry(t.base).or_default();
        v.insert(0, tex.clone());
        // (Made again and again over the same memory: the oldest let go.)
        v.truncate(16);
        Ok(tex)
    }

    fn make_tex(&self, t: &TDesc, kind: Kind) -> Result<Tex, String> {
        let written = kind != Kind::Sampled;
        let format = format_of(t.format).ok_or_else(|| format!("format {} has no image format here", t.format))?;
        if matches!(t.ty, 14 | 15) {
            return Err("multisampled textures are not made yet".into());
        }
        let (levels, layers) = (t.levels(), t.layers());
        let block = rdna::format::gfx10(t.format).is_some_and(|f| f.block);
        let mut use_ = usage::SAMPLED;
        if kind == Kind::Depth && self.gpu.supports(format, usage::SAMPLED | usage::DEPTH) {
            use_ |= usage::DEPTH;
        } else if written && !block {
            for u in [usage::STORAGE, usage::COLOR] {
                if self.gpu.supports(format, use_ | u) {
                    use_ |= u;
                }
            }
        }
        let depth = use_ & usage::DEPTH != 0;
        if !self.gpu.supports(format, use_) {
            return Err(format!("the device can't sample format {}", t.format));
        }
        let d = ImageDesc {
            kind: if t.three_d() { ImageKind::D3 } else { ImageKind::D2 },
            format,
            width: t.width,
            height: t.height,
            depth: if t.three_d() { t.depth.max(1) } else { 1 },
            layers,
            mips: levels,
            samples: 1,
            usage: use_,
            cube: t.cube() && layers % 6 == 0,
        };
        let image = self.gpu.image(&d)?;
        let slots = self.gpu.slots(levels)?;
        let first = slots.first;
        let sw = swizzle(t.dst_sel);
        let (plain, array) = if t.three_d() {
            (ViewKind::D3, None)
        } else if d.cube {
            (ViewKind::Cube, Some(ViewKind::CubeArray))
        } else {
            (ViewKind::D2, Some(ViewKind::D2Array))
        };
        let mut views = Vec::new();
        let mut put: Vec<(u32, usize, bool)> = Vec::new();
        for k in 0..levels {
            let v = |kind: ViewKind, layers: u32, mips: u32, usage: u32, swizzle: [u8; 4]| ViewDesc { kind, format, mip: k, mips, layer: 0, layers, stencil: false, swizzle, usage };
            // (Sampled: a plain view of the first slice, or the first cube, and one of all slices.)
            let plain_layers = if d.cube { 6 } else { 1 };
            views.push(self.gpu.view(&image, &v(plain, plain_layers, levels - k, usage::SAMPLED, sw))?);
            put.push((first + k, views.len() - 1, false));
            if let Some(a) = array {
                views.push(self.gpu.view(&image, &v(a, layers, levels - k, usage::SAMPLED, sw))?);
                put.push((first + k, views.len() - 1, false));
            }
            if use_ & usage::STORAGE != 0 {
                let (sp, sa) = if t.three_d() { (ViewKind::D3, None) } else { (ViewKind::D2, Some(ViewKind::D2Array)) };
                views.push(self.gpu.view(&image, &v(sp, 1, 1, usage::STORAGE, gpu::IDENTITY))?);
                put.push((first + k, views.len() - 1, true));
                if let Some(a) = sa {
                    views.push(self.gpu.view(&image, &v(a, layers, 1, usage::STORAGE, gpu::IDENTITY))?);
                    put.push((first + k, views.len() - 1, true));
                }
            }
        }
        let l: Vec<(u32, &View, bool)> = put.iter().map(|&(e, i, s)| (e, &views[i], s)).collect();
        self.gpu.put(&l);
        // Into the general layout, cleared.
        let mut c = self.gpu.commands()?;
        c.image(&image, Access::Nothing, Access::CopyTo);
        c.barriers();
        // (Compressed images can't be cleared: their pixels come by upload.)
        for m in (0..levels).filter(|_| !block) {
            if depth {
                c.clear_depth(&image, m, 0, layers, Some(0.0), None);
            } else {
                c.clear_image(&image, m, 0, layers, [0.0; 4], false);
            }
        }
        c.image(&image, Access::CopyTo, Access::All);
        self.gpu.submit(vec![c.finish()], &[], None)?;
        let target = use_ & (usage::COLOR | usage::DEPTH) != 0;
        Ok(Tex { image, t: *t, first, levels, layers, kind, storage: use_ & usage::STORAGE != 0, target, _views: views, _slots: slots, targets: Mutex::new(Default::default()) })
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
        let live: usize = self.by_base.lock().values().map(|v| v.len()).sum();
        format!("{} images made ({} live), {} refused; {} levels uploaded ({} MiB)", c(0), live, c(1), c(2), c(3) >> 20)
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
        assert_eq!(swizzle(0xFAC), [0, 1, 2, 3]);
    }
}
