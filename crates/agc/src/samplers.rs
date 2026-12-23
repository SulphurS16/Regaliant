//! The game's samplers as native ones (docs/native/DESCRIPTORS.md): an S#'s words read as RDNA 2
//! defines them, and the number its maker writes into it (word 3 bits 0-11, never set by the game),
//! by which translated programs find the sampler in the one table
//! (`rdna::translate::native::SAMPLER_VARIANTS` entries a number: as it is, with depth comparison,
//! without the upscalers' texture bias, and both).
//!
//! The engine makes the same few again and again (a table of twenty at its start, the materials' each
//! frame, with the settings' anisotropy and the level bias of the resolution it draws at): the same
//! words get the same number.

use gpu::{Compare, Filter, Gpu, SamplerDesc, Wrap};
use parking_lot::Mutex;
use rdna::translate::native::{NUMBERS_SAMPLER_ENTRIES, SAMPLER_NUMBER_MASK, SAMPLER_VARIANTS};
use std::collections::HashMap;

/// An S# as a sampler of the `gpu` layer; `compare`: for the instructions that compare depth.
pub fn describe(s: &[u32; 4], compare: bool) -> SamplerDesc {
    let b = |w: usize, at: u32, n: u32| (s[w] >> at) & ((1 << n) - 1);
    let wrap = |m: u32| match m {
        0 => Wrap::Repeat,
        1 => Wrap::Mirror,
        2 => Wrap::Clamp,
        4 | 6 => Wrap::Border,
        _ => Wrap::MirrorOnce,
    };
    // (Filters: 0 nearest, 1 linear, 2 and 3 the same with anisotropy. Between levels: 0 none, 1 nearest, 2 linear.)
    let filter = |m: u32| if m & 1 != 0 { Filter::Linear } else { Filter::Nearest };
    let (mag, min, mip) = (b(2, 20, 2), b(2, 22, 2), b(2, 26, 2));
    let fixed = |v: u32| v as f32 / 256.0;
    let bias = ((b(2, 0, 14) << 18) as i32 >> 18) as f32 / 256.0;
    let (low, high) = (fixed(b(1, 0, 12)), fixed(b(1, 12, 12)));
    let one = 1f32.to_bits();
    SamplerDesc {
        min: filter(min),
        mag: filter(mag),
        mip: if mip == 2 { Filter::Linear } else { Filter::Nearest },
        wrap: [wrap(b(0, 0, 3)), wrap(b(0, 3, 3)), wrap(b(0, 6, 3))],
        anisotropy: if min >= 2 { 1 << b(0, 9, 3).min(4) } else { 1 },
        compare: compare.then(|| Compare::from_index(b(0, 12, 3))),
        bias: bias.to_bits(),
        min_lod: low.to_bits(),
        // (No filter between levels: the first level alone.)
        max_lod: if mip == 0 { low } else { high.max(low) }.to_bits(),
        border: match b(3, 30, 2) {
            1 => [0, 0, 0, one],
            2 => [one; 4],
            _ => [0; 4],
        },
    }
}

/// The S# with number `n` in place of what its number's bits held.
pub fn numbered(s: &[u32; 4], n: u32) -> [u32; 4] {
    let mut v = *s;
    v[3] = (v[3] & !SAMPLER_NUMBER_MASK) | (n & SAMPLER_NUMBER_MASK);
    v
}

/// The number an S# carries (0: none).
pub fn number(s: &[u32; 4]) -> u32 {
    s[3] & SAMPLER_NUMBER_MASK
}

/// What the player asks for beyond the engine's samplers, for those of its surfaces' textures (linear, between levels too).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Taste {
    /// At least so anisotropic; 0: as the engine has it.
    pub anisotropy: u32,
    /// Finer levels where an upscaler draws at a lower resolution, in sixteenths of a level (the variants with a bias only).
    pub bias16: i32,
}

pub struct Samplers {
    gpu: &'static Gpu,
    /// By their words without the number; number 0 stays the default's.
    made: Mutex<(u32, HashMap<[u32; 4], u32>)>,
    taste: Mutex<Taste>,
}

/// Variant `v` of an S#'s sampler: bit 0 compares depth, bit 1 is without an upscaler's bias.
fn variant(s: &[u32; 4], v: u32, t: Taste) -> SamplerDesc {
    let mut d = describe(s, v & 1 != 0);
    let field = |at: u32| (s[2] >> at) & 3;
    if v & 1 == 0 && field(26) == 2 && field(20) >= 1 && field(22) >= 1 {
        d.anisotropy = d.anisotropy.max(t.anisotropy.min(16) as u8);
        if v & 2 == 0 {
            d.bias = (f32::from_bits(d.bias) + t.bias16 as f32 / 16.0).to_bits();
        }
    }
    d
}

impl Samplers {
    pub fn new(gpu: &'static Gpu) -> Samplers {
        Samplers { gpu, made: Mutex::new((1, HashMap::new())), taste: Mutex::default() }
    }

    /// All samplers made so far, and those to come, as the player wants them. Whether anything changed.
    pub fn set(&self, t: Taste) -> Result<bool, String> {
        let g = self.made.lock();
        if std::mem::replace(&mut *self.taste.lock(), t) == t {
            return Ok(false);
        }
        // (Nothing under way finds an entry changed below it.)
        self.gpu.wait(self.gpu.next_submission() - 1);
        for (key, &n) in &g.1 {
            self.put(key, n, t)?;
        }
        Ok(true)
    }

    fn put(&self, key: &[u32; 4], n: u32, t: Taste) -> Result<(), String> {
        (0..SAMPLER_VARIANTS).try_for_each(|v| self.gpu.sampler_at(n * SAMPLER_VARIANTS + v, &variant(key, v, t)))
    }

    /// The number of the sampler `s` says, made the first time its words are met.
    pub fn number_for(&self, s: &[u32; 4]) -> Result<u32, String> {
        let key = numbered(s, 0);
        let mut g = self.made.lock();
        if let Some(&n) = g.1.get(&key) {
            return Ok(n);
        }
        let n = g.0;
        // (The table's last entry is the window's, `screen`.)
        if (n + 1) * SAMPLER_VARIANTS > NUMBERS_SAMPLER_ENTRIES.min(self.gpu.samplers_size() - 1) {
            return Err(format!("the table of samplers is full ({} made)", n - 1));
        }
        self.put(&key, n, *self.taste.lock())?;
        g.0 += 1;
        g.1.insert(key, n);
        Ok(n)
    }

    /// A kept frame's sampler made again under its number (`keep`).
    pub fn restore(&self, s: &[u32; 4], n: u32) -> Result<(), String> {
        let key = numbered(s, 0);
        let mut g = self.made.lock();
        self.put(&key, n, *self.taste.lock())?;
        g.0 = g.0.max(n + 1);
        g.1.insert(key, n);
        Ok(())
    }

    /// Those made, their words and numbers (diagnosis, a frame kept).
    pub fn all(&self) -> Vec<([u32; 4], u32)> {
        let g = self.made.lock();
        let mut v: Vec<_> = g.1.iter().map(|(k, &n)| (*k, n)).collect();
        v.sort_by_key(|x| x.1);
        v
    }

    pub fn line(&self) -> String {
        format!("{} samplers", self.made.lock().1.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The player's filtering touches the surfaces' samplers only, and never one that compares.
    #[test]
    fn a_players_taste() {
        let t = Taste { anisotropy: 16, bias16: -16 };
        let surface = [2 | 2 << 3 | 1 << 27, 0x00FF_F000, 1 << 20 | 1 << 22 | 2 << 26, 0];
        let (a, b) = (variant(&surface, 0, t), variant(&surface, 2, t));
        assert_eq!((a.anisotropy, f32::from_bits(a.bias), b.anisotropy, f32::from_bits(b.bias)), (16, -1.0, 16, 0.0));
        assert_eq!(variant(&surface, 1, t), describe(&surface, true));
        let one_level = [2, 0, 1 << 20 | 1 << 22, 0];
        assert_eq!(variant(&one_level, 0, t), describe(&one_level, false));
    }

    /// The words the engine's maker builds (eboot+0x902550's arithmetic): clamped, linear, four times
    /// anisotropic; and one that compares, with its number.
    #[test]
    fn an_engines_sampler() {
        let clamp = 2 | 2 << 3 | 2 << 6;
        let s = [clamp | 2 << 9 | 7 << 12 | 1 << 27, 0x00FF_F000, 3 << 20 | 3 << 22 | 2 << 24 | 2 << 26, 1 << 30];
        let d = describe(&s, false);
        assert_eq!((d.min, d.mag, d.mip, d.anisotropy), (Filter::Linear, Filter::Linear, Filter::Linear, 4));
        assert_eq!(d.wrap, [Wrap::Clamp; 3]);
        assert_eq!((d.compare, f32::from_bits(d.min_lod), f32::from_bits(d.max_lod)), (None, 0.0, 4095.0 / 256.0));
        assert_eq!(d.border, [0, 0, 0, 1f32.to_bits()]);
        let c = [clamp | 4 << 12 | 1 << 27, 0x00FF_F000, 1 << 20 | 1 << 22 | 2 << 24 | 1 << 26 | 0x3F80, 1 << 30];
        let d = describe(&c, true);
        assert_eq!((d.compare, d.mip, d.anisotropy), (Some(Compare::Greater), Filter::Nearest, 1));
        assert_eq!(f32::from_bits(d.bias), -0.5);
        let n = numbered(&c, 37);
        assert_eq!((number(&n), numbered(&n, 0)), (37, c));
        assert_eq!(describe(&n, true), d);
    }
}
