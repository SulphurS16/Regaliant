//! Maps for what the builder looks up at every command: keys of a few words, known to nobody outside, so the
//! library's guarded hash (a fifth of a draw's time on the processor, 2026-12-22) isn't needed.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

/// Folds each word into the last by one long multiplication.
#[derive(Clone, Copy, Default)]
pub struct Quick(u64);

impl Hasher for Quick {
    fn write(&mut self, b: &[u8]) {
        for c in b.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            self.write_u64(u64::from_le_bytes(w));
        }
    }
    #[inline]
    fn write_u64(&mut self, x: u64) {
        let m = (self.0.rotate_left(23) ^ x ^ 0x9E37_79B9_7F4A_7C15) as u128 * 0xE703_7ED1_A0B4_28DB_u64 as u128;
        self.0 = m as u64 ^ (m >> 64) as u64;
    }
    #[inline]
    fn write_u8(&mut self, x: u8) {
        self.write_u64(x as u64);
    }
    #[inline]
    fn write_u16(&mut self, x: u16) {
        self.write_u64(x as u64);
    }
    #[inline]
    fn write_u32(&mut self, x: u32) {
        self.write_u64(x as u64);
    }
    #[inline]
    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

pub type Map<K, V> = HashMap<K, V, BuildHasherDefault<Quick>>;
pub type Set<K> = HashSet<K, BuildHasherDefault<Quick>>;

#[cfg(test)]
mod tests {
    use super::*;

    /// Addresses as they come (labels 8 or 256 bytes apart, programs at multiples of 256) spread over a table's places and
    /// over its tags.
    #[test]
    fn neighbours_spread() {
        for step in [4u64, 8, 256, 0x1_0000] {
            let (mut places, mut tags) = (vec![0u32; 1 << 10], [0u32; 128]);
            for k in 0..8192u64 {
                let mut h = Quick::default();
                h.write_u64(0x10_0800_0000 + k * step);
                places[(h.finish() & 1023) as usize] += 1;
                tags[(h.finish() >> 57) as usize] += 1;
            }
            assert!(*places.iter().max().unwrap() < 32 && *tags.iter().max().unwrap() < 160, "{step}: {:?} {:?}", places.iter().max(), tags.iter().max());
        }
    }
}
