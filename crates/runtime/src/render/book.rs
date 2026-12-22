//! Address space of ours, handed to the engine where it would take memory from its heaps for what only the card uses
//! ([`super::buffers`], [`super::pixels`]).

use std::collections::BTreeMap;

/// Flips after which no work recorded before something was given up is still to come (the engine's own delayed free waits
/// for its ring of frames).
pub const REST: u64 = 8;

/// Stretches of address space in pieces, and what of them is free: its size, whether anything lay there before. A stretch
/// never lies in two pieces.
pub struct Book {
    pieces: BTreeMap<u64, u64>,
    free: BTreeMap<u64, (u64, bool)>,
}

impl Book {
    pub const fn new() -> Book {
        Book { pieces: BTreeMap::new(), free: BTreeMap::new() }
    }

    /// Another piece; `used`: it doesn't hold zeros.
    pub fn add(&mut self, at: u64, size: u64, used: bool) {
        self.pieces.insert(at, size);
        self.free.insert(at, (size, used));
    }

    /// The smallest free stretch that holds `size`, so that the large ones stay whole, and whether anything lay there
    /// before.
    pub fn take(&mut self, size: u64) -> Option<(u64, bool)> {
        let (&at, &(n, used)) = self.free.iter().filter(|x| x.1 .0 >= size).min_by_key(|x| x.1 .0)?;
        self.free.remove(&at);
        if n > size {
            self.free.insert(at + size, (n - size, used));
        }
        Some((at, used))
    }

    /// Free again, one stretch with its free neighbours of the same piece.
    pub fn give(&mut self, mut at: u64, mut size: u64) {
        let piece = |a: u64| self.pieces.range(..=a).next_back().map(|p| *p.0);
        let here = piece(at);
        let before = self.free.range(..at).next_back().map(|(&a, &(n, _))| (a, n)).filter(|x| x.0 + x.1 == at && piece(x.0) == here);
        let after = self.free.get(&(at + size)).map(|&(n, _)| (at + size, n)).filter(|x| piece(x.0) == here);
        for (a, n) in before.into_iter().chain(after) {
            self.free.remove(&a);
            at = at.min(a);
            size += n;
        }
        self.free.insert(at, (size, true));
    }

    /// How many pieces, and their bytes.
    pub fn pieces(&self) -> usize {
        self.pieces.len()
    }
    pub fn bytes(&self) -> u64 {
        self.pieces.values().sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRAIN: u64 = 0x1_0000;

    /// Address space comes back whole, but never across two pieces: each is one by itself.
    #[test]
    fn stretches_join_inside_their_piece_only() {
        let mut b = Book::new();
        assert_eq!(b.take(GRAIN), None);
        b.add(0x10_0000, 0x10_0000, false);
        b.add(0x20_0000, 0x4_0000, false);
        // The smaller piece is taken first; what doesn't fit it comes from the larger. Nothing lay there before.
        let (x, y, z) = (b.take(0x2_0000).unwrap(), b.take(0x3_0000).unwrap(), b.take(0x2_0000).unwrap());
        assert_eq!((x, y, z), ((0x20_0000, false), (0x10_0000, false), (0x22_0000, false)));
        assert_eq!(b.take(0x10_0000), None);
        for (at, n) in [(y.0, 0x3_0000), (z.0, 0x2_0000), (x.0, 0x2_0000)] {
            b.give(at, n);
        }
        assert_eq!(b.free, BTreeMap::from([(0x10_0000, (0x10_0000, true)), (0x20_0000, (0x4_0000, true))]));
        // From both sides at once.
        let l: Vec<u64> = (0..4).map(|_| b.take(0x4_0000).unwrap()).inspect(|x| assert!(x.1)).map(|x| x.0).collect();
        assert_eq!(l[0], 0x20_0000);
        b.give(l[1], 0x4_0000);
        b.give(l[3], 0x4_0000);
        b.give(l[2], 0x4_0000);
        assert_eq!(b.free, BTreeMap::from([(0x10_0000, (0x10_0000, true))]));
        assert_eq!((b.pieces(), b.bytes()), (2, 0x14_0000));
    }
}
