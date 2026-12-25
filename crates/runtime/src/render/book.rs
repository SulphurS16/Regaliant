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
    /// How much of each piece is free.
    room: BTreeMap<u64, u64>,
}

impl Book {
    pub const fn new() -> Book {
        Book { pieces: BTreeMap::new(), free: BTreeMap::new(), room: BTreeMap::new() }
    }

    /// Another piece; `used`: it doesn't hold zeros.
    pub fn add(&mut self, at: u64, size: u64, used: bool) {
        self.pieces.insert(at, size);
        self.free.insert(at, (size, used));
        self.room.insert(at, size);
    }

    /// The piece `at` lies in.
    fn piece(&self, at: u64) -> u64 {
        self.pieces.range(..=at).next_back().map_or(0, |p| *p.0)
    }

    /// A free stretch that holds `size`, and whether anything lay there before: in the fullest piece that has one, so that the others
    /// empty and can go (`empty`), the smallest there, so that the large ones stay whole.
    pub fn take(&mut self, size: u64) -> Option<(u64, bool)> {
        let (_, _, at) = self.free.iter().filter(|x| x.1 .0 >= size).map(|(&at, x)| (self.room[&self.piece(at)], x.0, at)).min()?;
        let (n, used) = self.free.remove(&at)?;
        *self.room.get_mut(&self.piece(at))? -= size;
        if n > size {
            self.free.insert(at + size, (n - size, used));
        }
        Some((at, used))
    }

    /// Free again, one stretch with its free neighbours of the same piece.
    pub fn give(&mut self, mut at: u64, mut size: u64) {
        let here = self.piece(at);
        if let Some(r) = self.room.get_mut(&here) {
            *r += size;
        }
        let before = self.free.range(..at).next_back().map(|(&a, &(n, _))| (a, n)).filter(|x| x.0 + x.1 == at && self.piece(x.0) == here);
        let after = self.free.get(&(at + size)).map(|&(n, _)| (at + size, n)).filter(|x| self.piece(x.0) == here);
        for (a, n) in before.into_iter().chain(after) {
            self.free.remove(&a);
            at = at.min(a);
            size += n;
        }
        self.free.insert(at, (size, true));
    }

    /// Pieces nothing lies in, taken out, but for `spare` bytes of them for what comes next.
    pub fn empty(&mut self, mut spare: u64) -> Vec<(u64, u64)> {
        let whole: Vec<(u64, u64)> = self.pieces.iter().filter(|p| self.room[p.0] == *p.1).map(|(&a, &n)| (a, n)).collect();
        let gone: Vec<(u64, u64)> = whole
            .into_iter()
            .filter(|&(_, n)| {
                let stays = n <= spare;
                spare -= if stays { n } else { 0 };
                !stays
            })
            .collect();
        for (at, _) in &gone {
            self.pieces.remove(at);
            self.free.remove(at);
            self.room.remove(at);
        }
        gone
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

    /// The fullest piece is filled first, and what empties goes, but for a spare one.
    #[test]
    fn pieces_that_empty_go() {
        let mut b = Book::new();
        (0..4).for_each(|k| b.add(k * 0x10_0000, 0x10_0000, false));
        let l: Vec<u64> = (0..5).map(|_| b.take(0x5_0000).unwrap().0).collect();
        assert_eq!(l, [0, 0x5_0000, 0xA_0000, 0x10_0000, 0x15_0000], "one after the other, three fit into each");
        assert_eq!(b.empty(0x10_0000), [(0x30_0000, 0x10_0000)], "one of the two stays");
        b.give(l[1], 0x5_0000);
        // (The second has two of three: 0x6_0000 free against 0x6_0000 of the first; the lower one on a tie.)
        assert_eq!(b.take(0x5_0000), Some((0x5_0000, true)));
        b.give(l[3], 0x5_0000);
        assert_eq!(b.take(0x1_0000).map(|x| x.0), Some(0xF_0000), "the first is the fuller one");
        b.give(l[4], 0x5_0000);
        assert_eq!(b.empty(0), [(0x10_0000, 0x10_0000), (0x20_0000, 0x10_0000)]);
        assert_eq!((b.pieces(), b.bytes(), b.take(0x5_0000)), (1, 0x10_0000, None));
    }
}
