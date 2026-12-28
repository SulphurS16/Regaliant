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
        self.take_beside(size, u64::MAX)
    }

    /// The same, but not in the piece `not`.
    pub fn take_beside(&mut self, size: u64, not: u64) -> Option<(u64, bool)> {
        self.take_in(size, |p, _| p != not)
    }

    /// The same, in one of the pieces `may` says: it is told where each lies and whether nothing lies in it.
    pub fn take_in(&mut self, size: u64, may: impl Fn(u64, bool) -> bool) -> Option<(u64, bool)> {
        let (_, _, at) = self.free.iter().filter(|x| x.1 .0 >= size).map(|(&at, x)| (self.piece(at), x.0, at)).filter(|x| may(x.0, self.room[&x.0] == self.pieces[&x.0])).map(|(p, n, at)| (self.room[&p], n, at)).min()?;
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

    /// Pieces that hold something and could hold a quarter more at least, the emptiest first: where each lies, its size, how much of it is in use. Only those whose contents the others have room for, with
    /// half as much to spare (the holes are of all sizes). Pieces nothing lies in don't count: they are there for what comes (`buffers::spares`), and what moved into one would only have changed its place.
    pub fn loose(&self) -> Vec<(u64, u64, u64)> {
        let all = self.holes();
        let mut l: Vec<(u64, u64, u64)> = self.pieces.iter().map(|(&a, &n)| (a, n, n - self.room[&a])).filter(|&(a, n, used)| used > 0 && used <= n / 4 * 3 && all - self.room[&a] >= used / 2 * 3).collect();
        l.sort_unstable_by_key(|x| (x.2, x.0));
        l
    }

    /// How much is free in pieces something lies in.
    pub fn holes(&self) -> u64 {
        self.pieces.iter().map(|(a, &n)| self.room[a] % n).sum()
    }

    /// The same for a test: any piece with something in it but the largest, by turns.
    pub fn any(&self, turn: usize) -> Option<(u64, u64, u64)> {
        let l: Vec<_> = self.pieces.iter().map(|(&a, &n)| (a, n, n - self.room[&a])).filter(|x| x.2 > 0 && x.1 <= 32 << 20).collect();
        l.get(turn % l.len().max(1)).copied()
    }

    /// How many pieces of `size` bytes or more have nothing in them.
    pub fn empties(&self, size: u64) -> u64 {
        self.pieces.iter().filter(|(a, n)| **n >= size && self.room[*a] == **n).count() as u64
    }

    /// Where the pieces in [a, a + n) lie, and their sizes.
    pub fn within(&self, a: u64, n: u64) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.pieces.range(a..a + n).map(|(&a, &n)| (a, n))
    }

    /// The piece at `at` is none of ours any more, whatever lies in it.
    pub fn remove(&mut self, at: u64) {
        if let Some(n) = self.pieces.remove(&at) {
            self.room.remove(&at);
            let gone: Vec<u64> = self.free.range(at..at + n).map(|x| *x.0).collect();
            gone.iter().for_each(|a| drop(self.free.remove(a)));
        }
    }

    /// Whether `at` lies in one of its pieces.
    pub fn has(&self, at: u64) -> bool {
        self.pieces.range(..=at).next_back().is_some_and(|p| at < p.0 + p.1)
    }

    /// How many pieces, and their bytes.
    pub fn pieces(&self) -> usize {
        self.pieces.len()
    }
    pub fn bytes(&self) -> u64 {
        self.pieces.values().sum()
    }
    /// How much of them is free.
    pub fn room(&self) -> u64 {
        self.room.values().sum()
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

    /// Only pieces that are asked for: an empty one is told from one something lies in, whatever is free there.
    #[test]
    fn only_what_may_be_taken_is() {
        let mut b = Book::new();
        (1..4).for_each(|k| b.add(k * 0x10_0000, 0x10_0000, false));
        assert_eq!((b.take(0x1_0000).unwrap().0, b.take_in(0x1_0000, |p, _| p == 0x20_0000).unwrap().0), (0x10_0000, 0x20_0000));
        assert_eq!(b.take_in(0x1_0000, |_, empty| empty), Some((0x30_0000, false)), "the first two have something in them");
        assert_eq!(b.take_in(0x1_0000, |_, empty| empty), None);
        assert_eq!(b.empties(0x10_0000), 0);
        b.give(0x20_0000, 0x1_0000);
        assert_eq!((b.empties(0x10_0000), b.empties(0x10_0001)), (1, 0));
        assert_eq!(b.take_in(0x10_0000, |_, empty| empty), Some((0x20_0000, true)), "whole again, and no longer as new");
    }

    /// A spare piece is no reason to empty another into it.
    #[test]
    fn what_lies_in_one_piece_stays_beside_an_empty_one() {
        let mut b = Book::new();
        (0..2).for_each(|k| b.add(k * 0x10_0000, 0x10_0000, false));
        b.take(0x4_0000).unwrap();
        assert_eq!((b.loose(), b.empties(0x10_0000)), (vec![], 1));
    }

    /// The emptiest piece whose contents fit elsewhere is named, its contents get places in the others, and it can go.
    #[test]
    fn the_emptiest_piece_can_go() {
        let mut b = Book::new();
        (0..3).for_each(|k| b.add(k * 0x10_0000, 0x10_0000, false));
        let l: Vec<u64> = [0x8_0000, 0x8_0000, 0x8_0000, 0x8_0000, 0x3_0000, 0x1_0000].iter().map(|&n| b.take(n).unwrap().0).collect();
        assert_eq!(l, [0, 0x8_0000, 0x10_0000, 0x18_0000, 0x20_0000, 0x23_0000]);
        assert_eq!(b.loose(), [], "the others are full");
        b.give(l[1], 0x8_0000);
        assert_eq!(b.loose(), [(0x20_0000, 0x10_0000, 0x4_0000), (0, 0x10_0000, 0x8_0000)]);
        assert_eq!((b.take_beside(0x3_0000, 0x20_0000), b.take_beside(0x1_0000, 0x20_0000)), (Some((0x8_0000, true)), Some((0xB_0000, true))));
        assert_eq!(b.take_beside(0x8_0000, 0x20_0000), None);
        b.remove(0x20_0000);
        assert_eq!((b.pieces(), b.bytes(), b.take(0x5_0000)), (2, 0x20_0000, None));
        assert_eq!(b.within(0, 0x20_0000).collect::<Vec<_>>(), [(0, 0x10_0000), (0x10_0000, 0x10_0000)]);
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
