//! Which program lies where.
//!
//! The engine loads programs with its areas, lets them go again and puts others where they lay. More than half of them begin with the same words as another one: 1,151 of the 2,117 drawing
//! programs met by 2026-12-24 share their first sixteen, 633 their first sixty-four. Until that day a program was known by its address and its first sixteen words, and one put where an alike
//! one had lain was taken for that: the Crestfallen Warrior's face was laid down by the plants' program of the area before, a hair's breadth off in its wind, so that its colours found no
//! equal depth and it stayed black (run 20261224-175216).
//!
//! So who keeps anything of a program by where it lies asks here whether it is still the same: the engine says each time it puts one somewhere (`put`: it makes a shader object of it, the
//! library's CreateShader). Its first words are looked at beside, for those it never said anything of.

use crate::quick::Map;
use parking_lot::{Mutex, RwLock};
use std::sync::atomic::{AtomicU64, Ordering::*};

/// So many of its words.
pub const WORDS: usize = 16;

static PUT: RwLock<Option<Map<u64, u64>>> = RwLock::new(None);
static COUNT: AtomicU64 = AtomicU64::new(0);

/// The engine has put a program at `address`.
pub fn put(address: u64) {
    let mut g = PUT.write();
    let n = COUNT.load(Relaxed) + 1;
    g.get_or_insert_default().insert(address, n);
    COUNT.store(n, Release);
}

/// How many it has put anywhere so far: as long as this stays, all lie where they lay.
pub fn count() -> u64 {
    COUNT.load(Acquire)
}

/// Which of all these the last one at `address` was (0: it never said so).
pub fn number(address: u64) -> u64 {
    PUT.read().as_ref().and_then(|m| m.get(&address).copied()).unwrap_or(0)
}

/// What lies at an address: the same as long as this is.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Lies {
    pub number: u64,
    pub first: [u32; WORDS],
}

impl Lies {
    /// `readable`: how many dwords from there on may be read. None: its first ones can't.
    pub fn now(address: u64, readable: usize, read: &dyn Fn(u64, &mut [u32]) -> bool) -> Option<Lies> {
        let mut first = [0; WORDS];
        let n = readable.min(WORDS);
        read(address, &mut first[..n]).then(|| Lies { number: number(address), first })
    }
}

/// What is known of programs by where they lie, each until another one is put there.
pub struct ByPlace<T>(Mutex<Map<u64, (Lies, T)>>);

impl<T> Default for ByPlace<T> {
    fn default() -> ByPlace<T> {
        ByPlace(Mutex::default())
    }
}

impl<T: Clone> ByPlace<T> {
    /// What is known of the one at `address`, by `make` where nothing is yet. (One whose first words can't be read is asked for each time.)
    pub fn get(&self, address: u64, read: &dyn Fn(u64, &mut [u32]) -> bool, make: impl FnOnce() -> T) -> T {
        let Some(now) = Lies::now(address, WORDS, read) else { return make() };
        let mut g = self.0.lock();
        match g.get(&address) {
            Some((l, x)) if *l == now => x.clone(),
            _ => {
                let x = make();
                g.insert(address, (now, x.clone()));
                x
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_that_begins_alike_is_another_one() {
        // (Addresses no other test uses: what was put where is one for the whole program.)
        let (a, b) = (0x7_0000_0100u64, 0x7_0000_0200u64);
        let read = |_: u64, w: &mut [u32]| {
            w.fill(0xBFA0_0003);
            true
        };
        let known = ByPlace::default();
        let mut made = 0;
        let mut ask = |at: u64, x: u32| known.get(at, &read, || { made += 1; x });
        put(a);
        assert_eq!([ask(a, 1), ask(a, 2), ask(b, 3), ask(b, 4)], [1, 1, 3, 3]);
        // (Another one put there, its first words the same; the one beside it is still what it was.)
        let before = count();
        put(a);
        assert!(count() > before);
        assert_eq!([ask(a, 5), ask(a, 6), ask(b, 7)], [5, 5, 3]);
        assert_eq!(made, 3);
        // (Not to be read: asked for each time.)
        assert_eq!(known.get(a, &|_, _| false, || 9), 9);
        assert!(Lies::now(a, WORDS, &|_, _| false).is_none());
    }

    #[test]
    fn one_nothing_was_said_of_is_known_by_its_first_words() {
        let a = 0x7_0000_0300u64;
        let known = ByPlace::default();
        let words = |v: u32| move |_: u64, w: &mut [u32]| { w.fill(v); true };
        assert_eq!(known.get(a, &words(1), || 1), 1);
        assert_eq!(known.get(a, &words(1), || 2), 1);
        assert_eq!(known.get(a, &words(2), || 3), 3);
    }
}
