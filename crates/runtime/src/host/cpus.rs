//! Which of the processor's cores the game runs on.
//!
//! A dozen of the program's threads hand a frame's work to one another all the time, and how fast that goes depends on where they run: two on one core (as most cores
//! run two threads) get in each other's way, and what one wrote reaches another many times as slowly across the halves of a processor that have a cache each. Windows
//! spreads them over everything there is. (After another port of the owner's, its `cores.rs`, which measured it first.)
//!
//! The game's threads and the port's (the driver's with them) each get a set of places (`Set`), said as a wish ("CPU sets", made for this), which Windows may go beyond.
//! `DS_CORES=<game>+<port>` or the control command `cores <game> <port>` chooses others, to compare; each is `all`, `a` or `b` (the first or the last group of cores that share a
//! cache), `a1`, `b1` or `all1` (one thread of each core), `a~` or `b~` (all, but each thread first goes to one of that group's while it is free), or a mask of processors in hexadecimal.

use parking_lot::Mutex;

/// A thread that a core can run at once.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Place {
    /// What Windows calls it.
    id: u32,
    /// Its number, its core's, its largest cache's and how much that holds.
    number: u32,
    core: u32,
    cache: u32,
    size: u64,
    /// The higher, the faster (processors with two kinds of cores).
    class: u8,
}

/// Places by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Set {
    /// All there are.
    All,
    /// A group of cores that share a cache: the first, the last. Whether only one thread of each core.
    First(bool),
    Last(bool),
    /// Every place, but each thread has one of the first or the last group that it goes to while that is free.
    NearFirst,
    NearLast,
    /// One thread of each core.
    Single,
    Mask(u64),
}

impl Set {
    fn parse(s: &str) -> Option<Set> {
        Some(match s {
            "all" => Set::All,
            "all1" => Set::Single,
            "a" => Set::First(false),
            "a1" => Set::First(true),
            "b" => Set::Last(false),
            "b1" => Set::Last(true),
            "a~" => Set::NearFirst,
            "b~" => Set::NearLast,
            m => Set::Mask(u64::from_str_radix(m.trim_start_matches("0x"), 16).ok()?),
        })
    }

    /// The places meant, by what the system calls them; none: all.
    fn of(self, all: &[Place]) -> Vec<u32> {
        let mut caches: Vec<u32> = all.iter().map(|p| p.cache).collect();
        caches.sort_unstable();
        caches.dedup();
        let (cache, one) = match self {
            Set::All | Set::NearFirst | Set::NearLast => return Vec::new(),
            Set::Mask(m) => return all.iter().filter(|p| p.number < 64 && m >> p.number & 1 != 0).map(|p| p.id).collect(),
            Set::First(one) => (caches.first(), one),
            Set::Last(one) => (caches.last(), one),
            Set::Single => (None, true),
        };
        let mut l: Vec<Place> = all.iter().filter(|p| cache.is_none_or(|c| p.cache == *c)).copied().collect();
        l.sort_by_key(|p| p.number);
        let mut seen = Vec::new();
        l.retain(|p| !one || !seen.contains(&p.core) && { seen.push(p.core); true });
        l.iter().map(|p| p.id).collect()
    }

    /// The processors the threads go to while they are free, one after another: one thread of each core first.
    fn ideal(self, all: &[Place]) -> Vec<u32> {
        let near = match self {
            Set::NearFirst => all.iter().map(|p| p.cache).min(),
            Set::NearLast => all.iter().map(|p| p.cache).max(),
            _ => None,
        };
        let mut l: Vec<Place> = all.iter().filter(|p| near.is_none_or(|c| p.cache == c)).copied().collect();
        l.sort_by_key(|p| (all.iter().filter(|q| q.core == p.core && q.number < p.number).count(), p.number));
        l.iter().map(|p| p.number).collect()
    }
}

/// How the threads are laid out where nothing else is asked for: the game's on the last group of cores that share a cache, if there are several and each has at least six cores.
fn usual(all: &[Place]) -> (Set, Set) {
    let mut cores: std::collections::BTreeMap<u32, std::collections::BTreeSet<u32>> = Default::default();
    for p in all {
        cores.entry(p.cache).or_default().insert(p.core);
    }
    if cores.len() > 1 && cores.values().all(|c| c.len() >= 6) { (Set::Last(false), Set::All) } else { (Set::All, Set::All) }
}

/// What the game's threads were given: the places they keep to (none: all), and those they go to one after another while they are free.
static GAME: Mutex<(Vec<u32>, Vec<u32>)> = Mutex::new((Vec::new(), Vec::new()));
static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Lays the threads out; `asked`: `<game>+<port>`, empty as usual.
pub fn settle(asked: &str) -> Result<(), String> {
    let all = system::places();
    let (game, port) = match asked.split_once(['+', ' ']) {
        Some((g, p)) => (Set::parse(g.trim()).ok_or("cores: all, a, b, a1, b1, all1 or a mask")?, Set::parse(p.trim()).ok_or("cores: all, a, b, a1, b1, all1 or a mask")?),
        None if asked.is_empty() => usual(&all),
        None => return Err("cores <game> <port>".into()),
    };
    // (Laid out anew while the game runs, each goes back to one of all of them.)
    let near = if matches!(game, Set::NearFirst | Set::NearLast) || !asked.is_empty() { game.ideal(&all) } else { Vec::new() };
    let numbers = |ids: &[u32]| if ids.is_empty() { "all".to_string() } else { format!("{:?}", all.iter().filter(|p| ids.contains(&p.id)).map(|p| p.number).collect::<Vec<_>>()) };
    let (g, p) = (game.of(&all), port.of(&all));
    crate::info!("cores: of {} places the game's threads on {}, the port's on {}; the game's go first to {near:?}", all.len(), numbers(&g), numbers(&p));
    system::program(&p);
    *GAME.lock() = (g.clone(), near.clone());
    for tid in crate::thread::game_threads() {
        system::other(tid, &g, next(&near));
    }
    Ok(())
}

/// At the program's start.
pub fn begin() {
    if let Err(e) = settle(std::env::var("DS_CORES").unwrap_or_default().trim()) {
        crate::warn!("{e}");
    }
}

fn next(near: &[u32]) -> Option<u32> {
    near.get(NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % near.len().max(1)).copied()
}

/// The calling thread is one of the game's.
pub fn game() {
    let g = GAME.lock();
    system::own(&g.0, next(&g.1));
}

mod system {
    use super::Place;
    use windows_sys::Win32::System::SystemInformation::*;
    use windows_sys::Win32::System::Threading::*;

    /// How much the largest cache of each logical processor holds.
    fn caches() -> Vec<(usize, u64)> {
        let mut l = Vec::new();
        // SAFETY: the buffer is as large as Windows says it has to be, and read record by record as it lays them out.
        unsafe {
            let mut n = 0;
            GetLogicalProcessorInformationEx(RelationCache, std::ptr::null_mut(), &mut n);
            let mut b = vec![0u64; (n as usize).div_ceil(8)];
            if n == 0 || GetLogicalProcessorInformationEx(RelationCache, b.as_mut_ptr() as _, &mut n) == 0 {
                return l;
            }
            let mut at = 0;
            while at < n as usize {
                let r = &*((b.as_ptr() as *const u8).add(at) as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX);
                let c = &r.Anonymous.Cache;
                if c.Level == 3 {
                    l.push((c.Anonymous.GroupMask.Mask, c.CacheSize as u64));
                }
                at += r.Size.max(1) as usize;
            }
        }
        l
    }

    pub fn places() -> Vec<Place> {
        let caches = caches();
        let mut l = Vec::new();
        // SAFETY: as above.
        unsafe {
            let mut n = 0;
            GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut n, GetCurrentProcess(), 0);
            let mut b = vec![0u64; (n as usize).div_ceil(8)];
            if n == 0 || GetSystemCpuSetInformation(b.as_mut_ptr() as _, n, &mut n, GetCurrentProcess(), 0) == 0 {
                return l;
            }
            let mut at = 0;
            while at < n as usize {
                let r = &*((b.as_ptr() as *const u8).add(at) as *const SYSTEM_CPU_SET_INFORMATION);
                let c = &r.Anonymous.CpuSet;
                // (Past 64 of them there is a second group: the game stays in the first.)
                if r.Type == CpuSetInformation && c.Group == 0 {
                    let number = c.LogicalProcessorIndex as u32;
                    let size = caches.iter().find(|(m, _)| m >> number & 1 != 0).map_or(0, |c| c.1);
                    l.push(Place { id: c.Id, number, core: c.CoreIndex as u32, cache: c.LastLevelCacheIndex as u32, size, class: c.EfficiencyClass });
                }
                at += r.Size.max(1) as usize;
            }
        }
        l
    }
    fn list(ids: &[u32]) -> *const u32 {
        if ids.is_empty() { std::ptr::null() } else { ids.as_ptr() }
    }
    pub fn program(ids: &[u32]) {
        // SAFETY: this program's own setting; none: it has no wish any more.
        unsafe { SetProcessDefaultCpuSets(GetCurrentProcess(), list(ids), ids.len() as u32) };
    }
    pub fn own(ids: &[u32], near: Option<u32>) {
        // SAFETY: the calling thread's own setting.
        unsafe {
            SetThreadSelectedCpuSets(GetCurrentThread(), list(ids), ids.len() as u32);
            if let Some(n) = near {
                SetThreadIdealProcessor(GetCurrentThread(), n);
            }
        }
    }
    pub fn other(tid: u32, ids: &[u32], near: Option<u32>) {
        // SAFETY: a thread of this program's, whose handle is closed again.
        unsafe {
            let h = OpenThread(THREAD_SET_INFORMATION, 0, tid);
            if !h.is_null() {
                SetThreadSelectedCpuSets(h, list(ids), ids.len() as u32);
                if let Some(n) = near {
                    SetThreadIdealProcessor(h, n);
                }
                windows_sys::Win32::Foundation::CloseHandle(h);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Place, Set, usual};

    /// A processor of `groups` caches with `cores` cores each, two threads a core.
    fn processor(groups: u32, cores: u32) -> Vec<Place> {
        (0..groups * cores * 2).map(|n| Place { id: 256 + n, number: n, core: n / 2 * 2, cache: n / (cores * 2) * cores * 2, size: 32 << 20, class: 0 }).collect()
    }

    #[test]
    fn places_by_name() {
        // A 5900X: two groups of six cores.
        let p = processor(2, 6);
        assert_eq!(Set::parse("b1").unwrap().of(&p), [268, 270, 272, 274, 276, 278]);
        assert_eq!(Set::parse("a").unwrap().of(&p), (256..268).collect::<Vec<_>>());
        assert_eq!(Set::parse("all1").unwrap().of(&p).len(), 12);
        assert_eq!(Set::parse("0x30").unwrap().of(&p), [260, 261]);
        assert_eq!(Set::parse("b~").unwrap().ideal(&p), [12, 14, 16, 18, 20, 22, 13, 15, 17, 19, 21, 23]);
        assert!(Set::parse("all").unwrap().of(&p).is_empty() && Set::parse("no").is_none());
        assert_eq!(usual(&p).0, Set::Last(false));
        // One cache, or small groups: left to the system.
        assert_eq!(usual(&processor(1, 8)).0, Set::All);
        assert_eq!(usual(&processor(4, 3)).0, Set::All);
    }
}
