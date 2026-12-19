//! What the lists the engine hands over will write of the game's memory, known before the builder walks
//! them (the new renderer alone, `solo`).
//!
//! The game reads some results without a label (the culling's masks and counts, the engine's
//! readbacks) and waits here for the builder (`solo::wait_writes`). Until a list is walked nothing told
//! whether it writes what is read, so a read waited until all that was handed over was walked: 14 of a
//! frame's 42 ms, though each time the last write there had long arrived (run 20261219-070815). Now a
//! thread of its own goes through each list as it comes, following the compute registers alone, and
//! notes the ranges its programs and the command processor may write (`Plan`). A read waits for the
//! lists that write there, and for no other.
//!
//! What it cannot tell (a table the card has written and guest memory has not, a wait the CPU has not
//! released, behind which a table may not be written yet, a branch) makes the list one that may write
//! anything. `DS_HALF_ALONE_SCAN=check` compares every range the builder then writes with its list's
//! plan; `0` switches the scan off, every read waits for all the lists again.
//!
//! The programs are found here first as well (`program`, shared with the builder): read from the game's
//! memory and analysed ahead of the builder. A shader object the game makes where another was drops what
//! was made there (`registered`), as the current renderer does since 2026-12-11.

use super::pages;
use super::shadow::{self, Prog};
use ::native::pm4::{op, Command, DrawState, Regs, Space};
use ::native::record::{Memory, Writer};
use agc::tape::{List, Op, Snapshot, Space as TSpace};
use parking_lot::{Mutex, RwLock};
use std::sync::atomic::{AtomicU64, Ordering::*};
use std::sync::{Arc, OnceLock};

type Map<K, V> = crate::gpu::fx::Map<K, V>;

/// A program and its record writer, or nothing that can be made there.
pub(super) type Made = Option<(&'static Prog, &'static Writer<'static>)>;
type Key = (u64, u8, u16);

static PROGS: RwLock<Option<(Map<Key, Made>, crate::gpu::fx::Set<u64>)>> = RwLock::new(None);
/// Raised as programs are dropped: what a thread kept of them for itself counts no more.
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// The program at `addr` for a stage's kind with this many user words, made at its first use.
fn program(key: Key) -> Made {
    if let Some(m) = PROGS.read().as_ref().and_then(|g| g.0.get(&key).copied()) {
        return m;
    }
    let (addr, kind, nuser) = key;
    let dropped = DROPPED.load(Acquire);
    let made = match shadow::read_and_make(kind, addr, nuser) {
        Ok((p, _)) => Some(shadow::keep(Box::new(p))),
        Err(e) => {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Relaxed) < 8 {
                crate::warn!("half: frame builder: no program for kind {kind} at {addr:#x}: {e}");
            }
            None
        }
    };
    let mut g = PROGS.write();
    let g = g.get_or_insert_with(Default::default);
    // (Another shader put there while this one was read: not kept.)
    if DROPPED.load(Acquire) != dropped {
        return made;
    }
    g.1.insert(addr);
    *g.0.entry(key).or_insert(made)
}

/// A thread's own table of them.
#[derive(Default)]
pub(super) struct Progs {
    by: Map<Key, Made>,
    at: u64,
}

impl Progs {
    pub(super) fn get(&mut self, addr: u64, kind: u8, nuser: u16) -> Made {
        let now = DROPPED.load(Acquire);
        if self.at != now {
            self.by.clear();
            self.at = now;
        }
        *self.by.entry((addr, kind, nuser)).or_insert_with(|| program((addr, kind, nuser)))
    }

    /// Those met since the last drop.
    pub(super) fn all(&self) -> impl Iterator<Item = (&'static Prog, &'static Writer<'static>)> + '_ {
        self.by.values().flatten().copied()
    }
}

/// The game made a shader object whose program is at `addr`: what was made of the code there before is
/// another shader's.
pub(crate) fn registered(addr: u64) {
    if !PROGS.read().as_ref().is_some_and(|g| g.1.contains(&addr)) {
        return;
    }
    if let Some(g) = PROGS.write().as_mut() {
        g.1.remove(&addr);
        g.0.retain(|k, _| k.0 != addr);
        DROPPED.fetch_add(1, AcqRel);
    }
}

/// `DS_HALF_ALONE_SCAN`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum How {
    Off,
    On,
    Check,
}

pub fn how() -> How {
    static H: OnceLock<How> = OnceLock::new();
    *H.get_or_init(|| match std::env::var("DS_HALF_ALONE_SCAN").ok().as_deref() {
        Some("0") => How::Off,
        Some("check") => How::Check,
        _ => How::On,
    })
}

/// What a list may write: ranges in order, apart from each other (from, to), or anything.
#[derive(Default, Debug)]
pub struct Plan {
    ranges: Vec<(u64, u64)>,
    pub anything: bool,
    /// The waits on memory the CPU had released as the list was scanned, and the moment then.
    pub met: Vec<u64>,
    pub moment: u32,
}

impl Plan {
    fn of(mut v: Vec<(u64, u64)>, anything: bool, met: Vec<u64>) -> Plan {
        v.sort_unstable();
        let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(v.len());
        for (a, b) in v {
            match ranges.last_mut() {
                Some(l) if a <= l.1 => l.1 = l.1.max(b),
                _ => ranges.push((a, b)),
            }
        }
        // (A moment after the CPU's release: the thread that looks ahead looks for it, and the builder
        // finds what the CPU wrote before it there when it comes to the wait.)
        let moment = if met.is_empty() { 0 } else { super::solo::moment() };
        Plan { ranges, anything, met, moment }
    }

    /// Whether it may write in guest [a, a + n).
    pub fn writes(&self, a: u64, n: u64) -> bool {
        if self.anything {
            return true;
        }
        let i = self.ranges.partition_point(|r| r.1 <= a);
        self.ranges.get(i).is_some_and(|r| r.0 < a.saturating_add(n))
    }

    /// Whether all of guest [a, a + n) is among what it may write.
    pub fn covers(&self, a: u64, n: u64) -> bool {
        let i = self.ranges.partition_point(|r| r.1 <= a);
        self.anything || n == 0 || self.ranges.get(i).is_some_and(|r| r.0 <= a && r.1 >= a.saturating_add(n))
    }
}

/// Guest memory as the scan reads a table: what the card has and guest memory does not is told.
struct Tables {
    behind: bool,
}

impl Memory for Tables {
    fn read(&mut self, addr: u64, out: &mut [u32]) -> bool {
        self.behind |= pages::behind(addr, 4 * out.len() as u64);
        shadow::Guest.read(addr, out)
    }

    fn direct(&mut self, addr: u64, n: u64) -> bool {
        !pages::behind(addr, n) && shadow::guest_mapped(addr, n)
    }
}

/// Lists scanned, their nanoseconds, the ranges noted; those that may write anything, by why: a table
/// behind the card or not readable, a wait the CPU has not released, a branch.
pub static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// With the check: the ranges the builder wrote that were compared, and those its list's plan lacked.
pub static CHECKED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[derive(Default)]
struct Scan {
    queues: Map<u32, (Regs, DrawState)>,
    progs: Progs,
    /// The labels the card's own commands write, as far as they were met.
    labels: crate::gpu::fx::Set<u64>,
}

impl Scan {
    fn list(&mut self, queue: u32, s: &Snapshot) -> Plan {
        let (mut regs, mut ds) = self.queues.remove(&queue).unwrap_or_default();
        let mut out: Vec<(u64, u64)> = Vec::new();
        let mut unsure = 0usize;
        let mut released: Vec<u64> = Vec::new();
        let mut tops = s.top.iter();
        let mut stack: Vec<(&List, usize)> = Vec::new();
        let mut chains = 0u32;
        loop {
            let Some(top) = stack.last_mut() else {
                match tops.next() {
                    Some(&t) => {
                        stack.push((&s.lists[t], 0));
                        continue;
                    }
                    None => break,
                }
            };
            let l = top.0;
            let Some(e) = l.entries.get(top.1) else {
                stack.pop();
                continue;
            };
            top.1 += 1;
            // (The context registers decide nothing here.)
            if matches!(e.op, Op::Set { space: TSpace::Context, .. } | Op::Pairs { space: TSpace::Context, .. } | Op::ClearState | Op::Nop) {
                continue;
            }
            match super::tape::apply(e, l, &mut regs, &mut ds) {
                Some(Command::Dispatch { .. } | Command::DispatchIndirect { .. }) => self.writes(0, &regs, &mut out, &mut unsure),
                Some(Command::Draw { .. } | Command::DrawIndirect { .. }) => {
                    self.writes(2, &regs, &mut out, &mut unsure);
                    self.writes(1, &regs, &mut out, &mut unsure);
                }
                Some(Command::Effect { op, ref payload }) => self.effect(op, payload, &mut out, &mut unsure, &mut released),
                // (The texture statistics.)
                Some(Command::Private { op: 10, args }) if args.len() >= 4 => {
                    let a = args[0] as u64 | (args[1] as u64) << 32;
                    out.push((a, a + crate::gpu::lodstats::BUFFER_BYTES));
                }
                // (A branch: the buffer its compare picks now; by the time it runs it may be the other.)
                Some(Command::Private { op: 8, args }) => {
                    unsure = unsure.max(3);
                    if let Some(x) = shadow::branch_pick(&args).and_then(|(a, n)| s.list(a, n)) {
                        if stack.len() <= 4 {
                            stack.push((x, 0));
                        }
                    }
                }
                Some(Command::Call { addr, dwords, chain }) => {
                    if let Some(x) = s.list(addr, dwords) {
                        if chain && chains < 65536 {
                            chains += 1;
                            if let Some(t) = stack.last_mut() {
                                *t = (x, 0);
                            }
                        } else if !chain && stack.len() <= 4 {
                            stack.push((x, 0));
                        }
                    }
                }
                _ => {}
            }
        }
        self.queues.insert(queue, (regs, ds));
        STATS[2].fetch_add(out.len() as u64, Relaxed);
        if unsure > 0 {
            STATS[2 + unsure].fetch_add(1, Relaxed);
        }
        Plan::of(out, unsure > 0, released)
    }

    /// What the program of a stage may write, as the registers stand.
    fn writes(&mut self, kind: u8, regs: &Regs, out: &mut Vec<(u64, u64)>, unsure: &mut usize) {
        let (pgm, rsrc2, user_reg, user_max) = shadow::stage_regs(kind);
        let addr = (regs.get(Space::Sh, pgm) as u64 | (regs.get(Space::Sh, pgm + 1) as u64 & 0xFF) << 32) << 8;
        if addr == 0 {
            return;
        }
        let nuser = shadow::user_count(kind, regs.get(Space::Sh, rsrc2));
        let Some((p, w)) = self.progs.get(addr, kind, nuser) else { return };
        if !p.writes {
            return;
        }
        let mut user = [0u32; 32];
        let n = (nuser as usize).min(user_max).min(32);
        user[..n].iter_mut().enumerate().for_each(|(k, u)| *u = regs.get(Space::Sh, user_reg + k as u32));
        let mut mem = Tables { behind: false };
        let all = w.written_ranges(&user[..n], addr, &mut mem, &mut |a, n| out.push((a, a + n.min(256 << 20))));
        if !all || mem.behind {
            *unsure = (*unsure).max(1);
        }
    }

    /// What the command processor may write, and the waits behind which the CPU may still be at work.
    fn effect(&mut self, o: u32, p: &[u32], out: &mut Vec<(u64, u64)>, unsure: &mut usize, released: &mut Vec<u64>) {
        let w = |k: usize| p.get(k).copied().unwrap_or(0);
        let a64 = |lo: u32, hi: u32| lo as u64 | (hi as u64) << 32;
        match o {
            op::RELEASE_MEM => {
                let a = a64(w(2) & !3, w(3));
                self.labels.insert(a);
                self.labels.insert(a + 4);
                out.push((a, a + 8));
            }
            op::WRITE_DATA => {
                let a = a64(w(1), w(2)) & !3;
                let n = 4 * p.len().saturating_sub(3).max(1) as u64;
                (0..n / 4).for_each(|k| _ = self.labels.insert(a + 4 * k));
                out.push((a, a + n));
            }
            op::COPY_DATA => {
                let a = a64(w(3), w(4));
                out.push((a, a + 8));
            }
            op::DMA_DATA => {
                let a = a64(w(3), w(4));
                out.push((a, a + (w(5) & 0x03FF_FFFF) as u64));
            }
            op::WAIT_REG_MEM | op::WAIT_REG_MEM64 if (w(0) >> 4) & 3 == 1 => {
                let wide = o == op::WAIT_REG_MEM64;
                let a = ::native::pm4::wait_addr(w(1), w(2), wide);
                if met(a, wide, p) {
                    released.push(a);
                } else if !self.labels.contains(&a) {
                    *unsure = (*unsure).max(2);
                }
            }
            _ => {}
        }
    }
}

/// Whether a wait's memory is as it waits for now.
fn met(a: u64, wide: bool, p: &[u32]) -> bool {
    let w = |k: usize| p.get(k).copied().unwrap_or(0) as u64;
    if !crate::gpu::cp::guest_readable(a, if wide { 8 } else { 4 }) {
        return false;
    }
    // SAFETY: readable memory of the game's (checked above).
    let v = if wide { unsafe { std::ptr::read_volatile(a as *const u64) } } else { unsafe { std::ptr::read_volatile(a as *const u32) as u64 } };
    let (r, m) = if wide { (w(3) | w(4) << 32, w(5) | w(6) << 32) } else { (w(3), w(4)) };
    let (v, r) = (v & m, r & m);
    match w(0) & 7 {
        1 => v < r,
        2 => v <= r,
        3 => v == r,
        4 => v != r,
        5 => v >= r,
        6 => v > r,
        _ => true,
    }
}

static TX: OnceLock<Mutex<std::sync::mpsc::Sender<(u64, u32, Arc<Snapshot>)>>> = OnceLock::new();

/// Submission `n` of `queue` handed over, in the engine's thread: scanned by the scan's own, in their
/// order (`solo::scanned`).
pub fn hand(n: u64, queue: u32, s: &Arc<Snapshot>) {
    if how() == How::Off {
        return;
    }
    let tx = TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<(u64, u32, Arc<Snapshot>)>();
        let _ = std::thread::Builder::new().name("native-scan".into()).spawn(move || {
            crate::thread::pin_native();
            let mut s = Scan::default();
            for (n, queue, snap) in rx {
                let t = std::time::Instant::now();
                let plan = s.list(queue, &snap);
                STATS[0].fetch_add(1, Relaxed);
                STATS[1].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
                super::solo::scanned(n, plan);
            }
        });
        Mutex::new(tx)
    });
    let _ = tx.lock().send((n, queue, s.clone()));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_a_plan_writes() {
        let p = Plan::of(vec![(0x2000, 0x2100), (0x1000, 0x1800), (0x1800, 0x1900), (0x1400, 0x1500)], false, Vec::new());
        assert_eq!(p.ranges, [(0x1000, 0x1900), (0x2000, 0x2100)]);
        for (a, n, w, c) in [(0x0f00, 0x100, false, false), (0x0f00, 0x101, true, false), (0x18ff, 1, true, true), (0x1900, 0x700, false, false), (0x1900, 0x701, true, false), (0x2000, 0x100, true, true), (0x2000, 0x101, true, false), (0x2100, 64, false, false), (0x1000, 0x2000, true, false)] {
            assert_eq!((p.writes(a, n), p.covers(a, n)), (w, c), "{a:#x}+{n:#x}");
        }
        let any = Plan::of(Vec::new(), true, Vec::new());
        assert!(any.writes(5, 1) && any.covers(5, 1));
        assert!(!Plan::default().writes(0, u64::MAX));
    }
}
