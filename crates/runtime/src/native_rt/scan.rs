//! The lists the engine hands over gone through once, ahead of the builder (`frame`): its commands made
//! ready (`Stream`), and what they will write of the game's memory (`Plan`).
//!
//! **The commands.** What a draw or dispatch needs of the list and of the game's own memory alone is
//! worked out here: the registers, the programs, the draw's state and arguments, and the record's words
//! gathered through the game's tables (`Ready`). The builder does what takes the card: images and
//! samplers given their places (`Ask`), memory brought over, the commands recorded. A table the card has
//! written and guest memory has not is left to the builder (`Stage::ready` None), and so is one where a
//! result of the card's has come since it was read here (`Stream::spans`, `pages::unchanged`). Alone this runs on a thread of its own, the
//! engine being submissions ahead; beside the current renderer the builder runs it itself, so that the
//! comparison of every frame there covers it too.
//!
//! **What they write.**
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

use super::draws;
use super::pages;
use super::shadow::{self, Prog};
use ::native::exec::Groups;
use ::native::pm4::{op, Command, DrawState, Regs, Space, Words};
use ::native::record::{Memory, Registry, Sources, View, Writer};
use agc::tape::{List, Op, Snapshot};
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

}

/// A program met so far by its hash.
pub(super) fn named(hash: u64) -> Made {
    PROGS.read().as_ref().and_then(|g| g.0.values().flatten().find(|(p, _)| p.hash == hash).copied())
}

/// A stage of a draw or dispatch: its program, its code's address, its user words (`Stream::words`, the
/// first and how many) and its record as far as it could be made ahead.
pub(super) struct Stage {
    pub p: &'static Prog,
    pub w: &'static Writer<'static>,
    pub code: u64,
    pub user: (u32, u32),
    pub ready: Option<Ready>,
}

/// A stage's record made ahead: where its parts lie in the stream (the first and how many).
#[derive(Clone, Copy)]
pub(super) struct Ready {
    /// Its words, the places of images and samplers numbered by their asks (`TAG`).
    pub rec: (u32, u32),
    pub ranges: (u32, u32),
    pub gpu: (u32, u32),
    pub asks: (u32, u32),
    /// The guest memory it was read from.
    pub spans: (u32, u32),
}

/// What a record asks the builder for a place of.
pub(super) enum Ask {
    Image([u32; 8], View),
    Sampler([u32; 4], bool),
    None(View),
}

/// A record's word that stands for the place of ask `word & !TAG`.
pub(super) const TAG: u32 = 0xFE00_0000;

/// A list's command as the builder takes it.
pub(super) enum Cmd {
    Draw { vs: Stage, ps: Option<Stage>, plan: Result<draws::Plan, &'static str> },
    Dispatch { cs: Stage, groups: Groups, wave64: bool, local: [u32; 3], rsrc2: u32 },
    /// A draw (true) or dispatch without a program.
    Left(bool),
    Effect { op: u32, payload: Words },
    Private { op: u32, args: Words },
}

/// A submission's commands in their order, calls and chains followed, and what they refer to.
#[derive(Default)]
pub struct Stream {
    pub(super) cmds: Vec<Cmd>,
    pub(super) words: Vec<u32>,
    pub(super) ranges: Vec<(usize, u64, u64)>,
    pub(super) gpu: Vec<(u64, u32)>,
    pub(super) asks: Vec<Ask>,
    pub(super) spans: Vec<(u64, u32)>,
    /// The landings done before any of them was read (`pages::landings`).
    pub(super) seq: u64,
}

/// Streams' room to use again: a courtyard frame's are ~8 MB.
static ROOM: Mutex<Vec<Box<Stream>>> = Mutex::new(Vec::new());

impl Stream {
    fn new() -> Box<Stream> {
        ROOM.lock().pop().unwrap_or_default()
    }

    /// Walked to its end.
    pub fn done(mut self: Box<Stream>) {
        self.cmds.clear();
        self.words.clear();
        self.ranges.clear();
        self.gpu.clear();
        self.asks.clear();
        self.spans.clear();
        let mut g = ROOM.lock();
        if g.len() < 64 {
            g.push(self);
        }
    }
}

/// Guest memory as a record is gathered from it ahead, each span noted: what the card has and guest
/// memory has not is left.
struct Own<'a> {
    spans: &'a mut Vec<(u64, u32)>,
    left: bool,
}

impl Memory for Own<'_> {
    fn read(&mut self, addr: u64, out: &mut [u32]) -> bool {
        let n = 4 * out.len() as u64;
        if pages::behind(addr, n) || !shadow::guest_mapped(addr, n) {
            self.left = true;
            return false;
        }
        self.spans.push((addr, n as u32));
        shadow::Guest.read(addr, out)
    }

    fn direct(&mut self, addr: u64, n: u64) -> bool {
        if pages::behind(addr, n) || !shadow::guest_mapped(addr, n) {
            return false;
        }
        self.spans.push((addr, n as u32));
        true
    }
}

/// The registry of a record made ahead: every place asked for noted, its number in the record.
struct Asked<'a> {
    asks: &'a mut Vec<Ask>,
    first: usize,
}

impl Asked<'_> {
    fn ask(&mut self, a: Ask) -> u32 {
        self.asks.push(a);
        TAG | (self.asks.len() - 1 - self.first) as u32
    }
}

impl Registry for Asked<'_> {
    fn image(&mut self, t: &[u32; 8], view: View) -> Result<u32, String> {
        Ok(self.ask(Ask::Image(*t, view)))
    }
    fn sampler(&mut self, s: &[u32; 4], compare: bool) -> Result<u32, String> {
        Ok(self.ask(Ask::Sampler(*s, compare)))
    }
    fn none(&mut self, view: View) -> u32 {
        self.ask(Ask::None(view))
    }
    fn address(&mut self, addr: u64, size: u64) -> Option<(u64, u64)> {
        shadow::reg_address(addr, size)
    }
    fn zero_page(&self) -> u64 {
        0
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
/// behind the card or not readable, a wait the CPU has not released, a branch. The stages whose record
/// was made ahead, and those left to the builder.
pub static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// With the check: the ranges the builder wrote that were compared, and those its list's plan lacked.
pub static CHECKED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[derive(Default)]
pub(super) struct Scan {
    queues: Map<u32, (Regs, DrawState)>,
    /// Each queue's context stack (the port's private op 12).
    stacks: Map<u32, Vec<Vec<u32>>>,
    progs: Progs,
    srcs: Sources,
    /// The last draw's state and what it was made from: the register file and its context registers'
    /// version, the primitive type, the pixel program's exports, whether a stage writes memory and
    /// whether indices are read. Draws in a row share it.
    state: Option<((u64, u64, u32, Option<u32>, bool, bool), Arc<draws::PlanState>)>,
    /// The labels the card's own commands write, as far as they were met.
    labels: crate::gpu::fx::Set<u64>,
}

impl Scan {
    pub(super) fn list(&mut self, queue: u32, s: &Snapshot) -> (Plan, Box<Stream>) {
        let (mut regs, mut ds) = self.queues.remove(&queue).unwrap_or_default();
        let mut st = Stream::new();
        st.seq = pages::landings();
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
            if matches!(e.op, Op::Nop) {
                continue;
            }
            match super::tape::apply(e, l, &mut regs, &mut ds) {
                Some(Command::Dispatch { groups, initiator }) => self.dispatch(&regs, Groups::Direct(groups), initiator, &mut st, &mut out, &mut unsure),
                Some(Command::DispatchIndirect { addr, initiator }) => self.dispatch(&regs, Groups::Indirect(addr), initiator, &mut st, &mut out, &mut unsure),
                Some(c @ (Command::Draw { .. } | Command::DrawIndirect { .. })) => self.draw(&regs, &ds, &c, &mut st, &mut out, &mut unsure),
                Some(Command::ClearState) => shadow::clear_context(&mut regs),
                Some(Command::Effect { op, payload }) => {
                    self.effect(op, &payload, &mut out, &mut unsure, &mut released);
                    st.cmds.push(Cmd::Effect { op, payload });
                }
                // (The context stack, as the pre-walk keeps it: a pass's pushed and cleared registers come
                // back when it pops them.)
                Some(Command::Private { op: 12, args }) => {
                    let stack = self.stacks.entry(queue).or_default();
                    match args.first().copied() {
                        Some(0) => shadow::clear_context(&mut regs),
                        Some(1) => stack.push(regs.ctx.clone()),
                        Some(2) => {
                            if let Some(c) = stack.pop() {
                                regs.ctx = c;
                                regs.ctx_changed();
                            }
                        }
                        Some(3) => {
                            stack.push(regs.ctx.clone());
                            shadow::clear_context(&mut regs);
                        }
                        _ => {}
                    }
                }
                // (The Agc branch, the buffer its compare picks, as the pre-walk takes it. Picked now, by
                // the memory as it is: none was met in the courtyard, said when one is.)
                Some(Command::Private { op: 8, args }) => {
                    unsure = unsure.max(3);
                    static N: AtomicU64 = AtomicU64::new(0);
                    if N.fetch_add(1, Relaxed) < 8 {
                        let cmp = args.get(1).copied().unwrap_or(0) as u64 | (args.get(2).copied().unwrap_or(0) as u64) << 32;
                        crate::warn!("half: frame builder: a branch on {cmp:#x} taken as its list was scanned{}", if pages::behind(cmp, 8) { ": what the card wrote there is not in guest memory" } else { "" });
                    }
                    if let Some(x) = shadow::branch_pick(&args).and_then(|(a, n)| s.list(a, n)) {
                        if stack.len() <= 4 {
                            stack.push((x, 0));
                        }
                    }
                }
                Some(Command::Private { op, args }) => {
                    // (The texture statistics.)
                    if op == 10 && args.len() >= 4 {
                        let a = args[0] as u64 | (args[1] as u64) << 32;
                        out.push((a, a + crate::gpu::lodstats::BUFFER_BYTES));
                    }
                    st.cmds.push(Cmd::Private { op, args });
                }
                // (A chain goes on in the list it names, not back.)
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
        (Plan::of(out, unsure > 0, released), st)
    }

    fn dispatch(&mut self, regs: &Regs, groups: Groups, initiator: u32, st: &mut Stream, out: &mut Vec<(u64, u64)>, unsure: &mut usize) {
        let Some(cs) = self.stage(0, regs, st, out, unsure) else {
            st.cmds.push(Cmd::Left(false));
            return;
        };
        st.cmds.push(Cmd::Dispatch { cs, groups, wave64: initiator & (1 << 15) == 0, local: shadow::dispatch_local(regs), rsrc2: regs.get(Space::Sh, 0x213) });
    }

    fn draw(&mut self, regs: &Regs, ds: &DrawState, c: &Command, st: &mut Stream, out: &mut Vec<(u64, u64)>, unsure: &mut usize) {
        let Some(vs) = self.stage(2, regs, st, out, unsure) else {
            st.cmds.push(Cmd::Left(true));
            return;
        };
        let ps = self.stage(1, regs, st, out, unsure);
        // (The state of the draw before where its registers are those.)
        let writes = vs.p.writes || ps.as_ref().is_some_and(|p| p.p.writes);
        let of = (regs.id, regs.ctx_ver, regs.get(Space::Uconfig, 0x242), ps.as_ref().map(|p| p.p.mrt), writes, draws::draw_indexed(c).unwrap_or(false));
        let state = match &self.state {
            Some((o, s)) if *o == of => Ok(s.clone()),
            _ => draws::plan_state(regs, of.3, writes, of.5).map(|s| {
                let s = Arc::new(s);
                self.state = Some((of, s.clone()));
                s
            }),
        };
        let plan = state.and_then(|s| draws::plan_args(regs, ds, c, s));
        st.cmds.push(Cmd::Draw { vs, ps, plan });
    }

    /// A stage's program as the registers stand, what it may write noted, and its record as far as the
    /// game's own memory gives it.
    fn stage(&mut self, kind: u8, regs: &Regs, st: &mut Stream, out: &mut Vec<(u64, u64)>, unsure: &mut usize) -> Option<Stage> {
        let (pgm, rsrc2, user_reg, user_max) = shadow::stage_regs(kind);
        let code = (regs.get(Space::Sh, pgm) as u64 | (regs.get(Space::Sh, pgm + 1) as u64 & 0xFF) << 32) << 8;
        if code == 0 {
            return None;
        }
        let nuser = shadow::user_count(kind, regs.get(Space::Sh, rsrc2));
        let (p, w) = self.progs.get(code, kind, nuser)?;
        let n = (nuser as usize).min(user_max).min(32);
        let at = st.words.len();
        match regs.sh.get(user_reg as usize..user_reg as usize + n) {
            Some(u) => st.words.extend_from_slice(u),
            None => st.words.extend((0..n).map(|k| regs.get(Space::Sh, user_reg + k as u32))),
        }
        let user: [u32; 32] = std::array::from_fn(|k| if k < n { st.words[at + k] } else { 0 });
        let user = &user[..n];
        // (Behind a wait the CPU has not released its tables may not be written yet.)
        let ready = if *unsure == 2 { None } else { self.ready(p, w, code, user, st) };
        STATS[6 + ready.is_none() as usize].fetch_add(1, Relaxed);
        if p.writes {
            match &ready {
                Some(r) => out.extend(st.ranges[r.ranges.0 as usize..][..r.ranges.1 as usize].iter().filter(|x| x.2 > 0 && p.plan.resources.get(x.0).is_some_and(|r| r.written)).map(|x| (x.1, x.1 + x.2.min(256 << 20)))),
                None => {
                    let mut mem = Tables { behind: false };
                    let all = w.written_ranges(user, code, &mut mem, &mut |a, n| out.push((a, a + n.min(256 << 20))));
                    if !all || mem.behind {
                        *unsure = (*unsure).max(1);
                    }
                }
            }
        }
        Some(Stage { p, w, code, user: (at as u32, n as u32), ready })
    }

    /// The stage's record gathered ahead (`Ready`), or None where the builder has to: a table the card has
    /// and guest memory has not, one not readable now, a program that binds tables of images.
    fn ready(&mut self, p: &'static Prog, w: &'static Writer<'static>, code: u64, user: &[u32], st: &mut Stream) -> Option<Ready> {
        use rdna::translate::native::HandleKind;
        if p.layout.handles.iter().any(|h| matches!(h.kind, HandleKind::Table { .. })) {
            return None;
        }
        let (rec, ranges, gpu, asks, spans) = (st.words.len(), st.ranges.len(), st.gpu.len(), st.asks.len(), st.spans.len());
        let n = w.dwords();
        st.words.resize(rec + n, 0);
        self.srcs.lean = true;
        let mut mem = Own { spans: &mut st.spans, left: false };
        let mut reg = Asked { asks: &mut st.asks, first: asks };
        let ok = w.write_ex(user, code, &mut mem, &mut reg, &mut st.words[rec..], Some(&mut self.srcs)).is_ok() && !mem.left;
        if !ok {
            st.words.truncate(rec);
            st.asks.truncate(asks);
            st.spans.truncate(spans);
            return None;
        }
        st.ranges.extend_from_slice(&self.srcs.ranges);
        st.gpu.extend_from_slice(&self.srcs.gpu);
        let of = |from: usize, to: usize| (from as u32, (to - from) as u32);
        Some(Ready { rec: of(rec, rec + n), ranges: of(ranges, st.ranges.len()), gpu: of(gpu, st.gpu.len()), asks: of(asks, st.asks.len()), spans: of(spans, st.spans.len()) })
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

type Handed = (u64, u32, Arc<Snapshot>, u32, bool);
static TX: OnceLock<Mutex<std::sync::mpsc::Sender<Handed>>> = OnceLock::new();

/// Alone: submission `n` of `queue` handed over at `moment`, a frame's flip in it or not (the engine's
/// thread): gone through by the scan's own thread, in their order, what it may write told
/// (`solo::scanned`), its commands on to the builder (`frame::commands`).
pub fn hand(n: u64, queue: u32, s: &Arc<Snapshot>, moment: u32, flip: bool) {
    let tx = TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Handed>();
        let _ = std::thread::Builder::new().name("native-scan".into()).spawn(move || {
            crate::thread::pin_native();
            let mut s = Scan::default();
            for (n, queue, snap, moment, flip) in rx {
                let t = std::time::Instant::now();
                let (mut plan, stream) = s.list(queue, &snap);
                STATS[0].fetch_add(1, Relaxed);
                STATS[1].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
                plan.anything |= how() == How::Off;
                super::solo::scanned(n, plan);
                super::frame::commands(queue, snap, stream, moment, flip);
            }
        });
        Mutex::new(tx)
    });
    let _ = tx.lock().send((n, queue, s.clone(), moment, flip));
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
