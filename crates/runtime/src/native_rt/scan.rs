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
//! **Sections.** The scan's thread follows the registers and finds the programs; the records, most of the
//! work, are made apart from that: a list is cut into sections of up to `STAGES` stages, and whoever comes
//! first makes a section's records (`Maker`), one of a few helpers or the builder once it is there. On one
//! thread it all took 20 ms of a courtyard frame's 41, and the game's reads wait for it (run
//! 20261219-084304).
//!
//! **Their memory** is the section's, not each command's: what its commands read and write and which of the
//! card's pages they need, each range once, for the builder to see to before the first of them. A section
//! ends at a wait, so the CPU's memory is one and the same for all of it, as it was when the list was
//! handed over or the wait released.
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
use super::exec::{SPAN_BASE, SPAN_END};
use super::pages;
use super::shadow::{self, Prog};
use ::native::exec::Groups;
use ::native::pm4::{op, Command, DrawState, Regs, Space, Words};
use ::native::record::{Memory, Registry, Sources, View, Writer};
use agc::tape::{Op, Snapshot};
use parking_lot::{Condvar, Mutex, RwLock};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering::*};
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

/// A stage of a draw or dispatch: its program, its code's address, its user words (`Body::words`, the
/// first and how many) and its record as far as it could be made ahead.
pub(super) struct Stage {
    pub p: &'static Prog,
    pub w: &'static Writer<'static>,
    pub code: u64,
    pub user: (u32, u32),
    pub ready: Option<Ready>,
}

/// A stage's record made ahead: where its parts lie in the section (the first and how many).
#[derive(Clone, Copy)]
pub(super) struct Ready {
    /// Its words, those of its images and samplers for the builder to fill in (`Body::uses`).
    pub rec: (u32, u32),
    pub uses: (u32, u32),
    /// The guest memory it was read from.
    pub spans: (u32, u32),
    /// Its addresses are the card's (`PLACES` was there).
    pub placed: bool,
    /// It binds a table of images, whose class is that of its first entry with one: told by the finished record.
    pub tabled: bool,
}

/// Where the card has guest memory, once the builder's executor is made.
pub(super) static PLACES: OnceLock<::native::exec::Places> = OnceLock::new();

/// What a record asks the builder for a place of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum What {
    Image,
    Sampler(bool),
    None,
}

/// Such an ask: the T# (an S# and zeros) and the view the program has of it.
#[derive(Clone, Copy)]
pub(super) struct Ask {
    pub t: [u32; 8],
    pub view: View,
    pub what: What,
    /// The view and what it is as one number, and the set of places its answer is kept in by the T# and
    /// that (`frame::Memo`): worked out here, the builder only looks there.
    pub kind: u32,
    pub set: u32,
}

impl Ask {
    pub(super) fn new(t: [u32; 8], view: View, what: What) -> Ask {
        let kind = view.dim as u32
            | (view.class as u32) << 8
            | (view.depth as u32) << 10
            | (view.storage as u32) << 11
            | (view.mips as u32) << 12
            | match what {
                What::Image => 1 << 16,
                What::Sampler(compare) => 2 << 16 | (compare as u32) << 18,
                What::None => 3 << 16,
            };
        const K: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut h = kind as u64;
        for k in 0..4 {
            h = (h.rotate_left(23) ^ (t[2 * k] as u64 | (t[2 * k + 1] as u64) << 32)).wrapping_mul(K);
        }
        Ask { t, view, what, kind, set: (h >> (64 - SETS.trailing_zeros())) as u32 }
    }
}

/// A T# as far as a view goes by it (`Tsharp::decode`): without the fraction of its LOD clamp (MIN_LOD, 4.8 fixed
/// point in the second word's bits 8 to 19), of its sixth word the levels alone, its last two left out. The engine
/// hands the card's 256 counters of what is sampled round among its textures, each T# with another number in every
/// frame, and a texture that streams in has another fraction. (115 images of a courtyard frame were worked out anew
/// for that, 0.7 ms of the builder's, run 20261220-063539.)
pub(super) fn as_viewed(t: &[u32; 8]) -> [u32; 8] {
    [t[0], t[1] & !0xFF00, t[2], t[3], t[4], t[5] & 0xF0, 0, 0]
}

/// The sets of places answers are kept in, a power of two (a frame's lists name some thousands of T#s).
pub(super) const SETS: u32 = 1 << 15;

/// A record's word for an image or sampler: which of its section's (`Body::asks`), the word, and the program's
/// resource it is, plus one, where the class of the image there counts for the pipeline (`frame::classes_sig`;
/// else 0).
#[derive(Clone, Copy)]
pub(super) struct Use {
    pub ask: u32,
    pub at: u32,
    pub res: u32,
}

/// A record's word that stands for the answer of ask `word & !TAG`, until the record is whole.
const TAG: u32 = 0xFE00_0000;

/// Guest memory a record was read from.
#[derive(Clone, Copy)]
pub(super) struct Span {
    pub a: u64,
    pub n: u32,
    /// In a page the card writes in, where the words taken from it are in `Body::read` as they stood then
    /// (else `u32::MAX`), and the chain they lie behind (`Writer::parts`; `u32::MAX`: all of them).
    pub at: u32,
    pub chain: u32,
}

/// A list's command as the builder takes it.
pub(super) enum Cmd {
    Draw { vs: Stage, ps: Option<Stage>, plan: Result<draws::Plan, &'static str> },
    Dispatch { cs: Stage, groups: Groups, wave64: bool, local: [u32; 3], rsrc2: u32 },
    /// A dispatch of the engine's copy or fill, as a copy or fill of the card's own; with `DS_HALF_MOVES=check`
    /// what the dispatch before it should have done.
    Move(Move),
    /// A draw (true) or dispatch without a program.
    Left(bool),
    /// `met`: a wait on memory the CPU had released as it was scanned, a moment after that: what the CPU
    /// wrote before it released it is looked for by then (else 0).
    Effect { op: u32, payload: Words, met: u32 },
    Private { op: u32, args: Words },
}

/// Guest [to, to + n) copied from `from`, or filled with `value` (`from` 0), by program `p`, whose resource
/// `res` it is.
#[derive(Clone, Copy)]
pub(super) struct Move {
    pub p: &'static Prog,
    pub res: u32,
    pub from: u64,
    pub to: u64,
    pub n: u64,
    pub value: u32,
}

impl Cmd {
    /// What it is, for the log.
    pub(super) fn said(&self) -> String {
        match self {
            Cmd::Draw { vs, ps, plan } => format!("a draw of vs {:016x} ps {:016x}, {:?}", vs.p.hash, ps.as_ref().map_or(0, |p| p.p.hash), plan.as_ref().map(|p| p.args)),
            Cmd::Dispatch { cs, groups, .. } => format!("a dispatch of cs {:016x}, {groups:?}", cs.p.hash),
            Cmd::Move(m) => format!("{:#x} bytes at {:#x} from {:#x}", m.n, m.to, m.from),
            Cmd::Left(_) => "nothing".into(),
            Cmd::Effect { op, payload, .. } => format!("effect {op:#x} {:x?}", &payload[..payload.len().min(6)]),
            Cmd::Private { op, .. } => format!("the port's own {op}"),
        }
    }
}

/// A submission's commands in their order, calls and chains followed, in sections: there for the builder as
/// each is cut, so that it begins while the rest is gone through. (Handed over whole, the first of a frame's
/// longer lists stood for 1.4 ms with nobody at it, run 20261220-021809.)
#[derive(Default)]
pub struct Stream {
    sections: Mutex<Vec<Arc<Section>>>,
    /// Gone through to its end.
    whole: AtomicBool,
}

impl Stream {
    fn put(&self, s: Arc<Section>) {
        self.sections.lock().push(s);
        wake();
    }

    /// No section comes any more.
    fn end(&self) {
        self.whole.store(true, SeqCst);
        wake();
    }

    /// Section `k`, waited for while the list is gone through; None where it has no more.
    pub(super) fn section(&self, k: usize) -> Option<Arc<Section>> {
        loop {
            // (Asked before the sections are looked at: all of them are there then.)
            let whole = self.whole.load(SeqCst);
            if let Some(s) = self.sections.lock().get(k) {
                return Some(s.clone());
            }
            if whole || crate::gpu::shutting_down() {
                return None;
            }
            wait_for(|| self.whole.load(SeqCst) || self.sections.lock().len() > k || crate::gpu::shutting_down());
        }
    }

    /// The sections so far.
    pub(super) fn len(&self) -> usize {
        self.sections.lock().len()
    }
}

/// The stages of a section, at most, and its copies and fills.
const STAGES: u32 = 64;
const MOVES: u32 = 512;

/// The commands between two of the game's waits on the card, or a section's part of them: what they touch,
/// so that the builder records a barrier only where it is needed (`native::exec::steps`).
#[derive(Clone, Copy)]
pub(super) struct Step {
    /// Its first command.
    pub cmd: u32,
    /// One of the game's flushes or waits comes right before it (else it goes on with the step before).
    pub waits: bool,
    /// What one of its commands touches only the builder can tell.
    pub unknown: bool,
    /// The memory it reads and writes (`Body::touch`), the images it reads and writes by their address
    /// (`Body::images`): the first and how many, each in order.
    pub reads: (u32, u32),
    pub writes: (u32, u32),
    pub seen: (u32, u32),
    pub drawn: (u32, u32),
}

/// A section of a list: its commands in their order and what they refer to.
pub(super) struct Section {
    /// Its records: to be made, being made, made; its memory seen to (`memory`); the builder through it.
    state: AtomicU8,
    body: Mutex<Box<Body>>,
    list: Arc<Told>,
    /// Its number among those whose memory is seen to ahead (0: by the builder).
    pub(super) index: u64,
}

const TO_MAKE: u8 = 0;
const MAKING: u8 = 1;
const READY: u8 = 2;
const SEEN: u8 = 3;
const WALKED: u8 = 4;

#[derive(Default)]
pub(super) struct Body {
    pub(super) cmds: Vec<Cmd>,
    pub(super) words: Vec<u32>,
    /// What it reads (whole pages, from and to), what it writes (the program, its resource, the address and
    /// the bytes) and the card's pages both need (from and to).
    pub(super) reads: Vec<(u64, u64)>,
    pub(super) writes: Vec<(&'static Prog, u32, u64, u64)>,
    pub(super) claims: Vec<(u64, u64)>,
    /// The images and samplers its records name, each once, and for each record the words they go into
    /// (`Ready::uses`).
    pub(super) asks: Vec<Ask>,
    pub(super) uses: Vec<Use>,
    /// The guest memory the records were read from, and the pages it lies in (from and to, in order).
    pub(super) spans: Vec<Span>,
    pub(super) pages: Vec<(u64, u64)>,
    pub(super) read: Vec<u32>,
    /// The landings done before any of them was read (`pages::landings`).
    pub(super) seq: u64,
    /// What the command processor writes in it (address and bytes).
    pub(super) effects: Vec<(u64, u64)>,
    /// Its steps in their order, and what they touch.
    pub(super) steps: Vec<Step>,
    pub(super) touch: Vec<(u64, u64)>,
    pub(super) images: Vec<u64>,
    /// One of the game's waits comes right before its first command that draws or computes.
    waits: bool,
    /// What one of its programs writes only the builder can tell, when it comes to it.
    pub(super) alone: bool,
    /// Its number in the order of all sections and its frame; the tables its records were read from
    /// elsewhere than where they are named (`copied_from`: the address, where, the bytes).
    order: u64,
    frame: u64,
    pub(super) moved: Vec<(u64, u64, u32)>,
    /// The moment what it reads was written by.
    pub(super) moment: u32,
    /// Behind a wait the CPU had not released: its tables may not be written yet.
    unsure: bool,
    stages: u32,
    /// Its copies and fills (`Cmd::Move`). What comes after one is in another section: it may read what that
    /// copied, its tables looked for at the copy's source (`copied_from`).
    moves: u32,
}

/// Sections' room to use again.
static ROOM: Mutex<Vec<Box<Body>>> = Mutex::new(Vec::new());

impl Body {
    fn new(moment: u32, unsure: bool, waits: bool) -> Box<Body> {
        let mut b = ROOM.lock().pop().unwrap_or_default();
        (b.moment, b.unsure, b.stages, b.moves, b.alone, b.waits) = (moment, unsure, 0, 0, false, waits);
        b
    }

    /// Walked to its end.
    pub(super) fn done(mut self: Box<Body>) {
        self.cmds.clear();
        self.words.clear();
        self.reads.clear();
        self.writes.clear();
        self.claims.clear();
        self.asks.clear();
        self.uses.clear();
        self.spans.clear();
        self.pages.clear();
        self.read.clear();
        self.effects.clear();
        self.steps.clear();
        self.touch.clear();
        self.images.clear();
        self.moved.clear();
        let mut g = ROOM.lock();
        if g.len() < 1024 {
            g.push(self);
        }
    }
}

/// What a list may write and what it names, gathered as its sections are made; told once all are
/// (`solo::scanned`).
struct Told {
    /// The list's number (0: beside the current renderer, nobody asks).
    n: u64,
    /// The sections not made yet, and one for the scan's own thread.
    left: AtomicU32,
    sum: Mutex<Sum>,
}

#[derive(Default)]
struct Sum {
    out: Vec<(u64, u64)>,
    names: Vec<u32>,
    vague: bool,
    /// It may write anything, by why (`STATS`).
    unsure: usize,
}

impl Told {
    fn add(&self, out: &mut Vec<(u64, u64)>, names: &mut Names, unsure: usize) {
        if self.n != 0 {
            let mut g = self.sum.lock();
            g.out.append(out);
            g.names.append(&mut names.list);
            g.vague |= names.vague;
            g.unsure = g.unsure.max(unsure);
        }
        out.clear();
        names.list.clear();
        if self.left.fetch_sub(1, AcqRel) != 1 || self.n == 0 {
            return;
        }
        let s = std::mem::take(&mut *self.sum.lock());
        STATS[2].fetch_add(s.out.len() as u64, Relaxed);
        if s.unsure > 0 {
            STATS[2 + s.unsure].fetch_add(1, Relaxed);
        }
        let mut plan = Plan::of(s.out, s.unsure > 0 || how() == How::Off);
        plan.names = s.names;
        plan.names.sort_unstable();
        plan.names.dedup_by_key(|m| *m >> 8);
        plan.vague = s.vague;
        super::solo::scanned(self.n, plan);
    }
}

/// The sections to make, for the helpers.
static TO_DO: Mutex<std::collections::VecDeque<Arc<Section>>> = Mutex::new(std::collections::VecDeque::new());
static MORE: Condvar = Condvar::new();
/// The builder waits for a section another makes.
static MADE: Condvar = Condvar::new();
static MADE_GATE: Mutex<()> = Mutex::new(());
static WAITING: AtomicU32 = AtomicU32::new(0);

/// `DS_HALF_HELPERS=<n>`: the threads that make records beside the scan's and the builder's; by the
/// processor's size otherwise.
fn helpers() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_HALF_HELPERS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get() / 6).clamp(1, 4)))
}

fn start_helpers() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        for _ in 0..helpers() {
            let _ = std::thread::Builder::new().name("native-make".into()).spawn(|| {
                crate::thread::pin_native();
                let mut m = Maker::default();
                while !crate::gpu::shutting_down() {
                    let next = {
                        let mut g = TO_DO.lock();
                        if g.is_empty() {
                            MORE.wait_for(&mut g, std::time::Duration::from_millis(50));
                        }
                        g.pop_front()
                    };
                    if let Some(s) = next {
                        m.make(&s);
                    }
                }
            });
        }
    });
}

/// Waits until `there`, which whoever makes it so tells (`wake`).
pub(super) fn wait_for(there: impl Fn() -> bool) {
    let t = std::time::Instant::now();
    while !there() {
        if t.elapsed() < std::time::Duration::from_micros(30) {
            std::hint::spin_loop();
            continue;
        }
        WAITING.fetch_add(1, SeqCst);
        let mut g = MADE_GATE.lock();
        if !there() {
            MADE.wait_for(&mut g, std::time::Duration::from_millis(1));
        }
        drop(g);
        WAITING.fetch_sub(1, SeqCst);
    }
}

/// The threads that wait for a section to be walked.
static WALKERS: AtomicU64 = AtomicU64::new(0);

/// `wait_for`, where a section's walk is among what is waited for.
pub(super) fn wait_walked(there: impl Fn() -> bool) {
    WALKERS.fetch_add(1, SeqCst);
    wait_for(there);
    WALKERS.fetch_sub(1, SeqCst);
}

/// Something a thread may wait for (`wait_for`) is so now, its store done.
pub(super) fn wake() {
    if WAITING.load(SeqCst) != 0 {
        drop(MADE_GATE.lock());
        MADE.notify_all();
    }
}

impl Section {
    /// Waits until it is in `state` or beyond.
    fn wait(&self, state: u8) {
        wait_for(|| self.state.load(SeqCst) >= state);
    }

    fn reach(&self, state: u8) {
        self.state.store(state, SeqCst);
        wake();
    }

    /// Its records made: by now, here, or waited for.
    pub(super) fn made(&self, m: &mut Maker) {
        if !m.make(self) {
            self.wait(READY);
        }
    }

    pub(super) fn body(&self) -> parking_lot::MutexGuard<'_, Box<Body>> {
        self.body.lock()
    }

    /// Its memory is seen to.
    pub(super) fn seen(&self) {
        self.reach(SEEN);
    }

    /// Its body for the builder, its records made and its memory seen to where that is done ahead.
    pub(super) fn take(&self, m: &mut Maker) -> Box<Body> {
        if m.make(self) {
            STATS[12].fetch_add(1, Relaxed);
        }
        let state = if self.index != 0 { SEEN } else { READY };
        if self.state.load(Acquire) < state {
            let t = std::time::Instant::now();
            self.wait(state);
            STATS[13].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        }
        std::mem::take(&mut *self.body.lock())
    }

    /// The builder is through it. (Whoever waits for one to be walked is woken, not those that wait for records
    /// or memory: each of some 530 sections a frame woke them all.)
    pub(super) fn through(&self) {
        self.state.store(WALKED, SeqCst);
        if WALKERS.load(SeqCst) != 0 {
            wake();
        }
    }

    pub(super) fn walked(&self) -> bool {
        self.state.load(Acquire) == WALKED
    }
}

/// The engine's copy on the card (eboot+0x914e10, `half::copies`): of what the CPU has just made in the
/// frame's memory, the materials' parameters (4 MiB a frame) among it.
const COPY: u64 = 0x9bd4_e2b8_2140_4a17;

/// The engine's fill on the card: each thread stores its user data s4-s7 through the V# in s0-s3 at its index.
const FILL: u64 = 0xd5c6_4cac_c06f_6307;

/// The engine's own copy or fill.
pub(super) fn is_mover(p: &Prog) -> bool {
    matches!(p.hash, COPY | FILL)
}

/// `DS_HALF_MOVES=0`: the engine's copies and fills by its own programs, as until 2026-12-20; `check`: by those,
/// and what each left on the card compared with what it is taken to do (`frame::Builder::moved_check`).
pub(super) fn moves() -> How {
    static H: OnceLock<How> = OnceLock::new();
    *H.get_or_init(|| match std::env::var("DS_HALF_MOVES").ok().as_deref() {
        Some("0") => How::Off,
        Some("check") => How::Check,
        _ => How::On,
    })
}

/// Such a copy as the lists were gone through: the section it was the last of, the frame, where to, where
/// from, the bytes.
#[derive(Clone, Copy)]
struct Copied {
    order: u64,
    frame: u64,
    to: u64,
    from: u64,
    n: u64,
}

static COPIES: RwLock<std::collections::VecDeque<Copied>> = RwLock::new(std::collections::VecDeque::new());

/// A dispatch of `COPY`'s ranges, where it copies one buffer into another of its size.
fn copied(s: &Stage, user: &[u32]) -> Option<(u64, u64, u64)> {
    let ranges = s.w.buffer_ranges(user, s.code, &mut shadow::Guest);
    let one = |written: bool| {
        let mut v = ranges.iter().filter(|r| r.2 > 0 && s.p.plan.resources.get(r.0).is_some_and(|x| x.written == written));
        v.next().filter(|_| v.next().is_none()).map(|r| (r.1, r.2))
    };
    let ((to, n), (from, m)) = (one(true)?, one(false)?);
    (n == m && to != from).then_some((to, from, n))
}

/// Where the CPU has what stands at guest [a, a + n) for a section (its number in order, its frame): in the
/// source of the last copy there before it, of its frame or the one before (the engine frees a frame's
/// memory a frame later).
fn copied_from(order: u64, frame: u64, a: u64, n: u64) -> Option<u64> {
    let g = COPIES.read();
    let c = g.iter().rev().find(|c| c.order < order && a < c.to + c.n && c.to < a + n)?;
    (c.frame + 1 >= frame && c.to <= a && a + n <= c.to + c.n).then(|| c.from + (a - c.to))
}

/// Guest memory as a record is gathered from it ahead, each span noted: what the card has and guest
/// memory has not is left.
struct Own<'a> {
    w: &'a Writer<'static>,
    spans: &'a mut Vec<Span>,
    read: &'a mut Vec<u32>,
    /// The section's number in order and its frame (`copied_from`), and what was read elsewhere so.
    at: (u64, u64),
    moved: &'a mut Vec<(u64, u64, u32)>,
    left: bool,
}

impl Own<'_> {
    /// Guest [addr, addr + n), mapped, is read, the words `Writer::parts` tells of it (`chain`
    /// `u32::MAX`: all): kept where a result of the card's may come.
    fn note(&mut self, addr: u64, n: u64, chain: u32) {
        let mut at = u32::MAX;
        if addr & 3 == 0 && pages::gpus(addr, n) {
            at = self.read.len() as u32;
            let whole = [(0, n as u32 / 4)];
            for &(o, d) in if chain == u32::MAX { &whole[..] } else { self.w.parts(chain) } {
                // SAFETY: mapped (the caller's).
                self.read.extend((0..d as u64).map(|k| unsafe { std::ptr::read_volatile((addr + o as u64 + 4 * k) as *const u32) }));
            }
        }
        self.spans.push(Span { a: addr, n: n as u32, at, chain });
    }
}

/// Whether the words a record of `w` took from `s`, as they are in `read`, stand so now. (The words it
/// took, not the table: one word of a frame's scene constants comes from the card, and ~860 of a courtyard
/// frame's records were written again for it, none of which has it, run 20261219-222328.)
pub(super) fn stands(w: &Writer, s: &Span, read: &[u32]) -> bool {
    let n = s.n as u64;
    if s.at == u32::MAX || pages::behind(s.a, n) || !shadow::guest_mapped(s.a, n) {
        return false;
    }
    let whole = [(0, s.n / 4)];
    let mut k = s.at as usize;
    (if s.chain == u32::MAX { &whole[..] } else { w.parts(s.chain) }).iter().all(|&(o, d)| {
        let was = &read[k..k + d as usize];
        k += d as usize;
        // SAFETY: mapped just now.
        was.iter().enumerate().all(|(i, &x)| unsafe { std::ptr::read_volatile((s.a + o as u64 + 4 * i as u64) as *const u32) } == x)
    })
}

impl Memory for Own<'_> {
    fn read(&mut self, addr: u64, out: &mut [u32]) -> bool {
        let n = 4 * out.len() as u64;
        if pages::behind(addr, n) {
            // (The card's copy of what the CPU has: read there.)
            if let Some(from) = copied_from(self.at.0, self.at.1, addr, n).filter(|&a| !pages::behind(a, n) && shadow::guest_mapped(a, n)) {
                self.note(from, n, u32::MAX);
                self.moved.push((addr, from, n as u32));
                return shadow::Guest.read(from, out);
            }
            if super::solo::chaining() {
                let g = COPIES.read();
                let near: Vec<String> = g.iter().rev().filter(|c| addr < c.to + c.n && c.to < addr + n).take(3).map(|c| format!("section {} frame {} {:#x}+{:#x} from {:#x}", c.order, c.frame, c.to, c.n, c.from)).collect();
                crate::info!("half: scan: section {} of frame {}: a table at {addr:#x}+{n:#x} the card has alone; the copies there: {near:?}, {} known in all", self.at.0, self.at.1, g.len());
            }
            self.left = true;
            return false;
        }
        if !shadow::guest_mapped(addr, n) {
            self.left = true;
            return false;
        }
        self.note(addr, n, u32::MAX);
        shadow::Guest.read(addr, out)
    }

    fn direct(&mut self, addr: u64, n: u64, chain: u32) -> bool {
        if pages::behind(addr, n) || !shadow::guest_mapped(addr, n) {
            return false;
        }
        self.note(addr, n, chain);
        true
    }
}

/// The registry of a record made ahead: every place asked for noted, its number in the record.
struct Asked<'a> {
    asks: &'a mut Vec<Ask>,
}

impl Asked<'_> {
    fn ask(&mut self, a: Ask) -> u32 {
        self.asks.push(a);
        TAG | (self.asks.len() - 1) as u32
    }
}

/// The view of an ask that has none.
const NO_VIEW: View = View { dim: rdna::translate::ImageDim::D1, class: rdna::translate::NumClass::Float, depth: false, storage: false, mips: false };

impl Registry for Asked<'_> {
    fn image(&mut self, t: &[u32; 8], view: View) -> Result<u32, String> {
        Ok(self.ask(Ask::new(as_viewed(t), view, What::Image)))
    }
    fn sampler(&mut self, s: &[u32; 4], compare: bool) -> Result<u32, String> {
        Ok(self.ask(Ask::new([s[0], s[1], s[2], s[3], 0, 0, 0, 0], NO_VIEW, What::Sampler(compare))))
    }
    fn none(&mut self, view: View) -> u32 {
        self.ask(Ask::new([0; 8], view, What::None))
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
    /// The MiBs of guest memory its commands name in any way, in order, each with how it was named first
    /// (`By`, the lowest byte); `vague`: others too (a table only the builder can read).
    pub names: Vec<u32>,
    pub vague: bool,
}

impl Plan {
    fn of(mut v: Vec<(u64, u64)>, anything: bool) -> Plan {
        v.sort_unstable();
        let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(v.len());
        for (a, b) in v {
            match ranges.last_mut() {
                Some(l) if a <= l.1 => l.1 = l.1.max(b),
                _ => ranges.push((a, b)),
            }
        }
        Plan { ranges, anything, ..Default::default() }
    }

    /// Whether it may name a byte of one of these ranges of guest memory (address, bytes).
    pub fn names(&self, ranges: &[(u64, u64)]) -> bool {
        self.anything
            || ranges.iter().filter(|r| r.1 > 0).any(|&(a, n)| {
                let i = self.names.partition_point(|&m| ((m >> 8) as u64) < a >> 20);
                self.names.get(i).is_some_and(|&m| (m >> 8) as u64 <= (a + n - 1) >> 20)
            })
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

    fn direct(&mut self, addr: u64, n: u64, _: u32) -> bool {
        !pages::behind(addr, n) && shadow::guest_mapped(addr, n)
    }
}

/// Lists scanned, their nanoseconds, the ranges noted; those that may write anything, by why: a table
/// behind the card or not readable, a wait the CPU has not released, a branch. The stages whose record
/// was made ahead, and those left to the builder. The sections' ranges read, written and claimed. The
/// nanoseconds records were made in, by all; the sections the builder made itself, and the nanoseconds it
/// waited for one; the sections.
pub static STATS: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
/// With the check: the ranges the builder wrote that were compared, and those its list's plan lacked.
pub static CHECKED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The ranges met in a stretch, so that each is told once: a table by their hash, the last one met kept
/// at each place.
struct Once {
    met: Vec<(u64, u64, u64)>,
    now: u64,
}

impl Default for Once {
    fn default() -> Once {
        Once { met: vec![(0, 0, 0); 1 << 13], now: 1 }
    }
}

impl Once {
    /// Whether (a, n) was not met yet since `now` last changed, as far as the table knows.
    fn first(&mut self, a: u64, n: u64) -> bool {
        let h = (a ^ n.rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - 13);
        let e = &mut self.met[h as usize];
        let new = *e != (a, n, self.now);
        *e = (a, n, self.now);
        new
    }
}

/// A range read that is larger names no memory in particular.
const WIDE: u64 = 16 << 20;

/// For the log, while the chain is recorded: a range read that is larger than `WIDE`, once for each
/// resource of a program that has one.
fn say_wide(p: &Prog, r: usize, a: u64, n: u64) {
    static SAID: Mutex<Option<crate::gpu::fx::Map<(u64, usize), u32>>> = Mutex::new(None);
    let mut g = SAID.lock();
    let k = g.get_or_insert_with(Default::default).entry((p.hash, r)).or_insert(0);
    *k += 1;
    if *k == 1 || *k == 100 {
        let x = p.plan.resources.get(r);
        crate::info!("half: scan: program {:016x} resource {r} ({:?}, extent {:?}) reads {a:#x}+{n:#x} ({} MiB), its block's end {:x?}, {k} times so far", p.hash, x.map(|x| x.kind), x.map(|x| x.extent), n >> 20, crate::engine::global_end(a));
    }
}

/// Ranges (from, to) put in order, those that touch joined; `v` from its entry `k` on.
fn join(v: &mut Vec<(u64, u64)>, k: usize) {
    v[k..].sort_unstable();
    let mut to = k;
    for i in k..v.len() {
        let (a, b) = v[i];
        if to > k && a <= v[to - 1].1 {
            v[to - 1].1 = v[to - 1].1.max(b);
        } else {
            v[to] = (a, b);
            to += 1;
        }
    }
    v.truncate(to);
}

/// How a command names guest memory: as a table its record is read from, a range it reads or writes, an
/// image, a target, or by the command processor.
#[derive(Clone, Copy)]
enum By {
    Table = 1,
    Read,
    Write,
    Image,
    Target,
    Effect,
}

/// What a section names of guest memory.
#[derive(Default)]
struct Names {
    /// The MiBs named last, by their lowest bits, so that most are told once.
    met: Vec<(u32, u32)>,
    now: u32,
    list: Vec<u32>,
    vague: bool,
}

impl Names {
    fn begin(&mut self) {
        if self.met.is_empty() {
            self.met = vec![(0, 0); 1 << 10];
        }
        self.now += 1;
        self.list.clear();
        self.vague = false;
    }

    /// Guest [a, b).
    fn add(&mut self, a: u64, b: u64, by: By) {
        let (a, b) = (a.max(SPAN_BASE), b.min(SPAN_END));
        if b <= a {
            return;
        }
        for m in (a >> 20) as u32..=((b - 1) >> 20) as u32 {
            let e = &mut self.met[m as usize & 1023];
            if *e != (m, self.now) {
                *e = (m, self.now);
                self.list.push(m << 8 | by as u32);
            }
        }
    }
}

/// The registers of each queue followed through its lists, the programs found, the lists cut into sections.
#[derive(Default)]
pub(super) struct Scan {
    queues: Map<u32, (Regs, DrawState)>,
    /// Each queue's context stack (the port's private op 12).
    stacks: Map<u32, Vec<Vec<u32>>>,
    progs: Progs,
    /// The last draw's state and what it was made from: the register file and its context registers'
    /// version, the primitive type, the pixel program's exports, whether a stage writes memory and
    /// whether indices are read. Draws in a row share it.
    state: Option<((u64, u64, u32, Option<u32>, bool, bool), Arc<draws::PlanState>)>,
    /// The labels the card's own commands write, as far as they were met.
    labels: crate::gpu::fx::Set<u64>,
    /// What the list names itself: its effects' memory.
    names: Names,
    /// The sections cut and the frames gone through so far.
    order: u64,
    frame: u64,
    flips: bool,
    /// The moment what it reads here was written by.
    moment: u32,
    /// One of the game's waits on the card came since the last draw or dispatch.
    waits: bool,
    /// Where the code of the engine's copy and fill lies (`moving`).
    movers: Vec<u64>,
}

impl Scan {
    /// List `n` (0: beside the current renderer), handed over on `queue` at `moment`, gone through.
    /// The whole list at once, for whoever walks it on the same thread.
    pub(super) fn list(&mut self, n: u64, queue: u32, s: &Snapshot, moment: u32) -> Arc<Stream> {
        let st = Arc::new(Stream::default());
        self.list_into(n, queue, s, moment, &st);
        st
    }

    /// Its sections into `st` as they are cut.
    fn list_into(&mut self, n: u64, queue: u32, s: &Snapshot, moment: u32, st: &Stream) {
        start_helpers();
        self.moment = moment;
        let (mut regs, mut ds) = self.queues.remove(&queue).unwrap_or_default();
        let told = Arc::new(Told { n, left: AtomicU32::new(1), sum: Default::default() });
        self.names.begin();
        // (A list waits for what came before it.)
        self.waits = true;
        let mut b = Body::new(moment, false, true);
        let mut out: Vec<(u64, u64)> = Vec::new();
        let mut unsure = 0usize;
        let mut tops = s.top.iter();
        let mut stack: Vec<agc::tape::Iter> = Vec::new();
        let mut chains = 0u32;
        loop {
            let Some(top) = stack.last_mut() else {
                match tops.next() {
                    Some(&t) => {
                        stack.push(s.lists[t].iter());
                        continue;
                    }
                    None => break,
                }
            };
            let Some((e, w)) = top.next() else {
                stack.pop();
                continue;
            };
            if matches!(e.op, Op::Nop) {
                continue;
            }
            let w = if s.valued {
                if how() == How::Check && n != 0 {
                    super::tape::values_check(e, w);
                }
                w
            } else {
                super::tape::values(e, w)
            };
            match super::tape::apply(e, w, &mut regs, &mut ds) {
                Some(Command::Dispatch { groups, initiator }) => {
                    if b.moves > 0 && !self.moves_next(&regs) {
                        self.cut(st, &told, &mut b, unsure == 2);
                    }
                    self.dispatch(&regs, Groups::Direct(groups), initiator, &mut b)
                }
                Some(Command::DispatchIndirect { addr, initiator }) => {
                    if b.moves > 0 {
                        self.cut(st, &told, &mut b, unsure == 2);
                    }
                    self.dispatch(&regs, Groups::Indirect(addr), initiator, &mut b)
                }
                Some(c @ (Command::Draw { .. } | Command::DrawIndirect { .. })) => {
                    if b.moves > 0 {
                        self.cut(st, &told, &mut b, unsure == 2);
                    }
                    self.draw(&regs, &ds, &c, &mut b)
                }
                Some(Command::ClearState) => shadow::clear_context(&mut regs),
                Some(Command::Effect { op, payload }) => {
                    let (waits, met) = self.effect(op, &payload, &mut b, &mut out, &mut unsure);
                    b.cmds.push(Cmd::Effect { op, payload, met });
                    self.waits = true;
                    // (What the CPU writes before it releases the wait is the next commands' to see.)
                    if waits {
                        self.cut(st, &told, &mut b, unsure == 2);
                    }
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
                            stack.push(x.iter());
                        }
                    }
                }
                Some(Command::Private { op, args }) => {
                    // (The texture statistics.)
                    if op == 10 && args.len() >= 4 {
                        let a = args[0] as u64 | (args[1] as u64) << 32;
                        out.push((a, a + crate::gpu::lodstats::BUFFER_BYTES));
                    }
                    self.flips |= op == 1;
                    b.cmds.push(Cmd::Private { op, args });
                }
                // (A chain goes on in the list it names, not back.)
                Some(Command::Call { addr, dwords, chain }) => {
                    if let Some(x) = s.list(addr, dwords) {
                        if chain && chains < 65536 {
                            chains += 1;
                            if let Some(t) = stack.last_mut() {
                                *t = x.iter();
                            }
                        } else if !chain && stack.len() <= 4 {
                            stack.push(x.iter());
                        }
                    }
                }
                _ => {}
            }
            if b.stages >= STAGES || b.moves >= MOVES {
                self.cut(st, &told, &mut b, unsure == 2);
            }
        }
        self.cut(st, &told, &mut b, false);
        st.end();
        b.done();
        self.queues.insert(queue, (regs, ds));
        self.frame += std::mem::take(&mut self.flips) as u64;
        for &(a, b) in &out {
            self.names.add(a, b, By::Write);
        }
        told.add(&mut out, &mut self.names, unsure);
    }

    /// The section so far, `b`, is whole: for the helpers and the builder. The next one behind a wait the
    /// CPU has not released: `unsure`.
    fn cut(&mut self, st: &Stream, told: &Arc<Told>, b: &mut Box<Body>, unsure: bool) {
        if b.cmds.is_empty() {
            (b.moment, b.unsure, b.waits) = (self.moment, unsure, self.waits);
            return;
        }
        super::solo::delay(super::solo::Stage::Scan);
        let mut body = std::mem::replace(b, Body::new(self.moment, unsure, self.waits));
        self.order += 1;
        (body.order, body.frame) = (self.order, self.frame);
        // (Without a stage there is nothing to make: counted, its list was told of only once the builder
        // had walked it, and the game's reads waited for that, 12 ms of a frame's 36, run 20261219-084938.)
        let work = body.stages > 0 || body.moves > 0;
        told.left.fetch_add(work as u32, AcqRel);
        let index = super::memory::number();
        let s = Arc::new(Section { state: AtomicU8::new(if work { TO_MAKE } else { READY }), body: Mutex::new(body), list: told.clone(), index });
        st.put(s.clone());
        if work {
            TO_DO.lock().push_back(s.clone());
            MORE.notify_one();
        }
        super::solo::mark("cut", index, told.n);
        if index != 0 {
            super::memory::push(s);
        }
    }

    /// Whether the dispatch these registers make is one of a program that copies or fills (`moving`).
    fn moves_next(&self, regs: &Regs) -> bool {
        let (pgm, ..) = shadow::stage_regs(0);
        let code = (regs.get(Space::Sh, pgm) as u64 | (regs.get(Space::Sh, pgm + 1) as u64 & 0xFF) << 32) << 8;
        self.movers.contains(&code)
    }

    /// What a dispatch of the engine's copy (`COPY`: dst[i] = src[i mod period] for each i below a count, a word
    /// each) or of its fill (`FILL`: the same element at each index) does, where the card's own copy or fill does
    /// it too: whole words, end to end, inside both buffers, and no copy that goes round its source. `count`: the
    /// threads it was given, where the initiator gave threads.
    /// (525 of a courtyard frame's 4,700 dispatches are the copy: a record each in every thread of the line, a
    /// section each, and 530 of the 1,570 pages a frame that came back from the card were the words it had copied,
    /// which the CPU has, run 20261220-030717.)
    fn moving(&self, cs: &Stage, user: &[u32], groups: Groups, count: Option<u64>, unsure: bool) -> Option<Move> {
        let Groups::Direct([x, 1, 1]) = groups else { return None };
        if unsure || moves() == How::Off || user.len() < 8 {
            return None;
        }
        let threads = count.unwrap_or(64 * x as u64);
        let res = cs.p.plan.resources.iter().position(|r| r.written)? as u32;
        if cs.p.hash == FILL {
            let e = super::exec::fill_element(&user[..8])?;
            let value = u32::from_le_bytes(e.texel(4)?.try_into().ok()?);
            let v = crate::gpu::desc::Vsharp::decode(&user[0..4]);
            let n = threads.min(v.num_records as u64) * e.size as u64;
            return (n > 0 && (v.base | n) & 3 == 0).then_some(Move { p: cs.p, res, from: 0, to: v.base, n, value });
        }
        if user.len() < 12 {
            return None;
        }
        let (src, dst, c) = (crate::gpu::desc::Vsharp::decode(&user[0..4]), crate::gpu::desc::Vsharp::decode(&user[4..8]), crate::gpu::desc::Vsharp::decode(&user[8..12]));
        let word = |v: &crate::gpu::desc::Vsharp| v.stride == 4 && v.base & 3 == 0 && rdna::format::gfx10(v.format as u16).is_some_and(|f| !f.block && f.components() == 1 && f.bytes() == 4);
        if !word(&src) || !word(&dst) || src.format != dst.format || pages::behind(c.base, 8) || !shadow::guest_mapped(c.base, 8) {
            return None;
        }
        // SAFETY: mapped memory of the game's (just asked), which it wrote before it handed the list over.
        let [of, period] = unsafe { std::ptr::read_volatile(c.base as *const [u32; 2]) }.map(u64::from);
        let n = of.min(threads).min(dst.num_records as u64);
        let one = src.base != dst.base && n > 0 && period >= n && src.num_records as u64 >= n;
        one.then_some(Move { p: cs.p, res, from: src.base, to: dst.base, n: 4 * n, value: 0 })
    }

    fn dispatch(&mut self, regs: &Regs, groups: Groups, initiator: u32, b: &mut Body) {
        let Some(cs) = self.stage(0, regs, b) else {
            b.cmds.push(Cmd::Left(false));
            return;
        };
        self.waits = false;
        let local = shadow::dispatch_local(regs);
        // (Its sizes in threads, where the initiator says so: taken for groups until 2026-12-20, the engine's fills
        // ran 64 times too many, 1.15 of the card's 16 ms in a courtyard frame, run 20261220-024151.)
        let threads = match groups {
            Groups::Direct([x, 1, 1]) if initiator & (1 << 5) != 0 => Some(x as u64),
            _ => None,
        };
        let groups = if initiator & (1 << 5) != 0 { super::exec::thread_groups(cs.p.hash, groups, local, initiator) } else { groups };
        if matches!(cs.p.hash, COPY | FILL) && local == [64, 1, 1] {
            if !self.movers.contains(&cs.code) {
                self.movers.push(cs.code);
            }
            let user = &b.words[cs.user.0 as usize..][..cs.user.1 as usize];
            let m = self.moving(&cs, user, groups, threads, b.unsure);
            if let Some(m) = m.filter(|_| moves() == How::Check) {
                b.cmds.push(Cmd::Dispatch { cs, groups, wave64: initiator & (1 << 15) == 0, local, rsrc2: regs.get(Space::Sh, 0x213) });
                b.cmds.push(Cmd::Move(m));
                b.stages = b.stages.max(STAGES);
                return;
            }
            if let Some(m) = m {
                (b.stages, b.moves) = (b.stages - 1, b.moves + 1);
                if m.from != 0 {
                    let mut g = COPIES.write();
                    if g.len() >= 1024 {
                        g.pop_front();
                    }
                    g.push_back(Copied { order: self.order + 1, frame: self.frame, to: m.to, from: m.from, n: m.n });
                }
                b.cmds.push(Cmd::Move(m));
                return;
            }
        }
        if cs.p.hash == COPY {
            let user = b.words[cs.user.0 as usize..][..cs.user.1 as usize].to_vec();
            if super::solo::chaining() {
                let v: Vec<String> = cs.w.buffer_ranges(&user, cs.code, &mut shadow::Guest).iter().map(|r| format!("{} {:#x}+{:#x}{}", r.0, r.1, r.2, if cs.p.plan.resources.get(r.0).is_some_and(|x| x.written) { " written" } else { "" })).collect();
                crate::info!("half: scan: section {} of frame {}: a dispatch of the engine's copy, {groups:?}: {v:?}", self.order + 1, self.frame);
            }
            if let Some((to, from, n)) = copied(&cs, &user) {
                let mut g = COPIES.write();
                if g.len() >= 256 {
                    g.pop_front();
                }
                g.push_back(Copied { order: self.order + 1, frame: self.frame, to, from, n });
                // (The section ends with it: what comes after may read what it copies.)
                b.stages = b.stages.max(STAGES);
            }
        }
        b.cmds.push(Cmd::Dispatch { cs, groups, wave64: initiator & (1 << 15) == 0, local, rsrc2: regs.get(Space::Sh, 0x213) });
    }

    fn draw(&mut self, regs: &Regs, ds: &DrawState, c: &Command, b: &mut Body) {
        let Some(vs) = self.stage(2, regs, b) else {
            b.cmds.push(Cmd::Left(true));
            return;
        };
        let ps = self.stage(1, regs, b);
        self.waits = false;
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
        b.cmds.push(Cmd::Draw { vs, ps, plan });
    }

    /// A stage's program and its user words as the registers stand.
    fn stage(&mut self, kind: u8, regs: &Regs, b: &mut Body) -> Option<Stage> {
        let (pgm, rsrc2, user_reg, user_max) = shadow::stage_regs(kind);
        let code = (regs.get(Space::Sh, pgm) as u64 | (regs.get(Space::Sh, pgm + 1) as u64 & 0xFF) << 32) << 8;
        if code == 0 {
            return None;
        }
        let nuser = shadow::user_count(kind, regs.get(Space::Sh, rsrc2));
        let (p, w) = self.progs.get(code, kind, nuser)?;
        let n = (nuser as usize).min(user_max).min(32);
        let at = b.words.len();
        match regs.sh.get(user_reg as usize..user_reg as usize + n) {
            Some(u) => b.words.extend_from_slice(u),
            None => b.words.extend((0..n).map(|k| regs.get(Space::Sh, user_reg + k as u32))),
        }
        b.stages += 1;
        Some(Stage { p, w, code, user: (at as u32, n as u32), ready: None })
    }

    /// What the command processor may write, and the waits behind which the CPU may still be at work.
    /// Whether it is a wait on memory, and where the CPU had released it the moment after that.
    /// (`Body::effects` as `frame::Builder::effect` claims them.)
    fn effect(&mut self, o: u32, p: &[u32], b: &mut Body, out: &mut Vec<(u64, u64)>, unsure: &mut usize) -> (bool, u32) {
        let w = |k: usize| p.get(k).copied().unwrap_or(0);
        let a64 = |lo: u32, hi: u32| lo as u64 | (hi as u64) << 32;
        match o {
            op::RELEASE_MEM => {
                let a = a64(w(2) & !3, w(3));
                self.labels.insert(a);
                self.labels.insert(a + 4);
                out.push((a, a + 8));
                match (w(1) >> 29) & 7 {
                    1 => b.effects.push((a, 4)),
                    2 => b.effects.push((a, 8)),
                    _ => {}
                }
            }
            op::WRITE_DATA => {
                let a = a64(w(1), w(2)) & !3;
                let n = 4 * p.len().saturating_sub(3).max(1) as u64;
                (0..n / 4).for_each(|k| _ = self.labels.insert(a + 4 * k));
                out.push((a, a + n));
                if matches!((w(0) >> 8) & 0xF, 1 | 2 | 5) && p.len() > 3 {
                    b.effects.push((a64(w(1), w(2)), if (w(0) >> 16) & 1 != 0 { 4 } else { n }));
                }
            }
            op::COPY_DATA => {
                let a = a64(w(3), w(4));
                out.push((a, a + 8));
                self.names.add(a64(w(1), w(2)), a64(w(1), w(2)).saturating_add(8), By::Effect);
            }
            op::DMA_DATA => {
                let a = a64(w(3), w(4));
                out.push((a, a + (w(5) & 0x03FF_FFFF) as u64));
                let from = a64(w(1), w(2));
                let n = (w(5) & 0x03FF_FFFF) as u64;
                self.names.add(from, from + n, By::Effect);
                if n != 0 && n & 3 == 0 && (w(0) >> 20) & 3 == 0 && w(5) >> 27 & 7 == 0 {
                    let sel = (w(0) >> 29) & 3;
                    if sel == 2 || (matches!(sel, 0 | 3) && w(5) >> 26 & 1 == 0 && n <= 32 << 20) {
                        b.effects.push((a, n));
                    }
                }
            }
            op::WAIT_REG_MEM | op::WAIT_REG_MEM64 if (w(0) >> 4) & 3 == 1 => {
                let wide = o == op::WAIT_REG_MEM64;
                let a = ::native::pm4::wait_addr(w(1), w(2), wide);
                self.names.add(a, a + 8, By::Effect);
                if met(a, wide, p) {
                    self.moment = super::solo::moment();
                    return (true, self.moment);
                }
                if !self.labels.contains(&a) {
                    *unsure = (*unsure).max(2);
                }
                return (true, 0);
            }
            _ => {}
        }
        (false, 0)
    }
}

/// What makes a section's records (a helper's, the scan's and the builder's own).
#[derive(Default)]
pub(super) struct Maker {
    /// The ranges the section reads, writes and claims so far, and what it names.
    once: [Once; 3],
    /// What the step it is at touches so far.
    step: Touching,
    names: Names,
    srcs: Sources,
    /// The ranges for the thread that looks ahead.
    asks: Vec<(u32, u64, u64)>,
    out: Vec<(u64, u64)>,
    /// What the record it is at asks for, and what the section asked for so far (`Named`).
    asked: Vec<Ask>,
    told: Named,
}

/// What a section has named so far, so that each image and each page of a table is told once.
struct Named {
    /// The section's number here; an ask's place by its set: the section, its number in `Body::asks`.
    now: u32,
    asks: Vec<(u32, u32)>,
    /// The step each of `Body::asks` was last told to.
    steps: Vec<u32>,
    step: u32,
    /// The pages of tables told last, by their number.
    pages: [(u64, u64); 64],
}

impl Default for Named {
    fn default() -> Named {
        Named { now: 0, asks: vec![(0, 0); 1 << 10], steps: Vec::new(), step: 0, pages: [(0, 0); 64] }
    }
}

impl Named {
    /// A section begins.
    fn begin(&mut self) {
        self.now += 1;
        self.steps.clear();
        self.pages = [(0, 0); 64];
    }

    /// Ask `a`'s number in `asks`, where it is put if it is new, and whether it is.
    fn ask(&mut self, a: &Ask, asks: &mut Vec<Ask>) -> (u32, bool) {
        let n = self.asks.len() - 1;
        let e = &mut self.asks[a.set as usize & n];
        if e.0 == self.now && asks.get(e.1 as usize).is_some_and(|b| b.kind == a.kind && b.t == a.t) {
            return (e.1, false);
        }
        let k = asks.len() as u32;
        asks.push(*a);
        self.steps.push(0);
        *e = (self.now, k);
        (k, true)
    }

    /// Whether ask `k` is told to this step for the first time.
    fn to_step(&mut self, k: u32) -> bool {
        std::mem::replace(&mut self.steps[k as usize], self.step) != self.step
    }

    /// Guest [a, a + n) was read as a table: its pages into `pages`, where they were not told just before.
    fn table(&mut self, a: u64, n: u64, pages: &mut Vec<(u64, u64)>) {
        let x = (a & !4095, a.saturating_add(n + 4095) & !4095);
        let e = &mut self.pages[(a >> 12) as usize % 64];
        if *e != x {
            *e = x;
            pages.push(x);
        }
    }
}

/// What a step touches as its commands are gone through.
#[derive(Default)]
struct Touching {
    /// Its first command, once there is one, and whether a wait of the game's comes before it.
    cmd: Option<u32>,
    waits: bool,
    unknown: bool,
    once: Once,
    reads: Vec<(u64, u64)>,
    writes: Vec<(u64, u64)>,
    seen: Vec<u64>,
    drawn: Vec<u64>,
}

/// The card's global counters as memory a step touches: no address of the game's.
const COUNTERS: (u64, u64) = (4, 8);

impl Touching {
    fn begin(&mut self, waits: bool) {
        (self.cmd, self.waits, self.unknown) = (None, waits, false);
        self.once.now += 1;
        self.reads.clear();
        self.writes.clear();
        self.seen.clear();
        self.drawn.clear();
    }

    fn reads(&mut self, a: u64, n: u64) {
        if n > 0 && self.once.first(a, n) {
            self.reads.push((a, a.saturating_add(n)));
        }
    }

    /// The step is whole: told to the section.
    fn end(&mut self, b: &mut Body) {
        let Some(cmd) = self.cmd else { return };
        join(&mut self.reads, 0);
        join(&mut self.writes, 0);
        let mut memory = |v: &[(u64, u64)]| {
            let at = b.touch.len() as u32;
            b.touch.extend_from_slice(v);
            (at, v.len() as u32)
        };
        let (reads, writes) = (memory(&self.reads), memory(&self.writes));
        let mut images = |v: &mut Vec<u64>| {
            v.sort_unstable();
            v.dedup();
            let at = b.images.len() as u32;
            b.images.extend_from_slice(v);
            (at, v.len() as u32)
        };
        let (seen, drawn) = (images(&mut self.seen), images(&mut self.drawn));
        b.steps.push(Step { cmd, waits: self.waits, unknown: self.unknown, reads, writes, seen, drawn });
    }

    /// What a draw reads besides its programs, and its targets.
    fn draw(&mut self, p: &draws::Plan) {
        if let Some((a, n)) = p.indices {
            self.reads(a, n);
        }
        for &(a, n) in &p.reads {
            self.reads(a, n);
        }
        self.drawn.extend(p.colors.iter().flatten().map(|c| c.key.base));
        if let Some((s, _)) = &p.depth {
            let cleared = p.ds_clear.is_some();
            if p.dynamic.z_write || cleared {
                self.drawn.push(s.key.base);
            } else {
                self.seen.push(s.key.base);
            }
            if s.stencil != 0 {
                if p.dynamic.s_test || cleared {
                    self.drawn.push(s.stencil);
                } else {
                    self.seen.push(s.stencil);
                }
            }
        }
    }
}

impl Maker {
    /// The records of section `s` made here, unless another has or is at it.
    fn make(&mut self, s: &Section) -> bool {
        if s.state.compare_exchange(TO_MAKE, MAKING, AcqRel, Relaxed).is_err() {
            return false;
        }
        let t = std::time::Instant::now();
        let mut unsure = 0;
        {
            let mut g = s.body.lock();
            let b = &mut **g;
            super::solo::delay(super::solo::Stage::Make);
            b.seq = pages::landings();
            self.once.iter_mut().for_each(|o| o.now += 1);
            self.names.begin();
            self.told.begin();
            self.told.step += 1;
            self.step.begin(b.waits);
            let mut cmds = std::mem::take(&mut b.cmds);
            for (k, c) in cmds.iter_mut().enumerate() {
                match c {
                    // (One of the game's waits: what follows is another step.)
                    Cmd::Effect { .. } => {
                        self.step.end(b);
                        self.told.step += 1;
                        self.step.begin(true);
                    }
                    Cmd::Dispatch { cs, groups, .. } => {
                        self.step.cmd.get_or_insert(k as u32);
                        if let Groups::Indirect(a) = groups {
                            self.reads(b, *a, 12);
                            self.step.reads(*a, 12);
                        }
                        self.stage(cs, b, &mut unsure);
                    }
                    Cmd::Move(m) if moves() != How::Check => {
                        self.step.cmd.get_or_insert(k as u32);
                        self.moved(b, m);
                    }
                    Cmd::Draw { vs, ps, plan } => {
                        self.step.cmd.get_or_insert(k as u32);
                        self.stage(vs, b, &mut unsure);
                        if let Some(ps) = ps {
                            self.stage(ps, b, &mut unsure);
                        }
                        let Ok(p) = plan else { continue };
                        // (Its numbers, for the builder.)
                        let _ = p.st.keys();
                        self.step.draw(p);
                        if let Some((a, n)) = p.indices {
                            self.reads(b, a, n.min(256 << 20));
                        }
                        for &(a, n) in &p.reads {
                            self.reads(b, a, n.min(256 << 20));
                        }
                        for a in p.colors.iter().flatten().map(|c| c.key.base).chain(p.depth.iter().map(|d| d.0.key.base)) {
                            self.names.add(a, a + 1, By::Target);
                        }
                    }
                    _ => {}
                }
            }
            b.cmds = cmds;
            self.step.end(b);
            pages::ask(&mut self.asks);
            join(&mut b.reads, 0);
            join(&mut b.claims, 0);
            join(&mut b.pages, 0);
            for (s, n) in STATS[8..11].iter().zip([b.reads.len(), b.writes.len(), b.claims.len()]) {
                s.fetch_add(n as u64, Relaxed);
            }
        }
        super::solo::mark("made", s.index, s.list.n);
        s.reach(READY);
        STATS[14].fetch_add(1, Relaxed);
        STATS[11].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        s.list.add(&mut self.out, &mut self.names, unsure);
        true
    }

    /// What a copy or fill of the section touches.
    fn moved(&mut self, b: &mut Body, m: &Move) {
        let end = PLACES.get().map_or(0, |x| x.base + x.size);
        let mut claim = |once: &mut Once, a: u64| {
            if once.first(a, m.n) {
                b.claims.push((a & !0xFFFF, (a.saturating_add(m.n + 0xFFFF) & !0xFFFF).min(end)));
            }
        };
        claim(&mut self.once[2], m.to);
        if m.from != 0 {
            claim(&mut self.once[2], m.from);
            self.reads(b, m.from, m.n);
            self.step.reads(m.from, m.n);
        }
        let e = m.to + m.n;
        self.step.writes.push((m.to, e));
        if self.once[1].first(m.to, m.n) {
            b.writes.push((m.p, m.res, m.to, m.n));
            self.names.add(m.to, e, By::Write);
            self.out.push((m.to, e));
            self.ask(b.moment, m.to, e);
        }
    }

    /// The section reads guest [a, a + n).
    fn reads(&mut self, b: &mut Body, a: u64, n: u64) {
        if n > 0 && self.once[0].first(a, n) {
            let e = a.saturating_add(n);
            // (A view over much more than a program can want of one set of the engine's frame memory spans
            // both, and tells nothing of which its list is of: `solo::before_free`.)
            if n <= WIDE {
                self.names.add(a, e, By::Read);
            }
            b.reads.push((a & !4095, e.saturating_add(4095) & !4095));
            self.ask(b.moment, a, e);
        }
    }

    /// Guest [a, b) is looked at ahead of the builder.
    fn ask(&mut self, moment: u32, a: u64, b: u64) {
        if super::solo::on() {
            self.asks.push((moment, a, b));
            if self.asks.len() >= 64 && !pages::helped() {
                pages::ask(&mut self.asks);
            }
        }
    }

    /// What stage `s` may write noted, and its record as far as the game's own memory gives it.
    fn stage(&mut self, s: &mut Stage, b: &mut Body, unsure: &mut usize) {
        let mut user = [0u32; 32];
        let n = s.user.1 as usize;
        user[..n].copy_from_slice(&b.words[s.user.0 as usize..][..n]);
        let user = &user[..n];
        s.ready = if b.unsure { None } else { self.ready(s.p, s.w, s.code, user, b) };
        STATS[6 + s.ready.is_none() as usize].fetch_add(1, Relaxed);
        // (What it writes is told by its record where that was made, `ready`.)
        if s.ready.is_some() {
            return;
        }
        self.step.unknown = true;
        b.alone |= s.p.writes;
        // (Its tables by the addresses among its user words.)
        self.names.vague = true;
        for x in user.windows(2) {
            let a = x[0] as u64 | (x[1] as u64 & 0xFFFF) << 32;
            self.names.add(a, a + 1, By::Table);
        }
        if s.p.writes {
            let mut mem = Tables { behind: false };
            let (out, names) = (&mut self.out, &mut self.names);
            let all = s.w.written_ranges(user, s.code, &mut mem, &mut |a, n| {
                let e = a.saturating_add(n.min(256 << 20));
                names.add(a, e, By::Write);
                out.push((a, e));
            });
            if !all || mem.behind {
                *unsure = (*unsure).max(1);
            }
        }
    }

    /// The stage's record gathered ahead (`Ready`), or None where the builder has to: a table the card has
    /// and guest memory has not, or one not readable now.
    fn ready(&mut self, p: &'static Prog, w: &'static Writer<'static>, code: u64, user: &[u32], b: &mut Body) -> Option<Ready> {
        use rdna::translate::native::HandleKind;
        let (rec, uses, spans, read, moved) = (b.words.len(), b.uses.len(), b.spans.len(), b.read.len(), b.moved.len());
        let n = w.dwords();
        b.words.resize(rec + n, 0);
        self.srcs.lean = true;
        let mut mem = Own { w, spans: &mut b.spans, read: &mut b.read, at: (b.order, b.frame), moved: &mut b.moved, left: false };
        self.asked.clear();
        let mut reg = Asked { asks: &mut self.asked };
        let ok = w.write_ex(user, code, &mut mem, &mut reg, &mut b.words[rec..], Some(&mut self.srcs)).is_ok() && !mem.left;
        if !ok {
            b.words.truncate(rec);
            b.spans.truncate(spans);
            b.read.truncate(read);
            b.moved.truncate(moved);
            return None;
        }
        // (Where each answer goes; the section names each image once, a step too.)
        for h in &p.layout.handles {
            for at in h.at..h.at + h.dwords {
                let x = &mut b.words[rec + at as usize];
                if *x & TAG != TAG {
                    continue;
                }
                let Some(a) = self.asked.get((*x & !TAG) as usize) else {
                    *x = 0;
                    continue;
                };
                *x = 0;
                let (k, new) = self.told.ask(a, &mut b.asks);
                let classed = at == h.at && !matches!(h.kind, HandleKind::Sampler);
                b.uses.push(Use { ask: k, at, res: if classed { h.resource as u32 + 1 } else { 0 } });
                if a.what == What::Image && self.told.to_step(k) {
                    let base = (a.t[0] as u64 | (a.t[1] as u64 & 0xFF) << 32) << 8;
                    if new {
                        self.names.add(base, base + 1, By::Image);
                    }
                    if base != 0 {
                        (if a.view.storage { &mut self.step.drawn } else { &mut self.step.seen }).push(base);
                    }
                }
            }
        }
        // (Its memory the section's.)
        let srcs = std::mem::take(&mut self.srcs);
        if p.gds {
            self.step.writes.push(COUNTERS);
        }
        for &(r, a, n) in &srcs.ranges {
            let n = n.min(256 << 20);
            if p.plan.resources.get(r).is_some_and(|x| x.written) {
                if n > 0 {
                    self.step.writes.push((a, a.saturating_add(n)));
                }
            } else {
                self.step.reads(a, n);
            }
            if n == 0 || !p.plan.resources.get(r).is_some_and(|x| x.written) {
                if n > WIDE && super::solo::chaining() {
                    say_wide(p, r, a, n);
                }
                self.reads(b, a, n);
            } else if self.once[1].first(a, n) {
                let e = a.saturating_add(n);
                b.writes.push((p, r as u32, a, n));
                self.names.add(a, e, By::Write);
                self.out.push((a, e));
                self.ask(b.moment, a, e);
            }
        }
        for &(a, n) in &srcs.gpu {
            self.reads(b, a, 4 * n as u64);
            self.step.reads(a, 4 * n as u64);
        }
        self.srcs = srcs;
        for s in &b.spans[spans..] {
            self.names.add(s.a, s.a + s.n as u64, By::Table);
            self.told.table(s.a, s.n as u64, &mut b.pages);
        }
        let places = PLACES.get();
        if let Some(x) = places {
            let (once, claims, end) = (&mut self.once[2], &mut b.claims, x.base + x.size);
            x.place(w, &p.plan, &mut b.words[rec..rec + n], &mut |a, n| {
                if once.first(a, n) {
                    claims.push((a & !0xFFFF, (a.saturating_add(n + 0xFFFF) & !0xFFFF).min(end)));
                }
            });
        }
        let of = |from: usize, to: usize| (from as u32, (to - from) as u32);
        Some(Ready { rec: of(rec, rec + n), uses: of(uses, b.uses.len()), spans: of(spans, b.spans.len()), placed: places.is_some(), tabled: p.layout.handles.iter().any(|h| matches!(h.kind, HandleKind::Table { .. })) })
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

type Handed = (u64, u32, Arc<Snapshot>, u32);
static TX: OnceLock<Mutex<std::sync::mpsc::Sender<Handed>>> = OnceLock::new();

/// Alone: submission `n` of `queue` handed over at `moment` (the engine's
/// thread): gone through by the scan's own thread, in their order, its commands on to the builder
/// (`frame::commands`), what it may write told as the last of its records is made (`solo::scanned`).
pub fn hand(n: u64, queue: u32, s: &Arc<Snapshot>, moment: u32) {
    let tx = TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Handed>();
        let _ = std::thread::Builder::new().name("native-scan".into()).spawn(move || {
            crate::thread::pin_native();
            let (mut s, mut m) = (Scan::default(), Maker::default());
            loop {
                // (Nothing to scan: a hand for the helpers.)
                let next = match rx.try_recv() {
                    Ok(x) => Some(x),
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => return,
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        let piece = TO_DO.lock().pop_front();
                        match piece {
                            Some(p) => {
                                m.make(&p);
                                continue;
                            }
                            None => rx.recv().ok(),
                        }
                    }
                };
                let Some((n, queue, snap, moment)) = next else { return };
                let t = std::time::Instant::now();
                let flip = super::frame::has_flip(&snap);
                // (To the builder first: it takes the sections as they come.)
                let stream = Arc::new(Stream::default());
                super::frame::commands(queue, snap.clone(), stream.clone(), moment, flip);
                s.list_into(n, queue, &snap, moment, &stream);
                STATS[0].fetch_add(1, Relaxed);
                STATS[1].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
                if flip {
                    super::memory::end_frame();
                }
            }
        });
        Mutex::new(tx)
    });
    let _ = tx.lock().send((n, queue, s.clone(), moment));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_a_plan_writes() {
        let p = Plan::of(vec![(0x2000, 0x2100), (0x1000, 0x1800), (0x1800, 0x1900), (0x1400, 0x1500)], false);
        assert_eq!(p.ranges, [(0x1000, 0x1900), (0x2000, 0x2100)]);
        for (a, n, w, c) in [(0x0f00, 0x100, false, false), (0x0f00, 0x101, true, false), (0x18ff, 1, true, true), (0x1900, 0x700, false, false), (0x1900, 0x701, true, false), (0x2000, 0x100, true, true), (0x2000, 0x101, true, false), (0x2100, 64, false, false), (0x1000, 0x2000, true, false)] {
            assert_eq!((p.writes(a, n), p.covers(a, n)), (w, c), "{a:#x}+{n:#x}");
        }
        let any = Plan::of(Vec::new(), true);
        assert!(any.writes(5, 1) && any.covers(5, 1));
        assert!(!Plan::default().writes(0, u64::MAX));
    }

    /// What a copy put somewhere is read at its source: of the last one before the section, whole in it, of
    /// its frame or the one before.
    #[test]
    fn a_table_at_its_copys_source() {
        let c = |order, frame, from| Copied { order, frame, to: 0x9000, from, n: 0x1000 };
        COPIES.write().extend([c(10, 3, 0x10000), c(20, 4, 0x20000)]);
        let at = |order, frame, a, n| copied_from(order, frame, a, n);
        assert_eq!((at(10, 3, 0x9100, 64), at(11, 3, 0x9100, 64), at(21, 4, 0x9100, 64)), (None, Some(0x10100), Some(0x20100)));
        assert_eq!((at(25, 5, 0x9FC0, 64), at(25, 6, 0x9FC0, 64), at(25, 5, 0x9FC0, 65), at(25, 5, 0x8FFF, 2)), (Some(0x20FC0), None, None, None));
        assert_eq!(at(25, 5, 0xA000, 64), None);
        COPIES.write().clear();
    }

    #[test]
    fn what_a_plan_names() {
        let mib = |m: u64| SPAN_BASE + (m << 20);
        let mut n = Names::default();
        n.begin();
        n.add(mib(9), mib(9) + 1, By::Read);
        n.add(mib(4) + 5, mib(6) + 1, By::Table);
        n.add(mib(5), mib(5) + 64, By::Write);
        n.add(0, 64, By::Read);
        let mut names = n.list.clone();
        names.sort_unstable();
        assert_eq!(names, [(4, By::Table), (5, By::Table), (6, By::Table), (9, By::Read)].map(|(m, b)| ((mib(m) >> 20) as u32) << 8 | b as u32));
        let p = Plan { names, ..Default::default() };
        assert!(p.names(&[(mib(0), 4 << 20), (mib(6), 1 << 20)]));
        assert!(p.names(&[(mib(7), (2 << 20) + 1)]));
        assert!(!p.names(&[(mib(0), 4 << 20), (mib(7), 2 << 20), (mib(10), 99 << 20), (mib(9), 0)]));
        assert!(Plan { anything: true, ..Default::default() }.names(&[(mib(1), 4)]));
        n.begin();
        assert!(n.list.is_empty());
        n.add(mib(9), mib(9) + 1, By::Read);
        assert_eq!(n.list.len(), 1);
    }

    #[test]
    fn ranges_join_and_are_told_once() {
        let mut v = vec![(0x9000, 0xA000), (0x3000, 0x4000), (0x1000, 0x2000), (0x2000, 0x2800), (0x1400, 0x1800), (0x5000, 0x6000)];
        join(&mut v, 1);
        assert_eq!(v, [(0x9000, 0xA000), (0x1000, 0x2800), (0x3000, 0x4000), (0x5000, 0x6000)]);
        let mut o = Once::default();
        assert!(o.first(0x1000, 64) && !o.first(0x1000, 64) && o.first(0x1000, 128));
        o.now += 1;
        assert!(o.first(0x1000, 64));
    }
}
