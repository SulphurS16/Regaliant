//! Recording: stretches of the engine's commands made into the card's (docs/native/PLAN.md section 3, "Threads").
//!
//! The builder (`build`) goes through the submissions in order on one thread: it keeps the queues' registers, decides who goes
//! on at which label, and cuts what it went through into pieces, each with the state its commands begin in. A piece is recorded
//! here by whoever is free (`Recorder`), into a recording of its own, without knowing the others: inside one everything is as if
//! there was only one thread, and between them one rule holds, a piece that `closes` ends behind a barrier for all it did, and
//! the one after it begins `clean`. They go to the card in their order, as soon as all before them are there (`Shared::deliver`).
//!
//! With no crew the builder's own thread records each piece as it is cut (the frame player, and every diagnosis that looks at
//! commands one by one).

use crate::draws::Gfx;
use crate::build::{Counts, Host};
use crate::images::{Images, Kind, Tex};
use crate::places::{self, Lies};
use crate::programs::{Formats, GfxKey, Program, Programs, Shader};
use crate::quick::{Map, Set};
use crate::regs::Regs;
use crate::space::Space;
use crate::tape::{Op, Snapshot};
use gpu::{Access, Commands, Gpu, Queue};
use parking_lot::{Condvar, Mutex, RwLock};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::mpsc;

/// (Tests, `crew <n>`: only so many of the threads that record take work. 0: all.)
pub static HANDS: AtomicUsize = AtomicUsize::new(0);

/// A command recorded, kept until its submission is done: said when the card stops answering in it.
#[derive(Clone, Debug)]
pub(crate) enum Did {
    Dispatch { program: u64, groups: [u32; 3] },
    Indirect { program: u64 },
    Copy { to: u64, bytes: u64 },
    /// (`args`: an indirect draw's, `count` of them at most.)
    Draw { vs: u64, ps: u64, count: u32, instances: u32, rect: bool, width: u32, height: u32, colors: u8, depth: bool, indexed: bool, args: Option<u64>, state: u32 },
    ClearDepth { width: u32, height: u32 },
    ClearColor { width: u32, height: u32 },
}

/// The rest of a recorded draw's state, said with it (by `Debug` alone, some of it): kept once for those that share it.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct DrawState {
    viewport: gpu::Viewport,
    scissor: gpu::Rect,
    raster: gpu::RasterState,
    clamp: bool,
    /// The targets' formats (colour, then depth: the `gpu` layer's numbers) and the depth target's
    /// image size.
    formats: [u8; 9],
    depth_size: (u32, u32),
}

impl Did {
    /// In words (`states`: the draws' states of its recording).
    fn said(&self, states: &[DrawState]) -> String {
        match *self {
            Did::Dispatch { program, groups } => format!("dispatch of {program:#x}, {}x{}x{} groups", groups[0], groups[1], groups[2]),
            Did::Indirect { program } => format!("indirect dispatch of {program:#x}"),
            Did::Copy { to, bytes } => format!("copy of {bytes:#x} bytes to {to:#x}"),
            Did::Draw { vs, ps, count, instances, rect, width, height, colors, depth, indexed, args, state } => format!(
                "{}draw{} of {vs:#x} and {ps:#x}, {}, into {width}x{height} (colour targets {colors:#04b}{}); {:?}",
                if indexed { "indexed " } else { "" },
                if rect { " of rects" } else { "" },
                match args {
                    Some(a) => format!("{count} at most by the arguments at {a:#x}"),
                    None => format!("{count} {} x{instances}", if indexed { "indices" } else { "vertices" }),
                },
                if depth { ", depth" } else { "" },
                states.get(state as usize)
            ),
            Did::ClearDepth { width, height } => format!("depth clear of {width}x{height}"),
            Did::ClearColor { width, height } => format!("colour clear of {width}x{height}"),
        }
    }
}

/// How many dwords of a program at `a` may be read.
pub(crate) fn readable(space: &Space, host: &Arc<dyn Host>, a: u64) -> usize {
    match space.find(a) {
        Some(p) => ((p.guest + p.size - a) / 4) as usize,
        None => host.readable_dwords(a),
    }
    .min(crate::programs::MOST_DWORDS)
}

/// A program known by its place: what lay there (`places`), how many had been put anywhere when it was last looked for, the submission it was last looked at in (while one is
/// carried out its programs stay), the address it is told.
struct Known<T> {
    lies: Option<Lies>,
    count: u64,
    turn: u64,
    it: T,
    told: u64,
}

impl<T> Known<T> {
    fn new(host: &dyn Host, a: u64, turn: u64, it: T, told: u64) -> Known<T> {
        let count = places::count();
        // (One that can't be read, near a mapping's end: looked up again each time.)
        let lies = Lies::now(a, places::WORDS, &|a, out| host.read(a, out));
        Known { turn: if lies.is_some() { turn } else { 0 }, lies, count, it, told }
    }
    fn still(&mut self, host: &dyn Host, a: u64) -> bool {
        let Some(l) = &self.lies else { return false };
        let count = places::count();
        if count != self.count {
            if places::number(a) != l.number {
                return false;
            }
            self.count = count;
        }
        let mut now = [0; places::WORDS];
        host.read(a, &mut now) && now == l.first
    }
}

/// Mappings looked up lately (`Recorder::near`), by windows of the game's addresses: each mesh is one by itself, and a frame draws some thousand of them, the same in the next.
const NEAR: usize = 2048;
struct Near {
    /// The space's version it is right for, the recording that holds its import.
    version: u64,
    recording: u64,
    place: crate::space::Place,
}

/// Where a game address lies (`Recorder::near`): the import, where in it, how many bytes from there on.
#[derive(Clone, Copy)]
struct Spot {
    import: *const crate::space::Import,
    at: u64,
    left: u64,
}

impl Spot {
    fn buffer(&self) -> &gpu::Buffer {
        // SAFETY: the recording under way holds the import (`Recorder::near`), and no spot outlives it.
        unsafe { &*self.import }.buffer()
    }
}

/// What a draw's state is worked out from: the queue, how often its context registers changed, the topology and the indices'
/// size, the programs (address, RSRC2), the user SGPR an indirect draw names for its start instance, whether it takes indices,
/// the submission.
#[derive(Clone, Copy, PartialEq)]
struct Asked {
    queue: usize,
    context: u64,
    uconfig: [u32; 2],
    programs: [(u64, u32); 2],
    instance: Option<Option<u32>>,
    indexed: bool,
    turn: u64,
}

/// So many states of draws are kept, from piece to piece and frame to frame: a frame has some thousand of them, nearly the same as the one before.
const STATES: usize = 2048;

impl Asked {
    /// The same but for the submission: its programs are looked at again then (`Recorder::still`).
    fn like(&self, o: &Asked) -> bool {
        *self == Asked { turn: self.turn, ..*o }
    }
    /// Where such a state is kept (`Recorder::known`).
    fn place(&self) -> usize {
        let p = self.programs;
        let x = self.context ^ (self.queue as u64) << 56 ^ (p[0].0 >> 8).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (p[1].0 >> 8).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ (self.uconfig[0] as u64) << 40 ^ (self.uconfig[1] as u64) << 50 ^ self.indexed as u64;
        (x ^ x >> 32 ^ x >> 13) as usize % STATES
    }
}

/// A target drawn into: the texture, its view, the level, the slice.
type Into_ = (Arc<Tex>, Arc<gpu::View>, u32, u32);

/// A draw's state worked out, for it and for those after it that ask for the same.
struct Ready {
    asked: Asked,
    /// The images' version its targets are right for.
    images: u64,
    g: Gfx,
    /// How much larger its target is for a program that goes by its place there (`PixelFacts::placed`), as floats' bits.
    larger: Option<[u32; 2]>,
    start: Option<u32>,
    colors: [Option<Into_>; 8],
    depth: Option<Into_>,
    /// The programs, each with the address it is told.
    vs: (Arc<Shader>, u64),
    ps: Option<(Arc<Shader>, u64)>,
    pipe: Arc<gpu::Pipeline>,
    /// The general programs' pipeline's key, and the formats of the last draw's buffers, which `pipe` may be made for (`Recorder::pipe`).
    key: GfxKey,
    formats: Formats,
    /// `pipe` is made for these formats, or none are known: nothing better is to come.
    made: bool,
    /// The pass it draws in, and the number of the one that was.
    pass: PassNow,
    pass_no: u64,
    state: DrawState,
    /// The recording its state is kept in, and where (`Walker::states`).
    state_at: Option<(u64, u32)>,
}

impl Ready {
    fn targets(&self) -> impl Iterator<Item = &Into_> {
        self.colors.iter().flatten().chain(&self.depth)
    }
}

/// What work waits for (docs/native/AGC.md section 8). The game's cache actions, partial flushes and waits are noted, and
/// carried out as one barrier in front of the work after them, if there was any before them: a frame of the courtyard
/// has some 365 such places and names each several times over. Its labels are written behind the next barrier, or
/// at the submission's end: on the console, too, they wait for the work before them and nothing waits for them but
/// who asks for them.
///
/// The arguments of indirect draws and dispatches are left out of these barriers (`gpu::Access::Arguments`: naming them
/// makes one nine times as dear and more): what was written is shown to them only in front of a command that reads some.
#[derive(Default)]
struct Order {
    /// There is work the last barrier doesn't cover; some of it is no copy of `Recorder::moved`'s.
    work: bool,
    other: bool,
    /// Those copies since the last barrier: [to, its end), [from, its end).
    moved: Vec<[u64; 4]>,
    /// It has to be done before anything more.
    wanted: bool,
    /// A pass ended since the last barrier: the next one's targets may be the same.
    pass: bool,
    /// How many barriers there had been when what was written was last shown to whatever reads arguments: what came after
    /// that many isn't. (Without a barrier of the game's since, nothing after it waits for anything written since.)
    told: Option<u64>,
    /// Barriers carried out so far.
    barriers: u64,
    /// The game's labels to be written once the work so far is done.
    late: Vec<Write>,
    /// What programs left for the processor and it hasn't got yet: (from, bytes) in the results' memory.
    left: Vec<(u64, u64)>,
    /// What its command processor writes otherwise: there for the work after it.
    early: Vec<Write>,
    /// Labels written while there was work no barrier covered: how many barriers there had been.
    open: Map<u64, u64>,
}

/// Dwords for the game's memory: the address, its place, the values.
#[derive(Clone)]
struct Write {
    addr: u64,
    import: Arc<crate::space::Import>,
    at: u64,
    vals: Words,
    /// The process's own memory behind it, where the card has a copy (`Space::twin`): the processor reads that.
    behind: Option<(Arc<crate::space::Import>, u64)>,
    /// The processor may wait for it, and read what the card left as soon as it is there.
    asked: bool,
}

/// A write's dwords: nearly always one or two, in place.
#[derive(Clone)]
pub(crate) enum Words {
    Few([u32; 2], usize),
    Many(Vec<u32>),
}

impl Words {
    fn of(v: &[u32]) -> Words {
        match *v {
            [a] => Words::Few([a, 0], 1),
            [a, b] => Words::Few([a, b], 2),
            _ => Words::Many(v.to_vec()),
        }
    }
}

impl std::ops::Deref for Words {
    type Target = [u32];
    fn deref(&self) -> &[u32] {
        match self {
            Words::Few(v, n) => &v[..*n],
            Words::Many(v) => v,
        }
    }
}

impl std::ops::DerefMut for Words {
    fn deref_mut(&mut self) -> &mut [u32] {
        match self {
            Words::Few(v, n) => &mut v[..*n],
            Words::Many(v) => v,
        }
    }
}

impl Order {
    /// Another write waits. (Those waiting go out side by side: where two meet, both hold the later one's values, so that
    /// their order doesn't matter. Nothing on the card could have told the values before apart.)
    fn write(&mut self, w: Write, label: bool) {
        let end = |x: &Write| x.addr + 4 * x.vals.len() as u64;
        for x in self.early.iter_mut().chain(&mut self.late) {
            for a in (x.addr.max(w.addr)..end(x).min(end(&w))).step_by(4) {
                x.vals[(a - x.addr) as usize / 4] = w.vals[(a - w.addr) as usize / 4];
            }
        }
        let to = if label { &mut self.late } else { &mut self.early };
        to.retain(|x| x.addr < w.addr || end(x) > end(&w));
        to.push(w);
    }
}

/// The round after `n` (`rdna::translate::native::LOD_PHASES`): each report that starts the measuring again begins one.
pub(crate) fn next_round(n: u32) -> u32 {
    (n + 1) % rdna::translate::native::LOD_PHASES
}

/// A 100 MHz clock from the builder's start (the console GPU's timestamp rate).
fn clock_100mhz() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    (START.get_or_init(std::time::Instant::now).elapsed().as_nanos() / 10) as u64
}

/// `AGC_LABELS=1` (tests): the kinds of labels the game writes: whether in another queue than the first, the packet's first dword (its event and cache actions), what is written; how many, the last one's address.
static LABEL_KINDS: parking_lot::Mutex<std::collections::BTreeMap<(bool, u32, u32), (u64, u64)>> = parking_lot::Mutex::new(std::collections::BTreeMap::new());
fn label_kinds_wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AGC_LABELS").is_ok_and(|v| v.trim() == "1"))
}
pub fn label_kinds() -> String {
    LABEL_KINDS.lock().iter().map(|((other, w, sel), (n, a))| format!("{n} {} queue, first dword {w:#x} (caches written back {}), select {sel}, the last at {a:#x}\n", if *other { "another" } else { "the first" }, w >> 21 & 1)).collect()
}

/// What a command of synchronization or memory work asks (`Op::Effect`), for the builder and for who records it alike.
pub(crate) enum Effect {
    /// RELEASE_MEM: once the work before is done, a value (DATA_SEL 1: 32 bits, 2: 64).
    Label(u64, Words),
    /// RELEASE_MEM of the card's clock.
    Clock(u64),
    /// The command processor's own write: WRITE_DATA, COPY_DATA of an immediate value.
    Write(u64, Words),
    /// WAIT_REG_MEM, WAIT_REG_MEM64 on memory: (address, 64 bits, function, reference, mask).
    Wait { addr: u64, wide: bool, func: u32, reference: u64, mask: u64 },
    /// DMA_DATA, COPY_DATA between memory; `fill`: with this value instead.
    Copy { src: u64, dst: u64, bytes: u64, fill: Option<u32> },
    Flush,
    Nothing,
    /// Not carried out: what it is, whether it is a flush all the same.
    Not(&'static str, bool),
}

impl Effect {
    pub fn of(op: u32, p: &[u32]) -> Effect {
        let w = |k: usize| p.get(k).copied().unwrap_or(0);
        let a64 = |lo: u32, hi: u32| lo as u64 | (hi as u64) << 32;
        match op {
            0x49 => {
                let a = a64(w(2) & !3, w(3));
                match (w(1) >> 29) & 7 {
                    1 => Effect::Label(a, Words::of(&[w(4)])),
                    2 => Effect::Label(a, Words::of(&[w(4), w(5)])),
                    0 => Effect::Flush,
                    3 | 4 => Effect::Clock(a),
                    _ => Effect::Not("RELEASE_MEM of another kind of value", true),
                }
            }
            0x37 => {
                let c = w(0);
                if !matches!((c >> 8) & 0xF, 1 | 2 | 5) || p.len() <= 3 {
                    return Effect::Not("WRITE_DATA to a register", false);
                }
                // (Bit 16: every value to the same place.)
                Effect::Write(a64(w(1), w(2)), Words::of(if (c >> 16) & 1 != 0 { &p[p.len() - 1..] } else { &p[3..] }))
            }
            0x3C | 0x93 => {
                let c = w(0);
                if (c >> 4) & 3 != 1 {
                    return Effect::Not("a wait on a register", false);
                }
                let wide = op == 0x93;
                let (reference, mask) = if wide { (a64(w(3), w(4)), a64(w(5), w(6))) } else { (w(3) as u64, w(4) as u64) };
                Effect::Wait { addr: (w(1) & if wide { !7 } else { !3 }) as u64 | (w(2) as u64) << 32, wide, func: c & 7, reference, mask }
            }
            // (SRC_SEL 2: a fill.)
            0x50 => {
                let (c1, c6) = (w(0), w(5));
                let (src_sel, dst_sel) = ((c1 >> 29) & 3, (c1 >> 20) & 3);
                let bytes = (c6 & 0x03FF_FFFF) as u64;
                let (sas, das, saic, daic) = ((c6 >> 26) & 1 != 0, (c6 >> 27) & 1 != 0, (c6 >> 28) & 1 != 0, (c6 >> 29) & 1 != 0);
                let (src, dst) = (a64(w(1), w(2)), a64(w(3), w(4)));
                if bytes == 0 {
                    return Effect::Nothing;
                }
                if dst_sel != 0 || das || daic || saic || bytes & 3 != 0 {
                    return Effect::Not("DMA_DATA not into memory", false);
                }
                match src_sel {
                    2 => Effect::Copy { src: 0, dst, bytes, fill: Some(src as u32) },
                    0 | 3 if !sas => Effect::Copy { src, dst, bytes, fill: None },
                    _ => Effect::Not("DMA_DATA from a register", false),
                }
            }
            // (A value from memory, an immediate one.)
            0x40 => {
                let c = w(0);
                let (src, dst, wide) = (c & 0xF, (c >> 8) & 0xF, (c >> 16) & 1 != 0);
                let (from, to) = (a64(w(1), w(2)), a64(w(3), w(4)));
                match (src, matches!(dst, 1 | 2 | 5)) {
                    (1 | 2, true) => Effect::Copy { src: from, dst: to, bytes: if wide { 8 } else { 4 }, fill: None },
                    (5, true) => Effect::Write(to, Words::of(&[from as u32, (from >> 32) as u32][..if wide { 2 } else { 1 }])),
                    _ => Effect::Not("COPY_DATA of a register or a timestamp", false),
                }
            }
            0x58 | 0x46 => Effect::Flush,
            // (PFP_SYNC_ME.)
            0x42 => Effect::Nothing,
            _ => Effect::Not("a command", false),
        }
    }
}

/// Whether the card can write `n` dwords at `addr` as a label, and where they lie.
pub(crate) fn label_place(space: &Space, addr: u64, n: usize) -> Result<crate::space::Place, &'static str> {
    space.uses(addr, 4 * n as u64);
    let Some(p) = space.find(addr) else { return Err("which no imported mapping shows") };
    if addr + 4 * n as u64 > p.guest + p.size || addr & 3 != 0 || n == 0 || n > 16384 {
        return Err("of an odd size or place");
    }
    Ok(p)
}

/// What a draw command draws.
#[derive(Clone, Copy)]
enum Args<'a> {
    /// `kind`: the command's opcode; `count` vertices or indices from `offset`; `w`: the index buffer
    /// and its size where the draw names them.
    Direct { kind: u8, count: u32, offset: u32, w: &'a [u32] },
    /// Arguments in the game's memory: `kind`, the command's opcode (0x24 a draw, 0x25 an indexed one,
    /// 0x2C and 0x38 several); `w`, its words.
    Indirect { kind: u32, w: &'a [u32] },
}

/// An indirect draw's arguments as the card reads them (`Walker::indirect`).
struct Indirect {
    /// Their address in the game's memory, where they lie.
    args: u64,
    at: Spot,
    indexed: bool,
    /// How many draws at most, and the bytes from one's arguments to the next's.
    most: u32,
    stride: u32,
    /// Where the card reads how many.
    count: Option<Spot>,
    /// The user SGPR the command names for the start instance.
    instance: Option<u32>,
    /// Read out of `Shared::fetched` instead, there.
    own: Option<u64>,
}

/// Bytes of the copies of counts (`Recorder::fetched`), used in turn: some 90 frames' worth. (The largest list, the effects' models', takes 84 KiB of the 88 a frame. No frame may still draw from what a later one
/// writes over.)
const FETCHED: u64 = 8 << 20;

/// The targets of the pass under way: each slot's texture, level and slice.
#[derive(Clone, PartialEq, Eq, Hash)]
struct PassNow {
    colors: [Option<(usize, u32, u32)>; 8],
    depth: Option<(usize, u32, u32)>,
    width: u32,
    height: u32,
}

impl PassNow {
    /// Whether draws into `o`'s targets can go into this one: it has them all, each in its place.
    fn holds(&self, o: &PassNow) -> bool {
        (self.width, self.height, &self.depth) == (o.width, o.height, &o.depth) && self.colors.iter().zip(&o.colors).all(|(a, b)| b.is_none() || a == b)
    }

    /// One for the draws of both: every target in the place both know it at, no image twice.
    fn with(&self, o: &PassNow) -> Option<PassNow> {
        if (self.width, self.height, &self.depth) != (o.width, o.height, &o.depth) || self.colors.iter().zip(&o.colors).any(|(a, b)| a.is_some() && b.is_some() && a != b) {
            return None;
        }
        let colors: [_; 8] = std::array::from_fn(|m| self.colors[m].or(o.colors[m]));
        let twice = (0..8).any(|m| colors[m].is_some() && colors[..m].contains(&colors[m]));
        (!twice).then(|| PassNow { colors, ..self.clone() })
    }
}

/// The targets of a pass as it is begun: those of its draws, and what others next to them draw into too. (The game's lists change
/// between two sets with every other draw: the moving objects draw into the motion's target as well. Each change was a pass begun
/// again behind a barrier for the targets' sake, 53 of a frame's 56 geometry passes in the courtyard, 2026-12-22.)
#[derive(Clone)]
struct Wide {
    now: PassNow,
    colors: [Option<Into_>; 8],
    depth: Option<Into_>,
}

impl Wide {
    fn of(r: &Ready) -> Wide {
        Wide { now: r.pass.clone(), colors: r.colors.clone(), depth: r.depth.clone() }
    }

    fn with(&self, o: &Wide) -> Option<Wide> {
        let now = self.now.with(&o.now)?;
        Some(Wide { now, colors: std::array::from_fn(|m| self.colors[m].clone().or_else(|| o.colors[m].clone())), depth: self.depth.clone() })
    }

    fn targets(&self) -> impl Iterator<Item = &Into_> {
        self.colors.iter().flatten().chain(&self.depth)
    }
}

/// A queue's state between two commands.
#[derive(Clone, Default)]
pub(crate) struct State {
    pub id: u32,
    pub regs: Regs,
    /// The context registers pushed by the library's context state operation (private 12), newest last.
    pub stack: Vec<Box<[u32; 0x400]>>,
    pub bases: [u64; 16],
    pub index_base: u64,
    pub index_size: u32,
    pub instances: u32,
}

impl State {
    /// Carries out a command that only changes what the next ones find here. False: it is another kind. (Err: said by the
    /// builder, once.)
    #[inline]
    pub fn set(&mut self, op: Op, w: &[u32], cleared: &[(u32, u32)]) -> Result<bool, &'static str> {
        match op {
            Op::Set { space, reg, .. } => self.regs.set(space, reg, w),
            Op::Pairs { .. } | Op::Regs { .. } | Op::Bound(_) => {
                if !self.regs.listed(op, w) {
                    return Err("a set of programs' registers cut short");
                }
            }
            Op::ClearState => self.regs.clear_state(cleared),
            Op::IndexBase(a) => self.index_base = a,
            Op::IndexSize(n) => self.index_size = n,
            Op::Instances(n) => self.instances = n,
            Op::Base { index, addr } => self.bases[(index & 0xF) as usize] = addr,
            Op::Nop => {}
            // The library's context state operation (its passes save the engine's context registers, set their own and draw,
            // then restore them): 0 cleared, 1 pushed, 2 popped, 3 pushed and cleared. The engine's ordinary draws rely on
            // it: they leave registers such as CB_COLOR_CONTROL at their cleared values, and a pass's left behind turned
            // their colour off.
            Op::Private { op: crate::tape::CONTEXT_STATE, .. } if !w.is_empty() => {
                if matches!(w[0], 1 | 3) {
                    if self.stack.len() >= 64 {
                        return Err("context state pushes 64 deep without a pop: not kept");
                    }
                    self.stack.push(self.regs.ctx.clone());
                }
                match w[0] {
                    0 | 3 => self.regs.clear_state(cleared),
                    2 => match self.stack.pop() {
                        Some(c) => self.regs.put_context(c),
                        None => return Err("a context state pop without a push"),
                    },
                    1 => {}
                    _ => return Err("a context state operation unknown here"),
                }
            }
            // A compute queue's reset: its SH registers cleared.
            Op::Private { op: crate::tape::ACB_RESET, .. } => self.regs.sh.fill(0),
            _ => return Ok(false),
        }
        Ok(true)
    }
}

/// Commands of one queue, one after another.
#[derive(Clone)]
pub(crate) struct Part {
    pub queue: usize,
    pub snap: Arc<Snapshot>,
    /// Stretches of its lists: (list, from, to).
    pub runs: Vec<(usize, usize, usize)>,
    /// The queue's state where they begin; None: as its last part in this piece left it.
    pub state: Option<Box<State>>,
    /// The submission of the game's they belong to, counted.
    pub turn: u64,
}

/// What one recording is made of.
pub(crate) struct Piece {
    /// Counted from 1, all together.
    pub number: u64,
    /// The card's queue it goes to, and the piece before it there (0: none): those of one queue go in their order.
    pub queue: Queue,
    pub before: u64,
    /// The piece of the other queue it comes after (0: none).
    pub after: u64,
    pub parts: Vec<Part>,
    /// All that was recorded before it ended behind a barrier.
    pub clean: bool,
    /// It has to end behind one.
    pub closes: bool,
    /// Flips reserved, shown once it is done.
    pub tickets: Vec<u64>,
    /// How many submissions of the game's had come when the last of its commands did (`Space::follow`).
    pub news: u64,
    /// Which lanes measure what textures need where it begins (`rdna::translate::native::LOD_PHASES`).
    pub round: u32,
    /// All its work comes again with a picture in between (`build::Host::repeats`), and the game's submission it is of, counted as they came;
    /// `build::Host::mark` for it. `apart`: only where such work is wanted (`build::Again::Apart`).
    pub again: bool,
    pub apart: bool,
    pub came: u64,
    pub mark: u64,
    /// When it was cut.
    pub cut: Option<std::time::Instant>,
}

/// A piece recorded.
#[derive(Default)]
pub(crate) struct Finished {
    number: u64,
    queue: Queue,
    before: u64,
    after: u64,
    work: Vec<gpu::Submission>,
    news: u64,
    held: Vec<Arc<crate::space::Import>>,
    /// Where it writes at the card's own address.
    writes: Vec<crate::space::Writes>,
    held_tex: Vec<Arc<Tex>>,
    tickets: Vec<u64>,
    did: Vec<Did>,
    states: Vec<DrawState>,
    span: Option<(u32, u32)>,
    /// Each step's end on the card's clock and what it was (`build::STEPS`).
    times: Vec<(u32, String)>,
    /// When the last of its commands came, when it was cut, when it was recorded (`build::TRACE`).
    when: [Option<std::time::Instant>; 3],
    blocks: Vec<Arc<Block>>,
    /// The window's images it draws (`build::Shown`): the submission ends with it, and begins with it where it has to wait for one.
    meets: gpu::Meets,
    /// It was a picture in between.
    again: bool,
    /// Its work, to be done again.
    kept: Option<Kept>,
    /// It is a picture in between: what comes again of a frame, before `work`.
    between: Option<Between>,
}

/// A picture in between (`build::Picture`): of which frame (`Shared::repeat`), whether it is that one's last, what goes before its work.
struct Between {
    frame: (u64, u64),
    last: bool,
    first: gpu::Submission,
    views: Vec<(u64, gpu::Submission)>,
    own: Option<gpu::Submission>,
    apart: bool,
}

impl Finished {
    /// Work of the port's own between the game's (`build::Host::behind`); `came`: of the game's submission it is among, while pictures come
    /// between frames.
    pub fn own(number: u64, queue: Queue, before: u64, news: u64, b: crate::build::Behind, came: Option<u64>) -> Finished {
        use crate::build::Comes;
        // (It ends behind a barrier of its own, and what was before it does too.)
        let kept = came.filter(|_| b.comes != Comes::Never).map(|came| Kept { number, before, came, closes: true, anew: b.comes == Comes::Anew, held_tex: b.held.clone(), ..Kept::of(b.work.clone()) });
        Finished { number, queue, before, work: vec![b.work], news, held_tex: b.held, kept, ..Default::default() }
    }

    /// The end of a frame, said behind the pictures that came after it (`build::Host::ends_frame`).
    pub fn label(gpu: &'static Gpu, space: &Space, number: u64, before: u64, news: u64, addr: u64, vals: &[u32]) -> Finished {
        let mut f = Finished { number, before, news, ..Default::default() };
        let work = label_place(space, addr, vals.len()).map_err(str::to_string).and_then(|p| {
            let mut c = gpu.commands()?;
            c.buffers(Access::All, Access::CopyTo);
            c.buffers(Access::All, Access::Host);
            c.barriers();
            f.writes.push(crate::space::Writes::new(&p.import));
            c.write_buffer(p.import.buffer(), p.offset + (addr - p.guest), vals);
            f.held.push(p.import.clone());
            if let Some((here, at)) = space.behind(addr) {
                c.write_buffer(here.buffer(), at, vals);
                f.held.push(here);
            }
            c.buffers(Access::CopyTo, Access::Work);
            c.barriers();
            Ok(c.finish())
        });
        match work {
            Ok(w) if w.broken() => return Finished::label(gpu, space, number, before, news, addr, vals),
            Ok(w) => f.work.push(w),
            Err(e) => gpu::say(2, &format!("render: the end of a frame at {addr:#x} can't be said: {e}")),
        }
        f
    }

    /// The work that shows a frame, recorded by the game's side; the flip's ticket goes with it.
    pub fn shown(number: u64, queue: Queue, before: u64, news: u64, s: crate::build::Shown, ticket: u64) -> Finished {
        Finished { number, queue, before, work: vec![s.work], news, tickets: vec![ticket], meets: s.meets, ..Default::default() }
    }

    /// A picture in between, of `frame`, `last` its last: in the first queue, after piece `after` of the other. None: nothing goes there after all.
    pub fn picture(number: u64, before: u64, after: u64, news: u64, frame: (u64, u64), last: bool, p: Option<crate::build::Picture>) -> Finished {
        let Some(p) = p else { return Finished { number, before, news, ..Default::default() } };
        let (shown, meets) = p.shown.map(|s| (s.work, s.meets)).unzip();
        let (own, held_tex) = p.own.map(|b| (b.work, b.held)).unzip();
        Finished { number, before, after, work: shown.into_iter().chain(p.last).collect(), news, tickets: vec![p.ticket], meets: meets.unwrap_or_default(), held_tex: held_tex.unwrap_or_default(), between: Some(Between { frame, last, first: p.first, views: p.views, own, apart: p.apart }), ..Default::default() }
    }
}

/// A piece's work as it went to the card, to be done again for a picture in between: in the card's first queue whichever it was in, with
/// all it needs held (the engine takes the frame for over meanwhile).
#[derive(Clone)]
pub(crate) struct Kept {
    number: u64,
    before: u64,
    came: u64,
    mark: u64,
    clean: bool,
    closes: bool,
    /// Something of the port's own that can't be done twice: another comes in its place (`build::Comes::Anew`).
    anew: bool,
    apart: bool,
    work: gpu::Submission,
    /// (Not what it writes to at the card's own address, `Writes`: that was for the frame. Until the picture in between comes nothing may hold back who moves memory or lends it.)
    held: Vec<Arc<crate::space::Import>>,
    held_tex: Vec<Arc<Tex>>,
    blocks: Vec<Arc<Block>>,
    /// (Where one looks at them by hand, `Recorder::order`: what it does.)
    did: Vec<Did>,
}

impl Kept {
    fn of(work: gpu::Submission) -> Kept {
        Kept { number: 0, before: 0, came: 0, mark: 0, clean: false, closes: false, anew: false, apart: false, work, held: Vec::new(), held_tex: Vec::new(), blocks: Vec::new(), did: Vec::new() }
    }

    /// In words: its number, the one before it, the game's submission, its first commands and how many.
    fn said(&self) -> String {
        let mut names: Vec<String> = Vec::new();
        for d in &self.did {
            let s = match d {
                Did::Dispatch { program, .. } | Did::Indirect { program } => format!("{program:#x}"),
                Did::Draw { width, height, ps, .. } => format!("draw {width}x{height} {ps:#x}"),
                Did::Copy { .. } => "copy".into(),
                Did::ClearDepth { width, height } | Did::ClearColor { width, height } => format!("clear {width}x{height}"),
            };
            if names.last() != Some(&s) && names.len() < 40 {
                names.push(s);
            }
        }
        format!("{} after {}, of submission {}{}{}, {} commands: {}", self.number, self.before, self.came, if self.clean { ", begins clean" } else { "" }, if self.closes { ", closes" } else { "" }, self.did.len(), names.join(" "))
    }
}

/// What was submitted at once, for whoever waits for the card: the submission's number and queue, the pieces in it, its flips, what
/// it holds with the draws' states (a piece each), the card's clock before and after each piece, the blocks whose commands' data it
/// read last.
pub(crate) struct Done {
    pub submission: u64,
    pub queue: Queue,
    pub pieces: Vec<u64>,
    pub tickets: Vec<u64>,
    pub did: Vec<(Vec<Did>, Vec<DrawState>)>,
    pub spans: Vec<(u32, u32)>,
    /// Which of the pieces each of these is.
    pub spanned: Vec<usize>,
    /// The same around pictures in between.
    pub between: Vec<(u32, u32)>,
    /// Each piece's steps (`build::STEPS`).
    pub times: Vec<Vec<(u32, String)>>,
    /// Each piece's way to the card (`Finished::when`), and when the submission was handed over.
    pub when: Vec<[Option<std::time::Instant>; 3]>,
    pub sent: Option<std::time::Instant>,
    pub blocks: Vec<Arc<Block>>,
}

/// A command's mark for `gpu::Commands::mark`: its piece (of the last 4,096), its place among those the piece did.
fn mark(piece: u64, at: usize) -> u32 {
    (piece as u32) << 20 | (at as u32 & 0xF_FFFF)
}

impl Done {
    /// The command a mark stands for, if it is one of these.
    pub fn marked(&self, mark: u32) -> Option<String> {
        let k = self.pieces.iter().position(|&p| p as u32 & 0xFFF == mark >> 20)?;
        let (did, states) = self.did.get(k)?;
        let at = (mark & 0xF_FFFF) as usize;
        Some(format!("command {at} of piece {}, {} of {}: {}", self.pieces[k], k + 1, self.pieces.len(), did.get(at).map_or("(nothing more in it)".into(), |d| d.said(states))))
    }

    /// What its piece `k` holds, in numbers: draws, dispatches, copies, clears, targets' size of the last draw, and its first command.
    pub fn short(&self, k: usize) -> String {
        let Some((did, states)) = self.did.get(k) else { return String::new() };
        let (mut n, mut size) = ([0u32; 4], (0, 0));
        for d in did {
            match d {
                Did::Draw { width, height, .. } => (n[0], size) = (n[0] + 1, (*width, *height)),
                Did::Dispatch { .. } | Did::Indirect { .. } => n[1] += 1,
                Did::Copy { .. } => n[2] += 1,
                Did::ClearDepth { .. } | Did::ClearColor { .. } => n[3] += 1,
            }
        }
        format!("{} {} {} {} {}x{} {}", n[0], n[1], n[2], n[3], size.0, size.1, did.first().map_or(String::new(), |d| d.said(states)))
    }

    /// The commands around the one a mark stands for, in words, if it is one of these: `before` of them, itself, `after` more, each with its place among all this holds; and their programs.
    pub fn around(&self, mark: u32, before: usize, after: usize) -> Option<(Vec<(usize, String)>, Vec<u64>)> {
        let k = self.pieces.iter().position(|&p| p as u32 & 0xFFF == mark >> 20)?;
        let at = self.did[..k.min(self.did.len())].iter().map(|d| d.0.len()).sum::<usize>() + (mark & 0xF_FFFF) as usize;
        let mut programs = Vec::new();
        let l = self.did.iter().flat_map(|(d, s)| d.iter().map(move |d| (d, s))).enumerate().skip(at.saturating_sub(before)).take(at.min(before) + 1 + after);
        let l = l.map(|(n, (d, s))| {
            let of = match *d {
                Did::Dispatch { program, .. } | Did::Indirect { program } => [program, 0],
                Did::Draw { vs, ps, .. } => [vs, ps],
                _ => [0; 2],
            };
            programs.extend(of.into_iter().filter(|&a| a != 0));
            (n, d.said(s))
        });
        let l = l.collect();
        programs.sort_unstable();
        programs.dedup();
        Some((l, programs))
    }

    /// What it holds in words, `most` commands from its end (`last`) or its beginning.
    pub fn said(&self, most: usize, last: bool) -> (usize, Vec<String>) {
        let all = self.did.iter().map(|d| d.0.len()).sum();
        let l = self.did.iter().flat_map(|(d, s)| d.iter().map(move |d| (d, s)));
        let words = |(d, s): (&Did, &Vec<DrawState>)| d.said(s);
        (all, if last { l.rev().take(most).map(words).collect() } else { l.take(most).map(words).collect() })
    }
}

/// Memory for commands' SGPR data (user data, addresses), given out in blocks: a recorder fills one after another.
const BLOCK: u64 = 256 << 10;
const BLOCKS: u64 = 256;

/// The free ones.
pub(crate) struct Blocks {
    free: Mutex<Vec<u64>>,
    back: Condvar,
}

/// One given out: free again once nothing that reads it is left, the pieces on their way (each holds those it uses) and those kept to be
/// done again. (Not by the piece that filled it, as until 2026-12-23: one before it may be in the card's other queue and still read it. A
/// program read address 0 and the device was lost: run 20261223-014525.)
pub(crate) struct Block {
    at: u64,
    home: Option<Arc<Blocks>>,
}

impl Drop for Block {
    fn drop(&mut self) {
        if let Some(h) = &self.home {
            h.free.lock().push(self.at);
            h.back.notify_all();
        }
    }
}

/// Pieces on their way at once are fewer than this by far.
const PIECES: u64 = 1 << 14;

/// The submissions' order (`Shared::deliver`).
struct Outbox {
    ready: BTreeMap<u64, Finished>,
    /// The last piece sent of each queue.
    last: [u64; 2],
    /// The last pieces sent and the submissions they went in, by the piece's number (modulo `PIECES`).
    sent: Vec<(u64, u64)>,
    /// All pieces up to this one were sent.
    through: u64,
    /// Somebody is sending.
    busy: bool,
}

impl Outbox {
    /// The submission piece `n` went in.
    fn went(&self, n: u64) -> Option<u64> {
        self.sent.get((n % PIECES) as usize).filter(|x| x.0 == n).map(|x| x.1)
    }
    /// It is its turn in its queue, and what it comes after went to the card.
    fn may_go(&self, f: &Finished) -> bool {
        f.before == self.last[f.queue as usize] && (f.after == 0 || self.went(f.after).is_some())
    }
}

/// What all who record share.
pub(crate) struct Shared {
    pub gpu: &'static Gpu,
    pub host: Arc<dyn Host>,
    pub space: &'static Space,
    pub images: &'static Images,
    pub programs: Arc<Programs>,
    pub counts: Arc<Counts>,
    /// The context registers' cleared values.
    pub cleared: Mutex<Arc<Vec<(u32, u32)>>>,
    /// Messages said, by kind, and how often.
    said: Mutex<HashMap<String, u64>>,
    /// Draws left out, by why.
    left: Mutex<HashMap<&'static str, u64>>,
    /// Addresses something waited for: labels, whatever writes them.
    pub waited: RwLock<Set<u64>>,
    /// The vertex programs asked about, and their start instance's user SGPR and one (0: none).
    pub starts: Mutex<HashMap<u64, u32>>,
    /// The program that writes the LOD statistics' report, and the one that carries out gathered copies (made at the first; None:
    /// refused).
    lod_report: std::sync::OnceLock<Option<gpu::Pipeline>>,
    copier: std::sync::OnceLock<Option<gpu::Pipeline>>,
    /// Where the first queue's copies of what the second counted for its draws go, one behind the other, and how far that is (`Recorder::fetched`; made at the first).
    fetched: std::sync::OnceLock<Option<(gpu::Buffer, AtomicU64)>>,
    data: gpu::Buffer,
    blocks: Arc<Blocks>,
    /// The pieces that can be done again, in the order they went to the card (`Shared::repeat`), and a barrier between two of them.
    kept: Mutex<Vec<Kept>>,
    between: Mutex<Option<gpu::Submission>>,
    /// The frames up to this submission of the game's aren't done again any more: their pieces aren't kept.
    over_with: AtomicU64,
    /// Pieces to be recorded, and whether there will be no more.
    work: Mutex<(VecDeque<Piece>, bool)>,
    go: Condvar,
    out: Mutex<Outbox>,
    sent: Condvar,
    /// By queue.
    done: [Mutex<mpsc::Sender<Done>>; 2],
    /// All pieces up to this one are done, and which of the others are, by their number (modulo `PIECES`).
    finished: AtomicU64,
    over: Vec<AtomicU64>,
    /// Submissions of the game's that have come, and those of them whose memory the card has been brought (`Piece::news`).
    pub came: AtomicU64,
    followed: AtomicU64,
    /// The card's clock is noted around each piece.
    pub clock: AtomicBool,
    /// Stamps on their way (`build::Host::stamp`): the piece, the stamp's name, the question to the card.
    pub stamps: Mutex<Vec<(u64, u32, u32)>>,
    /// Recordings the last picture in between was made of, and how many were made of far fewer than the one before.
    pub recordings: AtomicU64,
    pub fewer: AtomicU64,
    /// This program's dispatches and draws are left out (`Stepper::skip`; 0: none).
    pub skip: AtomicU64,
    /// Rect-list draws drawn (`Host::switch("rect")`: on unless turned off since the card's hang with them was found, a pixel
    /// program run where the console's pixel stage does not run, `Gfx::pixel_runs`); draws with no target that write memory
    /// drawn (`attachless`).
    rect_on: bool,
    attachless_on: bool,
    /// What is kept to be done again says what it does (`Host::switch("between_look")`).
    names_on: bool,
}

impl Shared {
    #[allow(clippy::too_many_arguments)]
    pub fn new(host: Arc<dyn Host>, space: &'static Space, images: &'static Images, programs: Arc<Programs>, counts: Arc<Counts>, done: [mpsc::Sender<Done>; 2]) -> Result<Arc<Shared>, String> {
        let gpu = space.gpu();
        Ok(Arc::new(Shared {
            gpu,
            space,
            images,
            programs,
            counts,
            cleared: Mutex::new(Arc::new(host.cleared())),
            said: Mutex::default(),
            left: Mutex::default(),
            waited: RwLock::default(),
            starts: Mutex::default(),
            lod_report: Default::default(),
            copier: Default::default(),
            fetched: Default::default(),
            data: gpu.upload_buffer(BLOCK * BLOCKS)?,
            blocks: Arc::new(Blocks { free: Mutex::new((0..BLOCKS).map(|k| k * BLOCK).collect()), back: Condvar::new() }),
            kept: Mutex::default(),
            between: Mutex::default(),
            over_with: AtomicU64::new(0),
            work: Mutex::default(),
            go: Condvar::new(),
            out: Mutex::new(Outbox { ready: BTreeMap::new(), last: [0; 2], sent: vec![(0, 0); PIECES as usize], through: 0, busy: false }),
            sent: Condvar::new(),
            done: done.map(Mutex::new),
            finished: AtomicU64::new(0),
            over: (0..PIECES).map(|_| AtomicU64::new(0)).collect(),
            came: AtomicU64::new(0),
            followed: AtomicU64::new(0),
            clock: AtomicBool::new(false),
            stamps: Mutex::new(Vec::new()),
            recordings: AtomicU64::new(0),
            fewer: AtomicU64::new(0),
            skip: AtomicU64::new(0),
            rect_on: host.switch("rect"),
            attachless_on: host.switch("attachless"),
            names_on: host.switch("between_look"),
            host,
        }))
    }

    pub fn once(&self, kind: &str, level: u8, text: &str) {
        let n = {
            let mut g = self.said.lock();
            let n = g.entry(kind.to_string()).or_insert(0);
            *n += 1;
            *n
        };
        if n <= 3 {
            self.host.say(level, text);
        }
    }

    /// The draws left out, by why, for the status line.
    pub fn left_line(&self) -> String {
        let g = self.left.lock();
        let mut l: Vec<_> = g.iter().collect();
        l.sort_by_key(|x| std::cmp::Reverse(*x.1));
        l.iter().map(|(w, n)| format!("{n} {w}")).collect::<Vec<_>>().join(", ")
    }

    /// A piece for whoever is free.
    pub fn ask(&self, p: Piece) {
        self.work.lock().0.push_back(p);
        self.go.notify_one();
    }

    /// The threads that record end once nothing is left to do.
    pub fn end(&self) {
        self.work.lock().1 = true;
        self.go.notify_all();
    }

    /// `threads` threads that record what is asked for.
    pub fn crew(self: &Arc<Shared>, threads: usize) -> usize {
        (0..threads)
            .filter(|&k| {
                let me = self.clone();
                let run = move || {
                    let mut r = Recorder::new(me.clone());
                    loop {
                        // (Tests: only the first `HANDS` of them.)
                        while HANDS.load(Relaxed).checked_sub(1).is_some_and(|n| k > n) {
                            std::thread::sleep(std::time::Duration::from_millis(20));
                        }
                        me.host.on_a_frame();
                        let p = {
                            let mut g = me.work.lock();
                            loop {
                                if let Some(p) = g.0.pop_front() {
                                    break p;
                                }
                                if g.1 {
                                    return;
                                }
                                if me.go.wait_for(&mut g, std::time::Duration::from_millis(250)).timed_out() && g.0.is_empty() {
                                    // (With nothing to do it still lets go of targets that are no more.)
                                    parking_lot::MutexGuard::unlocked(&mut g, || r.refresh());
                                }
                            }
                        };
                        let f = r.run(p);
                        me.deliver(f);
                    }
                };
                // (Programs met for the first time are translated here: that takes a deep stack.)
                std::thread::Builder::new().name(format!("render-record {k}")).stack_size(16 << 20).spawn(run).is_ok()
            })
            .count()
    }

    /// A piece is recorded: it goes to the card with those behind it in its queue, once all before it there went, and what it comes
    /// after in the other one.
    pub fn deliver(&self, f: Finished) {
        let mut g = self.out.lock();
        g.ready.insert(f.number, f);
        if g.busy {
            return;
        }
        g.busy = true;
        while let Some(n) = g.ready.values().find(|f| g.may_go(f)).map(|f| f.number) {
            let mut l: Vec<Finished> = g.ready.remove(&n).into_iter().collect();
            let (queue, after) = (l[0].queue, l[0].after);
            g.last[queue as usize] = n;
            // (Those that come after nothing the first doesn't: one submission has one wait, and one signal at its end.)
            while let Some(n) = g.ready.values().find(|f| f.queue == queue && l.last().is_some_and(|x| x.meets.signals.is_empty()) && f.meets.waits.is_empty()).filter(|f| g.may_go(f) && (f.after == 0 || g.went(f.after) <= g.went(after))).map(|f| f.number) {
                l.extend(g.ready.remove(&n));
                g.last[queue as usize] = n;
            }
            let after = g.went(after).unwrap_or(0);
            let pieces: Vec<u64> = l.iter().map(|f| f.number).collect();
            drop(g);
            let s = self.send(l, queue, after);
            g = self.out.lock();
            for n in pieces {
                g.sent[(n % PIECES) as usize] = (n, s);
            }
            while g.went(g.through + 1).is_some() {
                g.through += 1;
            }
        }
        g.busy = false;
        self.sent.notify_all();
    }

    /// Waits until every piece up to `number` went to the card.
    pub fn rest(&self, number: u64) {
        let mut g = self.out.lock();
        while g.through < number || g.busy {
            self.sent.wait(&mut g);
        }
    }

    /// Whether the card is done with piece `n`.
    pub fn over(&self, n: u64) -> bool {
        n <= self.finished.load(Acquire) || self.over[(n % PIECES) as usize].load(Acquire) == n
    }

    /// The same by the card's own count, for a piece of queue `queue`: `over` hears of it a little later.
    pub fn through(&self, n: u64, queue: usize) -> bool {
        self.over(n) || self.out.lock().went(n).is_some_and(|s| self.gpu.is_through([Queue::Main, Queue::Beside][queue], s))
    }

    /// All pieces up to this one are done.
    pub fn finished(&self) -> u64 {
        self.finished.load(Acquire)
    }

    /// The card is done with these.
    pub fn ended(&self, pieces: &[u64]) {
        for &n in pieces {
            self.over[(n % PIECES) as usize].store(n, Release);
        }
        // (Two threads may be here, for the two queues: each goes on where the other got to.)
        loop {
            let n = self.finished.load(Acquire);
            if self.over[((n + 1) % PIECES) as usize].load(Acquire) != n + 1 {
                break;
            }
            let _ = self.finished.compare_exchange(n, n + 1, AcqRel, Acquire);
        }
    }

    /// Submits pieces of one queue one after another, after submission `after` of the other, with what the processor wrote since in
    /// front of them where one of them may read it and it isn't there yet; the submission's number.
    fn send(&self, mut l: Vec<Finished>, queue: Queue, after: u64) -> u64 {
        let up = |a: &AtomicU64, n: u64| a.fetch_add(n, Relaxed);
        let news = l.iter().map(|f| f.news).max().unwrap_or(0);
        // (Counted before it is looked at: what these wrote before they were submitted is there.)
        let came = self.came.load(Acquire);
        let mut looked = false;
        let mut follow = || {
            looked = news > self.followed.load(Acquire);
            looked
        };
        let (mut work, mut held) = (Vec::new(), Vec::new());
        let pictures = l.iter().any(|f| f.between.is_some());
        for f in &mut l {
            if let Some(b) = f.between.take() {
                let from = work.len();
                match self.repeat(f.tickets.first().copied().unwrap_or(0), b.frame, b.last, Some(b.first), &b.views, b.own, b.apart) {
                    Ok((w, k)) => {
                        // (As many recordings as the last had, some more, some fewer: a picture made of much less lacks something.)
                        let (n, was) = (w.len() as u64, self.recordings.swap(w.len() as u64, Relaxed));
                        if n * 4 < was * 3 {
                            self.fewer.fetch_add(1, Relaxed);
                            self.host.say(1, &format!("render: a picture in between is made of {n} recordings, the last was of {was} (the game's submissions {} to {})", b.frame.0, b.frame.1));
                        }
                        work.extend(w);
                        f.blocks.extend(k.iter().flat_map(|k| k.blocks.iter().cloned()));
                        held.extend(k);
                    }
                    Err(e) => self.once("between", 2, &format!("render: a picture in between: {e}")),
                }
                // (How long the card takes for it, by itself.)
                if self.clock.load(Relaxed) {
                    let q = [self.gpu.query(gpu::Query::Time), self.gpu.query(gpu::Query::Time)];
                    let note = |q: u32| self.gpu.commands().ok().map(|mut c| {
                        c.note_time(q);
                        c.finish()
                    });
                    if let [Some(a), Some(b)] = q {
                        work.splice(from..from, note(a));
                        work.extend(note(b));
                        f.span = Some((a, b));
                    }
                }
                f.again = true;
            }
            work.append(&mut f.work);
            if let Some(k) = f.kept.take().filter(|k| k.came > self.over_with.load(Relaxed)) {
                self.kept.lock().push(k);
            }
        }
        if let Some(s) = self.busy(queue).filter(|_| !work.is_empty()) {
            work.insert(0, s);
        }
        let mut failed = None;
        let meets = l.last().map(|f| f.meets.clone()).unwrap_or_default();
        let sent = self.space.submit_to(queue, after, work, &mut follow, meets, &mut |e| failed = Some(e));
        if looked {
            self.followed.fetch_max(came, AcqRel);
        }
        if let Some(e) = failed {
            self.once("settle", 2, &format!("render: {e}"));
        }
        drop(held);
        let mut d = Done { submission: 0, queue, pieces: Vec::new(), tickets: Vec::new(), did: Vec::new(), spans: Vec::new(), spanned: Vec::new(), between: Vec::new(), blocks: Vec::new(), times: Vec::new(), when: Vec::new(), sent: Some(std::time::Instant::now()) };
        for f in l {
            d.when.push(f.when);
            d.pieces.push(f.number);
            d.tickets.extend(f.tickets);
            d.did.push((f.did, f.states));
            d.times.push(f.times);
            if !f.again && f.span.is_some() {
                d.spanned.push(d.pieces.len() - 1);
            }
            if f.again { &mut d.between } else { &mut d.spans }.extend(f.span);
            d.blocks.extend(f.blocks);
            // (The imports and textures it named go back now: the device frees them after this submission.)
            drop((f.held, f.writes, f.held_tex));
        }
        match sent {
            Ok(n) => {
                up(&self.counts.card_submissions, 1);
                d.submission = n;
                if pictures {
                    self.space.hold(n);
                }
            }
            Err(e) => self.host.say(2, &format!("render: submitting: {e}")),
        }
        let n = d.submission;
        let _ = self.done[queue as usize].lock().send(d);
        n
    }

    /// (Tests, `AGC_SLOW=<rounds>,<rounds>`, thousands of them for the first queue and the second.) Work that keeps `queue` busy before all else a submission holds: with one queue much slower than the
    /// other whatever doesn't wait for it as it should can be seen.
    fn busy(&self, queue: Queue) -> Option<gpu::Submission> {
        static SLOW: std::sync::OnceLock<[u32; 2]> = std::sync::OnceLock::new();
        static PIPE: std::sync::OnceLock<Option<(gpu::Pipeline, gpu::Buffer)>> = std::sync::OnceLock::new();
        let slow = SLOW.get_or_init(|| {
            let v = std::env::var("AGC_SLOW").unwrap_or_default();
            let mut l = v.split([',', '+']).map(|x| x.trim().parse::<u32>().unwrap_or(0) * 1000);
            [l.next().unwrap_or(0), l.next().unwrap_or(0)]
        });
        let rounds = slow[queue as usize % 2];
        if rounds == 0 {
            return None;
        }
        let (p, b) = PIPE
            .get_or_init(|| {
                let words: Vec<u32> = include_bytes!("../shaders/busy.comp.spv").chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                Some((self.gpu.module(&words).and_then(|m| self.gpu.compute(&m, 0)).ok()?, self.gpu.buffer(256).ok()?))
            })
            .as_ref()?;
        let mut c = self.gpu.commands_on(queue).ok()?;
        c.compute(p, &[b.address as u32, (b.address >> 32) as u32, rounds], 1, 1, 1);
        c.buffers(Access::All, Access::All);
        c.barriers();
        Some(c.finish())
    }

    fn block(&self) -> Arc<Block> {
        let mut g = self.blocks.free.lock();
        loop {
            if let Some(at) = g.pop() {
                return Arc::new(Block { at, home: Some(self.blocks.clone()) });
            }
            // (64 MiB of commands' data on their way: the card is that far behind.)
            if self.blocks.back.wait_for(&mut g, std::time::Duration::from_secs(20)).timed_out() && g.is_empty() {
                // (It stopped answering: nothing it still reads matters.)
                return Arc::new(Block { at: 0, home: None });
            }
        }
    }

    /// The work that comes again of one frame, the game's submissions behind the `frame.0`th up to the `frame.1`th, in the order it went to
    /// the card: recordings for its first queue, to be submitted after all of it. `last`: it isn't wanted any more after this. What it
    /// needs is in the second list: held until these are submitted, and its blocks until they are done. `first` goes before all of it, and
    /// of `views` the one whose number a piece has (`Piece::mark`) before that piece, wherever another was in force: each behind a barrier
    /// and with one of its own at its end. `apart`: with the work of `build::Again::Apart`.
    #[allow(clippy::too_many_arguments)]
    pub fn repeat(&self, ticket: u64, frame: (u64, u64), last: bool, first: Option<gpu::Submission>, views: &[(u64, gpu::Submission)], mut own: Option<gpu::Submission>, apart: bool) -> Result<(Vec<gpu::Submission>, Vec<Kept>), String> {
        let l: Vec<Kept> = {
            let mut g = self.kept.lock();
            let l = g.iter().filter(|k| k.came > frame.0 && k.came <= frame.1 && (apart || !k.apart)).cloned().collect();
            g.retain(|k| k.came > if last { frame.1 } else { frame.0 });
            l
        };
        if last {
            self.over_with.fetch_max(frame.1, Relaxed);
        }
        let barrier = {
            let mut g = self.between.lock();
            if g.is_none() {
                let mut c = self.gpu.commands_again(Queue::Main)?;
                c.buffers(Access::All, Access::All);
                c.barriers();
                *g = Some(c.finish().alone());
            }
            g.clone().unwrap()
        };
        let mut out: Vec<gpu::Submission> = Vec::with_capacity(2 * l.len() + 2);
        out.extend(first);
        let (mut before, mut view): (Option<&Kept>, u64) = (None, 0);
        // (For who looks for a fault: how often a view's block was put, how many pieces read one that isn't among them.)
        let (mut put, mut strange) = (0, 0);
        for k in &l {
            let other = k.mark != 0 && std::mem::replace(&mut view, k.mark) != k.mark;
            strange += (k.mark != 0 && !views.iter().any(|v| v.0 == k.mark)) as usize;
            if let Some(v) = views.iter().find(|v| other && v.0 == k.mark) {
                put += 1;
                out.push(v.1.clone());
            } else if !before.is_some_and(|b| k.before == b.number && (b.closes || !k.clean)) {
                // (Where one follows right on the other they are as they were: a pass goes on, or it begins with a barrier of its own.)
                out.push(barrier.clone());
            }
            // (Work of the port's own that can't be done twice: the one made for this picture, if there is one.)
            if !k.anew {
                out.push(k.work.clone());
            } else if let Some(o) = own.take() {
                out.push(o);
            }
            before = Some(k);
        }
        out.push(barrier);
        self.host.put_together(ticket, l.len(), put, strange);
        Ok((out, l))
    }

    /// The frames up to the game's `came`th submission aren't done again: what was kept of them goes, and so does what is still to come.
    pub fn over_with(&self, came: u64) {
        self.over_with.fetch_max(came, Relaxed);
        self.kept.lock().retain(|k| k.came > came);
    }

    /// What can be done again now, in words.
    pub fn kept_said(&self) -> Vec<String> {
        self.kept.lock().iter().map(Kept::said).collect()
    }

    /// Nothing recorded so far is done again.
    pub fn forget_kept(&self) {
        self.kept.lock().clear();
    }
}

/// A dispatch of so many groups or fewer waits for others of its program (`Recorder::job`).
const JOB_GROUPS: u64 = 1024;

/// A rectangle of a target in one that is as much smaller (`images::How::real`): every point it reaches there.
fn smaller(r: gpu::Rect, k: (f32, f32)) -> gpu::Rect {
    let (x, y) = ((r.x as f32 * k.0).floor() as i32, (r.y as f32 * k.1).floor() as i32);
    let (far, low) = (((r.x as f32 + r.width as f32) * k.0).ceil() as i32, ((r.y as f32 + r.height as f32) * k.1).ceil() as i32);
    gpu::Rect { x, y, width: (far - x).max(0) as u32, height: (low - y).max(0) as u32 }
}

/// Small dispatches of one program that go to the card as one: a row for each group (`rdna::translate::Spec::many`), and how many dispatches they are.
struct Jobs {
    prog: Arc<Program>,
    program: u64,
    rows: Vec<[u32; 4]>,
    n: u32,
}

/// Counts of one recording, told to `Counts` at its end.
#[derive(Default)]
struct Tally {
    commands: u64,
    dispatches: u64,
    indirect: u64,
    draws: u64,
    drawn: u64,
    barriers: u64,
    /// Those that show the processor what the card wrote, before a label.
    told: u64,
    shown: u64,
    again: u64,
    fetched: u64,
    fetched_bytes: u64,
    copies: u64,
    jobs: u64,
    /// States of draws worked out, those known already not counted.
    states: u64,
    clears: u64,
    reports: u64,
    skipped: u64,
}

pub(crate) struct Recorder {
    shared: Arc<Shared>,
    /// The card's queue the piece under way goes to.
    side: Queue,
    gpu: &'static Gpu,
    host: Arc<dyn Host>,
    space: &'static Space,
    images: &'static Images,
    programs: Arc<Programs>,
    tally: Tally,
    /// The queues' states in this piece, and the one under way, which queue's.
    queues: Vec<Option<Box<State>>>,
    q: Box<State>,
    queue: usize,
    cleared: Arc<Vec<(u32, u32)>>,
    /// The pass under way in the recording.
    pass: Option<PassNow>,
    /// Textures the recording draws into, held until it is submitted.
    held_tex: Vec<Arc<Tex>>,
    cmd: Option<Commands>,
    /// The block commands' data goes into, how much of it is taken, whether this piece holds it; the blocks this piece uses.
    block: Option<(Arc<Block>, u64, bool)>,
    blocks: Vec<Arc<Block>>,
    /// The piece under way is recorded to be submitted more than once (`Piece::again`): the note of the card's clock before it is a recording
    /// of its own, and so are its labels behind it, which are written once.
    twice: bool,
    head: Option<gpu::Submission>,
    /// It is a second recording of one that went to the other queue: only to be done again, without labels.
    copy: bool,
    /// The number of the piece under way, and of the submission of the game's being carried out.
    recording: u64,
    turn: u64,
    /// The address block's header, the same in every command (`Space::header`) but for the round above the first address
    /// (`Piece::round`, `rdna::translate::native::LOD_PHASES`).
    header: [u32; 4],
    round: u32,
    near: Vec<Option<Near>>,
    /// The imports the recording under way holds already, some of them (by where they are: a slot each).
    has: (u64, [usize; 64]),
    near_version: u64,
    /// Programs known by their place: compute (address, RSRC2, threads), graphics (address, RSRC2, the start instance's
    /// SGPR, a pixel program's facts); pipelines.
    compute: Map<(u64, u32, [u32; 3]), Known<Arc<Program>>>,
    shaders: Map<(u64, u32, Option<u32>, Option<crate::draws::PixelFacts>), Known<Arc<Shader>>>,
    pipelines: Map<GfxKey, Arc<gpu::Pipeline>>,
    /// The same with their vertex programs made for formats; the formats behind a table of descriptors, as read in the submission under way.
    fixed: Map<(GfxKey, Formats), Arc<gpu::Pipeline>>,
    /// Those it asked for (`Programs::ask_fixed`): once is enough.
    wanted: Set<(GfxKey, Formats)>,
    /// How many places there were when it last forgot them (`Programs::place`).
    places: u32,
    /// The last commands it went through, for whoever asks what came before one (`AGC_TRAIL=1`).
    trail: Option<std::collections::VecDeque<String>>,
    formats: Map<(u64, u64), (u64, Formats)>,
    starts: Map<u64, u32>,
    /// The last draw's state.
    last: Option<Box<Ready>>,
    /// The states before it, of this piece and those before, by a number made of what they were asked by (`Asked::place`).
    known: Vec<Option<Box<Ready>>>,
    /// What they hold for: the targets there are, the place.
    states_of: (u64, u32),
    /// Passes begun so far; those whose draws read arguments.
    pass_no: u64,
    indirect_passes: Set<PassNow>,
    /// This queue's copies of counts the other one wrote: the recording they were made in and how many waits it had come to, and for each where it was and is (`Recorder::fetched`).
    fetched: ((u64, u64), Vec<(u64, u64)>),
    waits: u64,
    /// The targets of the pass under way, and sets known to be drawn into with more (`Wide`), right for this version of the images.
    wide: Option<Wide>,
    wider: Map<PassNow, Wide>,
    wider_for: u64,
    /// The states of the recording's draws, and the one set in it: (the recording, which).
    states: Vec<DrawState>,
    state_set: (u64, u32),
    /// The pipeline bound in it (its address: the maps hold it).
    piped: usize,
    /// Imports the current recording names, held until it is submitted (`space::Import`); those it writes to at the card's own address, which stay where they are as long.
    held: Vec<Arc<crate::space::Import>>,
    writes: Vec<crate::space::Writes>,
    /// The labels and the like it writes (`over_with`).
    wrote: Vec<Write>,
    /// What the current recording holds.
    did: Vec<Did>,
    span: Option<u32>,
    sync: Order,
    /// The engine's small copies since the last barrier, not in the recording yet (`Recorder::moved`): `rdna::kernels::copies`' items.
    gathered: Vec<[u32; 6]>,
    /// Small dispatches of programs that do many as one (`Program::many`), gathered the same way: each program with a row for every group.
    jobs: Vec<Jobs>,
    // --- What looks at commands one by one (no crew then) ---
    /// The first commands that do work still to say (`Host::trace`).
    pub trace: u64,
    /// Registers whose changes are said (`Host::watch`), and how many were.
    pub watch: Vec<(crate::tape::Space, u32)>,
    watch_said: u32,
    /// The frame said whole (`Host::frame`): its flip, flips so far, whether it is under way, its lines.
    pub frame_at: Option<u64>,
    flips: u64,
    inventory: bool,
    inventory_lines: Vec<String>,
    /// The card's clock noted after each piece of work, and what the piece was (`Stepper::time`; empty: a recording's
    /// begin). None: not asked for.
    pub times: Option<Vec<(u32, String)>>,
    /// This program's dispatches each by itself in it (2: the draws into five targets).
    pub detail: u64,
    pass_pipe: usize,
    /// Only draws into this target are carried out, and nothing else (`Stepper::only`; 0: all).
    pub only: u64,
    /// Passes and dispatches carry their names, for profilers (`GPU_LABELS=1`).
    named: bool,
    /// What was carried out, one after another, with every command that makes work wait (`Stepper::order`).
    pub order: Option<Vec<String>>,
    /// Every barrier names everything, arguments too (`Stepper::whole`: to compare).
    pub whole: bool,
    /// The pass under way, said with its time: its targets, its draws so far.
    pass_text: String,
    pass_draws: u32,
    /// Nothing is recorded any more after so many more dispatches of this program (`Stepper::until`).
    pub until: Option<(u64, u32)>,
}

impl Recorder {
    pub fn new(shared: Arc<Shared>) -> Recorder {
        Recorder {
            side: Queue::Main,
            gpu: shared.gpu,
            host: shared.host.clone(),
            space: shared.space,
            images: shared.images,
            programs: shared.programs.clone(),
            tally: Tally::default(),
            queues: Vec::new(),
            q: Box::default(),
            queue: 0,
            cleared: Arc::default(),
            pass: None,
            held_tex: Vec::new(),
            cmd: None,
            block: None,
            blocks: Vec::new(),
            twice: false,
            head: None,
            copy: false,
            recording: 0,
            turn: 0,
            header: shared.space.header(),
            round: 0,
            near: std::iter::repeat_with(|| None).take(NEAR).collect(),
            has: (0, [0; 64]),
            near_version: 0,
            compute: Map::default(),
            shaders: Map::default(),
            pipelines: Map::default(),
            fixed: Map::default(),
            wanted: Set::default(),
            places: 0,
            trail: std::env::var("AGC_TRAIL").is_ok_and(|v| v == "1").then(Default::default),
            formats: Map::default(),
            starts: Map::default(),
            last: None,
            known: Vec::new(),
            states_of: (0, 0),
            pass_no: 0,
            indirect_passes: Set::default(),
            fetched: Default::default(),
            waits: 0,
            wide: None,
            wider: Map::default(),
            wider_for: 0,
            states: Vec::new(),
            state_set: (0, 0),
            piped: 0,
            held: Vec::new(),
            writes: Vec::new(),
            wrote: Vec::new(),
            did: Vec::new(),
            span: None,
            sync: Order::default(),
            gathered: Vec::new(),
            jobs: Vec::new(),
            trace: 0,
            watch: Vec::new(),
            watch_said: 0,
            frame_at: None,
            flips: 0,
            inventory: false,
            inventory_lines: Vec::new(),
            times: None,
            detail: 0,
            pass_pipe: 0,
            only: 0,
            named: shared.gpu.labels(),
            order: None,
            whole: false,
            pass_text: String::new(),
            pass_draws: 0,
            until: None,
            shared,
        }
    }

    /// The frame `Host::frame` asks for is said (`at` 1: from the first command on).
    pub fn say_frame(&mut self, at: Option<u64>) {
        self.frame_at = at;
        self.inventory = at == Some(1);
    }

    /// Nothing known of the game's memory holds any more (`Stepper::restore`: another state of it).
    pub fn forget(&mut self) {
        self.last = None;
        self.forget_states();
        self.compute.clear();
        self.shaders.clear();
    }

    /// Records a piece. (What comes again of the card's second queue is recorded for the first one too: there pictures in between are
    /// made, one thing after the other.)
    pub fn run(&mut self, p: Piece) -> Finished {
        let copy = (p.again && p.queue != Queue::Main).then(|| Piece { queue: Queue::Main, parts: p.parts.clone(), tickets: Vec::new(), ..p });
        let mut f = self.record(p);
        if let Some(c) = copy {
            self.copy = true;
            f.kept = self.record(c).kept;
            self.copy = false;
        }
        f
    }

    fn record(&mut self, p: Piece) -> Finished {
        let from = std::time::Instant::now();
        let when = p.parts.last().and_then(|x| x.snap.at);
        (self.recording, self.side, self.twice) = (p.number, p.queue, p.again);
        self.measure(p.round);
        if let Some(b) = &mut self.block {
            b.2 = false;
        }
        self.sync = Order { work: !p.clean, pass: !p.clean, ..Order::default() };
        // (A new place: what this one draws with is looked up anew, so that what nobody asks for any more can go, `Programs::sweep`.)
        let places = self.programs.places();
        if self.places != places {
            self.places = places;
            self.last = None;
            self.compute.clear();
            self.shaders.clear();
            self.pipelines.clear();
            self.fixed.clear();
        }
        let steps = crate::build::STEPS.load(Relaxed);
        if steps {
            self.times.get_or_insert_default();
        }
        self.wrote.clear();
        self.cleared = self.shared.cleared.lock().clone();
        self.refresh();
        for part in p.parts {
            if self.queues.len() <= part.queue {
                self.queues.resize_with(part.queue + 1, || None);
            }
            let state = part.state.or_else(|| self.queues[part.queue].take());
            self.q = state.expect("the queue's state in this piece");
            (self.queue, self.turn) = (part.queue, part.turn);
            for &(list, from, to) in &part.runs {
                for (e, w) in part.snap.lists[list].iter().skip(from).take(to - from) {
                    if let Some(t) = &mut self.trail {
                        if t.len() >= 160 {
                            t.pop_front();
                        }
                        // (A list of registers whole: which targets it binds is what one looks for.)
                        let most = if matches!(e.op, Op::Pairs { .. } | Op::Regs { .. } | Op::Bound(_)) { 512 } else { 16 };
                        t.push_back(format!("{list}:{:#x} {:?} {:x?}", e.at, e.op, &w[..w.len().min(most)]));
                    }
                    self.command(e.op, w);
                }
                self.tally.commands += (to - from) as u64;
            }
            self.queues[part.queue] = Some(std::mem::take(&mut self.q));
        }
        let mut f = Finished { queue: p.queue, before: p.before, after: p.after, ..self.finish(p.number, p.closes, p.news, p.tickets) };
        f.when = [when, p.cut, Some(std::time::Instant::now())];
        if steps {
            f.times = self.times.take().unwrap_or_default();
        }
        if let Some(k) = &mut f.kept {
            (k.before, k.came, k.mark, k.clean, k.apart) = (p.before, p.came, p.mark, p.clean, p.apart);
        }
        // (Nothing here keeps memory others let go: whoever records next may be another. The states of draws stay for the next frame's, `refresh`.)
        if let Some(l) = self.last.take() {
            self.keep_state(l);
        }
        self.queues.fill_with(|| None);
        let (mut t, c) = (std::mem::take(&mut self.tally), &self.shared.counts);
        if self.copy {
            t = Tally::default();
        }
        for (a, n) in [
            (&c.commands, t.commands),
            (&c.dispatches, t.dispatches),
            (&c.indirect, t.indirect),
            (&c.draws, t.draws),
            (&c.drawn, t.drawn),
            (&c.barriers, t.barriers),
            (&c.shown, t.shown),
            (&c.told, t.told),
            (&c.again, t.again),
            (&c.fetched, t.fetched),
            (&c.fetched_bytes, t.fetched_bytes),
            (&c.copies, t.copies),
            (&c.jobs, t.jobs),
            (&c.states, t.states),
            (&c.clears, t.clears),
            (&c.reports, t.reports),
            (&c.skipped, t.skipped),
            (&c.recorded, from.elapsed().as_nanos() as u64),
        ] {
            if n > 0 {
                a.fetch_add(n, Relaxed);
            }
        }
        f
    }

    /// Another eighth of the lanes measures from here on.
    fn measure(&mut self, round: u32) {
        self.round = round;
        // (And whose turn it is to be told of: `rdna::translate::native::HEAT_AT`.)
        let heat = if crate::space::heat() { self.space.heat_turn() << 24 } else { 0 };
        self.header[1] = self.header[1] & 0xFFFF | round << 16 | heat;
    }

    /// Ends the recording: its labels, once everything is done; `closes`: behind a barrier whatever it holds.
    fn finish(&mut self, number: u64, closes: bool, news: u64, tickets: Vec<u64>) -> Finished {
        self.end_pass();
        self.gathered();
        let (mut work, mut kept) = (Vec::new(), None);
        if std::mem::take(&mut self.twice) {
            work.extend(self.head.take());
            let (c, whole) = self.cmd.take().map_or((None, false), |c| self.over_with(c));
            work.extend(c.clone());
            if let Some(c) = c.filter(|_| whole) {
                kept = Some(Kept { number, closes, held: self.held.clone(), held_tex: self.held_tex.clone(), blocks: self.blocks.clone(), did: if self.order.is_some() || self.shared.names_on { self.did.clone() } else { Vec::new() }, ..Kept::of(c) });
            }
            if self.copy {
                (self.sync.late, self.sync.early, self.sync.left, self.sync.work) = Default::default();
            }
        }
        if !self.sync.late.is_empty() || !self.sync.early.is_empty() || !self.sync.left.is_empty() {
            let l: Vec<Write> = self.sync.early.drain(..).chain(self.sync.late.drain(..)).collect();
            self.barrier(l.iter().any(|w| w.asked));
            self.bring();
            for w in l {
                self.put(w);
            }
            let c = self.cmd();
            c.buffers(Access::CopyTo, Access::Work);
            c.barriers();
        } else if closes && self.sync.work {
            self.barrier(false);
        }
        let mut span = None;
        if self.span.is_some() {
            let end = self.gpu.query(gpu::Query::Time);
            if let Some(e) = end {
                self.cmd().note_time(e);
            }
            let begin = self.span.take().unwrap();
            match end {
                Some(e) => span = Some((begin, e)),
                None => self.gpu.forget(gpu::Query::Time, begin),
            }
        }
        // (The next ones as large at once.)
        let room = Vec::with_capacity(self.did.len());
        if let Some(c) = self.cmd.take() {
            let (c, whole) = self.over_with(c);
            work.extend(c);
            // (Its clock was never noted.)
            if let Some((a, b)) = span.take_if(|_| !whole) {
                [a, b].into_iter().for_each(|q| self.gpu.forget(gpu::Query::Time, q));
            }
        }
        Finished {
            number,
            queue: Queue::Main,
            before: 0,
            after: 0,
            work,
            news,
            held: std::mem::take(&mut self.held),
            writes: std::mem::take(&mut self.writes),
            held_tex: std::mem::take(&mut self.held_tex),
            tickets,
            did: std::mem::replace(&mut self.did, room),
            states: std::mem::take(&mut self.states),
            span,
            blocks: std::mem::take(&mut self.blocks),
            kept,
            ..Default::default()
        }
    }

    /// `bytes` for a command's SGPR data (16-byte aligned): where in the blocks' buffer.
    fn data(&mut self, bytes: u64) -> u64 {
        let bytes = bytes.next_multiple_of(16);
        if self.block.as_ref().is_none_or(|b| b.1 + bytes > BLOCK) {
            self.block = None;
            self.block = Some((self.shared.block(), 0, false));
        }
        let (b, used, held) = self.block.as_mut().unwrap();
        if !std::mem::replace(held, true) {
            self.blocks.push(b.clone());
        }
        *used += bytes;
        b.at + *used - bytes
    }

    /// A trace line (`Host::trace`), while any are left.
    fn traced(&mut self, text: impl FnOnce() -> String) {
        if self.trace > 0 {
            self.trace -= 1;
            self.host.say(0, &format!("render: trace: {}", text()));
        }
    }

    fn once(&self, kind: &str, level: u8, text: &str) {
        self.shared.once(kind, level, text);
    }

    /// How often this was said, with this time.
    fn times_said(&self, kind: &str) -> u64 {
        let mut g = self.shared.said.lock();
        let n = g.entry(kind.to_string()).or_insert(0);
        *n += 1;
        *n
    }

    /// Counts what was left out, or passed over, by why.
    fn count(&self, why: &'static str) -> u64 {
        let mut g = self.shared.left.lock();
        let n = g.entry(why).or_insert(0);
        *n += 1;
        *n
    }

    /// One command. (Those that choose where to go on were followed by the builder.)
    #[inline]
    fn command(&mut self, op: Op, w: &[u32]) {
        if !self.watch.is_empty() && self.watch_said < 64 {
            return self.watched(op, w);
        }
        self.carry(op, w);
    }

    /// The same, with the changes of the registers watched said.
    fn watched(&mut self, op: Op, w: &[u32]) {
        let before: Vec<u32> = self.watch.iter().map(|&(s, r)| self.q.regs.get(s, r)).collect();
        self.carry(op, w);
        for (k, &(s, r)) in self.watch.clone().iter().enumerate() {
            let now = self.q.regs.get(s, r);
            if now != before[k] && self.watch_said < 64 {
                self.watch_said += 1;
                self.host.say(0, &format!("render: watch: queue {:#x}: {s:?} register {r:#x} {:#x} -> {now:#x} by {op:?} ({} words)", self.q.id, before[k], w.len()));
            }
        }
    }

    fn carry(&mut self, op: Op, w: &[u32]) {
        match op {
            Op::Dispatch { groups, leaves, .. } => {
                self.dispatch(Some(groups), None);
                if leaves != 0 && self.space.left().is_some() {
                    self.sync.left.push(((leaves & 0xF_FFFF) as u64 * 16, (leaves >> 20) as u64 * 16));
                }
            }
            Op::DispatchIndirect { own, offset, addr, .. } => {
                let a = if own { addr } else { self.q.bases[2].wrapping_add(offset as u64) };
                self.dispatch(None, Some(a));
            }
            Op::Draw { kind, count, offset, .. } => {
                self.tally.draws += 1;
                self.draw(Args::Direct { kind, count, offset, w });
            }
            Op::DrawIndirect { kind, .. } => {
                // (A command of several draws counts as that many.)
                self.tally.draws += if matches!(kind, 0x2C | 0x38) { w.get(4).copied().unwrap_or(1) as u64 } else { 1 };
                self.draw(Args::Indirect { kind, w });
            }
            Op::Effect { op, .. } => self.effect(op, w),
            Op::Call { .. } => {}
            _ => {
                // (What could go wrong there the builder said, who went through it first.)
                if !matches!(self.q.set(op, w, &self.cleared), Ok(false)) {
                    return;
                }
                if let Op::Private { op, .. } = op {
                    self.private(op, w);
                }
            }
        }
    }

    fn effect(&mut self, op: u32, p: &[u32]) {
        let w = |k: usize| p.get(k).copied().unwrap_or(0);
        let a64 = |lo: u32, hi: u32| lo as u64 | (hi as u64) << 32;
        if let Some(l) = &mut self.order {
            let q = self.q.id;
            l.push(match op {
                0x49 => format!("{q:x} release event {:#x} select {} at {:#x} value {:#x}", w(0) & 0x3F, w(1) >> 29 & 7, a64(w(2) & !3, w(3)), w(4)),
                0x37 => format!("{q:x} write at {:#x} value {:#x}", a64(w(1), w(2)), w(3)),
                0x3C | 0x93 => format!("{q:x} wait at {:#x} function {} reference {:#x}", a64(w(1) & !3, w(2)), w(0) & 7, w(3)),
                0x46 => format!("{q:x} event {:#x}", w(0) & 0x3F),
                0x58 => format!("{q:x} acquire {p:x?}"),
                0x50 => format!("{q:x} dma"),
                _ => format!("{q:x} op {op:#x}"),
            });
        }
        if op == 0x49 && label_kinds_wanted() {
            let a64 = |lo: u32, hi: u32| lo as u64 | (hi as u64) << 32;
            let w = |k: usize| p.get(k).copied().unwrap_or(0);
            let mut g = LABEL_KINDS.lock();
            let e = g.entry((self.q.id != 0, w(0), w(1) >> 29 & 7)).or_default();
            (e.0, e.1) = (e.0 + 1, a64(w(2) & !3, w(3)));
        }
        match Effect::of(op, p) {
            // (A release: once the work before is done, a value.)
            Effect::Label(a, v) => self.write(a, &v, true, true),
            Effect::Clock(a) => {
                // (The GPU's clock, 100 MHz on the console: the time the work is recorded, until the card's own timestamps are
                // copied there.)
                self.once("timestamp", 0, "render: a RELEASE_MEM of a timestamp: the recording's time written");
                let t = clock_100mhz();
                self.write(a, &[t as u32, (t >> 32) as u32], true, false);
            }
            Effect::Write(a, v) => self.write(a, &v, false, false),
            Effect::Wait { addr, .. } => self.waited(addr),
            Effect::Copy { src, dst, bytes, fill } => self.copy(src, dst, bytes, fill),
            // (Cache actions, partial flushes.)
            Effect::Flush => self.want(),
            Effect::Nothing => {}
            Effect::Not(what, flush) => {
                self.left_out(op, what);
                if flush {
                    self.want();
                }
            }
        }
    }

    fn left_out(&mut self, op: u32, what: &str) {
        self.tally.skipped += 1;
        self.once(&format!("left-{op:x}-{what}"), 1, &format!("render: {what} (opcode {op:#x}) left out"));
    }

    fn private(&mut self, op: u32, w: &[u32]) {
        match op {
            crate::tape::FLIP => {
                self.flips += 1;
                if let Some(n) = self.frame_at {
                    if self.flips == n && self.inventory {
                        self.inventory = false;
                        let l = std::mem::take(&mut self.inventory_lines);
                        self.host.say(0, &format!("render: frame {n} whole, {} commands:\n    {}", l.len(), l.join("\n    ")));
                    } else if self.flips + 1 == n {
                        self.inventory = true;
                    }
                }
                self.traced(|| format!("flip {w:x?}"));
                // (After everything recorded before it.)
                self.want();
            }
            // The new half's upload of a copy's source: src lo, hi, dst lo, hi, bytes.
            13 if w.len() >= 5 => self.copy(w[0] as u64 | (w[1] as u64) << 32, w[2] as u64 | (w[3] as u64) << 32, w[4] as u64, None),
            // The engine's clears of its targets (the renderer's own commands in place of the library's passes).
            crate::tape::CLEAR_COLOR if w.len() >= 12 => self.clear(w, false),
            crate::tape::CLEAR_DEPTH if w.len() >= 11 => self.clear(w, true),
            // Draws of the port's own, LOD statistics.
            9 => self.tally.draws += 1,
            // The LOD statistics (sceAgcDcbGetLodStats): the buffer's address, its bytes, flags (bit 19 starting again).
            10 if w.len() >= 4 => self.lod_report(w[0] as u64 | (w[1] as u64) << 32, w[2] as u64, w[3] & (1 << 19) != 0),
            _ => {}
        }
    }

    /// None of the states kept is known any more.
    fn forget_states(&mut self) {
        self.known.fill_with(|| None);
    }

    /// Kept for the next draw that asks for the same.
    fn keep_state(&mut self, l: Box<Ready>) {
        let at = l.asked.place();
        if self.known.is_empty() {
            self.known.resize_with(STATES, || None);
        }
        self.known[at] = Some(l);
    }

    /// Whether a state of another submission's is this one's as well: the same programs still lie where they did (the first words of each looked at once a submission). A pipeline made for how its buffers
    /// are read may be there now that wasn't then.
    fn still(&mut self, l: &mut Ready) -> bool {
        let (vs, told) = self.shader(&l.g.vs, None, l.start);
        if !Arc::ptr_eq(&vs, &l.vs.0) || told != l.vs.1 {
            return false;
        }
        if let Some(p) = &l.ps {
            let (ps, told) = self.shader(&l.g.ps, Some(&l.g.pixel), None);
            if !Arc::ptr_eq(&ps, &p.0) || told != p.1 {
                return false;
            }
        }
        if !l.made && let Ok((p, made)) = self.pipe(&l.key, &l.vs.0, l.ps.as_ref().map(|p| &p.0), &l.formats) {
            (l.pipe, l.made) = (p, made);
        }
        l.asked.turn = self.turn;
        true
    }

    /// What was looked up of the game's memory and targets goes once they changed: nothing here keeps what others let go.
    pub fn refresh(&mut self) {
        let v = self.space.version();
        if v != self.near_version {
            self.near_version = v;
            self.near.fill_with(|| None);
        }
        // (And the programs a place before drew with, `Programs::sweep`.)
        let now = (self.images.version(), self.programs.places());
        if self.states_of != now {
            self.states_of = now;
            self.last = None;
            self.forget_states();
        }
    }

    fn near_at(a: u64) -> usize {
        (a >> 16 ^ a >> 27) as usize % NEAR
    }

    /// Where game address `a` lies, held by the recording from here on.
    fn near(&mut self, a: u64) -> Option<Spot> {
        self.space.uses(a, 12);
        let k = Self::near_at(a);
        let version = self.space.version();
        let old = self.near[k].as_ref().is_some_and(|x| x.version == version && a.wrapping_sub(x.place.guest) < x.place.size);
        if !old {
            self.near[k] = Some(Near { version, recording: 0, place: self.space.find(a)? });
        }
        let x = self.near[k].as_mut().unwrap();
        if x.recording != self.recording {
            x.recording = self.recording;
            if self.has.0 != self.recording {
                self.has = (self.recording, [0; 64]);
            }
            // (Many windows lie in one import.)
            let it = Arc::as_ptr(&x.place.import) as usize;
            let slot = &mut self.has.1[it >> 6 & 63];
            if *slot != it {
                *slot = it;
                self.held.push(x.place.import.clone());
            }
        }
        Some(Spot { import: Arc::as_ptr(&x.place.import), at: x.place.offset + (a - x.place.guest), left: x.place.guest + x.place.size - a })
    }

    /// The same for something that writes there at the card's own address.
    fn near_to_write(&mut self, a: u64) -> Option<Spot> {
        loop {
            let v = self.space.version();
            let s = self.near(a)?;
            let i = self.near[Self::near_at(a)].as_ref()?.place.import.clone();
            if self.writes_to(&i, v) {
                return Some(s);
            }
        }
    }

    /// What this recording writes to at the card's own address stays where it is until it is on its way (`space::Writes`). False: it has moved since the table's `version`, and is to be looked up again.
    fn writes_to(&mut self, i: &Arc<crate::space::Import>, version: u64) -> bool {
        if i.host != 0 || self.writes.iter().any(|w| w.of(i)) {
            return true;
        }
        let w = crate::space::Writes::new(i);
        let same = self.space.version() == version;
        if same {
            self.writes.push(w);
        }
        same
    }

    /// Notes the card's clock once everything recorded so far is done, as the end of what `what` says.
    fn timed(&mut self, what: impl FnOnce() -> String) {
        if self.times.is_none() || self.twice {
            return;
        }
        let Some(q) = self.gpu.query(gpu::Query::Time) else { return };
        self.cmd().note_time(q);
        self.times.as_mut().unwrap().push((q, what()));
    }

    fn cmd(&mut self) -> &mut Commands {
        if self.cmd.is_none() {
            match if self.twice { self.gpu.commands_again(self.side) } else { self.gpu.commands_on(self.side) } {
                Ok(c) => self.cmd = Some(c),
                Err(e) => panic!("render: no recording: {e}"),
            }
            if self.span.is_none() && !self.copy && self.shared.clock.load(Relaxed) {
                // (Once all before it is done: what it overlaps counts once.)
                self.span = self.gpu.query(gpu::Query::Time);
                if let Some(q) = self.span {
                    if self.twice {
                        // (A query takes one time.)
                        self.head = self.gpu.commands_on(self.side).ok().map(|mut c| {
                            c.note_time(q);
                            c.finish()
                        });
                    } else if let Some(c) = self.cmd.as_mut() {
                        c.note_time(q);
                    }
                }
            }
            self.timed(String::new);
        }
        self.cmd.as_mut().unwrap()
    }

    /// What was recorded so far has to be done before anything more.
    fn want(&mut self) {
        if self.sync.work {
            self.end_pass();
            self.sync.wanted = true;
        }
    }

    /// In front of work: the barrier asked for since the last work, and behind it the writes that waited for one.
    /// `arguments`: the work reads its arguments from memory.
    fn before_work(&mut self, arguments: bool) {
        self.settle(arguments);
        (self.sync.work, self.sync.other) = (true, true);
    }

    /// In front of a copy of `bytes` to `to` (from `from`; 0: a fill): the same, but copies that have nothing to do with each other
    /// don't wait for one another, whatever the game asks (behind each of its own it has a label and a wait).
    fn before_copy(&mut self, to: u64, from: u64, bytes: u64) {
        let s = &self.sync;
        let over = |a: u64, m: &[u64]| m[0] < a + bytes && a < m[1];
        let apart = !s.other && s.early.is_empty() && s.moved.len() < 512 && !s.moved.iter().any(|m| over(to, &m[..2]) || over(to, &m[2..]) || from != 0 && over(from, &m[..2]));
        if !(s.work && s.wanted && apart) {
            self.settle(false);
        }
        self.sync.work = true;
        self.sync.moved.push([to, to + bytes, from, if from == 0 { 0 } else { from + bytes }]);
    }

    fn settle(&mut self, arguments: bool) {
        let early = !self.sync.early.is_empty();
        let mut late = Vec::new();
        let stops = self.sync.work && (self.sync.wanted || early);
        // (Of a piece that is done again the labels wait for its end: they are written once.)
        if stops && !self.twice {
            late = std::mem::take(&mut self.sync.late);
        }
        let asked = late.iter().any(|w: &Write| w.asked);
        if stops {
            self.barrier(asked);
        }
        // (Any label may be the one that says to the processor that it is there: until 2026-12-22 those its command
        // processor writes went out first, and the game read masks that had not come over yet.)
        if early || !late.is_empty() {
            self.bring();
        }
        for w in late {
            self.put(w);
        }
        self.sync.wanted = false;
        if early {
            if self.twice {
                self.once("early-again", 1, "render: the command processor's own write inside work that is done again: written again too");
            }
            for w in std::mem::take(&mut self.sync.early) {
                self.put(w);
            }
            let c = self.cmd();
            c.buffers(Access::CopyTo, Access::Work);
            c.barriers();
            self.sync.told = None;
        }
        if arguments && self.sync.told != Some(self.sync.barriers) {
            let c = self.cmd();
            c.buffers(Access::Work, Access::Arguments);
            c.barriers();
            self.tally.shown += 1;
            self.sync.told = Some(self.sync.barriers);
        }
    }

    /// Everything before is done before everything after. `asked`: and the processor sees all of it before anything written behind this. (Vulkan shows the processor nothing unless a barrier names it.
    /// Until 2026-12-26 none did: on the card's second queue a label was there before all of what it stood for in 3 of 100 tries, by up to 0.9 ms, `gpu`'s examples/label.rs, and the game's collision read
    /// half an answer: a crash now and then where a level loaded beside other programs. It costs an RTX 4090 some 6 us in place of 1. A frame has some 50 labels with a value, which have it, and 160
    /// notes of the card's clock, which don't. Nothing in the game's packets tells which of its labels the processor waits for: it flushes the card's caches by packets of their own.)
    fn barrier(&mut self, asked: bool) {
        self.gathered();
        self.tally.barriers += 1;
        let all = if self.whole { Access::All } else { Access::Work };
        let c = self.cmd();
        c.buffers(all, all);
        if asked {
            c.buffers(all, Access::Host);
        }
        c.barriers();
        self.tally.told += asked as u64;
        (self.sync.work, self.sync.other, self.sync.pass) = (false, false, false);
        self.sync.moved.clear();
        self.sync.barriers += 1;
    }

    /// What programs left for the processor goes into its memory (after a barrier), before the labels that say it is there.
    fn bring(&mut self) {
        let mut l = std::mem::take(&mut self.sync.left);
        let Some((here, there)) = self.space.left().filter(|_| !l.is_empty()) else { return };
        // (One mask follows another: few stretches.)
        l.sort_unstable();
        let mut parts: Vec<(u64, u64, u64)> = Vec::new();
        for (a, n) in l {
            match parts.last_mut() {
                Some(p) if a <= p.0 + p.2 => p.2 = p.2.max(a + n - p.0),
                _ => parts.push((a, a, n)),
            }
        }
        let c = self.cmd();
        c.copy_buffer_parts(there.buffer(), here.buffer(), &parts);
        c.buffers(Access::CopyTo, Access::CopyTo);
        c.buffers(Access::CopyTo, Access::Host);
        c.barriers();
        self.tally.told += 1;
    }

    fn put(&mut self, w: Write) {
        self.cmd().write_buffer(w.import.buffer(), w.at, &w.vals);
        self.held.push(w.import.clone());
        if let Some((here, at)) = &w.behind {
            self.cmd().write_buffer(here.buffer(), *at, &w.vals);
            self.held.push(here.clone());
        }
        self.wrote.push(w);
    }

    /// The recording is over: what goes to the card, and whether that is all of it. Where the driver had no memory for it, its work is left out of the frame, and another one in its place writes the
    /// labels it had: the game waits for those.
    fn over_with(&mut self, c: Commands) -> (Option<gpu::Submission>, bool) {
        let (s, wrote) = (c.finish(), std::mem::take(&mut self.wrote));
        if !s.broken() {
            return (Some(s), true);
        }
        self.once("no-memory", 2, &format!("render: the driver had no memory for a part of a frame, which lacks its work; {} labels are written without it", wrote.len()));
        let labels = |c: &mut Commands| {
            c.buffers(Access::All, Access::CopyTo);
            c.buffers(Access::All, Access::Host);
            c.barriers();
            for w in &wrote {
                c.write_buffer(w.import.buffer(), w.at, &w.vals);
                if let Some((here, at)) = &w.behind {
                    c.write_buffer(here.buffer(), *at, &w.vals);
                }
                // (One may follow another at the same place.)
                c.buffers(Access::CopyTo, Access::CopyTo);
                c.barriers();
            }
            c.buffers(Access::CopyTo, Access::All);
            c.barriers();
        };
        let s = self.gpu.surely(self.side, &labels).inspect_err(|e| self.host.say(2, &format!("render: {} labels can't be written: {e}", wrote.len())));
        (s.ok(), false)
    }

    /// Ends the pass under way, if one is.
    fn end_pass(&mut self) {
        if self.pass.take().is_some() {
            if let Some(c) = self.cmd.as_mut() {
                c.end();
                c.mark(true, mark(self.recording, self.did.len().saturating_sub(1)));
                if self.named {
                    c.label_end();
                }
            }
            // (What it drew is seen by what comes after once the game asks for it; only the next pass's targets, which
            // on the console need nothing, get a barrier of their own.)
            self.sync.pass = true;
            if self.times.is_some() {
                let (t, n) = (std::mem::take(&mut self.pass_text), std::mem::take(&mut self.pass_draws));
                self.timed(|| format!("pass into {t}|{n}"));
            }
        }
    }

    /// Writes dwords at game address `addr`: a `label`, once everything recorded before is done; else as the command
    /// processor's own writes, for the work after it to see.
    /// `asked`: the processor is to see what that work left as soon as it sees the value.
    fn write(&mut self, addr: u64, vals: &[u32], label: bool, asked: bool) {
        let p = loop {
            let v = self.space.version();
            match label_place(self.space, addr, vals.len()) {
                Ok(p) if self.writes_to(&p.import, v) => break p,
                Ok(_) => {}
                Err(why) => return self.once("label-out", 1, &format!("render: a label write of {} dwords at {addr:#x}, {why}, left out", vals.len())),
            }
        };
        let at = p.offset + (addr - p.guest);
        self.traced(|| format!("label write at {addr:#x}: {vals:x?}"));
        let s = &mut self.sync;
        let label = label || vals.len() <= 2 && self.shared.waited.read().contains(&addr);
        s.write(Write { addr, import: p.import.clone(), at, vals: Words::of(vals), behind: self.space.behind(addr), asked }, label);
        if s.work {
            s.open.insert(addr, s.barriers);
        } else {
            s.open.remove(&addr);
        }
    }

    /// A wait on the label at `addr` that is met: by the time its value was written the work before it was done. If no
    /// barrier came since, one has to. (Those written in a piece before this one lie behind a barrier of its: `finish`.)
    fn waited(&mut self, addr: u64) {
        let s = &mut self.sync;
        // (A label this recording wrote itself says nothing new of the other queue.)
        self.waits += !s.open.contains_key(&addr) as u64;
        if let Some(k) = s.early.iter().position(|w| w.addr == addr) {
            let w = s.early.remove(k);
            s.late.push(w);
        }
        if s.open.get(&addr).is_some_and(|&n| n == s.barriers) {
            self.want();
        }
    }

    /// Copies `bytes` from game address `src` to `dst` (fills with `fill` when given) after
    /// everything recorded before.
    fn copy(&mut self, src: u64, dst: u64, bytes: u64, fill: Option<u32>) {
        self.traced(|| match fill {
            Some(v) => format!("fill of {bytes:#x} bytes at {dst:#x} with {v:#x}"),
            None => format!("copy of {bytes:#x} bytes from {src:#x} to {dst:#x}"),
        });
        self.want();
        self.before_work(false);
        self.space.uses(dst, bytes);
        if fill.is_none() {
            self.space.uses(src, bytes);
        }
        let mut done = 0u64;
        while done < bytes {
            let v = self.space.version();
            let Some(d) = self.space.find(dst + done) else { break };
            if !self.writes_to(&d.import, v) {
                continue;
            }
            let mut len = (d.guest + d.size - (dst + done)).min(bytes - done);
            let doff = d.offset + (dst + done - d.guest);
            match fill {
                Some(v) => self.cmd().fill_buffer(d.import.buffer(), doff, len, v),
                None => {
                    let Some(s) = self.space.find(src + done) else { break };
                    len = len.min(s.guest + s.size - (src + done));
                    let soff = s.offset + (src + done - s.guest);
                    self.cmd().copy_buffer(s.import.buffer(), soff, d.import.buffer(), doff, len);
                    self.held.push(s.import.clone());
                }
            }
            self.held.push(d.import.clone());
            done += len;
        }
        if done < bytes {
            self.once("copy-out", 1, &format!("render: a copy of {bytes:#x} bytes from {src:#x} to {dst:#x}: {done:#x} of them inside imported mappings"));
        }
        self.tally.copies += 1;
        self.want();
    }

    /// What the programs before measured of the textures that count (`rdna::translate::Spec::lod_stats`,
    /// kept past the zero page), written into the game's buffer at `to` as the console's counters
    /// report it, and started again where `again`: the engine's texture streaming reads it.
    fn lod_report(&mut self, to: u64, bytes: u64, again: bool) {
        const BYTES: u64 = 0x40 + 8 * 256;
        if to == 0 {
            return;
        }
        let place = self.space.find(to).filter(|p| to % 4 == 0 && bytes >= BYTES && to + BYTES <= p.guest + p.size);
        let Some(place) = place else {
            return self.left_out(0x100A, "LOD statistics into memory the card doesn't see");
        };
        self.space.uses(to, BYTES);
        let shared = self.shared.clone();
        let made = shared.lod_report.get_or_init(|| {
            let made = self.gpu.module(&rdna::kernels::lod_report()).and_then(|m| self.gpu.compute(&m, 0));
            if let Err(e) = &made {
                self.once("lod-report", 2, &format!("render: the LOD statistics' program refused: {e}"));
            }
            made.ok()
        });
        let Some(p) = made else { return self.left_out(0x100A, "the LOD statistics") };
        self.want();
        self.before_work(false);
        let from = self.space.zero().address + rdna::translate::native::NATIVE_LOD_STATS_AT as u64;
        // (The processor reads it: in its own memory, where the card has a copy.)
        let dst = match self.space.behind(to) {
            Some((here, at)) => {
                let a = here.buffer().address + at;
                self.held.push(here);
                a
            }
            None => place.device(to),
        };
        // (Into the processor's own memory, which never moves.)
        self.writes.push(crate::space::Writes::new(&place.import));
        self.held.push(place.import.clone());
        self.cmd().barriers();
        let next = next_round(self.round);
        let Some(c) = self.cmd.as_mut() else { return };
        c.pipeline(p);
        c.words(0, &[from as u32, (from >> 32) as u32, dst as u32, (dst >> 32) as u32, again as u32 | next << 8]);
        c.dispatch(rdna::kernels::LOD_REPORT_GROUPS, 1, 1);
        if again {
            self.measure(next);
        }
        self.sync.wanted = true;
        self.tally.reports += 1;
    }

    /// A target cleared (`tape::CLEAR_COLOR`, `tape::CLEAR_DEPTH`: `w` as they say).
    fn clear(&mut self, w: &[u32], depth: bool) {
        if self.over() || self.only != 0 {
            return;
        }
        let base = w[0] as u64 | (w[1] as u64) << 32;
        let kind = if depth { Kind::Depth } else { Kind::Color };
        let Some(tex) = self.images.target_at(base, w[2], w[3], kind) else {
            self.once(&format!("clear-{base:x}"), 1, &format!("render: a clear of a {} target at {base:#x} ({}x{}) with no image left out", if depth { "depth" } else { "colour" }, w[2], w[3]));
            return self.leave("clear of a target with no image");
        };
        let (s0, s1) = (w[4].min(tex.layers.max(1) - 1), w[5].min(tex.layers.max(1) - 1));
        let (m0, m1) = (w[6].min(tex.levels - 1), w[7].min(tex.levels - 1));
        // (A colour goes in as the target's registers would write it: its channels in their order, as sRGB where the
        // image itself holds plain numbers.)
        let mut color = [0f32; 4];
        if !depth {
            color = [8, 9, 10, 11].map(|k| f32::from_bits(w[k]));
            let (f, own) = (w.get(12).and_then(|&i| crate::images::target_format(i)), tex.image.desc.format);
            if f.is_some_and(|f| f.is_srgb()) && !own.is_srgb() {
                for x in &mut color[..3] {
                    *x = if *x <= 0.003_130_8 { *x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
                }
            }
            if f.is_some_and(|f| f.family().0 == 90) && own.family().0 == 27 {
                color.swap(0, 2);
            }
        }
        self.end_pass();
        self.want();
        self.before_work(false);
        let c = self.cmd();
        for m in m0..=m1.max(m0) {
            let layers = s1.max(s0) - s0 + 1;
            if depth {
                let (z, s) = (f32::from_bits(w[9]), w[10] as u8);
                for (s0, layers) in tex.to_clear(s0, layers, z == 0.0) {
                    c.clear_depth(&tex.image, m, s0, layers, (w[8] & 1 != 0).then_some(z), (w[8] & 2 != 0 && tex.stencil.is_some()).then_some(s));
                }
            } else {
                c.clear_image(&tex.image, m, s0, layers, color, tex.whole());
            }
        }
        self.sync.wanted = true;
        self.held_tex.push(tex);
        self.tally.clears += 1;
        if self.inventory {
            self.inventory_lines.push(format!("clear of the {} target at {base:#x} ({}x{}), slices {s0}-{s1}, levels {m0}-{m1}: {:x?}", if depth { "depth" } else { "colour" }, w[2], w[3], &w[8..]));
        }
        self.did.push(if depth { Did::ClearDepth { width: w[2], height: w[3] } } else { Did::ClearColor { width: w[2], height: w[3] } });
    }

    /// A dispatch of the queue under way: `groups` of the program its registers name, or its arguments at game
    /// address `indirect`.
    fn dispatch(&mut self, groups: Option<[u32; 3]>, indirect: Option<u64>) {
        let r = self.q.regs.compute();
        if self.over() || self.only != 0 || r.address != 0 && self.shared.skip.load(Relaxed) == r.address {
            return;
        }
        if let Some(u) = self.until.as_mut().filter(|u| u.0 == r.address) {
            u.1 -= 1;
        }
        let Some((prog, told)) = self.compute(&r) else {
            self.tally.skipped += 1;
            return;
        };
        let Some(pipe) = prog.pipeline.as_ref() else {
            let e = prog.error.clone().unwrap_or_default();
            self.once(&format!("prog-{:x}", r.address), 1, &format!("render: the compute program at {:#x} left out: {e}", r.address));
            self.tally.skipped += 1;
            return;
        };
        if self.programs.dumping() {
            self.say_dispatch_writes(&r, &prog, groups);
        }
        if prog.copies && groups.is_some_and(|g| self.moved(&r, g)) {
            self.tally.copies += 1;
            return;
        }
        let user = r.user_sgprs() as usize;
        if self.inventory {
            let t = self.tsharps(&prog.res, &r.user[..user], r.address);
            self.inventory_lines.push(format!("dispatch of {:#x} ({groups:?} groups, indirect {indirect:x?}): {t}", r.address));
        }
        // The command's SGPR data: user data, the program's address, the address block's header.
        let small = prog.many.then_some(groups).flatten().map(|g| g.map(|x| x as u64).iter().product::<u64>()).filter(|&n| n <= JOB_GROUPS);
        if small == Some(0) {
            self.tally.dispatches += 1;
            self.did.push(Did::Dispatch { program: r.address, groups: groups.unwrap_or_default() });
            return;
        }
        let mut last = Vec::new();
        if prog.notes {
            // (None: where it would note them there is nothing.)
            last.extend(self.host.notes().unwrap_or_default());
        }
        if prog.mended {
            last.extend(crate::known::frame_words());
        }
        let address = self.sgpr_block(prog.sgpr_dwords, &r.user[..user], prog.code_at, prog.header_at, told, &last);
        let arguments = indirect.and_then(|a| self.near(a));
        self.end_pass();
        self.before_work(arguments.is_some());
        let q = self.q.id;
        if let (Some(_), Some(g)) = (small, groups) {
            self.job(&prog, r.address, address, g);
            if let Some(l) = &mut self.order {
                l.push(format!("{q:x} dispatch {:#x} {g:?}", r.address));
            }
            return;
        }
        // (`Spec::many`: one command's data by itself.)
        let address = address | prog.many as u64;
        let times = prog.times;
        self.traced(|| format!("queue {q:#x}: dispatch of the program at {:#x} ({:?} groups, indirect {indirect:x?}, {} user SGPRs {:x?}, threads {:?}; translated in {} us, made in {} us), its SGPR data at {address:#x}", r.address, groups, r.user_sgprs(), &r.user[..user], r.threads, times.0, times.1));
        self.cmd();
        let c = self.cmd.as_mut().unwrap();
        c.barriers();
        if self.named {
            c.label(&format!("dispatch {:x}", r.address));
        }
        // (The program lives in the programs' cache as long as the builder.)
        let here = mark(self.recording, self.did.len());
        c.mark(false, here);
        c.pipeline(pipe);
        c.words(0, &[address as u32, (address >> 32) as u32]);
        match (groups, indirect) {
            (Some(g), _) => {
                if g.iter().all(|&x| x > 0) {
                    c.dispatch(g[0], g[1], g[2]);
                }
                self.tally.dispatches += 1;
                self.did.push(Did::Dispatch { program: r.address, groups: g });
            }
            (None, Some(a)) => match arguments {
                Some(x) => {
                    c.dispatch_indirect(x.buffer(), x.at);
                    self.tally.dispatches += 1;
                    self.tally.indirect += 1;
                    self.did.push(Did::Indirect { program: r.address });
                }
                None => {
                    self.tally.skipped += 1;
                    self.once("indirect-out", 1, &format!("render: an indirect dispatch's arguments at {a:#x}, which no imported mapping shows"));
                }
            },
            _ => {}
        }
        if let Some(c) = self.cmd.as_mut() {
            c.mark(true, here);
            if self.named {
                c.label_end();
            }
        }
        let detail = self.detail == r.address;
        self.timed(|| format!("dispatch of {:#x}{}|1", r.address, if detail { format!(" {groups:?} by {:x?}", &r.user[..user]) } else { String::new() }));
        if let Some(l) = &mut self.order {
            l.push(format!("{q:x} dispatch {:#x} {}", r.address, groups.map_or("indirect".into(), |g| format!("{g:?}"))));
        }
    }

    /// A small dispatch waits for others of its program, up to the next barrier (`Program::many`).
    fn job(&mut self, prog: &Arc<Program>, program: u64, data: u64, g: [u32; 3]) {
        self.tally.dispatches += 1;
        self.did.push(Did::Dispatch { program, groups: g });
        let k = match self.jobs.iter().position(|j| Arc::ptr_eq(&j.prog, prog)) {
            Some(k) => k,
            None => {
                self.jobs.push(Jobs { prog: prog.clone(), program, rows: Vec::new(), n: 0 });
                self.jobs.len() - 1
            }
        };
        let j = &mut self.jobs[k];
        j.n += 1;
        for z in 0..g[2] {
            for y in 0..g[1] {
                j.rows.extend((0..g[0]).map(|x| [data as u32, (data >> 32) as u32, x | y << 16, z]));
            }
        }
    }

    /// The gathered dispatches go into the recording, those of a program as one: no barrier stood between any of them.
    fn jobs(&mut self) {
        /// As many as one block of `data` holds, and as any device takes in a row (65,535).
        const MOST: usize = (BLOCK / 16) as usize - 1;
        if self.jobs.iter().all(|j| j.rows.is_empty()) {
            return;
        }
        self.end_pass();
        let mut l = std::mem::take(&mut self.jobs);
        for j in l.iter_mut().filter(|j| !j.rows.is_empty()) {
            let Some(pipe) = j.prog.pipeline.as_ref() else { continue };
            for rows in j.rows.chunks(MOST) {
                let at = self.data(16 * rows.len() as u64);
                // SAFETY: the blocks' buffer, mapped; this stretch of it is this recorder's (`data`), and as long.
                unsafe { std::ptr::copy_nonoverlapping(rows.as_ptr() as *const u8, self.shared.data.ptr().add(at as usize), 16 * rows.len()) };
                let a = self.shared.data.address + at;
                let here = mark(self.recording, self.did.len().saturating_sub(1));
                let named = self.named;
                let c = self.cmd();
                c.barriers();
                if named {
                    c.label(&format!("{} dispatches of {:x}", j.n, j.program));
                }
                c.mark(false, here);
                c.pipeline(pipe);
                c.words(0, &[a as u32, (a >> 32) as u32]);
                c.dispatch(rows.len() as u32, 1, 1);
                c.mark(true, here);
                if named {
                    c.label_end();
                }
            }
            self.tally.jobs += 1;
            self.timed(|| format!("dispatch of {:#x}|{}", j.program, j.n));
            j.rows.clear();
            j.n = 0;
        }
        // (Their lists stay for the next ones. A frame has some twenty such programs.)
        if l.len() > 64 {
            l.clear();
        }
        self.jobs = l;
    }

    /// The gathered copies go into the recording, all in one dispatch: nothing between them and here waited for them, and they
    /// don't wait for each other.
    fn gathered(&mut self) {
        self.jobs();
        /// As many as one block of `data` holds.
        const MOST: usize = (BLOCK / 24) as usize - 1;
        if self.gathered.is_empty() {
            return;
        }
        self.end_pass();
        let l = std::mem::take(&mut self.gathered);
        let shared = self.shared.clone();
        let Some(Some(pipe)) = shared.copier.get() else { return };
        for l in l.chunks(MOST) {
            let at = self.data(24 * l.len() as u64);
            // SAFETY: the blocks' buffer, mapped; this stretch of it is this recorder's (`data`), and as long.
            unsafe { std::ptr::copy_nonoverlapping(l.as_ptr() as *const u8, shared.data.ptr().add(at as usize), 24 * l.len()) };
            let a = shared.data.address + at;
            let c = self.cmd();
            c.barriers();
            c.pipeline(pipe);
            c.words(0, &[a as u32, (a >> 32) as u32]);
            c.dispatch(l.len() as u32, 1, 1);
        }
        let mut l = l;
        self.timed(|| format!("copies|{}", l.len()));
        l.clear();
        self.gathered = l;
    }

    /// The engine's copy (`Program::copies`: small data the processor made for buffers of the card's, some 600 a frame): gathered
    /// with others up to the next barrier, or one of the card's own where it is large. False: not one that can be made so.
    fn moved(&mut self, r: &crate::regs::ComputeRegs, groups: [u32; 3]) -> bool {
        let u = &r.user;
        let at = |k: usize| u[k] as u64 | ((u[k + 1] & 0xFFFF) as u64) << 32;
        // (Buffers of dwords one after another, their numbers in the third. Formats 20 to 22: 32 bits, one component.)
        let plain = |k: usize| (u[k + 1] >> 16) & 0x3FFF == 4 && u[k + 3] >> 23 & 1 == 0 && matches!(u[k + 3] >> 12 & 0x7F, 20..=22);
        let mut n = [0u32; 2];
        if r.user_sgprs() < 12 || groups[1] != 1 || groups[2] != 1 || !plain(0) || !plain(4) || !self.host.read(at(8), &mut n) {
            return false;
        }
        let (from, to, [n, of]) = (at(0), at(4), n);
        let n = n.min(groups[0].saturating_mul(r.threads[0])).min(u[6]);
        let bytes = 4 * n as u64;
        if n == 0 {
            return true;
        }
        // (One value over and over, or all of them as they are.)
        let same = of == 1 && u[2] >= 1;
        let reads = if same { 4 } else { bytes };
        if !same && (of < n || u[2] < n) || from < to + bytes && to < from + reads {
            return false;
        }
        let made = self.shared.copier.get_or_init(|| {
            let made = self.gpu.module(&rdna::kernels::copies()).and_then(|m| self.gpu.compute(&m, 0));
            if let Err(e) = &made {
                self.once("copier", 2, &format!("render: the copies' program refused: {e}"));
            }
            made.ok()
        });
        if made.is_none() {
            return false;
        }
        let Some(d) = self.near_to_write(to).filter(|d| d.left >= bytes && to % 4 == 0) else { return false };
        let Some(s) = self.near(from).filter(|s| s.left >= reads && from % 4 == 0) else { return false };
        const LARGE: u64 = 256 << 10;
        self.space.uses(to, bytes);
        self.space.uses(from, reads);
        self.before_copy(to, from, bytes);
        if bytes >= LARGE && !same {
            self.end_pass();
            self.cmd().copy_buffer(s.buffer(), s.at, d.buffer(), d.at, bytes);
            self.timed(|| "copies|1".into());
        } else {
            let (a, b) = (s.buffer().address + s.at, d.buffer().address + d.at);
            let most = rdna::kernels::COPY_DWORDS;
            for k in (0..n).step_by(most as usize) {
                let (a, b) = (a + if same { 0 } else { 4 * k as u64 }, b + 4 * k as u64);
                self.gathered.push([a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32, (n - k).min(most), same as u32]);
            }
        }
        if self.inventory {
            self.inventory_lines.push(format!("copy of {bytes} bytes from {from:#x} to {to:#x}"));
        }
        self.did.push(Did::Copy { to, bytes });
        if let Some(l) = &mut self.order {
            l.push(format!("{:x} copy {bytes:#x} to {to:#x}", self.q.id));
        }
        true
    }

    /// A draw left out, counted by why.
    fn leave(&mut self, why: &'static str) {
        self.count(why);
        self.tally.skipped += 1;
        if self.inventory {
            self.inventory_lines.push(format!("a draw left out: {why}"));
        }
    }

    /// The device address of a command's SGPR data in its block: `user` (its first dwords), the
    /// program's address at `code_at` as it is told (`Known::told`), the address block's header at `header_at`.
    fn sgpr_block(&mut self, dwords: u32, user: &[u32], code_at: u32, header_at: u32, told: u64, last: &[u32]) -> u64 {
        let dwords = dwords.max(rdna::translate::SGPR_DATA_USER) as usize;
        let at = self.data(dwords as u64 * 4);
        let (mut few, mut many) = ([0u32; 64], Vec::new());
        let data = if dwords <= few.len() {
            &mut few[..dwords]
        } else {
            many.resize(dwords, 0);
            &mut many[..]
        };
        let n = user.len().min(32);
        data[..n].copy_from_slice(&user[..n]);
        let (ca, ha) = (code_at as usize, header_at as usize);
        if ca + 2 <= dwords {
            data[ca] = told as u32;
            data[ca + 1] = (told >> 32) as u32;
        }
        if ha + 4 <= dwords {
            data[ha..ha + 4].copy_from_slice(&self.header);
        }
        if last.len() <= dwords {
            data[dwords - last.len()..].copy_from_slice(last);
        }
        // SAFETY: inside a block that is this recorder's alone, a stretch of it nobody uses yet (`data`).
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.shared.data.ptr().add(at as usize) as *mut u32, dwords) };
        self.shared.data.address + at
    }

    /// The address a program at `a` is told it lies at (`Space::shadow`).
    fn told(&mut self, a: u64) -> u64 {
        let host = self.host.clone();
        match self.space.shadow(a, &|a, out| host.read(a, out)) {
            Ok(x) => x,
            Err(e) => {
                self.once("shadow", 2, &format!("render: the program at {a:#x} reads nothing beside its code: {e}"));
                a
            }
        }
    }

    /// The compute program `r` names: known by its place, its first words looked at once a submission.
    fn compute(&mut self, r: &crate::regs::ComputeRegs) -> Option<(Arc<Program>, u64)> {
        let key = (r.address, r.rsrc2, r.threads);
        if let Some(k) = self.compute.get_mut(&key) {
            if k.turn == self.turn || k.still(&*self.host, r.address) {
                k.turn = self.turn;
                return Some((k.it.clone(), k.told));
            }
        }
        if self.space.find(r.address).is_none() {
            // (A program of the executable's own: read where it lies; what it reads beside its code from a copy, `told`.)
            self.once("prog-exe", 0, &format!("render: a dispatch of a program at {:#x}, outside the imported memory: its code read where it lies", r.address));
        }
        let host = self.host.clone();
        let readable = readable(self.space, &host, r.address);
        if readable == 0 {
            self.once("prog-out", 1, &format!("render: a dispatch of a program at {:#x}, which can't be read", r.address));
            return None;
        }
        let it = self.programs.compute(r.address, r.threads, r.rsrc2, readable, &|a, out| host.read(a, out));
        let told = self.told(r.address);
        self.compute.insert(key, Known::new(&*host, r.address, self.turn, it.clone(), told));
        Some((it, told))
    }

    /// A graphics stage's program, as `compute` knows them.
    fn shader(&mut self, st: &crate::draws::Stage, pixel: Option<&crate::draws::PixelFacts>, start: Option<u32>) -> (Arc<Shader>, u64) {
        let key = (st.address, st.rsrc2, start, pixel.copied());
        if let Some(k) = self.shaders.get_mut(&key) {
            if k.turn == self.turn || k.still(&*self.host, st.address) {
                k.turn = self.turn;
                return (k.it.clone(), k.told);
            }
        }
        let host = self.host.clone();
        let it = self.programs.shader(st, pixel, start, readable(self.space, &host, st.address), &|a, out| host.read(a, out));
        let told = self.told(st.address);
        self.shaders.insert(key, Known::new(&*host, st.address, self.turn, it.clone(), told));
        (it, told)
    }

    /// An indirect draw's arguments (`Args::Indirect`) as the card reads them: where they lie in the
    /// imports, how many and how far apart, where their count lies; None (left out, said why) where
    /// the card can't read them. The arguments' layouts are Vulkan's own: {indices, instances, first
    /// index, vertex offset, first instance}, {vertices, instances, first vertex, first instance}.
    fn indirect(&mut self, kind: u32, w: &[u32]) -> Option<Indirect> {
        let p = |k: usize| w.get(k).copied().unwrap_or(0);
        let (several, indexed) = (matches!(kind, 0x2C | 0x38), matches!(kind, 0x25 | 0x38));
        let (vertex, instance, number) = if several { (p(1) & 0xFFFF, p(2) & 0xFFFF, p(3) >> 31 != 0) } else { (p(1) & 0xFFFF, p(1) >> 16, false) };
        if vertex != 0 || number {
            // (The port's commands name neither, `agc_cmd`; the engine's own never came.)
            self.once("indirect-regs", 1, &format!("render: an indirect draw that names a register for its base vertex or its number ({w:x?}) left out"));
            self.leave("indirect draw that names registers");
            return None;
        }
        let record = if indexed { 20u32 } else { 16 };
        let stride = if several && p(7) != 0 { p(7) } else { record };
        let most = if several { p(4) } else { 1 };
        if most == 0 {
            return None;
        }
        if stride < record || stride % 4 != 0 || most > 1 << 16 {
            self.leave("indirect draw of a layout not drawn here");
            return None;
        }
        let args = self.q.bases[1].wrapping_add(p(0) as u64);
        let bytes = (most as u64 - 1) * stride as u64 + record as u64;
        self.space.uses(args, bytes);
        let Some(at) = self.near(args).filter(|x| bytes <= x.left && args % 4 == 0) else {
            self.once("indirect-args", 1, &format!("render: an indirect draw's arguments at {args:#x} ({most} of {stride} bytes), which no imported mapping shows whole"));
            self.leave("indirect draw whose arguments no imported mapping shows");
            return None;
        };
        let count = if several && p(3) & (1 << 30) != 0 {
            let a = p(5) as u64 | (p(6) as u64) << 32;
            match self.near(a).filter(|x| x.left >= 4 && a % 4 == 0) {
                Some(x) => Some(x),
                None => {
                    self.leave("indirect draw whose count no imported mapping shows");
                    return None;
                }
            }
        } else {
            None
        };
        let own = if count.is_none() { self.fetched(args, bytes) } else { None };
        Some(Indirect { args, at, indexed, most, stride, count, instance: (instance >= crate::draws::sh::NGG_USER_DATA_0).then(|| instance - crate::draws::sh::NGG_USER_DATA_0), own })
    }

    /// Where the counts of a draw at `args` lie in a copy this queue made for itself, where the card's other queue writes them (`Host::counts`): behind the wait for that queue, by the same queue that draws.
    /// The one thing the front end of the card reads by itself, ahead of the programs: on an RX 6750 XT the draws of the effects' cards took those of an earlier frame, while the list they count was this
    /// frame's (docs/native/AGC.md 57). None: read where they lie.
    fn fetched(&mut self, args: u64, bytes: u64) -> Option<u64> {
        if self.gpu.caps.across || self.side != Queue::Main {
            return None;
        }
        let (base, size) = self.host.counts(args).filter(|x| args + bytes <= x.0 + x.1 && x.1 <= FETCHED / 16)?;
        let now = (self.recording, self.waits);
        if self.fetched.0 != now {
            self.fetched = (now, Vec::new());
        }
        if let Some(x) = self.fetched.1.iter().find(|x| x.0 == base) {
            return Some(x.1 + (args - base));
        }
        let from = self.near(base).filter(|x| size <= x.left && base % 4 == 0)?;
        let shared = self.shared.clone();
        let (room, next) = shared.fetched.get_or_init(|| shared.gpu.buffer(FETCHED).map_err(|e| shared.host.say(1, &format!("render: no memory for copies of the draws' counts: {e}"))).ok().map(|b| (b, AtomicU64::new(0)))).as_ref()?;
        let step = size.next_multiple_of(256);
        let at = loop {
            let at = next.fetch_add(step, Relaxed) % FETCHED;
            if at + step <= FETCHED {
                break at;
            }
        };
        self.end_pass();
        let c = self.cmd();
        c.buffers(Access::Work, Access::CopyFrom);
        c.buffers(Access::Arguments, Access::CopyTo);
        c.barriers();
        c.copy_buffer(from.buffer(), from.at, room, at, size);
        c.buffers(Access::CopyTo, Access::Arguments);
        c.barriers();
        self.tally.fetched += 1;
        self.tally.fetched_bytes += step;
        self.fetched.1.push((base, at));
        Some(at + (args - base))
    }

    /// Whether `until` was reached: what comes after isn't recorded.
    fn over(&self) -> bool {
        self.until.is_some_and(|u| u.1 == 0) || crate::build::NULL.load(Relaxed)
    }

    /// A draw of the queue under way.
    fn draw(&mut self, what: Args) {
        if self.over() {
            return;
        }
        if self.side != Queue::Main {
            self.once("beside", 2, "render: a draw in one of the game's compute queues");
            return self.leave("draw in a compute queue");
        }
        // What it draws: the arguments in the command, or where the card reads them.
        let indirect = match what {
            Args::Direct { count: 0, .. } => return self.draws_nothing(),
            Args::Direct { .. } => None,
            Args::Indirect { kind, w } => match self.indirect(kind, w) {
                Some(x) => Some(x),
                None => return self.draws_nothing(),
            },
        };
        let (kind, count, offset, w) = match (&what, &indirect) {
            (&Args::Direct { kind, count, offset, w }, _) => (kind, count, offset, w),
            (&Args::Indirect { kind, .. }, x) => (kind as u8, x.as_ref().map_or(0, |x| x.most), 0, &[][..]),
        };
        let indexed = indirect.as_ref().map_or(kind != 0x2D, |x| x.indexed);
        // Its state: the last draw's where no register it is made of changed since.
        let r = &self.q.regs;
        let (vs, ps) = crate::draws::Stage::both(r);
        let asked = Asked {
            queue: self.queue,
            context: r.content,
            uconfig: [crate::draws::uc::VGT_PRIMITIVE_TYPE, crate::draws::uc::VGT_INDEX_TYPE].map(|k| r.uconfig[k as usize]),
            programs: [(vs.address, vs.rsrc2), (ps.address, ps.rsrc2)],
            instance: indirect.as_ref().map(|x| x.instance),
            indexed,
            turn: self.turn,
        };
        let images = self.images.version();
        let mut ready = match self.last.take() {
            Some(l) if l.asked == asked && l.images == images && !self.said_draws() => l,
            other => {
                // (Or one before it: some passes go back and forth between a few, and the next frame asks for nearly all of them again.)
                if let Some(l) = other {
                    self.keep_state(l);
                }
                let known = self.known.get_mut(asked.place()).and_then(|k| k.take_if(|l| l.asked.like(&asked) && l.images == images)).filter(|_| !self.said_draws());
                match known.and_then(|mut l| (l.asked.turn == asked.turn || self.still(&mut l)).then_some(l)) {
                    Some(l) => l,
                    None => {
                        self.tally.states += 1;
                        match self.ready(asked, kind, count) {
                            Some(l) => Box::new(l),
                            None => return,
                        }
                    }
                }
            }
        };
        // (The same state, but another mesh, whose buffers may be read in another way.)
        if !ready.vs.0.typed.is_empty() {
            let f = self.formats(&ready.vs.0, &vs.user);
            if f != ready.formats {
                ready.formats = f;
                if let Ok((p, made)) = self.pipe(&ready.key, &ready.vs.0, ready.ps.as_ref().map(|p| &p.0), &f) {
                    (ready.pipe, ready.made) = (p, made);
                }
            }
        }
        if self.only == 0 || ready.targets().any(|t| t.0.t.base == self.only) && ready.colors.iter().flatten().count() > 3 {
            self.issue(&mut ready, (&vs, &ps), indirect, (kind, count, offset, w));
        }
        self.last = Some(ready);
    }

    /// The formats of the buffers a draw's vertex program reads (`Shader::typed`), by its user SGPRs.
    fn formats(&mut self, vs: &Shader, user: &[u32; 32]) -> Formats {
        if self.programs.fixes.load(Relaxed) == 0 {
            return Formats::default();
        }
        /// Beside a number of the host's (`Host::steady`): it isn't a submission's.
        const STEADY: u64 = 1 << 63;
        let (host, id, turn, seen) = (&self.host, vs.id, self.turn, &mut self.formats);
        if seen.len() > 1 << 16 {
            seen.clear();
        }
        let steady = host.changes() | STEADY;
        vs.typed.read(user, &|a, out| host.read(a, out), &mut |table, f| match f {
            Some(f) => {
                // (A mesh's table stays as it is for as long as the mesh is there. Asked for before it was read: what changed in between is another number.)
                let as_of = if host.steady(table).is_some() { steady } else { turn };
                seen.insert((id, table), (as_of, *f));
                None
            }
            None => seen.get(&(id, table)).filter(|x| x.0 == turn || x.0 == steady).map(|x| x.1),
        })
    }

    /// The pipeline of `key` for a draw with such buffers: with the vertex program made for them where that is there, the general one's otherwise.
    /// Whether nothing better is to come.
    fn pipe(&mut self, key: &GfxKey, vs: &Arc<Shader>, ps: Option<&Arc<Shader>>, formats: &Formats) -> Result<(Arc<gpu::Pipeline>, bool), String> {
        if formats.any() {
            if let Some(p) = self.fixed.get(&(*key, *formats)) {
                return Ok((p.clone(), true));
            }
            if let Some(p) = self.programs.fixed(key, vs, ps, formats) {
                self.fixed.insert((*key, *formats), p.clone());
                return Ok((p, true));
            }
        }
        let p = match self.pipelines.get(key) {
            Some(p) => p.clone(),
            None => {
                let p = self.programs.pipeline(key, vs, ps.map(|p| &**p))?;
                self.pipelines.insert(*key, p.clone());
                p
            }
        };
        if formats.any() && self.wanted.insert((*key, *formats)) {
            self.programs.ask_fixed(key, vs, ps, formats);
        }
        Ok((p, !formats.any()))
    }

    /// Whether draws are looked at one by one (`Host::dump`, `Host::frame`).
    fn said_draws(&self) -> bool {
        self.inventory || self.programs.dumping()
    }

    /// A draw of nothing may still clear depth: its state is all it says.
    fn draws_nothing(&mut self) {
        if let Ok(g) = Gfx::of(&self.q.regs) {
            if !g.compression_only && (!g.rect || self.shared.rect_on && self.gpu.caps.geometry) {
                self.clears(&g);
            }
        }
    }

    /// A depth or stencil clear made by a draw: the target cleared, nothing drawn. False: it isn't one.
    fn clears(&mut self, g: &Gfx) -> bool {
        if g.clear_depth.is_none() && g.clear_stencil.is_none() {
            return false;
        }
        if self.only != 0 {
            return true;
        }
        let Some(d) = g.depth else {
            self.leave("clear without a depth target");
            return true;
        };
        let Some(tex) = self.images.target_at(d.base, d.width, d.height, Kind::Depth) else {
            self.leave("clear of a depth target with no image");
            return true;
        };
        self.end_pass();
        self.want();
        self.before_work(false);
        for (s, n) in tex.to_clear(d.slice, 1, g.clear_depth == Some(0.0)) {
            self.cmd().clear_depth(&tex.image, d.mip, s, n, g.clear_depth, g.clear_stencil.filter(|_| d.stencil));
        }
        self.sync.wanted = true;
        self.held_tex.push(tex);
        self.did.push(Did::ClearDepth { width: d.width, height: d.height });
        if self.inventory {
            let c = |r: u32| self.q.regs.get(crate::tape::Space::Context, r);
            use crate::draws::cx;
            self.inventory_lines.push(format!("clear by a draw of the depth target at {:#x} ({}x{}), slice {}, level {}: depth {:?}, stencil {:?} (programs {:#x} and {:#x}; DB_RENDER_CONTROL {:#x}, DB_DEPTH_CONTROL {:#x}, DB_Z_INFO {:#x})", d.base, d.width, d.height, d.slice, d.mip, g.clear_depth, g.clear_stencil, g.vs.address, g.ps.address, c(cx::DB_RENDER_CONTROL), c(cx::DB_DEPTH_CONTROL), c(cx::DB_Z_INFO)));
        }
        true
    }

    /// The state the registers of the queue under way ask for: its targets, its programs, the pipeline. None: nothing is drawn (said why).
    fn ready(&mut self, asked: Asked, kind: u8, count: u32) -> Option<Ready> {
        let images = self.images.version();
        let left = |me: &mut Self, why: &'static str| -> Option<Ready> {
            me.leave(why);
            None
        };
        let Ok(mut g) = Gfx::of(&self.q.regs) else { return left(self, "draw of a state not drawn here") };
        if g.compression_only {
            // (Nothing to do: no target here is compressed. What it drew into is read after the barrier its pass's end makes.)
            self.count("(the library's passes over compression data, nothing to do)");
            return None;
        }
        if g.rect && !self.shared.rect_on {
            return left(self, "rect-list draw (off)");
        }
        let skip = self.shared.skip.load(Relaxed);
        if skip != 0 && (skip == g.ps.address || skip == g.vs.address) {
            self.tally.skipped += 1;
            return None;
        }
        if g.rect && !self.gpu.caps.geometry {
            return left(self, "rect-list draw (the device has no geometry stage)");
        }
        if self.clears(&g) {
            return None;
        }
        // The targets: the engine's textures drawn into.
        let mut colors: [Option<(Arc<Tex>, Arc<gpu::View>, u32, u32)>; 8] = Default::default();
        let mut drawn_as = [0u8; 8];
        for m in 0..8 {
            let Some(t) = g.colors[m] else { continue };
            match self.images.target_at(t.base, t.width, t.height, Kind::Color) {
                Some(tex) => match tex.target_view(t.mip, t.slice, t.format) {
                    Ok((v, f)) => {
                        drawn_as[m] = f.0;
                        colors[m] = Some((tex, v, t.mip, t.slice));
                    }
                    Err(e) => {
                        self.once(&format!("target-{:x}", t.base), 1, &format!("render: draw target {m} at {:#x} ({}x{}, slice {}, level {}): no view to draw into: {e}", t.base, t.width, t.height, t.slice, t.mip));
                        self.leave("colour target view refused");
                    }
                },
                None => {
                    let n = self.count("colour target with no image (drawn without it)");
                    if n <= 12 {
                        let near = self.images.at(t.base).map(|x| format!("an image there of {}x{} ({:?})", x.t.width, x.t.height, x.kind)).unwrap_or_else(|| "no image there".into());
                        self.host.say(1, &format!("render: draw target {m} at {:#x} ({}x{}, slice {}, level {}) has no image to draw into: {near}", t.base, t.width, t.height, t.slice, t.mip));
                    }
                }
            }
        }
        let depth = match g.depth {
            Some(d) => match self.images.target_at(d.base, d.width, d.height, Kind::Depth) {
                Some(tex) => tex.target_view(d.mip, d.slice, None).ok().map(|(v, _)| (tex, v, d.mip, d.slice)),
                None => {
                    let n = self.count("depth target with no image (drawn without it)");
                    if n <= 12 {
                        let near = self.images.at(d.base).map(|x| format!("an image there of {}x{} ({:?})", x.t.width, x.t.height, x.kind)).unwrap_or_else(|| "no image there".into());
                        self.host.say(1, &format!("render: depth target at {:#x} ({}x{}, slice {}, level {}) has no image to draw into: {near}", d.base, d.width, d.height, d.slice, d.mip));
                    }
                    None
                }
            },
            None => None,
        };
        let attachless = colors.iter().all(Option::is_none) && depth.is_none();
        if attachless && !self.shared.attachless_on {
            self.say_targetless(&g, kind, count);
            return left(self, "draw with no target (off)");
        }
        // (Into a target that is smaller here than the engine knows, `images::How::real`: what the draw asks for, as much smaller, and a program that goes by its place there is told the engine's.)
        let by = colors.iter().flatten().next().and_then(|(t, ..)| t.scale());
        let larger = by.filter(|_| g.pixel.input_addr & 0x300 != 0).map(|k| [1.0 / k.0, 1.0 / k.1].map(f32::to_bits));
        g.pixel.placed = larger.is_some();
        // The programs and the pipeline.
        // (The start instance reaches a vertex program in one of its user SGPRs; its translation takes it from Vulkan's
        // base instance, `Spec::base_instance_sgpr`: the arguments' own, or what the register holds for a direct draw.)
        let start = asked.instance.flatten().or_else(|| self.host.start_instance(g.vs.address)).filter(|&s| s < 32);
        let said = start.map_or(0, |s| s + 1);
        if self.starts.insert(g.vs.address, said) != Some(said) {
            self.shared.starts.lock().insert(g.vs.address, said);
        }
        let (vs, vs_told) = self.shader(&g.vs, None, start);
        if vs.error.is_some() {
            let e = vs.error.clone().unwrap_or_default();
            self.once(&format!("vs-{:x}", g.vs.address), 1, &format!("render: the vertex program at {:#x} left out: {e}", g.vs.address));
            return left(self, "draw of a vertex program not made");
        }
        // (The pixel program only where the console's pixel stage runs: `Gfx::pixel_runs`.)
        let ps = if g.pixel_runs { Some(self.shader(&g.ps, Some(&g.pixel), None)) } else { None };
        if let Some((p, _)) = ps.as_ref().filter(|p| p.0.error.is_some()) {
            let e = p.error.clone().unwrap_or_default();
            self.once(&format!("ps-{:x}", g.ps.address), 1, &format!("render: the pixel program at {:#x} left out: {e}", g.ps.address));
            return left(self, "draw of a pixel program not made");
        }
        // (Diagnosis, `Host::dump`: the descriptors read by a program it names, or by a draw into a target it names, with
        // the draw's targets.)
        if self.programs.dumping() {
            let into = colors.iter().flatten().find(|(t, ..)| self.programs.dumps(t.t.base)).map(|(t, ..)| t.t.base);
            if let Some(base) = into {
                if self.times_said(&format!("into-{base:x}")) <= 24 {
                    let l: Vec<String> = colors.iter().enumerate().filter_map(|(m, c)| c.as_ref().map(|(t, _, mip, sl)| format!("{m}: number {} at {:#x} {}x{} format {} level {mip} slice {sl}", t.first, t.t.base, t.t.width, t.t.height, t.t.format))).collect();
                    let text = format!("render: dump: a draw into {base:x}: programs {:#x} and {:#x}, {count} ({}), rect {}, targets {}", g.vs.address, g.ps.address, kind, g.rect, l.join("; "));
                    self.host.say(0, &text);
                }
            }
            if let Some((p, _)) = ps.as_ref().filter(|_| into.is_some() || self.programs.dumps(g.ps.address)) {
                self.say_resources("pixel", &g.ps, p);
            }
            if self.programs.dumps(g.vs.address) {
                self.say_resources("vertex", &g.vs, &vs);
            }
        }
        // (Nothing it draws would change anything: no colour, no depth or stencil written, no memory. The engine draws such
        // with its programs' outputs masked off.)
        let pixel_writes = ps.as_ref().is_some_and(|p| p.0.writes);
        let marks = g.raster.stencil && g.raster.stencil_write != 0 && [g.raster.front, g.raster.back].iter().any(|f| f.ops != [0; 3]);
        let shown = !g.undrawn && (colors.iter().any(Option::is_some) || g.raster.depth_write || marks || pixel_writes);
        if !attachless && !shown && !vs.writes {
            self.count("(draws that change nothing)");
            return None;
        }
        // (A draw with no target does something only by writing memory.)
        if attachless && !vs.writes && !pixel_writes {
            self.say_targetless(&g, kind, count);
            return left(self, "draw with no target that writes no memory");
        }
        let rect = g.rect.then(|| (vs.param_mask, crate::programs::rect_out(vs.param_mask, ps.as_ref().map_or(0, |p| p.0.in_mask))));
        // (Strips begun anew by the largest index: in the pipeline.)
        let topology = g.topology | if g.restart && asked.indexed { crate::programs::RESTART } else { 0 };
        let mut key = GfxKey { vs: vs.id, ps: ps.as_ref().map_or(0, |p| p.0.id), topology, colors: [0; 8], blend: g.blend, depth: 0, clamp: g.clamp && self.gpu.caps.dynamic_clamp, rect };
        for m in 0..8 {
            match &colors[m] {
                Some(_) => key.colors[m] = drawn_as[m],
                None => key.blend[m] = Default::default(),
            }
        }
        if let Some((tex, ..)) = &depth {
            key.depth = tex.image.desc.format.depth().0;
        }
        let read_as = if vs.typed.is_empty() { Formats::default() } else { self.formats(&vs, &g.vs.user) };
        let (pipe, made) = match self.pipe(&key, &vs, ps.as_ref().map(|p| &p.0), &read_as) {
            Ok(p) => p,
            Err(e) => {
                self.once(&format!("pipe-{:x}-{:x}", g.vs.address, g.ps.address), 1, &format!("render: the pipeline of the programs at {:#x} and {:#x} refused: {e}", g.vs.address, g.ps.address));
                return left(self, "draw whose pipeline was refused");
            }
        };
        let ident = |t: &Option<(Arc<Tex>, Arc<gpu::View>, u32, u32)>| t.as_ref().map(|(x, _, m, s)| (Arc::as_ptr(x) as usize, *m, *s));
        let (mut width, mut height) = (u32::MAX, u32::MAX);
        for (tex, _, m, _) in colors.iter().flatten().chain(depth.iter()) {
            let (w, h) = tex.size(*m);
            width = width.min(w);
            height = height.min(h);
        }
        if attachless {
            // (The area the scissors leave, as its pass's.)
            width = ((g.scissor.x.max(0) as u32).saturating_add(g.scissor.width)).clamp(1, 16384);
            height = ((g.scissor.y.max(0) as u32).saturating_add(g.scissor.height)).clamp(1, 16384);
        }
        let pass = PassNow { colors: std::array::from_fn(|m| ident(&colors[m])), depth: ident(&depth), width, height };
        // The state set while recording.
        let sc = by.map_or(g.scissor, |k| smaller(g.scissor, k));
        let (x0, y0) = (sc.x.max(0), sc.y.max(0));
        let x1 = (sc.x + sc.width as i32).min(width as i32);
        let y1 = (sc.y + sc.height as i32).min(height as i32);
        let scissor = gpu::Rect { x: x0, y: y0, width: (x1 - x0).max(0) as u32, height: (y1 - y0).max(0) as u32 };
        // (No viewport transform: the whole target. Nothing for the rasterizer: both faces culled.)
        let viewport = if g.whole { gpu::Viewport { x: 0.0, y: height as f32, width: width as f32, height: -(height as f32), min: 0.0, max: 1.0 } } else {
            by.map_or(g.viewport, |k| gpu::Viewport { x: g.viewport.x * k.0, y: g.viewport.y * k.1, width: g.viewport.width * k.0, height: g.viewport.height * k.1, ..g.viewport })
        };
        let raster = gpu::RasterState { cull_front: g.raster.cull_front || g.undrawn, cull_back: g.raster.cull_back || g.undrawn, ..g.raster };
        let mut formats = [0u8; 9];
        formats[..8].copy_from_slice(&key.colors);
        formats[8] = key.depth;
        // (Said once for each pixel program: a draw into the upper left corner of a much larger target. The engine does that with maps it makes in the picture's memory.)
        if let Some((t, _, mip, _)) = colors.iter().flatten().next()
            && (viewport.x, viewport.y.min(viewport.y + viewport.height)) == (0.0, 0.0)
            && (viewport.width.abs() as u32 * 2 < width && viewport.height.abs() as u32 * 2 < height && viewport.width.abs() >= 128.0)
        {
            let (vw, vh, f) = (viewport.width.abs(), viewport.height.abs(), key.colors[0]);
            let what = format!(
                "render: a draw into a corner: {vw}x{vh} of the {}x{} at {:#x} (format {f}, level {mip}, number {}), programs {:#x} and {:#x}, blend {:?}, rect {}, scissor {:?}",
                t.t.width, t.t.height, t.t.base, t.first, g.vs.address, g.ps.address, key.blend[0], g.rect, (scissor.x, scissor.y, scissor.width, scissor.height)
            );
            self.once(&format!("corner-{:x}-{vw}", g.ps.address), 0, &what);
            // (`AGC_TRAIL=1`: and what came before it.)
            if let Some(t) = &self.trail
                && self.times_said(&format!("trail-{:x}", g.ps.address)) <= 1
            {
                self.host.say(0, &format!("render: the commands before it:\n{}", t.iter().cloned().collect::<Vec<_>>().join("\n")));
            }
        }
        let state = DrawState { viewport, scissor, raster, clamp: g.clamp, formats, depth_size: depth.as_ref().map_or((0, 0), |(t, _, m, _)| t.size(*m)) };
        Some(Ready { asked, images, g, larger, start, colors, depth, vs: (vs, vs_told), ps, pipe, key, formats: read_as, made, pass, pass_no: 0, state, state_at: None })
    }

    /// Begins `r`'s pass, unless it is the one under way. `indirect`: the draw reads its arguments from memory.
    fn pass(&mut self, r: &mut Ready, indirect: bool) {
        let loose = self.gpu.caps.loose_targets;
        let mut w = None;
        if let Some(p) = &self.pass {
            if r.pass_no == self.pass_no || *p == r.pass || loose && p.holds(&r.pass) {
                if !indirect || self.sync.told == Some(self.sync.barriers) {
                    r.pass_no = self.pass_no;
                    return;
                }
                // (Its first such draw, and no barrier fits into a pass: begun again, and from now on with them shown.)
                if self.indirect_passes.len() > 4096 {
                    self.indirect_passes.clear();
                }
                self.indirect_passes.insert(p.clone());
                self.tally.again += 1;
                w = self.wide.take();
            } else if loose {
                // (Nothing had to be waited for in between: both sets are drawn into side by side from here on.)
                if let (Some(b), here) = (self.wide.take(), Wide::of(r)) {
                    if let Some(u) = b.with(&here) {
                        if self.wider.len() > 256 {
                            self.wider.clear();
                        }
                        self.wider.insert(b.now, u.clone());
                        self.wider.insert(here.now, u.clone());
                        w = Some(u);
                    }
                }
            }
        }
        if loose && w.is_none() {
            let v = self.images.version();
            if self.wider_for != v {
                self.wider_for = v;
                self.wider.clear();
            }
            w = self.wider.get(&r.pass).cloned();
        }
        let w = w.unwrap_or_else(|| Wide::of(r));
        self.end_pass();
        let arguments = indirect || self.indirect_passes.contains(&w.now);
        self.before_work(arguments);
        let after_pass = std::mem::take(&mut self.sync.pass);
        let named = self.named;
        let c = self.cmd();
        if after_pass {
            c.buffers(Access::Color, Access::Color);
            c.buffers(Access::Depth, Access::Depth);
        }
        let pass = gpu::Pass {
            colors: std::array::from_fn(|m| w.colors[m].as_ref().map(|(_, v, ..)| (&**v, gpu::Load::Keep))),
            depth: w.depth.as_ref().map(|(_, v, ..)| (&**v, gpu::Load::Keep, gpu::Load::Keep, false)),
            width: w.now.width,
            height: w.now.height,
            layers: 1,
        };
        if named {
            let l: Vec<String> = w.targets().map(|(t, ..)| format!("{:x}.{}", t.t.base >> 16, t.t.format)).collect();
            c.label(&format!("pass {}x{} {}", r.pass.width, r.pass.height, l.join(" ")));
        }
        c.begin(&pass);
        if let Some(o) = &mut self.order {
            let l: Vec<String> = w.targets().map(|(t, _, m, s)| format!("{:#x}.{s}.{m}", t.t.base)).collect();
            o.push(format!("{:x} == pass {}x{} into {}", self.q.id, r.pass.width, r.pass.height, l.join(" ")));
        }
        self.pass = Some(w.now.clone());
        self.pass_no += 1;
        r.pass_no = self.pass_no;
        if self.times.is_some() {
            let l: Vec<String> = w.targets().map(|(t, _, m, s)| format!("{:#x}.{s}.{m} (format {})", t.t.base, t.t.format)).collect();
            self.pass_text = format!("{}x{} {}", r.pass.width, r.pass.height, l.join(" "));
        }
        self.held_tex.extend(w.targets().map(|t| t.0.clone()));
        self.wide = Some(w);
    }

    /// Draws what `what` says (opcode, count, first, the index buffer where the command names it) in `r`'s state, with the
    /// stages' user data.
    fn issue(&mut self, r: &mut Ready, (vs, ps): (&crate::draws::Stage, &crate::draws::Stage), indirect: Option<Indirect>, (kind, count, offset, w): (u8, u32, u32, &[u32])) {
        self.pass(r, indirect.is_some());
        if r.state.scissor.width == 0 || r.state.scissor.height == 0 {
            return;
        }
        let indexed = r.asked.indexed;
        let q = &*self.q;
        let instances = q.instances.max(1);
        let (index_base, index_size) = match *w {
            [lo, hi, size] => (lo as u64 | (hi as u64) << 32, size),
            _ => (q.index_base, q.index_size),
        };
        let index_at = if indexed { self.near(index_base) } else { None };
        if indexed {
            self.space.uses(index_base, if index_size > 0 { index_size as u64 * if r.g.wide_indices { 4 } else { 2 } } else { 1 << 20 });
        }
        if indexed && index_at.is_none() {
            self.once("indices", 1, &format!("render: an indexed draw (opcode {kind:#x}) of {:#x} and {:#x} left out: no mapping the card has shows its indices at {index_base:#x} ({index_size} of them)", vs.address, ps.address));
            return self.leave("indexed draw whose indices no imported mapping shows");
        }
        let vs_at = self.sgpr_block(r.vs.0.sgpr_dwords, &vs.user[..vs.user_sgprs() as usize], r.vs.0.code_at, r.vs.0.header_at, r.vs.1, &[]);
        // (None for a program that does nothing, as many a depth pass's draws have it: zeros. Its module still says that it reads its data, and it is the driver's to see that nobody needs that.)
        let ps_at = match &r.ps {
            Some((p, _)) if p.nothing => self.space.zero().address,
            Some((p, told)) => self.sgpr_block(p.sgpr_dwords, &ps.user[..ps.user_sgprs() as usize], p.code_at, p.header_at, *told, &[]),
            None => 0,
        };
        self.cmd();
        // (Its state, once a recording for draws that share it.)
        let new = r.state_at.is_none_or(|x| x.0 != self.recording);
        if new {
            r.state_at = Some((self.recording, self.states.len() as u32));
            self.states.push(r.state.clone());
        }
        let state = r.state_at.map_or(0, |x| x.1);
        let c = self.cmd.as_mut().unwrap();
        if new || self.state_set != (self.recording, state) {
            self.state_set = (self.recording, state);
            let topo = match r.g.topology {
                0 => gpu::Topology::Points,
                1 => gpu::Topology::Lines,
                2 => gpu::Topology::LineStrip,
                4 => gpu::Topology::TriangleStrip,
                5 => gpu::Topology::TriangleFan,
                _ => gpu::Topology::Triangles,
            };
            c.pipeline(&r.pipe);
            self.piped = Arc::as_ptr(&r.pipe) as usize;
            c.viewports(&[r.state.viewport], &[r.state.scissor]);
            c.raster(&r.state.raster);
            c.topology(topo);
            c.blend_constants(r.g.blend_constants);
            if self.gpu.caps.dynamic_clamp {
                c.clamp_depth(r.g.clamp);
            }
        } else if self.piped != Arc::as_ptr(&r.pipe) as usize {
            // (Held by the maps above.)
            c.pipeline(&r.pipe);
            self.piped = Arc::as_ptr(&r.pipe) as usize;
        }
        c.mark(false, mark(self.recording, self.did.len()));
        c.words(0, &[vs_at as u32, (vs_at >> 32) as u32, ps_at as u32, (ps_at >> 32) as u32]);
        if let Some(k) = &r.larger {
            c.words(rdna::translate::LARGER_OFFSET / 4, k);
        }
        // (A direct draw's first vertex, GE_INDX_OFFSET, and its start instance.)
        let base_vertex = self.q.regs.uconfig[crate::draws::uc::GE_INDX_OFFSET as usize];
        let first_instance = r.start.map_or(0, |s| vs.user[s as usize]);
        let drawn = match (index_at, &indirect) {
            (index, Some(x)) => {
                if let Some(b) = index {
                    c.index_buffer(b.buffer(), b.at, r.g.wide_indices);
                }
                match &x.count {
                    Some(n) => c.draw_counted(x.at.buffer(), x.at.at, n.buffer(), n.at, x.indexed, x.most, x.stride),
                    None => match (x.own, self.shared.fetched.get()) {
                        (Some(at), Some(Some((room, _)))) => c.draw_indirect(room, at, x.indexed, x.most, x.stride),
                        _ => c.draw_indirect(x.at.buffer(), x.at.at, x.indexed, x.most, x.stride),
                    },
                }
                x.most
            }
            (Some(b), None) => {
                let size = if r.g.wide_indices { 4 } else { 2 };
                // (No more indices than the buffer and the mapping hold.)
                let fit = ((b.left / size) as u32).min(if index_size > 0 { index_size } else { u32::MAX });
                let first = if kind == 0x35 { offset } else { 0 };
                let n = count.min(fit.saturating_sub(first));
                c.index_buffer(b.buffer(), b.at, r.g.wide_indices);
                c.draw_indexed(n, instances, first, base_vertex as i32, first_instance);
                n
            }
            (None, None) => {
                c.draw(count, instances, base_vertex, first_instance);
                count
            }
        };
        if r.depth.is_some() {
            c.drawn(mark(self.recording, self.did.len()));
        }
        self.tally.drawn += indirect.as_ref().map_or(1, |x| x.most as u64);
        if r.g.rect {
            self.count("(rect-list draws drawn)");
        }
        if self.inventory {
            self.say_draw(r, vs, ps, &indirect, (index_base, index_size), drawn, instances);
        }
        if crate::build::LOOK.load(Relaxed) > 0 && crate::build::LOOK.fetch_sub(1, Relaxed) > 0 {
            self.look(r, vs, ps);
        }
        let colors = (0..8).filter(|&m| r.colors[m].is_some()).fold(0u8, |a, m| a | 1 << m);
        self.pass_draws += 1;
        if let Some(l) = &mut self.order {
            l.push(format!("{:x} draw {:#x} {:#x}", self.q.id, vs.address, ps.address));
        }
        if let Some(u) = self.until.as_mut().filter(|u| u.0 == vs.address) {
            u.1 -= 1;
        }
        if self.detail == 2 && colors.count_ones() > 4 {
            // (Each draw into the engine's five targets by itself.)
            let n = match &indirect {
                Some(x) => {
                    let mut a = [0u32; 5];
                    self.host.read(x.args, &mut a);
                    a[0] * a[1]
                }
                None => drawn,
            };
            let new = self.pass_pipe != Arc::as_ptr(&r.pipe) as usize;
            self.pass_pipe = Arc::as_ptr(&r.pipe) as usize;
            let bytes = r.vs.0.sgpr_dwords;
            let of = if new { r.pipe.stats() } else { String::new() };
            self.timed(|| format!("draw {:#x} {:#x} indices {n} new {new} sgprs {bytes} {of}|1", vs.address, ps.address));
        }
        self.did.push(Did::Draw { vs: vs.address, ps: ps.address, count: drawn, instances, rect: r.g.rect, width: r.pass.width, height: r.pass.height, colors, depth: r.depth.is_some(), indexed, args: indirect.as_ref().map(|x| x.args), state });
    }

    /// A draw for the frame's inventory, with its state in short and what its programs read.
    #[allow(clippy::too_many_arguments)]
    fn say_draw(&mut self, r: &Ready, vs: &crate::draws::Stage, ps: &crate::draws::Stage, indirect: &Option<Indirect>, (index_base, index_size): (u64, u32), drawn: u32, instances: u32) {
        let g = &r.g;
        let targets: Vec<String> = r.colors.iter().enumerate().filter_map(|(m, c)| c.as_ref().map(|(t, _, mip, sl)| format!("{m}: {:#x} {}x{} f{} n{} l{mip} s{sl}", t.t.base, t.t.width, t.t.height, t.t.format, t.first))).chain(r.depth.iter().map(|(t, _, mip, sl)| format!("depth: {:#x} {}x{} n{} l{mip} s{sl}", t.t.base, t.t.width, t.t.height, t.first))).collect();
        let pt = r.ps.as_ref().map(|p| self.tsharps(&p.0.res, &ps.user[..ps.user_sgprs() as usize], ps.address)).unwrap_or_default();
        let vt = self.tsharps(&r.vs.0.res, &vs.user[..vs.user_sgprs() as usize], vs.address);
        let what = match indirect {
            // (The arguments as they lie there now: this frame's culling may not have written them yet.)
            Some(x) => {
                let mut a = vec![0u32; (x.stride as usize / 4) * (x.most as usize - 1).min(3) + if x.indexed { 5 } else { 4 }];
                let ok = self.host.read(x.args, &mut a);
                format!("indirect, {} at most by the arguments at {:#x} (now {}){}", x.most, x.args, if ok { format!("{a:?}") } else { "unreadable".into() }, if x.count.is_some() { ", counted" } else { "" })
            }
            None => format!("{drawn} x{instances}"),
        };
        // (Its state in short: the faces culled, the winding of the front, depth test and write, bias, clamp.)
        let s = &g.raster;
        let how = format!(
            "cull {}{} front {}, depth {}{} {:?}, stencil {}, bias {:?}, clamp {}, type {}{}{}{}",
            if s.cull_front { "f" } else { "" },
            if s.cull_back { "b" } else { "" },
            if s.front_ccw { "ccw" } else { "cw" },
            if s.depth_test { "t" } else { "" },
            if s.depth_write { "w" } else { "" },
            s.depth_compare,
            if s.stencil { format!("{:#x} (read {:#x}, write {:#x}, front {:?} {}, back {:?} {})", s.stencil_ref, s.stencil_read, s.stencil_write, s.front.ops, s.front.compare, s.back.ops, s.back.compare) } else { "off".into() },
            s.bias,
            g.clamp,
            g.topology,
            if g.restart { "r" } else { "" },
            if g.undrawn { ", not rasterized" } else { "" },
            if g.whole { ", no viewport transform" } else { "" }
        );
        let what = if r.asked.indexed { format!("{what}, indices at {index_base:#x} ({index_size} of {} bytes)", if g.wide_indices { 4 } else { 2 }) } else { what };
        self.inventory_lines.push(format!("draw{} of {:#x} and {:#x}{}, {what}, into [{}]; {how}; view {:?}; pixel reads {pt}; vertex reads {vt}", if g.rect { " of rects" } else { "" }, vs.address, ps.address, if r.ps.is_none() { " (no pixel stage)" } else { "" }, targets.join(", "), [g.viewport.x, g.viewport.y, g.viewport.width, g.viewport.height, g.viewport.min, g.viewport.max]));
    }

    /// The image and sampler descriptors a program `Host::dump` names reads at a draw, as it would read them now (its
    /// resources' provenance evaluated on the processor), with each T#'s number and the image made at its address: at
    /// its first six draws.
    fn say_resources(&mut self, stage: &str, st: &crate::draws::Stage, sh: &crate::programs::Shader) {
        use rdna::analysis::ResKind;
        let key = format!("resources-{:x}", st.address);
        if self.times_said(&key) > 6 {
            return;
        }
        let host = self.host.clone();
        let read = |a: u64, out: &mut [u32]| host.read(a, out);
        let mut s = format!("render: dump: the {stage} program at {:#x} reads, at a draw:", st.address);
        for (k, r) in sh.res.iter().enumerate() {
            if !matches!(r.kind, ResKind::Image | ResKind::ImageTable | ResKind::Sampler) {
                continue;
            }
            let w: Vec<Option<u32>> = r.dwords.iter().map(|p| crate::programs::eval_prov(p, &st.user, st.address, &read)).collect();
            s += &format!("\n    resource {k} ({:?}{}): {:x?}", r.kind, if r.written { ", written" } else { "" }, w);
            if r.kind != ResKind::Sampler && w.len() == 8 && w.iter().all(Option::is_some) {
                let t: [u32; 8] = std::array::from_fn(|i| w[i].unwrap());
                let d = crate::images::TDesc::decode(&t);
                let num = crate::images::number(&t);
                let there = match self.images.at(d.base) {
                    Some(x) => format!("the image there: number {}, {}x{}, type {}, {} levels, {:?}", x.first, x.t.width, x.t.height, x.t.ty, x.levels, x.kind),
                    None => "no image made there".into(),
                };
                s += &format!("\n        base {:#x}, format {}, {}x{}x{}, type {}, levels {}-{}, swizzle {}; number {num}; {there}", d.base, d.format, d.width, d.height, d.depth, d.ty, d.base_level, d.last_level, d.sw_mode);
            }
        }
        self.host.say(0, &s);
    }

    /// Notes where the tables lie that a draw's programs take their descriptors from (`crate::build::LOOK`).
    fn look(&self, r: &Ready, vs: &crate::draws::Stage, ps: &crate::draws::Stage) {
        let host = self.host.clone();
        let through = std::cell::RefCell::new(std::collections::BTreeSet::new());
        let read = |a: u64, out: &mut [u32]| {
            through.borrow_mut().insert(a & !0xFF);
            host.read(a, out)
        };
        let of = |res: &[rdna::analysis::Resource], s: &crate::draws::Stage| {
            for p in res.iter().flat_map(|r| &r.dwords) {
                crate::programs::eval_prov(p, &s.user[..s.user_sgprs() as usize], s.address, &read);
            }
        };
        of(&r.vs.0.res, vs);
        if let Some(p) = &r.ps {
            of(&p.0.res, ps);
        }
        let mut g = crate::build::SEEN.lock();
        for a in through.into_inner() {
            *g.entry(a).or_insert(0) += 1;
        }
    }

    /// The image descriptors a program reads, as it would read them now, each with whether its number names the image
    /// made at its memory (the frame inventory): `ok`, `no image` (none made there: a texture made outside the makers,
    /// or memory read as one), `number n, the image there m` (a number the makers did not write), or `unresolved`.
    fn tsharps(&self, res: &[rdna::analysis::Resource], user: &[u32], code: u64) -> String {
        use rdna::analysis::ResKind;
        let host = self.host.clone();
        // (Where its tables lie: every place a descriptor or a pointer to one came from.)
        let through = std::cell::RefCell::new(std::collections::BTreeSet::new());
        let read = |a: u64, out: &mut [u32]| {
            through.borrow_mut().insert(a & !0xFF);
            host.read(a, out)
        };
        let mut out = Vec::new();
        for (k, r) in res.iter().enumerate() {
            if !matches!(r.kind, ResKind::Image | ResKind::ImageTable | ResKind::Buffer) {
                continue;
            }
            let w: Vec<Option<u32>> = r.dwords.iter().map(|p| crate::programs::eval_prov(p, user, code, &read)).collect();
            let wr = if r.written { "w" } else { "" };
            if r.kind == ResKind::Buffer {
                // (A buffer: its address, stride and records.)
                out.push(match w[..] {
                    [Some(a), Some(b), Some(n), _] => format!("b{k}{wr} {:#x} {}x{n}", a as u64 | ((b & 0xFFFF) as u64) << 32, (b >> 16) & 0x3FFF),
                    _ => format!("b{k}{wr} unresolved"),
                });
                continue;
            }
            if w.len() != 8 || !w.iter().all(Option::is_some) {
                out.push(format!("r{k}{wr} unresolved"));
                continue;
            }
            let t: [u32; 8] = std::array::from_fn(|i| w[i].unwrap());
            let d = crate::images::TDesc::decode(&t);
            let n = crate::images::number(&t);
            let all = self.images.all_at(d.base);
            let status = if n != 0 && all.iter().any(|x| x.has_number(n)) {
                "ok".to_string()
            } else if all.is_empty() {
                "no image".to_string()
            } else {
                format!("number {n}, the image there {}", all[0].first)
            };
            // (`counted`: the levels sampled of it are measured, `rdna::translate::native::lod_info`.)
            let counted = if t[5] >> 25 & 1 != 0 { " counted" } else { "" };
            out.push(format!("r{k}{wr} {:#x} f{} {}x{} t{} {status}{counted}", d.base, d.format, d.width, d.height, d.ty));
        }
        format!("{} through [{}]", out.join(", "), through.borrow().iter().map(|a| format!("{a:x}")).collect::<Vec<_>>().join(" "))
    }

    /// A dispatch that writes an image whose memory `Host::dump` names, said with every image its program reads and
    /// writes (diagnosis; 24 at most).
    fn say_dispatch_writes(&mut self, r: &crate::regs::ComputeRegs, prog: &crate::programs::Program, groups: Option<[u32; 3]>) {
        use rdna::analysis::ResKind;
        let host = self.host.clone();
        let read = |a: u64, out: &mut [u32]| host.read(a, out);
        let user = &r.user[..r.user_sgprs() as usize];
        let mut hit = None;
        let mut lines = Vec::new();
        for (k, res) in prog.res.iter().enumerate() {
            if !matches!(res.kind, ResKind::Image | ResKind::ImageTable) {
                continue;
            }
            let w: Vec<Option<u32>> = res.dwords.iter().map(|p| crate::programs::eval_prov(p, user, r.address, &read)).collect();
            if w.len() != 8 || !w.iter().all(Option::is_some) {
                lines.push(format!("resource {k} ({:?}{}): {:x?}", res.kind, if res.written { ", written" } else { "" }, w));
                continue;
            }
            let t: [u32; 8] = std::array::from_fn(|i| w[i].unwrap());
            let d = crate::images::TDesc::decode(&t);
            if res.written && self.programs.dumps(d.base) {
                hit = Some(d.base);
            }
            let there = self.images.at(d.base).map(|x| format!("the image there: number {} {}x{} {:?}", x.first, x.t.width, x.t.height, x.kind)).unwrap_or_else(|| "no image made there".into());
            lines.push(format!("resource {k}{}: base {:#x}, format {}, {}x{}, type {}, number {}; {there}", if res.written { " (written)" } else { "" }, d.base, d.format, d.width, d.height, d.ty, crate::images::number(&t)));
        }
        let Some(base) = hit else { return };
        if self.times_said(&format!("cs-into-{base:x}")) > 24 {
            return;
        }
        self.host.say(0, &format!("render: dump: a dispatch of {:#x} ({groups:?} groups) writes {base:#x}:\n    {}", r.address, lines.join("\n    ")));
    }

    /// A draw with no target that writes no memory, said with the registers that decide its targets: the first of each
    /// kind (its programs, colour mode, depth's render control), sixteen kinds at most.
    fn say_targetless(&mut self, g: &Gfx, kind: u8, count: u32) {
        use crate::draws::cx;
        use crate::tape::Space;
        let r = &self.q.regs;
        let c = |k: u32| r.get(Space::Context, k);
        let key = format!("targetless-{:x}-{:x}-{:x}-{:x}", g.vs.address, g.ps.address, c(cx::CB_COLOR_CONTROL), c(cx::DB_RENDER_CONTROL));
        {
            let mut g = self.shared.said.lock();
            if g.contains_key(&key) || g.keys().filter(|k| k.starts_with("targetless-")).count() >= 16 {
                return;
            }
            g.insert(key, 1);
        }
        let text = format!(
            "render: a draw with no target that writes no memory (opcode {kind:#x}, {count}, primitive {:#x}): programs {:#x} and {:#x}; CB_COLOR_CONTROL {:#x}, CB_TARGET_MASK {:#x}, CB_SHADER_MASK {:#x}, SPI_SHADER_COL_FORMAT {:#x}, CB_COLOR0_INFO {:#x}, CB_COLOR0_BASE {:#x}; DB_RENDER_CONTROL {:#x}, DB_Z_INFO {:#x}, DB_STENCIL_INFO {:#x}, DB_DEPTH_CONTROL {:#x}, DB_Z_READ_BASE {:#x}, DB_COUNT_CONTROL {:#x}, DB_RENDER_OVERRIDE {:#x}; PA_CL_CLIP_CNTL {:#x}, DB_SHADER_CONTROL {:#x}",
            r.get(Space::Uconfig, crate::draws::uc::VGT_PRIMITIVE_TYPE),
            g.vs.address,
            g.ps.address,
            c(cx::CB_COLOR_CONTROL),
            c(cx::CB_TARGET_MASK),
            c(cx::CB_SHADER_MASK),
            c(cx::SPI_SHADER_COL_FORMAT),
            c(cx::CB_COLOR0_INFO),
            c(cx::CB_COLOR0_BASE),
            c(cx::DB_RENDER_CONTROL),
            c(cx::DB_Z_INFO),
            c(cx::DB_STENCIL_INFO),
            c(cx::DB_DEPTH_CONTROL),
            c(cx::DB_Z_READ_BASE),
            c(0x001),
            c(0x003),
            c(cx::PA_CL_CLIP_CNTL),
            c(cx::DB_SHADER_CONTROL),
        );
        self.host.say(0, &text);
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a draw may reach of a target that is as large as a 1080p screen instead of 4K: whole, a list's window in a menu, one that begins outside, the largest there is.
    #[test]
    fn a_smaller_target_is_reached_where_the_larger_was() {
        let r = |x: i32, y: i32, width: u32, height: u32| gpu::Rect { x, y, width, height };
        assert_eq!(smaller(r(0, 0, 3840, 2160), (0.5, 0.5)), r(0, 0, 1920, 1080));
        assert_eq!(smaller(r(101, 33, 700, 501), (0.5, 0.5)), r(50, 16, 351, 251));
        assert_eq!(smaller(r(-10, 0, 100, 3), (0.5, 0.5)), r(-5, 0, 50, 2));
        assert_eq!(smaller(r(0, 0, 16384, 16384), (2.0 / 3.0, 2.0 / 3.0)).width, 10923);
    }
}
