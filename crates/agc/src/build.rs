//! The engine's submissions carried out on the card (docs/native/PLAN.md section 3, docs/native/
//! WAITS.md): each submission's commands, as the engine recorded them (`tape::Snapshot`), walked in
//! order on one thread, their work recorded into the `gpu` layer's recordings and submitted on its
//! one queue. Nothing is read back from the command buffers.
//!
//! The console runs each of its queues' lists in order and lets a list wait for a label that another
//! queue's list writes later (WAIT_REG_MEM; WAITS.md: five such waits a frame). Here a queue's walk
//! stops at a wait its label does not meet by then (by what the card has written, and what the work
//! recorded before it will write: `labels`), and the other queues go on; it resumes once a recorded
//! label write or the processor meets it. Everything goes to the card's one queue in the order
//! recorded, so a label written by an earlier recording is there for every later one.
//!
//! What it carries out so far: registers, compute dispatches (direct and indirect), direct draws
//! into the engine's targets (passes begun when the targets change, ended before other work),
//! depth and stencil clears made by draws, label writes (WRITE_DATA, RELEASE_MEM, COPY_DATA),
//! copies and fills (DMA_DATA), cache actions and partial flushes as full barriers, waits, the
//! branch, flips; rect lists through a geometry stage of the translator's; indirect draws, one or
//! several to a command, their arguments and counts read by the card where the game's culling wrote
//! them.

use crate::draws::Gfx;
use crate::images::{Images, Kind, Tex};
use crate::programs::{GfxKey, Programs};
use crate::regs::Regs;
use crate::space::Space;
use crate::tape::{Op, Snapshot};
use gpu::{Access, Commands, Gpu};
use parking_lot::Mutex;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc;

/// What the game's side gives the builder.
pub trait Host: Send + Sync {
    /// Reads the game's memory (false where it can't).
    fn read(&self, addr: u64, out: &mut [u32]) -> bool;
    /// A flip in a submission (the library's words: handle, index, mode, argument): reserved in the
    /// display's queue now, its ticket.
    fn flip(&self, words: &[u32]) -> Option<u64>;
    /// The work before a reserved flip is done: it may be shown.
    fn flip_done(&self, ticket: u64);
    /// Whether the display buffer the words name (handle, index) is shown or queued
    /// (`WaitUntilSafeForRendering` waits until it is neither).
    fn buffer_busy(&self, words: &[u32]) -> bool;
    /// The context registers' cleared values (register, value).
    fn cleared(&self) -> Vec<(u32, u32)>;
    /// Writes a message (0 a note, 1 a warning, 2 an error).
    fn say(&self, level: u8, text: &str);
    /// How many of the first commands that do work to say (diagnosis; 0: none).
    fn trace(&self) -> u64 {
        0
    }
    /// How many dwords from `addr` on can be read (a program's code may lie outside the imported
    /// memory, in the executable's).
    fn readable_dwords(&self, addr: u64) -> usize;
    /// The user SGPR (counted from the stage's first) in which the vertex program at `program` takes
    /// a draw's start instance, where it takes one: the library's shader object says so (AGC.md 2.7),
    /// the commands name no register.
    fn start_instance(&self, _program: u64) -> Option<u32> {
        None
    }
    /// A switch of the builder's, by name (`rect`: rect-list draws drawn, `attachless`: draws with
    /// no target that write memory drawn, `split`: each draw and dispatch submitted on its own, so a
    /// submission the card stops in names its one command), off unless the game's side turns it on.
    fn switch(&self, _name: &str) -> bool {
        false
    }
    /// Programs whose words and translation are written out as they are made, and the folder
    /// (diagnosis: the game's code, so the run's folder, never published).
    fn dump(&self) -> (Vec<u64>, Option<std::path::PathBuf>) {
        (Vec::new(), None)
    }
    /// The store of programs met before (`Programs::warm`) and the threads that make them ahead.
    fn store(&self) -> Option<(std::path::PathBuf, usize)> {
        None
    }
    /// Registers whose changes are said with the command that made them (diagnosis): (space: 0 SH, 1
    /// context, 2 uconfig; the register's dword index).
    fn watch(&self) -> Vec<(u8, u32)> {
        Vec::new()
    }
    /// Asked at every flip: frames to keep on disk from here on (`keep`, diagnosis), the folder and how
    /// many flips.
    fn keep(&self) -> Option<(std::path::PathBuf, u64)> {
        None
    }
    /// For a kept frame: the samplers made and their numbers; the bytes a texture's memory takes (0: not
    /// known); memory the card doesn't see whose programs it runs (the executable's).
    fn samplers(&self) -> Vec<([u32; 4], u32)> {
        Vec::new()
    }
    fn texture_bytes(&self, _t: &crate::images::TDesc) -> u64 {
        0
    }
    fn outside(&self) -> Vec<(u64, usize)> {
        Vec::new()
    }
    /// The flip whose frame is said whole (diagnosis): every draw and dispatch recorded after the flip
    /// before it, with its programs, targets and the descriptors it reads.
    fn frame(&self) -> Option<u64> {
        None
    }
}

/// A command recorded, kept until its submission is done: said when the card stops answering in it.
#[derive(Clone, Debug)]
enum Did {
    Dispatch { program: u64, groups: [u32; 3] },
    Indirect { program: u64 },
    /// (`args`: an indirect draw's, `count` of them at most.)
    Draw { vs: u64, ps: u64, count: u32, instances: u32, rect: bool, width: u32, height: u32, colors: u8, depth: bool, indexed: bool, args: Option<u64>, state: Box<DrawState> },
    ClearDepth { width: u32, height: u32 },
    ClearColor { width: u32, height: u32 },
}

/// The rest of a recorded draw's state, said with it (read by `Debug` alone).
#[allow(dead_code)]
#[derive(Clone, Debug)]
struct DrawState {
    viewport: gpu::Viewport,
    scissor: gpu::Rect,
    raster: gpu::RasterState,
    clamp: bool,
    /// The targets' formats (colour, then depth: the `gpu` layer's numbers) and the depth target's
    /// image size.
    formats: [u8; 9],
    depth_size: (u32, u32),
}

impl std::fmt::Display for Did {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match *self {
            Did::Dispatch { program, groups } => write!(f, "dispatch of {program:#x}, {}x{}x{} groups", groups[0], groups[1], groups[2]),
            Did::Indirect { program } => write!(f, "indirect dispatch of {program:#x}"),
            Did::Draw { vs, ps, count, instances, rect, width, height, colors, depth, indexed, args, ref state } => write!(
                f,
                "{}draw{} of {vs:#x} and {ps:#x}, {}, into {width}x{height} (colour targets {colors:#04b}{}); {:?}",
                if indexed { "indexed " } else { "" },
                if rect { " of rects" } else { "" },
                match args {
                    Some(a) => format!("{count} at most by the arguments at {a:#x}"),
                    None => format!("{count} {} x{instances}", if indexed { "indices" } else { "vertices" }),
                },
                if depth { ", depth" } else { "" },
                state
            ),
            Did::ClearDepth { width, height } => write!(f, "depth clear of {width}x{height}"),
            Did::ClearColor { width, height } => write!(f, "colour clear of {width}x{height}"),
        }
    }
}

/// What the completion thread gets for each submission: its number, the flips it carries, what it holds.
type Done = (u64, Vec<u64>, Vec<Did>);

/// Bytes of the ring of commands' SGPR data.
const RING: u64 = 64 << 20;
/// The submission of labels the current recording writes, until it is submitted.
const ROUND: u64 = u64::MAX;

/// Counts for the status report.
#[derive(Default)]
pub struct Counts {
    pub submissions: AtomicU64,
    pub commands: AtomicU64,
    pub dispatches: AtomicU64,
    pub indirect: AtomicU64,
    pub draws: AtomicU64,
    pub drawn: AtomicU64,
    pub labels: AtomicU64,
    pub waits: AtomicU64,
    pub waits_parked: AtomicU64,
    pub barriers: AtomicU64,
    pub copies: AtomicU64,
    pub flips: AtomicU64,
    /// Clears of targets the engine asked for (`tape::CLEAR_COLOR`, `CLEAR_DEPTH`).
    pub clears: AtomicU64,
    /// Reports of the LOD statistics written.
    pub reports: AtomicU64,
    pub skipped: AtomicU64,
    pub gaps: AtomicU64,
    pub card_submissions: AtomicU64,
}

pub struct Builder {
    tx: Mutex<mpsc::Sender<(u32, Snapshot)>>,
    pub counts: Arc<Counts>,
    pub programs: Arc<Programs>,
    /// The queues' walks parked at waits, for the status report: (queue, what it waits for).
    parked: Arc<Mutex<Vec<(u32, String)>>>,
}

impl Builder {
    /// Starts the builder's thread and its completion thread.
    pub fn start(host: Arc<dyn Host>, space: &'static Space, images: &'static Images) -> Result<Arc<Builder>, String> {
        let gpu = space.gpu();
        let (tx, rx) = mpsc::channel::<(u32, Snapshot)>();
        let (done_tx, done_rx) = mpsc::channel::<Done>();
        let (mut w, record) = Walker::new(host.clone(), space, images, done_tx)?;
        let (counts, programs, parked) = (w.counts.clone(), w.programs.clone(), w.parked.clone());
        std::thread::Builder::new().name("render-build".into()).spawn(move || w.run(rx)).map_err(|e| e.to_string())?;
        let h = host.clone();
        std::thread::Builder::new()
            .name("render-done".into())
            .spawn(move || {
                let mut told = 0;
                while let Ok((n, tickets, did)) = done_rx.recv() {
                    if !gpu.wait(n) && told < 3 {
                        // (What it held, and the loop watchdog's record: a program stopped there names itself.)
                        told += 1;
                        let mut s = format!("render: the card stopped answering at submission {n}, which holds {} commands", did.len());
                        for (k, d) in did.iter().enumerate().take(48) {
                            s += &format!("\n    {k}: {d}");
                        }
                        if did.len() > 48 {
                            s += &format!("\n    ({} more)", did.len() - 48);
                        }
                        // SAFETY: the record's buffer is mapped and lives as long as the builder; the card may write it.
                        let r: Vec<u32> = (0..rdna::translate::WATCHDOG_DWORDS as usize).map(|k| unsafe { std::ptr::read_volatile((record as *const u32).add(k)) }).collect();
                        if r[0] != 0 {
                            s += &format!("\n    the loop watchdog stopped {} invocations, the last of the program at {:#x}, its SGPRs {:x?}", r[0], r[1] as u64 | (r[2] as u64) << 32, &r[rdna::translate::WATCHDOG_SGPRS_AT as usize..]);
                        }
                        h.say(2, &s);
                    }
                    for t in tickets {
                        h.flip_done(t);
                    }
                    gpu.collect();
                    space.collect();
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Arc::new(Builder { tx: Mutex::new(tx), counts, programs, parked }))
    }

    /// A submission of queue `queue`, its commands as they were when it was submitted.
    pub fn submit(&self, queue: u32, snap: Snapshot) {
        self.counts.submissions.fetch_add(1, Relaxed);
        let _ = self.tx.lock().send((queue, snap));
    }

    /// Microseconds spent making pipelines so far: more than before means new ones were made.
    pub fn making(&self) -> u64 {
        self.programs.counts[3].load(Relaxed)
    }

    pub fn line(&self) -> String {
        let c = &self.counts;
        let l = |a: &AtomicU64| a.load(Relaxed);
        let mut s = format!(
            "{} submissions ({} on the card), {} commands: {} dispatches ({} indirect), {} draws ({} drawn), {} label writes, {} waits ({} parked), {} barriers, {} copies, {} clears, {} LOD reports, {} flips, {} commands left out, {} dwords of command buffers without kept commands; {}",
            l(&c.submissions),
            l(&c.card_submissions),
            l(&c.commands),
            l(&c.dispatches),
            l(&c.indirect),
            l(&c.draws),
            l(&c.drawn),
            l(&c.labels),
            l(&c.waits),
            l(&c.waits_parked),
            l(&c.barriers),
            l(&c.copies),
            l(&c.clears),
            l(&c.reports),
            l(&c.flips),
            l(&c.skipped),
            l(&c.gaps),
            self.programs.line()
        );
        let p = self.parked.lock();
        if !p.is_empty() {
            s += &format!("; parked now: {}", p.iter().map(|(q, w)| format!("queue {q:#x} at {w}")).collect::<Vec<_>>().join(", "));
        }
        s
    }
}

impl Walker {
    /// A builder at rest, what it submits told to `done`; and where the loop watchdog's record lies.
    fn new(host: Arc<dyn Host>, space: &'static Space, images: &'static Images, done: mpsc::Sender<Done>) -> Result<(Walker, usize), String> {
        let gpu = space.gpu();
        let counts = Arc::new(Counts::default());
        let programs = Arc::new(Programs::new(gpu, space.windows().is_some(), host.dump()));
        if let Some((path, threads)) = host.store() {
            programs.warm(&path, threads.max(1));
        }
        let parked = Arc::new(Mutex::new(Vec::new()));
        let ring = gpu.upload_buffer(RING)?;
        // The buffers every program shares (`rdna::translate::NUMBERS_GDS`, `NUMBERS_WATCHDOG`).
        let gds = gpu.buffer(rdna::translate::GDS_BYTES as u64)?;
        let watchdog = gpu.readback_buffer(rdna::translate::WATCHDOG_DWORDS as u64 * 4)?;
        // SAFETY: ours, mapped, not yet in use.
        unsafe { std::ptr::write_bytes(watchdog.ptr(), 0, rdna::translate::WATCHDOG_DWORDS as usize * 4) };
        gpu.set_shared(0, &gds);
        gpu.set_shared(1, &watchdog);
        if let Some(b) = space.windows() {
            gpu.set_shared(2, b);
        }
        // (The formats of typed buffers, `rdna::translate::NUMBERS_FORMATS`.)
        let table = rdna::translate::format_table();
        let formats = gpu.upload_buffer(gpu::GLOBALS_BYTES)?;
        assert!(table.len() as u64 * 4 <= gpu::GLOBALS_BYTES);
        // SAFETY: ours, mapped, as large, not yet in use.
        unsafe { std::ptr::copy_nonoverlapping(table.as_ptr(), formats.ptr() as *mut u32, table.len()) };
        gpu.set_globals(&formats);
        // (The watchdog's record, read by the completion thread too: the buffer lives as long as the builder.)
        let record = watchdog.ptr() as usize;
        let w = Walker {
            gpu,
            host: host.clone(),
            space,
            images,
            pass: None,
            held_tex: Vec::new(),
            left: HashMap::new(),
            programs: programs.clone(),
            counts: counts.clone(),
            parked: parked.clone(),
            queues: Vec::new(),
            labels: HashMap::new(),
            round_labels: Vec::new(),
            cmd: None,
            tickets: Vec::new(),
            ring,
            ring_at: 0,
            ring_used: VecDeque::new(),
            round: Vec::new(),
            round_bytes: 0,
            held: Vec::new(),
            gds_clear: true,
            cleared: host.cleared(),
            said: HashMap::new(),
            _gds: gds,
            _formats: formats,
            watchdog,
            watchdog_seen: 0,
            trace: host.trace(),
            rect_on: host.switch("rect"),
            attachless_on: host.switch("attachless"),
            split_on: host.switch("split"),
            did: Vec::new(),
            done,
            watch: host.watch().into_iter().map(|(s, r)| (match s { 0 => crate::tape::Space::Sh, 1 => crate::tape::Space::Context, _ => crate::tape::Space::Uconfig }, r)).collect(),
            watch_said: 0,
            frame_at: host.frame(),
            inventory: host.frame() == Some(1),
            inventory_lines: Vec::new(),
            lod_report: None,
            keep_due: None,
            starts: HashMap::new(),
            crew: Self::crew(&host, &programs),
            asked: Default::default(),
            times: None,
            pass_text: String::new(),
            pass_draws: 0,
            until: None,
        };
        Ok((w, record))
    }
}

/// Where a queue's walk is: the snapshot, and the lists it is inside (calls nest), each at an entry.
struct Walk {
    snap: Arc<Snapshot>,
    stack: Vec<(usize, usize)>,
    /// The next of the snapshot's top lists.
    top: usize,
}

/// What a parked walk waits for.
#[derive(Clone, Copy, Debug)]
enum Wait {
    /// A label: (address, 64 bits, function, reference, mask).
    Label { addr: u64, wide: bool, func: u32, reference: u64, mask: u64 },
    /// A display buffer free (handle, index).
    Safe([u32; 2]),
}

#[derive(Default)]
struct Queue {
    id: u32,
    regs: Regs,
    /// The context registers pushed by the library's context state operation (private 12), newest
    /// last.
    ctx_stack: Vec<Box<[u32; 0x400]>>,
    pending: VecDeque<Arc<Snapshot>>,
    walk: Option<Walk>,
    parked: Option<Wait>,
    bases: [u64; 16],
    index_base: u64,
    index_size: u32,
    instances: u32,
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
    /// Their address in the game's memory.
    args: u64,
    place: crate::space::Place,
    /// Where they begin in the place's import.
    at: u64,
    indexed: bool,
    /// How many draws at most, and the bytes from one's arguments to the next's.
    most: u32,
    stride: u32,
    /// Where the card reads how many: the place, the offset in its import.
    count: Option<(crate::space::Place, u64)>,
    /// The user SGPR the command names for the start instance.
    instance: Option<u32>,
}

/// The targets of the pass under way: each slot's texture, level and slice.
#[derive(Clone, PartialEq)]
struct PassNow {
    colors: [Option<(usize, u32, u32)>; 8],
    depth: Option<(usize, u32, u32)>,
    width: u32,
    height: u32,
}

struct Walker {
    gpu: &'static Gpu,
    host: Arc<dyn Host>,
    space: &'static Space,
    images: &'static Images,
    /// The pass under way in the recording.
    pass: Option<PassNow>,
    /// Textures the recording draws into, held until it is submitted.
    held_tex: Vec<Arc<Tex>>,
    /// Draws left out, by why.
    left: HashMap<&'static str, u64>,
    programs: Arc<Programs>,
    counts: Arc<Counts>,
    parked: Arc<Mutex<Vec<(u32, String)>>>,
    queues: Vec<Queue>,
    /// Labels the recorded work writes, by dword address: the value, and the card's submission that
    /// writes it (`ROUND`: the recording not yet submitted; None: its value is not known until that
    /// submission is done, a copy).
    labels: HashMap<u64, (Option<u32>, u64)>,
    /// The labels the current recording writes (their submission set when it is submitted: other
    /// threads submit too, uploads, so its number is known only then).
    round_labels: Vec<u64>,
    cmd: Option<Commands>,
    tickets: Vec<u64>,
    ring: gpu::Buffer,
    ring_at: u64,
    /// The ring's stretches in use: (start, end, the card's submission using them), oldest first.
    ring_used: VecDeque<(u64, u64, u64)>,
    /// The current recording's stretches of the ring, and its bytes.
    round: Vec<(u64, u64)>,
    round_bytes: u64,
    /// Imports the current recording names, held until it is submitted (`space::Import`).
    held: Vec<Arc<crate::space::Import>>,
    /// The global data share is cleared in the first recording.
    gds_clear: bool,
    cleared: Vec<(u32, u32)>,
    /// Messages said, by kind, and how often.
    said: HashMap<String, u64>,
    _gds: gpu::Buffer,
    _formats: gpu::Buffer,
    watchdog: gpu::Buffer,
    watchdog_seen: u32,
    /// The first commands that do work still to say (`Host::trace`, diagnosis).
    trace: u64,
    /// Rect-list draws drawn (`Host::switch("rect")`: on unless turned off since the card's hang with
    /// them was found, a pixel program run where the console's pixel stage does not run,
    /// `Gfx::pixel_runs`); draws with no target that write memory drawn (`attachless`).
    rect_on: bool,
    attachless_on: bool,
    /// Each draw and dispatch submitted on its own (`Host::switch("split")`, diagnosis).
    split_on: bool,
    /// What the current recording holds.
    did: Vec<Did>,
    done: mpsc::Sender<Done>,
    /// Registers whose changes are said (`Host::watch`), and how many were.
    watch: Vec<(crate::tape::Space, u32)>,
    watch_said: u32,
    /// The frame said whole (`Host::frame`): its flip, whether it is under way, its lines.
    frame_at: Option<u64>,
    inventory: bool,
    inventory_lines: Vec<String>,
    /// The program that writes the LOD statistics' report (made at the first; None inside: refused).
    lod_report: Option<Option<gpu::Pipeline>>,
    /// Frames to keep from the flip that just went by (`Host::keep`): the folder, how many flips.
    keep_due: Option<(std::path::PathBuf, u64)>,
    /// The vertex programs asked about, and their start instance's user SGPR and one (0: none).
    starts: HashMap<u64, u32>,
    /// Compute programs of submissions taken and not reached yet, made by a crew of threads (`look_ahead`):
    /// where they are asked for, and those asked for already.
    crew: Option<mpsc::Sender<Wanted>>,
    asked: std::collections::HashSet<(u64, u32, [u32; 3])>,
    /// The card's clock noted after each piece of work, and what the piece was (`Stepper::time`; empty: a
    /// recording's begin). None: not asked for.
    times: Option<Vec<(u32, String)>>,
    /// The pass under way, said with its time: its targets, its draws so far.
    pass_text: String,
    pass_draws: u32,
    /// Nothing is recorded any more after so many more dispatches of this program (`Stepper::until`).
    until: Option<(u64, u32)>,
}

/// A compute program a submission names: its address, COMPUTE_PGM_RSRC2, its group's threads, how many
/// dwords may be read there.
type Wanted = (u64, u32, [u32; 3], usize);

/// A 100 MHz clock from the builder's start (the console GPU's timestamp rate).
fn clock_100mhz() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    (START.get_or_init(std::time::Instant::now).elapsed().as_nanos() / 10) as u64
}

fn compare(func: u32, v: u64, r: u64) -> bool {
    match func & 7 {
        0 => true,
        1 => v < r,
        2 => v <= r,
        3 => v == r,
        4 => v != r,
        5 => v >= r,
        6 => v > r,
        _ => false,
    }
}

impl Walker {
    fn run(&mut self, rx: mpsc::Receiver<(u32, Snapshot)>) {
        let mut idle_since: Option<std::time::Instant> = None;
        let mut last_line = std::time::Instant::now();
        loop {
            // New submissions: wait for one while nothing can go on, but look at parked waits every
            // millisecond (the processor may meet them).
            let parked_only = self.queues.iter().all(|q| q.walk.is_none() && q.pending.is_empty() || q.parked.is_some());
            let first = if parked_only {
                match rx.recv_timeout(std::time::Duration::from_millis(1)) {
                    Ok(x) => Some(x),
                    Err(mpsc::RecvTimeoutError::Timeout) => None,
                    Err(mpsc::RecvTimeoutError::Disconnected) => return,
                }
            } else {
                rx.try_recv().ok()
            };
            for (q, s) in first.into_iter().chain(std::iter::from_fn(|| rx.try_recv().ok())) {
                self.take(q, Arc::new(s));
            }
            let any = self.drain();
            if let Some((dir, flips)) = self.keep_due.take() {
                self.keep_frames(&rx, dir, flips);
            }
            // (Parked walks that stay parked a long time: said once, with the labels' values.)
            let all_parked = !self.queues.is_empty() && self.queues.iter().all(|q| q.parked.is_some() || (q.walk.is_none() && q.pending.is_empty())) && self.queues.iter().any(|q| q.parked.is_some());
            if all_parked && !any {
                let t = *idle_since.get_or_insert_with(std::time::Instant::now);
                if t.elapsed() > std::time::Duration::from_secs(2) {
                    let l: Vec<String> = self.queues.iter().filter_map(|q| q.parked.map(|w| format!("queue {:#x} at {}", q.id, self.describe(w)))).collect();
                    self.once("stuck", 1, &format!("render: every queue's walk is parked for 2 s: {}", l.join(", ")));
                    idle_since = Some(std::time::Instant::now());
                }
            } else {
                idle_since = None;
            }
            self.check_watchdog();
            if last_line.elapsed() > std::time::Duration::from_secs(5) {
                last_line = std::time::Instant::now();
                let parked: Vec<String> = self.queues.iter().filter_map(|q| q.parked.map(|w| format!("queue {:#x} at {}", q.id, self.describe(w)))).collect();
                let c = &self.counts;
                self.host.say(
                    0,
                    &format!(
                        "render: work so far: {} submissions, {} dispatches, {} draws ({} drawn; left out: {}), {} label writes, {} waits ({} parked), {} flips, {} commands left out; {} queues; {}{}",
                        c.submissions.load(Relaxed),
                        c.dispatches.load(Relaxed),
                        c.draws.load(Relaxed),
                        c.drawn.load(Relaxed),
                        self.left_line(),
                        c.labels.load(Relaxed),
                        c.waits.load(Relaxed),
                        c.waits_parked.load(Relaxed),
                        c.flips.load(Relaxed),
                        c.skipped.load(Relaxed),
                        self.queues.len(),
                        self.programs.line(),
                        if parked.is_empty() { String::new() } else { format!("; parked: {}", parked.join(", ")) }
                    ),
                );
            }
        }
    }

    /// Every queue as far as it goes, again while one went on (a label it wrote may meet another's
    /// wait), and what was recorded submitted; whether any went on.
    fn drain(&mut self) -> bool {
        let mut any = false;
        loop {
            let mut moved = false;
            for i in 0..self.queues.len() {
                moved |= self.go(i);
            }
            any |= moved;
            if !moved {
                break;
            }
        }
        if self.cmd.is_some() {
            self.flush();
        }
        any
    }

    /// The card done with everything submitted; false: it stopped answering.
    fn idle(&mut self) -> bool {
        self.gpu.wait(self.gpu.next_submission() - 1)
    }

    /// The submissions that come until none came for `quiet` (`most` at most).
    fn settle(rx: &mpsc::Receiver<(u32, Snapshot)>, quiet: std::time::Duration, most: std::time::Duration) -> Vec<(u32, Arc<Snapshot>)> {
        let (t, mut l) = (std::time::Instant::now(), Vec::new());
        while t.elapsed() < most {
            match rx.recv_timeout(quiet) {
                Ok((q, s)) => l.push((q, Arc::new(s))),
                Err(_) => break,
            }
        }
        l
    }

    /// Keeps the frames of the next `flips` flips in `dir` (`keep`): everything as it is with the card
    /// idle, then step by step. The game waits meanwhile, as it does for a slow card.
    fn keep_frames(&mut self, rx: &mpsc::Receiver<(u32, Snapshot)>, dir: std::path::PathBuf, flips: u64) {
        use std::time::Duration;
        let t0 = std::time::Instant::now();
        self.host.say(1, &format!("render: keeping {flips} frames in {}", dir.display()));
        let kept = (|| -> Result<String, String> {
            if !self.idle() {
                return Err("the card stopped answering".into());
            }
            // (The game goes on until it waits for the card.)
            for (q, s) in Self::settle(rx, Duration::from_millis(500), Duration::from_secs(5)) {
                self.take(q, s);
            }
            let kept = self.kept()?;
            let host = self.host.clone();
            let mut w = crate::keep::Writer::begin(&dir, self.gpu, self.space, self.images, kept, &|t| host.texture_bytes(t), &host.outside())?;
            let until = self.counts.flips.load(Relaxed) + flips;
            loop {
                self.drain();
                if !self.idle() {
                    // (What stopped it is kept with the rest: to be found without the game.)
                    self.host.say(2, "render: the card stopped answering in the frames being kept");
                    break;
                }
                if self.counts.flips.load(Relaxed) >= until {
                    break;
                }
                // (Until something came or a wait is met, the game settled after it.)
                let (t, mut came) = (std::time::Instant::now(), Vec::new());
                while came.is_empty() && !self.queues.iter().any(|q| q.parked.is_some_and(|w| self.met(w))) {
                    if t.elapsed() > Duration::from_secs(20) {
                        return Err("the game sent nothing more for 20 s".into());
                    }
                    came = Self::settle(rx, Duration::from_millis(150), Duration::from_secs(3));
                }
                came.extend(Self::settle(rx, Duration::from_millis(150), Duration::from_secs(3)));
                for (q, s) in &came {
                    self.take(*q, s.clone());
                }
                w.step(came)?;
            }
            let mut starts: Vec<(u64, u32)> = self.starts.iter().map(|(&a, &s)| (a, s)).collect();
            starts.sort_unstable();
            w.end(starts)
        })();
        match kept {
            Ok(s) => self.host.say(1, &format!("render: {flips} frames kept in {:.1} s: {s}", t0.elapsed().as_secs_f64())),
            Err(e) => self.host.say(2, &format!("render: the frames were not kept: {e}")),
        }
    }

    /// What `keep` writes of the builder: its queues, the shared buffers, the samplers. The card is idle.
    fn kept(&mut self) -> Result<crate::keep::Kept, String> {
        let bytes = rdna::translate::GDS_BYTES as u64;
        let back = self.gpu.readback_buffer(bytes)?;
        let mut c = self.gpu.commands()?;
        c.buffers(Access::All, Access::CopyFrom);
        c.barriers();
        c.copy_buffer(&self._gds, 0, &back, 0, bytes);
        c.buffers(Access::CopyTo, Access::All);
        c.barriers();
        let n = self.gpu.submit(vec![c.finish()], &[], None)?;
        if !self.gpu.wait(n) {
            return Err("the card stopped answering".into());
        }
        // SAFETY: the readback buffer, mapped, the card done with it.
        let gds = unsafe { std::slice::from_raw_parts(back.ptr() as *const u32, bytes as usize / 4) }.to_vec();
        let queues = self
            .queues
            .iter()
            .map(|q| crate::keep::KeptQueue {
                id: q.id,
                sh: q.regs.sh.to_vec(),
                ctx: q.regs.ctx.to_vec(),
                uconfig: q.regs.uconfig.to_vec(),
                stack: q.ctx_stack.iter().map(|s| s.to_vec()).collect(),
                bases: q.bases,
                index_base: q.index_base,
                index_size: q.index_size,
                instances: q.instances,
                walk: q.walk.as_ref().map(|w| {
                    // (A parked walk stands after its wait: kept before it, to come to it again.)
                    let mut stack = w.stack.clone();
                    if let (Some(top), true) = (stack.last_mut(), q.parked.is_some()) {
                        top.1 = top.1.saturating_sub(1);
                    }
                    (w.snap.clone(), stack, w.top)
                }),
                pending: q.pending.iter().cloned().collect(),
            })
            .collect();
        Ok(crate::keep::Kept { samplers: self.host.samplers(), cleared: self.cleared.clone(), gds, queues, ..Default::default() })
    }

    /// The builder as `keep` found it: its queues and the shared buffers.
    fn restore(&mut self, k: &crate::keep::Kept) -> Result<(), String> {
        fn part<const N: usize>(v: &[u32]) -> Result<Box<[u32; N]>, String> {
            v.to_vec().into_boxed_slice().try_into().map_err(|_| "registers of another size".to_string())
        }
        self.cleared = k.cleared.clone();
        self.queues.clear();
        for q in &k.queues {
            let mut stack = Vec::new();
            for s in &q.stack {
                stack.push(part::<0x400>(s)?);
            }
            self.queues.push(Queue {
                id: q.id,
                regs: Regs { sh: part(&q.sh)?, ctx: part(&q.ctx)?, uconfig: part(&q.uconfig)? },
                ctx_stack: stack,
                pending: q.pending.iter().cloned().collect(),
                walk: q.walk.as_ref().map(|(s, stack, top)| Walk { snap: s.clone(), stack: stack.clone(), top: *top }),
                parked: None,
                bases: q.bases,
                index_base: q.index_base,
                index_size: q.index_size,
                instances: q.instances,
            });
        }
        self.labels.clear();
        self.round_labels.clear();
        self.ring_at = 0;
        self.gds_clear = false;
        if k.gds.is_empty() {
            return Ok(());
        }
        let from = self.gpu.staging_buffer(4 * k.gds.len() as u64)?;
        // SAFETY: ours, mapped, not in use.
        unsafe { std::ptr::copy_nonoverlapping(k.gds.as_ptr(), from.ptr() as *mut u32, k.gds.len()) };
        let mut c = self.gpu.commands()?;
        c.copy_buffer(&from, 0, &self._gds, 0, (4 * k.gds.len() as u64).min(rdna::translate::GDS_BYTES as u64));
        c.buffers(Access::CopyTo, Access::All);
        c.barriers();
        let n = self.gpu.submit(vec![c.finish()], &[], None)?;
        self.gpu.wait(n);
        Ok(())
    }

    /// A trace line (`Host::trace`), while any are left.
    fn traced(&mut self, text: impl FnOnce() -> String) {
        if self.trace > 0 {
            self.trace -= 1;
            self.host.say(0, &format!("render: trace: {}", text()));
        }
    }

    fn once(&mut self, kind: &str, level: u8, text: &str) {
        let n = self.said.entry(kind.to_string()).or_insert(0);
        *n += 1;
        if *n <= 3 {
            self.host.say(level, text);
        }
    }

    /// Threads that make the programs submissions name before the builder gets to them (none with
    /// `Host::switch("alone")`).
    fn crew(host: &Arc<dyn Host>, programs: &Arc<Programs>) -> Option<mpsc::Sender<Wanted>> {
        if host.switch("alone") {
            return None;
        }
        let (tx, rx) = mpsc::channel::<Wanted>();
        let rx = Arc::new(Mutex::new(rx));
        let n = std::thread::available_parallelism().map_or(4, |n| (n.get() / 2).clamp(2, 12));
        for _ in 0..n {
            let (rx, host, programs) = (rx.clone(), host.clone(), programs.clone());
            let run = move || {
                loop {
                    let next = rx.lock().recv();
                    let Ok((a, rsrc2, threads, readable)) = next else { return };
                    programs.compute(a, threads, rsrc2, readable, &|a, out| host.read(a, out));
                }
            };
            if std::thread::Builder::new().name("render-crew".into()).spawn(run).is_err() {
                break;
            }
        }
        Some(tx)
    }

    /// The compute programs `s` names, asked of the crew where none asked for them before. (Each list
    /// binds its programs itself, so the registers before it don't matter.)
    fn look_ahead(&mut self, s: &Snapshot) {
        use crate::tape::Space;
        let Some(crew) = &self.crew else { return };
        let mut regs = Regs::default();
        for l in &s.lists {
            for (e, w) in l.iter() {
                match e.op {
                    Op::Set { space: Space::Sh, reg, .. } => regs.set(Space::Sh, reg, w),
                    Op::Pairs { space: Space::Sh, .. } => regs.pairs(Space::Sh, w),
                    Op::Dispatch { .. } | Op::DispatchIndirect { .. } => {
                        let r = regs.compute();
                        if r.address != 0 && r.rsrc2 != 0 && self.asked.insert((r.address, r.rsrc2, r.threads)) {
                            let readable = self.readable(r.address);
                            if readable > 0 {
                                let _ = crew.send((r.address, r.rsrc2, r.threads, readable));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    fn take(&mut self, q: u32, s: Arc<Snapshot>) {
        self.look_ahead(&s);
        let gaps: u64 = s.lists.iter().map(|l| l.gaps as u64).sum();
        if gaps > 0 {
            self.counts.gaps.fetch_add(gaps, Relaxed);
        }
        if !s.unread.is_empty() {
            let u = s.unread.len();
            self.once("unread", 1, &format!("render: a submission of queue {q:#x}: {u} values its commands keep in the game's memory could not be read"));
        }
        let i = match self.queues.iter().position(|x| x.id == q) {
            Some(i) => i,
            None => {
                self.queues.push(Queue { id: q, ..Default::default() });
                self.queues.len() - 1
            }
        };
        self.queues[i].pending.push_back(s);
    }

    /// Notes the card's clock once everything recorded so far is done, as the end of what `what` says.
    fn timed(&mut self, what: impl FnOnce() -> String) {
        if self.times.is_none() {
            return;
        }
        let Some(q) = self.gpu.query(gpu::Query::Time) else { return };
        self.cmd().note_time(q);
        self.times.as_mut().unwrap().push((q, what()));
    }

    fn cmd(&mut self) -> &mut Commands {
        if self.cmd.is_none() {
            match self.gpu.commands() {
                Ok(c) => self.cmd = Some(c),
                Err(e) => panic!("render: no recording: {e}"),
            }
            if std::mem::take(&mut self.gds_clear) {
                let c = self.cmd.as_mut().unwrap();
                c.fill_buffer(&self._gds, 0, rdna::translate::GDS_BYTES as u64, 0);
                c.buffers(Access::CopyTo, Access::All);
            }
            self.timed(String::new);
        }
        self.cmd.as_mut().unwrap()
    }

    /// Ends the pass under way, if one is.
    fn end_pass(&mut self) {
        if self.pass.take().is_some() {
            if let Some(c) = self.cmd.as_mut() {
                c.end();
                // (What it drew is seen by everything after.)
                c.buffers(Access::All, Access::All);
            }
            if self.times.is_some() {
                let (t, n) = (std::mem::take(&mut self.pass_text), std::mem::take(&mut self.pass_draws));
                self.timed(|| format!("pass into {t}|{n}"));
            }
        }
    }

    /// Submits what was recorded, with the flips reserved meanwhile.
    fn flush(&mut self) {
        self.end_pass();
        let Some(c) = self.cmd.take() else { return };
        let did = std::mem::take(&mut self.did);
        // (Where the game's memory lies by now, for what is submitted here.)
        let mut l = Vec::with_capacity(2);
        match self.space.settle() {
            Ok(s) => l.extend(s),
            Err(e) => self.once("settle", 2, &format!("render: {e}")),
        }
        l.push(c.finish());
        match self.gpu.submit(l, &[], None) {
            Ok(n) => {
                self.counts.card_submissions.fetch_add(1, Relaxed);
                for (a, b) in std::mem::take(&mut self.round) {
                    self.ring_used.push_back((a, b, n));
                }
                for a in std::mem::take(&mut self.round_labels) {
                    if let Some(x) = self.labels.get_mut(&a) {
                        if x.1 == ROUND {
                            x.1 = n;
                        }
                    }
                }
                let _ = self.done.send((n, std::mem::take(&mut self.tickets), did));
            }
            Err(e) => {
                self.host.say(2, &format!("render: submitting: {e}"));
                self.round.clear();
                for a in std::mem::take(&mut self.round_labels) {
                    if self.labels.get(&a).is_some_and(|x| x.1 == ROUND) {
                        self.labels.remove(&a);
                    }
                }
                for t in std::mem::take(&mut self.tickets) {
                    self.host.flip_done(t);
                }
            }
        }
        self.round_bytes = 0;
        // (The imports and textures it named go back now: the device frees them after this submission.)
        self.held.clear();
        self.held_tex.clear();
    }

    /// `bytes` of the ring for a command's SGPR data (16-byte aligned): its offset. Waits for the
    /// card where the ring comes round to a stretch an earlier submission still uses.
    fn ring(&mut self, bytes: u64) -> u64 {
        let bytes = bytes.next_multiple_of(16);
        if self.ring_at + bytes > RING {
            self.ring_at = 0;
        }
        let (from, to) = (self.ring_at, self.ring_at + bytes);
        let done = self.gpu.finished();
        self.ring_used.retain(|x| x.2 > done);
        if let Some(n) = self.ring_used.iter().filter(|x| x.0 < to && from < x.1).map(|x| x.2).max() {
            // (The newest stretch it meets: the older ones are done once that is.)
            if self.gpu.wait(n) {
                self.ring_used.retain(|x| x.2 > n);
            }
        }
        match self.round.last_mut() {
            Some(r) if r.1 == from => r.1 = to,
            _ => self.round.push((from, to)),
        }
        self.round_bytes += bytes;
        self.ring_at = to;
        from
    }

    /// The value of a label as the next recorded work will find it.
    fn label(&self, addr: u64, wide: bool) -> Option<u64> {
        let done = self.gpu.finished();
        let dword = |a: u64| -> Option<u32> {
            if let Some(&(v, n)) = self.labels.get(&a) {
                if n > done {
                    return v;
                }
            }
            let mut w = [0u32];
            self.host.read(a, &mut w).then_some(w[0])
        };
        let lo = dword(addr)? as u64;
        if !wide {
            return Some(lo);
        }
        Some(lo | (dword(addr + 4)? as u64) << 32)
    }

    fn met(&self, w: Wait) -> bool {
        match w {
            Wait::Label { addr, wide, func, reference, mask } => self.label(addr, wide).is_some_and(|v| compare(func, v & mask, reference & mask)),
            Wait::Safe(h) => !self.host.buffer_busy(&h),
        }
    }

    fn describe(&self, w: Wait) -> String {
        match w {
            Wait::Label { addr, wide, func, reference, mask } => format!("a wait on {addr:#x} (function {func}, reference {reference:#x}, mask {mask:#x}, now {:x?})", self.label(addr, wide)),
            Wait::Safe(h) => format!("display buffer {} of handle {} free", h[1], h[0]),
        }
    }

    /// Walks queue `i` until it parks or has nothing left; whether it went on.
    fn go(&mut self, i: usize) -> bool {
        let mut moved = false;
        if let Some(w) = self.queues[i].parked {
            if !self.met(w) {
                return false;
            }
            self.queues[i].parked = None;
            self.update_parked();
            moved = true;
        }
        loop {
            if self.queues[i].walk.is_none() {
                if self.keep_due.is_some() {
                    // (The frame just flipped is the last before those kept.)
                    return moved;
                }
                let Some(s) = self.queues[i].pending.pop_front() else { return moved };
                self.queues[i].walk = Some(Walk { snap: s, stack: Vec::new(), top: 0 });
                moved = true;
            }
            match self.step(i) {
                Step::Parked => return moved,
                Step::Ended => {
                    self.queues[i].walk = None;
                    moved = true;
                }
            }
        }
    }

    fn update_parked(&mut self) {
        let l: Vec<(u32, String)> = self.queues.iter().filter_map(|q| q.parked.map(|w| (q.id, self.describe(w)))).collect();
        *self.parked.lock() = l;
    }

    /// Carries out queue `i`'s commands from where its walk is, until it parks or its snapshot ends.
    fn step(&mut self, i: usize) -> Step {
        let snap = self.queues[i].walk.as_ref().unwrap().snap.clone();
        loop {
            // The list the walk is in, or the next top list.
            let (list, pos) = {
                let w = self.queues[i].walk.as_mut().unwrap();
                match w.stack.last().copied() {
                    Some(x) => x,
                    None => {
                        let Some(&t) = snap.top.get(w.top) else { return Step::Ended };
                        w.top += 1;
                        w.stack.push((t, 0));
                        (t, 0)
                    }
                }
            };
            let l = &snap.lists[list];
            let mut at = pos;
            let mut next: Option<(usize, bool)> = None;
            let mut parked = false;
            for (e, words) in l.iter().skip(pos) {
                at += 1;
                self.counts.commands.fetch_add(1, Relaxed);
                match self.command(i, &snap, e.op, words) {
                    Do::Next => {}
                    Do::Call(target, chain) => {
                        next = Some((target, chain));
                        break;
                    }
                    Do::Park => {
                        parked = true;
                        break;
                    }
                }
            }
            let w = self.queues[i].walk.as_mut().unwrap();
            if let Some(top) = w.stack.last_mut() {
                top.1 = at;
            }
            if parked {
                return Step::Parked;
            }
            match next {
                Some((target, chain)) => {
                    if chain {
                        w.stack.pop();
                    }
                    if w.stack.len() < 16 {
                        w.stack.push((target, 0));
                    }
                }
                None => {
                    // (The list ended: back to its caller.)
                    w.stack.pop();
                }
            }
        }
    }

    /// One command of queue `i`.
    fn command(&mut self, i: usize, snap: &Snapshot, op: Op, w: &[u32]) -> Do {
        if !self.watch.is_empty() && self.watch_said < 64 && matches!(op, Op::Set { .. } | Op::Pairs { .. } | Op::ClearState | Op::Private { op: crate::tape::CONTEXT_STATE | crate::tape::ACB_RESET, .. }) {
            let before: Vec<u32> = self.watch.iter().map(|&(s, r)| self.queues[i].regs.get(s, r)).collect();
            let d = self.command_inner(i, snap, op, w);
            for (k, &(s, r)) in self.watch.clone().iter().enumerate() {
                let now = self.queues[i].regs.get(s, r);
                if now != before[k] && self.watch_said < 64 {
                    self.watch_said += 1;
                    let q = self.queues[i].id;
                    self.host.say(0, &format!("render: watch: queue {q:#x}: {s:?} register {r:#x} {:#x} -> {now:#x} by {op:?} ({} words)", before[k], w.len()));
                }
            }
            return d;
        }
        self.command_inner(i, snap, op, w)
    }

    fn command_inner(&mut self, i: usize, snap: &Snapshot, op: Op, w: &[u32]) -> Do {
        match op {
            Op::Set { space, reg, .. } => self.queues[i].regs.set(space, reg, w),
            Op::Pairs { space, n, .. } => {
                let k = (2 * n as usize).min(w.len());
                self.queues[i].regs.pairs(space, &w[..k]);
            }
            Op::ClearState => {
                let c = std::mem::take(&mut self.cleared);
                self.queues[i].regs.clear_state(&c);
                self.cleared = c;
            }
            Op::IndexBase(a) => self.queues[i].index_base = a,
            Op::IndexSize(n) => self.queues[i].index_size = n,
            Op::Instances(n) => self.queues[i].instances = n,
            Op::Nop => {}
            Op::Base { index, addr } => self.queues[i].bases[(index & 0xF) as usize] = addr,
            Op::Dispatch { groups, .. } => self.dispatch(i, Some(groups), None),
            Op::DispatchIndirect { own, offset, addr, .. } => {
                let a = if own { addr } else { self.queues[i].bases[2].wrapping_add(offset as u64) };
                self.dispatch(i, None, Some(a));
            }
            Op::Draw { kind, count, offset, .. } => {
                self.counts.draws.fetch_add(1, Relaxed);
                self.draw(i, Args::Direct { kind, count, offset, w });
            }
            Op::DrawIndirect { kind, .. } => {
                // (A command of several draws counts as that many.)
                let n = if matches!(kind, 0x2C | 0x38) { w.get(4).copied().unwrap_or(1) as u64 } else { 1 };
                self.counts.draws.fetch_add(n, Relaxed);
                self.draw(i, Args::Indirect { kind, w });
            }
            Op::Call { addr, dwords, chain } => match snap.by_range(addr, dwords) {
                Some(t) => return Do::Call(t, chain),
                None => self.once("call", 1, &format!("render: a call to {addr:#x}+{dwords:#x} dwords the snapshot does not hold")),
            },
            Op::Effect { op, .. } => return self.effect(i, op, w),
            Op::Private { op, .. } => return self.private(i, snap, op, w),
        }
        Do::Next
    }

    /// A barrier between everything before and after (the game's cache actions and partial flushes).
    fn barrier(&mut self) {
        self.end_pass();
        self.counts.barriers.fetch_add(1, Relaxed);
        let c = self.cmd();
        c.buffers(Access::All, Access::All);
        c.barriers();
    }

    /// Writes dwords at game address `addr` after everything recorded before (a label).
    fn write(&mut self, addr: u64, vals: &[u32]) {
        let Some(p) = self.space.find(addr) else {
            self.once("label-out", 1, &format!("render: a label write at {addr:#x}, which no imported mapping shows"));
            return;
        };
        if addr + 4 * vals.len() as u64 > p.guest + p.size || addr & 3 != 0 || vals.is_empty() || vals.len() > 16384 {
            self.once("label-odd", 1, &format!("render: a label write of {} dwords at {addr:#x} left out", vals.len()));
            return;
        }
        self.barrier();
        let off = p.offset + (addr - p.guest);
        self.traced(|| format!("label write at {addr:#x}: {vals:x?}"));
        self.cmd().write_buffer(p.import.buffer(), off, vals);
        self.held.push(p.import.clone());
        for (k, &v) in vals.iter().enumerate() {
            let a = addr + 4 * k as u64;
            self.labels.insert(a, (Some(v), ROUND));
            self.round_labels.push(a);
        }
        self.counts.labels.fetch_add(1, Relaxed);
        // (After the write, what follows waits for it as the command processor's next packet would.)
        let c = self.cmd();
        c.buffers(Access::CopyTo, Access::All);
    }

    /// Copies `bytes` from game address `src` to `dst` (fills with `fill` when given) after
    /// everything recorded before.
    fn copy(&mut self, src: u64, dst: u64, bytes: u64, fill: Option<u32>) {
        self.traced(|| match fill {
            Some(v) => format!("fill of {bytes:#x} bytes at {dst:#x} with {v:#x}"),
            None => format!("copy of {bytes:#x} bytes from {src:#x} to {dst:#x}"),
        });
        self.barrier();
        let mut done = 0u64;
        while done < bytes {
            let Some(d) = self.space.find(dst + done) else { break };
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
            for a in (dst + done..dst + done + len).step_by(4) {
                if self.labels.contains_key(&a) {
                    self.labels.insert(a, (fill, ROUND));
                    self.round_labels.push(a);
                }
            }
            done += len;
        }
        if done < bytes {
            self.once("copy-out", 1, &format!("render: a copy of {bytes:#x} bytes from {src:#x} to {dst:#x}: {done:#x} of them inside imported mappings"));
        }
        self.counts.copies.fetch_add(1, Relaxed);
        self.cmd().buffers(Access::CopyTo, Access::All);
    }

    fn effect(&mut self, i: usize, op: u32, p: &[u32]) -> Do {
        let w = |k: usize| p.get(k).copied().unwrap_or(0);
        let a64 = |lo: u32, hi: u32| lo as u64 | (hi as u64) << 32;
        match op {
            // RELEASE_MEM: once the work before is done, a value (DATA_SEL 1: 32 bits, 2: 64).
            0x49 => {
                let data_sel = (w(1) >> 29) & 7;
                let a = a64(w(2) & !3, w(3));
                match data_sel {
                    1 => self.write(a, &[w(4)]),
                    2 => self.write(a, &[w(4), w(5)]),
                    0 => self.barrier(),
                    3 | 4 => {
                        // (The GPU's clock, 100 MHz on the console: the time the work is recorded,
                        // until the card's own timestamps are copied there.)
                        self.once("timestamp", 0, &format!("render: RELEASE_MEM of a timestamp (DATA_SEL {data_sel}) at {a:#x}: the recording's time written"));
                        let t = clock_100mhz();
                        self.write(a, &[t as u32, (t >> 32) as u32]);
                    }
                    _ => {
                        self.left_out(op, "RELEASE_MEM of another kind of value");
                        self.barrier();
                    }
                }
            }
            // WRITE_DATA into memory.
            0x37 => {
                let c = w(0);
                let dst = (c >> 8) & 0xF;
                let no_incr = (c >> 16) & 1 != 0;
                if matches!(dst, 1 | 2 | 5) && p.len() > 3 {
                    let vals: Vec<u32> = if no_incr { vec![*p.last().unwrap()] } else { p[3..].to_vec() };
                    self.write(a64(w(1), w(2)), &vals);
                } else {
                    self.left_out(op, "WRITE_DATA to a register");
                }
            }
            // WAIT_REG_MEM, WAIT_REG_MEM64 on memory.
            0x3C | 0x93 => {
                let c = w(0);
                if (c >> 4) & 3 != 1 {
                    self.left_out(op, "a wait on a register");
                    return Do::Next;
                }
                let wide = op == 0x93;
                let (reference, mask) = if wide { (a64(w(3), w(4)), a64(w(5), w(6))) } else { (w(3) as u64, w(4) as u64) };
                let addr = (w(1) & if wide { !7 } else { !3 }) as u64 | (w(2) as u64) << 32;
                self.counts.waits.fetch_add(1, Relaxed);
                let wait = Wait::Label { addr, wide, func: c & 7, reference, mask };
                let q = self.queues[i].id;
                let d = self.describe(wait);
                self.traced(|| format!("queue {q:#x}: {d}"));
                if !self.met(wait) {
                    self.counts.waits_parked.fetch_add(1, Relaxed);
                    self.queues[i].parked = Some(wait);
                    self.update_parked();
                    return Do::Park;
                }
                // (Met by work recorded before: in order on the one queue, but its writes seen.)
                self.cmd().buffers(Access::All, Access::All);
            }
            // DMA_DATA: a fill (SRC_SEL 2) or a copy between memory.
            0x50 => {
                let (c1, c6) = (w(0), w(5));
                let src_sel = (c1 >> 29) & 3;
                let dst_sel = (c1 >> 20) & 3;
                let bytes = (c6 & 0x03FF_FFFF) as u64;
                let (sas, das, saic, daic) = ((c6 >> 26) & 1 != 0, (c6 >> 27) & 1 != 0, (c6 >> 28) & 1 != 0, (c6 >> 29) & 1 != 0);
                let (src, dst) = (a64(w(1), w(2)), a64(w(3), w(4)));
                if bytes == 0 {
                    return Do::Next;
                }
                if dst_sel != 0 || das || daic || saic || bytes & 3 != 0 {
                    self.left_out(op, "DMA_DATA not into memory");
                    return Do::Next;
                }
                match src_sel {
                    2 => self.copy(0, dst, bytes, Some(src as u32)),
                    0 | 3 if !sas => self.copy(src, dst, bytes, None),
                    _ => self.left_out(op, "DMA_DATA from a register"),
                }
            }
            // COPY_DATA into memory: a value from memory, an immediate one.
            0x40 => {
                let c = w(0);
                let (src, dst, wide) = (c & 0xF, (c >> 8) & 0xF, (c >> 16) & 1 != 0);
                let (src_v, dst_a) = (a64(w(1), w(2)), a64(w(3), w(4)));
                let n = if wide { 8 } else { 4 };
                match (src, matches!(dst, 1 | 2 | 5)) {
                    (1 | 2, true) => self.copy(src_v, dst_a, n, None),
                    (5, true) => {
                        let v = [src_v as u32, (src_v >> 32) as u32];
                        self.write(dst_a, &v[..if wide { 2 } else { 1 }]);
                    }
                    _ => self.left_out(op, "COPY_DATA of a register or a timestamp"),
                }
            }
            // ACQUIRE_MEM, EVENT_WRITE: cache actions, partial flushes.
            0x58 | 0x46 => self.barrier(),
            // PFP_SYNC_ME.
            0x42 => {}
            _ => self.left_out(op, "a command"),
        }
        Do::Next
    }

    fn left_out(&mut self, op: u32, what: &str) {
        self.counts.skipped.fetch_add(1, Relaxed);
        self.once(&format!("left-{op:x}-{what}"), 1, &format!("render: {what} (opcode {op:#x}) left out"));
    }

    fn private(&mut self, i: usize, snap: &Snapshot, op: u32, w: &[u32]) -> Do {
        match op {
            crate::tape::FLIP => {
                let f = self.counts.flips.fetch_add(1, Relaxed) + 1;
                if let Some(n) = self.frame_at {
                    if f == n && self.inventory {
                        self.inventory = false;
                        let l = std::mem::take(&mut self.inventory_lines);
                        self.host.say(0, &format!("render: frame {n} whole, {} commands:\n    {}", l.len(), l.join("\n    ")));
                    } else if f + 1 == n {
                        self.inventory = true;
                    }
                }
                self.traced(|| format!("flip {w:x?}"));
                // (After everything recorded before it.)
                self.barrier();
                if let Some(t) = self.host.flip(w) {
                    self.tickets.push(t);
                }
                if self.keep_due.is_none() {
                    self.keep_due = self.host.keep();
                }
            }
            // WaitUntilSafeForRendering: handle, index.
            2 if w.len() >= 2 => {
                let wait = Wait::Safe([w[0], w[1]]);
                if !self.met(wait) {
                    self.queues[i].parked = Some(wait);
                    self.update_parked();
                    return Do::Park;
                }
            }
            crate::tape::BRANCH if w.len() >= 13 => {
                // [mode | func << 8, compared lo, hi, mask lo, hi, reference lo, hi, b1 lo, hi, size1 | cp << 28, b2 lo, hi, size2 | cp << 28]
                let func = (w[0] >> 8) & 7;
                let a = w[1] as u64 | (w[2] as u64) << 32;
                let mask = w[3] as u64 | (w[4] as u64) << 32;
                let reference = w[5] as u64 | (w[6] as u64) << 32;
                let v = self.label(a & !7, true).unwrap_or(0);
                let k = if compare(func, v & mask, reference & mask) { 7 } else { 10 };
                let (t, size) = (w[k] as u64 | (w[k + 1] as u64) << 32, w[k + 2] & 0x0FFF_FFFF);
                if t != 0 && size != 0 {
                    match snap.by_range(t, size) {
                        Some(l) => return Do::Call(l, false),
                        None => self.once("branch", 1, &format!("render: a branch to {t:#x}+{size:#x} the snapshot does not hold")),
                    }
                }
            }
            // The library's context state operation (its passes save the engine's context registers,
            // set their own and draw, then restore them): 0 cleared, 1 pushed, 2 popped, 3 pushed and
            // cleared. The engine's ordinary draws rely on it: they leave registers such as
            // CB_COLOR_CONTROL at their cleared values, and a pass's left behind turned their colour off.
            crate::tape::CONTEXT_STATE if !w.is_empty() => {
                let op = w[0];
                if matches!(op, 1 | 3) {
                    if self.queues[i].ctx_stack.len() < 64 {
                        let c = self.queues[i].regs.ctx.clone();
                        self.queues[i].ctx_stack.push(c);
                    } else {
                        self.once("ctx-push", 1, "render: context state pushes 64 deep without a pop: not kept");
                    }
                }
                match op {
                    0 | 3 => {
                        let c = std::mem::take(&mut self.cleared);
                        self.queues[i].regs.clear_state(&c);
                        self.cleared = c;
                    }
                    2 => match self.queues[i].ctx_stack.pop() {
                        Some(c) => self.queues[i].regs.ctx = c,
                        None => self.once("ctx-pop", 1, "render: a context state pop without a push"),
                    },
                    1 => {}
                    _ => self.once("ctx-op", 1, &format!("render: context state operation {op} unknown")),
                }
            }
            // A compute queue's reset: its SH registers cleared.
            crate::tape::ACB_RESET => self.queues[i].regs.sh.fill(0),
            // The new half's upload of a copy's source: src lo, hi, dst lo, hi, bytes.
            13 if w.len() >= 5 => self.copy(w[0] as u64 | (w[1] as u64) << 32, w[2] as u64 | (w[3] as u64) << 32, w[4] as u64, None),
            // The engine's clears of its targets (the renderer's own commands in place of the library's passes).
            crate::tape::CLEAR_COLOR if w.len() >= 12 => self.clear(w, false),
            crate::tape::CLEAR_DEPTH if w.len() >= 11 => self.clear(w, true),
            // Draws of the port's own, LOD statistics.
            9 => {
                self.counts.draws.fetch_add(1, Relaxed);
            }
            // The LOD statistics (sceAgcDcbGetLodStats): the buffer's address, its bytes, flags (bit 19 starting again).
            10 if w.len() >= 4 => self.lod_report(w[0] as u64 | (w[1] as u64) << 32, w[2] as u64, w[3] & (1 << 19) != 0),
            _ => {}
        }
        Do::Next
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
        if self.lod_report.is_none() {
            let made = self.gpu.module(&rdna::kernels::lod_report()).and_then(|m| self.gpu.compute(&m, 0));
            if let Err(e) = &made {
                self.once("lod-report", 2, &format!("render: the LOD statistics' program refused: {e}"));
            }
            self.lod_report = Some(made.ok());
        }
        if !matches!(self.lod_report, Some(Some(_))) {
            return self.left_out(0x100A, "the LOD statistics");
        }
        self.barrier();
        let from = self.space.zero().address + rdna::translate::native::NATIVE_LOD_STATS_AT as u64;
        let dst = place.device(to);
        self.held.push(place.import.clone());
        self.cmd().barriers();
        let (Some(c), Some(Some(p))) = (self.cmd.as_mut(), self.lod_report.as_ref()) else { return };
        c.pipeline(p);
        c.words(0, &[from as u32, (from >> 32) as u32, dst as u32, (dst >> 32) as u32, again as u32]);
        c.dispatch(rdna::kernels::LOD_REPORT_GROUPS, 1, 1);
        c.buffers(Access::All, Access::All);
        self.counts.reports.fetch_add(1, Relaxed);
    }

    /// A target cleared (`tape::CLEAR_COLOR`, `tape::CLEAR_DEPTH`: `w` as they say).
    fn clear(&mut self, w: &[u32], depth: bool) {
        if self.over() {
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
        let c = self.cmd();
        c.buffers(Access::All, Access::CopyTo);
        c.barriers();
        for m in m0..=m1.max(m0) {
            let layers = s1.max(s0) - s0 + 1;
            if depth {
                let (z, s) = (f32::from_bits(w[9]), w[10] as u8);
                c.clear_depth(&tex.image, m, s0, layers, (w[8] & 1 != 0).then_some(z), (w[8] & 2 != 0 && tex.stencil.is_some()).then_some(s));
            } else {
                c.clear_image(&tex.image, m, s0, layers, color, tex.whole());
            }
        }
        c.buffers(Access::CopyTo, Access::All);
        self.held_tex.push(tex);
        self.counts.clears.fetch_add(1, Relaxed);
        if self.inventory {
            self.inventory_lines.push(format!("clear of the {} target at {base:#x} ({}x{}), slices {s0}-{s1}, levels {m0}-{m1}: {:x?}", if depth { "depth" } else { "colour" }, w[2], w[3], &w[8..]));
        }
        self.did.push(if depth { Did::ClearDepth { width: w[2], height: w[3] } } else { Did::ClearColor { width: w[2], height: w[3] } });
    }

    /// A dispatch of queue `i`: `groups` of the program its registers name, or its arguments at game
    /// address `indirect`.
    fn dispatch(&mut self, i: usize, groups: Option<[u32; 3]>, indirect: Option<u64>) {
        let r = self.queues[i].regs.compute();
        if self.over() {
            return;
        }
        if let Some(u) = self.until.as_mut().filter(|u| u.0 == r.address) {
            u.1 -= 1;
        }
        let host = self.host.clone();
        let readable = match self.space.find(r.address) {
            Some(place) => ((place.guest + place.size - r.address) / 4) as usize,
            None => {
                // (A program of the executable's own: read where it lies; what it reads beside its code
                // from a copy, `Space::shadow`.)
                let a = r.address;
                self.once("prog-exe", 0, &format!("render: a dispatch of a program at {a:#x}, outside the imported memory: its code read where it lies"));
                host.readable_dwords(a)
            }
        }
        .min(crate::programs::MOST_DWORDS);
        if readable == 0 {
            self.once("prog-out", 1, &format!("render: a dispatch of a program at {:#x}, which can't be read", r.address));
            self.counts.skipped.fetch_add(1, Relaxed);
            return;
        }
        let prog = self.programs.compute(r.address, r.threads, r.rsrc2, readable, &|a, out| host.read(a, out));
        let Some(pipe) = prog.pipeline.as_ref() else {
            let e = prog.error.clone().unwrap_or_default();
            self.once(&format!("prog-{:x}", r.address), 1, &format!("render: the compute program at {:#x} left out: {e}", r.address));
            self.counts.skipped.fetch_add(1, Relaxed);
            return;
        };
        if self.programs.dumping() {
            self.say_dispatch_writes(&r, &prog, groups);
        }
        if self.inventory {
            let user = &r.user[..r.user_sgprs() as usize];
            let t = self.tsharps(&prog.res, user, r.address);
            self.inventory_lines.push(format!("dispatch of {:#x} ({groups:?} groups, indirect {indirect:x?}): {t}", r.address));
        }
        // The command's SGPR data: user data, the program's address, the address block's header.
        let dwords = prog.sgpr_dwords.max(rdna::translate::SGPR_DATA_USER) as u64;
        let at = self.ring(dwords * 4);
        let mut data = vec![0u32; dwords as usize];
        let user = (r.user_sgprs() as usize).min(16);
        data[..user].copy_from_slice(&r.user[..user]);
        let (ca, ha) = (prog.code_at as usize, prog.header_at as usize);
        if ca + 2 <= data.len() {
            let a = self.told(r.address);
            data[ca] = a as u32;
            data[ca + 1] = (a >> 32) as u32;
        }
        if ha + 4 <= data.len() {
            data[ha..ha + 4].copy_from_slice(&self.space.header());
        }
        // SAFETY: inside the ring, a stretch no submission on the card uses (`ring`).
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.ring.ptr().add(at as usize) as *mut u32, data.len()) };
        let address = self.ring.address + at;
        let indirect_at = indirect.and_then(|a| self.space.find(a).map(|p| (p.clone(), p.offset + (a - p.guest))));
        if let Some((p, _)) = &indirect_at {
            self.held.push(p.import.clone());
        }
        self.end_pass();
        let q = self.queues[i].id;
        let times = prog.times;
        self.traced(|| format!("queue {q:#x}: dispatch of the program at {:#x} ({:?} groups, indirect {indirect:x?}, {} user SGPRs {:x?}, threads {:?}; translated in {} us, made in {} us), its SGPR data at {address:#x}", r.address, groups, r.user_sgprs(), &r.user[..user], r.threads, times.0, times.1));
        let c = self.cmd();
        c.barriers();
        // (The program lives in the programs' cache as long as the builder.)
        c.pipeline(pipe);
        c.words(0, &[address as u32, (address >> 32) as u32]);
        match (groups, indirect) {
            (Some(g), _) => {
                if g.iter().all(|&x| x > 0) {
                    c.dispatch(g[0], g[1], g[2]);
                }
                self.counts.dispatches.fetch_add(1, Relaxed);
                self.did.push(Did::Dispatch { program: r.address, groups: g });
            }
            (None, Some(a)) => match indirect_at {
                Some((p, off)) => {
                    c.dispatch_indirect(p.import.buffer(), off);
                    self.counts.dispatches.fetch_add(1, Relaxed);
                    self.counts.indirect.fetch_add(1, Relaxed);
                    self.did.push(Did::Indirect { program: r.address });
                }
                None => {
                    self.counts.skipped.fetch_add(1, Relaxed);
                    self.once("indirect-out", 1, &format!("render: an indirect dispatch's arguments at {a:#x}, which no imported mapping shows"));
                }
            },
            _ => {}
        }
        self.timed(|| format!("dispatch of {:#x}|1", r.address));
        if self.split_on {
            self.flush();
        }
    }

    /// A draw left out, counted by why.
    fn leave(&mut self, why: &'static str) {
        *self.left.entry(why).or_insert(0) += 1;
        self.counts.skipped.fetch_add(1, Relaxed);
        if self.inventory {
            self.inventory_lines.push(format!("a draw left out: {why}"));
        }
    }

    /// The draws left out, by why, for the status line.
    fn left_line(&self) -> String {
        let mut l: Vec<_> = self.left.iter().collect();
        l.sort_by_key(|x| std::cmp::Reverse(*x.1));
        l.iter().map(|(w, n)| format!("{n} {w}")).collect::<Vec<_>>().join(", ")
    }

    /// The device address of a command's SGPR data in the ring: `user` (its first dwords), the
    /// program's address at `code_at`, the address block's header at `header_at`.
    fn sgpr_block(&mut self, dwords: u32, user: &[u32], code_at: u32, header_at: u32, address: u64) -> u64 {
        let dwords = dwords.max(rdna::translate::SGPR_DATA_USER) as usize;
        let at = self.ring(dwords as u64 * 4);
        let mut data = vec![0u32; dwords];
        let n = user.len().min(32);
        data[..n].copy_from_slice(&user[..n]);
        let (ca, ha) = (code_at as usize, header_at as usize);
        if ca + 2 <= data.len() {
            let a = self.told(address);
            data[ca] = a as u32;
            data[ca + 1] = (a >> 32) as u32;
        }
        if ha + 4 <= data.len() {
            data[ha..ha + 4].copy_from_slice(&self.space.header());
        }
        // SAFETY: inside the ring, a stretch no submission on the card uses (`ring`).
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.ring.ptr().add(at as usize) as *mut u32, data.len()) };
        self.ring.address + at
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

    /// How many dwords of a program at `a` may be read.
    fn readable(&self, a: u64) -> usize {
        match self.space.find(a) {
            Some(p) => ((p.guest + p.size - a) / 4) as usize,
            None => self.host.readable_dwords(a),
        }
        .min(crate::programs::MOST_DWORDS)
    }

    /// An indirect draw's arguments (`Args::Indirect`) as the card reads them: where they lie in the
    /// imports, how many and how far apart, where their count lies; None (left out, said why) where
    /// the card can't read them. The arguments' layouts are Vulkan's own: {indices, instances, first
    /// index, vertex offset, first instance}, {vertices, instances, first vertex, first instance}.
    fn indirect(&mut self, i: usize, kind: u32, w: &[u32]) -> Option<Indirect> {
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
        let args = self.queues[i].bases[1].wrapping_add(p(0) as u64);
        let bytes = (most as u64 - 1) * stride as u64 + record as u64;
        let place = self.space.find(args).filter(|x| args + bytes <= x.guest + x.size && args % 4 == 0);
        let Some(place) = place else {
            self.once("indirect-args", 1, &format!("render: an indirect draw's arguments at {args:#x} ({most} of {stride} bytes), which no imported mapping shows whole"));
            self.leave("indirect draw whose arguments no imported mapping shows");
            return None;
        };
        let at = place.offset + (args - place.guest);
        let count = if several && p(3) & (1 << 30) != 0 {
            let a = p(5) as u64 | (p(6) as u64) << 32;
            match self.space.find(a).filter(|x| a + 4 <= x.guest + x.size && a % 4 == 0) {
                Some(x) => {
                    let o = x.offset + (a - x.guest);
                    Some((x, o))
                }
                None => {
                    self.leave("indirect draw whose count no imported mapping shows");
                    return None;
                }
            }
        } else {
            None
        };
        Some(Indirect { args, place, at, indexed, most, stride, count, instance: (instance >= crate::draws::sh::NGG_USER_DATA_0).then(|| instance - crate::draws::sh::NGG_USER_DATA_0) })
    }

    /// Whether `until` was reached: what comes after isn't recorded.
    fn over(&self) -> bool {
        self.until.is_some_and(|u| u.1 == 0)
    }

    /// A draw of queue `i`.
    fn draw(&mut self, i: usize, what: Args) {
        if self.over() {
            return;
        }
        let g = match Gfx::of(&self.queues[i].regs) {
            Ok(g) => g,
            Err(_) => return self.leave("draw of a state not drawn here"),
        };
        if g.compression_only {
            // (Nothing to do: no target here is compressed. What it drew into is read after the barrier its pass's end makes.)
            *self.left.entry("(the library's passes over compression data, nothing to do)").or_insert(0) += 1;
            return;
        }
        if g.rect && !self.rect_on {
            return self.leave("rect-list draw (off)");
        }
        if g.rect && !self.gpu.caps.geometry {
            return self.leave("rect-list draw (the device has no geometry stage)");
        }
        // A depth or stencil clear made by a draw: the target cleared, nothing drawn.
        if g.clear_depth.is_some() || g.clear_stencil.is_some() {
            let Some(d) = g.depth else { return self.leave("clear without a depth target") };
            let Some(tex) = self.images.target_at(d.base, d.width, d.height, Kind::Depth) else { return self.leave("clear of a depth target with no image") };
            self.end_pass();
            let c = self.cmd();
            c.buffers(Access::All, Access::CopyTo);
            c.barriers();
            c.clear_depth(&tex.image, d.mip, d.slice, 1, g.clear_depth, g.clear_stencil.filter(|_| d.stencil));
            c.buffers(Access::CopyTo, Access::All);
            self.held_tex.push(tex);
            self.did.push(Did::ClearDepth { width: d.width, height: d.height });
            if self.inventory {
                let c = |r: u32| self.queues[i].regs.get(crate::tape::Space::Context, r);
                use crate::draws::cx;
                self.inventory_lines.push(format!("clear by a draw of the depth target at {:#x} ({}x{}), slice {}, level {}: depth {:?}, stencil {:?} (programs {:#x} and {:#x}; DB_RENDER_CONTROL {:#x}, DB_DEPTH_CONTROL {:#x}, DB_Z_INFO {:#x})", d.base, d.width, d.height, d.slice, d.mip, g.clear_depth, g.clear_stencil, g.vs.address, g.ps.address, c(cx::DB_RENDER_CONTROL), c(cx::DB_DEPTH_CONTROL), c(cx::DB_Z_INFO)));
            }
            return;
        }
        // What it draws: the arguments in the command, or where the card reads them.
        let indirect = match what {
            Args::Direct { count: 0, .. } => return,
            Args::Direct { .. } => None,
            Args::Indirect { kind, w } => match self.indirect(i, kind, w) {
                Some(x) => Some(x),
                None => return,
            },
        };
        let (kind, count, offset, w) = match (&what, &indirect) {
            (&Args::Direct { kind, count, offset, w }, _) => (kind, count, offset, w),
            (&Args::Indirect { kind, .. }, x) => (kind as u8, x.as_ref().map_or(0, |x| x.most), 0, &[][..]),
        };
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
                    *self.left.entry("colour target with no image (drawn without it)").or_insert(0) += 1;
                    let n = self.left.get("colour target with no image (drawn without it)").copied().unwrap_or(0);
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
                    *self.left.entry("depth target with no image (drawn without it)").or_insert(0) += 1;
                    let n = self.left.get("depth target with no image (drawn without it)").copied().unwrap_or(0);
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
        if attachless && !self.attachless_on {
            self.say_targetless(i, &g, kind, count);
            return self.leave("draw with no target (off)");
        }
        // The programs and the pipeline.
        let host = self.host.clone();
        let read = |a: u64, out: &mut [u32]| host.read(a, out);
        // (The start instance reaches a vertex program in one of its user SGPRs; its translation takes it from Vulkan's
        // base instance, `Spec::base_instance_sgpr`: the arguments' own, or what the register holds for a direct draw.)
        let start = indirect.as_ref().and_then(|x| x.instance).or_else(|| self.host.start_instance(g.vs.address)).filter(|&s| s < 32);
        self.starts.entry(g.vs.address).or_insert(start.map_or(0, |s| s + 1));
        let vs = self.programs.shader(&g.vs, None, start, self.readable(g.vs.address), &read);
        if vs.module.is_none() {
            let e = vs.error.clone().unwrap_or_default();
            self.once(&format!("vs-{:x}", g.vs.address), 1, &format!("render: the vertex program at {:#x} left out: {e}", g.vs.address));
            return self.leave("draw of a vertex program not made");
        }
        // (The pixel program only where the console's pixel stage runs: `Gfx::pixel_runs`.)
        let ps = if g.pixel_runs { Some(self.programs.shader(&g.ps, Some(&g.pixel), None, self.readable(g.ps.address), &read)) } else { None };
        if let Some(p) = ps.as_ref().filter(|p| p.module.is_none()) {
            let e = p.error.clone().unwrap_or_default();
            self.once(&format!("ps-{:x}", g.ps.address), 1, &format!("render: the pixel program at {:#x} left out: {e}", g.ps.address));
            return self.leave("draw of a pixel program not made");
        }
        // (Diagnosis, `Host::dump`: the descriptors read by a program it names, or by a draw into a target it names, with
        // the draw's targets.)
        let into = colors.iter().flatten().find(|(t, ..)| self.programs.dumps(t.t.base)).map(|(t, ..)| t.t.base);
        if let Some(base) = into {
            let n = self.said.entry(format!("into-{base:x}")).or_insert(0);
            *n += 1;
            if *n <= 24 {
                let l: Vec<String> = colors.iter().enumerate().filter_map(|(m, c)| c.as_ref().map(|(t, _, mip, sl)| format!("{m}: number {} at {:#x} {}x{} format {} level {mip} slice {sl}", t.first, t.t.base, t.t.width, t.t.height, t.t.format))).collect();
                let text = format!("render: dump: a draw into {base:x}: programs {:#x} and {:#x}, {count} ({}), rect {}, targets {}", g.vs.address, g.ps.address, kind, g.rect, l.join("; "));
                self.host.say(0, &text);
            }
        }
        if let Some(p) = ps.as_ref().filter(|_| into.is_some() || self.programs.dumps(g.ps.address)) {
            self.say_resources("pixel", &g.ps, p);
        }
        if self.programs.dumps(g.vs.address) {
            self.say_resources("vertex", &g.vs, &vs);
        }
        // (Nothing it draws would change anything: no colour, no depth or stencil written, no memory. The engine draws such
        // with its programs' outputs masked off.)
        let marks = g.raster.stencil && g.raster.stencil_write != 0 && [g.raster.front, g.raster.back].iter().any(|f| f.ops != [0; 3]);
        let shown = !g.undrawn && (colors.iter().any(Option::is_some) || g.raster.depth_write || marks || ps.as_ref().is_some_and(|p| p.writes));
        if !attachless && !shown && !vs.writes {
            *self.left.entry("(draws that change nothing)").or_insert(0) += 1;
            return;
        }
        // (A draw with no target does something only by writing memory.)
        if attachless && !vs.writes && !ps.as_ref().is_some_and(|p| p.writes) {
            self.say_targetless(i, &g, kind, count);
            return self.leave("draw with no target that writes no memory");
        }
        let rect = g.rect.then(|| (vs.param_mask, crate::programs::rect_out(vs.param_mask, ps.as_ref().map_or(0, |p| p.in_mask))));
        // (Strips begun anew by the largest index: in the pipeline.)
        let restart = g.restart && indirect.as_ref().map_or(kind != 0x2D, |x| x.indexed);
        let topology = g.topology | if restart { crate::programs::RESTART } else { 0 };
        let mut key = GfxKey { vs: vs.id, ps: ps.as_ref().map_or(0, |p| p.id), topology, colors: [0; 8], blend: g.blend, depth: 0, clamp: g.clamp && self.gpu.caps.dynamic_clamp, rect };
        for m in 0..8 {
            match &colors[m] {
                Some(_) => key.colors[m] = drawn_as[m],
                None => key.blend[m] = Default::default(),
            }
        }
        if let Some((tex, ..)) = &depth {
            key.depth = tex.image.desc.format.depth().0;
        }
        let pipe = match self.programs.pipeline(&key, &vs, ps.as_deref()) {
            Ok(p) => p,
            Err(e) => {
                self.once(&format!("pipe-{:x}-{:x}", g.vs.address, g.ps.address), 1, &format!("render: the pipeline of the programs at {:#x} and {:#x} refused: {e}", g.vs.address, g.ps.address));
                return self.leave("draw whose pipeline was refused");
            }
        };
        // The pass: begun again where its targets change.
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
        let now = PassNow { colors: std::array::from_fn(|m| ident(&colors[m])), depth: ident(&depth), width, height };
        if self.pass.as_ref() != Some(&now) {
            self.end_pass();
            let c = self.cmd();
            let pass = gpu::Pass {
                colors: std::array::from_fn(|m| colors[m].as_ref().map(|(_, v, ..)| (&**v, gpu::Load::Keep))),
                depth: depth.as_ref().map(|(_, v, ..)| (&**v, gpu::Load::Keep, gpu::Load::Keep, false)),
                width,
                height,
                layers: 1,
            };
            c.begin(&pass);
            self.pass = Some(now);
            if self.times.is_some() {
                let l: Vec<String> = colors.iter().flatten().chain(depth.iter()).map(|(t, _, m, s)| format!("{:#x}.{s}.{m} (format {})", t.t.base, t.t.format)).collect();
                self.pass_text = format!("{width}x{height} {}", l.join(" "));
            }
            for (tex, ..) in colors.iter().flatten().chain(depth.iter()) {
                self.held_tex.push(tex.clone());
            }
        }
        // The state set while recording.
        let sc = g.scissor;
        let (x0, y0) = (sc.x.max(0), sc.y.max(0));
        let x1 = (sc.x + sc.width as i32).min(width as i32);
        let y1 = (sc.y + sc.height as i32).min(height as i32);
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let scissor = gpu::Rect { x: x0, y: y0, width: (x1 - x0) as u32, height: (y1 - y0) as u32 };
        let topo = match g.topology {
            0 => gpu::Topology::Points,
            1 => gpu::Topology::Lines,
            2 => gpu::Topology::LineStrip,
            4 => gpu::Topology::TriangleStrip,
            5 => gpu::Topology::TriangleFan,
            _ => gpu::Topology::Triangles,
        };
        let vs_at = self.sgpr_block(vs.sgpr_dwords, &g.vs.user[..g.vs.user_sgprs() as usize], vs.code_at, vs.header_at, g.vs.address);
        let ps_at = match &ps {
            Some(p) => self.sgpr_block(p.sgpr_dwords, &g.ps.user[..g.ps.user_sgprs() as usize], p.code_at, p.header_at, g.ps.address),
            None => 0,
        };
        let instances = self.queues[i].instances.max(1);
        let (index_base, index_size) = match *w {
            [lo, hi, size] => (lo as u64 | (hi as u64) << 32, size),
            _ => (self.queues[i].index_base, self.queues[i].index_size),
        };
        let indexed = indirect.as_ref().map_or(kind != 0x2D, |x| x.indexed);
        let index_at = if indexed { self.space.find(index_base).map(|p| (p.clone(), p.offset + (index_base - p.guest), p.guest + p.size - index_base)) } else { None };
        if indexed && index_at.is_none() {
            return self.leave("indexed draw whose indices no imported mapping shows");
        }
        if let Some((p, ..)) = &index_at {
            self.held.push(p.import.clone());
        }
        let dynamic_clamp = self.gpu.caps.dynamic_clamp;
        // (No viewport transform: the whole target. Nothing for the rasterizer: both faces culled.)
        let viewport = if g.whole { gpu::Viewport { x: 0.0, y: height as f32, width: width as f32, height: -(height as f32), min: 0.0, max: 1.0 } } else { g.viewport };
        let raster = gpu::RasterState { cull_front: g.raster.cull_front || g.undrawn, cull_back: g.raster.cull_back || g.undrawn, ..g.raster };
        let c = self.cmd();
        c.pipeline(&pipe);
        c.viewports(&[viewport], &[scissor]);
        c.raster(&raster, None);
        c.topology(topo);
        c.blend_constants(g.blend_constants);
        if dynamic_clamp {
            c.clamp_depth(g.clamp);
        }
        c.words(0, &[vs_at as u32, (vs_at >> 32) as u32, ps_at as u32, (ps_at >> 32) as u32]);
        // (A direct draw's first vertex, GE_INDX_OFFSET, and its start instance.)
        let base_vertex = self.queues[i].regs.get(crate::tape::Space::Uconfig, crate::draws::uc::GE_INDX_OFFSET);
        let first_instance = start.map_or(0, |s| g.vs.user[s as usize]);
        let c = self.cmd.as_mut().unwrap();
        let drawn = match (index_at, &indirect) {
            (index, Some(x)) => {
                if let Some((p, off, _)) = &index {
                    c.index_buffer(p.import.buffer(), *off, g.wide_indices);
                }
                match &x.count {
                    Some((p, o)) => c.draw_counted(x.place.import.buffer(), x.at, p.import.buffer(), *o, x.indexed, x.most, x.stride),
                    None => c.draw_indirect(x.place.import.buffer(), x.at, x.indexed, x.most, x.stride),
                }
                x.most
            }
            (Some((p, off, left)), None) => {
                let size = if g.wide_indices { 4 } else { 2 };
                // (No more indices than the buffer and the mapping hold.)
                let fit = ((left / size) as u32).min(if index_size > 0 { index_size } else { u32::MAX });
                let first = if kind == 0x35 { offset } else { 0 };
                let n = count.min(fit.saturating_sub(first));
                c.index_buffer(p.import.buffer(), off, g.wide_indices);
                c.draw_indexed(n, instances, first, base_vertex as i32, first_instance);
                n
            }
            (None, None) => {
                c.draw(count, instances, base_vertex, first_instance);
                count
            }
        };
        if let Some(x) = &indirect {
            self.held.push(x.place.import.clone());
            if let Some((p, _)) = &x.count {
                self.held.push(p.import.clone());
            }
        }
        self.counts.drawn.fetch_add(indirect.as_ref().map_or(1, |x| x.most as u64), Relaxed);
        if g.rect {
            *self.left.entry("(rect-list draws drawn)").or_insert(0) += 1;
        }
        let mut formats = [0u8; 9];
        formats[..8].copy_from_slice(&key.colors);
        formats[8] = key.depth;
        let depth_size = depth.as_ref().map_or((0, 0), |(t, _, m, _)| t.size(*m));
        let state = Box::new(DrawState { viewport, scissor, raster, clamp: g.clamp, formats, depth_size });
        if self.inventory {
            let targets: Vec<String> = colors.iter().enumerate().filter_map(|(m, c)| c.as_ref().map(|(t, _, mip, sl)| format!("{m}: {:#x} {}x{} f{} n{} l{mip} s{sl}", t.t.base, t.t.width, t.t.height, t.t.format, t.first))).chain(depth.iter().map(|(t, _, mip, sl)| format!("depth: {:#x} {}x{} n{} l{mip} s{sl}", t.t.base, t.t.width, t.t.height, t.first))).collect();
            let pt = ps.as_ref().map(|p| self.tsharps(&p.res, &g.ps.user[..g.ps.user_sgprs() as usize], g.ps.address)).unwrap_or_default();
            let vt = self.tsharps(&vs.res, &g.vs.user[..g.vs.user_sgprs() as usize], g.vs.address);
            let what = match &indirect {
                // (The arguments as they lie there now: this frame's culling may not have written them yet.)
                Some(x) => {
                    let mut a = vec![0u32; (x.stride as usize / 4) * (x.most as usize - 1).min(3) + if x.indexed { 5 } else { 4 }];
                    let ok = self.host.read(x.args, &mut a);
                    format!("indirect, {} at most by the arguments at {:#x} (now {}){}", x.most, x.args, if ok { format!("{a:?}") } else { "unreadable".into() }, if x.count.is_some() { ", counted" } else { "" })
                }
                None => format!("{drawn} x{instances}"),
            };
            // (Its state in short: the faces culled, the winding of the front, depth test and write, bias, clamp.)
            let r = &g.raster;
            let how = format!(
                "cull {}{} front {}, depth {}{} {:?}, stencil {}, bias {:?}, clamp {}, type {}{}{}{}",
                if r.cull_front { "f" } else { "" },
                if r.cull_back { "b" } else { "" },
                if r.front_ccw { "ccw" } else { "cw" },
                if r.depth_test { "t" } else { "" },
                if r.depth_write { "w" } else { "" },
                r.depth_compare,
                if r.stencil { format!("{:#x} (read {:#x}, write {:#x}, front {:?} {}, back {:?} {})", r.stencil_ref, r.stencil_read, r.stencil_write, r.front.ops, r.front.compare, r.back.ops, r.back.compare) } else { "off".into() },
                r.bias,
                g.clamp,
                g.topology,
                if g.restart { "r" } else { "" },
                if g.undrawn { ", not rasterized" } else { "" },
                if g.whole { ", no viewport transform" } else { "" }
            );
            self.inventory_lines.push(format!("draw{} of {:#x} and {:#x}{}, {what}, into [{}]; {how}; view {:?}; pixel reads {pt}; vertex reads {vt}", if g.rect { " of rects" } else { "" }, g.vs.address, g.ps.address, if ps.is_none() { " (no pixel stage)" } else { "" }, targets.join(", "), [g.viewport.x, g.viewport.y, g.viewport.width, g.viewport.height, g.viewport.min, g.viewport.max]));
        }
        let colors = (0..8).filter(|&m| colors[m].is_some()).fold(0u8, |a, m| a | 1 << m);
        self.pass_draws += 1;
        if let Some(u) = self.until.as_mut().filter(|u| u.0 == g.vs.address) {
            u.1 -= 1;
        }
        self.did.push(Did::Draw { vs: g.vs.address, ps: g.ps.address, count: drawn, instances, rect: g.rect, width, height, colors, depth: depth.is_some(), indexed, args: indirect.as_ref().map(|x| x.args), state });
        if self.split_on {
            self.flush();
        }
    }

    /// The image and sampler descriptors a program `Host::dump` names reads at a draw, as it would read them now (its
    /// resources' provenance evaluated on the processor), with each T#'s number and the image made at its address: at
    /// its first six draws.
    fn say_resources(&mut self, stage: &str, st: &crate::draws::Stage, sh: &crate::programs::Shader) {
        use rdna::analysis::ResKind;
        let key = format!("resources-{:x}", st.address);
        let n = *self.said.get(&key).unwrap_or(&0);
        if n >= 6 {
            return;
        }
        self.said.insert(key, n + 1);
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

    /// The image descriptors a program reads, as it would read them now, each with whether its number names the image
    /// made at its memory (the frame inventory): `ok`, `no image` (none made there: a texture made outside the makers,
    /// or memory read as one), `number n, the image there m` (a number the makers did not write), or `unresolved`.
    fn tsharps(&self, res: &[rdna::analysis::Resource], user: &[u32], code: u64) -> String {
        use rdna::analysis::ResKind;
        let host = self.host.clone();
        let read = |a: u64, out: &mut [u32]| host.read(a, out);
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
            out.push(format!("r{k}{wr} {:#x} f{} {}x{} t{} {status}", d.base, d.format, d.width, d.height, d.ty));
        }
        out.join(", ")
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
        let n = self.said.entry(format!("cs-into-{base:x}")).or_insert(0);
        *n += 1;
        if *n > 24 {
            return;
        }
        self.host.say(0, &format!("render: dump: a dispatch of {:#x} ({groups:?} groups) writes {base:#x}:\n    {}", r.address, lines.join("\n    ")));
    }

    /// A draw with no target that writes no memory, said with the registers that decide its targets: the first of each
    /// kind (its programs, colour mode, depth's render control), sixteen kinds at most.
    fn say_targetless(&mut self, i: usize, g: &Gfx, kind: u8, count: u32) {
        use crate::draws::cx;
        use crate::tape::Space;
        let r = &self.queues[i].regs;
        let c = |k: u32| r.get(Space::Context, k);
        let key = format!("targetless-{:x}-{:x}-{:x}-{:x}", g.vs.address, g.ps.address, c(cx::CB_COLOR_CONTROL), c(cx::DB_RENDER_CONTROL));
        if self.said.contains_key(&key) || self.said.keys().filter(|k| k.starts_with("targetless-")).count() >= 16 {
            return;
        }
        self.said.insert(key, 1);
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

    /// The loop watchdog's record (`rdna::translate::LOOP_LIMIT`): a program stopped after too many
    /// blocks, said with its address.
    fn check_watchdog(&mut self) {
        // SAFETY: the watchdog's buffer is mapped for the processor; the card may write it meanwhile.
        let w = unsafe { std::slice::from_raw_parts(self.watchdog.ptr() as *const u32, 4) };
        let n = unsafe { std::ptr::read_volatile(&w[0]) };
        if n != self.watchdog_seen {
            self.watchdog_seen = n;
            let a = unsafe { std::ptr::read_volatile(&w[1]) } as u64 | (unsafe { std::ptr::read_volatile(&w[2]) } as u64) << 32;
            self.once("watchdog", 1, &format!("render: the loop watchdog stopped {n} invocations so far, the last of the program at {a:#x}"));
        }
    }
}

/// The builder driven by hand, without threads of its own: for frames kept on disk (`keep`).
pub struct Stepper {
    w: Walker,
    done: mpsc::Receiver<Done>,
    pub counts: Arc<Counts>,
}

impl Stepper {
    /// A builder over memory and images made again as `k` says, its queues where they were.
    pub fn new(host: Arc<dyn Host>, space: &'static Space, images: &'static Images, k: &crate::keep::Kept) -> Result<Stepper, String> {
        let (tx, done) = mpsc::channel();
        let (mut w, _) = Walker::new(host, space, images, tx)?;
        w.restore(k)?;
        let counts = w.counts.clone();
        Ok(Stepper { w, done, counts })
    }

    /// The queues where `k` had them again, for another round.
    pub fn restore(&mut self, k: &crate::keep::Kept) -> Result<(), String> {
        self.w.restore(k)
    }

    pub fn submit(&mut self, q: u32, s: Arc<Snapshot>) {
        self.w.take(q, s);
    }

    /// The compute programs `s` names, made meanwhile by the crew (it need not be submitted).
    pub fn ahead(&mut self, s: &Snapshot) {
        self.w.look_ahead(s);
    }

    /// Everything submitted carried out as far as it goes, the card idle after: the time taken to build
    /// it, and to the card's end. Err: the card stopped, with what it held.
    pub fn run(&mut self) -> Result<(std::time::Duration, std::time::Duration), String> {
        let t = std::time::Instant::now();
        self.w.drain();
        let built = t.elapsed();
        let ok = self.w.idle();
        let mut held = Vec::new();
        while let Ok((_, tickets, did)) = self.done.try_recv() {
            for t in tickets {
                self.w.host.flip_done(t);
            }
            held = did;
        }
        self.w.check_watchdog();
        if !ok {
            return Err(format!("the card stopped answering; the last submission held {} commands:\n    {}", held.len(), held.iter().rev().take(24).map(|d| d.to_string()).collect::<Vec<_>>().join("\n    ")));
        }
        Ok((built, t.elapsed()))
    }

    /// The work ends with the `n`th dispatch of `program` (or draw of that vertex program): what comes after is taken but not recorded, so that images
    /// stay as they were then.
    pub fn until(&mut self, program: u64, n: u32) {
        self.w.until = Some((program, n.max(1)));
    }

    /// `Programs::probe`.
    pub fn probe(&mut self, program: u64, pc: u32, reg: u32) {
        self.w.programs.probe(program, pc, reg);
    }

    /// From here on the card's clock is noted after each dispatch and pass (`times`).
    pub fn time(&mut self) {
        self.w.times = Some(Vec::new());
    }

    /// What the work of the last `run` took on the card: each kind of work (a dispatch's program, a pass's targets),
    /// how often it came, how many draws or dispatches, microseconds in all; the longest first. A piece ends when all
    /// before it is done, so that barriers count to the work after them.
    pub fn times(&mut self) -> Vec<(String, u32, u32, f64)> {
        let l = self.w.times.replace(Vec::new()).unwrap_or_default();
        let ns = self.w.gpu.caps.timestamps_ns;
        let mut by: HashMap<String, (u32, u32, f64)> = HashMap::new();
        let mut before = None;
        for (q, what) in l {
            let Some(at) = self.w.gpu.answer(gpu::Query::Time, q) else { continue };
            if let (Some(b), false) = (before, what.is_empty()) {
                let (name, n) = what.rsplit_once('|').unwrap_or((&what, "1"));
                let x = by.entry(name.to_string()).or_default();
                *x = (x.0 + 1, x.1 + n.parse::<u32>().unwrap_or(1), x.2 + at.saturating_sub(b) as f64 * ns / 1e3);
            }
            before = Some(at);
        }
        let mut l: Vec<_> = by.into_iter().map(|(k, (a, b, c))| (k, a, b, c)).collect();
        l.sort_by(|a, b| b.3.total_cmp(&a.3));
        l
    }

    /// What was left out, by why, and what the queues wait for.
    pub fn line(&self) -> String {
        let parked: Vec<String> = self.w.queues.iter().filter_map(|q| q.parked.map(|w| format!("queue {:#x} at {}", q.id, self.w.describe(w)))).collect();
        format!("left out: {}; {}; parked: {}", self.w.left_line(), self.w.programs.line(), if parked.is_empty() { "none".into() } else { parked.join(", ") })
    }
}

enum Step {
    Parked,
    Ended,
}

enum Do {
    Next,
    Call(usize, bool),
    Park,
}

#[cfg(test)]
mod tests {
    use super::compare;

    #[test]
    fn waits_compare_as_the_command_processor() {
        assert!(compare(0, 1, 2));
        assert!(compare(3, 5, 5) && !compare(3, 5, 6));
        assert!(compare(5, 6, 5) && compare(5, 5, 5) && !compare(5, 4, 5));
        assert!(compare(1, 4, 5) && !compare(1, 5, 5));
        assert!(!compare(7, 1, 1));
    }
}
