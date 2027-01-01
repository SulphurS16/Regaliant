//! The engine's submissions carried out on the card (docs/native/PLAN.md section 3, docs/native/
//! WAITS.md): each submission's commands, as the engine recorded them (`tape::Snapshot`), walked in
//! order on one thread, which cuts them into pieces; a crew records those side by side (`record`), and
//! they are submitted in their order. Nothing is read back from the command buffers.
//!
//! The console runs each of its queues' lists in order and lets a list wait for a label that another
//! queue's list writes later (WAIT_REG_MEM; WAITS.md: five such waits a frame). Here a queue's walk
//! stops at a wait its label does not meet by then (by what the card has written, and what the work
//! recorded before it will write: `labels`), and the other queues go on; it resumes once a recorded
//! label write or the processor meets it.
//!
//! **Two of the card's queues** (`Under`): the engine's graphics queue goes to the first, its compute queues to one beside it, which
//! the card works on at the same time, as the console does. What one of them records comes after the other's work only where it
//! waited for a label that work writes: the piece under way there ends with the label, and the next one here begins behind it. In the
//! courtyard that happens some 20 times a frame, and a third of the compute work is of those queues. Where the device has one queue
//! everything goes there in the order recorded, so a label written by an earlier recording is there for every later one.
//!
//! What it carries out so far: registers, compute dispatches (direct and indirect), direct draws
//! into the engine's targets (passes begun when the targets change, ended before other work),
//! depth and stencil clears made by draws, label writes (WRITE_DATA, RELEASE_MEM, COPY_DATA),
//! copies and fills (DMA_DATA), cache actions and partial flushes as full barriers, waits, the
//! branch, flips; rect lists through a geometry stage of the translator's; indirect draws, one or
//! several to a command, their arguments and counts read by the card where the game's culling wrote
//! them.

use crate::images::Images;
use crate::programs::Programs;
use crate::quick::Map;
use crate::record::{Done, Effect, Finished, Part, Piece, Recorder, Shared, State, Words, label_place, next_round};
use crate::regs::Regs;
use crate::space::Space;
use crate::tape::{Op, Snapshot};
use gpu::{Access, Gpu, Queue as Side};
use parking_lot::Mutex;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::mpsc;

/// A flip the display took: its ticket, and the work that brings its picture to a window, behind everything of the frame.
pub struct Flip {
    pub ticket: u64,
    pub shown: Option<Shown>,
}

/// Recorded for the first queue; it begins behind a barrier and ends with one of its own.
pub struct Shown {
    pub work: gpu::Submission,
    /// Of the window's images it draws: one each.
    pub meets: gpu::Meets,
}

/// A picture between two of the engine's frames: what comes again of the first (`Host::repeats`), for a camera on its way to the second's.
pub struct Picture {
    /// Before its work: new contents for constants the card has a copy of, what the next frame needs put aside. Behind a barrier, and with one of
    /// its own at its end.
    pub first: gpu::Submission,
    /// New contents of the view's block, by the number of the pieces they are for (`Host::mark`), each in the same way.
    pub views: Vec<(u64, gpu::Submission)>,
    /// What brings it to a window, behind all of it; and after the last one what puts back what the next frame needs.
    pub shown: Option<Shown>,
    pub last: Option<gpu::Submission>,
    /// Told to `Host::flip_done` once it is done.
    pub ticket: u64,
    /// The port's own work among the frame's, made for this picture (`Comes::Anew`), and what it holds.
    pub own: Option<Behind>,
    /// Whether what comes again apart (`Again::Apart`) is among it: without, the picture keeps what the frame left of it.
    pub apart: bool,
}

/// Whether work of the game's comes again with a picture in between (`Host::repeats`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Again {
    #[default]
    No,
    Yes,
    /// It does where it is wanted (`Picture::apart`), in pieces of its own; the host sees each draw of it (`Host::apart`).
    Apart,
}

/// Work of the port's own between the game's (`Host::behind`), with the textures of the game's it uses.
pub struct Behind {
    pub work: gpu::Submission,
    pub held: Vec<Arc<crate::images::Tex>>,
    pub comes: Comes,
}

/// What becomes of such work in a picture in between.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Comes {
    /// It isn't done again.
    Never,
    /// The same recording once more (`gpu::Gpu::commands_again`).
    Again,
    /// Another in its place, made for the picture (`Picture::own`).
    Anew,
}

/// Commands of the port's own around a draw of the game's, in the game's terms (`Host::around`): those behind it leave the registers as
/// they were before.
#[derive(Default)]
pub struct Around {
    /// Work before all of it, behind a barrier.
    pub first: Option<Behind>,
    pub before: Option<Snapshot>,
    pub after: Option<Snapshot>,
}

/// Dispatches of this many groups, in rows, go over a whole picture (`Host::follows`, `depths::Twins::written`): 30x17 of 8x8 is half of a scene drawn at 480x270, the smallest there is (1280x720 at Ultra Performance, or a
/// render scale of 50 %).
///
/// (**Until 2027-01-02 it was 2048**, and the step that makes the scene's depth half as large has 2,040 groups where the scene is drawn at 960x540, as at 1920x1080 with Performance, and fewer below that. What it wrote was lost there:
/// effects at half size, which the engine draws so where they take the card long, stood before everything, bright and in blocks. Three players' cards, GitHub issues 100 and 103.)
const WIDE: u64 = 400;

/// Whether a dispatch may go over a whole picture (`WIDE`).
fn wide(groups: [u32; 3]) -> bool {
    groups[1] > 1 && groups[2] <= 1 && groups[0] as u64 * groups[1] as u64 >= WIDE
}

/// What the game's side gives the builder.
pub trait Host: Send + Sync {
    /// Reads the game's memory (false where it can't).
    fn read(&self, addr: u64, out: &mut [u32]) -> bool;
    /// What `read` says of the table at `addr` stays as it is for as long as `changes` says this number. None: it may change at any time.
    fn steady(&self, _addr: u64) -> Option<u64> {
        None
    }
    fn changes(&self) -> u64 {
        0
    }
    /// Whether the display takes the picture of the display buffer the words name (handle, index) now: a flip waits until it does.
    fn room(&self, _words: &[u32]) -> bool {
        true
    }
    /// A flip in a submission (the library's words: handle, index, mode, argument): reserved in the
    /// display's queue now. What it shows is all recorded so far.
    fn flip(&self, words: &[u32]) -> Option<Flip>;
    /// Whether the port has work of its own behind the dispatches of `program` (asked for those that go over a whole picture).
    /// Whether a label written here tells the game that a frame is over and its memory free (while pictures come between frames: `Host::between`).
    /// It is written once those after that frame are done, for they are drawn from what the frame left. The card's own waits for it go on as before.
    fn ends_frame(&self, _addr: u64) -> bool {
        false
    }
    /// Whether the card's own clock is wanted where the game has it written to `addr`, and by which name (`stamped`).
    fn stamp(&self, _addr: u64) -> Option<u32> {
        None
    }
    /// The card came to the stamp of that name, all before it done: its clock, in nanoseconds.
    fn stamped(&self, _which: u32, _ns: u64) {}
    fn follows(&self, _program: u64) -> bool {
        false
    }
    /// That work, recorded now, behind the dispatch just gone through with these registers, in the same queue; `tag`: its submission's
    /// (`Snapshot::tag`); `drawn`: the colour and depth targets last drawn into together, the newest at the end. Everything before it
    /// ended behind a barrier, and so has it to.
    fn behind(&self, _regs: &Regs, _tag: u64, _drawn: &[(u64, u64)]) -> Option<Behind> {
        None
    }
    /// The stretch of counts for draws that `addr` lies in (from, bytes), where the card's second queue writes them. (On cards without `gpu::Caps::across` the first makes a copy for itself.)
    fn counts(&self, _addr: u64) -> Option<(u64, u64)> {
        None
    }
    /// Whether the port has something to put around draws of four corners with the pixel program at `pixel`.
    fn wraps(&self, _pixel: u64) -> bool {
        false
    }
    /// What it puts around this one, whose registers these are; `op` and `words` draw it.
    fn around(&self, _regs: &Regs, _op: Op, _words: &[u32]) -> Option<Around> {
        None
    }
    /// The picture in between with this ticket was put together: from so many pieces, the view's block put before them so many times, so many that read another one.
    fn put_together(&self, _ticket: u64, _pieces: usize, _views: usize, _strange: usize) {}
    /// Whether what comes from here on may be done again, for pictures between this frame and the next (asked at every flip): then each
    /// piece holds only work that comes again (`repeats`) or only work that doesn't.
    fn between(&self) -> bool {
        false
    }
    /// Whether this work comes again with a picture in between: what depends on where the camera stands, and nothing that goes on with the
    /// game's time. A draw or dispatch with its registers (asked once for draws into the same targets), a clear, a copy, a report. `next`: the
    /// program of the dispatch after this one in a compute queue's list, where it is near (a small copy may be for it). `late`: it is of a frame flipped already (a compute
    /// queue's work may wait for something until then), and comes again with that one's pictures or with none.
    fn repeats(&self, _queue: u32, _regs: &Regs, _op: Op, _words: &[u32], _late: bool, _next: &dyn Fn() -> Option<u64>) -> Again {
        Again::No
    }
    /// A draw of `Again::Apart`, before it is recorded; `tag`: its submission's. Whether the host changed something it reads in the memory the game wrote for it.
    fn apart(&self, _queue: u32, _regs: &Regs, _op: Op, _words: &[u32], _tag: u64) -> bool {
        false
    }
    /// Without pictures in between: whether the host looks at the first queue's draws and what clears a colour target (asked at every flip); one of them, as `apart`; the frame is over.
    fn looks(&self) -> bool {
        false
    }
    fn looked_at(&self, _regs: &Regs, _op: Op, _words: &[u32], _tag: u64) -> bool {
        false
    }
    fn looked_through(&self, _tag: u64) {}
    /// Where the programs that move particles note how far each goes, for the pictures after the frame (`rdna::translate::notes`: its words). None: they don't.
    fn notes(&self) -> Option<[u32; rdna::translate::notes::WORDS as usize]> {
        None
    }
    /// Whether the host wants to see every draw that comes again with this vertex program (`watched`).
    fn watches(&self, _program: u64) -> bool {
        false
    }
    fn watched(&self, _queue: u32, _regs: &Regs) {}
    /// What comes again stays after the flip, for `Stepper::again` (a tool's).
    fn stays(&self) -> bool {
        false
    }
    /// Which contents of the view's block the work of `queue` that comes again reads now (`Picture::views`; 0: none of its own).
    fn mark(&self, _queue: u32) -> u64 {
        0
    }
    /// At a flip whose frame was recorded for it: how many pictures are to come between it and the next one's; `tag`: its submission's.
    fn pictures(&self, _tag: u64) -> usize {
        0
    }
    /// Those pictures, as soon as it is known where the camera goes on to (None: not yet, `waited` since they were asked for; at
    /// `Duration::MAX` it is now or never). `next`: which of the lists the next frame begins with went to the card (`early`), the graphics queue's, a compute queue's; nothing else of it does
    /// before them. Fewer than asked for, or none, will do.
    fn made(&self, _waited: std::time::Duration, _next: [bool; 2]) -> Option<Vec<Picture>> {
        Some(Vec::new())
    }
    /// So long pictures wait for what the next frame begins with (`early`).
    fn patience(&self) -> std::time::Duration {
        std::time::Duration::from_millis(4)
    }
    /// With pictures asked for: whether the submission that comes next in `queue`, the first there of the frame after them, goes to the card before them, because it says where
    /// that frame's things and figures are. `runs`: its dispatches.
    fn early(&self, _queue: u32, _runs: &[Run]) -> bool {
        false
    }
    /// Whether a compute queue's is to be expected: the frame before had one itself.
    fn second(&self) -> bool {
        false
    }
    /// Work of the port's own in front of such a submission of `queue`, in the same of the card's queues (`on`), behind a barrier and with one at its end.
    fn before(&self, _queue: u32, _on: Side) -> Option<Behind> {
        None
    }
    /// The flip with this ticket is of frame `frame` (`tape::Snapshot::frame`).
    fn flipped(&self, _frame: u64, _ticket: u64) {}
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
    /// How many threads record (None: as many as suit the processor).
    fn crew(&self) -> Option<usize> {
        None
    }
    /// The builder's and the recorders' threads say so before each piece of a frame: the system may let them go before others.
    fn on_a_frame(&self) {}
    /// Programs whose words and translation are written out as they are made, and the folder
    /// (diagnosis: the game's code, so the run's folder, never published).
    fn dump(&self) -> (Vec<u64>, Option<std::path::PathBuf>) {
        (Vec::new(), None)
    }
    /// Who says how much memory the system has left, in MiB (`Programs::memory`).
    fn memory_left(&self) -> Option<fn() -> u64> {
        None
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

/// One of `Counts` goes up. (Of those only the builder's thread writes: no other's word has to be waited for.)
fn up(a: &AtomicU64, n: u64) {
    a.store(a.load(Relaxed) + n, Relaxed);
}

/// What a dispatch leaves for the processor in the results' memory (`Space::results`): `bytes` from `at` on, both multiples of
/// 16, as one word (`tape::Op::Dispatch`); fewer than `LEAVES_MOST`.
pub fn leaves(at: u64, bytes: u64) -> u32 {
    (at / 16) as u32 | ((bytes / 16) as u32) << 20
}
pub const LEAVES_MOST: u64 = 16 << 12;

/// So many draws more are looked at for where their tables lie: 256-byte places in the game's memory, and how many draws read
/// through each (diagnosis; the runtime's control command `tables`).
pub static LOOK: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
pub static SEEN: Mutex<BTreeMap<u64, u32>> = Mutex::new(BTreeMap::new());

/// No draw and no dispatch is recorded while this is on, labels and flips go on (diagnosis: how fast the engine itself goes).
pub static NULL: AtomicBool = AtomicBool::new(false);

/// So many draws and dispatches make a piece for the crew (`record`): some half a millisecond of one thread. A pass that begins
/// past the half of that begins the next piece: a pass cut in two costs the card a little.
const PIECE: usize = 400;

/// For so many frames in a row what is held may have to go first (`Walker::let_go`) until nothing is held any more.
const LET_GO: u32 = 3;

/// Counts for the status report.
#[derive(Default)]
pub struct Counts {
    pub submissions: AtomicU64,
    pub commands: AtomicU64,
    pub dispatches: AtomicU64,
    pub indirect: AtomicU64,
    /// Copies the first queue made of counts for its draws (`record::Recorder::fetched`).
    pub fetched: AtomicU64,
    pub fetched_bytes: AtomicU64,
    pub draws: AtomicU64,
    pub drawn: AtomicU64,
    pub labels: AtomicU64,
    pub waits: AtomicU64,
    pub waits_parked: AtomicU64,
    /// Submissions of a later frame that waited for the pictures after one before it (`Walker::held`).
    pub held: AtomicU64,
    /// Waits met by a label the processor wrote.
    pub waits_ours: AtomicU64,
    /// Labels asked for whose piece the card was through with before that was noted.
    pub stale: [AtomicU64; 1],
    /// Waits of one of the card's queues for work of the other.
    pub across: AtomicU64,
    pub barriers: AtomicU64,
    /// Those that show the processor what the card wrote, before a label.
    pub told: AtomicU64,
    /// Barriers that show what was written to those who read arguments; passes begun again for one.
    pub shown: AtomicU64,
    pub again: AtomicU64,
    pub copies: AtomicU64,
    /// Dispatches that do many of the game's (`Program::many`).
    pub jobs: AtomicU64,
    /// States of draws worked out (`Recorder::ready`).
    pub states: AtomicU64,
    pub flips: AtomicU64,
    /// Clears of targets the engine asked for (`tape::CLEAR_COLOR`, `CLEAR_DEPTH`).
    pub clears: AtomicU64,
    /// Reports of the LOD statistics written.
    pub reports: AtomicU64,
    pub skipped: AtomicU64,
    pub gaps: AtomicU64,
    pub card_submissions: AtomicU64,
    /// Nanoseconds the builder's own thread had something to do, all threads recorded, and the card worked on what was submitted.
    pub busy: AtomicU64,
    pub recorded: AtomicU64,
    pub card: AtomicU64,
    /// Pictures in between, and what the card worked on them (not in `card`).
    pub pictures: AtomicU64,
    pub between: AtomicU64,
}

/// What comes to the builder: a submission of a queue, or (None) that something it may wait for happened.
type Come = Option<(u32, Snapshot)>;

pub struct Builder {
    tx: Mutex<mpsc::Sender<Come>>,
    pub counts: Arc<Counts>,
    pub programs: Arc<Programs>,
    shared: Arc<Shared>,
    /// The queues' walks parked at waits, for the status report: (queue, what it waits for).
    parked: Arc<Mutex<Vec<(u32, Wait)>>>,
}

/// How many threads record: half of the processor's, the game's own jobs want the others. (`Host::switch("alone")`, and
/// whatever looks at commands one by one: none. A third until 2026-12-28: as on 8 threads two of them took 23 ms of a frame in
/// 1-1, longer than anything else, and four 9 frames a second more. On 12 four, six and eight are level.)
fn hands(host: &Arc<dyn Host>) -> usize {
    if host.switch("alone") || host.switch("split") || host.trace() > 0 || host.frame().is_some() || !host.watch().is_empty() || !host.dump().0.is_empty() {
        return 0;
    }
    host.crew().unwrap_or_else(|| (gpu::processors() / 2).clamp(2, 8))
}

/// `AGC_LABELS=1` (tests): the kinds of labels the game writes (`record::label_kinds`).
pub fn label_kinds() -> String {
    crate::record::label_kinds()
}

impl Builder {
    /// Starts the builder's thread, its crew and its completion thread.
    pub fn start(host: Arc<dyn Host>, space: &'static Space, images: &'static Images) -> Result<Arc<Builder>, String> {
        let gpu = space.gpu();
        let (tx, rx) = mpsc::channel::<Come>();
        let [(tx_main, rx_main), (tx_beside, rx_beside)] = [mpsc::channel::<Done>(), mpsc::channel::<Done>()];
        let crew = hands(&host);
        let (mut w, record) = Walker::new(host.clone(), space, images, [tx_main, tx_beside], crew)?;
        let (counts, programs, parked, shared) = (w.counts.clone(), w.programs.clone(), w.parked.clone(), w.shared.clone());
        host.say(0, &format!("render: {} threads record beside the builder's", w.crew));
        shared.clock.store(true, Relaxed);
        std::thread::Builder::new().name("render-build".into()).stack_size(16 << 20).spawn(move || w.run(rx)).map_err(|e| e.to_string())?;
        // (A thread for each queue: what ends in one is told while the other works on.)
        let covered = Arc::new(Mutex::new(0u64));
        for done_rx in [Some(rx_main), gpu.caps.beside.then_some(rx_beside)].into_iter().flatten() {
            let (h, count, share, covered) = (host.clone(), counts.clone(), shared.clone(), covered.clone());
            let run = move || {
                // What the card is at, what the submission it isn't through with holds, and the loop watchdog's record: a program stopped there names itself.
                let tell = |d: &Done, how: &str| {
                    let (n, l) = d.said(48, false);
                    let mut s = format!("render: the card {how} at submission {} of its {:?} queue, which holds {n} commands", d.submission, d.queue);
                    for (q, came, through, done) in gpu.came_to() {
                        let of = |m: u32| d.marked(m).unwrap_or_else(|| if m == 0 { "nothing".into() } else { format!("command {} of piece ..{:#x}, not of this submission", m & 0xF_FFFF, m >> 20) });
                        s += &format!("\n    its {q:?} queue: done with submission {done}, came to {}; through with {}", of(came), of(through));
                    }
                    // (Those around the last one the card got through, where that is known: what stopped it is among the next few. Until 2026-12-31 the first 48 were told all the same, of some 2,000.)
                    let here = gpu.came_to().into_iter().find(|x| x.0 == d.queue).and_then(|x| d.around(x.2, 4, 72)).filter(|x| !x.0.is_empty());
                    match &here {
                        Some((l, programs)) => {
                            l.iter().for_each(|(k, d)| s += &format!("\n    {k}: {d}"));
                            // (By name too: where a program lies is another place in every session.)
                            let named = |a: u64| {
                                let mut w = vec![0; h.readable_dwords(a).min(crate::programs::MOST_DWORDS)];
                                h.read(a, &mut w);
                                let end = rdna::decode_program(&w).ok().and_then(|v| v.last().map(|l| (l.pc / 4 + l.len as u32) as usize)).unwrap_or(0);
                                format!("{a:#x} {:016x}", (crate::programs::digest_of(&w[..end.min(w.len())]) >> 64) as u64)
                            };
                            s += &format!("\n    these programs: {}", programs.iter().map(|&a| named(a)).collect::<Vec<_>>().join(", "));
                        }
                        None => {
                            l.iter().enumerate().for_each(|(k, d)| s += &format!("\n    {k}: {d}"));
                            if n > 48 {
                                s += &format!("\n    ({} more)", n - 48);
                            }
                        }
                    }
                    // SAFETY: the record's buffer is mapped and lives as long as the builder; the card may write it.
                    let r: Vec<u32> = (0..rdna::translate::WATCHDOG_DWORDS as usize).map(|k| unsafe { std::ptr::read_volatile((record as *const u32).add(k)) }).collect();
                    if r[0] != 0 {
                        s += &format!("\n    the loop watchdog stopped {} invocations, the last of the program at {:#x}, its SGPRs {:x?}", r[0], r[1] as u64 | (r[2] as u64) << 32, &r[rdna::translate::WATCHDOG_SGPRS_AT as usize..]);
                    }
                    h.say(2, &s);
                };
                let (mut told, mut stood) = (0, 0);
                let mut asked = std::env::var("AGC_TELL").ok().and_then(|v| v.trim().parse::<u64>().ok());
                let later = std::env::var("AGC_LATE").ok().and_then(|v| v.trim().parse::<u64>().ok()).map(|us| {
                    let (tx, rx) = mpsc::channel::<(std::time::Instant, Vec<u64>)>();
                    let share = share.clone();
                    std::thread::spawn(move || {
                        while let Ok((t, l)) = rx.recv() {
                            std::thread::sleep((t + std::time::Duration::from_micros(us)).saturating_duration_since(std::time::Instant::now()));
                            share.ended(&l);
                        }
                    });
                    tx
                });
                while let Ok(d) = done_rx.recv() {
                    // (`AGC_TELL=<n>`, tests: what would be said if the card were lost now, once, in the first submission of the drawing queue from the nth on that isn't over yet.)
                    if asked.is_some_and(|n| d.queue == Side::Main && d.submission >= n && !gpu.done_within(d.queue, d.submission, 0)) {
                        asked = None;
                        tell(&d, "is asked");
                    }
                    // (**A card that stands still says where before the system takes it away**, which it does after two seconds or ten and then nobody can ask it any more: 2026-12-26.)
                    if stood < 4 && !gpu.done_within(d.queue, d.submission, STANDS) {
                        stood += 1;
                        tell(&d, "has stood still for some seconds");
                    }
                    if !gpu.wait_on(d.queue, d.submission) && told < 3 {
                        told += 1;
                        tell(&d, "stopped answering");
                        LOSS_TOLD.store(true, Relaxed);
                    }
                    // (`AGC_LATE=<us>`, tests: the second queue's ends are noted that much later, as on a PC with no time for it.)
                    match &later {
                        Some(l) if d.queue == Side::Beside => drop(l.send((std::time::Instant::now(), d.pieces.clone()))),
                        _ => share.ended(&d.pieces),
                    }
                    let stamps: Vec<_> = {
                        let mut g = share.stamps.lock();
                        let (here, rest) = g.drain(..).partition(|s| d.pieces.contains(&s.0));
                        *g = rest;
                        here
                    };
                    for (_, which, q) in stamps {
                        match gpu.answer(gpu::Query::Time, q) {
                            Some(t) => h.stamped(which, (t as f64 * gpu.caps.timestamps_ns) as u64),
                            None => gpu.forget(gpu::Query::Time, q),
                        }
                    }
                    for &t in &d.tickets {
                        h.flip_done(t);
                    }
                    for (k, &(a, b)) in d.spans.iter().enumerate() {
                        if let (Some(a), Some(b)) = (gpu.answer(gpu::Query::Time, a), gpu.answer(gpu::Query::Time, b)) {
                            traced(&d, d.spanned.get(k).copied().unwrap_or(k), [a, b], gpu);
                            // (What both queues worked on at once counts once.)
                            let mut to = covered.lock();
                            count.card.fetch_add((b.saturating_sub(a.max(*to)) as f64 * gpu.caps.timestamps_ns) as u64, Relaxed);
                            *to = b.max(*to);
                        }
                    }
                    for &(a, b) in &d.between {
                        if let (Some(a), Some(b)) = (gpu.answer(gpu::Query::Time, a), gpu.answer(gpu::Query::Time, b)) {
                            count.pictures.fetch_add(1, Relaxed);
                            let ns = b.saturating_sub(a) as f64 * gpu.caps.timestamps_ns;
                            count.between.fetch_add(ns as u64, Relaxed);
                            let mut l = BETWEEN.lock();
                            if l.len() < 4096 {
                                l.push((ns / 1e6) as f32);
                            }
                        }
                    }
                    drop(d);
                    gpu.collect();
                    space.collect();
                }
            };
            std::thread::Builder::new().name("render-done".into()).spawn(run).map_err(|e| e.to_string())?;
        }
        Ok(Arc::new(Builder { tx: Mutex::new(tx), counts, programs, shared, parked }))
    }

    /// A submission of queue `queue`, its commands as they were when it was submitted.
    pub fn submit(&self, queue: u32, snap: Snapshot) {
        self.counts.submissions.fetch_add(1, Relaxed);
        // (Counted in the order they are taken; what the game wrote for it is there by now.)
        let tx = self.tx.lock();
        self.shared.came.fetch_add(1, Release);
        let _ = tx.send(Some((queue, snap)));
    }

    /// The display took a frame, or gave one back: what waits for that is looked at now.
    pub fn look(&self) {
        let _ = self.tx.lock().send(None);
    }

    /// Microseconds spent making pipelines so far: more than before means new ones were made.
    pub fn making(&self) -> u64 {
        self.programs.counts[3].load(Relaxed)
    }

    pub fn line(&self) -> String {
        let c = &self.counts;
        let l = |a: &AtomicU64| a.load(Relaxed);
        let mut s = format!(
            "{} submissions ({} on the card, {} held for pictures in between), {} commands: {} dispatches ({} indirect; small ones as {} together), {} draws ({} drawn; {} times a state for them worked out), {} label writes, {} waits ({} parked, {} across the card's queues, {} met by the processor, {} labels known late), {} barriers ({} of them for the processor, {} more for arguments, {} passes begun again for one, {} copies of draws' counts, {} KiB), {} copies, {} clears, {} LOD reports, {} flips, {} commands left out, {} dwords of command buffers without kept commands; {}",
            l(&c.submissions),
            l(&c.card_submissions),
            l(&c.held),
            l(&c.commands),
            l(&c.dispatches),
            l(&c.indirect),
            l(&c.jobs),
            l(&c.draws),
            l(&c.drawn),
            l(&c.states),
            l(&c.labels),
            l(&c.waits),
            l(&c.waits_parked),
            l(&c.across),
            l(&c.waits_ours),
            l(&c.stale[0]),
            l(&c.barriers),
            l(&c.told),
            l(&c.shown),
            l(&c.again),
            l(&c.fetched),
            l(&c.fetched_bytes) >> 10,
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
            s += &format!("; parked now: {}", p.iter().map(|(q, w)| format!("queue {q:#x} at {w:x?}")).collect::<Vec<_>>().join(", "));
        }
        s
    }
}

impl Walker {
    /// A builder at rest with `crew` threads to record (0: its own does), what is submitted told to `done`; and where the loop
    /// watchdog's record lies.
    fn new(host: Arc<dyn Host>, space: &'static Space, images: &'static Images, done: [mpsc::Sender<Done>; 2], crew: usize) -> Result<(Walker, usize), String> {
        let gpu = space.gpu();
        let counts = Arc::new(Counts::default());
        let programs = Arc::new(Programs::new(gpu, space.windows().is_some(), host.dump()));
        if let Some(f) = host.memory_left() {
            programs.memory(f);
        }
        if let Some((path, threads)) = host.store() {
            programs.warm(&path, threads);
        }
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
        // (The global data share holds zeros at first.)
        let mut c = gpu.commands()?;
        c.fill_buffer(&gds, 0, rdna::translate::GDS_BYTES as u64, 0);
        c.buffers(Access::CopyTo, Access::All);
        c.barriers();
        gpu.submit(vec![c.finish()], &[], None)?;
        // (The watchdog's record, read by the completion thread too: the buffer lives as long as the builder.)
        let record = watchdog.ptr() as usize;
        let shared = Shared::new(host.clone(), space, images, programs.clone(), counts.clone(), done)?;
        let crew = shared.crew(crew);
        let split = host.switch("split");
        let here = (crew == 0).then(|| {
            let mut r = Recorder::new(shared.clone());
            r.trace = host.trace();
            r.watch = host.watch().into_iter().map(|(s, r)| (match s { 0 => crate::tape::Space::Sh, 1 => crate::tape::Space::Context, _ => crate::tape::Space::Uconfig }, r)).collect();
            r.say_frame(host.frame());
            Box::new(r)
        });
        let w = Walker {
            gpu,
            host: host.clone(),
            space,
            images,
            ahead: Self::ahead(&host, space, &programs),
            programs,
            counts,
            shared,
            crew,
            here,
            most: if split { 1 } else if crew == 0 { usize::MAX } else { PIECE },
            under: Default::default(),
            given: 0,
            drawn: Vec::new(),
            twins: crate::depths::Twins::new(gpu, host.switch("lostdepths")),
            round: 0,
            taken: 0,
            looks: false,
            wrote: false,
            parked: Arc::default(),
            queues: Vec::new(),
            labels: Map::default(),
            waited_at: 0,
            turn: 1,
            _gds: gds,
            _formats: formats,
            watchdog,
            watchdog_seen: 0,
            keep_due: None,
            between: false,
            frame: (0, 0),
            due: None,
            ended: None,
            late: Vec::new(),
            unsaid: false,
            flipping: VecDeque::new(),
            still: None,
            let_go: 0,
        };
        Ok((w, record))
    }
}

impl Drop for Walker {
    fn drop(&mut self) {
        self.shared.end();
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
    /// The display takes a picture (`Host::room`; handle, index).
    Room([u32; 2]),
}

#[derive(Default)]
struct Queue {
    state: Box<State>,
    pending: VecDeque<(Arc<Snapshot>, u64)>,
    walk: Option<Walk>,
    /// The submission of the game's its walk is in, counted as they are begun, and as they came.
    turn: u64,
    came: u64,
    parked: Option<Wait>,
    /// What it has next was held (`Walker::held`).
    waited: bool,
    /// Whether a submission goes before the pictures after the frame before it (`Host::early`), by when it came; the one under way does, and in the card's first queue whichever it is.
    early: std::cell::Cell<(u64, bool)>,
    first: bool,
    /// The targets its last draw went into, and whether such draws come again (`Host::repeats`).
    into: [u32; 3],
    repeats: Again,
    /// Its last vertex program, and whether the host watches that one's draws.
    watched: (u64, bool),
}

/// What is gone through and not cut yet, for one of the card's queues.
#[derive(Default)]
struct Under {
    /// Its parts, how many draws and dispatches, the targets of its last draw (as the registers name them); whether it writes
    /// labels or copies.
    parts: Vec<Part>,
    work: usize,
    targets: [u32; 3],
    writes: bool,
    /// Its number (0: nothing begun), the piece before it in this queue, the one of the other it comes after.
    number: u64,
    before: u64,
    after: u64,
    /// All before it ended behind a barrier.
    clean: bool,
    /// The host wrote into the game's memory for it: that is looked for once more as it goes to the card.
    wrote: bool,
    /// Which lanes measure what textures need where it begins (`Piece::round`).
    round: u32,
    /// Its flips.
    tickets: Vec<u64>,
    /// `Piece::again`, `Piece::came`, `Piece::mark`; None: nothing in it was asked for yet (`Host::repeats`).
    kind: Option<(Again, u64, u64)>,
    /// (`TRACE`.) The labels that made it come after pieces of the other queue: where, which piece, for which of the game's queues.
    whys: Vec<(u64, u64, u32)>,
}

struct Walker {
    gpu: &'static Gpu,
    host: Arc<dyn Host>,
    space: &'static Space,
    images: &'static Images,
    programs: Arc<Programs>,
    counts: Arc<Counts>,
    shared: Arc<Shared>,
    /// The threads that record; none: `here` does.
    crew: usize,
    here: Option<Box<Recorder>>,
    /// Draws and dispatches in a piece at most.
    most: usize,
    /// The pieces under way, by the card's queue.
    under: [Under; 2],
    /// The last number given to one.
    given: u64,
    /// The colour and depth targets last drawn into together (`Host::behind`).
    drawn: Vec<(u64, u64)>,
    /// Depth targets that programs write.
    twins: crate::depths::Twins,
    /// Which lanes measure what textures need now.
    round: u32,
    /// Submissions of the game's taken.
    taken: u64,
    parked: Arc<Mutex<Vec<(u32, Wait)>>>,
    queues: Vec<Queue>,
    /// Labels the recorded work writes, by dword address: the value (None: not known until it is done, a copy), the piece that
    /// writes it, its queue.
    labels: Map<u64, (Option<u32>, u64, usize)>,
    /// The label the last wait for a piece of the other queue was for (`TRACE`).
    waited_at: u64,
    /// The game's submissions begun, counted.
    turn: u64,
    _gds: gpu::Buffer,
    _formats: gpu::Buffer,
    watchdog: gpu::Buffer,
    watchdog_seen: u32,
    /// Frames to keep from the flip that just went by (`Host::keep`): the folder, how many flips.
    keep_due: Option<(std::path::PathBuf, u64)>,
    /// Compute programs of submissions taken and not reached yet, made by threads of their own (`look_ahead`).
    ahead: Option<mpsc::Sender<Arc<Snapshot>>>,
    /// `Host::looks`; the command at hand made the host write (`Under::wrote`).
    looks: bool,
    wrote: bool,
    /// `Host::between`, for what is gone through now; the last frame, the game's submissions behind the first up to the second.
    between: bool,
    frame: (u64, u64),
    /// Pictures after it on their way (`Host::made`).
    due: Option<Due>,
    /// The end of a frame that isn't said yet (`Host::ends_frame`): the queue, the label's address and value. And those said later than the card's own
    /// waits take them for: the address, the value, the piece that writes it (u64::MAX: none yet).
    ended: Option<(usize, u64, Words)>,
    late: Vec<(u64, u32, u64)>,
    /// `ended` is to be said before the next command.
    unsaid: bool,
    /// The game's submissions that flip and aren't gone through that far yet, as they came: with pictures in between what came after one waits for it
    /// (`held`). Since when nothing went on while something waits so, and for how many frames in a row it was let go.
    flipping: VecDeque<u64>,
    still: Option<std::time::Instant>,
    let_go: u32,
}

/// Pictures in between that were asked for and aren't made yet.
struct Due {
    /// How many; their pieces' numbers once they have their places (none yet: what the next frame begins with may go before them), and the one before them in the first queue.
    n: usize,
    numbers: Vec<u64>,
    before: u64,
    /// Which of the next frame's submissions went before them, by when they came (0: none): the graphics queue's, a compute queue's.
    next: [u64; 2],
    /// The end of their frame, not said yet.
    ended: Option<(u64, Words)>,
    /// The last piece of the other queue that was given out without waiting for anything after them: they come after it. False: one has
    /// waited since.
    after: u64,
    open: bool,
    frame: (u64, u64),
    since: std::time::Instant,
    /// The end of their frame, said behind them: its piece's number, the label's address and value.
    end: Option<(u64, u64, Words)>,
}

/// A dispatch of a submission that wasn't recorded yet (`Host::early`): its program, the first of its user data, its groups along the first axis (0: known to the card alone).
pub struct Run {
    pub program: u64,
    pub user: [u32; 16],
    pub groups: u32,
}

/// The dispatches of a submission's lists: their programs and the first of their user data. (Each list binds its programs itself.)
fn runs(s: &Snapshot) -> Vec<Run> {
    let mut out = Vec::new();
    let mut regs = Box::new(Regs::default());
    for l in &s.lists {
        for (e, w) in l.iter() {
            match e.op {
                Op::Set { space: crate::tape::Space::Sh, reg, .. } => regs.set(crate::tape::Space::Sh, reg, w),
                Op::Pairs { space: crate::tape::Space::Sh, n, .. } => regs.pairs(crate::tape::Space::Sh, &w[..(2 * n as usize).min(w.len())]),
                Op::Regs { space: crate::tape::Space::Sh, .. } => regs.pairs(crate::tape::Space::Sh, w),
                Op::Dispatch { .. } | Op::DispatchIndirect { .. } => {
                    let r = regs.compute();
                    out.push(Run { program: r.address, user: r.user, groups: if let Op::Dispatch { groups, .. } = e.op { groups[0] } else { 0 } });
                }
                _ => {}
            }
        }
    }
    out
}

/// A compute program a submission names: its address, COMPUTE_PGM_RSRC2, its group's threads, how many
/// dwords may be read there.
type Wanted = (u64, u32, [u32; 3], usize);

/// The program of the first dispatch from entry `at` of a list on, if it isn't far.
fn next_program(l: &crate::tape::List, at: usize) -> Option<u64> {
    use crate::regs::sh::COMPUTE_PGM_LO;
    use crate::tape::Space::Sh;
    let (mut lo, mut hi) = (None, None);
    for (e, w) in l.iter().skip(at).take(96) {
        match e.op {
            Op::Set { space: Sh, reg, .. } => {
                let of = |r: u32| r.checked_sub(reg).and_then(|k| w.get(k as usize)).copied();
                (lo, hi) = (of(COMPUTE_PGM_LO).or(lo), of(COMPUTE_PGM_LO + 1).or(hi));
            }
            Op::Pairs { space: Sh, .. } | Op::Regs { space: Sh, .. } => {
                let of = |r: u32| w.chunks_exact(2).rev().find(|p| p[0] == r).map(|p| p[1]);
                (lo, hi) = (of(COMPUTE_PGM_LO).or(lo), of(COMPUTE_PGM_LO + 1).or(hi));
            }
            Op::Dispatch { .. } | Op::DispatchIndirect { .. } => return lo.map(|lo| (lo as u64) << 8 | (hi.unwrap_or(0) as u64 & 0xFF) << 40),
            Op::Call { .. } => return None,
            _ => {}
        }
    }
    None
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
    fn run(&mut self, rx: mpsc::Receiver<Come>) {
        let mut idle_since: Option<std::time::Instant> = None;
        let mut last_line = std::time::Instant::now();
        let mut before = [0u64; 4];
        loop {
            // New submissions: wait for one while nothing can go on, but look at parked waits every
            // millisecond (the processor may meet them).
            self.shared.host.on_a_frame();
            let parked_only = self.queues.iter().enumerate().all(|(i, q)| q.walk.is_none() && (q.pending.is_empty() || self.held(i)) || q.parked.is_some());
            let first = if parked_only {
                match rx.recv_timeout(std::time::Duration::from_millis(1)) {
                    Ok(x) => x,
                    Err(mpsc::RecvTimeoutError::Timeout) => None,
                    Err(mpsc::RecvTimeoutError::Disconnected) => return,
                }
            } else {
                rx.try_recv().ok().flatten()
            };
            for (q, s) in first.into_iter().chain(std::iter::from_fn(|| rx.try_recv().ok()).flatten()) {
                self.take(q, Arc::new(s));
            }
            self.pictures(false);
            let from = std::time::Instant::now();
            let any = self.drain();
            if any {
                up(&self.counts.busy, from.elapsed().as_nanos() as u64);
            }
            self.let_go(any);
            if let Some((dir, flips)) = self.keep_due.take() {
                self.keep_frames(&rx, dir, flips);
            }
            // (Parked walks that stay parked a long time: said once, with the labels' values.)
            let all_parked = !self.queues.is_empty() && self.queues.iter().all(|q| q.parked.is_some() || (q.walk.is_none() && q.pending.is_empty())) && self.queues.iter().any(|q| q.parked.is_some());
            if all_parked && !any {
                let t = *idle_since.get_or_insert_with(std::time::Instant::now);
                if t.elapsed() > std::time::Duration::from_secs(2) {
                    let l: Vec<String> = self.queues.iter().filter_map(|q| q.parked.map(|w| format!("queue {:#x} at {}", q.state.id, self.describe(w)))).collect();
                    self.once("stuck", 1, &format!("render: every queue's walk is parked for 2 s: {}", l.join(", ")));
                    idle_since = Some(std::time::Instant::now());
                }
            } else {
                idle_since = None;
            }
            if let Some(r) = &mut self.here {
                r.refresh();
            }
            self.check_watchdog();
            if last_line.elapsed() > std::time::Duration::from_secs(5) {
                let s = last_line.elapsed().as_secs_f64();
                last_line = std::time::Instant::now();
                let now = [&self.counts.flips, &self.counts.busy, &self.counts.card, &self.counts.recorded].map(|a| a.load(Relaxed));
                let of = |k: usize| (now[k] - before[k]) as f64 / 1e6 / (now[0] - before[0]).max(1) as f64;
                let pace = format!("{:.1} flips a second since the last line, the builder at work for {:.1} ms of each, the card for {:.1} ms, {:.1} ms of recording on {} threads", (now[0] - before[0]) as f64 / s, of(1), of(2), of(3), self.crew.max(1));
                before = now;
                let parked: Vec<String> = self.queues.iter().filter_map(|q| q.parked.map(|w| format!("queue {:#x} at {}", q.state.id, self.describe(w)))).collect();
                let c = &self.counts;
                self.host.say(
                    0,
                    &format!(
                        "render: {pace}; work so far: {} submissions, {} dispatches, {} draws ({} drawn; left out: {}), {} label writes, {} waits ({} parked), {} flips, {} commands left out; {} queues; {}{}",
                        c.submissions.load(Relaxed),
                        c.dispatches.load(Relaxed),
                        c.draws.load(Relaxed),
                        c.drawn.load(Relaxed),
                        self.shared.left_line(),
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
    /// wait), and what was cut from it recorded; whether any went on.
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
        // (What comes next begins with a wait or a cache's drop: the barrier it asks for is made here.)
        self.cut(0, true);
        self.cut(1, true);
        any
    }

    /// Everything cut so far is recorded and submitted.
    fn rest(&mut self) {
        self.pictures(true);
        self.shared.rest(self.given);
    }

    /// The card's queue the game's queue `i` goes to.
    fn side(&self, i: usize) -> usize {
        (self.gpu.caps.beside && self.queues[i].state.id != crate::tape::GRAPHICS && !self.queues[i].first) as usize
    }

    /// The piece under way for the card's queue `k`, begun if none is.
    fn under(&mut self, k: usize) -> &mut Under {
        let u = &mut self.under[k];
        if u.number == 0 {
            self.given += 1;
            (u.number, u.round) = (self.given, self.round);
        }
        u
    }

    /// The piece under way for the card's queue `k` goes to be recorded. `closes`: it ends behind a barrier.
    fn cut(&mut self, k: usize, closes: bool) {
        if self.under[k].number == 0 {
            return;
        }
        let u = std::mem::take(&mut self.under[k]);
        self.under[k] = Under { before: u.number, clean: closes, targets: u.targets, ..Default::default() };
        let queue = if k == 0 { Side::Main } else { Side::Beside };
        if self.between && u.work > 0 && u.kind.is_none() {
            self.once("kind", 1, "render: work that nobody asked about: if it belongs to the picture, pictures in between go without it");
        }
        let (again, came, mark) = u.kind.unwrap_or_default();
        if let Some(t) = TRACE.lock().as_mut() {
            // (A piece: its number, the card's queue, the piece before it there, the one of the other it comes after, how much is in it, whether it ends behind a barrier | which of the game's
            // queues' lists | the labels that made it wait.)
            let mut of: Vec<String> = u.parts.iter().map(|p| format!("{:#x}:{}", self.queues[p.queue].state.id, p.turn)).collect();
            of.dedup();
            let whys: Vec<String> = u.whys.iter().map(|w| format!("{:#x}:{}:{:#x}", w.0, w.1, w.2)).collect();
            t.2 += &format!("p {} {k} {} {} {} {} | {} | {}\n", u.number, u.before, u.after, u.work, closes as u32, of.join(" "), whys.join(" "));
        }
        let p = Piece { number: u.number, queue, before: u.before, after: u.after, parts: u.parts, clean: u.clean, closes, tickets: u.tickets, news: if u.wrote { u64::MAX } else { self.taken }, round: u.round, again: again != Again::No, apart: again == Again::Apart, came, mark, cut: Some(std::time::Instant::now()) };
        if let Some(d) = self.due.as_mut().filter(|d| k == 1 && d.open && !d.numbers.is_empty()) {
            // (What came after something behind the pictures can't be waited for by them.)
            d.open = p.after < d.numbers[0];
            if d.open {
                d.after = p.number;
            }
        }
        match &mut self.here {
            Some(r) => {
                let f = r.run(p);
                self.shared.deliver(f);
            }
            None => self.shared.ask(p),
        }
    }

    /// The same in front of a draw that was asked for already (`Host::repeats`): it is the next piece's first, and of the kind it is. (Until 2026-12-23 that piece was of none: the
    /// draw didn't come again with a picture in between, and what the frame had shown of it stayed.)
    fn cut_before(&mut self, k: usize) {
        let kind = self.under[k].kind;
        self.cut(k, false);
        self.under(k).kind = kind;
    }

    /// The work that brings the frame just cut to the window: a piece of its own, recorded already, in the card's queue `k`.
    fn shown(&mut self, k: usize, ticket: u64, s: Shown) {
        self.given += 1;
        let number = self.given;
        let before = std::mem::replace(&mut self.under[k].before, number);
        self.shared.deliver(Finished::shown(number, if k == 0 { Side::Main } else { Side::Beside }, before, self.taken, s, ticket));
    }

    /// Commands of the port's own into the piece under way, with queue `i`'s state as it stands.
    fn put(&mut self, i: usize, s: Option<Snapshot>) {
        let Some(s) = s else { return };
        let s = Arc::new(s);
        self.part(i, &s);
        let k = self.side(i);
        self.run_of(k, 0, 0, s.lists[0].len());
        self.under[k].work += 1;
    }

    /// Work of the port's own behind the piece just cut: a piece of its own, recorded already, in the card's queue `k`.
    fn own(&mut self, i: usize, k: usize, b: Behind) {
        self.given += 1;
        let number = self.given;
        let before = std::mem::replace(&mut self.under[k].before, number);
        let came = self.between.then_some(self.queues[i].came);
        self.shared.deliver(Finished::own(number, if k == 0 { Side::Main } else { Side::Beside }, before, self.taken, b, came));
    }

    /// The card's clock is noted here, by a piece of its own: what comes again in a picture between goes without it.
    fn stamp(&mut self, i: usize, k: usize, which: u32) {
        let Some(q) = self.gpu.query(gpu::Query::Time) else { return };
        let Ok(mut c) = self.gpu.commands_on(if k == 0 { Side::Main } else { Side::Beside }) else { return self.gpu.forget(gpu::Query::Time, q) };
        c.note_time(q);
        // (Known before the piece is given out: it may be done at once.)
        self.shared.stamps.lock().push((self.given + 1, which, q));
        self.own(i, k, Behind { work: c.finish(), held: Vec::new(), comes: Comes::Never });
    }

    /// The commands [from, to) of a list, gone through, into the piece under way for the card's queue `k` (`part` came before them).
    fn run_of(&mut self, k: usize, list: usize, from: usize, to: usize) {
        if to > from {
            self.under[k].parts.last_mut().expect("a part").runs.push((list, from, to));
        }
    }

    /// The piece under way has a part of queue `i` that goes on from here, with the queue's state as it is now where the piece
    /// has none of it.
    fn part(&mut self, i: usize, snap: &Arc<Snapshot>) {
        let k = self.side(i);
        self.under(k);
        let (q, u) = (&self.queues[i], &mut self.under[k]);
        if u.parts.last().is_some_and(|p| p.queue == i && Arc::ptr_eq(&p.snap, snap)) {
            return;
        }
        let known = u.parts.iter().any(|p| p.queue == i);
        u.parts.push(Part { queue: i, snap: snap.clone(), runs: Vec::new(), state: (!known).then(|| q.state.clone()), turn: q.turn });
    }

    /// The last piece of the other queue that writes the label at `addr`, where the card isn't done with it: what comes next in the
    /// card's queue `k` comes after it.
    fn comes_after(&self, k: usize, addr: u64, wide: bool) -> Option<u64> {
        [addr, addr + 4][..1 + wide as usize].iter().filter_map(|a| self.labels.get(a)).filter(|x| x.2 != k && !self.shared.through(x.1, x.2)).map(|x| x.1).max()
    }

    /// The card done with everything submitted; false: it stopped answering.
    fn idle(&mut self) -> bool {
        self.gpu.wait(self.gpu.next_submission() - 1)
    }

    /// The submissions that come until none came for `quiet` (`most` at most).
    fn settle(rx: &mpsc::Receiver<Come>, quiet: std::time::Duration, most: std::time::Duration) -> Vec<(u32, Arc<Snapshot>)> {
        let (t, mut l) = (std::time::Instant::now(), Vec::new());
        while t.elapsed() < most {
            match rx.recv_timeout(quiet) {
                Ok(Some((q, s))) => l.push((q, Arc::new(s))),
                Ok(None) => {}
                Err(_) => break,
            }
        }
        l
    }

    /// Keeps the frames of the next `flips` flips in `dir` (`keep`): everything as it is with the card
    /// idle, then step by step. The game waits meanwhile, as it does for a slow card.
    fn keep_frames(&mut self, rx: &mpsc::Receiver<Come>, dir: std::path::PathBuf, flips: u64) {
        use std::time::Duration;
        let t0 = std::time::Instant::now();
        self.host.say(1, &format!("render: keeping {flips} frames in {}", dir.display()));
        let kept = (|| -> Result<String, String> {
            self.rest();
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
                self.rest();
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
            let mut starts: Vec<(u64, u32)> = self.shared.starts.lock().iter().map(|(&a, &s)| (a, s)).collect();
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
                id: q.state.id,
                sh: q.state.regs.sh.to_vec(),
                ctx: q.state.regs.ctx.to_vec(),
                uconfig: q.state.regs.uconfig.to_vec(),
                stack: q.state.stack.iter().map(|s| s.to_vec()).collect(),
                bases: q.state.bases,
                index_base: q.state.index_base,
                index_size: q.state.index_size,
                instances: q.state.instances,
                // (A parked walk stands before its wait.)
                walk: q.walk.as_ref().map(|w| (w.snap.clone(), w.stack.clone(), w.top)),
                pending: q.pending.iter().map(|p| p.0.clone()).collect(),
            })
            .collect();
        Ok(crate::keep::Kept { samplers: self.host.samplers(), cleared: self.shared.cleared.lock().to_vec(), gds, queues, ..Default::default() })
    }

    /// The builder as `keep` found it: its queues and the shared buffers.
    fn restore(&mut self, k: &crate::keep::Kept) -> Result<(), String> {
        fn part<const N: usize>(v: &[u32]) -> Result<Box<[u32; N]>, String> {
            v.get(..N).ok_or("registers of another size")?.to_vec().into_boxed_slice().try_into().map_err(|_| "registers of another size".to_string())
        }
        *self.shared.cleared.lock() = Arc::new(k.cleared.clone());
        self.queues.clear();
        for q in &k.queues {
            let mut stack = Vec::new();
            for s in &q.stack {
                stack.push(part::<0x400>(s)?);
            }
            let regs = Regs::of(part(&q.sh)?, part(&q.ctx)?, part(&q.uconfig)?);
            self.turn += 1;
            self.queues.push(Queue {
                state: Box::new(State { id: q.id, regs, stack, bases: q.bases, index_base: q.index_base, index_size: q.index_size, instances: q.instances }),
                pending: q.pending.iter().map(|s| (s.clone(), 0)).collect(),
                walk: q.walk.as_ref().map(|(s, stack, top)| Walk { snap: s.clone(), stack: stack.clone(), top: *top }),
                turn: self.turn,
                ..Default::default()
            });
        }
        self.labels.clear();
        self.frame = (self.taken, self.taken);
        self.shared.forget_kept();
        if let Some(r) = &mut self.here {
            r.forget();
        }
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

    fn once(&self, kind: &str, level: u8, text: &str) {
        self.shared.once(kind, level, text);
    }

    /// Threads that make the compute programs submissions name before the builder gets to them (none with
    /// `Host::switch("alone")`): one looks through the submissions, the others make what it finds. (Each list binds its
    /// programs itself, so the registers before it don't matter.)
    fn ahead(host: &Arc<dyn Host>, space: &'static Space, programs: &Arc<Programs>) -> Option<mpsc::Sender<Arc<Snapshot>>> {
        if host.switch("alone") {
            return None;
        }
        let (want, wanted) = mpsc::channel::<Wanted>();
        let wanted = Arc::new(Mutex::new(wanted));
        let n = (gpu::processors() / 2).clamp(2, 12);
        for _ in 0..n {
            let (wanted, host, programs) = (wanted.clone(), host.clone(), programs.clone());
            let run = move || {
                loop {
                    let next = wanted.lock().recv();
                    let Ok((a, rsrc2, threads, readable)) = next else { return };
                    programs.compute(a, threads, rsrc2, readable, &|a, out| host.read(a, out));
                }
            };
            if std::thread::Builder::new().name("render-crew".into()).spawn(run).is_err() {
                break;
            }
        }
        let (tx, rx) = mpsc::channel::<Arc<Snapshot>>();
        let host = host.clone();
        let look = move || {
            use crate::tape::Space;
            let (mut regs, mut asked) = (Regs::default(), crate::quick::Set::default());
            while let Ok(s) = rx.recv() {
                regs.sh.fill(0);
                for (e, w) in s.lists.iter().flat_map(|l| l.iter()) {
                    match e.op {
                        Op::Set { space: Space::Sh, reg, .. } => regs.set(Space::Sh, reg, w),
                        Op::Pairs { space: Space::Sh, .. } | Op::Regs { space: Space::Sh, .. } => regs.pairs(Space::Sh, w),
                        Op::Dispatch { .. } | Op::DispatchIndirect { .. } => {
                            let r = regs.compute();
                            if r.address != 0 && r.rsrc2 != 0 && asked.insert((r.address, r.rsrc2, r.threads)) {
                                let readable = crate::record::readable(space, &host, r.address);
                                if readable > 0 && want.send((r.address, r.rsrc2, r.threads, readable)).is_err() {
                                    return;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        };
        std::thread::Builder::new().name("render-look".into()).spawn(look).ok().map(|_| tx)
    }

    /// The compute programs `s` names, asked of them.
    fn look_ahead(&self, s: &Arc<Snapshot>) {
        if let Some(c) = &self.ahead {
            let _ = c.send(s.clone());
        }
    }

    fn take(&mut self, q: u32, s: Arc<Snapshot>) {
        self.look_ahead(&s);
        self.taken += 1;
        let gaps: u64 = s.lists.iter().map(|l| l.gaps as u64).sum();
        if gaps > 0 {
            self.counts.gaps.fetch_add(gaps, Relaxed);
        }
        if !s.unread.is_empty() {
            let u = s.unread.len();
            self.once("unread", 1, &format!("render: a submission of queue {q:#x}: {u} values its commands keep in the game's memory could not be read"));
        }
        let i = match self.queues.iter().position(|x| x.state.id == q) {
            Some(i) => i,
            None => {
                self.queues.push(Queue { state: Box::new(State { id: q, ..Default::default() }), ..Default::default() });
                self.queues.len() - 1
            }
        };
        let n = self.taken;
        if self.between && self.let_go < LET_GO && s.flips() {
            self.flipping.push_back(n);
        }
        self.queues[i].pending.push_back((s, n));
    }

    /// Whether what queue `i` has next is a later frame's and waits: for the flip that came before it, and for the pictures after that one to get their places. They
    /// read what a frame's steps left on the card (the lists of lamps, of fog, of what to draw), and the next one's begin with writing over it. (The engine's own graphics
    /// keep their order anyway. Until 2026-12-23 a builder that was late, on a crowded PC, took the next frame's compute work first: single pictures with black, coloured or
    /// half-dark fog.)
    fn held(&self, i: usize) -> bool {
        let Some((s, came)) = self.queues[i].pending.front() else { return false };
        let graphics = self.queues[i].state.id == crate::tape::GRAPHICS;
        if let Some(d) = self.due.as_ref().filter(|d| d.numbers.is_empty() && *came > d.frame.1) {
            return d.next[!graphics as usize] != 0 || !self.goes_first(i, s, *came);
        }
        !graphics && (self.flipping.front().is_some_and(|&f| *came > f) || self.due.is_some() && *came > self.frame.1)
    }

    /// Whether this submission of queue `i`, that came as the `came`th, goes before the pictures (`Host::early`; asked once).
    fn goes_first(&self, i: usize, s: &Snapshot, came: u64) -> bool {
        let q = &self.queues[i];
        if q.early.get().0 != came {
            q.early.set((came, self.host.early(q.state.id, &runs(s))));
        }
        q.early.get().1
    }

    /// Whether all that goes before the pictures went: the graphics queue's submission, and a compute queue's. (That one may come behind other work of its frame. Until 2026-12-24 it was given up
    /// then: on a busy PC all figures stood still in one picture between of eight, while the camera went on.)
    fn next_went(&self, d: &Due) -> bool {
        if d.next.contains(&0) && self.queues.iter().any(|q| q.walk.is_some() && q.first) {
            return false;
        }
        let mut later = false;
        for (i, q) in self.queues.iter().enumerate().filter(|_| d.next[1] == 0) {
            let Some((s, came)) = q.pending.front().filter(|p| p.1 > d.frame.1) else { continue };
            if q.state.id != crate::tape::GRAPHICS && self.goes_first(i, s, *came) {
                return false;
            }
            later |= *came > d.next[0];
        }
        d.next[0] != 0 && (d.next[1] != 0 || later && !self.host.second())
    }

    /// A frame whose flip waits for work that came after it would stand still for ever: none was seen, but if nothing goes on for a tenth of a second what is held goes.
    /// (While the engine loads, its frames stand that long by themselves.)
    fn let_go(&mut self, any: bool) {
        if any || self.flipping.is_empty() || !(0..self.queues.len()).any(|i| self.queues[i].walk.is_none() && self.held(i)) {
            self.still = None;
        } else if self.still.get_or_insert_with(std::time::Instant::now).elapsed() > std::time::Duration::from_millis(100) {
            self.flipping.clear();
            self.still = None;
            self.let_go += 1;
            if self.let_go == LET_GO {
                self.host.say(1, "render: frame after frame isn't flipped before what came after it: that goes first from now on, and pictures in between may show what the next frame does");
            }
        }
    }

    /// The value of a label as the next recorded work will find it.
    fn label(&self, addr: u64, wide: bool) -> Option<u64> {
        let dword = |a: u64| -> Option<u32> {
            // (Not in the memory yet, though all it stands for is done.)
            if let Some(l) = self.late.iter().rev().find(|l| l.0 == a && !self.shared.through(l.2, 0)) {
                return Some(l.1);
            }
            if let Some(&(v, n, k)) = self.labels.get(&a) {
                // (**By the card's own count, not by what was noted of it**: the engine uses its labels again every second frame and sets them back to 0 itself, once the frame that wrote them is over. Where
                // the note comes later than that, on a PC with no time for it, the old 1 counted still, and what waits for this frame's work didn't. Noted 12 ms late, 13,900 of 2.2 million waits took an
                // old one, 2026-12-30: `AGC_LATE`.)
                if !self.shared.through(n, k) {
                    return v;
                }
                if !self.shared.over(n) {
                    up(&self.counts.stale[0], 1);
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

    /// Dwords the piece under way for the card's queue `k` writes at `addr` (None: known only once it is done).
    fn writes(&mut self, k: usize, addr: u64, vals: &[Option<u32>]) {
        if label_place(self.space, addr, vals.len()).is_err() {
            // (Left out: who records it says so.)
            return;
        }
        let u = self.under(k);
        u.writes = true;
        let n = u.number;
        for (j, &v) in vals.iter().enumerate() {
            self.labels.insert(addr + 4 * j as u64, (v, n, k));
        }
        up(&self.counts.labels, 1);
        if self.labels.len() > 1 << 17 {
            let over = self.shared.finished();
            self.labels.retain(|_, x| x.1 > over);
        }
    }

    /// The piece under way for the card's queue `k` copies or fills [dst, dst + bytes): labels there are known only once it is done,
    /// but for a fill's.
    fn copies(&mut self, k: usize, dst: u64, bytes: u64, fill: Option<u32>) {
        let u = self.under(k);
        u.writes = true;
        let n = u.number;
        if bytes / 4 > self.labels.len() as u64 {
            self.labels.iter_mut().filter(|x| (dst..dst + bytes).contains(x.0)).for_each(|x| *x.1 = (fill, n, k));
        } else {
            for a in (dst..dst + bytes).step_by(4) {
                if let Some(x) = self.labels.get_mut(&a) {
                    *x = (fill, n, k);
                }
            }
        }
    }

    fn met(&self, w: Wait) -> bool {
        match w {
            Wait::Label { addr, wide, func, reference, mask } => self.label(addr, wide).is_some_and(|v| compare(func, v & mask, reference & mask)),
            Wait::Safe(h) => !self.host.buffer_busy(&h),
            Wait::Room(h) => self.host.room(&h),
        }
    }

    fn describe(&self, w: Wait) -> String {
        match w {
            Wait::Label { addr, wide, func, reference, mask } => format!("a wait on {addr:#x} (function {func}, reference {reference:#x}, mask {mask:#x}, now {:x?})", self.label(addr, wide)),
            Wait::Safe(h) => format!("display buffer {} of handle {} free", h[1], h[0]),
            Wait::Room(h) => format!("a flip of display buffer {} the display has no room for yet", h[1]),
        }
    }

    /// Walks queue `i` until it parks or has nothing left; whether it went on.
    fn go(&mut self, i: usize) -> bool {
        let mut moved = false;
        if let Some(w) = self.queues[i].parked {
            if !self.met(w) {
                return false;
            }
            // (It stands before its wait and comes to it again.)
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
                if self.held(i) {
                    self.queues[i].waited = true;
                    return moved;
                }
                if std::mem::take(&mut self.queues[i].waited) {
                    up(&self.counts.held, 1);
                }
                let Some((s, came)) = self.queues[i].pending.pop_front() else { return moved };
                self.turn += 1;
                (self.queues[i].turn, self.queues[i].came) = (self.turn, came);
                self.queues[i].walk = Some(Walk { snap: s, stack: Vec::new(), top: 0 });
                self.queues[i].first = self.due.as_ref().is_some_and(|d| d.numbers.is_empty() && came > d.frame.1);
                let k = self.side(i);
                if self.queues[i].first
                    && let Some(b) = self.host.before(self.queues[i].state.id, if k == 0 { Side::Main } else { Side::Beside })
                {
                    self.cut(k, true);
                    self.own(i, k, b);
                }
                moved = true;
            }
            match self.step(i) {
                Step::Parked => return moved,
                Step::Ended => {
                    self.queues[i].walk = None;
                    if std::mem::take(&mut self.queues[i].first)
                        && let Some(d) = self.due.as_mut().filter(|d| d.numbers.is_empty())
                    {
                        d.next[(self.queues[i].state.id != crate::tape::GRAPHICS) as usize] = self.queues[i].came;
                        // (What the pictures wait for may be all there.)
                        self.pictures(false);
                    }
                    moved = true;
                }
            }
        }
    }

    fn update_parked(&mut self) {
        let mut l = self.parked.lock();
        l.clear();
        l.extend(self.queues.iter().filter_map(|q| q.parked.map(|w| (q.state.id, w))));
    }

    /// Goes through queue `i`'s commands from where its walk is, until it parks or its snapshot ends: the registers they leave,
    /// the labels they write; the rest is for who records them.
    fn step(&mut self, i: usize) -> Step {
        let snap = self.queues[i].walk.as_ref().unwrap().snap.clone();
        let cleared = self.shared.cleared.lock().clone();
        let k = self.side(i);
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
            self.part(i, &snap);
            let l = &snap.lists[list];
            // (`from`: the first command not in the piece yet.)
            let (mut from, mut at) = (pos, pos);
            let mut next: Option<(usize, bool)> = None;
            let mut parked = false;
            for (e, words) in l.iter().skip(pos) {
                if std::mem::take(&mut self.unsaid) {
                    self.run_of(k, list, from, at);
                    self.cut(k, true);
                    self.say_end();
                    self.part(i, &snap);
                    from = at;
                }
                match self.queues[i].state.set(e.op, words, &cleared) {
                    Ok(true) => {
                        at += 1;
                        continue;
                    }
                    Ok(false) => {}
                    Err(why) => self.once(why, 1, &format!("render: {why}")),
                }
                if self.between
                    && let Some(again) = self.repeats(i, e.op, words, &|| next_program(l, at + 1), snap.tag)
                {
                    let came = self.queues[i].came;
                    let u = &self.under[k];
                    if u.kind.is_none_or(|x| x.0 != again || again != Again::No && x.1 != came) && (u.work > 0 || u.writes || !u.tickets.is_empty()) {
                        self.run_of(k, list, from, at);
                        self.cut(k, false);
                        self.part(i, &snap);
                        from = at;
                    }
                    let mark = if again != Again::No { self.host.mark(self.queues[i].state.id) } else { 0 };
                    self.under(k).kind = Some((again, came, mark));
                } else if self.looks && self.queues[i].state.id == crate::tape::GRAPHICS && matches!(e.op, Op::Draw { .. } | Op::DrawIndirect { .. } | Op::Private { op: crate::tape::CLEAR_COLOR, .. }) {
                    self.wrote = self.host.looked_at(&self.queues[i].state.regs, e.op, words, snap.tag);
                }
                if std::mem::take(&mut self.wrote) {
                    self.under(k).wrote = true;
                }
                match self.command(i, &snap, e.op, words) {
                    Do::Next => at += 1,
                    Do::Work(draw) => {
                        // (A pass that begins, past the half: with the next piece.)
                        if draw {
                            let c = &self.queues[i].state.regs.ctx;
                            use crate::draws::cx;
                            let now = [cx::DB_Z_WRITE_BASE, cx::CB_COLOR0_BASE, cx::DB_DEPTH_VIEW].map(|r| c[r as usize]);
                            let changed = std::mem::replace(&mut self.under[k].targets, now) != now;
                            if changed {
                                let at = |lo: u32, hi: u32| (c[lo as usize] as u64) << 8 | (c[hi as usize] as u64 & 0xFF) << 40;
                                let pair = (at(cx::CB_COLOR0_BASE, cx::CB_COLOR0_BASE_EXT), at(cx::DB_Z_READ_BASE, cx::DB_Z_READ_BASE_HI));
                                if pair.0 != 0 && pair.1 != 0 && c[cx::DB_Z_INFO as usize] & 3 != 0 && self.drawn.last() != Some(&pair) {
                                    self.drawn.retain(|p| *p != pair);
                                    self.drawn.push(pair);
                                    if self.drawn.len() > 32 {
                                        self.drawn.remove(0);
                                    }
                                }
                            }
                            if changed && self.under[k].work >= self.most / 2 {
                                self.run_of(k, list, from, at);
                                self.cut_before(k);
                                self.part(i, &snap);
                                from = at;
                            }
                        }
                        at += 1;
                        self.under[k].work += 1;
                        if self.under[k].work >= self.most {
                            self.run_of(k, list, from, at);
                            self.cut(k, false);
                            self.part(i, &snap);
                            from = at;
                        }
                    }
                    Do::After(n) => {
                        // (What the piece under way holds so far waits for nothing: it goes by itself.)
                        let u = &self.under[k];
                        if u.after < n {
                            if u.work > 0 || u.writes || !u.tickets.is_empty() {
                                self.run_of(k, list, from, at);
                                self.cut(k, false);
                                self.part(i, &snap);
                                from = at;
                            }
                            self.under[k].after = n;
                            self.under[k].whys.push((self.waited_at, n, self.queues[i].state.id));
                            up(&self.counts.across, 1);
                        }
                        at += 1;
                    }
                    Do::Around(a) => {
                        self.run_of(k, list, from, at);
                        if let Some(b) = a.first {
                            let kind = self.under[k].kind;
                            self.cut(k, true);
                            self.own(i, k, b);
                            self.under(k).kind = kind;
                        }
                        self.put(i, a.before);
                        self.part(i, &snap);
                        (from, at) = (at, at + 1);
                        self.under[k].work += 1;
                        self.run_of(k, list, from, at);
                        self.put(i, a.after);
                        self.part(i, &snap);
                        from = at;
                    }
                    Do::Behind => {
                        at += 1;
                        self.under[k].work += 1;
                        self.run_of(k, list, from, at);
                        self.cut(k, true);
                        if let Some(b) = self.host.behind(&self.queues[i].state.regs, snap.tag, &self.drawn) {
                            self.own(i, k, b);
                        }
                        self.part(i, &snap);
                        from = at;
                    }
                    Do::Held => {
                        self.run_of(k, list, from, at);
                        at += 1;
                        from = at;
                    }
                    Do::Stamp(which) => {
                        at += 1;
                        self.run_of(k, list, from, at);
                        self.cut(k, true);
                        self.stamp(i, k, which);
                        self.part(i, &snap);
                        from = at;
                    }
                    Do::Over(l) => {
                        at += 1;
                        self.under[k].work += 1;
                        self.run_of(k, list, from, at);
                        self.cut(k, true);
                        l.into_iter().for_each(|b| self.own(i, k, b));
                        self.part(i, &snap);
                        from = at;
                    }
                    Do::Flipped(flip) => {
                        // (What it shows is done as soon as it can be: the next frame's commands aren't waited for.)
                        at += 1;
                        self.run_of(k, list, from, at);
                        let came = self.queues[i].came;
                        if self.flipping.contains(&came) {
                            self.let_go = 0;
                        }
                        self.flipping.retain(|&f| f > came);
                        if self.between {
                            // (The pictures in between come after all of the frame, the other queue's work too.)
                            self.cut(1 - k, true);
                        }
                        if let Some(f) = &flip {
                            self.host.flipped(snap.frame, f.ticket);
                        }
                        match flip {
                            Some(Flip { ticket, shown: None }) => {
                                self.under(k).tickets.push(ticket);
                                self.cut(k, true);
                            }
                            Some(Flip { ticket, shown: Some(s) }) => {
                                self.cut(k, true);
                                self.shown(k, ticket, s);
                            }
                            None => self.cut(k, true),
                        }
                        self.frame = (self.frame.1, self.queues[i].came);
                        if self.between {
                            self.ask_pictures(snap.tag);
                        } else {
                            if self.looks {
                                self.host.looked_through(snap.tag);
                            }
                            self.say_end();
                        }
                        self.next_frame();
                        self.part(i, &snap);
                        from = at;
                    }
                    Do::Call(target, chain) => {
                        at += 1;
                        next = Some((target, chain));
                        break;
                    }
                    Do::Park => {
                        parked = true;
                        break;
                    }
                }
            }
            self.run_of(k, list, from, at);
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

    /// Whether a command of queue `i` comes again with a picture in between (`Host::repeats`); None: it does no work, and stays with what is
    /// before it.
    fn repeats(&mut self, i: usize, op: Op, w: &[u32], next: &dyn Fn() -> Option<u64>, tag: u64) -> Option<Again> {
        // (The graphics queue's flips themselves say where its frames end.)
        let late = self.queues[i].state.id != crate::tape::GRAPHICS && self.queues[i].came <= self.frame.1;
        let q = &mut self.queues[i];
        match op {
            Op::Draw { .. } | Op::DrawIndirect { .. } => {
                use crate::draws::cx;
                let now = [cx::DB_Z_WRITE_BASE, cx::CB_COLOR0_BASE, cx::DB_DEPTH_VIEW].map(|r| q.state.regs.ctx[r as usize]);
                if std::mem::replace(&mut q.into, now) != now {
                    q.repeats = self.host.repeats(q.state.id, &q.state.regs, op, w, late, &|| None);
                }
                if q.repeats == Again::Apart {
                    self.wrote = self.host.apart(q.state.id, &q.state.regs, op, w, tag);
                } else if q.repeats == Again::Yes {
                    let program = crate::draws::Stage::both(&q.state.regs).0.address;
                    if q.watched.0 != program {
                        q.watched = (program, self.host.watches(program));
                    }
                    if q.watched.1 {
                        self.host.watched(q.state.id, &q.state.regs);
                    }
                }
                Some(q.repeats)
            }
            Op::Dispatch { .. } | Op::DispatchIndirect { .. } | Op::Private { op: crate::tape::CLEAR_COLOR | crate::tape::CLEAR_DEPTH | 10 | 13, .. } => Some(self.host.repeats(q.state.id, &q.state.regs, op, w, late, if q.state.id == crate::tape::GRAPHICS { &|| None } else { next })),
            Op::Effect { op: o, .. } if matches!(Effect::of(o, w), Effect::Copy { .. }) => Some(self.host.repeats(q.state.id, &q.state.regs, op, w, late, &|| None)),
            _ => None,
        }
    }

    /// The pictures between the frame just flipped and the next one get their places in the first queue: before anything that comes now.
    fn ask_pictures(&mut self, tag: u64) {
        // (The last frame's are there by now, or never.)
        self.pictures(true);
        let n = self.host.pictures(tag);
        if n == 0 {
            self.say_end();
            if !self.host.stays() {
                self.shared.over_with(self.frame.1);
            }
            return;
        }
        let ended = self.ended.take().map(|(_, a, v)| (a, v));
        self.due = Some(Due { n, numbers: Vec::new(), before: 0, next: [0; 2], ended, after: 0, open: true, frame: self.frame, since: std::time::Instant::now(), end: None });
        self.pictures(false);
    }

    /// The pictures that are due get their places: behind all that was gone through so far.
    fn place(&mut self) {
        self.cut(0, true);
        self.cut(1, true);
        let Some(mut d) = self.due.take() else { return };
        d.numbers = (1..=d.n as u64).map(|k| self.given + k).collect();
        self.given += d.n as u64;
        d.end = d.ended.take().map(|(a, v)| {
            self.given += 1;
            self.is_late(a, v.len(), self.given);
            (self.given, a, v)
        });
        d.before = std::mem::replace(&mut self.under[0].before, self.given);
        d.after = self.under[1].before;
        self.due = Some(d);
    }

    /// The pictures that are due go to the card, if the host has made them by now (`last`: it is now or never).
    fn pictures(&mut self, last: bool) {
        let Some(d) = &self.due else { return };
        let since = d.since;
        if d.numbers.is_empty() {
            if !last && since.elapsed() < self.host.patience() && !self.next_went(d) {
                return;
            }
            // (Not in the middle of what goes first.)
            self.place();
        }
        let next = self.due.as_ref().map_or([false; 2], |d| d.next.map(|n| n != 0));
        let Some(l) = self.host.made(if last { std::time::Duration::MAX } else { since.elapsed() }, next) else {
            if last {
                self.give_pictures(Vec::new());
            }
            return;
        };
        self.give_pictures(l);
    }

    fn give_pictures(&mut self, l: Vec<Picture>) {
        let Some(d) = self.due.take() else { return };
        if l.is_empty() {
            self.shared.over_with(d.frame.1);
        }
        let (n, mut before) = (l.len(), d.before);
        let mut l = l.into_iter();
        for (k, &number) in d.numbers.iter().enumerate() {
            self.shared.deliver(Finished::picture(number, before, if k == 0 { d.after } else { 0 }, self.taken, d.frame, k + 1 == n, l.next()));
            before = number;
        }
        if let Some((number, a, v)) = d.end {
            self.shared.deliver(Finished::label(self.gpu, self.space, number, before, self.taken, a, &v));
        }
        // (What the other queue does for the next frame changes what they read: after them.)
        let end = *d.numbers.last().unwrap();
        let u = &mut self.under[1];
        u.after = u.after.max(end);
    }

    /// The end of a frame is said now, if it wasn't yet: behind the first queue's last piece.
    fn say_end(&mut self) {
        let Some((_, a, v)) = self.ended.take() else { return };
        self.given += 1;
        let number = self.given;
        self.is_late(a, v.len(), number);
        let before = std::mem::replace(&mut self.under[0].before, number);
        self.shared.deliver(Finished::label(self.gpu, self.space, number, before, self.taken, a, &v));
    }

    /// The label at `addr`, `n` dwords of it, is written by piece `number`.
    fn is_late(&mut self, addr: u64, n: usize, number: u64) {
        self.late.iter_mut().filter(|l| l.2 == u64::MAX && (addr..addr + 4 * n as u64).contains(&l.0)).for_each(|l| l.2 = number);
    }

    /// A frame ended: how the next one is gone through.
    fn next_frame(&mut self) {
        self.between = self.host.between();
        self.looks = !self.between && self.host.looks();
        if !self.between {
            self.flipping.clear();
        }
        // (The same targets may mean something else now.)
        self.queues.iter_mut().for_each(|q| q.into = [u32::MAX; 3]);
    }

    /// One command of queue `i` that does more than change its registers.
    fn command(&mut self, i: usize, snap: &Snapshot, op: Op, w: &[u32]) -> Do {
        let k = self.side(i);
        match op {
            Op::Draw { count: 4, .. } if self.host.wraps(crate::draws::Stage::both(&self.queues[i].state.regs).1.address) => {
                if let Some(a) = self.host.around(&self.queues[i].state.regs, op, w) {
                    return Do::Around(Box::new(a));
                }
                return Do::Work(true);
            }
            Op::Draw { .. } | Op::DrawIndirect { .. } => return Do::Work(true),
            Op::Dispatch { groups, .. } if wide(groups) => {
                let r = self.queues[i].state.regs.compute();
                if self.host.follows(r.address) {
                    return Do::Behind;
                }
                let l = self.twins.written(&*self.host, self.images, &r);
                if l.is_empty() {
                    return Do::Work(false);
                }
                return match self.twins.behind(&l, if k == 0 { Side::Main } else { Side::Beside }) {
                    Ok(b) => Do::Over(b),
                    Err(e) => {
                        self.once("depths", 2, &format!("render: {e}: left out"));
                        Do::Work(false)
                    }
                };
            }
            Op::Dispatch { .. } | Op::DispatchIndirect { .. } => return Do::Work(false),
            Op::Call { addr, dwords, chain } => match snap.by_range(addr, dwords) {
                Some(t) => return Do::Call(t, chain),
                None => self.once("call", 1, &format!("render: a call to {addr:#x}+{dwords:#x} dwords the snapshot does not hold")),
            },
            Op::Effect { op, .. } => match Effect::of(op, w) {
                Effect::Label(a, v) | Effect::Write(a, v) => {
                    let some = |v: &Words| v.iter().map(|&x| Some(x)).collect::<Vec<_>>();
                    self.writes(k, a, &some(&v));
                    if k == 0 && self.between && self.host.ends_frame(a) {
                        self.say_end();
                        self.late.retain(|l| !self.shared.through(l.2, 0));
                        self.late.extend(v.iter().enumerate().map(|(j, &x)| (a + 4 * j as u64, x, u64::MAX)));
                        self.ended = Some((i, a, v));
                        return Do::Held;
                    }
                }
                Effect::Clock(a) => {
                    self.writes(k, a, &[None, None]);
                    if let Some(which) = self.host.stamp(a) {
                        return Do::Stamp(which);
                    }
                }
                Effect::Copy { dst, bytes, fill, .. } => self.copies(k, dst, bytes, fill),
                Effect::Wait { addr, wide, func, reference, mask } => {
                    let wait = Wait::Label { addr, wide, func, reference, mask };
                    // (The queue that ended a frame goes on without having shown it: nothing comes after that one.)
                    self.unsaid |= self.ended.as_ref().is_some_and(|e| (e.0, e.1) == (i, addr));
                    if !self.shared.waited.read().contains(&addr) {
                        self.shared.waited.write().insert(addr);
                    }
                    if !self.met(wait) {
                        up(&self.counts.waits_parked, 1);
                        return self.park(i, wait);
                    }
                    up(&self.counts.waits, 1);
                    // (What the processor wrote before such a label may be newer than what the card was brought with the last submission: it is
                    // looked for again, as if one had come.)
                    if !self.labels.contains_key(&addr) {
                        up(&self.counts.waits_ours, 1);
                        self.taken += 1;
                        self.shared.came.fetch_add(1, Release);
                    }
                    // (`TRACE`: what it would wait for in the same queue too, where the order alone sees to it.)
                    if let Some(x) = self.labels.get(&addr).filter(|x| x.2 == k && x.1 != self.under[k].number && !self.shared.over(x.1)).copied()
                        && TRACE.lock().is_some()
                    {
                        let id = self.queues[i].state.id;
                        self.under[k].whys.push((addr, x.1, id));
                    }
                    if let Some(n) = self.comes_after(k, addr, wide) {
                        self.waited_at = addr;
                        if self.under[1 - k].number == n {
                            // (Its label is written where it ends.)
                            self.cut(1 - k, true);
                        }
                        return Do::After(n);
                    }
                }
                _ => {}
            },
            Op::Private { op, .. } => match op {
                crate::tape::FLIP => {
                    let wait = Wait::Room([w.first().copied().unwrap_or(0), w.get(1).copied().unwrap_or(0)]);
                    if !self.met(wait) {
                        return self.park(i, wait);
                    }
                    self.counts.flips.fetch_add(1, Relaxed);
                    let flip = self.host.flip(w);
                    if self.keep_due.is_none() {
                        self.keep_due = self.host.keep();
                    }
                    return Do::Flipped(flip);
                }
                // The textures' statistics, started again (`Recorder::lod_report`).
                10 if w.len() >= 4 && w[3] & 1 << 19 != 0 => self.round = next_round(self.round),
                // WaitUntilSafeForRendering: handle, index.
                2 if w.len() >= 2 => {
                    let wait = Wait::Safe([w[0], w[1]]);
                    if !self.met(wait) {
                        return self.park(i, wait);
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
                crate::tape::CLEAR_COLOR | crate::tape::CLEAR_DEPTH => return Do::Work(false),
                13 if w.len() >= 5 => self.copies(k, w[2] as u64 | (w[3] as u64) << 32, w[4] as u64, None),
                _ => {}
            },
            _ => {}
        }
        Do::Next
    }

    /// Queue `i` stops before a wait that isn't met yet.
    fn park(&mut self, i: usize, w: Wait) -> Do {
        self.queues[i].parked = Some(w);
        self.update_parked();
        Do::Park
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

/// How long a submission may take, in ms, before what it holds is told.
const STANDS: u64 = 1500;

/// What was to say about a lost device is said: the program may end.
pub static LOSS_TOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// When the card worked on what, piece by piece, for a look at where it stands idle: so many pieces more, the file they go to, what is written so far (the control command `spans <pieces> <file>`).
pub static TRACE: Mutex<Option<(u32, std::path::PathBuf, String)>> = Mutex::new(None);

/// What the card took for each picture in between since this was emptied last, in milliseconds (4,096 of them at the most; `latency` says it).
pub static BETWEEN: Mutex<Vec<f32>> = Mutex::new(Vec::new());

/// With it, each step by itself: a barrier behind each of them, so that none overlaps the next (`spans <pieces> <file> steps`).
pub static STEPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn traced(d: &Done, k: usize, ticks: [u64; 2], gpu: &Gpu) {
    let at = ticks.map(|t| (t as f64 * gpu.caps.timestamps_ns) as u64);
    let mut g = TRACE.lock();
    let steps: Vec<(u64, &str)> = d.times.get(k).into_iter().flatten().filter_map(|(q, what)| Some(((gpu.answer(gpu::Query::Time, *q)? as f64 * gpu.caps.timestamps_ns) as u64, what.as_str()))).collect();
    let Some((left, file, text)) = g.as_mut() else { return };
    // (How long before the card began with it the last of its commands came, it was cut, recorded and handed over: microseconds.)
    let began = gpu.when(ticks[0]);
    let way = d.when.get(k).into_iter().flatten().chain([&d.sent]).map(|t| match (began, t) {
        (Some(b), Some(t)) => format!("{:.0}", if b >= *t { (b - *t).as_secs_f64() * 1e6 } else { -(*t - b).as_secs_f64() * 1e6 }),
        _ => "?".into(),
    });
    let way: Vec<String> = way.collect();
    *text += &format!("{} {} {} {} {} {} | {}\n", d.queue as u32, d.submission, d.pieces.get(k).copied().unwrap_or(0), at[0], at[1], d.short(k), way.join(" "));
    let mut last = at[0];
    for (t, what) in steps {
        if !what.is_empty() {
            *text += &format!("* {:.2} {what}\n", t.saturating_sub(last) as f64 / 1e3);
        }
        last = t;
    }
    *left -= 1;
    if *left == 0 {
        STEPS.store(false, Relaxed);
        gpu::TELL_WAITS.store(false, Relaxed);
        for (n, queue, many, l) in gpu::WAITS.lock().drain(..) {
            *text += &format!("w {n} {queue} {many} {}\n", l.iter().map(|w| format!("{}:{}", w.0, w.1)).collect::<Vec<_>>().join(" "));
        }
        let _ = std::fs::write(file, text);
        *g = None;
    }
}

/// The builder driven by hand: for frames kept on disk (`keep`). Its own thread records, unless the host asks for a crew.
pub struct Stepper {
    w: Walker,
    done: mpsc::Receiver<Done>,
    pub counts: Arc<Counts>,
    /// The card's clock at each piece's begin and end (`busy`). None: not asked for.
    spans: Option<Vec<(u32, u32)>>,
    /// Each piece `times` told of last, in order: microseconds, what it was.
    pub pieces: Vec<String>,
}

impl Stepper {
    /// A builder over memory and images made again as `k` says, its queues where they were.
    pub fn new(host: Arc<dyn Host>, space: &'static Space, images: &'static Images, k: &crate::keep::Kept) -> Result<Stepper, String> {
        let (tx, done) = mpsc::channel();
        let tx = [tx.clone(), tx];
        let crew = host.crew().filter(|_| !host.switch("split") && host.dump().0.is_empty() && host.frame().is_none()).unwrap_or(0);
        let (mut w, _) = Walker::new(host, space, images, tx, crew)?;
        w.restore(k)?;
        let counts = w.counts.clone();
        Ok(Stepper { w, done, counts, spans: None, pieces: Vec::new() })
    }

    /// The queues where `k` had them again, for another round.
    pub fn restore(&mut self, k: &crate::keep::Kept) -> Result<(), String> {
        self.w.restore(k)
    }

    pub fn submit(&mut self, q: u32, s: Arc<Snapshot>) {
        self.w.shared.came.fetch_add(1, Release);
        self.w.take(q, s);
    }

    /// The compute programs `s` names, made meanwhile by threads of their own (it need not be submitted).
    pub fn ahead(&mut self, s: &Arc<Snapshot>) {
        self.w.look_ahead(s);
    }

    /// Everything submitted carried out as far as it goes, the card idle after: the time taken to build
    /// it, and to the card's end. Err: the card stopped, with what it held.
    pub fn run(&mut self) -> Result<(std::time::Duration, std::time::Duration), String> {
        let t = std::time::Instant::now();
        self.w.drain();
        self.w.rest();
        let built = t.elapsed();
        let ok = self.w.idle();
        let mut last = None;
        while let Ok(d) = self.done.try_recv() {
            for &t in &d.tickets {
                self.w.host.flip_done(t);
            }
            match &mut self.spans {
                Some(l) => l.extend(&d.spans),
                None => d.spans.iter().for_each(|&(a, b)| [a, b].into_iter().for_each(|q| self.w.gpu.forget(gpu::Query::Time, q))),
            }
            self.w.shared.ended(&d.pieces);
            last = Some(d);
        }
        self.w.check_watchdog();
        if !ok {
            let (n, l) = last.map_or((0, Vec::new()), |d| d.said(24, true));
            return Err(format!("the card stopped answering; the last submission held {n} commands:\n    {}", l.join("\n    ")));
        }
        Ok((built, t.elapsed()))
    }

    /// What comes again of the frame last flipped (`Host::repeats`), done again over the memory and the images as they are now, the card idle
    /// before and after: how many recordings, and the milliseconds the card worked on them. `last`: not wanted any more.
    pub fn again(&mut self, last: bool) -> Result<(usize, f64), String> {
        let gpu = self.w.gpu;
        let (mut l, _held) = self.w.shared.repeat(0, self.w.frame, last, None, &[], None, true)?;
        let n = l.len();
        let clock = [gpu.query(gpu::Query::Time), gpu.query(gpu::Query::Time)];
        for (at, q) in [0, n + 1].into_iter().zip(clock) {
            let mut c = gpu.commands()?;
            q.into_iter().for_each(|q| c.note_time(q));
            l.insert(at, c.finish());
        }
        let mut failed = None;
        let s = self.w.space.submit_to(Side::Main, 0, l, &mut || true, Default::default(), &mut |e| failed = Some(e))?;
        if !gpu.wait(s) {
            return Err("the card stopped answering in work done again".into());
        }
        if let Some(e) = failed {
            return Err(e);
        }
        let at = clock.map(|q| q.and_then(|q| gpu.answer(gpu::Query::Time, q)));
        Ok((n, if let [Some(a), Some(b)] = at { b.saturating_sub(a) as f64 * gpu.caps.timestamps_ns / 1e6 } else { 0.0 }))
    }

    /// What `again` would do, in words, in order (with `order`).
    pub fn kept(&self) -> Vec<String> {
        self.w.shared.kept_said()
    }

    /// The work from here on may be done again, or none is (`again`; else asked for at each flip).
    pub fn between(&mut self) {
        self.w.next_frame();
    }

    /// Who records, for what looks at commands one by one (not with a crew).
    fn here(&mut self) -> Option<&mut Recorder> {
        self.w.here.as_deref_mut()
    }

    /// The work ends with the `n`th dispatch of `program` (or draw of that vertex program): what comes after is taken but not recorded, so that images
    /// stay as they were then.
    pub fn until(&mut self, program: u64, n: u32) {
        if let Some(r) = self.here() {
            r.until = Some((program, n.max(1)));
        }
    }

    /// `Programs::probe`.
    pub fn probe(&mut self, program: u64, pc: u32, reg: u32) {
        self.w.programs.probe(program, pc, reg);
    }

    /// From here on the card's clock is noted after each dispatch and pass (`times`).
    pub fn time(&mut self) {
        if let Some(r) = self.here() {
            r.times.get_or_insert_default();
        }
    }

    /// This program's dispatches are left out from here on (one that runs wild in a looped replay, over what the last round left).
    pub fn skip(&mut self, program: u64) {
        self.w.shared.skip.store(program, Relaxed);
    }

    /// From here on only the draws into the targets with this one among them (the engine's geometry pass) are carried out: the
    /// same again and again over what the last whole round left, for a profiler. 0: all again.
    pub fn only(&mut self, target: u64) {
        if let Some(r) = self.here() {
            r.only = target;
        }
    }

    /// In `times`, each dispatch of this program by itself, with its groups and user data.
    pub fn detail(&mut self, program: u64) {
        if let Some(r) = self.here() {
            r.detail = program;
        }
    }

    /// From here on every barrier names everything there is (as until 2026-12-22), or no more (to compare the two in turns).
    pub fn whole(&mut self, on: bool) {
        if let Some(r) = self.here() {
            r.whole = on;
        }
    }

    /// From here on vertex programs made for their buffers' formats (2, made at once), or the general ones (0): `Programs::fixed`.
    pub fn formats(&mut self, how: u32) {
        self.w.shared.programs.fixes.store(how, Relaxed);
    }

    /// From now on: how long the card is at work on each submission.
    pub fn busy(&mut self, on: bool) {
        self.w.shared.clock.store(on, Relaxed);
        self.spans = on.then(Vec::new);
    }

    /// Milliseconds the card worked on the submissions since (all of them done).
    pub fn worked(&mut self) -> f64 {
        let l = self.spans.as_mut().map(std::mem::take).unwrap_or_default();
        let at = |q: u32| self.w.gpu.answer(gpu::Query::Time, q);
        let mut l: Vec<(u64, u64)> = l.into_iter().filter_map(|(b, e)| Some((at(b)?, at(e)?))).collect();
        // (What both queues worked on at once counts once.)
        l.sort_unstable();
        let (mut all, mut to) = (0, 0);
        for (b, e) in l {
            all += e.saturating_sub(b.max(to));
            to = to.max(e);
        }
        all as f64 * self.w.gpu.caps.timestamps_ns / 1e6
    }

    /// From now on: everything carried out is noted in order, with every command that makes work wait.
    pub fn order(&mut self) {
        if let Some(r) = self.here() {
            r.order = Some(Vec::new());
        }
    }

    /// What was noted since.
    pub fn ordered(&mut self) -> Vec<String> {
        self.here().and_then(|r| r.order.take()).unwrap_or_default()
    }

    /// No more of that (after `times`, which gives the marks taken back).
    pub fn untime(&mut self) {
        self.times();
        if let Some(r) = self.here() {
            r.times = None;
        }
    }

    /// What the work of the last `run` took on the card: each kind of work (a dispatch's program, a pass's targets),
    /// how often it came, how many draws or dispatches, microseconds in all; the longest first. A piece ends when all
    /// before it is done, so that barriers count to the work after them.
    pub fn times(&mut self) -> Vec<(String, u32, u32, f64)> {
        let l = self.here().and_then(|r| r.times.replace(Vec::new())).unwrap_or_default();
        let ns = self.w.gpu.caps.timestamps_ns;
        let mut by: HashMap<String, (u32, u32, f64)> = HashMap::new();
        let mut before = None;
        self.pieces.clear();
        for (q, what) in l {
            let Some(at) = self.w.gpu.answer(gpu::Query::Time, q) else { continue };
            if let (Some(b), false) = (before, what.is_empty()) {
                self.pieces.push(format!("{:9.2} {what}", at.saturating_sub(b) as f64 * ns / 1e3));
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
        let parked: Vec<String> = self.w.queues.iter().filter_map(|q| q.parked.map(|w| format!("queue {:#x} at {}", q.state.id, self.w.describe(w)))).collect();
        format!("left out: {}; {}; parked: {}", self.w.shared.left_line(), self.w.programs.line(), if parked.is_empty() { "none".into() } else { parked.join(", ") })
    }
}

enum Step {
    Parked,
    Ended,
}

enum Do {
    Next,
    /// A draw (true), a dispatch or a clear.
    Work(bool),
    /// A dispatch with work of the port's own behind it.
    Behind,
    /// Work, and this behind it (`depths`).
    Over(Vec<Behind>),
    /// The card's clock is wanted here (`Host::stamp`).
    Stamp(u32),
    /// The end of a frame, said later (`Host::ends_frame`).
    Held,
    /// A draw with commands of the port's own around it.
    Around(Box<Around>),
    Flipped(Option<Flip>),
    Call(usize, bool),
    Park,
    /// A wait met by work of the other queue's that isn't done: what follows comes after that piece.
    After(u64),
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
