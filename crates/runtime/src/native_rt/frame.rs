//! The new renderer's frame builder (step 1, the first native frame the fast way: the owner's
//! direction of 2026-12-17 evening, draw first, then make it right and fast). A whole frame of the
//! engine's commands as it recorded them (`agc::tape`: the submissions from one flip to the next)
//! is made into GPU work on a device of its own, on a thread of its own, beside the current
//! renderer while it learns to draw (`DS_HALF_DRAW=1`, docs/rebuild/TESTING.md).
//!
//! Every submission's registers are followed (calls, chains, the Agc branch, the context stack);
//! every `DS_HALF_DRAW_EVERY` seconds one frame is drawn: the engine's submitting thread is held
//! while the builder takes each of its submissions' memory as it stands (a frame capture), the
//! draws go into targets of its own (made from the colour and depth surfaces the registers name),
//! the programs translated and their records written as the current renderer does, plain 2D
//! textures made from the game's memory (other images read as zeros), the memory each record,
//! index buffer and indirect argument names copied to the card, the engine's GPU copies laid from
//! the copy hook. At the frame's flip its targets are written as pictures into the run folder
//! (`half-frames/half-frame-<frame>-<n>-<address>-<format>.png`). The frame's dispatches run too
//! (`DS_HALF_DRAW_COMPUTE`); targets, the storage images dispatches write and sampled views of
//! either are one image per memory address, depth targets sampled through their depth or stencil
//! aspect. Not yet: texture arrays, cubes and 3D textures from memory, the GPU's memory writes and
//! labels, presenting, every frame.

use super::memory;
use super::pages::{self, Pages};
use super::scan::{Ask, Cmd, Ready, Stage};
use super::shadow::{self, Guest, Prog};
use ::native::exec::{Exec, GfxPipe, Groups, ImageDesc, NImage, Pipe, Targets};
use ::native::record::{Registry, View, Writer};
use agc::tape::{List, Op, Snapshot};
use ash::vk;
use parking_lot::Mutex;
// (A command asks these tables some ten times: the port's quick hash, not the library's.)
use crate::gpu::fx::{Map as HashMap, Set as HashSet};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

/// `DS_HALF_DRAW=1`: the frame builder draws a frame every `DS_HALF_DRAW_EVERY` seconds (default 10).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::solo::on() || std::env::var("DS_HALF_DRAW").ok().as_deref() == Some("1"))
}

/// `DS_HALF_DRAW_BURST=<n>`: from the first courtyard-sized frame on, n frames drawn one after the
/// other (every other flip), the GPU's state carried from each to the next as the game's own frames
/// carry it; pictures of the last one.
fn burst() -> u32 {
    static B: OnceLock<u32> = OnceLock::new();
    *B.get_or_init(|| std::env::var("DS_HALF_DRAW_BURST").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

fn every() -> std::time::Duration {
    static S: OnceLock<u64> = OnceLock::new();
    std::time::Duration::from_secs(*S.get_or_init(|| std::env::var("DS_HALF_DRAW_EVERY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(10)))
}

/// A switch of the builder's that can change while the game runs: the environment's value until the
/// control channel's `half <switch> [<value>]` (`set_switch`), so that one run answers several
/// questions.
struct Knob<T: 'static> {
    env: &'static str,
    parse: fn(&str) -> T,
    now: std::sync::atomic::AtomicPtr<T>,
}

impl<T: 'static> Knob<T> {
    const fn new(env: &'static str, parse: fn(&str) -> T) -> Knob<T> {
        Knob { env, parse, now: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }
    }

    fn get(&self) -> &'static T {
        let p = self.now.load(std::sync::atomic::Ordering::Acquire);
        if p.is_null() {
            return self.set(&std::env::var(self.env).unwrap_or_default());
        }
        // SAFETY: only ever a leaked box of `set`.
        unsafe { &*p }
    }

    /// The value from now on. (The one before is left as it is, a few bytes: a reader may hold it.)
    fn set(&self, v: &str) -> &'static T {
        let p: *mut T = Box::into_raw(Box::new((self.parse)(v)));
        self.now.store(p, std::sync::atomic::Ordering::Release);
        // SAFETY: leaked just now.
        unsafe { &*p }
    }
}

/// Hexadecimal numbers with `;`, `,` or `+` between.
fn hexes(v: &str) -> Vec<u64> {
    v.split([',', ';', '+']).filter_map(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok()).collect()
}

/// Texels as `x,y;x,y`.
fn texels(v: &str) -> Vec<(u32, u32)> {
    v.split(';')
        .filter_map(|p| {
            let (x, y) = p.split_once(',')?;
            Some((x.trim().parse().ok()?, y.trim().parse().ok()?))
        })
        .collect()
}

/// Spans of memory as `address:bytes;address:bytes` (hex).
fn spans(v: &str) -> Vec<(u64, u64)> {
    let hex = |x: &str| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok();
    v.split([';', ',']).filter_map(|p| p.split_once([':', '+']).and_then(|(a, n)| Some((hex(a)?, hex(n)?)))).collect()
}

/// `<address>[;<bytes>]`: whole words, 20 bytes unless given, 64 at most.
fn words(v: &str) -> Option<(u64, u64)> {
    let mut it = v.split([',', ';']);
    let a = u64::from_str_radix(it.next()?.trim().trim_start_matches("0x"), 16).ok()?;
    let n = it.next().and_then(|x| x.trim().parse::<u64>().ok()).unwrap_or(20).clamp(4, 64);
    Some((a & !3, n & !3))
}

static K_TRACE: Knob<Vec<u64>> = Knob::new("DS_HALF_DRAW_TRACE", hexes);
static K_TRACE_PROG: Knob<Vec<u64>> = Knob::new("DS_HALF_DRAW_TRACE_PROG", hexes);
static K_ZERO: Knob<Vec<u64>> = Knob::new("DS_HALF_DRAW_ZERO", hexes);
static K_NANCHECK: Knob<Vec<u64>> = Knob::new("DS_HALF_DRAW_NANCHECK", hexes);
static K_NANCHECK_FRAME: Knob<Option<u64>> = Knob::new("DS_HALF_DRAW_NANCHECK_FRAME", |v| v.trim().parse().ok());
static K_PRECHECK: Knob<Vec<u64>> = Knob::new("DS_HALF_DRAW_PRECHECK", hexes);
static K_NANWATCH: Knob<Vec<u64>> = Knob::new("DS_HALF_DRAW_NANWATCH", hexes);
static K_NANFRAMES: Knob<Vec<u64>> = Knob::new("DS_HALF_DRAW_NANFRAMES", hexes);
static K_ZEROWATCH: Knob<Vec<u64>> = Knob::new("DS_HALF_DRAW_ZEROWATCH", hexes);
static K_JOBPROBE: Knob<Vec<u64>> = Knob::new("DS_HALF_DRAW_JOBPROBE", hexes);
static K_PROBES: Knob<Vec<(u32, u32)>> = Knob::new("DS_HALF_DRAW_PROBES", texels);
static K_DEPTHPROBE: Knob<Vec<(u32, u32)>> = Knob::new("DS_HALF_DRAW_DEPTHPROBE", texels);
static K_WORDPROBE: Knob<Option<(u64, u64)>> = Knob::new("DS_HALF_DRAW_WORDPROBE", words);
static K_STALECHECK: Knob<bool> = Knob::new("DS_HALF_DRAW_STALECHECK", |v| v.trim() == "1");
static K_OWNCHECK: Knob<bool> = Knob::new("DS_HALF_DRAW_OWNCHECK", |v| v.trim() == "1");
static K_DUMPMEM: Knob<Vec<(u64, u64)>> = Knob::new("DS_HALF_DRAW_DUMPMEM", spans);
static K_WATCHMEM: Knob<Vec<(u64, u64)>> = Knob::new("DS_HALF_DRAW_WATCHMEM", spans);
static K_READCHECK: Knob<bool> = Knob::new("DS_HALF_DRAW_READCHECK", |v| v.trim() == "1");
static K_CMPMEM: Knob<Vec<(u64, u64)>> = Knob::new("DS_HALF_DRAW_CMPMEM", spans);
static K_WAITAT: Knob<Vec<u64>> = Knob::new("DS_HALF_DRAW_WAITAT", hexes);
/// `half chain <frames>`: the chain of the next frames, alone (`solo::mark`), into the run's
/// `half-chain.csv`.
static K_CHAIN: Knob<u64> = Knob::new("DS_HALF_DRAW_CHAIN", |v| v.trim().parse().unwrap_or(0));
static K_GPROF: Knob<bool> = Knob::new("DS_HALF_DRAW_GPROF", |v| v.trim() == "1");
/// `half cost <frames>`: the walk's time in the next frames' draws and dispatches by program, in the log.
static K_COST: Knob<u32> = Knob::new("DS_HALF_DRAW_COST", |v| v.trim().parse().unwrap_or(0));
/// `half draws 1`: the next frame's draws by kind (targets, depth state) in the log.
/// With `half cost`: the places worked out (`Builder::work_out`), by what each came out as: how many, their time.
static WORKED: Mutex<std::collections::BTreeMap<String, (u64, u64)>> = Mutex::new(std::collections::BTreeMap::new());
/// What the last image asked for came out as (`Reg::image`), where `half cost` wants it.
static CAME_OUT: Mutex<String> = Mutex::new(String::new());
static WHY_NOT: Mutex<String> = Mutex::new(String::new());
static COSTING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `half steps <frames>`: the next frames' commands in the order walked, list by list, each step with the
/// memory and images it touches, and the CPU's words copied before each section, into the run's
/// `half-steps.txt`.
static K_STEPS: Knob<u32> = Knob::new("DS_HALF_DRAW_STEPS", |v| v.trim().parse().unwrap_or(0));
static K_DRAWS: Knob<bool> = Knob::new("DS_HALF_DRAW_DRAWS", |v| v.trim() == "1");
static K_WATCHJUMP: Knob<Option<f32>> = Knob::new("DS_HALF_DRAW_WATCHJUMP", |v| v.trim().parse().ok());

/// The control channel's `half <switch> [<value>]`: a switch of the builder's by its environment
/// name without `DS_HALF_DRAW_`, in either case; no value clears it.
pub fn set_switch(name: &str, value: &str) -> Result<(), String> {
    match name.to_ascii_uppercase().as_str() {
        "TRACE" => _ = K_TRACE.set(value),
        "TRACE_PROG" => _ = K_TRACE_PROG.set(value),
        "ZERO" => _ = K_ZERO.set(value),
        "NANCHECK" => _ = K_NANCHECK.set(value),
        "NANCHECK_FRAME" => _ = K_NANCHECK_FRAME.set(value),
        "PRECHECK" => _ = K_PRECHECK.set(value),
        "NANWATCH" => _ = K_NANWATCH.set(value),
        "NANFRAMES" => _ = K_NANFRAMES.set(value),
        "ZEROWATCH" => _ = K_ZEROWATCH.set(value),
        "JOBPROBE" => _ = K_JOBPROBE.set(value),
        "PROBES" => _ = K_PROBES.set(value),
        "DEPTHPROBE" => _ = K_DEPTHPROBE.set(value),
        "WORDPROBE" => _ = K_WORDPROBE.set(value),
        "STALECHECK" => _ = K_STALECHECK.set(value),
        "OWNCHECK" => _ = K_OWNCHECK.set(value),
        "DUMPMEM" => _ = K_DUMPMEM.set(value),
        "WATCHMEM" => _ = K_WATCHMEM.set(value),
        "WATCHJUMP" => _ = K_WATCHJUMP.set(value),
        "READCHECK" => _ = K_READCHECK.set(value),
        "GPROF" => _ = K_GPROF.set(value),
        "COST" => _ = K_COST.set(value),
        "CHAIN" => _ = K_CHAIN.set(value),
        "DRAWS" => _ = K_DRAWS.set(value),
        "STEPS" => _ = K_STEPS.set(value),
        "WAITAT" => _ = K_WAITAT.set(value),
        "CMPMEM" => _ = K_CMPMEM.set(value),
        _ => return Err(format!("no switch '{name}' of the frame builder to set while it runs")),
    }
    Ok(())
}

/// The capture: 0 waiting for a flip to begin a frame after, 1 taking the frame's submissions, 2
/// the builder busy with one (or waiting for its time).
static CAPTURE: AtomicU8 = AtomicU8::new(2);

/// A shot the test script asked for (`dsport-shot: <name>`, the current renderer's at the next
/// flip): the builder takes that frame too, its pictures named after it.
static SHOT: Mutex<Option<String>> = Mutex::new(None);

/// `DS_HALF_DRAW_CONTINUOUS=1`: from the builder's start on, every frame taken, one after
/// the other with no flip between left out, so that what the GPU carries from frame to frame
/// (histories, exposure, the fog's accumulation) is the builder's own from the game's reset of it
/// on: the engine waits for the builder at every submission then.
static CONTINUOUS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The builder's device and executor are there.
static STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The builder draws every frame beside the current renderer (`pages`).
pub fn beside() -> bool {
    on() && continuous_on()
}

/// Continuous and not started yet: the engine's submission is handed to the builder after the
/// current renderer has it, whose start the builder's waits for.
pub fn starting() -> bool {
    on() && continuous_on() && !STARTED.load(std::sync::atomic::Ordering::Acquire)
}

fn continuous_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::solo::on() || std::env::var("DS_HALF_DRAW_CONTINUOUS").ok().as_deref() == Some("1"))
}

/// The title loads a world (`hle::kernel::fs`, its "Loading world" line).
pub fn level_load() {
    if on() && continuous_on() && !CONTINUOUS.swap(true, Relaxed) {
        crate::info!("half: frame builder: every frame taken from the level load on (DS_HALF_DRAW_CONTINUOUS=1)");
    }
}

/// The test script's shot (`hle::kernel::fs`): the builder takes the frame from the next flip on.
pub fn shot(name: &str) {
    // (Alone the window's own shot is the builder's picture; every image of the frame beside it, many
    // seconds of writing, only with `DS_HALF_DRAW_IMAGES=1`.)
    if on() && (!super::solo::on() || std::env::var("DS_HALF_DRAW_IMAGES").ok().as_deref() == Some("1")) {
        *SHOT.lock() = Some(name.to_string());
        // (`DS_HALF_DRAW_DUMP_OLD=1`: the current renderer's images of that moment dumped too,
        // `frame-<flip>/` in the run folder, to compare with the builder's raw ones.)
        if std::env::var("DS_HALF_DRAW_DUMP_OLD").ok().as_deref() == Some("1") {
            super::exec::request_frame_dump();
        }
    }
}

/// Where a frame's time goes in the builder (ns): its walk of the submissions, records written,
/// memory taken (uploads), textures made, draws and dispatches recorded on the executor, the
/// command processor's effects, draw plans, the frame's end (submit and wait for its GPU), and the
/// time waiting for the engine's next submission. Timed in the last `PROF_FRAMES` of every 30 and logged
/// then: some ten readings a command, of all frames they were 0.6 of the 12.6 ms it worked in one (run
/// 20261220-000225).
static PROF: [AtomicU64; 21] = [const { AtomicU64::new(0) }; 21];
static PROF_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
const PROF_FRAMES: u64 = 2;
const PROF_NAMES: [&str; 21] = ["walk", "records", "uploads", "textures", "draws", "dispatches", "effects", "plans", "end", "waiting", "record writes", "buffers and claims", "sources", "marking", "placing", "copies", "looks", "claims", "submits", "points", "between frames"];
pub(super) struct Prof(usize, u64);
impl Prof {
    pub(super) fn new(i: usize) -> Prof {
        if PROF_ON.load(Relaxed) { Prof(i, ticks()) } else { Prof(usize::MAX, 0) }
    }
}
impl Drop for Prof {
    fn drop(&mut self) {
        if let Some(p) = PROF.get(self.0) {
            p.fetch_add(ticks().wrapping_sub(self.1), Relaxed);
        }
    }
}

/// A cheap clock for `Prof`, some ten readings a command: the processor's counter where it has one
/// the program can read, else nanoseconds.
fn ticks() -> u64 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: every x86-64 processor has it.
    return unsafe { core::arch::x86_64::_rdtsc() };
    #[cfg(not(target_arch = "x86_64"))]
    {
        static T: OnceLock<std::time::Instant> = OnceLock::new();
        T.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
    }
}

/// Nanoseconds a tick of `ticks`, measured since the first call.
fn ns_a_tick() -> f64 {
    static T: OnceLock<(std::time::Instant, u64)> = OnceLock::new();
    let &(t, c) = T.get_or_init(|| (std::time::Instant::now(), ticks()));
    let n = ticks().wrapping_sub(c);
    if n < 1 << 20 { 1.0 } else { t.elapsed().as_nanos() as f64 / n as f64 }
}

/// `DS_HALF_DRAW_SHOW=1` (with `DS_HALF_DRAW_CONTINUOUS=1`): the window shows the builder's
/// pictures. After each frame its display buffer is read back (`PICTURE`), and the current
/// renderer, at its next flip, puts it into its own display image before handing that to its
/// presenter (`take_picture`): the newest the builder finished, a frame behind at most.
pub fn show_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() && std::env::var("DS_HALF_DRAW_SHOW").ok().as_deref() == Some("1"))
}

/// The builder's newest picture: its frame, the display buffer's address, size, format, texels.
static PICTURE: Mutex<Option<(u64, u64, u32, u32, i32, Vec<u8>)>> = Mutex::new(None);
static PICTURES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The builder's newest picture not yet taken, of this size and format (`show_on`): its frame and
/// texels.
pub fn take_picture(width: u32, height: u32, format: i32) -> Option<(u64, Vec<u8>)> {
    let mut g = PICTURE.lock();
    match g.as_ref() {
        Some(p) if p.2 == width && p.3 == height && p.4 == format => {
            let p = g.take()?;
            PICTURES[1].fetch_add(1, Relaxed);
            Some((p.0, p.5))
        }
        _ => None,
    }
}

/// Texture data arriving in memory (`native_rt::watch::maker_write`: the texture makers and the
/// streaming's reads), for the builder's textures made from memory before it: read again.
static ARRIVALS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Texture data the makers or the streaming wrote to [base, base+len).
pub fn texture_arrived(base: u64, len: u64) {
    if on() && len > 0 {
        let mut g = ARRIVALS.lock();
        if g.len() < 1 << 16 {
            g.push((base, len));
        }
    }
}

/// Textures from files as the engine's loaders tell them (`half::streaming`): the texture's memory, its
/// descriptor, and the slices of it the file came into (the first, how many; None: the texture itself).
static FILED: Mutex<Vec<(u64, [u32; 8], Option<(u32, u32)>)>> = Mutex::new(Vec::new());

pub fn texture_filed(base: u64, desc: [u32; 8], slices: Option<(u32, u32)>) {
    if on() && base != 0 {
        let mut g = FILED.lock();
        if g.len() < 1 << 16 {
            g.push((base, desc, slices));
        }
    }
}

/// The engine's GPU copies from staging memory (`half::copies`), their sources' bytes as the
/// copies were recorded, while a frame is to be taken: given to the next submission taken, whose
/// memory they are laid over (when the builder runs no compute, `DS_HALF_DRAW_COMPUTE=0`).
static COPIES: Mutex<Vec<(u64, Vec<u8>)>> = Mutex::new(Vec::new());
static COPIED: AtomicU64 = AtomicU64::new(0);

/// `DS_HALF_DRAW_EQUAL_GE=1` (a diagnosis): the material pass's EQUAL depth test made
/// greater-or-equal.
fn equal_ge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_HALF_DRAW_EQUAL_GE").ok().as_deref() == Some("1"))
}

/// `DS_HALF_DRAW_STENCIL_OFF=1` (diagnosis): no stencil test for draws that write no depth (the
/// material passes and decals), to tell a stencil test that fails from draws that write nothing
/// (the dark fog: the packed G-buffer emptied after the material classes change). And at a shot,
/// the stencil tests of the draws into the packed G-buffer (10cbb00000) counted by kind.
fn stencil_off() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_HALF_DRAW_STENCIL_OFF").ok().as_deref() == Some("1"))
}

/// `DS_HALF_DRAW_COMPUTE=<n>`: the frames' dispatches from frame n on (1, the default; 0 none, the
/// engine's GPU copies then laid from the copy hook instead).
fn compute_from() -> Option<u64> {
    static ON: OnceLock<Option<u64>> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("DS_HALF_DRAW_COMPUTE").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
        Some(0) => None,
        Some(n) => Some(n),
        None => Some(1),
    })
}

/// A GPU copy the engine records (`half::copies`, in its thread): `dst` gets the `bytes` at `src`.
pub fn note_copy(dst: u64, src: u64, bytes: u64) {
    if !on() || CAPTURE.load(Relaxed) == 2 || bytes == 0 || bytes > (64 << 20) || !crate::gpu::cp::guest_readable(src, bytes) {
        return;
    }
    let mut q = COPIES.lock();
    if q.iter().map(|c| c.1.len() as u64).sum::<u64>() + bytes > (256 << 20) {
        return;
    }
    q.push((dst, unsafe { std::slice::from_raw_parts(src as *const u8, bytes as usize) }.to_vec()));
}
static TX: OnceLock<Mutex<std::sync::mpsc::Sender<Item>>> = OnceLock::new();

enum Item {
    /// A submission: its registers followed; drawn while a frame is taken, the engine's thread
    /// held until its memory has been taken (the third); alone its moment (`solo::moment`) and its
    /// commands, made ready by the scan's thread.
    Submission(u32, Arc<Snapshot>, Option<(std::sync::mpsc::SyncSender<()>, Vec<(u64, Vec<u8>)>)>, u32, Option<Arc<super::scan::Stream>>),
    /// The frame's last submission went over.
    End,
    /// Alone: something is asked of it at its next point (`solo::fetches`).
    Wake,
}

/// Alone: the builder, if it waits for the engine, looks at what it is asked for.
pub fn wake() {
    if let Some(tx) = TX.get() {
        let _ = tx.lock().send(Item::Wake);
    }
}

/// A submission being walked: its sections (`scan`), the next one, and the one it is in with the next
/// command there; whether it is drawn, the frame it came in.
struct Cursor {
    /// The submission it came in, and what it stopped at last.
    sub: u64,
    late: String,
    /// Alone: what it reads from here on the CPU wrote before this moment (`Pages::moment`).
    moment: u32,
    /// Since when it stands at the same wait.
    since: Option<std::time::Instant>,
    stream: Arc<super::scan::Stream>,
    /// The next of its sections, and the one it is in.
    next: usize,
    now: Option<Arc<super::scan::Section>>,
    body: Option<Box<super::scan::Body>>,
    at: usize,
    /// The next of the section's steps (`scan::Step`).
    step: usize,
    drawing: bool,
    frame: u64,
}

impl Cursor {
    fn new(stream: Arc<super::scan::Stream>, drawing: bool, frame: u64, sub: u64, moment: u32) -> Cursor {
        Cursor { sub, late: String::new(), moment, since: None, stream, next: 0, now: None, body: None, at: 0, step: 0, drawing, frame }
    }

    fn position(&self) -> (usize, usize) {
        (self.next, self.at)
    }
}

/// What a section's commands refer to, apart from them (`scan::Body`).
struct Room<'a> {
    words: &'a mut Vec<u32>,
    asks: &'a [Ask],
    uses: &'a [super::scan::Use],
    spans: &'a [super::scan::Span],
    read: &'a [u32],
    seq: u64,
    seen: Seen<'a>,
}

/// The memory seen to as the section began: read (whole pages, from and to, in order) and written.
#[derive(Clone, Copy)]
struct Seen<'a> {
    reads: &'a [(u64, u64)],
    writes: &'a [(&'static Prog, u32, u64, u64)],
}

impl Seen<'_> {
    fn read(&self, a: u64, n: u64) -> bool {
        let i = self.reads.partition_point(|r| r.1 <= a);
        n == 0 || self.reads.get(i).is_some_and(|r| r.0 <= a && r.1 >= a.saturating_add(n))
    }

    fn written(&self, a: u64, n: u64) -> bool {
        self.writes.iter().any(|w| (w.2, w.3) == (a, n))
    }
}

impl Room<'_> {
    fn user(&self, s: &Stage) -> User {
        let mut u = User([0; 32], s.user.1 as usize);
        u.0[..u.1].copy_from_slice(&self.words[s.user.0 as usize..][..u.1]);
        u
    }
}

/// A command's record: the scan's, in the stream's words, or one the builder wrote itself.
enum Rec {
    There(u32, u32),
    Own(Vec<u32>),
}

impl Rec {
    fn words<'a>(&'a self, room: &'a Room) -> &'a [u32] {
        match self {
            Rec::There(at, n) => &room.words[*at as usize..][..*n as usize],
            Rec::Own(v) => v,
        }
    }
}

/// `DS_HALF_DRAW_LISTOF=<text>` (a diagnosis): the first three submissions with a marker that begins
/// with it, each command as the engine recorded it (the movies' decoder marks its lists "BinkGPU").
fn list_marked(s: &Snapshot, queue: u32) -> bool {
    static WANT: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    static N: AtomicU64 = AtomicU64::new(0);
    let Some(want) = WANT.get_or_init(|| std::env::var("DS_HALF_DRAW_LISTOF").ok().filter(|v| !v.is_empty()).map(String::into_bytes)) else { return false };
    let marked = |l: &List| l.iter().any(|(e, w)| matches!(e.op, Op::Private { op: 2 | 3 | 4 | 5 | 6, .. }) && w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>().windows(want.len()).any(|w| w == &want[..]));
    if N.load(Relaxed) >= 3 || !s.lists.iter().any(marked) || N.fetch_add(1, Relaxed) >= 3 {
        return false;
    }
    for (k, l) in s.lists.iter().enumerate() {
        crate::info!("half: frame builder: list: queue {queue:#x}, list {k} of {}, {} commands", s.lists.len(), l.len());
        for (e, w) in l.iter() {
            let w = &w[..w.len().min(12)];
            match e.op {
                Op::Set { space, reg, .. } => crate::info!("half: frame builder: list:   {space:?} {reg:#x} <- {w:x?}"),
                Op::Effect { op, .. } => crate::info!("half: frame builder: list:   effect {op:#x} {w:x?}"),
                Op::Private { op, .. } => crate::info!("half: frame builder: list:   private {op} {w:x?}"),
                o => crate::info!("half: frame builder: list:   {o:x?} {w:x?}"),
            }
        }
    }
    true
}

/// Counts: frames drawn, draws drawn, draws left out (no program, no plan, no pipeline, no record),
/// dispatches left out, bytes copied to the card, submissions taken.
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

pub(super) fn has_flip(s: &Snapshot) -> bool {
    s.flips()
}

/// `DS_HALF_ALONE=1`: a submission handed to the builder (in the engine's thread, which goes on at
/// once); its number.
pub fn submit_alone(queue: u32, snap: &Arc<Snapshot>) -> u64 {
    let tx = TX.get_or_init(|| {
        CONTINUOUS.store(true, Relaxed);
        CAPTURE.store(1, Relaxed);
        let (tx, rx) = std::sync::mpsc::channel();
        let _ = std::thread::Builder::new().name("half-frame".into()).spawn(move || run(rx));
        Mutex::new(tx)
    });
    COUNTS[6].fetch_add(1, Relaxed);
    super::solo::delay(super::solo::Stage::Engine);
    let g = tx.lock();
    let n = super::solo::handed();
    super::solo::mark("handed", n, queue as u64);
    // (Through the scan's thread, which hands its commands on, `commands`.)
    super::scan::hand(n, queue, snap, super::solo::moment());
    drop(g);
    n
}

/// Alone: a submission's commands, made ready by the scan's thread, for the builder.
pub(super) fn commands(queue: u32, snap: Arc<Snapshot>, stream: Arc<super::scan::Stream>, moment: u32, flip: bool) {
    let Some(tx) = TX.get() else { return };
    let g = tx.lock();
    let _ = g.send(Item::Submission(queue, snap, None, moment, Some(stream)));
    if flip {
        let _ = g.send(Item::End);
    }
}

/// A submission's kept commands (`shadow::submit`, in the engine's thread): taken while a frame is
/// captured, from the flip before it to its own flip.
pub fn submit(queue: u32, snap: &Arc<Snapshot>) {
    // (The engine's first submission has the look-up tables it computes once on the GPU: joined 20 s
    // later, the builder read the occlusion volumes' table as zeros and the ground around the player
    // was in full shadow, run 20261218-170901.)
    if !on() {
        return;
    }
    let tx = TX.get_or_init(|| {
        // (Continuous: every frame taken from this first submission on.)
        if continuous_on() {
            CONTINUOUS.store(true, Relaxed);
            CAPTURE.store(1, Relaxed);
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let _ = std::thread::Builder::new().name("half-frame".into()).spawn(move || run(rx));
        Mutex::new(tx)
    });
    match CAPTURE.load(Relaxed) {
        1 => {
            // (A frame capture: the engine waits while the builder takes this submission's
            // memory, as it stands now, before the current renderer sees it and lets the engine
            // reuse it.)
            COUNTS[6].fetch_add(1, Relaxed);
            let flip = has_flip(snap);
            let (atx, arx) = std::sync::mpsc::sync_channel(1);
            let copies = std::mem::take(&mut *COPIES.lock());
            {
                let g = tx.lock();
                let _ = g.send(Item::Submission(queue, snap.clone(), Some((atx, copies)), 0, None));
                if flip {
                    // (Continuous: the next frame taken from this flip on, none left out.)
                    if !CONTINUOUS.load(Relaxed) {
                        CAPTURE.store(2, Relaxed);
                    }
                    let _ = g.send(Item::End);
                }
            }
            let _ = arx.recv_timeout(std::time::Duration::from_secs(60));
        }
        c => {
            if c == 2 {
                COPIES.lock().clear();
            }
            let _ = tx.lock().send(Item::Submission(queue, snap.clone(), None, 0, None));
            if (c == 0 || CONTINUOUS.load(Relaxed)) && has_flip(snap) {
                CAPTURE.store(1, Relaxed);
            }
        }
    }
}

/// For the status report.
pub fn status() -> String {
    if !on() {
        return String::new();
    }
    let c = |i: usize| COUNTS[i].load(Relaxed);
    format!(
        "    half: frame builder: {} frames drawn, {} draws and {} dispatches drawn, {} draws left out (no program {}, no plan {}, no pipeline {}, no record {}: dispatches' too), {} dispatches left out, {} waiting for their pipeline, {} MiB copied to the card ({} MiB of them the engine's GPU copies); {} textures made ({} MiB, {} of them from memory partly mapped, {} from the GPU's), {} put off for the budget, {} image reads as zeros, {} views put in the heap ({} given back unused); {} copies of colour texels into depth targets, {} the other way; {} images cleared by fills; memory waits met while polled {}, given up {}; {} depth clears by fills of their HTILE; queues stopped at memory waits {} times, walked on past one {} times; {} textures' streamed-in levels read again, {} textures read again after data arrived in them; its pictures for the window {} made, {} shown\n",
        c(0),
        c(1),
        c(5),
        c(2),
        LEFT[0].load(Relaxed),
        LEFT[1].load(Relaxed),
        LEFT[2].load(Relaxed),
        LEFT[3].load(Relaxed),
        c(3),
        LATER.load(Relaxed),
        c(4) >> 20,
        COPIED.load(Relaxed) >> 20,
        TEX_COUNTS[0].load(Relaxed),
        TEX_COUNTS[1].load(Relaxed) >> 20,
        TEX_COUNTS[4].load(Relaxed),
        TEX_COUNTS[5].load(Relaxed),
        TEX_COUNTS[2].load(Relaxed),
        TEX_COUNTS[3].load(Relaxed),
        VIEWS_MADE.load(Relaxed),
        VIEWS_BACK.load(Relaxed),
        ALIAS_COPIES[0].load(Relaxed),
        ALIAS_COPIES[1].load(Relaxed),
        FILL_CLEARS.load(Relaxed),
        WAITS_MET.load(Relaxed),
        WAITS_GIVEN_UP.load(Relaxed),
        DEPTH_CLEARS.load(Relaxed),
        WAITS_HELD.load(Relaxed),
        WAITS_FORCED.load(Relaxed),
        TEX_REFRESHED.load(Relaxed),
        TEX_ARRIVED.load(Relaxed),
        PICTURES[0].load(Relaxed),
        PICTURES[1].load(Relaxed)
    )
}

static LEFT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Depth targets cleared by a fill of their HTILE.
static DEPTH_CLEARS: AtomicU64 = AtomicU64::new(0);
/// Textures whose levels streamed in after they were made, read again; and whose memory texture
/// data arrived in (`ARRIVALS`), read again.
static TEX_REFRESHED: AtomicU64 = AtomicU64::new(0);
static TEX_ARRIVED: AtomicU64 = AtomicU64::new(0);
/// Memory waits a queue stopped at (its label not written yet), and walked past at a frame's end.
static WAITS_HELD: AtomicU64 = AtomicU64::new(0);
/// Alone: memory waits the CPU had released, not a command of the builder's.
static WAITS_RELEASED: AtomicU64 = AtomicU64::new(0);
static WAITS_FORCED: AtomicU64 = AtomicU64::new(0);
/// Image reads given zeros, by reason: the reads and the textures' addresses.
static ZERO_REASONS: Mutex<std::collections::BTreeMap<String, (u64, HashSet<u64>)>> = Mutex::new(std::collections::BTreeMap::new());
/// At a shot's frame: each texture given zeros listed (address, view's dimension, its line).
static LIST_ZEROS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static ZERO_LIST: Mutex<Vec<(u64, u8, String)>> = Mutex::new(Vec::new());
/// Diagnosis: a frame's draws into colour targets by (first colour target, its format, depth
/// target, its format, depth test, write, compare, first write mask, a depth clear).
static COLOUR_DRAWS: Mutex<std::collections::BTreeMap<(u64, i32, u64, i32, bool, bool, i32, u8, bool), (u32, u64, u64)>> = Mutex::new(std::collections::BTreeMap::new());
/// At a shot: the draws by their first colour target, depth compare and stencil state (test,
/// front face's fail, pass and depth-fail operations, compare, reference, compare and write masks).
static STENCIL_DRAWS: Mutex<std::collections::BTreeMap<(u64, i32, bool, [i32; 4], [u32; 3]), (u32, u64, u64)>> = Mutex::new(std::collections::BTreeMap::new());
/// Draws the plan refused, by its reason.
static PLAN_REFUSALS: Mutex<std::collections::BTreeMap<&'static str, u64>> = Mutex::new(std::collections::BTreeMap::new());

/// `DS_HALF_DRAW_WAITS=1`: memory waits polled (`effect`). Off by default: with them polled in
/// continuous mode the title came too slowly for the test script's continue step, which failed,
/// and the game stayed at the title (run 20261218-040149).
fn waits_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_HALF_DRAW_WAITS").ok().as_deref() == Some("1"))
}

/// `DS_HALF_DRAW_LATE=<frame>` (a diagnosis): from this frame on, the lists walked only after the
/// engine's thread went on from their submission.
fn late_from() -> u64 {
    static ON: OnceLock<u64> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_HALF_DRAW_LATE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(u64::MAX))
}

/// Whether a label's word is the one the builder's own commands wrote last (`own`: the frame they did
/// and how often so far), or guest memory's. Theirs for as long as the current renderer's write by the
/// same command has not come to guest memory (`arrived` times so far); from then on guest memory's: the
/// engine's queue semaphores are words of a ring the CPU clears before it gives one out again (the
/// builder's 1 of a slot's last use met every wait at once, run 20261218-075150). Judged by guest
/// memory from the next frame on, whatever had arrived, a frame's label held its old value now and
/// then: every queue's lists were put aside and walked after the game had gone on and filled their
/// inputs anew, and a movie broke from that frame on (run 20261219-012200, frame 140). A write not
/// seen to arrive in 8 frames counts as arrived.
fn label_is_ours(own: Option<(u64, u64)>, frame: u64, arrived: u64) -> bool {
    own.is_some_and(|(f, n)| f == frame || (arrived < n && frame < f + 8))
}

/// Memory waits met while the builder polled them (the CPU released them), and given up.
static WAITS_MET: AtomicU64 = AtomicU64::new(0);
static WAITS_GIVEN_UP: AtomicU64 = AtomicU64::new(0);

/// The engine's fill kernel (the current renderer's `FILL_KERNEL`).
const FILL_KERNEL: u64 = 0xd5c6_4cac_c06f_6307;
/// Images cleared by fills (fast clears of their metadata, zero fills of their memory).
static FILL_CLEARS: AtomicU64 = AtomicU64::new(0);

/// A colour target's clear colour from CB_COLOR_CLEAR_WORD0/1 as its format packs it.
fn clear_value(f: vk::Format, w: [u32; 2]) -> vk::ClearColorValue {
    use vk::Format as F;
    let h = |x: u32| super::exec::f16_to_f32((x & 0xFFFF) as u16);
    let b = |x: u32, k: u32| ((x >> (8 * k)) & 0xFF) as f32 / 255.0;
    match f {
        F::R16G16B16A16_SFLOAT => vk::ClearColorValue { float32: [h(w[0]), h(w[0] >> 16), h(w[1]), h(w[1] >> 16)] },
        F::R16G16_SFLOAT | F::R16_SFLOAT => vk::ClearColorValue { float32: [h(w[0]), h(w[0] >> 16), 0.0, 0.0] },
        F::R32_SFLOAT | F::R32G32_SFLOAT => vk::ClearColorValue { float32: [f32::from_bits(w[0]), f32::from_bits(w[1]), 0.0, 0.0] },
        F::R32_UINT | F::R32G32_UINT | F::R32_SINT | F::R32G32_SINT => vk::ClearColorValue { uint32: [w[0], w[1], 0, 0] },
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB | F::R8_UNORM | F::R8G8_UNORM => vk::ClearColorValue { float32: [b(w[0], 0), b(w[0], 1), b(w[0], 2), b(w[0], 3)] },
        F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => vk::ClearColorValue { float32: [b(w[0], 2), b(w[0], 1), b(w[0], 0), b(w[0], 3)] },
        F::R16G16_UNORM | F::R16_UNORM => vk::ClearColorValue { float32: [(w[0] & 0xFFFF) as f32 / 65535.0, (w[0] >> 16) as f32 / 65535.0, 0.0, 0.0] },
        F::A2B10G10R10_UNORM_PACK32 => vk::ClearColorValue { float32: [(w[0] & 0x3FF) as f32 / 1023.0, ((w[0] >> 10) & 0x3FF) as f32 / 1023.0, ((w[0] >> 20) & 0x3FF) as f32 / 1023.0, (w[0] >> 30) as f32 / 3.0] },
        _ => vk::ClearColorValue { uint32: [w[0], w[1], 0, 0] },
    }
}

/// A hash of some of the game's memory (FNV-1a over its words), to tell whether it changed.
pub(super) fn piece_hash(b: &[u8]) -> u64 {
    // (Four lanes, each its own chain, joined at the end: a quarter of one chain's time.)
    const P: u64 = 0x0100_0000_01b3;
    let mut h = [0xcbf2_9ce4_8422_2325u64, 0x9e37_79b9_7f4a_7c15, 0xc2b2_ae3d_27d4_eb4f, 0x1656_67b1_9e37_79f9];
    let mut it = b.chunks_exact(32);
    for c in &mut it {
        for (k, hk) in h.iter_mut().enumerate() {
            let w = u64::from_le_bytes([c[8 * k], c[8 * k + 1], c[8 * k + 2], c[8 * k + 3], c[8 * k + 4], c[8 * k + 5], c[8 * k + 6], c[8 * k + 7]]);
            *hk = (*hk ^ w).wrapping_mul(P);
        }
    }
    for c in it.remainder().chunks_exact(8) {
        h[0] = (h[0] ^ u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])).wrapping_mul(P);
    }
    let mut x = h[0];
    for &hk in &h[1..] {
        x = (x ^ hk).wrapping_mul(P).rotate_left(29);
    }
    x
}

/// A pipeline made at the command that needed it took over 30 ms since `t`: not one the preparation
/// made. Named, the first 80 of them: each is a stutter at its first use.
fn slow_made(t: std::time::Instant, what: impl FnOnce() -> String) {
    static N: AtomicU64 = AtomicU64::new(0);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    if ms > 30.0 && N.fetch_add(1, Relaxed) < 80 {
        crate::info!("half: frame builder: a pipeline not prepared, made at its use in {ms:.0} ms: {}", what().chars().take(400).collect::<String>());
    }
}

/// None of the switches that trace, watch or change single commands in every frame is on (those that act at a
/// shot alone: `Builder::plain`).
fn nothing_asked() -> bool {
    K_WAITAT.get().is_empty() && trace_bases().is_empty() && K_TRACE_PROG.get().is_empty() && precheck_progs().is_empty() && nan_bases().is_empty() && nan_watch().is_empty() && zero_watch().is_none() && K_WATCHJUMP.get().is_none() && !later() && !stencil_off() && !equal_ge()
}

/// `DS_HALF_ASIDE`: the first work of a frame beside the end of the frame before (`Builder::begin_aside`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum AsideHow {
    Off,
    /// A trial of what it brings, by the list that wrote the engine's first label last frame, without asking
    /// whether it may (`DS_HALF_ASIDE=try`).
    Try,
}

fn aside_how() -> AsideHow {
    static H: OnceLock<AsideHow> = OnceLock::new();
    *H.get_or_init(|| match std::env::var("DS_HALF_ASIDE").ok().as_deref() {
        Some("try") => AsideHow::Try,
        _ => AsideHow::Off,
    })
}

/// Draws and dispatches left for a later frame, their pipeline built after this one.
static LATER: AtomicU64 = AtomicU64::new(0);

fn run(rx: std::sync::mpsc::Receiver<Item>) {
    // (With the renderer's other threads: on their CPUs, and known to the sampler.)
    crate::thread::pin_native();
    // (Its device only after the current renderer's. Continuous, the engine waits meanwhile with its
    // first submission; else the builder joins the game 20 s later.)
    let t0 = std::time::Instant::now();
    let solo = super::solo::on();
    while !solo && !super::exec::ready() && t0.elapsed() < std::time::Duration::from_secs(120) && !crate::gpu::shutting_down() {
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    if !continuous_on() {
        std::thread::sleep(std::time::Duration::from_secs(20));
    }
    if solo {
        super::exec::solo_start();
        ::native::gpu::WANT_ASIDE.store(aside_how() != AsideHow::Off, Relaxed);
    }
    let mut gpu = match ::native::gpu::Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            crate::error!("half: frame builder: no device: {e}");
            return;
        }
    };
    if solo {
        // (The programs and pipelines the preparation made: the same ones, marks and all.)
        let dir = super::native_cache();
        let stored = ::native::store::device_for_store() && gpu.open_store(dir.join("native-store"), ::native::store::budget());
        let tr = ::native::exec::trcache::open(dir.join("native-translations"));
        crate::info!("half: frame builder: alone (DS_HALF_ALONE=1): the current renderer gets no submission; the prepared pipelines {}, the translations {}", if stored { "opened" } else { "NOT opened" }, tr.unwrap_or_else(|| "not kept".into()));
    } else if let Some(p) = pcache_file() {
        let (n, over) = gpu.load_pipeline_cache_capped(p.clone(), 2 << 30);
        crate::info!("half: frame builder: its pipeline cache {}: {n} bytes read{}", p.display(), if over { " (over 2 GiB: started empty)" } else { "" });
    }
    let name = gpu.name.clone();
    let ex = match Exec::new(gpu, super::exec::SPAN_BASE, super::exec::SPAN_END - super::exec::SPAN_BASE) {
        Ok(mut x) => {
            // (The current renderer's held pages read too: no other source for them here.)
            x.upload_held = true;
            // (A submission's uploads in front of it; `DS_HALF_DRAW_INPLACE=1` in their places.)
            x.upload_ahead = std::env::var("DS_HALF_DRAW_INPLACE").ok().as_deref() != Some("1");
            x
        }
        Err(e) => {
            crate::error!("half: frame builder: no executor: {e}");
            return;
        }
    };
    if solo {
        crate::info!("half: frame builder on ({name}): alone, every frame");
    } else {
        crate::info!("half: frame builder on ({name}): a frame of the kept commands drawn every {} s beside the current renderer", every().as_secs());
    }
    // (Continuous: every frame from here on, the title's and the level load's too.)
    if continuous_on() {
        crate::info!("half: frame builder: every frame taken from the engine's first submission on, which waited {:.1} s for the builder's start (DS_HALF_DRAW_CONTINUOUS=1)", t0.elapsed().as_secs_f64());
    }
    let mut ex = ex;
    if solo {
        let _ = super::BUDGET.set(ex.gpu.budget());
        super::exec::marks_on(&mut ex);
    }
    let _ = super::scan::PLACES.set(ex.places());
    let part = if solo || continuous_on() { ex.staging_part(memory::RING) } else { None };
    let mem = memory::start(Pages::new(), part);
    STARTED.store(true, std::sync::atomic::Ordering::Release);
    pages::start();
    let sync = std::env::var("DS_HALF_DRAW_SYNC").ok().as_deref() == Some("1");
    let mut b = Builder { ex, solo, acts: Default::default(), show: Default::default(), since: 0, ends: Default::default(), released: None, listing: false, writers: (solo && super::solo::returns() == super::solo::Returns::Check).then(HashMap::default), returned: [0; 3], back_by: Default::default(), stopped_at: String::new(), cmp_last: HashMap::default(), listed: false, gprof: false, cost: None, now_prog: (0, 0), told: None, rec_cost: HashMap::default(), tight_from: 0, aside: false, acts_apart: Default::default(),aside_due: false, put_off: Vec::new(), ex_said: [0; 7], gbuf_stencil: std::collections::BTreeMap::new(), nan_last: HashMap::default(), jobs: Vec::new(), word_vals: Vec::new(), zero_last: (u64::MAX, 0), zero_hit: false, probe_vals: Vec::new(), depth_vals: Vec::new(), built: (0, 0.0), fifo: HashMap::default(), labels: HashMap::default(), label_by: HashMap::default(), cur_sub: 0, force_wait: false, shot_waits: 0, shot_writes: 0, shot_args: 0, cur_queue: 0, draws_at_start: 0, prev_draws: 0, watched: HashSet::default(), watch_due: Vec::new(), watch_trace: Vec::new(), drawing: false, burst_left: 0, burst_done: false, shot: None, display: None, traced: HashSet::default(), traced_runs: HashMap::default(), effects: std::collections::BTreeMap::new(), traced_buffers: HashSet::default(), wait_budget: 100_000, readback: Vec::new(), force_trace: false, nan_due: Vec::new(), scan: Default::default(), maker: Some(Default::default()), memo: Memo::new(), is_plain: false, sites: Vec::new(), steps: Default::default(), stepping: false, again: 0, cpipes: HashMap::default(), near: vec![None; 256], drawn: HashMap::default(), quick: false, fresh: false, placed: Vec::new(), n: [0; 8], todo_g: Vec::new(), todo_c: Vec::new(), sync, lost: false, nth: 0, ended: Vec::new(), plan: None, pipes: HashMap::default(), imgs: Imgs::default(), views: HashMap::default(), mem, ring: Default::default(), moment: 0, ended_frames: 0, effects_now: Vec::new(), batch: pages::Copies::default(), same: None, recs: Default::default(), srcs: Default::default(), made_with: HashMap::default(), own_list: Vec::new(), watch_vals: Vec::new(), jumps: 0, own_seen: HashSet::default(), reads: Default::default(), frame_from: 0, said: pages::Stats::default(), sub_seq: 0, zero: Zeros::default(), tex: Texes::default(), frame: 0 };
    if solo {
        pages::look_ahead(b.mem.state.clone());
    }
    // (Index 0 of each kind of the heap a view of zeros and a sampler: an index nothing wrote is
    // never read.)
    {
        use rdna::translate::{ImageDim, NumClass};
        let mut reg = Reg { ex: &mut b.ex, zero: &mut b.zero, tex: None, imgs: None, trace: None, gpu_mem: None, miss: None, holds: Holds::Not };
        let _ = reg.sampler(&[0; 4], false);
        for storage in [false, true] {
            for class in [NumClass::Float, NumClass::Sint, NumClass::Uint] {
                let _ = reg.zero_view(View { dim: ImageDim::D2, class, depth: false, storage, mips: false });
            }
        }
    }
    let mut last = std::time::Instant::now();
    if !continuous_on() {
        CAPTURE.store(2, Relaxed);
    }
    loop {
        // Every submission's registers followed; the next frame taken at its time.
        let mut n = 0;
        let mut t0 = std::time::Instant::now();
        loop {
            if CAPTURE.load(Relaxed) == 2 && n == 0 && (last.elapsed() >= every() || SHOT.lock().is_some() || b.burst_left > 0) {
                b.shot = SHOT.lock().take();
                // (A burst's last frame taken as a shot, `burst`: its pictures and raw images, and
                // the current renderer's dump of the same moment with `DS_HALF_DRAW_DUMP_OLD=1`.)
                if b.burst_left == 1 && b.shot.is_none() {
                    b.shot = Some("burst".into());
                    if std::env::var("DS_HALF_DRAW_DUMP_OLD").ok().as_deref() == Some("1") {
                        super::exec::request_frame_dump();
                    }
                }
                CAPTURE.store(0, Relaxed);
                crate::info!("half: frame builder: frame {} taken from the next flip on{}", b.frame + 1, b.shot.as_ref().map_or(String::new(), |s| format!(" (the shot {s})")));
                LIST_ZEROS.store(b.shot.is_some(), Relaxed);
            }
            // (Continuous: every frame is taken, the capture never idle; a shot the script asked
            // for is this frame's when it begins.)
            if CONTINUOUS.load(Relaxed) && n == 0 && b.shot.is_none() {
                if let Some(s) = SHOT.lock().take() {
                    crate::info!("half: frame builder: frame {} taken as the shot {s}", b.frame + 1);
                    b.shot = Some(s);
                    LIST_ZEROS.store(true, Relaxed);
                }
            }
            let waited = std::time::Instant::now();
            // (Lists that wait for a label the CPU writes: looked at again meanwhile.)
            let got = rx.recv_timeout(std::time::Duration::from_millis(if b.fifo.is_empty() { 100 } else { 2 }));
            if n > 0 && PROF_ON.load(Relaxed) {
                PROF[9].fetch_add((waited.elapsed().as_nanos() as f64 / ns_a_tick()) as u64, Relaxed);
            }
            match got {
                Ok(Item::Submission(q, s, ack, moment, stream)) => {
                    let drawing = ack.is_some() || solo;
                    b.drawing = drawing;
                    b.sub_seq += 1;
                    super::solo::mark("walk", b.sub_seq, q as u64);
                    // (One of its own for each of the engine's: the next one's uploads go in front
                    // of its commands, `Exec::upload_ahead`, and the card begins meanwhile.)
                    {
                        let _p = Prof::new(18);
                        b.submit_now();
                    }
                    // (Beside the current renderer each submission is a moment of its own.)
                    let moment = if solo { moment } else { super::solo::moment() };
                    b.moment = moment;
                    if b.drawing && n == 0 {
                        t0 = std::time::Instant::now();
                        b.frame_from = moment;
                        // (`half gprof 1`: this frame on the card, command by command.)
                        if *K_GPROF.get() {
                            b.gprof = b.ex.gprof_begin().is_ok();
                            K_GPROF.set("");
                        }
                    }
                    n += b.drawing as usize;
                    let ack = ack.map(|(a, copies)| {
                        b.lay_copies(&copies);
                        a
                    });
                    let flip = ack.is_some() && has_flip(&s);
                    // (Its programs traced whole, as at a shot.)
                    b.listed = list_marked(&s, q);
                    b.texture_arrivals();
                    if !b.jobs.is_empty() {
                        let seq = b.sub_seq;
                        for (j, v, _) in b.jobs.iter_mut() {
                            if let Some(now) = job_words(*j) {
                                if now != *v {
                                    static N: AtomicU64 = AtomicU64::new(0);
                                    if N.fetch_add(1, Relaxed) < 400 {
                                        crate::info!("half: frame builder: job probe: at submission {seq} the job at {j:#x} holds {now:x?}, was {v:x?}");
                                    }
                                    *v = now;
                                }
                            }
                        }
                        if b.shot.is_none() && b.jobs.len() > 0 && b.jobs.iter().all(|x| seq > x.2 + 400) {
                            b.jobs.clear();
                        }
                    }
                    {
                        let _p = Prof::new(0);
                        // (Beside the current renderer made ready here, the engine held meanwhile.)
                        let stream = stream.unwrap_or_else(|| b.scan.list(0, q, &s, moment));
                        b.submit_cursor(q, Cursor::new(stream, drawing, b.frame, b.sub_seq, moment));
                        // (Nothing found left for after the engine goes on.)
                        b.flush_uploads();
                    }
                    b.drawing = false;
                    // (`DS_HALF_DRAW_STALECHECK=1`: at a shot, before the engine goes on from the
                    // frame's last submission, the memory the builder put on its card this frame
                    // compared with the CPU's.)
                    if ack.is_some() && b.shot.is_some() && flip && *K_STALECHECK.get() {
                        b.stale_check();
                    }
                    if ack.is_some() && b.shot.is_some() && flip && *K_OWNCHECK.get() {
                        b.own_check();
                    }
                    if ack.is_some() && b.shot.is_some() && flip && !K_DUMPMEM.get().is_empty() {
                        b.dump_memory();
                    }
                    if let Some(a) = ack {
                        let _ = a.send(());
                    }
                    if solo {
                        let _p = Prof::new(19);
                        super::solo::mark("walked", b.sub_seq, 0);
                        b.point();
                        super::solo::walked(b.sub_seq);
                        super::solo::mark("sent", b.sub_seq, super::solo::sent());
                    }
                }
                Ok(Item::End) => break,
                Ok(Item::Wake) => b.point(),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if !b.fifo.is_empty() {
                        b.submit_now();
                        if !solo {
                            b.moment = super::solo::moment();
                        }
                        b.pump();
                        if solo {
                            b.unstick();
                        }
                        b.flush_uploads();
                        b.point();
                    }
                }
                Err(_) => return,
            }
        }
        last = std::time::Instant::now();
        let between = Prof::new(20);
        if solo {
            super::solo::mark("frame", b.frame + 1, 0);
            if super::solo::chain_over() {
                pages::lands_said();
                crate::info!("half: alone: the chain of the last frames written: half-chain.csv");
            }
            if *K_CHAIN.get() > 0 {
                super::solo::chain(*K_CHAIN.get());
                K_CHAIN.set("");
            }
        }
        // (Submissions still waiting on labels from frames before: walked on.)
        b.unstick();
        b.point();
        if solo {
            let landed = super::exec::solo_tidy();
            // (The check: whose memory the results brought back lie in, and what the rule keeps of it.)
            if b.writers.is_some() {
                for p in landed {
                    let e = b.back_by.entry(crate::engine::owner(p << 12)).or_insert((0, 0, u64::MAX, 0));
                    *e = (e.0 + 1, e.1 + pages::goes_back(p) as u64, e.2.min(p << 12), e.3.max(p << 12));
                }
                if b.frame % 30 == 29 {
                    let names = crate::engine::names();
                    let l: Vec<String> = std::mem::take(&mut b.back_by).into_iter().map(|(o, (n, r, lo, hi))| format!("allocator {o:#x} {}: {:.0} pages, {:.0} by the rule, within {lo:#x}..{hi:#x}", names.get(&o).map_or("", |s| s.as_str()), n as f64 / 30.0, r as f64 / 30.0)).collect();
                    crate::info!("half: alone: return check: a frame's results by whose memory they lie in: {}", l.join("; "));
                }
            }
        }
        let items = vec![(); n];
        {
            let _pe = Prof::new(8);
            if let Err(e) = b.ex.flush() {
                crate::warn!("half: frame builder: the frame's work not submitted: {e}");
            }
            if solo {
                // (Two frames on their way at most. What no command named for 8 frames, the soonest
                // `sweep` gives anything back, the card is through with.)
                b.ends.push_back(b.ex.lane_submitted(0));
                while b.ends.len() > 2 {
                    let v = b.ends.pop_front().unwrap_or(0);
                    if let Err(e) = b.ex.wait_value(v) {
                        crate::error!("half: alone: the card's frame not done: {e}");
                        break;
                    }
                }
            } else {
                let _ = b.ex.wait_idle();
            }
        }
        b.frame += 1;
        if std::mem::take(&mut b.gprof) {
            b.gpu_profile();
        }
        if !b.gbuf_stencil.is_empty() {
            let list: Vec<String> = std::mem::take(&mut b.gbuf_stencil).into_iter().map(|((t, op, r, m, z), n)| format!("{n}: test {t} compare {op} ref {r:#x} mask {m:#x} depth compare {z}")).collect();
            crate::info!("half: frame builder: frame {}: the draws into the packed G-buffer by stencil test: {}", b.frame, list.join("; "));
        }
        if *K_READCHECK.get() {
            let mem = b.mem.clone();
            let mut g = mem.lock();
            g.pages.trail.get_or_insert_default();
            b.reads.check(&mut b.ex, &g.pages, b.frame);
        }
        // (`DS_HALF_DRAW_WATCHMEM`: the watched memory after the frame; at a jump the frame as a shot.)
        if !K_WATCHMEM.get().is_empty() && b.watch_memory() && b.jumps < 4 {
            b.jumps += 1;
            let shot = b.shot.replace(format!("jump{}", b.jumps));
            b.own_check();
            b.pictures();
            b.shot = shot;
        }
        if !K_CMPMEM.get().is_empty() {
            b.compare_memory();
        }
        b.own_list.clear();
        b.own_seen.clear();
        if let Some(w) = &mut b.writers {
            // (What the rule of what goes back would not have seen, by the program whose range the
            // word lies in, the smallest of the newest.)
            let found = pages::unseen();
            let mut by: HashMap<(u64, u64), (u32, (u64, u32, u32), u64, u32)> = HashMap::default();
            for x in &found {
                let at = w.iter().filter(|(k, _)| x.0 >= k.0 && x.0 < k.0 + k.1).max_by_key(|(k, f)| (**f, u64::MAX - k.1)).map_or((0, 0, 0, 0, 0), |(k, f)| (k.2, k.1, k.0, f.0, f.1));
                // (In a block given out after the card's write: the look ran ahead of that news, which
                // comes before any command that reads the block, and then all of it goes.)
                if pages::given_lately(x.0).iter().any(|g| g.2 >= at.4) {
                    continue;
                }
                by.entry((at.0, at.1)).or_insert((0, *x, at.2, at.4)).0 += 1;
            }
            static N: AtomicU64 = AtomicU64::new(0);
            for ((h, size), (n, (a, v, g), base, m)) in by {
                if N.fetch_add(1, Relaxed) < 400 {
                    crate::info!(
                        "half: alone: return check: frame {}: {n} words the CPU wrote again where the card had changed them and nothing went back: the first {a:#x}, {v:#x} over {g:#x}; in {base:#x}+{size:#x} of program {h:016x}, its submission's moment {m}, now {}; blocks given out there (address, bytes, moment) {:x?}; the allocation kept {:x?}",
                        b.frame,
                        super::solo::moments(),
                        pages::given_lately(a),
                        crate::half::allocs::holding(a)
                    );
                }
            }
            let at = b.frame;
            w.retain(|_, f| f.0 + 120 > at);
        }
        // (`DS_HALF_DRAW_NANFRAMES`: the watched images' values not finite after the frame.)
        for &base in nan_frames() {
            let keys: Vec<TKey> = b.imgs.by_base.get(&base).cloned().unwrap_or_default();
            for k in keys {
                if let Some((bad, nz)) = b.nan_scan(k) {
                    let key = (base, k.1 as u32, k.2, k.3);
                    let before = b.nan_last.insert(key, bad).unwrap_or(0);
                    if bad != before {
                        crate::info!("half: frame builder: nan frames: frame {}: {base:#x} {:?} {}x{}: {bad} not finite (was {before}), {nz} finite and not zero", b.frame, vk::Format::from_raw(k.1), k.2, k.3);
                    }
                }
            }
        }
        // (`DS_HALF_DRAW_SHOW=1`: the frame's picture for the window; `DS_HALF_DRAW_FLIPS=1`: beside
        // the current renderer's of the same flip.)
        if show_on() || super::flipcheck::on() {
            if let Some(a) = b.display {
                let at = b.imgs.by_base.get(&a).cloned().unwrap_or_default();
                if let Some(&k) = at.iter().max_by_key(|k| k.2 as u64 * k.3 as u64) {
                    if let Some((img, fmt, _)) = b.imgs.targets.get(&k) {
                        let bytes = k.2 as u64 * k.3 as u64 * crate::gpu::images::texel_bytes(*fmt) as u64;
                        let raw = b.ex.read_level(img, 0, 0, 1, bytes);
                        if let (Ok(raw), true) = (&raw, super::flipcheck::on()) {
                            if let Some(bgra) = super::images::shown_bgra(*fmt, raw) {
                                super::flipcheck::picture(super::flipcheck::Who::Builder, b.frame, k.2, k.3, &bgra);
                            }
                        }
                        if let (Ok(raw), true) = (raw, show_on()) {
                            *PICTURE.lock() = Some((b.frame, a, k.2, k.3, fmt.as_raw(), raw));
                            if PICTURES[0].fetch_add(1, Relaxed) == 0 {
                                crate::info!("half: frame builder: its first picture for the window (frame {}, {}x{} {:?}): from now the window shows its pictures (DS_HALF_DRAW_SHOW=1)", b.frame, k.2, k.3, fmt);
                            }
                        }
                    }
                }
            }
        }
        // (Every 30th frame: where the frames' time went since.)
        PROF_ON.store(b.frame % 30 >= 30 - PROF_FRAMES, Relaxed);
        if b.frame % 30 == 0 {
            let ms = ns_a_tick() / PROF_FRAMES as f64 / 1e6;
            let parts: Vec<String> = PROF.iter().zip(PROF_NAMES).map(|(t, n)| format!("{n} {:.1}", t.swap(0, Relaxed) as f64 * ms)).collect();
            crate::info!("half: frame builder: a frame's time in the last {PROF_FRAMES} frames, ms: {}", parts.join(", "));
            {
                let s = &b.ex.stats;
                let now = [s.gpu_busy_ns, s.gpu_timed, s.full_barriers, s.light_barriers, s.passes, s.dispatches, s.draws];
                let d: Vec<f64> = now.iter().zip(b.ex_said).map(|(x, y)| (x - y) as f64 / 30.0).collect();
                b.ex_said = now;
                crate::info!("half: frame builder: on the card a frame in the last 30: busy {:.1} ms in {:.1} command buffers; {:.0} full and {:.0} light barriers, {:.0} passes, {:.0} dispatches, {:.0} draws; {:.0} steps between the game's waits, {:.0} of them behind a barrier", d[0] / 1e6, d[1], d[2], d[3], d[4], d[5], d[6], b.steps.n[0] as f64 / 30.0, b.steps.n[1] as f64 / 30.0);
                b.steps.n = [0; 2];
                // (`DS_NATIVE_BARRIER_SITES=1`: who asks for the barriers.)
                let sites = ::native::exec::barrier_sites();
                if !sites.is_empty() {
                    let had = std::mem::take(&mut b.sites);
                    let of = |f: &str, l: u32| had.iter().find(|x| x.0 == f && x.1 == l).map_or(0, |x| x.2);
                    let mut v: Vec<(String, f64)> = sites.iter().map(|&(f, l, n)| (format!("{}:{l}", f.rsplit(['/', '\\']).next().unwrap_or(f)), (n - of(f, l)) as f64 / 30.0)).filter(|x| x.1 >= 0.5).collect();
                    v.sort_by(|a, b| b.1.total_cmp(&a.1));
                    crate::info!("half: frame builder: full barriers a frame in the last 30 by who asked first: {}", v.iter().take(24).map(|(s, n)| format!("{s} {n:.0}")).collect::<Vec<_>>().join(", "));
                    b.sites = sites;
                }
            }
            if solo {
                let (n, ms, up) = super::solo::reads();
                crate::info!("half: alone: in the last 30 frames {n} of the game's reads of its results waited {ms:.0} ms in all, {up} given up; {} of its card's waits the CPU had released; {} pictures so far not shown for want of a slot", WAITS_RELEASED.swap(0, Relaxed), b.show.skipped);
                let r = super::exec::solo_returned();
                let d: Vec<f64> = r.iter().zip(b.returned).map(|(x, y)| (x - y) as f64 / 30.0).collect();
                b.returned = r;
                let (fr, fms) = super::solo::frees();
                let kept = crate::engine::kept_frees();
                let f = [0, 1].map(|i| FETCHED[i].swap(0, Relaxed));
                if f[0] > 0 {
                    crate::info!("half: alone: in the last 30 frames guest memory fetched from the card {} times, {} pages", f[0], f[1]);
                }
                crate::info!("half: alone: a frame in the last 30: {:.0} pages of results back in guest memory ({:.0} KiB of them written), {:.0} lost (the ring full); in all 30 the engine waited {fr} times before it freed a frame's memory, {fms:.0} ms; {} frees put off so far, {:.1} ms each, {} not, at most {} MiB taken meanwhile", d[0], d[1] / 256.0, d[2], kept.0, kept.2, kept.1, kept.3);
            }
            if solo {
                let a = b.mem.state.clone();
                let d = [0, 1, 2, 3, 4, 5, 6].map(|i| a.ahead[i].swap(0, Relaxed) as f64 / 30.0);
                let s = super::scan::STATS.each_ref().map(|x| x.swap(0, Relaxed));
                crate::info!("half: alone: a frame in the last 30: {:.0} records gathered ahead by the scan, {:.0} left to the builder, {:.0} written again by it: results had come to their tables since; {:.0} sections made in {:.2} ms of all threads, {:.1} by the builder itself, {:.2} ms waited for one; their ranges {:.0} read, {:.0} written, {:.0} of the card's pages", s[6] as f64 / 30.0, s[7] as f64 / 30.0, std::mem::take(&mut b.again) as f64 / 30.0, s[14] as f64 / 30.0, s[11] as f64 / 30e6, s[12] as f64 / 30.0, s[13] as f64 / 30e6, s[8] as f64 / 30.0, s[9] as f64 / 30.0, s[10] as f64 / 30.0);
                if b.mem.ahead() {
                    let m = memory::STATS.each_ref().map(|x| x.swap(0, Relaxed) as f64 / 30.0);
                    crate::info!("half: alone: memory seen to ahead, a frame in the last 30: {:.2} ms, {:.1} MiB gathered, {:.2} batches without room; {:.1} ranges only the builder knew of, {:.2} of them with parts of later sections', {:.2} of those written; {:.2} stops behind a section", m[0] / 1e6, m[1] / 1048576.0, m[2], m[3], m[4], m[5], m[6]);
                }
                let m = std::mem::take(&mut b.memo.n).map(|x| x as f64 / 30.0);
                crate::info!("half: alone: images and samplers, a frame in the last 30: {:.0} asked for, {:.0} of them worked out{}", m[0], m[1], if memo_how() == super::scan::How::Check { format!("; checked: {} of {} known ones would be another now", MEMO_CHECKED[1].load(Relaxed), MEMO_CHECKED[0].load(Relaxed)) } else { String::new() });
                let mv = MOVED.each_ref().map(|x| x.load(Relaxed));
                if mv != [0; 2] {
                    crate::info!("half: scan check: tables read at their copy's source so far: {} as the card has them, {} not", mv[0], mv[1]);
                }
                let c = super::scan::CHECKED.each_ref().map(|x| x.swap(0, Relaxed));
                crate::info!("half: alone: lists scanned for what they write, a frame in the last 30: {:.1} in {:.2} ms, {:.0} ranges; in all 30 may write anything: {} for a table behind the card, {} for a wait the CPU had not released, {} for a branch{}", s[0] as f64 / 30.0, s[1] as f64 / 30e6, s[2] as f64 / 30.0, s[3], s[4], s[5], if c[0] > 0 { format!("; checked: {} ranges written, {} of them not told; so far {} commands with values in the game's memory, {} of them others by then", c[0], c[1], super::tape::VALUES[0].load(Relaxed), super::tape::VALUES[1].load(Relaxed)) } else { String::new() });
                let w = [0, 1, 2, 3, 4].map(|i| pages::BACK_WHY[i].swap(0, Relaxed));
                if w.iter().sum::<u64>() > 0 {
                    crate::info!("half: alone: in the last 30 frames these pages began to go back: {} of small written ranges, {} of the arrays the game reads, {} the CPU wrote words in, {} it was told to have written in, {} asked for", w[0], w[1], w[2], w[3], w[4]);
                }
                crate::info!("half: alone: looked at ahead, a frame in the last 30: {:.1} rounds of {:.2} ms, {:.0} looks over {:.0} MiB, {:.0} pages found written, {:.0} of its GPU's compared, {:.0} with none of the CPU's", d[0], d[1] / 1e6 / d[0].max(0.01), d[2], d[3], d[4], d[5], d[6]);
            }
            let (m, o) = (b.mem.lock().pages.stats, b.said);
            b.said = m;
            let d = |x: u64, y: u64| (x - y) as f64 / 30.0;
            crate::info!(
                "half: frame builder: memory a frame in the last 30: {:.1} MiB copied to the card; {:.0} looks over {:.0} MiB, {:.0} pages found written; {:.0} pages of its GPU's compared word by word, {:.0} with none of the CPU's, {:.0} runs of words that were, {:.0} pages the current renderer was not through with ({} frames of its through, {} of the builder's); {:.1} blocks given out again over {:.0} pages of its GPU's; {:.1} MiB nothing could tell of; {:.1} pages read through the current renderer's holds; {} pages' words kept, {} words of the current renderer's stored in them so far; looks that gave up waiting {}; {:.0} pages that became its GPU's, their words kept, {:.0} of them nobody had written: not copied; {} writes of the CPU's in such pages so far",
                d(m.bytes, o.bytes) / 1048576.0,
                d(m.looks, o.looks),
                d(m.windows, o.windows),
                d(m.written, o.written),
                d(m.own, o.own),
                d(m.own_same, o.own_same),
                d(m.own_runs, o.own_runs),
                d(m.unsettled, o.unsettled),
                pages::COMMITTED.load(Relaxed),
                b.frame,
                d(m.blocks, o.blocks),
                d(m.afresh, o.afresh),
                d(m.untold, o.untold),
                d(m.through, o.through),
                pages::KEPT_PAGES.load(Relaxed),
                pages::LANDED_WORDS.load(Relaxed),
                super::ww::HALF_GAVE_UP.load(Relaxed),
                d(m.kept, o.kept),
                d(m.bare, o.bare),
                pages::STRAYS.load(Relaxed),
            );
            crate::info!(
                "half: frame builder: frame {}: {} views in the heap ({} made, {} given back so far), {} T#s named; {} textures held ({} MiB; {} made, {} given up), read from its GPU's memory {} times so far, again after data arrived {}, levels streamed in {}; {} images the GPU writes ({} MiB); {} image reads as zeros so far; {} dispatches drawn and {} left out, draws left out: no program {}, no plan {}, no pipeline {}, no record {} (dispatches' too)",
                b.frame,
                b.zero.by.len(),
                VIEWS_MADE.load(Relaxed),
                VIEWS_BACK.load(Relaxed),
                b.tex.index.len(),
                b.tex.by_id.len(),
                b.tex.images.iter().flatten().map(|m| m.img.bytes).sum::<u64>() >> 20,
                TEX_COUNTS[0].load(Relaxed),
                TEX_GONE.load(Relaxed),
                TEX_COUNTS[5].load(Relaxed),
                TEX_ARRIVED.load(Relaxed),
                TEX_REFRESHED.load(Relaxed),
                b.imgs.targets.len(),
                b.imgs.bytes() >> 20,
                TEX_COUNTS[3].load(Relaxed),
                COUNTS[5].load(Relaxed),
                COUNTS[3].load(Relaxed),
                LEFT[0].load(Relaxed),
                LEFT[1].load(Relaxed),
                LEFT[2].load(Relaxed),
                LEFT[3].load(Relaxed)
            );
        }
        // (`DS_HALF_ALLOCS=1`: whose memory it copied, over the last 120 frames.)
        if crate::half::allocs::on() && b.frame % 120 == 0 {
            for l in crate::half::allocs::copied_status(120) {
                crate::info!("half: frame builder: frame {}: memory copied: {l}", b.frame);
            }
        }
        b.counted();
        COUNTS[0].fetch_add(1, Relaxed);
        let built = std::mem::take(&mut b.built);
        crate::info!("half: frame builder: frame {} drawn from {} submissions in {:.0} ms: {} draws so far, {} left out, {} depth clears{}", b.frame, items.len(), t0.elapsed().as_secs_f64() * 1e3, COUNTS[1].load(Relaxed), COUNTS[2].load(Relaxed), DEPTH_CLEARS.load(Relaxed), if built.0 > 0 { format!("; {} pipelines built in it ({:.0} ms)", built.0, built.1) } else { String::new() });
        if built.0 > 0 {
            b.ex.gpu.save_pipeline_cache_async();
        }
        let drawn = COUNTS[1].load(Relaxed);
        b.prev_draws = drawn - b.draws_at_start;
        b.draws_at_start = drawn;
        if b.listing || b.shot.is_some() {
            let mut g = COLOUR_DRAWS.lock();
            if b.listing || b.shot.is_some() {
                for (k, (n, vh, ph)) in g.iter() {
                    crate::info!("half: frame builder: frame {}: {n} draws into colour {:x} ({}) with depth {:x} ({}), test {} write {} compare {} mask {:x} clear {}; the first vs {vh:016x} ps {ph:016x}", b.frame, k.0, k.1, k.2, k.3, k.4, k.5, k.6, k.7, k.8);
                }
            }
            g.clear();
        }
        // (The next frame's: the first ones, and one asked for while it runs.)
        b.listing = b.frame == 4 || *K_DRAWS.get();
        if *K_DRAWS.get() {
            K_DRAWS.set("");
        }
        // (A burst starts at the first frame of 4,000 draws or more, its pictures at its end.)
        if burst() > 0 && !b.burst_done && b.burst_left == 0 && COUNTS[1].load(Relaxed) >= 4000 && b.frame >= 2 {
            b.burst_left = burst();
            b.burst_done = true;
            crate::info!("half: frame builder: a burst of {} frames from frame {} on", burst(), b.frame + 1);
        }
        if b.burst_left > 0 {
            b.burst_left -= 1;
            b.hdr_stats();
        }
        if b.burst_left == 0 && (!CONTINUOUS.load(Relaxed) || b.shot.is_some() || (b.frame % 30 == 0 && !solo)) {
            b.pictures();
        }
        b.imgs.used.clear();
        let was_shot = b.shot.take().is_some();
        b.traced.clear();
        // (`DS_HALF_DRAW_TRACE`: the first traced address's 64 bytes as the builder's GPU holds
        // them after the frame, beside the CPU's.)
        for &t in trace_bases() {
            // (Continuous: at the shots, as the traces.)
            if CONTINUOUS.load(Relaxed) && !was_shot {
                break;
            }
            let a = t & !3;
            if let Ok(g) = b.ex.read_mirror(a, 64) {
                let gw: Vec<u32> = g.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                let host = crate::mem::host_readable(a, 64);
                let cw: Vec<u32> = if crate::gpu::cp::guest_readable(a, 64) || host { unsafe { std::slice::from_raw_parts(a as *const u32, 16) }.to_vec() } else { Vec::new() };
                crate::info!("half: frame builder: trace: frame {}: {a:#x} on the builder's GPU {gw:x?}, the CPU's {cw:x?} (mapped {}, host-readable {host}, guest-readable {})", b.frame, crate::mem::mapped(a, 64), crate::gpu::cp::guest_readable(a, 64));
            }
        }
        for (h, r, base) in std::mem::take(&mut b.readback) {
            let a = base & !3;
            if let Ok(g) = b.ex.read_mirror(a, 64) {
                let gw: Vec<u32> = g.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                let cw: Vec<u32> = if crate::gpu::cp::guest_readable(a, 64) { unsafe { std::slice::from_raw_parts(a as *const u32, 16) }.to_vec() } else { Vec::new() };
                crate::info!("half: frame builder: trace: frame {}: program {h:016x}'s resource {r} at {a:#x}: the builder's GPU {gw:x?}, the CPU's {cw:x?}", b.frame);
            }
        }
        if b.frame == 5 || was_shot {
            crate::info!("half: frame builder: frame {}'s command-processor effects by opcode (0x1xxxx: left out): {:x?}", b.frame, b.effects);
            crate::info!("half: frame builder: draws the plan refused so far, by reason: {:?}", PLAN_REFUSALS.lock());
            for ((col, zop, st, ops, rm), (n, vh, ph)) in std::mem::take(&mut *STENCIL_DRAWS.lock()) {
                crate::info!("half: frame builder: frame {}: {n} draws into {col:x} depth compare {zop} stencil test {st} ops (fail {}, pass {}, depth fail {}) compare {} ref {:#x} masks {:#x}/{:#x}; the first vs {vh:016x} ps {ph:016x}", b.frame, ops[0], ops[1], ops[2], ops[3], rm[0], rm[1], rm[2]);
            }
            let reasons: Vec<String> = ZERO_REASONS.lock().iter().map(|(r, (n, bases))| format!("{r}: {n} reads of {} textures", bases.len())).collect();
            crate::info!("half: frame builder: image reads given zeros so far, by reason: {reasons:?}");
            for (_, _, l) in ZERO_LIST.lock().drain(..) {
                crate::info!("half: frame builder: frame {}: given zeros: {l}", b.frame);
            }
        }
        LIST_ZEROS.store(false, Relaxed);
        b.effects.clear();
        b.shot_waits = 0;
        b.shot_writes = 0;
        b.depth_vals.clear();
        b.shot_args = 0;
        b.traced_buffers.clear();
        b.wait_budget = 100_000;
        for (h, n) in std::mem::take(&mut b.traced_runs) {
            crate::info!("half: frame builder: trace: frame {}: program {h:016x}: {} recorded, {} waiting for their pipeline, {} left out", b.frame, n[0], n[1], n[2]);
        }
        // (Alone the thread that sees to the sections' memory ends its frames itself.)
        b.ended_frames += 1;
        if !solo || !b.mem.ahead() {
            b.mem.lock().end_frame();
        }
        // (Not continuous: the frames till the next one drawn pass the card by.)
        if !CONTINUOUS.load(Relaxed) {
            b.mem.lock().pages.forget();
        }
        b.tex.bytes = 0;
        if b.frame % 32 == 0 || b.zero.tight() {
            b.sweep();
        }
        b.build_later();
        b.cost_end();
        b.steps_end();
        drop(between);
    }
}

struct Builder {
    ex: Exec,
    /// Alone (`solo`): what the game waits for since the last point, and the window's pictures.
    solo: bool,
    acts: super::solo::Acts,
    show: super::solo::Show,
    /// The draws and dispatches recorded since work last went to the card.
    since: u32,
    /// The last frames' last submissions (their values on the executor's timeline).
    ends: std::collections::VecDeque<u64>,
    /// The wait just met was released by the CPU (`label_wait`), on this address: looks from before it do
    /// not count.
    released: Option<u64>,
    /// This frame's draws are counted by kind (`COLOUR_DRAWS`).
    listing: bool,
    /// `DS_HALF_ALONE_RETURN=check`: the ranges programs wrote (address, bytes, program) and the last
    /// frame each did, with the moment of its submission.
    writers: Option<HashMap<(u64, u64, u64), (u64, u32)>>,
    /// With the check: the pages brought back by allocator (all, by the rule, the first, the last).
    back_by: std::collections::BTreeMap<u8, (u64, u64, u64, u64)>,
    /// What had gone back to guest memory at the last log line (`exec::solo_returned`).
    returned: [u64; 3],
    /// The wait the last list stopped at (`label_wait`).
    stopped_at: String,
    /// `DS_HALF_DRAW_CMPMEM`: how many words of each span differed last.
    cmp_last: HashMap<u64, u32>,
    /// This submission is one `DS_HALF_DRAW_LISTOF` lists.
    listed: bool,
    /// `half cost`: the frames left, those asked for, and by program (a draw's two) the commands, their
    /// time (`ticks`) and a pipeline's first one; the programs of the command walked now.
    cost: Option<(u32, u32, HashMap<(u64, u64), (u64, u64)>)>,
    now_prog: (u64, u64),
    /// `half steps`: the frames left and what was written so far.
    told: Option<(u32, String)>,
    /// With `half cost`, by program: records as the scan had made them, made again for a result that came to a
    /// table, made here altogether: how many of each and their time.
    rec_cost: HashMap<(u64, u64), [(u64, u64); 3]>,
    /// The frame the heap was found tight at, or at ease again (`sweep`).
    tight_from: u64,
    /// What is recorded now goes beside the first queue's work (`begin_aside`); that one's acts meanwhile.
    aside: bool,
    acts_apart: super::solo::Acts,
    /// The last of the labels it is for was just written.
    aside_due: bool,
    /// Copies of its list left for the first queue, whose source it reads instead.
    put_off: Vec<super::scan::Move>,
    /// A profile of this frame on the card is under way (`half gprof 1`), and the executor's counts
    /// as last logged.
    gprof: bool,
    ex_said: [u64; 7],
    /// The pipelines built during this frame (at the command that lacked them) and their time, ms.
    built: (u32, f64),
    /// `DS_HALF_DRAW_WORDPROBE`: the watched words as last read.
    word_vals: Vec<u32>,
    /// `DS_HALF_DRAW_NANFRAMES`: each watched image's last count of values not finite.
    nan_last: HashMap<(u64, u32, u32, u32), u64>,
    /// At a shot: the draws into the packed G-buffer by (stencil test, compare, reference, compare
    /// mask, depth compare).
    gbuf_stencil: std::collections::BTreeMap<(bool, i32, u32, u32, i32), u32>,
    /// `DS_HALF_DRAW_JOBPROBE`: the job blocks read at the shot's frame and their words then.
    jobs: Vec<(u64, [u32; 6], u64)>,
    /// `DS_HALF_DRAW_ZEROWATCH`: the last zero count and the commands since it changed; the
    /// command being recorded writes the image through a storage view.
    zero_last: (u64, u32),
    zero_hit: bool,
    probe_vals: Vec<u32>,
    /// `DS_HALF_DRAW_DEPTHPROBE`: the probes' last depth values.
    depth_vals: Vec<u32>,
    /// Each queue's submissions not walked to their end (the first stopped at a memory wait).
    fifo: HashMap<u32, std::collections::VecDeque<Cursor>>,
    /// The words the builder's commands wrote to labels (RELEASE_MEM, WRITE_DATA), by address,
    /// with the frame they wrote them in.
    labels: HashMap<u64, (u32, u64, u64)>,
    /// The list that wrote each last, and the one walked now (the engine's numbers).
    label_by: HashMap<u64, u64>,
    cur_sub: u64,
    /// Waits walked past without judging (`unstick`).
    force_wait: bool,
    /// At a shot: the waits and label writes logged so far, and the queue being walked.
    shot_waits: u32,
    shot_writes: u32,
    shot_args: u32,
    cur_queue: u32,
    /// The draws drawn before this frame (`COUNTS[1]` at its start) and in the frame before.
    draws_at_start: u64,
    prev_draws: u64,
    /// `DS_HALF_DRAW_NANWATCH`: the addresses found non-finite already (logged once a run).
    watched: HashSet<u64>,
    /// The watched addresses the command just recorded writes, with its program.
    watch_due: Vec<(u64, u64)>,
    /// The images that command's records named (their addresses), for the log at a find.
    watch_trace: Vec<(u64, bool, String)>,
    /// Drawing the submission walked (or only following its registers).
    drawing: bool,
    /// The test script's shot this frame is taken for.
    shot: Option<String>,
    /// `DS_HALF_DRAW_BURST`'s frames still to draw one after the other.
    burst_left: u32,
    burst_done: bool,
    /// The display buffer the frame's flip shows.
    display: Option<u64>,
    /// `DS_HALF_DRAW_TRACE`'s programs logged this frame.
    traced: HashSet<u64>,
    /// Their dispatches and draws this frame: recorded, waiting for a pipeline, left out.
    traced_runs: HashMap<u64, [u32; 3]>,
    /// The next record traced whole (a draw into a traced colour target's pixel program).
    force_trace: bool,
    /// `DS_HALF_DRAW_NANCHECK`: the programs and images to check after the command just recorded.
    nan_due: Vec<(u64, u64)>,
    /// `DS_HALF_DRAW_TRACE_PROG`'s written buffers to read back after the frame.
    readback: Vec<(u64, usize, u64)>,
    /// Microseconds left this frame for polling memory waits.
    wait_budget: u64,
    /// `DS_HALF_DRAW_TRACE`'s buffers named this frame (program, resource).
    traced_buffers: HashSet<(u64, usize)>,
    /// The frame's command-processor effects by opcode (0x1_0000 | op: left out).
    effects: std::collections::BTreeMap<u32, u32>,
    /// The programs' pipelines, each where it stays, and the last ones used by `Near`.
    cpipes: HashMap<(u64, u64, u32, u64), Option<Box<Pipe>>>,
    near: Vec<Option<(Near, *const Pipe)>>,
    /// The draws' pipelines used so far by what they are found by and their state's second of `PlanState::keys`.
    drawn: HashMap<(Drawn, u64), *const GfxPipe>,
    /// Nothing but the picture is asked of this section (`set_plain`): no trace, probe or check.
    quick: bool,
    /// No result of the card's came to the tables of the section's records since they were read (asked once,
    /// as it begins); and the places of its images and samplers found so far, each with `Imgs::stamp` then and
    /// one (0: none yet).
    fresh: bool,
    placed: Vec<Placed>,
    /// `COUNTS` since they were last told (`counted`).
    n: [u64; 8],
    /// The lists gone through here (beside the current renderer; alone its own thread does), and the
    /// records of a section nobody made yet when it is reached.
    scan: super::scan::Scan,
    maker: Option<Box<super::scan::Maker>>,
    /// The places given to images and samplers (`Memo`), and whether no trace or check wants more of the
    /// records than the scan's (`plain`), as of this section.
    memo: Memo,
    is_plain: bool,
    /// The barriers' askers as last logged (`DS_NATIVE_BARRIER_SITES`).
    sites: Vec<(&'static str, u32, u64)>,
    /// The steps recorded since the last barrier, and whether barriers go by them (`set_plain`).
    steps: ::native::exec::steps::Steps,
    stepping: bool,
    /// Records the scan had made that the builder wrote again: a result came to a table's page since.
    again: u64,
    /// Pipelines a frame lacked, built after it (not while the engine is held).
    todo_g: Vec<((u64, u64, u64), &'static Prog, Option<&'static Prog>, rdna::translate::Spec, Option<rdna::translate::Spec>, ::native::exec::GfxDesc)>,
    todo_c: Vec<((u64, u64, u32, u64), &'static Prog, rdna::translate::Spec)>,
    /// `DS_HALF_DRAW_SYNC=1`: each command waited for, the first the device was lost at named.
    sync: bool,
    lost: bool,
    nth: u64,
    /// Alone: the lists walked to their end since the last point (`solo::ended`), and with
    /// `DS_HALF_ALONE_SCAN=check` what the one being walked may write.
    ended: Vec<u64>,
    plan: Option<Arc<super::scan::Plan>>,
    pipes: HashMap<(u64, u64, u64), Option<Box<GfxPipe>>>,
    /// The images the GPU writes (targets and storage images), one per address.
    imgs: Imgs,
    /// Their attachment views by image, format, level and layer.
    views: HashMap<((u64, i32, u32, u32, u32, u32), i32, u32, u32), vk::ImageView>,
    /// The game's memory on the card: what it lacks of the CPU's words, what the builder's GPU wrote.
    mem: Arc<memory::Shared>,
    /// The batches recorded: the value their work completes with, how far the ring is used with them.
    ring: std::collections::VecDeque<(u64, u64)>,
    /// What a command reads now the CPU wrote before this moment.
    moment: u32,
    /// The frames ended, as the pages count them.
    ended_frames: u32,
    /// What the command processor writes in the section walked, seen to as it began.
    effects_now: Vec<(u64, u64)>,
    /// What goes to the card before the next command (`upload`).
    batch: pages::Copies,
    /// What the last draw shares with one of the same state, and the room of the commands' records and
    /// of their sources, kept from one to the next.
    same: Option<Box<Same>>,
    recs: [Vec<u32>; 2],
    srcs: ::native::record::Sources,
    /// Of a program and its images' classes (`classes_sig`), the hash of the classes its pipeline is
    /// made with.
    made_with: HashMap<(u64, u64), u64>,
    /// `DS_HALF_DRAW_OWNCHECK`: the buffers the shot's frame's programs wrote, in their order.
    own_list: Vec<(u64, usize, u64, u64)>,
    /// `DS_HALF_DRAW_WATCHMEM`: the watched words as floats after the last frame, and the jumps met.
    watch_vals: Vec<Vec<f32>>,
    jumps: u32,
    own_seen: HashSet<(u64, u64, u64)>,
    /// `DS_HALF_DRAW_READCHECK`: what the frame's commands read of the pages the GPU writes in too.
    reads: super::readcheck::Reads,
    /// The frame's first submission (`Pages::at`), and the memory counts at the last log line.
    frame_from: u32,
    said: pages::Stats,
    /// The submissions drawn so far (each held submission one more).
    sub_seq: u64,
    /// Views of zeros for images, by kind of view, and the sampler.
    zero: Zeros,
    /// The textures made.
    tex: Texes,
    frame: u64,
}

/// The builder's registry: images read as zeros for now (a 1x1 image of each kind of view), every
/// sampler one linear one, buffers in its own window of the game's memory.
struct Reg<'a> {
    ex: &'a mut Exec,
    zero: &'a mut Zeros,
    tex: Option<&'a mut Texes>,
    imgs: Option<&'a mut Imgs>,
    /// `DS_HALF_DRAW_TRACE`: each image the record names, what it was given.
    trace: Option<&'a mut Vec<(u64, bool, String)>>,
    /// What the builder's GPU wrote of the game's memory, and the frame: a texture in such memory
    /// is built from the builder's GPU window, once a frame.
    /// The pages' state, the frames ended before this one by its count, and the frame.
    gpu_mem: Option<(&'a pages::State, u32, u64)>,
    /// Alone: the spans of guest memory the record read that are `pages::behind` the card.
    miss: Option<&'a std::cell::RefCell<Vec<(u64, u64)>>>,
    /// How long the last place given holds.
    holds: Holds,
}

/// How long a place given to an image or sampler holds while nothing changes at its address (`Memo`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Holds {
    /// It has to be worked out at each use.
    Not,
    /// For the rest of the frame: one that could not be made.
    Frame,
    /// For some dozen frames: its view and texture are told at times that they are used (`sweep`).
    Frames,
    Always,
}

/// `DS_HALF_PLACES=check`: each place known from before worked out again as well, and compared; `0`: each
/// worked out at each use, as until 2026-12-19.
fn memo_how() -> super::scan::How {
    static H: OnceLock<super::scan::How> = OnceLock::new();
    *H.get_or_init(|| match std::env::var("DS_HALF_PLACES").ok().as_deref() {
        Some("0") => super::scan::How::Off,
        Some("check") => super::scan::How::Check,
        _ => super::scan::How::On,
    })
}
/// With the check: the places known that were compared, and those that came out other.
static MEMO_CHECKED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A place in the heap that the image or sampler of an ask was given: good for that T# and kind of view up
/// to frame `until`, while nothing changed at its address (`Imgs::cell`, its version then) and the engine
/// made no target (`Memo::all`).
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Place {
    t: [u32; 8],
    kind: u32,
    i: u32,
    until: u32,
    cell: u32,
    ver: u32,
    all: u32,
}

/// The places given, two to a set (`scan::Ask::set`). Each image of each record was found anew through the
/// tables of T#s, textures, views and the GPU's images: 11 of the 24 ms the builder worked in a courtyard
/// frame (run 20261219-100501).
struct Memo {
    places: Vec<Place>,
    all: u32,
    /// The targets the engine had made when last asked.
    made: u64,
    /// The asks since the last log line, and those worked out.
    n: [u64; 2],
    /// Views unused for some frames are given back (`Builder::sweep`): places hold for fewer.
    short: bool,
}

impl Memo {
    fn new() -> Memo {
        Memo { places: vec![Place { t: [0; 8], kind: 0, i: 0, until: 0, cell: 0, ver: 0, all: 0 }; 2 * super::scan::SETS as usize], all: 1, made: 0, n: [0; 2], short: false }
    }

    /// The engine has made `n` targets so far: one more may lie at any address.
    fn targets(&mut self, n: u64) {
        if self.made != n {
            self.made = n;
            self.all += 1;
        }
    }

    fn known(&self, a: &Ask, frame: u32, vers: &[u32]) -> Option<u32> {
        let k = 2 * a.set as usize;
        self.places[k..k + 2].iter().find(|p| p.kind == a.kind && p.t == a.t && p.until >= frame && p.all == self.all && vers[p.cell as usize] == p.ver).map(|p| p.i)
    }

    /// Ask `a` was given place `i` in `frame`, which `holds`; its address' cell and that one's version now.
    fn keep(&mut self, a: &Ask, i: u32, holds: Holds, frame: u32, cell: u32, ver: u32) {
        let until = match holds {
            Holds::Not => return,
            Holds::Frame => frame,
            // (32 to 63 frames on, a part of them due in each; while the heap is tight up to three.)
            Holds::Frames if self.short => frame + 3 - (frame.wrapping_add(a.set) & 3),
            Holds::Frames => frame + 63 - (frame.wrapping_add(a.set) & 31),
            Holds::Always => u32::MAX,
        };
        let k = 2 * a.set as usize;
        let set = &mut self.places[k..k + 2];
        let all = self.all;
        // (In its own one's place, or the one that holds the shorter.)
        let w = match set.iter().position(|p| p.kind == a.kind && p.t == a.t) {
            Some(w) => w,
            None => {
                let left = |p: &Place| if p.kind == 0 || p.all != all { 0 } else { p.until };
                (left(&set[1]) < left(&set[0])) as usize
            }
        };
        set[w] = Place { t: a.t, kind: a.kind, i, until, cell, ver, all };
    }
}

/// Guest memory as the records read it; alone what is behind the card noted (`Builder::fetch`).
struct Noted<'a>(Option<&'a std::cell::RefCell<Vec<(u64, u64)>>>);

impl ::native::record::Memory for Noted<'_> {
    fn read(&mut self, addr: u64, out: &mut [u32]) -> bool {
        let n = 4 * out.len() as u64;
        if let Some(m) = self.0.filter(|_| pages::behind(addr, n)) {
            m.borrow_mut().push((addr, n));
        }
        Guest.read(addr, out)
    }

    fn direct(&mut self, addr: u64, n: u64, _: u32) -> bool {
        (self.0.is_none() || !pages::behind(addr, n)) && shadow::guest_mapped(addr, n)
    }
}

/// A stage's user words.
#[derive(Clone, Copy)]
struct User([u32; 32], usize);

impl std::ops::Deref for User {
    type Target = [u32];
    fn deref(&self) -> &[u32] {
        &self.0[..self.1]
    }
}

/// What draws in a row share while their state's registers stay as they are (`Builder::draw`): most of
/// a frame's, ~5,600 of them, differ from the one before in their tables and indices alone.
struct Same {
    /// Their state (`PlanState::keys`, the first).
    st: u64,
    /// Its targets, and the frame, the images made so far and their last writers then (`Imgs::epoch`,
    /// `Imgs::moves`).
    targets: Targets,
    at: (u64, u64, u64),
    /// The last pipeline and what it was made from besides: the programs, their images' classes
    /// (`classes_sig`) and the start instance's register.
    pipe: Option<(Drawn, *const GfxPipe)>,
}

/// What a draw's pipeline is found by besides its state: the programs, their images' classes
/// (`classes_sig`) and the start instance's register.
type Drawn = (u64, u64, u64, u64, Option<u16>);

/// The place of one of a section's images: `Imgs::stamp` when it was found and one (0: not yet), the place, and
/// the class of what is there (`class_of_index`: one and the class, 0 for none).
#[derive(Clone, Copy, Default)]
struct Placed {
    stamp: u64,
    i: u32,
    class: u32,
}

/// What a dispatch's pipeline is found by (`Builder::near`): its program, the classes of the images it binds
/// (`classes_sig`), its waves, group and registers.
type Near = (u64, u64, (bool, [u32; 3], u32));

/// A texture's memory is behind the card: not made from it now (`Reg::miss`).
const BEHIND: &str = "its memory is fetched first";
/// The largest range the placing of a record claims whole (`Exec::place`, its caps).
const CLAIMED_WHOLE: u64 = 1 << 20;
/// Alone: the draws and dispatches of a list that go to the card in one piece.
const PIECE: u32 = 192;
/// Alone: guest memory fetched from the card: how often, the pages.
static FETCHED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// With the scan check: tables read at a copy's source that were the card's words, and those that were not.
static MOVED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `DS_HALF_DRAW_TRACE=<address>[;<address>...]` (hex, `;` `+` or `,` between): the programs whose records name an image
/// at one of these addresses logged, once a frame each, with every image they name and what the
/// builder gave it.
/// `DS_HALF_DRAW_TRACE_PROG=<hash>[;...]`: these programs' records traced whole (every buffer and
/// image), their written buffers read back after the frame beside the CPU's.
fn trace_progs() -> &'static [u64] {
    K_TRACE_PROG.get()
}

/// `DS_HALF_DRAW_ZERO=<address>[;...]` (hex, a diagnosis): images at these addresses read as
/// zeros, to find which input carries a fault.
fn zero_bases() -> &'static [u64] {
    K_ZERO.get()
}

/// `DS_HALF_DRAW_NANCHECK=<address>[;...]` (hex, a diagnosis): after each dispatch or draw that
/// writes an image at one of these addresses (a storage view or a colour target) in frame
/// `DS_HALF_DRAW_NANCHECK_FRAME` (5), its non-finite count read back.
fn nan_bases() -> &'static [u64] {
    K_NANCHECK.get()
}

/// `DS_HALF_DRAW_PRECHECK=<hash>[;...]` (a diagnosis): before each dispatch of these programs in
/// `nan_frame`, the `DS_HALF_DRAW_NANCHECK` images read back.
fn precheck_progs() -> &'static [u64] {
    K_PRECHECK.get()
}

fn nan_frame() -> u64 {
    (*K_NANCHECK_FRAME.get()).unwrap_or(5)
}

fn trace_bases() -> &'static [u64] {
    K_TRACE.get()
}

/// `DS_HALF_DRAW_NANWATCH=<address>[;...]` (hex, a diagnosis): in every frame, after each command
/// that writes a float image at one of these addresses, its non-finite count read back; the first
/// time it is not zero, the command, its program and the non-finite counts of every image its
/// record names are logged (once a run for each address).
fn nan_watch() -> &'static [u64] {
    K_NANWATCH.get()
}

/// `DS_HALF_DRAW_ZEROWATCH=<address>`: at a shot's frame, after each command that writes the 32-bit
/// image there (a colour target or a storage view), its first layer's zero texels counted and each
/// change logged with the command's programs (which command leaves texels unwritten or zeroes them).
fn zero_watch() -> Option<u64> {
    K_ZEROWATCH.get().first().copied()
}

/// `DS_HALF_DRAW_PROBES=x,y[;x,y...]`: texels `DS_HALF_DRAW_ZEROWATCH` follows by value.
fn probes() -> &'static [(u32, u32)] {
    K_PROBES.get()
}

/// `DS_HALF_DRAW_DEPTHPROBE=x,y[;x,y...]`: at a shot's frame, the depth target's value at these
/// texels after each draw into it, each change logged with the draw (which draw puts something
/// there: the builder's cliff).
fn depth_probes() -> &'static [(u32, u32)] {
    K_DEPTHPROBE.get()
}

/// `DS_HALF_DRAW_WORDPROBE=<address>[,<bytes>]`: at a shot's frame, the builder's GPU words there
/// (20 bytes by default, 64 at most) after each dispatch, draw, effect, take and laid copy, each
/// change logged with the command and the CPU's words beside them (which command writes a GPU-built
/// draw list's arguments: the builder's cliff).
fn word_probe() -> Option<(u64, u64)> {
    *K_WORDPROBE.get()
}

/// `DS_HALF_DRAW_JOBPROBE=<program>`: at a shot's frame, each dispatch of the program's job
/// block (its user data's table, the pointer at +24, six words there: the index culling's
/// triangles, instance, source draw, output start and slot) logged as the builder read it, and
/// logged again at each later submission where the CPU's words changed (read before the engine
/// wrote them: the builder's cliff).
fn job_probe() -> Option<u64> {
    K_JOBPROBE.get().first().copied()
}

/// The six words at a job block, if readable.
fn job_words(j: u64) -> Option<[u32; 6]> {
    if j == 0 || !crate::gpu::cp::guest_readable(j, 24) {
        return None;
    }
    let mut v = [0u32; 6];
    for (i, x) in v.iter_mut().enumerate() {
        *x = unsafe { std::ptr::read_volatile((j + 4 * i as u64) as *const u32) };
    }
    Some(v)
}

/// `DS_HALF_DRAW_NANFRAMES=<address>[;...]`: after every frame's end (no read in the middle of a
/// frame), the float images at these addresses counted for values not finite, each change of the
/// count logged (the first frame that puts NaN into the temporal anti-aliasing's history).
fn nan_frames() -> &'static [u64] {
    K_NANFRAMES.get()
}

/// `DS_HALF_DRAW_LATER=1`: a pipeline a command lacks built after the frame, the command left out
/// until then (the frames come sooner, but a frame without some of its passes leaves wrong values
/// in what the GPU carries to the next frames: the fog's histories turned non-finite at the
/// courtyard's first frames, run 20261218-041428). By default it is built at once, the engine
/// waiting.
fn later() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_HALF_DRAW_LATER").ok().as_deref() == Some("1"))
}

/// `DS_HALF_DRAW_NOWAITQ=1` (a diagnosis): the queues do not stop at memory waits; each
/// submission walked whole as it comes, as before the queues waited on each other's labels.
fn no_waitq() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_HALF_DRAW_NOWAITQ").ok().as_deref() == Some("1"))
}

/// `DS_HALF_DRAW_PCACHE=<file>`: the builder's own pipeline cache, read at its start and written
/// after each frame that built pipelines (none without it: the test runs' cache folder is a fresh
/// copy each run).
fn pcache_file() -> Option<std::path::PathBuf> {
    std::env::var_os("DS_HALF_DRAW_PCACHE").filter(|v| !v.is_empty()).map(std::path::PathBuf::from)
}

/// An image the GPU writes: address, format, width, height, slices (a volume's depth), levels
/// (`VOLUME` with them for a 3D image: an array of the same numbers is another one).
type TKey = (u64, i32, u32, u32, u32, u32);
const VOLUME: u32 = 1 << 8;

/// The images the GPU writes, one per memory address: the targets draws write and the storage
/// images dispatches write, by key and by base address, their views as storage or sampled
/// images in the heap, and the ones this frame used (for its pictures).
#[derive(Default)]
struct Imgs {
    /// Each image, its format and the last frame that used it (plus one; 0: none yet).
    targets: HashMap<TKey, (NImage, vk::Format, u64)>,
    by_base: HashMap<u64, Vec<TKey>>,
    /// Each depth target's stencil plane (its own address: DB_STENCIL_READ_BASE).
    stencil_of: HashMap<u64, TKey>,
    /// Each colour target's metadata (DCC) address: the target and the clear colour its registers
    /// name (a fill of its metadata is a fast clear to it).
    metas: HashMap<u64, (TKey, [u32; 2])>,
    /// Each depth target's HTILE address: the target, its clear values (DB_DEPTH_CLEAR,
    /// DB_STENCIL_CLEAR) and the metadata bytes a layer takes (0: the whole image's at once).
    depth_metas: HashMap<u64, (TKey, [u32; 2], u64)>,
    /// The image written last at each address: a depth target and a colour image of its texels
    /// (compute writes a depth buffer through an R32 storage view) are kept in step by copies. And how
    /// often that changed so far.
    written: HashMap<u64, TKey>,
    moves: u64,
    /// The images of 8 or 16 bytes a texel, whole numbers, that programs stored in: when each last was, in
    /// their order (`blocks`).
    stored: HashMap<TKey, u64>,
    stores: u64,
    /// Images made and stencil planes learnt so far: a T# found to name none of them still names
    /// none while this stays the same.
    epoch: u64,
    /// The images this frame used, each once, in their order.
    used: Vec<TKey>,
    /// The images something drew, stored or cleared, and the ones read before anything did.
    filled: HashSet<TKey>,
    unfilled: HashSet<TKey>,
    /// Slices that came from files into arrays the GPU draws into too, by the array's memory, with its
    /// descriptor: the lamps' kept shadows. An image made there later has them read in as well.
    filed: HashMap<u64, ([u32; 8], std::collections::BTreeSet<u32>)>,
    /// Memory of images the GPU wrote where a file's texture lies now (with the targets the engine had
    /// made by then): read as that texture until the GPU writes there again or a newer target is made.
    gone: HashMap<u64, u64>,
    /// Each address a T# named so far has a cell, whose version rises as what a T# of that address is given
    /// may change (`Memo`): an image or stencil plane there, which one was written last, a file's texture in
    /// its place, new texels.
    cells: HashMap<u64, u32>,
    vers: Vec<u32>,
    /// How often any of them rose.
    stamp: u64,
}

/// The slices of a target first drawn into slice `need` - 1: all the engine made it with, where that is
/// known (the array of the lamps' kept shadows: 80): made as large as each draw needed, it would be
/// made anew as it grows, the slices before left behind.
fn slices_for(need: u32, made: Option<u32>) -> u32 {
    let n = if need > 1 { need.next_power_of_two().min(2048) } else { 1 };
    match made {
        Some(m) if m >= need => m,
        _ => n,
    }
}

impl Imgs {
    /// The cell of address `base`.
    fn cell(&mut self, base: u64) -> u32 {
        let Imgs { cells, vers, .. } = self;
        *cells.entry(base).or_insert_with(|| {
            vers.push(0);
            vers.len() as u32 - 1
        })
    }

    /// What T#s of address `base` were given may be another now.
    fn moved(&mut self, base: u64) {
        if let Some(&c) = self.cells.get(&base) {
            self.vers[c as usize] += 1;
            self.stamp += 1;
        }
    }

    /// A new image `k` takes along what the largest image of its kind at that address holds (it is
    /// made again with more slices or levels).
    fn carry(&mut self, ex: &mut Exec, k: TKey, img: &NImage) {
        let f = vk::Format::from_raw(k.1);
        let depth = crate::gpu::images::is_depth(f);
        let like = |o: &TKey| *o != k && o.2 == k.2 && o.3 == k.3 && (o.5 | k.5) & VOLUME == 0 && if depth { o.1 == k.1 } else { !crate::gpu::images::is_depth(vk::Format::from_raw(o.1)) && crate::gpu::images::texel_bytes(vk::Format::from_raw(o.1)) == crate::gpu::images::texel_bytes(f) };
        let Some(old) = self.by_base.get(&k.0).and_then(|ks| ks.iter().copied().filter(like).max_by_key(|o| (self.written.get(&k.0) == Some(o), o.4))) else { return };
        let Some((from, _, _)) = self.targets.get(&old) else { return };
        let r = ex.carry(from, img);
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Relaxed) < 64 {
            crate::info!("half: frame builder: the image at {:#x} {f:?} {}x{} made again with {} slices in place of {}, what it held taken along{}", k.0, k.2, k.3, k.4, old.4, r.map_or_else(|e| format!(": NOT, {e}"), |_| String::new()));
        }
    }

    /// Whether the memory at `base` holds a file's texture now, not the image the GPU wrote there.
    fn is_gone(&self, base: u64) -> bool {
        !self.gone.is_empty() && self.gone.get(&base).is_some_and(|&n| crate::half::textures::target_serial(base) <= n)
    }

    /// Slices `list` of the texture at `base` (`desc`), from the game's memory into the images there
    /// (`only` one of them, just made): how many went in.
    fn read_slices(&self, ex: &mut Exec, base: u64, desc: &[u32; 8], list: &[u32], only: Option<TKey>) -> Result<u32, String> {
        let ts = crate::gpu::desc::Tsharp::decode(desc);
        let el = crate::gpu::images::elem_log2(ts.format).ok_or("its texel size")?;
        let levels = (ts.max_mip + 1).clamp(1, 16);
        let l = crate::gpu::tiling::layout(ts.sw_mode, el, ts.width, ts.height, levels, (169..=182).contains(&ts.format)).ok_or("its layout")?;
        let Some(&last) = list.iter().max() else { return Ok(0) };
        let size = l.size(last + 1);
        if !crate::gpu::cp::guest_readable(base, size) {
            return Err("its memory".into());
        }
        // SAFETY: readable memory of the game's (checked above).
        let src = unsafe { std::slice::from_raw_parts(base as *const u8, size as usize) };
        let keys: Vec<TKey> = self.by_base.get(&base).into_iter().flatten().copied().filter(|k| only.is_none_or(|o| o == *k) && k.2 == ts.width && k.3 == ts.height && k.5 & VOLUME == 0 && crate::gpu::images::texel_bytes(vk::Format::from_raw(k.1)) == 1 << el).collect();
        let (mut n, mut buf) = (0, Vec::new());
        for k in keys {
            let Some((img, _, _)) = self.targets.get(&k) else { continue };
            if img.aspect == (vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
                continue;
            }
            for &z in list.iter().filter(|&&z| z < k.4.max(1)) {
                for mip in 0..levels.min(k.5 & (VOLUME - 1)).max(1) {
                    l.detile(src, mip as usize, z, &mut buf);
                    ex.upload_level(img, mip, z, 1, &buf)?;
                }
                n += 1;
            }
        }
        Ok(n)
    }

    /// What the loaders told (`FILED`): a slice of an array into its images, a texture in the place of
    /// an image the GPU wrote.
    fn file_came(&mut self, ex: &mut Exec, base: u64, desc: [u32; 8], slices: Option<(u32, u32)>) {
        static N: AtomicU64 = AtomicU64::new(0);
        match slices {
            Some((z0, n)) => {
                let list: Vec<u32> = (z0..z0 + n).collect();
                let e = self.filed.entry(base).or_insert_with(|| (desc, Default::default()));
                e.0 = desc;
                e.1.extend(&list);
                if !self.by_base.contains_key(&base) {
                    return;
                }
                let r = self.read_slices(ex, base, &desc, &list, None);
                if N.fetch_add(1, Relaxed) < 24 {
                    crate::info!("half: frame builder: slices {z0}..{} of {base:#x} {} from a file: {}", z0 + n, crate::half::textures::named(base).unwrap_or_default(), r.map_or_else(|e| format!("NOT read into its images: {e}"), |n| format!("read into its images ({n} in all)")));
                }
            }
            None => {
                if !(self.by_base.contains_key(&base) || self.stencil_of.contains_key(&base) || crate::half::textures::target_at(base)) {
                    return;
                }
                // (One of its size the GPU writes too begins with the file's texels.)
                let layers = { let t = crate::gpu::desc::Tsharp::decode(&desc); if matches!(t.ty, 11 | 12 | 13 | 15) { t.depth.clamp(1, 256) } else { 1 } };
                let _ = self.read_slices(ex, base, &desc, &(0..layers).collect::<Vec<u32>>(), None);
                if self.gone.insert(base, crate::half::textures::targets_made()).is_none() && N.fetch_add(1, Relaxed) < 24 {
                    crate::info!("half: frame builder: a file's texture lies at {base:#x} now, where the GPU wrote an image: read from memory");
                }
                self.epoch += 1;
                self.moved(base);
            }
        }
    }

    /// The slices that came from files before image `k` was made there, read into it.
    fn read_filed(&self, ex: &mut Exec, k: TKey) {
        let Some((desc, set)) = self.filed.get(&k.0) else { return };
        let list: Vec<u32> = set.iter().copied().collect();
        let r = self.read_slices(ex, k.0, desc, &list, Some(k));
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Relaxed) < 24 {
            crate::info!("half: frame builder: the image made at {:#x} {:?}: {} slices that came from files before it: {}", k.0, vk::Format::from_raw(k.1), list.len(), r.map_or_else(|e| format!("NOT read: {e}"), |n| format!("{n} read in")));
        }
    }

    /// A new image at its address.
    fn add(&mut self, ex: &mut Exec, k: TKey, img: NImage, fmt: vk::Format) {
        // (One of the same key there already was found by nothing: given up, never left behind. Two
        // kinds of image of one key, each made anew at every use, took ~100 MB a frame until the
        // game fell for want of memory, run 20261218-165318.)
        if let Some((old, _, _)) = self.targets.insert(k, (img, fmt, 0)) {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Relaxed) < 16 {
                crate::warn!("half: frame builder: the image at {:#x} {fmt:?} {}x{}x{} (levels {:#x}) made again over itself", k.0, k.2, k.3, k.4, k.5);
            }
            ex.retire_image(old, Vec::new());
            let planes: Vec<u64> = self.stencil_of.iter().filter(|x| *x.1 == k).map(|x| *x.0).collect();
            planes.into_iter().for_each(|a| self.moved(a));
        } else {
            self.by_base.entry(k.0).or_default().push(k);
        }
        self.epoch += 1;
        self.moved(k.0);
    }

    /// Its images' memory, bytes.
    fn bytes(&self) -> u64 {
        self.targets.values().map(|x| x.0.bytes).sum()
    }

    /// An image about to be read: named in the log when nothing has filled it yet (what the GPU made
    /// before the builder joined, or the CPU wrote: zeros here).
    fn read(&mut self, k: TKey) {
        if !self.filled.contains(&k) && self.unfilled.insert(k) && self.unfilled.len() <= 200 {
            crate::warn!("half: frame builder: the image at {:#x} {:?} {}x{}x{} (levels {:#x}) read before anything filled it: {}", k.0, vk::Format::from_raw(k.1), k.2, k.3, k.4, k.5, crate::half::textures::named(k.0).unwrap_or_else(|| "no name".into()));
        }
    }

    /// An image about to be drawn to, stored to or cleared.
    fn fill(&mut self, k: TKey) {
        if !self.gone.is_empty() && self.gone.remove(&k.0).is_some() {
            self.epoch += 1;
            self.moved(k.0);
        }
        if !self.filled.contains(&k) {
            self.filled.insert(k);
            if self.unfilled.remove(&k) {
                crate::info!("half: frame builder: the image at {:#x} {:?} {}x{}x{} read before is filled now", k.0, vk::Format::from_raw(k.1), k.2, k.3, k.4);
            }
        }
    }

    /// A program stores in image `k`: whether each time it does is noted.
    fn store(&mut self, k: TKey) -> bool {
        let noted = matches!(vk::Format::from_raw(k.1), vk::Format::R32G32B32A32_UINT | vk::Format::R32G32_UINT | vk::Format::R16G16B16A16_UINT);
        if noted {
            self.stores += 1;
            self.stored.insert(k, self.stores);
        }
        noted
    }

    /// The image of `w` by `h` blocks of `bytes` at `base` that programs stored in last, and when: what a
    /// block-compressed texture there holds, written block by block (the player's face, which the game
    /// puts together on the card: made from guest memory, where no block ever came, it was garbage,
    /// runs 20261219-040453 and -071721). Not once a file's texture lies there.
    fn blocks(&self, base: u64, w: u32, h: u32, bytes: u32) -> Option<(TKey, u64)> {
        if self.is_gone(base) {
            return None;
        }
        self.by_base.get(&base)?.iter().filter(|k| k.2 == w && k.3 == h && k.5 & VOLUME == 0 && crate::gpu::images::texel_bytes(vk::Format::from_raw(k.1)) == bytes).filter_map(|k| self.stored.get(k).map(|&n| (*k, n))).max_by_key(|x| x.1)
    }

    /// Image `k` the one written last at its address.
    fn last(&mut self, k: TKey) {
        if self.written.insert(k.0, k) != Some(k) {
            self.moves += 1;
            self.moved(k.0);
        }
    }

    /// An image used in `frame`.
    fn touch(&mut self, k: TKey, frame: u64) {
        if let Some(x) = self.targets.get_mut(&k) {
            if x.2 != frame + 1 {
                x.2 = frame + 1;
                self.used.push(k);
            }
        }
    }
}

/// A texture's identity: address, format, width, height, layers, type, layout, levels. One image
/// for every T# of it, whatever levels, channel selects or LOD clamp each views.
type TexId = (u64, u16, u32, u32, u32, u32, u32, u32);

/// A texture made from the game's memory.
struct TexImage {
    img: NImage,
    ident: TexId,
    /// Its finest level read from memory with texels in it (the T#'s LOD clamp then).
    fresh: u32,
    /// Its memory (address, bytes), and whether texture data arrived there since it was read
    /// (`ARRIVALS`).
    range: (u64, u64),
    stale: bool,
    /// Read from the builder's GPU window, its memory written by the GPU: the frame it was read in.
    gpu_frame: Option<u64>,
    /// The last frame `gpu_frame` was worked out in, and the last one a record named it in.
    asked: u64,
    last: u64,
    /// The image whose blocks it holds, and when that was stored in last then (`Imgs::blocks`).
    from: Option<(TKey, u64)>,
    /// Its memory's parts (a level of a layer each), and of each whether its texels are to be read yet: it
    /// was not mapped so far, or data arrived there since (`tex::fill_parts`). None: read whole here.
    plan: Option<Arc<super::tex::Plan>>,
    need: Vec<bool>,
}

impl TexImage {
    /// Texture data arrived in guest [a, a + n).
    fn arrived(&mut self, a: u64, n: u64) {
        self.stale = true;
        if let Some(p) = &self.plan {
            for (i, x) in self.need.iter_mut().enumerate() {
                let (o, k) = p.range(i);
                *x |= a < self.range.0 + o + k && self.range.0 + o < a + n;
            }
        }
    }
}

/// `DS_HALF_FILL=0`: textures detiled by the builder, whole each time data arrived, as until 2026-12-19.
fn fill_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_HALF_FILL").ok().as_deref() != Some("0"))
}

/// What a T# (and a view's dimension) was given: the texture's image, the view's slot and heap
/// index, the last frame a record named it, and the images known then (`Imgs::epoch`,
/// `half::textures::targets_made`): an image of the GPU's at its address since is found first.
struct Named {
    img: usize,
    slot: usize,
    i: u32,
    last: u64,
    epoch: (u64, u64),
}

/// The textures the builder made from the game's memory as a frame was taken, the T#s that name
/// them, and this frame's bytes read (`TEX_BUDGET`).
#[derive(Default)]
struct Texes {
    index: HashMap<([u32; 8], u8), Named>,
    by_id: HashMap<TexId, usize>,
    /// The T#s (and views' dimensions) refused, with why and in which frame.
    failed: HashMap<([u32; 8], u8), (String, u64)>,
    images: Vec<Option<TexImage>>,
    /// The places in `images` of textures given up.
    spare: Vec<usize>,
    bytes: u64,
}

impl Texes {
    /// A new texture's image kept: its place.
    fn put(&mut self, m: TexImage) -> usize {
        let ident = m.ident;
        let i = match self.spare.pop() {
            Some(i) => {
                self.images[i] = Some(m);
                i
            }
            None => {
                self.images.push(Some(m));
                self.images.len() - 1
            }
        };
        self.by_id.insert(ident, i);
        i
    }
}

/// A format's own class: its view's numeric type, the heap part its index goes in.
fn native_class(f: vk::Format) -> rdna::translate::NumClass {
    // (Vulkan's numbers: the 8-bit families' fifth and sixth of seven, the 10-bit and 16-bit ones'
    // and the 32- and 64-bit ones' first two of three, and stencil. Asked for every image read.)
    match f.as_raw() {
        13 | 20 | 27 | 34 | 41 | 48 | 55 | 62 | 68 | 74 | 81 | 88 | 95 | 98 | 101 | 104 | 107 | 110 | 113 | 116 | 119 | 127..=130 => rdna::translate::NumClass::Uint,
        14 | 21 | 28 | 35 | 42 | 49 | 56 | 63 | 69 | 75 | 82 | 89 | 96 | 99 | 102 | 105 | 108 | 111 | 114 | 117 | 120 => rdna::translate::NumClass::Sint,
        _ => rdna::translate::NumClass::Float,
    }
}

/// The class a heap index's part holds (`Zeros::take` gives each view its class's part).
fn class_of_index(storage: bool, i: u32) -> Option<rdna::translate::NumClass> {
    use rdna::translate::NumClass;
    [NumClass::Float, NumClass::Sint, NumClass::Uint].into_iter().find(|&c| {
        let ((start, end), _) = ::native::gpu::heap_parts(storage, c);
        (start..end).contains(&i)
    })
}

/// The classes of the images a written record binds, by resource (the current renderer's
/// `image_classes`): what the program's pipeline variant declares them as.
fn classes_of(layout: &rdna::translate::native::Layout, rec: &[u32]) -> Vec<(usize, rdna::translate::NumClass)> {
    use rdna::translate::native::HandleKind as H;
    layout
        .handles
        .iter()
        .filter_map(|h| {
            let idx = |k: usize| rec.get(h.at as usize + k).copied().unwrap_or(0);
            let c = match h.kind {
                H::Sampled { .. } | H::Sampled3dOr2d { .. } => class_of_index(false, idx(0)),
                H::Storage { .. } | H::StorageMips { .. } => class_of_index(true, idx(0)),
                H::Table { .. } => (0..::native::record::TABLE_LEN as usize).filter(|&k| idx(k) != 0).find_map(|k| class_of_index(false, idx(k))),
                H::Sampler => None,
            }?;
            Some((h.resource, c))
        })
        .collect()
}

/// `classes_of` as one number, 0 where the program binds no image: the same for the same classes.
fn classes_sig(layout: &rdna::translate::native::Layout, rec: &[u32]) -> u64 {
    use rdna::translate::native::HandleKind as H;
    let mut s = 0u64;
    for h in &layout.handles {
        let idx = |k: usize| rec.get(h.at as usize + k).copied().unwrap_or(0);
        let c = match h.kind {
            H::Sampler => continue,
            H::Sampled { .. } | H::Sampled3dOr2d { .. } => class_of_index(false, idx(0)),
            H::Storage { .. } | H::StorageMips { .. } => class_of_index(true, idx(0)),
            H::Table { .. } => (0..::native::record::TABLE_LEN as usize).filter(|&k| idx(k) != 0).find_map(|k| class_of_index(false, idx(k))),
        };
        s = class_put(s, h.resource as u32, c.map_or(0, |c| 1 + c as u32));
    }
    s
}

/// One more image's class in `classes_sig`: the program's resource it is, and one and its class (0: none).
fn class_put(s: u64, resource: u32, class: u32) -> u64 {
    (s.rotate_left(7) ^ (8 * resource as u64 + class as u64 + 1)).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

fn classes_hash(c: &[(usize, rdna::translate::NumClass)]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for (r, k) in c {
        (*r, *k as u8).hash(&mut h);
    }
    h.finish()
}

/// Texture bytes made in one frame at most (the rest the next frames', zeros meanwhile).
const TEX_BUDGET: u64 = 768 << 20;
/// Textures made, their bytes, put off for the budget, image reads as zeros, made from memory
/// only partly mapped, made from the GPU's memory.
static TEX_COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Copies between a depth target and the colour image of its texels: colour into depth, depth
/// into colour.
static ALIAS_COPIES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The heap's indices: the views of zeros by kind (dimension, class, storage), the views made by
/// what they show, the next free index of each part and the ones given back.
#[derive(Default)]
struct Zeros {
    views: HashMap<(u8, u8, bool, bool), u32>,
    /// The views themselves (for each part's first index).
    made: HashMap<(u8, u8, bool, bool), vk::ImageView>,
    /// The next free index of each part of the heaps (storage, class): each view in its class's
    /// part, as the pre-walk's registry gives them (`class_part`: a program's dynamic form types
    /// an image by its view's index), the part's first one a view of zeros.
    next: HashMap<(bool, u8), u32>,
    /// The indices given back, by part and by how many stand together (`MIP_VIEWS` or one).
    back: HashMap<(bool, u8, u32), Vec<u32>>,
    /// The views in the heap by what they show, their slots, and the slots given back.
    by: HashMap<Shown, usize>,
    slots: Vec<Option<Slot>>,
    spare: Vec<usize>,
    sampler: u32,
    /// The samplers made by S# (and depth comparison), their heap indices.
    samplers: HashMap<([u32; 4], bool), u32>,
    next_sampler: u32,
}

/// What a heap index shows: the image, as which type and format, its channels, levels and slices.
/// One index each, however many T#s name it: a streamed texture's T# moves its LOD clamp's
/// fraction from frame to frame and the view made from it stays the same. (An index a T# and never
/// given back used the float part's 57,344 up ~360 frames into the courtyard; from then on ~900
/// textures read as zeros, the materials' alpha tests left the castle out of the G-buffer and the
/// picture was dark fog: run 20261218-153747.)
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Shown {
    image: vk::Image,
    format: vk::Format,
    ty: vk::ImageViewType,
    /// Colour, or a depth target's depth or stencil plane.
    aspect: vk::ImageAspectFlags,
    storage: bool,
    /// Consecutive views, one a level (`MIP_VIEWS`).
    mips: bool,
    /// The T#'s channel selects (DST_SEL, three bits each; 0 for storage views).
    sel: u16,
    base_level: u32,
    levels: u32,
    base_layer: u32,
    layers: u32,
}

/// A view in the heap: its first index, its class's part, and the last frame a record named it.
struct Slot {
    shown: Shown,
    class: u8,
    i: u32,
    views: Vec<vk::ImageView>,
    last: u64,
}

/// Frames a view (and a T# that names one) stays with no record naming it, then given back.
const VIEW_FRAMES: u64 = 240;
/// Frames a texture's image stays with no record naming it.
const TEX_FRAMES: u64 = 4096;
const HEAP_FULL: &str = "the heap's part is full";
/// Views put in the heap and given back (`Zeros::show`, `Builder::sweep`).
static VIEWS_MADE: AtomicU64 = AtomicU64::new(0);
static VIEWS_BACK: AtomicU64 = AtomicU64::new(0);
/// Textures' images given up unused.
static TEX_GONE: AtomicU64 = AtomicU64::new(0);

impl Zeros {
    fn take(&mut self, storage: bool, class: rdna::translate::NumClass, n: u32) -> Option<u32> {
        if let Some(i) = self.back.get_mut(&(storage, class as u8, n)).and_then(Vec::pop) {
            return Some(i);
        }
        let ((start, end), _) = ::native::gpu::heap_parts(storage, class);
        let e = self.next.entry((storage, class as u8)).or_insert(start + 1);
        let i = *e;
        if i + n > end {
            return None;
        }
        *e += n;
        Some(i)
    }

    /// Whether a part of the heap has under an eighth of its indices left.
    fn tight(&self) -> bool {
        use rdna::translate::NumClass as C;
        [false, true].iter().any(|&st| {
            [C::Float, C::Sint, C::Uint].iter().any(|&c| {
                let ((start, end), _) = ::native::gpu::heap_parts(st, c);
                let next = self.next.get(&(st, c as u8)).copied().unwrap_or(start);
                let back: u32 = self.back.iter().filter(|(k, _)| k.0 == st && k.1 == c as u8).map(|(k, v)| k.2 * v.len() as u32).sum();
                end.saturating_sub(next) + back < (end - start) / 8
            })
        })
    }

    /// The heap index of `img`'s view as `want` says, and its slot: made when nothing shows it yet.
    fn show(&mut self, ex: &mut Exec, img: &NImage, want: Shown, class: rdna::translate::NumClass, frame: u64) -> Result<(u32, usize), String> {
        if let Some(&s) = self.by.get(&want) {
            if let Some(slot) = self.slots[s].as_mut() {
                slot.last = frame;
                return Ok((slot.i, s));
            }
        }
        let n = if want.storage && want.mips { rdna::translate::MIP_VIEWS } else { 1 };
        let Some(i) = self.take(want.storage, class, n) else {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Relaxed) < 8 {
                crate::warn!("half: frame builder: no index left in the {} heap's {class:?} part: an image of the frame reads as zeros", if want.storage { "storage" } else { "sampled" });
            }
            return Err(HEAP_FULL.into());
        };
        let sel = |s: u16| match s & 7 {
            0 => vk::ComponentSwizzle::ZERO,
            1 => vk::ComponentSwizzle::ONE,
            4 => vk::ComponentSwizzle::R,
            5 => vk::ComponentSwizzle::G,
            6 => vk::ComponentSwizzle::B,
            _ => vk::ComponentSwizzle::A,
        };
        let comps = if want.storage { vk::ComponentMapping::default() } else { vk::ComponentMapping { r: sel(want.sel), g: sel(want.sel >> 3), b: sel(want.sel >> 6), a: sel(want.sel >> 9) } };
        let have = img.desc.levels.max(1);
        let mut views = Vec::with_capacity(n as usize);
        for k in 0..n {
            let made = if want.aspect == vk::ImageAspectFlags::DEPTH {
                ex.depth_view(img, want.ty, comps, want.base_layer, want.layers)
            } else if want.aspect == vk::ImageAspectFlags::STENCIL {
                ex.stencil_view(img, want.ty, comps, want.base_layer, want.layers)
            } else {
                ex.image_view(img, want.ty, want.format, comps, (want.base_level + k).min(have - 1), want.levels, want.base_layer, want.layers, want.storage)
            };
            match made {
                Ok(v) => views.push(v),
                Err(e) => {
                    ex.retire_views(views);
                    self.back.entry((want.storage, class as u8, n)).or_default().push(i);
                    return Err(e);
                }
            }
        }
        let binding = if want.storage { rdna::translate::native::HEAP_STORAGE } else { rdna::translate::native::HEAP_SAMPLED };
        for (k, &v) in views.iter().enumerate() {
            ex.heap_put_ordered(binding, i + k as u32, v, vk::Sampler::null());
        }
        let slot = Some(Slot { shown: want, class: class as u8, i, views, last: frame });
        let s = match self.spare.pop() {
            Some(s) => {
                self.slots[s] = slot;
                s
            }
            None => {
                self.slots.push(slot);
                self.slots.len() - 1
            }
        };
        self.by.insert(want, s);
        VIEWS_MADE.fetch_add(1, Relaxed);
        Ok((i, s))
    }

    fn touch(&mut self, s: usize, frame: u64) {
        if let Some(slot) = self.slots[s].as_mut() {
            slot.last = frame;
        }
    }

    /// The views `gone` says given back, their indices free again (the GPU done with them: after
    /// the frame's work, `run`).
    fn give_back(&mut self, ex: &mut Exec, gone: impl Fn(&Slot) -> bool) {
        let mut old = Vec::new();
        for s in 0..self.slots.len() {
            if !self.slots[s].as_ref().is_some_and(&gone) {
                continue;
            }
            let Some(slot) = self.slots[s].take() else { continue };
            self.by.remove(&slot.shown);
            self.back.entry((slot.shown.storage, slot.class, slot.views.len() as u32)).or_default().push(slot.i);
            self.spare.push(s);
            VIEWS_BACK.fetch_add(1, Relaxed);
            old.extend(slot.views);
        }
        ex.retire_views(old);
    }
}

impl Reg<'_> {
    fn zero_view(&mut self, view: View) -> u32 {
        use rdna::translate::{ImageDim, NumClass};
        let dim = match view.dim {
            ImageDim::D1 | ImageDim::D2 => 0u8,
            ImageDim::D3 => 1,
            ImageDim::Cube => 2,
            ImageDim::D1Array | ImageDim::D2Array => 3,
            ImageDim::CubeArray => 4,
            _ => return 0,
        };
        let class = match view.class {
            NumClass::Float => 0u8,
            NumClass::Sint => 1,
            NumClass::Uint => 2,
        };
        let key = (dim, class, view.storage, view.mips);
        if let Some(&i) = self.zero.views.get(&key) {
            return i;
        }
        let format = match class {
            0 if view.storage => vk::Format::R32_SFLOAT,
            0 => vk::Format::R8G8B8A8_UNORM,
            1 => vk::Format::R32_SINT,
            _ => vk::Format::R32_UINT,
        };
        let (ty, layers, ty3d, cube) = match dim {
            0 => (vk::ImageViewType::TYPE_2D, 1, false, false),
            1 => (vk::ImageViewType::TYPE_3D, 1, true, false),
            2 => (vk::ImageViewType::CUBE, 6, false, true),
            3 => (vk::ImageViewType::TYPE_2D_ARRAY, 1, false, false),
            _ => (vk::ImageViewType::CUBE_ARRAY, 6, false, true),
        };
        let made = self.ex.make_image(&ImageDesc { format, width: 1, height: 1, layers, levels: 1, ty3d, cube }).and_then(|img| {
            let v = self.ex.image_view(&img, ty, format, vk::ComponentMapping::default(), 0, 1, 0, layers, view.storage)?;
            std::mem::forget(img);
            Ok(v)
        });
        let v = match made {
            Ok(v) => v,
            Err(e) => {
                static N: AtomicU64 = AtomicU64::new(0);
                if N.fetch_add(1, Relaxed) < 8 {
                    crate::warn!("half: frame builder: no view of zeros for {key:?}: {e}");
                }
                return 0;
            }
        };
        self.zero.made.insert(key, v);
        let binding = if view.storage { rdna::translate::native::HEAP_STORAGE } else { rdna::translate::native::HEAP_SAMPLED };
        // (A storage view of `mips` asks for consecutive views, one per level: the same view each.)
        let n = if view.storage && view.mips { rdna::translate::MIP_VIEWS } else { 1 };
        let Some(i) = self.zero.take(view.storage, view.class, n) else { return 0 };
        for k in 0..n {
            self.ex.heap_put_ordered(binding, i + k, v, vk::Sampler::null());
        }
        // (The part's first index too, once.)
        let ((start, _), _) = ::native::gpu::heap_parts(view.storage, view.class);
        if dim == 0 && !view.mips && !self.zero.made.contains_key(&(dim, class, view.storage, true)) {
            self.ex.heap_put_ordered(binding, start, v, vk::Sampler::null());
            self.zero.made.insert((dim, class, view.storage, true), v);
        }
        self.zero.views.insert(key, i);
        i
    }
}

impl Reg<'_> {
    /// The frame being drawn.
    fn frame(&self) -> u64 {
        self.gpu_mem.map_or(0, |g| g.2)
    }

    /// What `texture` answered for this T# before, while it holds: no texture data arrived in its
    /// memory since, no image of the GPU's came to its address.
    fn known_texture(&mut self, t: &[u32; 8], view: View) -> Option<u32> {
        if view.storage || view.depth {
            return None;
        }
        let frame = self.frame();
        let epoch = (self.imgs.as_deref()?.epoch, crate::half::textures::targets_made());
        let tex = self.tex.as_deref_mut()?;
        if COSTING.load(Relaxed) {
            let n = tex.index.get(&(*t, view.dim as u8));
            let im = n.and_then(|n| tex.images[n.img].as_ref());
            *WHY_NOT.lock() = match (n, im) {
                (None, _) => "not known".into(),
                (Some(n), _) if n.epoch != epoch => "known before another image came".into(),
                (_, Some(im)) if im.stale => "its data came anew".into(),
                (_, Some(im)) if im.gpu_frame.is_some() => "the card writes it".into(),
                (_, Some(_)) => "its blocks stored again".into(),
                _ => "its image gone".into(),
            };
        }
        let n = tex.index.get_mut(&(*t, view.dim as u8)).filter(|n| n.epoch == epoch)?;
        let im = tex.images[n.img].as_mut()?;
        if im.stale || im.gpu_frame.is_some_and(|f| f != frame) || im.from.is_some_and(|(k, n)| self.imgs.as_deref().is_some_and(|m| m.stored.get(&k) != Some(&n))) {
            return None;
        }
        n.last = frame;
        im.last = frame;
        self.zero.touch(n.slot, frame);
        // (One read from the card's memory, or made of a program's blocks, is looked at again each time.)
        self.holds = if im.gpu_frame.is_none() && im.from.is_none() { Holds::Frames } else { Holds::Not };
        Some(n.i)
    }

    /// A texture from the game's memory: 2D, 2D arrays, cubes and cube arrays (every level and
    /// layer de-tiled here), 3D (its first level), viewed as the T# and the program's view ask,
    /// with the T#'s channel selects, in its format's own class (`native_class`).
    fn texture(&mut self, t: &[u32; 8], view: View) -> Result<u32, String> {
        // (A texture refused once in a frame is refused at once for the rest of it: a frame reads
        // some thousands of times what it cannot make.)
        let frame = self.frame();
        let key = (*t, view.dim as u8);
        if let Some(tex) = self.tex.as_deref() {
            if let Some((e, f)) = tex.failed.get(&key) {
                if *f == frame {
                    return Err(e.clone());
                }
            }
        }
        let r = self.texture_made(t, view);
        if let (Err(e), Some(tex)) = (r.as_ref().map_err(|e| e.clone()), self.tex.as_deref_mut().filter(|_| r.as_ref().err().is_none_or(|e| e != BEHIND))) {
            tex.failed.insert(key, (e.clone(), frame));
        }
        r
    }

    fn texture_made(&mut self, t: &[u32; 8], view: View) -> Result<u32, String> {
        let _p = Prof::new(3);
        use rdna::translate::ImageDim as D;
        if view.storage || view.depth {
            return Err("a storage or depth view".into());
        }
        let frame = self.frame();
        let epoch = (self.imgs.as_deref().map_or(0, |m| m.epoch), crate::half::textures::targets_made());
        let Reg { ex, zero, tex, gpu_mem, miss, imgs, .. } = self;
        let Some(tex) = tex.as_deref_mut() else { return Err("no textures".into()) };
        let ts = crate::gpu::desc::Tsharp::decode(t);
        if ts.base == 0 {
            return Err("a null T#".into());
        }
        let layers = ts.depth.max(1);
        // (The view's type from the T#'s and the program's: (view type, first layer, layers).)
        let (vt, first, count_layers, ty3d, cube) = match (ts.ty, view.dim) {
            (9, D::D2) => (vk::ImageViewType::TYPE_2D, 0, 1, false, false),
            (9, D::D2Array) => (vk::ImageViewType::TYPE_2D_ARRAY, 0, 1, false, false),
            (13, D::D2Array) => (vk::ImageViewType::TYPE_2D_ARRAY, ts.base_array.min(layers - 1), layers - ts.base_array.min(layers - 1), false, false),
            (13, D::D2) => (vk::ImageViewType::TYPE_2D, ts.base_array.min(layers - 1), 1, false, false),
            (11, D::CubeArray) if layers % 6 == 0 => (vk::ImageViewType::CUBE_ARRAY, 0, layers, false, true),
            (11, D::Cube) if layers >= 6 => (vk::ImageViewType::CUBE, (ts.base_array / 6 * 6).min(layers - 6), 6, false, true),
            (10, D::D3) => (vk::ImageViewType::TYPE_3D, 0, 1, true, false),
            _ => return Err(format!("type {} viewed as {:?}", ts.ty, view.dim)),
        };
        let image_layers = if matches!(ts.ty, 9) { 1 } else { layers };
        let format = crate::gpu::images::vk_format(ts.format).ok_or("its format")?;
        if crate::gpu::images::is_depth(format) {
            return Err("a depth format".into());
        }
        let el = crate::gpu::images::elem_log2(ts.format).ok_or("its texel size")?;
        let block = (169..=182).contains(&ts.format);
        let levels = if ty3d { 1 } else { (ts.max_mip + 1).clamp(1, 16) };
        enum Lay {
            Flat(crate::gpu::tiling::Layout),
            Vol(crate::gpu::tiling::Layout3d),
        }
        let lay = if ty3d {
            Lay::Vol(crate::gpu::tiling::layout_3d(ts.sw_mode, el, ts.width, ts.height, layers).ok_or("its 3D layout")?)
        } else {
            Lay::Flat(crate::gpu::tiling::layout(ts.sw_mode, el, ts.width, ts.height, levels, block).ok_or("its layout")?)
        };
        let size = match &lay {
            Lay::Flat(l) => l.size(image_layers),
            Lay::Vol(l) => l.size(),
        };
        // (Up to 1 GiB: the courtyard's materials sample a 1024x1024x256 block-compressed array of
        // 11 levels and a 4096x4096x5 one, refused at 256 MiB, run 20261218-061859.)
        if size == 0 || size > (1 << 30) {
            return Err("its size".into());
        }
        let ident = (ts.base, ts.format, ts.width, ts.height, layers, ts.ty, ts.sw_mode, levels);
        let have = tex.by_id.get(&ident).copied().filter(|&i| tex.images[i].is_some());
        // (Its blocks a program's, in the image it stored them in.)
        let from = imgs.as_deref().filter(|_| block).and_then(|m| m.blocks(ts.base, ts.width.div_ceil(4), ts.height.div_ceil(4), 1 << el));
        if let Some((k, n)) = from {
            let i = match have {
                Some(i) => i,
                None => {
                    let img = ex.make_image(&ImageDesc { format, width: ts.width, height: ts.height, layers: image_layers, levels, ty3d: false, cube })?;
                    TEX_COUNTS[0].fetch_add(1, Relaxed);
                    tex.put(TexImage { img, ident, fresh: levels, range: (ts.base, size), stale: false, gpu_frame: None, asked: frame, last: frame, from: None, plan: None, need: Vec::new() })
                }
            };
            let m = tex.images[i].as_mut().ok_or("its image")?;
            if m.from != from || m.stale {
                let src = imgs.as_deref().and_then(|m| m.targets.get(&k)).ok_or("the image its blocks are in")?;
                ex.copy_blocks(&src.0, &m.img, levels.min(k.5 & (VOLUME - 1)).max(1), image_layers.min(k.4).max(1))?;
                static N: AtomicU64 = AtomicU64::new(0);
                if N.fetch_add(1, Relaxed) < 32 {
                    crate::info!("half: frame builder: the texture at {:#x} {format:?} {}x{}x{image_layers}, {levels} levels: its blocks from the image of {}x{}x{}, {} levels, a program stored them in", ts.base, ts.width, ts.height, k.2, k.3, k.4, k.5);
                }
                (m.from, m.stale, m.fresh, m.gpu_frame) = (Some((k, n)), false, 0, None);
            }
            let m = tex.images[i].as_mut().ok_or("its image")?;
            (m.asked, m.last) = (frame, frame);
            let clamp = (ts.min_lod >> 8).min(levels - 1);
            let base = ts.base_level.max(clamp).min(levels - 1);
            let count = (ts.last_level.max(base) - base + 1).min(levels - base);
            let want = Shown { image: m.img.image, format, ty: vt, aspect: vk::ImageAspectFlags::COLOR, storage: false, mips: false, sel: ts.dst_sel, base_level: base, levels: count, base_layer: first, layers: count_layers };
            let (h, slot) = zero.show(ex, &m.img, want, native_class(format), frame)?;
            tex.index.insert((*t, view.dim as u8), Named { img: i, slot, i: h, last: frame, epoch });
            return Ok(h);
        }
        // (Memory the GPU wrote, through buffers: the texels in the builder's GPU window, not guest
        // memory's stale ones, read again in each frame that reads the texture. Asked once a frame.)
        // (Written by the builder's GPU in this frame, or earlier and still held by the current
        // renderer: the GPU's newest words, guest memory's not.)
        let asked = have.and_then(|i| tex.images[i].as_ref()).filter(|m| m.asked == frame).map(|m| m.gpu_frame);
        if let Some(m) = miss.filter(|_| pages::behind(ts.base, size)) {
            m.borrow_mut().push((ts.base, size));
            return Err(BEHIND.into());
        }
        let gpu_frame = asked.unwrap_or_else(|| gpu_mem.and_then(|(pages, n, f)| pages.gpu_wrote(ts.base, size, n, ::native::exec::held_any).then_some(f)));
        // (The T#'s LOD clamp (MIN_LOD, 4.8 fixed point): the streamed texture's finest level in
        // memory now; the levels finer than it hold no texels yet.)
        let resident = if ty3d { 0 } else { (ts.min_lod >> 8).min(levels - 1) };
        // What of it to read now: all of it (new to the builder, texture data arrived in its memory
        // since, or the GPU's in a new frame), the levels streamed in since, or nothing. (Made once
        // from memory as it stood, a texture whose finer levels came later was sampled black there:
        // the courtyard's trees, ground and player, run 20261218-092419.)
        let (all, was) = match have.and_then(|i| tex.images[i].as_ref()) {
            Some(m) => (m.stale || m.gpu_frame != gpu_frame || m.from.is_some(), m.fresh),
            None => (true, levels),
        };
        // (One larger than the budget read in a frame that read nothing before it; past the budget
        // a texture made already keeps its texels for this frame.)
        let over = all && tex.bytes > 0 && tex.bytes + size > TEX_BUDGET;
        if over {
            TEX_COUNTS[2].fetch_add(1, Relaxed);
            if have.is_none() {
                return Err("this frame's budget".into());
            }
        }
        let mut at = have;
        // (From guest memory: the parts that are to be read yet, by the fill thread. On the builder's own a
        // texture was read whole whenever a level had streamed in, 2 ms each and ~4 of a courtyard frame's,
        // with single draws of 6, run 20261219-224238.)
        let plan = match have.and_then(|i| tex.images[i].as_ref()) {
            Some(m) => m.plan.clone(),
            None if gpu_frame.is_none() && fill_on() => super::tex::Plan::of(&crate::gpu::images::ImageKey { base: ts.base, format, width: ts.width, height: ts.height, layers: if ty3d { layers } else { image_layers }, levels, ty3d, cube }, &ts).ok().filter(|p| p.size == size).map(Arc::new),
            None => None,
        };
        let by_parts = plan.filter(|_| gpu_frame.is_none() && !over && (all || resident < was));
        if let Some(plan) = by_parts {
            let i = match have {
                Some(i) => i,
                None => {
                    if !(0..plan.parts()).any(|p| { let (o, k) = plan.range(p); crate::gpu::cp::guest_readable(ts.base + o, k) }) {
                        return Err("its memory".into());
                    }
                    let img = ex.make_image(&ImageDesc { format, width: ts.width, height: ts.height, layers: if ty3d { layers } else { image_layers }, levels, ty3d, cube })?;
                    TEX_COUNTS[0].fetch_add(1, Relaxed);
                    TEX_COUNTS[1].fetch_add(size, Relaxed);
                    let need = vec![true; plan.parts()];
                    tex.put(TexImage { img, ident, fresh: levels, range: (ts.base, size), stale: true, gpu_frame: None, asked: frame, last: frame, from: None, plan: Some(plan.clone()), need })
                }
            };
            at = Some(i);
            let Some(m) = tex.images[i].as_mut() else { return Err("its image".into()) };
            if m.gpu_frame.is_some() || m.from.is_some() {
                m.need.fill(true);
            }
            let want: Vec<usize> = (0..plan.parts()).filter(|&p| m.need[p] && plan.level_layer(p).0 >= resident).collect();
            if !want.is_empty() {
                let got = super::tex::fill_parts(ex, &m.img, ts.base, &plan, &want)?;
                for &p in &got {
                    m.need[p] = false;
                    tex.bytes += plan.packed(p);
                }
                if all {
                    TEX_ARRIVED.fetch_add(have.is_some() as u64, Relaxed);
                } else {
                    TEX_REFRESHED.fetch_add(1, Relaxed);
                }
            }
            (m.stale, m.from, m.fresh, m.gpu_frame) = (false, None, resident, None);
        } else if !over && (all || resident < was) {
            let copy;
            let mut none = false;
            let whole = gpu_frame.is_none() && crate::gpu::cp::guest_readable(ts.base, size);
            let src: &[u8] = if gpu_frame.is_some() {
                copy = ex.read_mirror(ts.base, size)?;
                TEX_COUNTS[2 + 3].fetch_add(1, Relaxed);
                &copy
            } else if whole {
                unsafe { std::slice::from_raw_parts(ts.base as *const u8, size as usize) }
            } else {
                const PIECE: u64 = 64 << 10;
                let mut v = vec![0u8; size as usize];
                let mut any = false;
                let mut at = 0u64;
                while at < size {
                    let n = (size - at).min(PIECE - ((ts.base + at) & (PIECE - 1)));
                    if crate::gpu::cp::guest_readable(ts.base + at, n) {
                        v[at as usize..(at + n) as usize].copy_from_slice(unsafe { std::slice::from_raw_parts((ts.base + at) as *const u8, n as usize) });
                        any = true;
                    }
                    at += n;
                }
                none = !any;
                TEX_COUNTS[2 + 2].fetch_add(any as u64, Relaxed);
                copy = v;
                &copy
            };
            if none && have.is_none() {
                return Err("its memory".into());
            }
            if !none {
                let i = match have {
                    Some(i) => i,
                    None => {
                        let img = ex.make_image(&ImageDesc { format, width: ts.width, height: ts.height, layers: if ty3d { layers } else { image_layers }, levels, ty3d, cube })?;
                        TEX_COUNTS[0].fetch_add(1, Relaxed);
                        TEX_COUNTS[1].fetch_add(size, Relaxed);
                        let i = tex.put(TexImage { img, ident, fresh: levels, range: (ts.base, size), stale: true, gpu_frame, asked: frame, last: frame, from: None, plan: None, need: Vec::new() });
                        at = Some(i);
                        i
                    }
                };
                let Some(m) = tex.images[i].as_mut() else { return Err("its image".into()) };
                let (from, to) = if all { (0, levels) } else { (resident, was) };
                let mut buf = Vec::new();
                match &lay {
                    Lay::Flat(l) => {
                        for mip in from..to {
                            for layer in 0..image_layers {
                                l.detile(src, mip as usize, layer, &mut buf);
                                ex.upload_level(&m.img, mip, layer, 1, &buf)?;
                            }
                        }
                    }
                    Lay::Vol(l) => {
                        l.detile(src, &mut buf);
                        ex.upload_level(&m.img, 0, 0, 1, &buf)?;
                    }
                }
                if all {
                    tex.bytes += size;
                    TEX_ARRIVED.fetch_add((have.is_some() && gpu_frame.is_none()) as u64, Relaxed);
                } else {
                    TEX_REFRESHED.fetch_add(1, Relaxed);
                }
                m.stale = false;
                m.from = None;
                m.fresh = resident;
                m.gpu_frame = gpu_frame;
            }
        }
        let Some((img_i, m)) = at.and_then(|i| tex.images[i].as_mut().map(|m| (i, m))) else { return Err("its image".into()) };
        m.asked = frame;
        m.last = frame;
        // (Its first level the T#'s LOD clamp's whole part (MIN_LOD, 4.8 fixed point) at least: a
        // streamed texture's levels not yet in memory are past it, as the GPU's sampling keeps.)
        let clamp = (ts.min_lod >> 8).min(levels - 1);
        let base = ts.base_level.max(clamp).min(levels - 1);
        let count = (ts.last_level.max(base) - base + 1).min(levels - base);
        let want = Shown { image: m.img.image, format, ty: vt, aspect: vk::ImageAspectFlags::COLOR, storage: false, mips: false, sel: ts.dst_sel, base_level: base, levels: count, base_layer: first, layers: count_layers };
        let (i, slot) = zero.show(ex, &m.img, want, native_class(format), frame)?;
        tex.index.insert((*t, view.dim as u8), Named { img: img_i, slot, i, last: frame, epoch });
        Ok(i)
    }
}

impl Reg<'_> {
    /// The image the GPU writes at the T#'s address (a target, or a storage image), viewed as the
    /// T# asks, in its format's own class: one image per address. A depth target's depth aspect
    /// and its stencil plane (at the plane's own address) as sampled views. A storage view of an
    /// address nothing wrote yet makes the image there. None for a sampled view of memory the GPU
    /// does not write (a texture).
    fn gpu_image(&mut self, t: &[u32; 8], view: View) -> Option<u32> {
        use rdna::translate::{ImageDim, NumClass};
        let frame = self.frame();
        let Reg { ex, zero, imgs, holds, .. } = self;
        *holds = Holds::Frames;
        let imgs = imgs.as_deref_mut()?;
        let ts = crate::gpu::desc::Tsharp::decode(t);
        let array = matches!(view.dim, ImageDim::D2Array);
        // (A 3D image the GPU writes, the froxel fog's volume: one 3D image at its address.)
        let vol = matches!(view.dim, ImageDim::D3);
        // (And a view of one as anything but a volume is the one its program does not read: an
        // address given by either kind of T# has a variable of each, `ImageAlt`.)
        if vol != (ts.ty == 10) {
            return None;
        }
        if ts.base == 0 || !(matches!(view.dim, ImageDim::D2) || array || vol) {
            return None;
        }
        // (A sampled view of memory nothing drew or wrote yet: a texture, unless the engine made it
        // as a target or storage image (`half::textures::target_at`), whose texels in guest memory
        // are stale: then the image made here, zeroed, as the GPU's.)
        if !view.storage && imgs.is_gone(ts.base) {
            return None;
        }
        if !view.storage && !imgs.by_base.contains_key(&ts.base) && !imgs.stencil_of.contains_key(&ts.base) && !crate::half::textures::target_at(ts.base) {
            return None;
        }
        // (The T#'s slices: the resource's, and the first one it names (BASE_ARRAY), which a 2D view
        // reads or writes alone and an array view starts at, as the current renderer's views.)
        let t_layers = if matches!(ts.ty, 10 | 11 | 12 | 13 | 15) { ts.depth.max(1) } else { 1 };
        let first = if vol { 0 } else { ts.base_array.min(t_layers - 1) };
        let slices = |have: u32| {
            let have = have.max(1);
            let first = first.min(have - 1);
            (first, if array { t_layers.min(have).max(first + 1) - first } else { 1 })
        };
        // (A depth target sampled: its depth aspect as a float texture; its stencil plane, at the
        // plane's own address, as an unsigned one.)
        let stencil_key = imgs.stencil_of.get(&ts.base).copied();
        let depth_key = stencil_key.or_else(|| imgs.by_base.get(&ts.base).and_then(|ks| ks.iter().copied().filter(|k| k.2 == ts.width && k.3 == ts.height && crate::gpu::images::is_depth(vk::Format::from_raw(k.1))).max_by_key(|k| k.4)));
        // (A depth target's address read as a texture after compute wrote it as colour: the
        // colour image's texels; written through a storage view: the colour image, given the
        // depth's texels first when draws wrote it last.)
        let colour_last = imgs.written.get(&ts.base).is_some_and(|k| !crate::gpu::images::is_depth(vk::Format::from_raw(k.1)) && k.2 == ts.width && k.3 == ts.height);
        let depth_key = depth_key.filter(|_| !view.storage && (stencil_key.is_some() || !colour_last));
        if let Some(k) = depth_key {
            let stencil = stencil_key.is_some();
            let class = if stencil { NumClass::Uint } else { NumClass::Float };
            imgs.touch(k, frame);
            let (img, _, _) = imgs.targets.get(&k)?;
            if stencil && !matches!(img.desc.format, vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT | vk::Format::D16_UNORM_S8_UINT) {
                return None;
            }
            let (base_layer, layers) = slices(img.desc.layers);
            // (The T#'s channel selects, as the current renderer's stencil views take them: the
            // tiles' classification reads the stencil in G, `image_load ... dmask:0x2`.)
            let want = Shown {
                image: img.image,
                format: img.desc.format,
                ty: if array { vk::ImageViewType::TYPE_2D_ARRAY } else { vk::ImageViewType::TYPE_2D },
                aspect: if stencil { vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::DEPTH },
                storage: false,
                mips: false,
                sel: ts.dst_sel,
                base_level: 0,
                levels: 1,
                base_layer,
                layers,
            };
            return match zero.show(ex, img, want, class, frame) {
                Ok((i, _)) => Some(i),
                Err(e) => {
                    static N: AtomicU64 = AtomicU64::new(0);
                    if N.fetch_add(1, Relaxed) < 8 {
                        crate::warn!("half: frame builder: no {} view of the depth target at {:#x}: {e}", if stencil { "stencil" } else { "depth" }, ts.base);
                    }
                    None
                }
            };
        }
        if view.depth {
            return None;
        }
        let mut fmt = crate::gpu::images::vk_format(ts.format)?;
        // (Block-compressed formats: BC1 to BC7, 131 to 146.)
        if crate::gpu::images::is_depth(fmt) || (131..=146).contains(&fmt.as_raw()) {
            return None;
        }
        let class = native_class(fmt);
        // (Storage views of sRGB formats as their plain ones, six before them.)
        if view.storage && matches!(fmt.as_raw(), 15 | 22 | 29 | 36 | 43 | 50 | 57) {
            fmt = vk::Format::from_raw(fmt.as_raw() - 6);
        }
        // (An address the engine reuses for passes' short-lived images holds several: the one of
        // this size and texel size with the slices the T# names, written last where several fit.)
        let tb = crate::gpu::images::texel_bytes(fmt);
        let last = imgs.written.get(&ts.base).copied();
        let is_vol = |k: &TKey| imgs.targets.get(k).is_some_and(|x| x.0.desc.ty3d);
        let like = |k: &TKey| k.2 == ts.width && k.3 == ts.height && !crate::gpu::images::is_depth(vk::Format::from_raw(k.1)) && crate::gpu::images::texel_bytes(vk::Format::from_raw(k.1)) == tb && is_vol(k) == vol;
        let found = imgs.by_base.get(&ts.base).and_then(|ks| ks.iter().copied().filter(|k| like(k) && if vol { k.4 == t_layers } else { k.4 > first }).max_by_key(|k| (Some(*k) == last, k.4)));
        let key = match found {
            Some(k) => k,
            None => {
                let levels = (ts.max_mip + 1).clamp(1, 16);
                // (Fewer slices at this address so far than this T# names: what they hold stays in
                // that image.)
                if imgs.by_base.get(&ts.base).is_some_and(|ks| ks.iter().any(like)) {
                    static N: AtomicU64 = AtomicU64::new(0);
                    if N.fetch_add(1, Relaxed) < 16 {
                        crate::warn!("half: frame builder: the image at {:#x} {}x{} {fmt:?} made again with {t_layers} slices: a T# names slice {first}", ts.base, ts.width, ts.height);
                    }
                }
                let img = ex.make_image(&ImageDesc { format: fmt, width: ts.width, height: ts.height, layers: t_layers, levels, ty3d: vol, cube: false }).ok()?;
                let k = (ts.base, fmt.as_raw(), ts.width, ts.height, t_layers, levels | if vol { VOLUME } else { 0 });
                imgs.carry(ex, k, &img);
                imgs.add(ex, k, img, fmt);
                imgs.read_filed(ex, k);
                k
            }
        };
        imgs.touch(key, frame);
        if view.storage {
            imgs.fill(key);
            if imgs.store(key) {
                *holds = Holds::Not;
            }
        } else {
            imgs.read(key);
        }
        // (Fewer levels in the image than the T# names: the ones past them are read and written in
        // its last.)
        if ts.max_mip + 1 > key.5 & (VOLUME - 1) && !vol {
            static N: Mutex<Option<HashSet<(TKey, u32)>>> = Mutex::new(None);
            let mut g = N.lock();
            let s = g.get_or_insert_with(HashSet::default);
            if s.len() < 64 && s.insert((key, ts.max_mip)) {
                crate::warn!("half: frame builder: the image at {:#x} {fmt:?} {}x{} has {} levels, a T# names {} (its levels {}..{})", ts.base, ts.width, ts.height, key.5 & (VOLUME - 1), ts.max_mip + 1, ts.base_level, ts.last_level);
            }
        }
        // (Draws wrote the depth here last: its texels into the colour image before compute
        // reads or writes them. The colour image the last written from now on, for storage.)
        if let Some(&w) = imgs.written.get(&ts.base) {
            if w != key && crate::gpu::images::is_depth(vk::Format::from_raw(w.1)) && w.2 == key.2 && w.3 == key.3 && crate::gpu::images::texel_bytes(fmt) == 4 {
                if let (Some(d), Some(c)) = (imgs.targets.get(&w), imgs.targets.get(&key)) {
                    if ex.copy_through(&d.0, &c.0, 1, 4).is_ok() {
                        ALIAS_COPIES[1].fetch_add(1, Relaxed);
                    }
                }
                imgs.last(key);
            }
        }
        if view.storage {
            imgs.last(key);
        }
        let (img, _, _) = imgs.targets.get(&key)?;
        let have = img.desc.levels.max(1);
        let base = ts.base_level.min(have - 1);
        let count = if view.storage { 1 } else { (ts.last_level.max(ts.base_level) - ts.base_level + 1).min(have - base) };
        let (base_layer, layers) = if vol { (0, 1) } else { slices(img.desc.layers) };
        let want = Shown {
            image: img.image,
            format: fmt,
            ty: if vol {
                vk::ImageViewType::TYPE_3D
            } else if array {
                vk::ImageViewType::TYPE_2D_ARRAY
            } else {
                vk::ImageViewType::TYPE_2D
            },
            aspect: vk::ImageAspectFlags::COLOR,
            storage: view.storage,
            mips: view.mips,
            sel: if view.storage { 0 } else { ts.dst_sel },
            base_level: base,
            levels: count,
            base_layer,
            layers,
        };
        match zero.show(ex, img, want, class, frame) {
            Ok((i, _)) => Some(i),
            Err(e) => {
                static N: AtomicU64 = AtomicU64::new(0);
                if N.fetch_add(1, Relaxed) < 8 {
                    crate::warn!("half: frame builder: no {} view of the image at {:#x} as {fmt:?}: {e}", if view.storage { "storage" } else { "sampled" }, ts.base);
                }
                None
            }
        }
    }
}

impl Registry for Reg<'_> {
    fn image(&mut self, t: &[u32; 8], view: View) -> Result<u32, String> {
        use std::borrow::Cow;
        let t = &super::scan::as_viewed(t);
        let zeroed = !zero_bases().is_empty() && !view.storage && zero_bases().contains(&crate::gpu::desc::Tsharp::decode(t).base);
        self.holds = Holds::Not;
        let (i, what): (u32, Cow<'static, str>) = if zeroed {
            (self.zero_view(view), "zeros (DS_HALF_DRAW_ZERO)".into())
        } else if let Some(i) = self.known_texture(t, view) {
            (i, "a texture known".into())
        } else if let Some(i) = self.gpu_image(t, view) {
            (i, "the GPU's image".into())
        } else {
            // (Held from its next use on, `known_texture`.)
            self.holds = Holds::Not;
            match self.texture(t, view) {
                Ok(i) => (i, "a texture".into()),
                Err(e) if e == BEHIND => (self.zero_view(view), BEHIND.into()),
                Err(e) => {
                    self.holds = Holds::Frame;
                    TEX_COUNTS[3].fetch_add(1, Relaxed);
                    // (By reason, the textures' addresses too; at a shot each one listed. A reason
                    // met first is logged at once: zeros in an image's place are a fault until
                    // shown otherwise.)
                    let ts = crate::gpu::desc::Tsharp::decode(t);
                    let reason = if e.starts_with("type ") { "a type the view does not take".to_string() } else { e.clone() };
                    let line = || format!("{:#x} {}x{}x{} fmt {} type {} sw {} levels {} min_lod {} viewed {:?}{}: {e}", ts.base, ts.width, ts.height, ts.depth, ts.format, ts.ty, ts.sw_mode, ts.max_mip + 1, ts.min_lod, view.dim, if view.storage { " storage" } else { "" });
                    {
                        let mut g = ZERO_REASONS.lock();
                        if !g.contains_key(&reason) {
                            crate::warn!("half: frame builder: an image read given zeros: {} (the first for this reason)", line());
                        }
                        let r = g.entry(reason).or_insert((0, HashSet::default()));
                        r.0 += 1;
                        if r.1.len() < 100_000 {
                            r.1.insert(ts.base);
                        }
                    }
                    if LIST_ZEROS.load(Relaxed) {
                        let mut g = ZERO_LIST.lock();
                        if g.len() < 400 && !g.iter().any(|x| x.0 == ts.base && x.1 == view.dim as u8) {
                            g.push((ts.base, view.dim as u8, line()));
                        }
                    }
                    (self.zero_view(view), format!("zeros ({e})").into())
                }
            }
        };
        if COSTING.load(Relaxed) {
            let why = if what == "a texture" { format!(" ({})", WHY_NOT.lock()) } else { String::new() };
            *CAME_OUT.lock() = format!("{what}{why}, holds {:?}", self.holds);
        }
        if let Some(tr) = self.trace.as_deref_mut() {
            let ts = crate::gpu::desc::Tsharp::decode(t);
            tr.push((ts.base, view.storage, format!("{:#x} {}x{}x{} fmt {} type {} level {}..{} of {} slice {} {:?}{}{}{} -> {i}: {what}", ts.base, ts.width, ts.height, ts.depth, ts.format, ts.ty, ts.base_level, ts.last_level, ts.max_mip + 1, ts.base_array, view.dim, if view.storage { " storage" } else { "" }, if view.depth { " depth" } else { "" }, if view.mips { " mips" } else { "" })));
        }
        Ok(i)
    }
    fn sampler(&mut self, s: &[u32; 4], compare: bool) -> Result<u32, String> {
        self.holds = Holds::Always;
        // (Indices 0 and 1 a plain linear sampler, for records' samplers nothing named.)
        if self.zero.sampler == 0 {
            let info = vk::SamplerCreateInfo::default().mag_filter(vk::Filter::LINEAR).min_filter(vk::Filter::LINEAR).mipmap_mode(vk::SamplerMipmapMode::LINEAR).max_lod(16.0);
            if let Ok(sm) = unsafe { self.ex.gpu.device.create_sampler(&info, None) } {
                self.ex.heap_put_ordered(rdna::translate::native::HEAP_SAMPLERS, 0, vk::ImageView::null(), sm);
                self.ex.heap_put_ordered(rdna::translate::native::HEAP_SAMPLERS, 1, vk::ImageView::null(), sm);
                self.zero.sampler = 1;
            }
        }
        // (The sampler the S# describes, as the current renderer makes it: `Gpu::sampler_from`,
        // the title's own filtering, no upscaler bias.)
        if let Some(&i) = self.zero.samplers.get(&(*s, compare)) {
            return Ok(i);
        }
        self.holds = Holds::Frame;
        let i = self.zero.next_sampler.max(2);
        if i >= ::native::gpu::HEAP_SAMPLERS_MAX {
            return Ok(self.zero.sampler);
        }
        match self.ex.gpu.sampler_from(s, compare, 0, 0) {
            Ok(sm) => {
                self.ex.heap_put_ordered(rdna::translate::native::HEAP_SAMPLERS, i, vk::ImageView::null(), sm);
                self.zero.samplers.insert((*s, compare), i);
                self.zero.next_sampler = i + 1;
                Ok(i)
            }
            Err(_) => Ok(self.zero.sampler),
        }
    }
    fn none(&mut self, view: View) -> u32 {
        self.zero_view(view)
    }
    fn address(&mut self, addr: u64, size: u64) -> Option<(u64, u64)> {
        // (Guest addresses, as the pre-walk gives them: `Exec::place` makes them the mirror's
        // device addresses and claims their pages. A device address given here was outside the
        // span to `place`, which sent every such buffer to the executor's small zero buffer: the
        // lost device of a 32768-group dispatch writing through it, runs -193913 to -200921.)
        shadow::reg_address(addr, size)
    }
    fn zero_page(&self) -> u64 {
        0
    }
}

impl Builder {
    /// A queue's submission walked from its cursor until its end (true) or a memory wait on a
    /// label the builder's own commands write and have not written yet (false: the cursor stays
    /// at the wait). The engine's queues wait on each other's labels (447 waits in a courtyard
    /// frame): async compute's work comes after the graphics work whose results it reads, as the
    /// GPU's queues keep it, not in the order the engine submits them.
    fn run_cursor(&mut self, queue: u32, cur: &mut Cursor) -> bool {
        let drawing = std::mem::replace(&mut self.drawing, cur.drawing);
        self.cur_queue = queue;
        self.set_plain();
        // (For the card's profile: the list.)
        (self.cur_sub, self.ex.gq) = (cur.sub, cur.sub as u32);
        if self.solo {
            self.moment = cur.moment;
            if super::scan::how() == super::scan::How::Check {
                self.plan = super::solo::plan_of(cur.sub);
            }
        }
        let mut body = cur.body.take();
        if let Some(b) = &body {
            self.section_on(b);
        }
        let done = loop {
            let Some(b) = &mut body else {
                let Some(s) = cur.stream.section(cur.next) else { break true };
                (cur.next, cur.at, cur.step) = (cur.next + 1, 0, 0);
                cur.now = Some(s.clone());
                // (The one it needs, should the thread that sees to its memory stand behind another.)
                self.mem.need(s.index);
                let b = self.maker.as_mut().map(|m| s.take(m)).unwrap_or_default();
                self.mem.need(0);
                let index = s.index;
                if self.drawing && aside_how() == AsideHow::Try && self.quick && queue == u32::MAX && !self.aside && b.cmds.iter().any(|c| matches!(c, Cmd::Move(m) if m.to == 0x11_2d30_0000)) && self.ex.aside_ready() {
                    self.begin_aside();
                }
                super::solo::mark("in", index, cur.sub);
                super::solo::delay(super::solo::Stage::Builder);
                if self.drawing {
                    self.section(&b, index);
                }
                self.set_plain();
                self.section_on(&b);
                body = Some(b);
                continue;
            };
            let super::scan::Body { cmds, words, reads, writes, asks, uses, spans, read, seq, steps, touch, images, .. } = &mut **b;
            let Some(cmd) = cmds.get(cur.at) else {
                // (What it wrote comes with the next point's mark: the list goes to the card in pieces.)
                if self.solo && self.drawing {
                    for &(p, _, a, n) in writes.iter() {
                        self.acts.writes(a, n);
                        // (Beside the first queue's work a program's results come back by their ranges.)
                        if self.aside && !super::scan::is_mover(p) {
                            let acts = &mut self.acts;
                            pages::parts_back(&(0, a, n, 0), &mut |part, _| acts.range(part.1, part.2));
                        }
                    }
                }
                if std::mem::take(&mut self.aside_due) {
                    self.end_aside();
                }
                if let Some(b) = body.take() {
                    b.done();
                }
                if let Some(s) = cur.now.take() {
                    super::solo::mark("out", s.index, cur.sub);
                    s.through();
                }
                continue;
            };
            // (A step begins: whether it has to wait for those before it.)
            let part = |x: (u32, u32)| x.0 as usize..(x.0 + x.1) as usize;
            let touched = |s: &super::scan::Step| ::native::exec::steps::Touched { reads: &touch[part(s.reads)], writes: &touch[part(s.writes)], seen: &images[part(s.seen)], drawn: &images[part(s.drawn)] };
            if let Some((_, text)) = &mut self.told {
                use std::fmt::Write;
                for s in steps[cur.step..].iter().take_while(|s| s.cmd as usize <= cur.at) {
                    let t = touched(s);
                    let hex = |v: &[(u64, u64)]| v.iter().map(|r| format!("{:x}+{:x}", r.0, r.1 - r.0)).collect::<Vec<_>>().join(" ");
                    let im = |v: &[u64]| v.iter().map(|a| format!("{a:x}")).collect::<Vec<_>>().join(" ");
                    let _ = writeln!(text, "S {} {queue:x} {} waits {} unknown {} | r {} | w {} | seen {} | drawn {}", cur.sub, cur.next - 1, s.waits as u8, s.unknown as u8, hex(t.reads), hex(t.writes), im(t.seen), im(t.drawn));
                }
                let _ = writeln!(text, "C {} {}", cur.sub, cmd.said());
            }
            while let Some(s) = steps.get(cur.step).filter(|s| s.cmd as usize <= cur.at) {
                cur.step += 1;
                if self.stepping && self.drawing && self.steps.next(&touched(s), s.waits, s.unknown) {
                    self.ex.order();
                }
            }
            let mut room = Room { words, asks, uses, spans, read, seq: *seq, seen: Seen { reads, writes } };
            cur.at += 1;
            // (Alone a long list goes to the card in pieces: it works on the first while the rest is
            // walked. The game stands waiting for what the longest ones bring.)
            if self.solo && self.drawing && matches!(cmd, Cmd::Draw { .. } | Cmd::Dispatch { .. } | Cmd::Left(_)) {
                self.since += 1;
                if self.since > PIECE {
                    self.since = 0;
                    self.submit_now();
                    // (The step this command is of goes on behind that: what it touches counts on. Forgotten
                    // there, a later step did not wait for it and the world was black, run 20261219-225825.)
                    if let Some(s) = cur.step.checked_sub(1).and_then(|k| steps.get(k)).filter(|_| self.stepping) {
                        self.steps.next(&touched(s), false, s.unknown);
                    }
                }
            }
            // (While the chain is recorded: the commands that take long.)
            let long = super::solo::chaining().then(|| (std::time::Instant::now(), cmd.said()));
            match cmd {
                Cmd::Draw { vs, ps, plan } if self.drawing => {
                    let t = self.cost.is_some().then(ticks);
                    self.draw(vs, ps.as_ref(), plan, &mut room);
                    self.costs(t);
                }
                Cmd::Dispatch { .. } if self.drawing && !self.compute_now() => {
                    self.n[3] += 1;
                }
                Cmd::Dispatch { cs, groups, wave64, local, rsrc2 } if self.drawing => {
                    let t = self.cost.is_some().then(ticks);
                    self.dispatch(cs, *groups, (*wave64, *local, *rsrc2), &mut room);
                    self.costs(t);
                }
                Cmd::Move(m) if self.drawing && self.compute_now() => {
                    if super::scan::moves() == super::scan::How::Check {
                        self.moved_check(m);
                    } else {
                        self.moves(m);
                    }
                }
                Cmd::Left(draw) if self.drawing => {
                    LEFT[0].fetch_add(1, Relaxed);
                    self.n[if *draw { 2 } else { 3 }] += 1;
                }
                // (A wait on a label the builder's commands write: the queue waits here until
                // another queue's commands write it.)
                Cmd::Effect { op, payload, .. } if self.drawing && (*op == ::native::pm4::op::WAIT_REG_MEM || *op == ::native::pm4::op::WAIT_REG_MEM64) && self.label_wait(*op, payload) == Some(false) => {
                    cur.at -= 1;
                    break false;
                }
                // (The game's flushes, cache operations, label writes and waits: what was
                // recorded before comes first, as the current renderer orders them.)
                Cmd::Effect { op, payload, met } if self.drawing => {
                    if let (Some(_), true) = (self.released.take(), self.solo) {
                        // (What the CPU wrote before it released the wait is to be seen: as of the scan of
                        // this list, where that found it released already, else as of now.)
                        cur.moment = cur.moment.max(if *met != 0 { *met } else { super::solo::moment() });
                        self.moment = cur.moment;
                        // (What is copied from here on is not to come before what was recorded.)
                        self.submit_now();
                        WAITS_RELEASED.fetch_add(1, Relaxed);
                    }
                    if !self.stepping {
                        self.ex.order();
                    }
                    self.effect(*op, payload);
                }
                // (The flip: the display buffer it shows, for the pictures.)
                Cmd::Private { op: 1, args } if self.drawing => {
                    if let Some((b, _)) = args.get(1).and_then(|&i| crate::hle::libs::videoout::display_buffer(i as i32)) {
                        self.display = Some(b.addr);
                    }
                    if self.solo && args.len() >= 5 {
                        self.flip(args);
                    }
                }
                // (Alone: the game's wait until a display buffer is neither shown nor queued, the
                // flips before it committed meanwhile; at most a second.)
                Cmd::Private { op: 2, args } if self.solo && args.len() >= 2 => {
                    use crate::hle::libs::videoout;
                    let (h, i) = (args[0] as i32, args[1] as i32);
                    if videoout::buffer_busy(h, i) {
                        self.point();
                        let _ = videoout::wait_buffer_free(h, i, std::time::Instant::now() + std::time::Duration::from_secs(1));
                    }
                }
                // (Alone: the texture statistics the game streams by: every bank as sampled, so that
                // it streams the finer mips, as the current renderer's stand-in.)
                Cmd::Private { op: 10, args } if self.solo && args.len() >= 4 => {
                    let buf = args[0] as u64 | (args[1] as u64) << 32;
                    if buf != 0 && args[2] as u64 >= crate::gpu::lodstats::BUFFER_BYTES {
                        self.acts.statistics(buf, (args[3] >> 19) & 1 != 0);
                    }
                }
                _ => {}
            }
            if let Some((t, what)) = long.filter(|l| l.0.elapsed().as_micros() > 300) {
                let x = |i: usize| TEX_COUNTS[i].load(Relaxed);
                crate::info!("half: frame builder: {:.2} ms in list {}, section {} of {}, command {}: {what}; textures so far {} made, {} again, {} bytes this frame", t.elapsed().as_secs_f64() * 1e3, cur.sub, cur.next - 1, cur.stream.len(), cur.at - 1, x(0), x(1), self.tex.bytes);
            }
        };
        self.end_aside();
        self.drawing = drawing;
        cur.body = body;
        done
    }

    /// What is recorded from here to `end_aside` goes beside what the card has before it, its results and labels
    /// to the game as soon as it is through.
    fn begin_aside(&mut self) {
        self.point();
        self.submit_now();
        match self.ex.begin_aside() {
            Ok(()) => {
                self.aside = true;
                std::mem::swap(&mut self.acts, &mut self.acts_apart);
                self.steps.clear();
                super::solo::mark("aside begins", self.cur_sub, 0);
            }
            Err(e) => {
                static N: AtomicU64 = AtomicU64::new(0);
                if N.fetch_add(1, Relaxed) < 8 {
                    crate::warn!("half: frame builder: nothing beside the first queue: {e}");
                }
            }
        }
    }

    fn end_aside(&mut self) {
        if !std::mem::take(&mut self.aside) {
            return;
        }
        if let Err(e) = self.acts.send_aside(&mut self.ex) {
            crate::error!("half: alone: what went beside the first queue's work was not sent: {e}");
        }
        std::mem::swap(&mut self.acts, &mut self.acts_apart);
        self.steps.clear();
        super::solo::mark("aside ends", self.cur_sub, 0);
        for m in std::mem::take(&mut self.put_off) {
            self.moves(&m);
        }
    }

    /// The section walked from here on: whether its records' tables stand as they were read, for all of them at
    /// once (some 90 spans a section, in two dozen pages), and no place of its images found yet.
    fn section_on(&mut self, b: &super::scan::Body) {
        self.fresh = b.pages.iter().all(|&(a, e)| pages::unchanged(a, e - a, b.seq));
        self.placed.clear();
        self.placed.resize(b.asks.len(), Placed::default());
    }

    /// `n` told to `COUNTS`.
    fn counted(&mut self) {
        for (c, n) in COUNTS.iter().zip(&mut self.n).filter(|x| *x.1 != 0) {
            c.fetch_add(std::mem::take(n), Relaxed);
        }
    }

    /// A section of a list begins (`scan`): the card's pages its commands need there, and its memory: what
    /// they write the GPU's from now on, what they read brought over; seen to ahead where it has a number
    /// (`memory`).
    fn section(&mut self, b: &super::scan::Body, index: u64) {
        let _p = Prof::new(11);
        for &(a, e) in &b.claims {
            let _ = self.ex.mirror.claim(&self.ex.gpu, a, e - a);
        }
        for &(p, r, a, n) in &b.writes {
            self.say_written(p, r as usize, a, n);
        }
        // (With the scan check: the tables read at a copy's source as the card has them.)
        if super::scan::how() == super::scan::How::Check {
            for &(a, from, n) in &b.moved {
                let Ok(g) = self.ex.read_mirror(a, n as u64) else { continue };
                // SAFETY: readable memory of the game's, the source of a copy of this frame's or the last's.
                let c = unsafe { std::slice::from_raw_parts(from as *const u8, n as usize) };
                MOVED[(g[..] != *c) as usize].fetch_add(1, Relaxed);
                if g[..] != *c && MOVED[1].load(Relaxed) < 16 {
                    crate::warn!("half: scan check: the table at {a:#x}+{n:#x}, read at its copy's source {from:#x}: not what the card has");
                }
            }
        }
        self.effects_now.clear();
        self.effects_now.extend_from_slice(&b.effects);
        if index != 0 {
            self.staged(index);
            return;
        }
        let mem = self.mem.clone();
        mem.lock().see(b, &mut self.batch);
        self.flush_uploads();
    }

    /// The copies of the sections up to `index`, gathered ahead, recorded in their order.
    fn staged(&mut self, index: u64) {
        let _p = Prof::new(2);
        for b in self.mem.batches(index) {
            if let (Some((_, text)), false) = (&mut self.told, b.copies.is_empty()) {
                use std::fmt::Write;
                let _ = writeln!(text, "U {} | {}", self.cur_sub, b.copies.iter().map(|c| format!("{:x}+{:x}", c.1, c.2)).collect::<Vec<_>>().join(" "));
            }
            if !b.copies.is_empty() {
                COUNTS[4].fetch_add(b.copies.iter().map(|c| c.2).sum(), Relaxed);
                self.copy_staged(&b.copies);
                let now = self.ex.values().0;
                self.ring.push_back((now, b.end));
            }
            if let Some(r) = b.rest {
                let own = std::mem::replace(&mut self.batch, r);
                self.flush_batch();
                self.batch = own;
            }
        }
        // (The ring's bytes the card is through with given back.)
        if !self.ring.is_empty() {
            let done = self.ex.values().1;
            while let Some((_, end)) = self.ring.pop_front_if(|x| x.0 <= done) {
                self.mem.freed(end);
            }
        }
    }

    fn copy_staged(&mut self, copies: &[(u64, u64, u64)]) {
        if let Err(e) = self.ex.upload_staged(copies) {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Relaxed) < 16 {
                crate::warn!("half: frame builder: {} runs of the game's memory not copied to the card: {e}", copies.len());
            }
        }
    }

    /// A command reads or writes guest [a, a + n), which its section does not name: what the card lacks of
    /// it into `batch`, the pages the GPU's from now on where it writes.
    fn own_range(&mut self, a: u64, n: u64, written: bool) {
        let n = n.min(256 << 20);
        let mem = self.mem.clone();
        let mut g = mem.lock();
        if mem.ahead() {
            let (parts, runs) = mem.own(a, n, written);
            if !parts.is_empty() {
                self.copy_staged(&parts);
            }
            for (x, k) in runs {
                self.batch.run(x, k);
            }
        }
        g.pages.moment(&mut pages::Game, self.moment);
        if written {
            g.write((0, 0), a, n, &mut self.batch);
        } else {
            g.read(a, a.saturating_add(n), &mut self.batch);
        }
        g.pages.found(&mut self.batch);
    }

    /// `half cost`: the command just walked, begun at `t`.
    fn costs(&mut self, t: Option<u64>) {
        if let (Some(t), Some((_, _, by))) = (t, &mut self.cost) {
            let e = by.entry(self.now_prog).or_insert((0, 0));
            *e = (e.0 + 1, e.1 + ticks().wrapping_sub(t));
        }
    }

    /// `half steps` at a frame's end.
    fn steps_end(&mut self) {
        if let Some((left, _)) = &mut self.told {
            *left -= 1;
            if *left > 0 {
                return;
            }
        }
        match self.told.take() {
            Some((_, text)) => {
                let done = crate::run_dir().is_some_and(|d| std::fs::write(d.join("half-steps.txt"), text).is_ok());
                crate::info!("half: frame builder: the frames' steps {}", if done { "written" } else { "NOT written" });
            }
            None => {
                let n = *K_STEPS.get();
                if n > 0 {
                    K_STEPS.set("");
                    self.told = Some((n, String::new()));
                }
            }
        }
    }

    /// `half cost` at a frame's end: the lists once its frames are over.
    fn cost_end(&mut self) {
        if let Some((left, _, _)) = &mut self.cost {
            *left -= 1;
            if *left > 0 {
                return;
            }
        }
        let Some((_, n, by)) = self.cost.take() else {
            let n = *K_COST.get();
            if n > 0 {
                K_COST.set("");
                self.cost = Some((n, n, HashMap::default()));
                COSTING.store(true, Relaxed);
            }
            return;
        };
        let f = n.max(1) as f64;
        let ms = |t: u64| t as f64 * ns_a_tick() / 1e6 / f;
        let mut v: Vec<_> = by.into_iter().collect();
        v.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
        for (what, is) in [("draws", true), ("dispatches", false)] {
            let of = v.iter().filter(|x| (x.0 .0 != 0) == is);
            let (k, n, t) = of.fold((0, 0, 0), |a, x| (a.0 + 1, a.1 + x.1 .0, a.2 + x.1 .1));
            crate::info!("half: frame builder: cost: a frame's {what}: {:.0} of {k} programs, {:.2} ms", n as f64 / f, ms(t));
        }
        COSTING.store(false, Relaxed);
        let mut g: Vec<_> = std::mem::take(&mut *WORKED.lock()).into_iter().collect();
        g.sort_by_key(|x| std::cmp::Reverse(x.1 .1));
        for (what, (n, t)) in g.iter().take(40) {
            crate::info!("half: frame builder: cost:   places worked out: {:.2} ms in {:.0} a frame, {:.1} us each: {what}", ms(*t), *n as f64 / f, ms(*t) * f * 1e3 / *n as f64);
        }
        let of = |h: u64| super::scan::named(h).map_or(String::new(), |(p, w)| {
            use rdna::analysis::ResKind as K;
            let c = |k: K| p.plan.resources.iter().filter(|r| r.kind == k).count();
            format!("{} loads, {} buffers, {} globals ({} written), {} images, {} tables, {} samplers, {} dwords", p.plan.loads.len(), c(K::Buffer), c(K::Global), p.plan.resources.iter().filter(|r| r.written && matches!(r.kind, K::Buffer | K::Global)).count(), c(K::Image), c(K::ImageTable), c(K::Sampler), w.dwords())
        });
        let recs = std::mem::take(&mut self.rec_cost);
        for ((a, b), (n, t)) in v.iter().take(70) {
            let each = ms(*t) * f * 1e3 / (*n).max(1) as f64;
            if each >= 5.0 {
                let r = recs.get(&(*a, *b)).copied().unwrap_or_default();
                let x = |k: usize| format!("{:.1} a frame, {:.1} us each", r[k].0 as f64 / f, ms(r[k].1) * f * 1e3 / r[k].0.max(1) as f64);
                crate::info!("half: frame builder: cost:   vs {a:016x} ps or cs {b:016x}: records there {}; made again {}; made here {}", x(0), x(1), x(2));
            }
            if *a != 0 {
                crate::info!("half: frame builder: cost:   {:.2} ms in {:.0} draws, {each:.1} us each: vs {a:016x} ({}) ps {b:016x} ({})", ms(*t), *n as f64 / f, of(*a), of(*b));
            } else {
                crate::info!("half: frame builder: cost:   {:.2} ms in {:.0} dispatches, {each:.1} us each: cs {b:016x} ({})", ms(*t), *n as f64 / f, of(*b));
            }
        }
    }

    /// A submission of `queue` handed over: walked after the queue's earlier ones still waiting,
    /// then every queue whose wait the builder's labels now meet, until none can go on.
    fn submit_cursor(&mut self, queue: u32, cur: Cursor) {
        self.fifo.entry(queue).or_default().push_back(cur);
        self.pump();
    }

    /// Every queue's waiting submissions walked as far as the builder's labels let them.
    fn pump(&mut self) {
        loop {
            let mut progress = false;
            let queues: Vec<u32> = self.fifo.keys().copied().collect();
            for q in queues {
                while let Some(mut cur) = self.fifo.get_mut(&q).and_then(|f| f.pop_front()) {
                    let before = cur.position();
                    // (Walked after the engine's thread went on from its submission: said from
                    // frame `DS_HALF_DRAW_LATE` on, with what it had stopped at.)
                    if late_from() <= self.frame && cur.sub < self.sub_seq && !cur.late.is_empty() {
                        static N: AtomicU64 = AtomicU64::new(0);
                        if N.fetch_add(1, Relaxed) < 2000 {
                            crate::info!("half: frame builder: late: frame {} submission {}: queue {q:#x}'s list of submission {} tried again: it stopped at {}", self.frame + 1, self.sub_seq, cur.sub, cur.late);
                        }
                    }
                    if self.run_cursor(q, &mut cur) {
                        progress = true;
                        if self.solo {
                            self.ended.push(cur.sub);
                        }
                        continue;
                    }
                    cur.late = std::mem::take(&mut self.stopped_at);
                    if cur.position() != before || cur.since.is_none() {
                        cur.since = Some(std::time::Instant::now());
                    }
                    progress |= cur.position() != before;
                    self.fifo.entry(q).or_default().push_front(cur);
                    break;
                }
            }
            self.fifo.retain(|_, f| !f.is_empty());
            if !progress {
                break;
            }
        }
    }

    /// At a frame's end: submissions still waiting on labels for more than two frames walked on
    /// past their waits (a label the builder's commands never wrote), logged.
    fn unstick(&mut self) {
        let frame = self.frame;
        // (Alone by time, two seconds at the same wait: what it waits for may take the CPU longer than
        // frames of the builder's.)
        let solo = self.solo;
        let late = |c: &Cursor| if solo { c.since.is_some_and(|t| t.elapsed() > std::time::Duration::from_secs(2)) } else { frame > c.frame + 2 };
        let stuck: Vec<u32> = self.fifo.iter().filter(|(_, f)| f.front().is_some_and(late)).map(|(&q, _)| q).collect();
        for q in stuck {
            // (Freed with one before it.)
            let Some((of, at)) = self.fifo.get(&q).and_then(|f| f.front()).filter(|&c| late(c)).map(|c| (c.frame, c.late.clone())) else { continue };
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Relaxed) < 16 {
                crate::warn!("half: frame builder: queue {q:#x}'s submission of frame {} still waits on a label at frame {}: walked on past its wait: {at}", of + 1, frame + 1);
            }
            WAITS_FORCED.fetch_add(1, Relaxed);
            self.force_wait = true;
            self.pump();
            self.force_wait = false;
        }
    }

    /// A memory wait's condition by the builder's own labels (`labels`, the words its commands
    /// wrote): Some(true) met, Some(false) not met yet (a label its commands write), None for a
    /// wait it does not judge (registers, a label only the CPU writes: walked past as before,
    /// polled a little with `DS_HALF_DRAW_WAITS=1` in `effect`).
    fn label_wait(&mut self, op: u32, p: &[u32]) -> Option<bool> {
        let w = |k: usize| p.get(k).copied().unwrap_or(0);
        let c = w(0);
        if (c >> 4) & 3 != 1 || self.force_wait || no_waitq() {
            return None;
        }
        let wide = op == ::native::pm4::op::WAIT_REG_MEM64;
        let addr = ::native::pm4::wait_addr(w(1), w(2), wide);
        // (At a shot: the frame's first waits logged, with the builder's label and the CPU's word.)
        if self.shot.is_some() && self.shot_waits < 48 {
            self.shot_waits += 1;
            let cpu = if crate::gpu::cp::guest_readable(addr, 4) { Some(unsafe { std::ptr::read_volatile(addr as *const u32) }) } else { None };
            crate::info!("half: frame builder: shot wait: queue {:#x} at {addr:#x} func {} ref {:#x} mask {:#x}{}: the builder's label {:?} (now frame {}), the CPU's word {cpu:x?}", self.cur_queue, c & 7, w(3), w(4), if wide { " (64-bit)" } else { "" }, self.labels.get(&addr), self.frame);
        }
        // (Its word the builder's own or guest memory's, `label_is_ours`. A label its commands never
        // wrote: guest memory's, whoever writes it, the CPU or a list not walked yet.)
        let frame = self.frame;
        if self.solo && pages::behind(addr, 8) {
            self.fetch(&[(addr, 8)]);
        }
        // (And whether the CPU wrote it, or a program: not the word the builder's command wrote last.)
        let word = |labels: &HashMap<u64, (u32, u64, u64)>, a: u64| -> (u32, bool) {
            let own = labels.get(&a);
            if own.is_none_or(|x| !label_is_ours(Some((x.1, x.2)), frame, pages::label_arrived(a))) && crate::gpu::cp::guest_readable(a, 4) {
                // SAFETY: readable memory of the game's.
                let x = unsafe { std::ptr::read_volatile(a as *const u32) };
                return (x, own.is_none_or(|o| o.0 != x));
            }
            (own.map_or(0, |x| x.0), false)
        };
        let (lo, mut cpu) = word(&self.labels, addr);
        let v = if wide {
            let (hi, c) = word(&self.labels, addr + 4);
            cpu |= c;
            lo as u64 | (hi as u64) << 32
        } else {
            lo as u64
        };
        let a64 = |lo: u32, hi: u32| lo as u64 | (hi as u64) << 32;
        let (reference, mask) = if wide { (a64(w(3), w(4)), a64(w(5), w(6))) } else { (w(3) as u64, w(4) as u64) };
        let (v, r) = (v & mask, reference & mask);
        let met = match c & 7 {
            0 => true,
            1 => v < r,
            2 => v <= r,
            3 => v == r,
            4 => v != r,
            5 => v >= r,
            6 => v > r,
            _ => true,
        };
        // (A queue that met a label before its producer's list was walked went past it: each of the
        // semaphores' ring at its first use, the async queues' work ahead of the work it reads.)
        if !met {
            WAITS_HELD.fetch_add(1, Relaxed);
            self.stopped_at = format!("{addr:#x} holds {v:#x}, function {} of {r:#x}; the builder's own {:x?}, arrived {} times", c & 7, self.labels.get(&addr), pages::label_arrived(addr));
        }
        self.released = (met && cpu).then_some(addr);
        // (While the chain is recorded: what each list waits for, and the list that wrote it last.)
        if super::solo::chaining() {
            super::solo::mark("wait of", self.cur_sub, addr);
            super::solo::mark(if met { "met by" } else { "held by list" }, self.label_by.get(&addr).copied().unwrap_or(0), v);
        }
        Some(met)
    }

    /// A label word the builder's commands write: its value, the frame, how often so far.
    fn label_put(&mut self, a: u64, v: u32) {
        pages::label(a);
        // (The guest thread stores it, `acts`.)
        if self.solo {
            pages::back(a, 4);
        }
        let n = self.labels.get(&a).map_or(0, |x| x.2) + 1;
        self.labels.insert(a, (v, self.frame, n));
        self.label_by.insert(a, self.cur_sub);
    }

    /// Copies guest [addr, addr+n) to the card's window of it, as it stands now: whole 64 KiB
    /// pieces, each once a frame (a piece not readable whole, only the part asked for).
    /// A command reads (or writes a part of) guest [addr, addr + n): what the card lacks of the CPU's
    /// words there goes to it before the command (`flush_uploads`).
    fn upload(&mut self, addr: u64, n: u64) {
        self.own_range(addr, n, false);
    }

    /// Guest [addr, addr + n) the next command's to write, outside the programs (labels, fills and
    /// copies): what the card lacks there goes to it first, the pages the GPU's from now on.
    fn claim(&mut self, addr: u64, n: u64) {
        if self.solo {
            self.acts.writes(addr, n);
            self.planned(0, addr, n);
        }
        // (Seen to as its section began.)
        if !self.effects_now.contains(&(addr, n)) {
            self.own_range(addr, n, true);
            self.flush_batch();
        }
    }

    /// With `DS_HALF_ALONE_SCAN=check`: guest [a, a + n), about to be written by program `h` (0: the
    /// command processor), is among what its list was found to write.
    fn planned(&self, h: u64, a: u64, n: u64) {
        let Some(p) = &self.plan else { return };
        super::scan::CHECKED[0].fetch_add(1, Relaxed);
        if !p.covers(a, n) && super::scan::CHECKED[1].fetch_add(1, Relaxed) < 40 {
            crate::warn!("half: alone: scan check: frame {}: list {} writes {a:#x}+{n:#x} (program {h:016x}), which its scan did not tell", self.frame + 1, self.sub_seq);
        }
    }

    /// A program's spec on this executor: its stores marked alone, where what they write goes back to
    /// guest memory; beside the current renderer unmarked, without a written-bit map.
    fn marks(&self, s: rdna::translate::Spec) -> rdna::translate::Spec {
        if self.solo && !self.aside { s } else { ::native::exec::unmarked(&s) }
    }

    /// Alone: what the card holds of the pages at these spans whose results did not go back so far
    /// (`pages::behind`) into guest memory, now, and from now on it goes back.
    fn fetch(&mut self, spans: &[(u64, u64)]) {
        {
            let mut g = self.mem.lock();
            spans.iter().for_each(|&(a, n)| g.learn(a, n));
        }
        let mut parts = Vec::new();
        spans.iter().for_each(|&(a, n)| pages::behind_parts(a, n, &mut parts));
        parts.sort_unstable();
        parts.dedup();
        if parts.is_empty() {
            return;
        }
        // (The CPU's newest words to the card first: what comes back is both.)
        for &(a, n) in &parts {
            self.upload(a, n);
        }
        self.flush_uploads();
        const MOST: u64 = 1 << 20;
        let pieces: Vec<(u64, u64)> = parts.iter().flat_map(|&(a, n)| (0..n.div_ceil(MOST)).map(move |k| (a + k * MOST, MOST.min(n - k * MOST)))).filter(|&(a, n)| self.ex.mirror.contains(a, n)).collect();
        match self.ex.read_mirror_many(&pieces) {
            Ok(read) => {
                for (&(a, _), g) in pieces.iter().zip(&read) {
                    for (k, page) in g.chunks_exact(4096).enumerate() {
                        let w: Vec<u32> = page.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                        pages::land_page(a + 4096 * k as u64, &w);
                    }
                }
            }
            Err(e) => {
                static N: AtomicU64 = AtomicU64::new(0);
                if N.fetch_add(1, Relaxed) < 16 {
                    crate::warn!("half: alone: {} spans of the card's memory not fetched: {e}", pieces.len());
                }
            }
        }
        {
            let mut g = self.mem.lock();
            parts.iter().for_each(|&(a, n)| g.asked(a, n));
        }
        FETCHED[0].fetch_add(1, Relaxed);
        FETCHED[1].fetch_add(parts.iter().map(|x| x.1 / 4096).sum(), Relaxed);
    }

    /// Alone: the work so far to the card, and what the game waits for behind it to the guest thread.
    fn point(&mut self) {
        self.counted();
        if !self.solo {
            return;
        }
        // (What the game asked for of memory that did not go back.)
        if let Some((spans, n)) = super::solo::fetches() {
            self.fetch(&spans);
            super::solo::served(n);
        }
        if let Err(e) = self.acts.send(&mut self.ex) {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Relaxed) < 16 {
                crate::error!("half: alone: a point not made: {e}");
            }
        }
        super::solo::ended(&mut self.ended);
    }

    /// Alone: the game's flip packet (handle, display buffer, mode, argument): the picture to the
    /// window, the flip's ticket committed once the card is done with the work before it.
    fn flip(&mut self, args: &[u32]) {
        let (handle, index) = (args[0] as i32, args[1] as i32);
        let arg = (args.get(3).copied().unwrap_or(0) as u64 | (args.get(4).copied().unwrap_or(0) as u64) << 32) as i64;
        let at = self.frame + 1;
        {
            let Builder { ex, imgs, show, display, .. } = self;
            if let Some(a) = *display {
                let key = imgs.by_base.get(&a).and_then(|ks| ks.iter().copied().max_by_key(|k| k.2 as u64 * k.3 as u64));
                if let Some((img, _, _)) = key.and_then(|k| imgs.targets.get(&k)) {
                    show.show(ex, img, a, at);
                }
            }
        }
        // (The flips before it committed first: the queue may be full of them.)
        self.point();
        self.acts.flip(handle, index, arg);
    }

    /// What is recorded so far handed to the card.
    fn submit_now(&mut self) {
        let _p = Prof::new(8);
        // (The next one begins with a barrier for all before it.)
        self.steps.clear();
        if let Err(e) = self.ex.flush() {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Relaxed) < 8 {
                crate::warn!("half: frame builder: work not submitted: {e}");
            }
        }
    }

    /// What `upload` found copied to the card, before the next command.
    fn flush_uploads(&mut self) {
        if !self.mem.ahead() {
            let mem = self.mem.clone();
            mem.lock().pages.found(&mut self.batch);
        }
        self.flush_batch();
    }

    /// `batch` copied to the card, before the next command.
    fn flush_batch(&mut self) {
        if self.batch.is_empty() {
            return;
        }
        // (The words kept after the runs: where both are of one page, in two copies.)
        let (r, k) = (&self.batch.runs, &self.batch.kept);
        if !r.is_empty() && !k.is_empty() && (r.len() * k.len() > 4096 || k.iter().any(|k| r.iter().any(|r| k.0 < r.0 + r.1 && r.0 < k.0 + 4 * k.3 as u64))) {
            let kept = self.batch.take_kept();
            self.copy_batch();
            self.batch = kept;
        }
        self.copy_batch();
    }

    /// The batch to the card in one copy.
    fn copy_batch(&mut self) {
        {
            let _p = Prof::new(2);
            let _c = Prof::new(15);
            // SAFETY: readable memory of the game's (`Pages::take`), the engine's submitting thread
            // held meanwhile; and words, as bytes.
            let mut items: Vec<(u64, &[u8])> = self.batch.runs.iter().map(|&(a, n)| (a, unsafe { std::slice::from_raw_parts(a as *const u8, n as usize) })).collect();
            items.extend(self.batch.kept.iter().map(|k| {
                let w = self.batch.words(k);
                (k.0, unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, 4 * w.len()) })
            }));
            COUNTS[4].fetch_add(items.iter().map(|x| x.1.len() as u64).sum(), Relaxed);
            if crate::half::allocs::on() {
                items.iter().for_each(|x| crate::half::allocs::copied(x.0, x.1.len() as u64));
            }
            if let Err(e) = self.ex.upload_many(&items) {
                static N: AtomicU64 = AtomicU64::new(0);
                if N.fetch_add(1, Relaxed) < 16 {
                    crate::warn!("half: frame builder: {} runs of the game's memory not copied to the card: {e}", items.len());
                }
            }
        }
        if let (Some((a, _)), true) = (word_probe(), self.shot.is_some()) {
            if let Some((r, n)) = self.batch.runs.iter().copied().chain(self.batch.kept.iter().map(|x| (x.0, 4 * x.3 as u64))).find(|&(r, n)| a >= r && a < r + n) {
                self.word_check(&|| format!("a copy of {r:#x}+{n:#x}"));
            }
        }
        self.batch.clear();
    }

    /// The classes of the images the record binds that its pipeline is made for (`classes_of`): alone
    /// the form the preparation made, which takes whatever kind of image comes, as the current renderer
    /// begins with: the exact one was made on the spot, the title's first frame 54 s of it at every
    /// start, run 20261219-040857.
    fn classes(&self, p: &'static Prog, rec: &[u32]) -> Vec<(usize, rdna::translate::NumClass)> {
        let c = classes_of(&p.layout, rec);
        if self.solo { super::exec::general_of(p, &c) } else { c }
    }

    /// Their hash, worked out once for a program and the classes `sig` stands for.
    fn classes_made(&mut self, p: &'static Prog, rec: &[u32], sig: u64) -> u64 {
        if let Some(&h) = self.made_with.get(&(p.hash, sig)) {
            return h;
        }
        let h = classes_hash(&self.classes(p, rec));
        self.made_with.insert((p.hash, sig), h);
        h
    }

    /// The program's record written (its images given heap indices, its buffers' memory on the
    /// card) into the room `slot` keeps for it, the caller's to give back; and the classes of the
    /// images it binds (`classes_sig`).
    fn record(&mut self, s: &Stage, room: &mut Room, slot: usize) -> Option<(Rec, u64)> {
        if COSTING.load(Relaxed) {
            let (t, again) = (ticks(), self.again);
            let r = self.record_now(s, room, slot);
            let k = if matches!(r, Some((Rec::There(..), _))) { 0 } else if self.again != again { 1 } else { 2 };
            let e = &mut self.rec_cost.entry(self.now_prog).or_default()[k];
            *e = (e.0 + 1, e.1 + ticks().wrapping_sub(t));
            return r;
        }
        self.record_now(s, room, slot)
    }

    fn record_now(&mut self, s: &Stage, room: &mut Room, slot: usize) -> Option<(Rec, u64)> {
        // (The scan's, where no check wants more of it and its tables stand as it read them.)
        if let Some(r) = s.ready.as_ref().filter(|_| self.is_plain) {
            if !self.fresh && room.spans[r.spans.0 as usize..(r.spans.0 + r.spans.1) as usize].iter().any(|x| !pages::unchanged(x.a, x.n as u64, room.seq) && !super::scan::stands(s.w, x, room.read)) {
                self.again += 1;
                // (It may touch other memory than its step told.)
                if self.stepping {
                    self.ex.order();
                    self.steps.clear();
                    self.steps.add_unknown();
                }
            } else {
                let _p = Prof::new(1);
                let sig = self.record_ready(s, r, room)?;
                return Some((Rec::There(r.rec.0, r.rec.1), sig));
            }
        }
        let user = room.user(s);
        let mut rec = std::mem::take(&mut self.recs[slot]);
        let mut srcs = std::mem::take(&mut self.srcs);
        let sig = self.record_into(s.p, s.w, s.code, &user, &mut rec, &mut srcs, room.seen);
        self.srcs = srcs;
        match sig {
            Some(s) => Some((Rec::Own(rec), s)),
            None => {
                self.recs[slot] = rec;
                None
            }
        }
    }

    /// A record's room back for the next one's.
    fn give(&mut self, r: Rec, slot: usize) {
        if let Rec::Own(v) = r {
            self.recs[slot] = v;
        }
    }

    /// As of here: whether the scan's records do (`plain`), and whether barriers go by what the steps touch
    /// (`DS_HALF_STEPS=0`: a full one at each of the game's flushes and waits, as until 2026-12-19).
    fn set_plain(&mut self) {
        static ON: OnceLock<bool> = OnceLock::new();
        self.is_plain = self.plain();
        self.quick = self.is_plain && !self.sync && !self.listing && self.jobs.is_empty() && self.traced.is_empty() && nothing_asked();
        self.memo.targets(crate::half::textures::targets_made());
        let stepping = self.is_plain && *ON.get_or_init(|| std::env::var("DS_HALF_STEPS").ok().as_deref() != Some("0"));
        if stepping != self.stepping {
            // (What was recorded the other way: before all that comes.)
            self.ex.order();
            self.steps.clear();
            self.stepping = stepping;
        }
    }

    /// The command processor writes words at guest `a`: recorded when it has to be, in its order among the
    /// steps.
    fn put_words(&mut self, a: u64, vals: &[u32]) -> Result<(), String> {
        if !self.stepping {
            return self.ex.write(a, vals);
        }
        let w = [(a, a + 4 * vals.len() as u64)];
        let t = ::native::exec::steps::Touched { writes: &w, ..Default::default() };
        if !self.steps.meets(&t) && self.ex.write_later(a, vals)? {
            self.steps.add(&t);
            return Ok(());
        }
        self.ex.order();
        self.steps.clear();
        self.ex.write(a, vals)
    }

    /// Before work of the command processor's that is recorded by itself, with a barrier after it.
    fn by_itself(&mut self) {
        if self.stepping {
            self.ex.order();
            self.steps.clear();
        }
    }

    /// No trace or check asks for what only a record written here tells.
    fn plain(&self) -> bool {
        CONTINUOUS.load(Relaxed) && self.shot.is_none() && !self.listed && self.writers.is_none() && !*K_READCHECK.get() && !self.watching() && !(!nan_bases().is_empty() && self.frame + 1 == nan_frame())
    }

    /// The place of an image or sampler worked out, and kept while it holds (`Memo`).
    fn work_out(&mut self, a: &Ask) -> Option<u32> {
        if COSTING.load(Relaxed) {
            let t = ticks();
            CAME_OUT.lock().clear();
            let r = self.work_out_now(a);
            let t = ticks().wrapping_sub(t);
            let mut g = WORKED.lock();
            let e = g.entry(format!("{:?} {}{}", a.what, if a.view.storage { "storage " } else { "" }, CAME_OUT.lock())).or_insert((0, 0));
            *e = (e.0 + 1, e.1 + t);
            return r;
        }
        self.work_out_now(a)
    }

    fn work_out_now(&mut self, a: &Ask) -> Option<u32> {
        use super::scan::What;
        self.memo.n[1] += 1;
        let miss = std::cell::RefCell::new(Vec::new());
        let mut tries = 0;
        loop {
            let solo = self.solo;
            let mut reg = Reg { ex: &mut self.ex, zero: &mut self.zero, tex: Some(&mut self.tex), imgs: Some(&mut self.imgs), trace: None, gpu_mem: Some((&*self.mem.state, self.ended_frames, self.frame)), miss: solo.then_some(&miss), holds: Holds::Not };
            let i = match a.what {
                What::Image => reg.image(&a.t, a.view).ok()?,
                What::Sampler(c) => reg.sampler(&[a.t[0], a.t[1], a.t[2], a.t[3]], c).ok()?,
                What::None => {
                    reg.holds = Holds::Always;
                    reg.none(a.view)
                }
            };
            let holds = reg.holds;
            // (Textures in memory behind the card: fetched, and asked for again.)
            let list = std::mem::take(&mut *miss.borrow_mut());
            tries += 1;
            if !list.is_empty() && tries <= 8 {
                self.fetch(&list);
                continue;
            }
            if list.is_empty() {
                let base = if a.what == What::Image { (a.t[0] as u64 | (a.t[1] as u64 & 0xFF) << 32) << 8 } else { 0 };
                let cell = self.imgs.cell(base);
                self.memo.keep(a, i, holds, self.frame as u32, cell, self.imgs.vers[cell as usize]);
            }
            return Some(i);
        }
    }

    /// The place of the section's ask `k`: found for it already, while nothing moved since; known; or worked
    /// out.
    fn place_of(&mut self, k: usize, a: &Ask) -> Option<Placed> {
        let how = memo_how();
        if let Some(p) = self.placed.get(k).filter(|p| p.stamp == self.imgs.stamp + 1 && how == super::scan::How::On) {
            return Some(*p);
        }
        let i = match self.memo.known(a, self.frame as u32, &self.imgs.vers).filter(|_| how != super::scan::How::Off) {
            Some(i) => {
                if how == super::scan::How::Check {
                    let now = self.work_out(a)?;
                    MEMO_CHECKED[0].fetch_add(1, Relaxed);
                    if now != i && MEMO_CHECKED[1].fetch_add(1, Relaxed) < 40 {
                        let t = crate::gpu::desc::Tsharp::decode(&a.t);
                        crate::warn!("half: places check: frame {}: {:?} {:?} of {:#x} {}x{}x{} fmt {} type {} was given {i}, worked out again {now}", self.frame + 1, a.what, a.view, t.base, t.width, t.height, t.depth, t.format, t.ty);
                    }
                }
                i
            }
            None => self.work_out(a)?,
        };
        let class = if a.what == super::scan::What::Image || a.what == super::scan::What::None { class_of_index(a.view.storage, i).map_or(0, |c| 1 + c as u32) } else { 0 };
        // (What working it out moved is before it.)
        let p = Placed { stamp: self.imgs.stamp + 1, i, class };
        if let Some(x) = self.placed.get_mut(k) {
            *x = p;
        }
        Some(p)
    }

    /// The scan's record: its images and samplers given their places, then as any (`placed`).
    fn record_ready(&mut self, s: &Stage, r: &Ready, room: &mut Room) -> Option<u64> {
        let uses = &room.uses[r.uses.0 as usize..(r.uses.0 + r.uses.1) as usize];
        let rec = &mut room.words[r.rec.0 as usize..(r.rec.0 + r.rec.1) as usize];
        // (The classes of its images with their places, as `classes_sig` tells them.)
        let mut sig = 0u64;
        if !uses.is_empty() {
            let _p = Prof::new(10);
            self.memo.n[0] += uses.len() as u64;
            for u in uses {
                let p = self.place_of(u.ask as usize, room.asks.get(u.ask as usize)?)?;
                if let Some(w) = rec.get_mut(u.at as usize) {
                    *w = p.i;
                }
                if u.res != 0 {
                    sig = class_put(sig, u.res - 1, p.class);
                }
            }
        }
        if r.tabled {
            sig = classes_sig(&s.p.layout, rec);
        }
        // (Its memory was seen to as its section began.)
        if !r.placed {
            self.ex.place(s.w, &s.p.plan, rec).ok()?;
        }
        if self.aside {
            for m in &self.put_off {
                self.ex.places().redirect(s.w, &s.p.plan, rec, m.to, m.n, m.from);
            }
        }
        if memo_how() == super::scan::How::Check {
            MEMO_CHECKED[0].fetch_add(1, Relaxed);
            let now = classes_sig(&s.p.layout, rec);
            if now != sig && MEMO_CHECKED[1].fetch_add(1, Relaxed) < 40 {
                crate::warn!("half: places check: frame {}: program {:016x}: the classes of its images {sig:016x}, worked out from its record {now:016x}", self.frame + 1, s.p.hash);
            }
        }
        Some(sig)
    }

    fn record_into(&mut self, p: &'static Prog, w: &'static Writer<'static>, code: u64, user: &[u32], rec: &mut Vec<u32>, srcs: &mut ::native::record::Sources, seen: Seen) -> Option<u64> {
        let _p = Prof::new(1);
        rec.resize(w.dwords(), 0);
        // (Continuous: the traces at the shots' frames only, not in every frame.)
        let trace_now = !CONTINUOUS.load(Relaxed) || self.shot.is_some() || self.listed;
        self.force_trace |= self.listed;
        let whole = trace_now && (trace_progs().contains(&p.hash) || std::mem::take(&mut self.force_trace)) && !self.traced.contains(&p.hash);
        let nan_on = !nan_bases().is_empty() && self.frame + 1 == nan_frame();
        let watch_on = self.watching();
        let zw = zero_watch().filter(|_| self.shot.is_some());
        let tracing = (trace_now && (!trace_bases().is_empty() || whole) && !self.traced.contains(&p.hash)) || nan_on || watch_on || zw.is_some();
        let mut trace = Vec::new();
        // (What the command reads and writes comes with its record: asked for apart, each of its
        // pointer chains was read up to four times more, ~25 of a frame's ~140 ms.)
        // (Its scalar loads' places only for the checks: what the CPU gathered is in the record, and the
        // card reads none of it there.)
        srcs.lean = !tracing && self.writers.is_none();
        let r = {
            let _p = Prof::new(10);
            let miss = std::cell::RefCell::new(Vec::new());
            let mut tries = 0;
            loop {
                let solo = self.solo;
                let mut reg = Reg { ex: &mut self.ex, zero: &mut self.zero, tex: Some(&mut self.tex), imgs: Some(&mut self.imgs), trace: tracing.then_some(&mut trace), gpu_mem: Some((&*self.mem.state, self.ended_frames, self.frame)), miss: solo.then_some(&miss), holds: Holds::Not };
                let r = w.write_ex(user, code, &mut Noted(solo.then_some(&miss)), &mut reg, rec, Some(srcs));
                let list = std::mem::take(&mut *miss.borrow_mut());
                tries += 1;
                // (Pointers behind pointers: once for each step of a chain at most.)
                if list.is_empty() || tries > 8 {
                    break r;
                }
                self.fetch(&list);
                trace.clear();
            }
        };
        // (`DS_HALF_DRAW_ZEROWATCH`: this program writes the watched image through a storage view.)
        if let Some(zb) = zw {
            self.zero_hit |= trace.iter().any(|(b, st, _)| *st && *b == zb);
        }
        // (`DS_HALF_DRAW_NANWATCH`: a watched address this program writes through a storage view,
        // checked after its command; a draw's records gathered for its colour targets' check.)
        if watch_on {
            for (b, st, _) in &trace {
                if *st && nan_watch().contains(b) && !self.watched.contains(b) && !self.watch_due.iter().any(|x| x.1 == *b) {
                    self.watch_due.push((p.hash, *b));
                }
            }
            self.watch_trace.extend(trace.iter().cloned());
        }
        if nan_on {
            for (b, st, _) in &trace {
                if *st && nan_bases().contains(b) && !self.nan_due.iter().any(|x| x.1 == *b) {
                    self.nan_due.push((p.hash, *b));
                }
            }
        }
        if whole {
            self.traced.insert(p.hash);
            // (Its instructions, once a run, beside the pictures.)
            static WRITTEN: Mutex<Vec<u64>> = Mutex::new(Vec::new());
            if !WRITTEN.lock().contains(&p.hash) {
                WRITTEN.lock().push(p.hash);
                if let Some(dir) = crate::run_dir().map(|d| d.join("half-frames")) {
                    let _ = std::fs::create_dir_all(&dir);
                    let text: String = p.insts.iter().map(|i| rdna::disasm(i) + "\n").collect();
                    let _ = std::fs::write(dir.join(format!("prog-{:016x}.txt", p.hash)), text);
                }
            }
            crate::info!("half: frame builder: trace: frame {} program {:016x} at {code:#x}, user {user:x?}:", self.frame + 1, p.hash);
            for (_, _, l) in trace.iter().take(48) {
                crate::info!("half: frame builder: trace:   image {l}");
            }
            let _ = self.ex.flush().and_then(|_| self.ex.wait_idle());
            for (r, base, size) in w.buffer_ranges(user, code, &mut Guest) {
                let res = p.plan.resources.get(r);
                let written = res.is_some_and(|x| x.written);
                // (Its first words on the builder's GPU before this command, beside the CPU's.)
                let n = size.min(64) & !3;
                let g: Option<Vec<u32>> = (n > 0).then(|| self.ex.read_mirror(base & !3, n).ok()).flatten().map(|g| g.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
                let c: Option<Vec<u32>> = (n > 0 && crate::gpu::cp::guest_readable(base & !3, n)).then(|| unsafe { std::slice::from_raw_parts((base & !3) as *const u32, (n / 4) as usize) }.to_vec());
                crate::info!("half: frame builder: trace:   resource {r} {:?} at {base:#x}+{size:#x}{}: the builder's GPU {g:x?}, the CPU's {c:x?}", res.map(|x| x.kind), if written { " written" } else { "" });
                if written {
                    self.readback.push((p.hash, r, base));
                }
            }
            // (The memory its scalar loads read, descriptor tables and constants: the builder's
            // GPU words before this command takes them beside the CPU's.)
            let srcs = w.load_sources(user, code, &mut Guest);
            let _ = self.ex.flush().and_then(|_| self.ex.wait_idle());
            for (k, (_, addr, dwords)) in srcs.iter().enumerate().take(12) {
                let n = (4 * (*dwords as u64)).min(64);
                let g: Option<Vec<u32>> = self.ex.read_mirror(addr & !3, n).ok().map(|g| g.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
                let c: Option<Vec<u32>> = crate::gpu::cp::guest_readable(addr & !3, n).then(|| unsafe { std::slice::from_raw_parts((addr & !3) as *const u32, (n / 4) as usize) }.to_vec());
                crate::info!("half: frame builder: trace:   load {k} at {addr:#x} ({dwords} dwords): the builder's GPU {g:x?}, the CPU's {c:x?}; {}, held {}", self.mem.lock().pages.said(*addr), ::native::exec::held_any(*addr, 4));
            }
        } else if trace_now && tracing && !trace_bases().is_empty() && !self.traced.contains(&p.hash) && trace.iter().any(|(b, _, _)| trace_bases().contains(b)) {
            self.traced.insert(p.hash);
            let writes = trace.iter().any(|(b, st, _)| *st && trace_bases().contains(b));
            crate::info!("half: frame builder: trace: frame {} program {:016x} at {code:#x} ({} images{}):", self.frame + 1, p.hash, trace.len(), if writes { ", writes a traced one" } else { "" });
            for (_, _, l) in trace.iter().take(48) {
                crate::info!("half: frame builder: trace:   {l}");
            }
        }
        if r.is_err() {
            return None;
        }
        // (What the program reads on the card: its buffers, and the memory its scalar loads read
        // there, descriptor tables and constants.)
        if self.writers.is_some() {
            let m = self.moment;
            for (a, what) in srcs.ranges.iter().map(|x| (x.1, "a buffer")).chain(srcs.loads.iter().map(|x| (x.1, "a load"))) {
                if let Some(f) = pages::freed_after(a, m) {
                    static N: AtomicU64 = AtomicU64::new(0);
                    if N.fetch_add(1, Relaxed) < 40 {
                        crate::warn!("half: alone: return check: program {:016x} of a submission of moment {m} names {what} at {a:#x}, whose MiB the engine freed at moment {f}", p.hash);
                    }
                }
            }
        }
        self.placed(p, w, rec, &srcs.ranges, &srcs.gpu, seen)
    }

    /// What a record's command needs on the card brought there, what it writes told, its addresses made the
    /// card's: the classes of the images it binds (`classes_sig`).
    fn placed(&mut self, p: &'static Prog, w: &'static Writer<'static>, rec: &mut [u32], ranges: &[(usize, u64, u64)], gpu: &[(u64, u32)], seen: Seen) -> Option<u64> {
        let pb = Prof::new(11);
        for &(r, base, size) in ranges {
            // (Its pages claimed whole, the CPU's readable or not: a write through a device address
            // into a page never claimed faults, as GPU-only memory, a target's metadata, has none
            // uploaded.)
            let (m, g) = (&mut self.ex.mirror, &self.ex.gpu);
            // (Where the placing caps what it claims of a large one; it claims the rest itself.)
            if size > CLAIMED_WHOLE && m.contains(base, 4) {
                let n = size.min(256 << 20).min(m.base + m.size - base);
                let _ = m.claim(g, base, n);
            }
            // (What it writes the GPU's from now on.)
            if size > 0 && p.plan.resources.get(r).is_some_and(|x| x.written) {
                let _pm = Prof::new(13);
                if self.solo {
                    self.acts.writes(base, size.min(256 << 20));
                }
                if !seen.written(base, size.min(256 << 20)) {
                    self.say_written(p, r, base, size);
                    self.own_range(base, size, true);
                }
            } else if !seen.read(base, size.min(256 << 20)) {
                self.upload(base, size);
            }
        }
        drop(pb);
        let ps = Prof::new(12);
        // (And the loads the program reads on the GPU itself, data-only ones: left out, the card
        // kept what an earlier take brought. The index culling's job blocks, which the engine
        // writes again each frame, were an earlier frame's: a draw slot got another mesh than its
        // draw's instance data and the courtyard a cliff, run 20261218-133533.)
        for &(addr, dwords) in gpu {
            if !seen.read(addr, 4 * dwords as u64) {
                self.upload(addr, 4 * dwords as u64);
            }
        }
        self.flush_uploads();
        drop(ps);
        if *K_READCHECK.get() {
            for &(addr, dwords) in gpu {
                self.reads.note(&self.mem.lock().pages, p.hash, self.sub_seq, addr, dwords, false);
            }
            for &(r, base, size) in ranges {
                if !p.plan.resources.get(r).is_some_and(|x| x.written) {
                    self.reads.note(&self.mem.lock().pages, p.hash, self.sub_seq, base, (size / 4).min(u32::MAX as u64) as u32, true);
                }
            }
        }
        // (`DS_HALF_DRAW_TRACE`: a buffer of its covering a traced address, named once a frame.)
        if !trace_bases().is_empty() {
            for &(r, base, size) in ranges {
                if let Some(&t) = trace_bases().iter().find(|&&t| t >= base && t < base + size.max(4)) {
                    if self.traced_buffers.insert((p.hash, r)) {
                        crate::info!("half: frame builder: trace: frame {} program {:016x}: resource {r} {:?} at {base:#x}+{size:#x} covers {t:#x}{}", self.frame + 1, p.hash, p.plan.resources.get(r).map(|x| x.kind), if p.plan.resources.get(r).is_some_and(|x| x.written) { ", written" } else { ", read" });
                    }
                }
            }
        }
        let sig = classes_sig(&p.layout, rec);
        let _pp = Prof::new(14);
        self.ex.place(w, &p.plan, rec).ok()?;
        Some(sig)
    }

    /// The program reads and writes guest [base, base + size) through its resource `r`: what the card
    /// lacks there goes to it first, the memory is the GPU's from now on.
    fn say_written(&mut self, p: &'static Prog, r: usize, base: u64, size: u64) {
        if self.solo {
            self.planned(p.hash, base, size.min(256 << 20));
        }
        if let Some(w) = &mut self.writers {
            w.insert((base, size, p.hash), (self.frame, self.moment));
        }
        if ((self.shot.is_some() && *K_OWNCHECK.get()) || K_WATCHJUMP.get().is_some()) && self.own_seen.insert((p.hash, base, size)) {
            self.own_list.push((p.hash, r, base, size));
        }
    }

    /// A draw's target: the image at its address with this size and enough layers for the slices
    /// drawn into it (`need`: the draw's highest slice at this address and one; several MRTs or
    /// shadow cascades are slices of one array, though each target names one layer), this format's
    /// or a storage image's of the same texel size; made (its layers rounded up to a power of two)
    /// where none fits. Its attachment view of `slice`.
    fn target(&mut self, key: &crate::gpu::images::ImageKey, mip: u32, slice: u32, need: u32) -> Option<vk::ImageView> {
        let need = if key.ty3d { key.layers.max(1) } else { key.layers.max(need).max(slice + 1).max(1) };
        let depth = crate::gpu::images::is_depth(key.format);
        let found = self.imgs.by_base.get(&key.base).and_then(|ks| {
            ks.iter()
                .copied()
                .filter(|k| {
                    let f = vk::Format::from_raw(k.1);
                    k.2 == key.width && k.3 == key.height && k.4 >= need && k.5 > mip && (k.1 == key.format.as_raw() || (!depth && !crate::gpu::images::is_depth(f) && crate::gpu::images::texel_bytes(f) == crate::gpu::images::texel_bytes(key.format)))
                })
                .max_by_key(|k| k.4)
        });
        let id = match found {
            Some(k) => k,
            None => {
                let layers = slices_for(need, crate::half::textures::slices_at(key.base).filter(|x| !key.ty3d && x.0 == key.width && x.1 == key.height).map(|x| x.2));
                let levels = key.levels.max(mip + 1).max(1);
                let d = ImageDesc { format: key.format, width: key.width.max(1), height: key.height.max(1), layers, levels, ty3d: key.ty3d, cube: key.cube };
                match self.ex.make_image(&d) {
                    Ok(img) => {
                        let id = (key.base, key.format.as_raw(), key.width, key.height, layers, levels | if key.ty3d { VOLUME } else { 0 });
                        self.imgs.carry(&mut self.ex, id, &img);
                        self.imgs.add(&mut self.ex, id, img, key.format);
                        self.imgs.read_filed(&mut self.ex, id);
                        id
                    }
                    Err(e) => {
                        static N: AtomicU64 = AtomicU64::new(0);
                        if N.fetch_add(1, Relaxed) < 8 {
                            crate::warn!("half: frame builder: no target {key:?}: {e}");
                        }
                        return None;
                    }
                }
            }
        };
        self.imgs.touch(id, self.frame);
        self.imgs.fill(id);
        // (A depth target compute wrote last as colour, through an R32 storage view: those
        // texels into its depth plane before the draw.)
        if depth {
            if let Some(&w) = self.imgs.written.get(&key.base) {
                if w != id && !crate::gpu::images::is_depth(vk::Format::from_raw(w.1)) && w.2 == id.2 && w.3 == id.3 && crate::gpu::images::texel_bytes(vk::Format::from_raw(w.1)) == 4 {
                    if let (Some(c), Some(d)) = (self.imgs.targets.get(&w), self.imgs.targets.get(&id)) {
                        if self.ex.copy_through(&c.0, &d.0, 1, 4).is_ok() {
                            ALIAS_COPIES[0].fetch_add(1, Relaxed);
                        }
                    }
                }
            }
        }
        self.imgs.last(id);
        let vk_ = (id, key.format.as_raw(), mip, slice);
        if let Some(&v) = self.views.get(&vk_) {
            return Some(v);
        }
        let (img, _, _) = self.imgs.targets.get(&id)?;
        let v = self.ex.attachment_view(img, key.format, mip, slice).ok()?;
        self.views.insert(vk_, v);
        Some(v)
    }

    /// The command processor's memory work as the current renderer runs it (`exec::Front::effect`):
    /// WRITE_DATA and RELEASE_MEM's data as CP writes, DMA_DATA's fills and copies; then ordered
    /// before what follows (`Exec::order`). Counted by opcode for the frame (`EFFECTS`).
    fn effect(&mut self, op: u32, p: &[u32]) {
        let _p = Prof::new(6);
        use ::native::pm4::op as o;
        let w = |k: usize| p.get(k).copied().unwrap_or(0);
        let a64 = |lo: u32, hi: u32| lo as u64 | (hi as u64) << 32;
        *self.effects.entry(op).or_insert(0) += 1;
        let mut wrote: Option<(u64, u64)> = None;
        match op {
            o::RELEASE_MEM => {
                let data_sel = (w(1) >> 29) & 7;
                if self.shot.is_some() && self.shot_writes < 48 && !matches!(data_sel, 1 | 2) {
                    self.shot_writes += 1;
                    crate::info!("half: frame builder: shot label: queue {:#x} RELEASE_MEM data_sel {data_sel} at {:#x} (payload {:x?})", self.cur_queue, a64(w(2) & !3, w(3)), p);
                }
                let a = a64(w(2) & !3, w(3));
                let data = a64(w(4), w(5));
                let both = [data as u32, (data >> 32) as u32];
                let vals = match data_sel {
                    1 => &both[..1],
                    2 => &both[..],
                    _ => &[],
                };
                if !vals.is_empty() {
                    self.claim(a, 4 * vals.len() as u64);
                    super::solo::mark("label", a, self.cur_sub);
                    if self.put_words(a, vals).is_ok() {
                        wrote = Some((a, 4 * vals.len() as u64));
                    }
                    for (k, &v) in vals.iter().enumerate() {
                        self.label_put(a + 4 * k as u64, v);
                    }
                    if self.shot.is_some() && self.shot_writes < 48 {
                        self.shot_writes += 1;
                        crate::info!("half: frame builder: shot label: queue {:#x} RELEASE_MEM {a:#x} <- {vals:x?} (control {:#x})", self.cur_queue, w(1));
                    }
                }
                if self.solo {
                    if !vals.is_empty() {
                        self.acts.write(a, vals);
                    } else if matches!(data_sel, 3 | 4) {
                        self.acts.clock(a);
                    }
                    let int_sel = (w(1) >> 24) & 7;
                    if int_sel != 0 && int_sel != 3 {
                        self.acts.interrupt(w(6));
                    }
                }
            }
            // (A value of the command processor's into memory: the CPU reads it there.)
            o::COPY_DATA if self.solo => {
                let c = w(0);
                let (src, dst, wide) = (c & 0xF, (c >> 8) & 0xF, (c >> 16) & 1 != 0);
                let (from, to) = (a64(w(1), w(2)), a64(w(3), w(4)));
                if matches!(dst, 1 | 2 | 5) {
                    match src {
                        1 | 2 => {
                            if pages::behind(from, 8) {
                                self.fetch(&[(from, 8)]);
                            }
                            self.acts.copy(from, to, if wide { 8 } else { 4 })
                        }
                        5 if wide => self.acts.write(to, &[from as u32, (from >> 32) as u32]),
                        5 => self.acts.write(to, &[from as u32]),
                        9 => self.acts.clock(to),
                        _ => *self.effects.entry(0x1_0000 | op).or_insert(0) += 1,
                    }
                }
            }
            o::WRITE_DATA => {
                let c = w(0);
                let dst = (c >> 8) & 0xF;
                let no_incr = (c >> 16) & 1 != 0;
                if matches!(dst, 1 | 2 | 5) && p.len() > 3 {
                    let vals = if no_incr { &p[p.len() - 1..] } else { &p[3..] };
                    let a = a64(w(1), w(2));
                    self.claim(a, 4 * vals.len() as u64);
                    super::solo::mark("label", a, self.cur_sub);
                    if self.put_words(a, vals).is_ok() {
                        wrote = Some((a, 4 * vals.len() as u64));
                    }
                    for (k, &v) in vals.iter().enumerate() {
                        self.label_put((a & !3) + 4 * k as u64, v);
                    }
                    if aside_how() == AsideHow::Try {
                        self.aside_due |= self.aside && a == 0x10_16ff_f220;
                    }
                    if self.shot.is_some() && self.shot_writes < 48 {
                        self.shot_writes += 1;
                        crate::info!("half: frame builder: shot label: queue {:#x} WRITE_DATA {a:#x} <- {vals:x?} (control {c:#x})", self.cur_queue);
                    }
                    if self.solo {
                        self.acts.write(a, vals);
                    }
                }
            }
            // (A wait on memory the CPU releases after the submission, such as data it writes
            // late: polled in guest memory a little (5 ms a wait, 100 ms a frame), the frame's
            // uploads taken again after it when the CPU met it meanwhile. Waits on what the
            // current renderer's GPU writes are not met here: given up at once after the budget.)
            o::WAIT_REG_MEM | o::WAIT_REG_MEM64 => {
                let c = w(0);
                if waits_on() && (c >> 4) & 3 == 1 && self.wait_budget > 0 {
                    let wide = op == o::WAIT_REG_MEM64;
                    let addr = ::native::pm4::wait_addr(w(1), w(2), wide);
                    let (reference, mask) = if wide { (a64(w(3), w(4)), a64(w(5), w(6))) } else { (w(3) as u64, w(4) as u64) };
                    let met = |a: u64| -> Option<bool> {
                        let n = if wide { 8 } else { 4 };
                        if !crate::gpu::cp::guest_readable(a, n) {
                            return None;
                        }
                        let v = if wide { unsafe { std::ptr::read_volatile(a as *const u64) } } else { (unsafe { std::ptr::read_volatile(a as *const u32) }) as u64 };
                        let (v, r) = (v & mask, reference & mask);
                        Some(match c & 7 {
                            0 => true,
                            1 => v < r,
                            2 => v <= r,
                            3 => v == r,
                            4 => v != r,
                            5 => v >= r,
                            6 => v > r,
                            _ => false,
                        })
                    };
                    if met(addr) == Some(false) {
                        let t0 = std::time::Instant::now();
                        let most = std::time::Duration::from_millis(5).min(std::time::Duration::from_micros(self.wait_budget));
                        while t0.elapsed() < most && met(addr) == Some(false) {
                            std::thread::yield_now();
                        }
                        self.wait_budget = self.wait_budget.saturating_sub(t0.elapsed().as_micros() as u64);
                        if met(addr) == Some(true) {
                            WAITS_MET.fetch_add(1, Relaxed);
                            self.submit_now();
                            self.moment = super::solo::moment();
                        } else {
                            WAITS_GIVEN_UP.fetch_add(1, Relaxed);
                        }
                    }
                }
            }
            o::DMA_DATA => {
                let (c1, c6) = (w(0), w(5));
                let src_sel = (c1 >> 29) & 3;
                let dst_sel = (c1 >> 20) & 3;
                let bytes = (c6 & 0x03FF_FFFF) as u64;
                let (sas, das, saic, daic) = ((c6 >> 26) & 1 != 0, (c6 >> 27) & 1 != 0, (c6 >> 28) & 1 != 0, (c6 >> 29) & 1 != 0);
                let (src, dst) = (a64(w(1), w(2)), a64(w(3), w(4)));
                if bytes == 0 || dst_sel != 0 || das || daic || saic || bytes & 3 != 0 || !self.ex.mirror.contains(dst, bytes) {
                    *self.effects.entry(0x1_0000 | op).or_insert(0) += 1;
                } else if src_sel == 2 {
                    self.claim(dst, bytes);
                    self.by_itself();
                    if self.ex.fill(dst, bytes, src as u32).is_ok() {
                        wrote = Some((dst, bytes));
                    }
                    if self.solo {
                        if bytes <= 64 {
                            self.acts.write(dst, &vec![src as u32; (bytes / 4) as usize]);
                        } else if bytes <= 64 << 10 {
                            self.acts.range(dst, bytes);
                        }
                    }
                    self.fills(dst, dst + bytes, src as u32 == 0);
                } else if matches!(src_sel, 0 | 3) && !sas && self.ex.mirror.contains(src, bytes) && bytes <= 32 << 20 {
                    self.upload(src, bytes);
                    self.claim(dst, bytes);
                    self.by_itself();
                    if self.ex.copy(src, dst, bytes).is_ok() {
                        wrote = Some((dst, bytes));
                    }
                    // (The engine's readback helper copies the card's results for the CPU so.)
                    if self.solo {
                        self.acts.range(dst, bytes);
                    }
                } else {
                    *self.effects.entry(0x1_0000 | op).or_insert(0) += 1;
                }
            }
            _ => {}
        }
        if word_probe().is_some() && self.shot.is_some() {
            self.word_check(&|| format!("effect {op:#x} writing {wrote:x?}"));
        }
        if let Some((a, n)) = wrote {
            // (Named when it covers a traced range.)
            if trace_bases().iter().any(|&b| b <= a + n && a < b + (64 << 10)) {
                crate::info!("half: frame builder: trace: frame {}: effect {op:#x} wrote {a:#x}+{n:#x}", self.frame + 1);
            }
        }
    }

    /// The engine's GPU copies recorded before this submission, laid over the memory on the card
    /// (the pieces they fall in first, so that no later upload of this frame covers them).
    fn lay_copies(&mut self, copies: &[(u64, Vec<u8>)]) {
        // (With compute the copies' own dispatches make them.)
        if self.compute_now() {
            return;
        }
        for (dst, bytes) in copies {
            self.upload(*dst, bytes.len() as u64);
            self.flush_uploads();
            if self.ex.upload_many(&[(*dst, &bytes[..])]).is_ok() {
                COPIED.fetch_add(bytes.len() as u64, Relaxed);
            }
        }
    }

    /// `DS_HALF_DRAW_WORDPROBE`: the watched words on the builder's GPU after a command, a change
    /// logged with it and the CPU's words.
    fn word_check(&mut self, what: &dyn Fn() -> String) {
        let Some((a, n)) = word_probe() else { return };
        if self.shot.is_none() {
            return;
        }
        let Ok(g) = self.ex.read_mirror(a, n) else { return };
        let g: Vec<u32> = g.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if g != self.word_vals {
            let c: Option<Vec<u32>> = crate::gpu::cp::guest_readable(a, n).then(|| unsafe { std::slice::from_raw_parts(a as *const u32, (n / 4) as usize) }.to_vec());
            crate::info!("half: frame builder: word probe: frame {} submission {}: {:x?} -> {g:x?} after {} (the CPU's now {c:x?})", self.frame + 1, self.sub_seq, self.word_vals, what());
            self.word_vals = g;
        }
    }

    /// The frame's time on the card by kind and program (a timestamp after every command: nothing
    /// runs beside another, so the sum is more than the frame takes).
    fn gpu_profile(&mut self) {
        let marks = match self.ex.gprof_take() {
            Ok(m) => m,
            Err(e) => {
                crate::warn!("half: frame builder: no profile of frame {}: {e}", self.frame);
                return;
            }
        };
        // (All of them in their order too, for a list's account pass by pass.)
        let text: String = std::iter::once("kind,program,groups,ns,list\n".to_string()).chain(marks.iter().map(|m| format!("{},{:016x},{},{},{}\n", ::native::exec::GK_NAMES[m.0 as usize], m.1, m.2, m.3, m.4))).collect();
        let _ = crate::run_dir().map(|d| std::fs::write(d.join("half-gprof.csv"), text));
        let mut by: HashMap<(u8, u64), (u64, u32)> = HashMap::default();
        let mut kinds: std::collections::BTreeMap<u8, (u64, u32)> = Default::default();
        for &(k, h, _, ns, _) in &marks {
            let e = by.entry((k, h)).or_default();
            *e = (e.0 + ns, e.1 + 1);
            let e = kinds.entry(k).or_default();
            *e = (e.0 + ns, e.1 + 1);
        }
        let ms = |ns: u64| ns as f64 / 1e6;
        let all: Vec<String> = kinds.iter().map(|(k, (ns, n))| format!("{} {:.2} ms in {n}", ::native::exec::GK_NAMES[*k as usize], ms(*ns))).collect();
        crate::info!("half: frame builder: profile: frame {} on the card, {} marks: {}", self.frame, marks.len(), all.join(", "));
        // (List by list, in their order: those of 0.1 ms or more, with the programs most of it goes to.)
        let mut lists: Vec<(u32, u64, HashMap<(u8, u64), (u64, u32)>)> = Vec::new();
        for &(k, h, _, ns, l) in &marks {
            if lists.last().is_none_or(|x| x.0 != l) {
                lists.push((l, 0, HashMap::default()));
            }
            if let Some(x) = lists.last_mut() {
                // (Not the idle before a command buffer.)
                if k as usize != 7 {
                    x.1 += ns;
                    let e = x.2.entry((k, h)).or_default();
                    *e = (e.0 + ns, e.1 + 1);
                }
            }
        }
        for (l, ns, by) in lists.into_iter().filter(|x| x.1 >= 100_000) {
            let mut v: Vec<_> = by.into_iter().collect();
            v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
            let most: Vec<String> = v.iter().take(6).map(|((k, h), (ns, n))| format!("{:.2} in {n} {}{}", ms(*ns), ::native::exec::GK_NAMES[*k as usize].split(' ').next().unwrap_or(""), if *h != 0 { format!(" {h:016x}") } else { String::new() })).collect();
            crate::info!("half: frame builder: profile: list {l}: {:.2} ms: {}", ms(ns), most.join(", "));
        }
        let mut v: Vec<_> = by.into_iter().collect();
        v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
        for ((k, h), (ns, n)) in v.iter().take(40) {
            crate::info!("half: frame builder: profile:   {:.3} ms in {n} of {} {h:016x}", ms(*ns), ::native::exec::GK_NAMES[*k as usize]);
        }
    }

    fn compute_now(&self) -> bool {
        compute_from().is_some_and(|n| self.frame + 1 >= n)
    }

    /// A fill of guest [b, e) (`zero`: with zeros): each colour target whose metadata it reaches
    /// cleared to its clear colour (a fast clear), each colour image whose first byte it reaches
    /// cleared to zero when the fill is of zeros (the engine clears its frame's transient memory
    /// with its fill kernel), as the current renderer's `fast_clears` and `image_fills` make them.
    fn fills(&mut self, b: u64, e: u64, zero: bool) {
        if e <= b {
            return;
        }
        let mut clears: Vec<(TKey, vk::ClearColorValue, &'static str)> = Vec::new();
        for (&m, &(k, words)) in &self.imgs.metas {
            if m >= b && m < e {
                clears.push((k, clear_value(vk::Format::from_raw(k.1), words), "its metadata"));
            }
        }
        if zero {
            for &k in self.imgs.targets.keys() {
                if k.0 >= b && k.0 < e && !crate::gpu::images::is_depth(vk::Format::from_raw(k.1)) && !clears.iter().any(|c| c.0 == k) {
                    clears.push((k, vk::ClearColorValue { uint32: [0; 4] }, "its memory"));
                }
            }
        }
        if !nan_bases().is_empty() && self.frame + 1 == nan_frame() {
            for (k, _, why) in &clears {
                if nan_bases().contains(&k.0) {
                    crate::info!("half: frame builder: nan check: frame {}: a fill of [{b:#x}, {e:#x}) clears {:#x} ({why})", self.frame + 1, k.0);
                }
            }
        }
        if let (Some(zb), true) = (zero_watch(), self.shot.is_some()) {
            for (k, _, why) in &clears {
                if k.0 == zb {
                    crate::info!("half: frame builder: zero watch: frame {}: a fill of [{b:#x}, {e:#x}) clears {zb:#x} {}x{}x{} ({why})", self.frame + 1, k.2, k.3, k.4);
                }
            }
        }
        let clears: Vec<(TKey, vk::ClearColorValue)> = clears.into_iter().map(|(k, v, _)| (k, v)).collect();
        for (k, v) in clears {
            if let Some((img, _, _)) = self.imgs.targets.get(&k) {
                if self.ex.clear_image(img, None, Some(v), 0, vk::REMAINING_ARRAY_LAYERS).is_ok() {
                    self.imgs.fill(k);
                    FILL_CLEARS.fetch_add(1, Relaxed);
                }
            }
        }
        // (Depth targets whose HTILE a fill of zeros reaches: cleared to their clear values, each
        // layer whose metadata it covers.)
        if zero {
            let mut dc: Vec<(TKey, [u32; 2], u32, u32)> = Vec::new();
            for (&m, &(k, clear, per)) in &self.imgs.depth_metas {
                if per == 0 {
                    if m >= b && m < e {
                        dc.push((k, clear, 0, vk::REMAINING_ARRAY_LAYERS));
                    }
                    continue;
                }
                let (mut first, mut count) = (None, 0u32);
                for j in 0..k.4.min(128) {
                    let at = m + j as u64 * per;
                    if at >= b && at + 4 <= e {
                        if first.is_none() {
                            first = Some(j);
                        }
                        count = j + 1 - first.unwrap_or(j);
                    }
                }
                if let Some(f) = first {
                    dc.push((k, clear, f, count));
                }
            }
            for (k, clear, first, count) in dc {
                if let Some((img, _, _)) = self.imgs.targets.get(&k) {
                    if self.ex.clear_image(img, Some((f32::from_bits(clear[0]), clear[1] & 0xFF)), None, first, count).is_ok() {
                        DEPTH_CLEARS.fetch_add(1, Relaxed);
                    }
                }
            }
        }
    }

    /// Texture data that arrived since (`ARRIVALS`): the textures made from that memory marked to
    /// be read again at their next use.
    fn texture_arrivals(&mut self) {
        // (The lamps' kept shadows come from files into an array the GPU draws into: never read into it,
        // those lamps shone without their shadows, the hall and the cellar of 1-1 a fifth too bright,
        // runs 20261219-044455 and -051017.)
        for (base, desc, slices) in std::mem::take(&mut *FILED.lock()) {
            self.imgs.file_came(&mut self.ex, base, desc, slices);
        }
        let arrived = std::mem::take(&mut *ARRIVALS.lock());
        if arrived.is_empty() {
            return;
        }
        for x in self.tex.images.iter_mut().flatten() {
            let (b, n) = x.range;
            let mut any = false;
            for &(a, m) in arrived.iter().filter(|&&(a, m)| a < b + n && b < a + m) {
                x.arrived(a, m);
                any = true;
            }
            if any {
                self.imgs.moved(b);
            }
        }
    }

    /// The views, T#s and textures nothing named for a while given back (the frame's work done):
    /// sooner when a part of the heap is nearly used up.
    fn sweep(&mut self) {
        let tight = self.zero.tight();
        if tight {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Relaxed) < 8 {
                crate::warn!("half: frame builder: a part of the heap has under an eighth of its indices left at frame {}: views unused for 8 frames given back", self.frame);
            }
        }
        // (Every place worked out again from here on, so that what is in use is told of within the 8 frames.)
        if tight != self.memo.short {
            self.memo.short = tight;
            self.memo.all += 1;
            self.tight_from = self.frame;
        }
        let before = self.frame.saturating_sub(if tight && self.frame > self.tight_from + 10 { 8 } else { VIEW_FRAMES });
        self.tex.index.retain(|_, n| n.last >= before);
        self.tex.failed.retain(|_, f| f.1 >= before);
        self.zero.give_back(&mut self.ex, |s| s.last < before);
        // (A texture's views went before it: each names it, and none did for longer.)
        let before = self.frame.saturating_sub(TEX_FRAMES);
        for i in 0..self.tex.images.len() {
            if !self.tex.images[i].as_ref().is_some_and(|m| m.last < before) {
                continue;
            }
            if let Some(m) = self.tex.images[i].take() {
                self.tex.by_id.remove(&m.ident);
                self.tex.spare.push(i);
                self.ex.retire_image(m.img, Vec::new());
                TEX_GONE.fetch_add(1, Relaxed);
            }
        }
    }

    /// `DS_HALF_DRAW_ZEROWATCH`: the watched image's first layer's zero texels after a command of
    /// the shot's frame that wrote it (`what`, its programs), logged when the count changed.
    fn zero_check(&mut self, what: &str) -> i64 {
        let mut delta = 0i64;
        let Some(base) = zero_watch() else { return 0 };
        let keys: Vec<TKey> = self.imgs.by_base.get(&base).cloned().unwrap_or_default();
        for k in keys {
            // (Any colour format: a texel of zero bytes counted; probes read its first 4 bytes.)
            let tb = crate::gpu::images::texel_bytes(vk::Format::from_raw(k.1)) as u64;
            if tb == 0 || crate::gpu::images::is_depth(vk::Format::from_raw(k.1)) {
                continue;
            }
            let Some((img, _, _)) = self.imgs.targets.get(&k) else { continue };
            let len = k.2 as u64 * k.3 as u64 * tb;
            let Ok(raw) = self.ex.read_level(img, 0, 0, 1, len) else { continue };
            let zeros = raw.chunks_exact(tb as usize).filter(|c| c.iter().all(|&b| b == 0)).count() as u64;
            // (Probe texels in the builder's unwritten regions, `DS_HALF_DRAW_PROBES=x,y;x,y`: each
            // change of their value logged with the command.)
            for (i, &(x, y)) in probes().iter().enumerate() {
                let at = ((y as u64 * k.2 as u64 + x as u64) * tb) as usize;
                if at + 4 <= raw.len() {
                    let v = u32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]]);
                    let old = self.probe_vals.get(i).copied().unwrap_or(u32::MAX);
                    if v != old {
                        crate::info!("half: frame builder: zero watch: frame {}: probe ({x}, {y}) {old:#x} -> {v:#x} after {what}", self.frame + 1);
                        if self.probe_vals.len() <= i {
                            self.probe_vals.resize(i + 1, u32::MAX);
                        }
                        self.probe_vals[i] = v;
                    }
                }
            }
            self.zero_last.1 += 1;
            if zeros != self.zero_last.0 {
                crate::info!("half: frame builder: zero watch: frame {}: {base:#x} layer 0 has {zeros} zero texels (was {}) after {what} ({} commands writing it since the last change)", self.frame + 1, self.zero_last.0 as i64, self.zero_last.1);
                if self.zero_last.0 != u64::MAX {
                    delta = zeros as i64 - self.zero_last.0 as i64;
                }
                self.zero_last = (zeros, 0);
            }
        }
        delta
    }

    /// `DS_HALF_DRAW_STALECHECK=1`: at a shot, the frame's last submission walked and the engine still
    /// held, every page of the memory the frame's commands named that the card should hold as the
    /// CPU has it compared with the CPU's. One that differs was written where the write watch does
    /// not see (and not while the check ran: each is asked for again).
    fn stale_check(&mut self) {
        const PAGE: u64 = 4096;
        let t0 = std::time::Instant::now();
        self.flush_uploads();
        if self.ex.flush().and_then(|_| self.ex.wait_idle()).is_err() {
            return;
        }
        let list = self.mem.lock().pages.settled(&mut pages::Game, self.frame_from);
        let (mut same, mut unread, mut since) = (0u64, 0u64, 0u64);
        let mut differ: Vec<(u64, usize, usize)> = Vec::new();
        for (mut a, mut n) in list {
            while n > 0 {
                let m = n.min(16 << 20);
                match self.ex.read_mirror(a, m) {
                    Ok(g) => {
                        // SAFETY: readable memory of the game's, checked just now (`settled`).
                        let cpu = unsafe { std::slice::from_raw_parts(a as *const u8, m as usize) };
                        for (k, (x, y)) in g.chunks_exact(PAGE as usize).zip(cpu.chunks_exact(PAGE as usize)).enumerate() {
                            if x == y {
                                same += 1;
                            } else {
                                let first = x.iter().zip(y).position(|(x, y)| x != y).unwrap_or(0);
                                differ.push((a + k as u64 * PAGE, first, x.chunks_exact(4).zip(y.chunks_exact(4)).filter(|(x, y)| x != y).count()));
                            }
                        }
                    }
                    Err(_) => unread += m / PAGE,
                }
                a += m;
                n -= m;
            }
        }
        let mut bad: Vec<String> = Vec::new();
        let mut stale = 0u64;
        for (a, first, dwords) in differ {
            if !self.mem.lock().pages.still(&mut pages::Game, a) {
                since += 1;
                continue;
            }
            stale += 1;
            if bad.len() < 60 {
                bad.push(format!("{a:#x}+{first:#x} ({dwords} dwords)"));
            }
        }
        crate::info!("half: frame builder: stale check: frame {}: {same} pages as the CPU has them, {stale} not, {since} the CPU wrote while it ran, {unread} not read back ({:.0} ms): {bad:?}", self.frame + 1, t0.elapsed().as_secs_f64() * 1e3);
    }

    /// `DS_HALF_DRAW_OWNCHECK=1`: at a shot, each buffer the frame's programs wrote compared with the
    /// current renderer's words of it (what it holds released first; its GPU up to a few frames
    /// behind), by program in the order they first ran: where the GPU's own state parts ways.
    fn own_check(&mut self) {
        let list = std::mem::take(&mut self.own_list);
        self.own_seen.clear();
        let t0 = std::time::Instant::now();
        if self.ex.flush().and_then(|_| self.ex.wait_idle()).is_err() {
            return;
        }
        /// A program's written ranges: how many, their dwords, the equal ones, and the worst range.
        #[derive(Default)]
        struct By {
            ranges: u32,
            dwords: u64,
            equal: u64,
            worst: (u64, String),
        }
        let mut order: Vec<u64> = Vec::new();
        let mut by: HashMap<u64, By> = HashMap::default();
        // (Finite values as floats: the least, the most, their mean; those not finite.)
        let floats = |v: &[u8]| {
            let (mut lo, mut hi, mut sum, mut n, mut bad) = (f32::MAX, f32::MIN, 0f64, 0u64, 0u64);
            for c in v.chunks_exact(4) {
                let x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if x.is_finite() {
                    lo = lo.min(x);
                    hi = hi.max(x);
                    sum += x as f64;
                    n += 1;
                } else {
                    bad += 1;
                }
            }
            format!("{:.4e}..{:.4e} mean {:.4e}, {bad} not finite", if n > 0 { lo } else { 0.0 }, if n > 0 { hi } else { 0.0 }, sum / n.max(1) as f64)
        };
        let (mut bytes, mut unread) = (0u64, 0u32);
        for (h, r, base, size) in list {
            let a = (base + 3) & !3;
            let n = size.min(32 << 20) & !3;
            if n == 0 || !self.ex.mirror.contains(a, n) || !crate::gpu::cp::guest_readable(a, n) {
                unread += 1;
                continue;
            }
            super::hold::release_sync(a, n);
            let Ok(g) = self.ex.read_mirror(a, n) else {
                unread += 1;
                continue;
            };
            bytes += n;
            // SAFETY: readable memory of the game's (checked above).
            let cpu = unsafe { std::slice::from_raw_parts(a as *const u8, n as usize) };
            let equal = g.chunks_exact(4).zip(cpu.chunks_exact(4)).filter(|(x, y)| x == y).count() as u64;
            let e = by.entry(h).or_insert_with(|| {
                order.push(h);
                By::default()
            });
            e.ranges += 1;
            e.dwords += n / 4;
            e.equal += equal;
            let off = n / 4 - equal;
            if off > e.worst.0 {
                let at = g.chunks_exact(4).zip(cpu.chunks_exact(4)).position(|(x, y)| x != y).unwrap_or(0);
                let some = |v: &[u8]| v[4 * at..].chunks_exact(4).take(8).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<u32>>();
                e.worst = (off, format!("resource {r} {base:#x}+{size:#x}: {off} of {} dwords differ, the first at +{:#x} (the builder's {:x?}, the current renderer's {:x?}); as floats the builder's {}, the current renderer's {}", n / 4, 4 * at, some(&g), some(cpu), floats(&g), floats(cpu)));
            }
        }
        crate::info!("half: frame builder: own check: frame {}: {} programs' written buffers, {} MiB, {unread} ranges not read ({:.0} ms)", self.frame + 1, order.len(), bytes >> 20, t0.elapsed().as_secs_f64() * 1e3);
        for h in order {
            let e = &by[&h];
            if e.equal < e.dwords {
                crate::info!("half: frame builder: own check: {h:016x}: {} ranges, {:.2}% of {} dwords equal; the worst: {}", e.ranges, e.equal as f64 / e.dwords as f64 * 100.0, e.dwords, e.worst.1);
            }
        }
    }

    /// `DS_HALF_DRAW_CMPMEM=<address>:<bytes>[;...]` (hex): after every frame the card's words of
    /// each span beside guest memory's (the CPU's, and the current renderer's results, a frame or
    /// two behind), a line whenever how many differ changes.
    fn compare_memory(&mut self) {
        let list = K_CMPMEM.get();
        let runs: Vec<(u64, u64)> = list.iter().map(|&(a, n)| (a & !3, n & !3)).filter(|&(a, n)| n > 0 && self.ex.mirror.contains(a, n) && crate::gpu::cp::guest_readable(a, n)).collect();
        let Ok(card) = self.ex.read_mirror_many(&runs) else { return };
        for (&(a, n), g) in runs.iter().zip(&card) {
            // SAFETY: readable memory of the game's (checked above).
            let word = |k: usize| unsafe { std::ptr::read_volatile((a + 4 * k as u64) as *const u32) };
            let mut off = 0u32;
            let (mut first, mut last) = (0usize, 0usize);
            for (k, c) in g.chunks_exact(4).enumerate() {
                if u32::from_le_bytes([c[0], c[1], c[2], c[3]]) != word(k) {
                    if off == 0 {
                        first = k;
                    }
                    last = k;
                    off += 1;
                }
            }
            let before = self.cmp_last.insert(a, off).unwrap_or(0);
            if off != before {
                let some = |k: usize| g[4 * k..].chunks_exact(4).take(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<u32>>();
                let theirs: Vec<u32> = (first..(first + 4).min(n as usize / 4)).map(word).collect();
                crate::info!("half: frame builder: compared: frame {}: {a:#x}+{n:#x}: {off} of {} words differ (before {before}), from +{:#x} to +{:#x}: the card's {:x?}, guest memory's {theirs:x?}", self.frame, n / 4, 4 * first, 4 * last, some(first));
            }
        }
    }

    /// `DS_HALF_DRAW_WATCHMEM=<address>:<bytes>[;...]` (64 bytes of each at most): after every frame
    /// those words as floats, the builder's and the current renderer's, in the log. Whether one of
    /// the builder's moved by more than `DS_HALF_DRAW_WATCHJUMP` percent since the frame before.
    fn watch_memory(&mut self) -> bool {
        let mut now = Vec::new();
        let mut jump = false;
        for (k, &(a, n)) in K_WATCHMEM.get().iter().enumerate() {
            let (a, n) = (a & !3, n.clamp(4, 64) & !3);
            let floats = |v: &[u8]| v.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<f32>>();
            let Ok(g) = self.ex.read_mirror(a, n) else { continue };
            let g = floats(&g);
            // SAFETY: readable memory of the game's (checked first).
            let c = if crate::gpu::cp::guest_readable(a, n) && !::native::exec::held_any(a, n) { floats(unsafe { std::slice::from_raw_parts(a as *const u8, n as usize) }) } else { Vec::new() };
            crate::info!("half: frame builder: watch: frame {}: {a:#x}: {g:?} | {c:?}", self.frame);
            if let (Some(most), Some(was)) = (*K_WATCHJUMP.get(), self.watch_vals.get(k).filter(|w| w.len() == g.len())) {
                jump |= was.iter().zip(&g).any(|(x, y)| (x - y).abs() > most / 100.0 * x.abs().max(1e-4));
            }
            now.push(g);
        }
        self.watch_vals = now;
        if jump {
            crate::info!("half: frame builder: watch: frame {}: a jump", self.frame);
        }
        jump
    }

    /// `DS_HALF_DRAW_DUMPMEM=<address>:<bytes>[;...]`: at a shot, those spans of the game's memory as
    /// the builder's card and as guest memory hold them (what the current renderer holds released
    /// first), `half-frames/shot-<name>-mem-<address>-builder.bin` and `-today.bin`.
    fn dump_memory(&mut self) {
        let (Some(dir), Some(shot)) = (crate::run_dir().map(|d| d.join("half-frames")), self.shot.clone()) else { return };
        let _ = std::fs::create_dir_all(&dir);
        if self.ex.flush().and_then(|_| self.ex.wait_idle()).is_err() {
            return;
        }
        for &(a, n) in K_DUMPMEM.get() {
            let (a, n) = (a & !3, n.min(64 << 20) & !3);
            if n == 0 || !self.ex.mirror.contains(a, n) || !crate::gpu::cp::guest_readable(a, n) {
                crate::warn!("half: frame builder: memory {a:#x}+{n:#x} not dumped: not mapped");
                continue;
            }
            super::hold::release_sync(a, n);
            match self.ex.read_mirror(a, n) {
                Ok(g) => {
                    // SAFETY: readable memory of the game's (checked above).
                    let cpu = unsafe { std::slice::from_raw_parts(a as *const u8, n as usize) };
                    let _ = std::fs::write(dir.join(format!("shot-{shot}-mem-{a:x}-builder.bin")), &g);
                    let _ = std::fs::write(dir.join(format!("shot-{shot}-mem-{a:x}-today.bin")), cpu);
                    crate::info!("half: frame builder: memory {a:#x}+{n:#x} dumped at the shot {shot}");
                }
                Err(e) => crate::warn!("half: frame builder: memory {a:#x}+{n:#x} not dumped: {e}"),
            }
        }
    }

    /// `DS_HALF_DRAW_NANWATCH` on now: an address not yet found non-finite, in a frame of the
    /// scene's size (500 draws so far, or 1,000 in the frame before; the title's and the loading
    /// screen's frames, read back after every write, came too slowly for the test script, run
    /// 20261218-055012).
    fn watching(&self) -> bool {
        (COUNTS[1].load(Relaxed) + self.n[1] - self.draws_at_start >= 500 || self.prev_draws >= 1000) && nan_watch().iter().any(|b| !self.watched.contains(b))
    }

    /// `DS_HALF_DRAW_NANWATCH`: after the command just recorded, the watched addresses it wrote
    /// checked; at the first non-finite value of one, the command and every image its records name
    /// logged with their non-finite counts.
    fn watch_check(&mut self, what: &str) {
        let due = std::mem::take(&mut self.watch_due);
        let trace = std::mem::take(&mut self.watch_trace);
        for (h, base) in due {
            if self.watched.contains(&base) || self.nan_count(base) == 0 {
                continue;
            }
            self.watched.insert(base);
            crate::info!("half: frame builder: nan watch: frame {}: {base:#x} first not finite after {what} {h:016x}; the images its records name:", self.frame + 1);
            let mut seen = HashSet::default();
            for (b, st, l) in &trace {
                crate::info!("half: frame builder: nan watch:   {}{l}", if *st { "(written) " } else { "" });
                if seen.insert(*b) {
                    self.nan_check(h, *b, "the find, image named by");
                }
            }
        }
    }

    /// The most non-finite channels (of the first three) in a float image at the address, 0 for
    /// none or no float image there.
    fn nan_count(&mut self, base: u64) -> u64 {
        let keys: Vec<TKey> = self.imgs.by_base.get(&base).cloned().unwrap_or_default();
        let mut most = 0;
        for k in keys {
            if let Some((bad, _)) = self.nan_scan(k) {
                most = most.max(bad);
            }
        }
        most
    }

    /// A float image's (RGBA16F, R16F, R32F; a 3D image's whole volume) non-finite channels and
    /// finite ones not zero, of the first three, read back.
    fn nan_scan(&mut self, k: TKey) -> Option<(u64, u64)> {
        let f = vk::Format::from_raw(k.1);
        let (bpp, halves) = match f {
            vk::Format::R16G16B16A16_SFLOAT => (8u64, true),
            vk::Format::R16_SFLOAT => (2, true),
            vk::Format::R32_SFLOAT => (4, false),
            _ => return None,
        };
        let (img, _, _) = self.imgs.targets.get(&k)?;
        let depth = if img.desc.ty3d { img.desc.layers.max(1) as u64 } else { 1 };
        let len = k.2 as u64 * k.3 as u64 * bpp * depth;
        let raw = self.ex.read_level(img, 0, 0, 1, len).ok()?;
        let (mut bad, mut nz) = (0u64, 0u64);
        let mut see = |v: f32| {
            if !v.is_finite() {
                bad += 1;
            } else if v != 0.0 {
                nz += 1;
            }
        };
        if halves {
            let ch = (bpp / 2) as usize;
            for c in raw.chunks_exact(bpp as usize) {
                for j in 0..ch.min(3) {
                    see(super::exec::f16_to_f32(u16::from_le_bytes([c[2 * j], c[2 * j + 1]])));
                }
            }
        } else {
            for c in raw.chunks_exact(4) {
                see(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
        Some((bad, nz))
    }

    /// `DS_HALF_DRAW_NANCHECK`: the image's non-finite count after the dispatch just recorded.
    fn nan_check(&mut self, h: u64, base: u64, what: &str) {
        // (Each float image at the address: RGBA16F, R16F, R32F.)
        let keys: Vec<TKey> = self.imgs.by_base.get(&base).cloned().unwrap_or_default();
        for k in keys {
            if let Some((bad, nz)) = self.nan_scan(k) {
                crate::info!("half: frame builder: nan check: frame {} after {what} {h:016x}: {base:#x} {:?} {}x{}x{}: {bad} not finite, {nz} finite and not zero", self.frame + 1, vk::Format::from_raw(k.1), k.2, k.3, k.4);
            }
        }
    }

    /// `DS_HALF_DRAW_SYNC=1`: the command just recorded run and waited for.
    fn check(&mut self, what: impl FnOnce() -> String) {
        self.nth += 1;
        if !self.sync || self.lost {
            return;
        }
        let r = self.ex.flush().and_then(|_| self.ex.wait_idle());
        if let Err(e) = r {
            self.lost = true;
            crate::error!("half: frame builder: the device lost at command {} of frame {} ({e}): {}", self.nth, self.frame + 1, what());
        }
    }

    /// The pipelines the last frame lacked, made on worker threads (`build_compute`, `build_gfx`).
    fn build_later(&mut self) {
        let t0 = std::time::Instant::now();
        let (ng, nc) = (self.todo_g.len(), self.todo_c.len());
        if ng + nc == 0 {
            return;
        }
        let f = self.ex.pipe_factory();
        let todo_c = std::mem::take(&mut self.todo_c);
        let todo_g = std::mem::take(&mut self.todo_g);
        let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(4).clamp(2, 12);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let (built_c, built_g) = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..workers)
                .map(|_| {
                    sc.spawn(|| {
                        let (mut bc, mut bg) = (Vec::new(), Vec::new());
                        loop {
                            let i = next.fetch_add(1, Relaxed);
                            if i < todo_c.len() {
                                let (key, p, spec) = &todo_c[i];
                                bc.push((*key, ::native::exec::build_compute(&f, p.hash, &p.insts, &p.plan, spec), p.hash));
                            } else if i < todo_c.len() + todo_g.len() {
                                let (key, vs, ps, vspec, pspec, desc) = &todo_g[i - todo_c.len()];
                                let r = ::native::exec::build_gfx(&f, vs.hash, ps.map_or(0, |p| p.hash), (&vs.insts, &vs.plan, vspec), ps.zip(pspec.as_ref()).map(|(p, s)| (&p.insts[..], &p.plan, s)), desc);
                                bg.push((*key, r, vs.hash, ps.map_or(0, |p| p.hash)));
                            } else {
                                break;
                            }
                        }
                        (bc, bg)
                    })
                })
                .collect();
            let (mut c, mut g) = (Vec::new(), Vec::new());
            for h in hs {
                if let Ok((bc, bg)) = h.join() {
                    c.extend(bc);
                    g.extend(bg);
                }
            }
            (c, g)
        });
        for (key, r, hash) in built_c {
            let made = match r.and_then(|b| self.ex.pipe_from(b)) {
                Ok(x) => Some(x),
                Err(e) => {
                    static N: AtomicU64 = AtomicU64::new(0);
                    if N.fetch_add(1, Relaxed) < 8 {
                        crate::warn!("half: frame builder: no pipeline for cs {hash:016x}: {e}");
                    }
                    None
                }
            };
            self.cpipes.insert(key, made.map(Box::new));
        }
        for (key, r, vh, ph) in built_g {
            let made = match r.and_then(|b| self.ex.gfx_from(b)) {
                Ok(x) => Some(x),
                Err(e) => {
                    static N: AtomicU64 = AtomicU64::new(0);
                    if N.fetch_add(1, Relaxed) < 8 {
                        crate::warn!("half: frame builder: no pipeline for vs {vh:016x} ps {ph:016x}: {e}");
                    }
                    None
                }
            };
            self.pipes.insert(key, made.map(Box::new));
        }
        crate::info!("half: frame builder: {ng} graphics and {nc} compute pipelines built after the frame on {workers} threads in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    }

    /// (The one-thread form, kept for comparison.)
    #[allow(dead_code)]
    fn build_later_one(&mut self) {
        let t0 = std::time::Instant::now();
        let (ng, nc) = (self.todo_g.len(), self.todo_c.len());
        for (key, p, spec) in std::mem::take(&mut self.todo_c) {
            let made = match self.ex.pipe(p.hash, &p.insts, &p.plan, &spec) {
                Ok(x) => Some(x),
                Err(e) => {
                    static N: AtomicU64 = AtomicU64::new(0);
                    if N.fetch_add(1, Relaxed) < 8 {
                        crate::warn!("half: frame builder: no pipeline for cs {:016x}: {e}", p.hash);
                    }
                    None
                }
            };
            self.cpipes.insert(key, made.map(Box::new));
        }
        for (key, vs, ps, vspec, pspec, desc) in std::mem::take(&mut self.todo_g) {
            let made = self.ex.gfx_pipe(vs.hash, ps.map_or(0, |p| p.hash), (&vs.insts, &vs.plan, &vspec), ps.zip(pspec.as_ref()).map(|(p, s)| (&p.insts[..], &p.plan, s)), &desc);
            let made = match made {
                Ok(p) => Some(p),
                Err(e) => {
                    static N: AtomicU64 = AtomicU64::new(0);
                    if N.fetch_add(1, Relaxed) < 8 {
                        crate::warn!("half: frame builder: no pipeline for vs {:016x} ps {:016x}: {e}", vs.hash, ps.map_or(0, |p| p.hash));
                    }
                    None
                }
            };
            self.pipes.insert(key, made.map(Box::new));
        }
        if ng + nc > 0 {
            crate::info!("half: frame builder: {ng} graphics and {nc} compute pipelines built after the frame in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
    }

    fn dispatch(&mut self, s: &Stage, groups: Groups, how: (bool, [u32; 3], u32), room: &mut Room) {
        if self.quick {
            return self.dispatch_quick(s, groups, how, room);
        }
        let (p, user) = (s.p, room.user(s));
        self.now_prog = (0, p.hash);
        let mut job_at = 0u64;
        if job_probe() == Some(p.hash) && self.shot.is_some() && user.len() >= 2 {
            let t = user[0] as u64 | (user[1] as u64) << 32;
            let j = if crate::gpu::cp::guest_readable(t + 24, 8) { unsafe { std::ptr::read_volatile((t + 24) as *const u64) } } else { 0 };
            job_at = j;
            let v = job_words(j);
            crate::info!("half: frame builder: job probe: frame {} submission {}: dispatch {:016x} groups {groups:?}, table {t:#x}, job {j:#x}: {v:x?}", self.frame + 1, self.sub_seq, p.hash);
            if let Some(v) = v {
                self.jobs.push((j, v, self.sub_seq));
            }
        }
        if self.lost {
            return;
        }
        // (Its record first: the classes of the images it binds choose the pipeline's variant.)
        self.watch_due.clear();
        self.watch_trace.clear();
        self.zero_hit = false;
        let Some((rec, sig)) = self.record(s, room, 0) else {
            LEFT[3].fetch_add(1, Relaxed);
            self.n[3] += 1;
            return;
        };
        self.dispatch_recorded(p, s.w, s.code, &user, rec.words(room), sig, groups, how, job_at);
        self.give(rec, 0);
    }

    /// `DS_HALF_MOVES=check`: the engine's own program just recorded, waited for, and what it left on the card
    /// compared with what it is taken to do (the first 4,000 such dispatches, then one in 64).
    fn moved_check(&mut self, m: &super::scan::Move) {
        static N: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
        let k = N[0].fetch_add(1, Relaxed);
        if k >= 4000 && k % 64 != 0 {
            return;
        }
        let read = |b: &mut Builder, a: u64, n: u64| b.ex.read_mirror(a, n).ok();
        let Some(to) = read(self, m.to, m.n) else { return };
        let ok = if m.from == 0 { to.chunks_exact(4).all(|c| c == m.value.to_le_bytes()) } else { read(self, m.from, m.n).is_some_and(|f| f == to) };
        let bad = if ok { N[1].load(Relaxed) } else { N[1].fetch_add(1, Relaxed) + 1 };
        if !ok && bad < 40 {
            let first = if m.from == 0 { to.chunks_exact(4).position(|c| c != m.value.to_le_bytes()) } else { read(self, m.from, m.n).and_then(|f| f.chunks_exact(4).zip(to.chunks_exact(4)).position(|(x, y)| x != y)) };
            crate::warn!("half: moves check: frame {}: {:#x} bytes at {:#x} from {:#x} (value {:#x}) are not so on the card, from word {first:?} on", self.frame + 1, m.n, m.to, m.from, m.value);
        }
        if k % 1000 == 999 || k % 64000 == 0 {
            crate::info!("half: moves check: {} of the engine's copies and fills met, {bad} of those compared not what they are taken for", k + 1);
        }
    }

    /// One of the engine's copies or fills, made by the card's own: left for the next barrier where the steps tell
    /// what it meets, and in guest memory too where its pages go back: there by the CPU, which has what was copied,
    /// unless that is a result of the card's itself.
    fn moves(&mut self, m: &super::scan::Move) {
        if self.lost {
            return;
        }
        if self.aside && m.n == 0xc70 {
            self.put_off.push(*m);
            return;
        }
        let later = if self.stepping { self.ex.move_later(m.from, m.to, m.n, m.value) } else { Ok(false) };
        let done = match later {
            Ok(false) => {
                self.ex.order();
                let r = if m.from == 0 {
                    self.ex.fill(m.to, m.n, m.value)
                } else {
                    const MOST: u64 = 16 << 20;
                    (0..m.n.div_ceil(MOST)).try_for_each(|k| self.ex.copy(m.from + k * MOST, m.to + k * MOST, MOST.min(m.n - k * MOST)))
                };
                // (Commands of its step go on behind it: whatever comes after them waits.)
                if self.stepping {
                    self.steps.clear();
                    self.steps.add_unknown();
                }
                r
            }
            r => r.map(|_| ()),
        };
        match done {
            Ok(()) => self.n[5] += 1,
            Err(e) => self.not_recorded("copy", 3, &e),
        }
        if self.solo {
            let acts = &mut self.acts;
            pages::parts_back(&(m.from, m.to, m.n, m.value), &mut |part, card| if card { acts.range(part.1, part.2) } else { acts.moved(part) });
        }
        if m.from == 0 {
            self.fills(m.to, m.to + m.n, m.value == 0);
        }
    }

    /// `dispatch` where nothing but the picture is asked for (`quick`): its record, the pipeline the last one
    /// like it had, and into the executor.
    fn dispatch_quick(&mut self, s: &Stage, groups: Groups, how: (bool, [u32; 3], u32), room: &mut Room) {
        let p = s.p;
        self.now_prog = (0, p.hash);
        if self.lost {
            return;
        }
        let Some((rec, sig)) = self.record(s, room, 0) else {
            LEFT[3].fetch_add(1, Relaxed);
            self.n[3] += 1;
            return;
        };
        let near: Near = (p.hash, sig, how);
        let at = ((p.hash ^ sig.rotate_left(17)).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as usize;
        match self.near[at].filter(|_| !self.aside) {
            Some((k, pipe)) if k == near => {
                let done = {
                    let _p = Prof::new(5);
                    // SAFETY: a pipeline of `cpipes`, where it stays while the builder lives.
                    self.ex.dispatch(unsafe { &*pipe }, rec.words(room), groups)
                };
                match done {
                    Ok(()) => {
                        self.n[5] += 1;
                        self.acts.wrote |= p.writes;
                        self.ex.checkpoint(p.hash, false);
                    }
                    Err(e) => self.not_recorded("dispatch", 3, &e),
                }
            }
            _ => {
                let user = room.user(s);
                self.dispatch_recorded(p, s.w, s.code, &user, rec.words(room), sig, groups, how, 0);
                // (The fill kernel's clear images too, there.)
                let key = self.pipe_key(p, rec.words(room), sig, how);
                if let Some(Some(pipe)) = self.cpipes.get(&key).filter(|_| p.hash != FILL_KERNEL && !self.aside) {
                    self.near[at] = Some((near, &**pipe));
                }
            }
        }
        self.give(rec, 0);
    }

    /// What a dispatch's pipeline is kept by: its program, waves, group and registers, and the classes of the
    /// images its record binds.
    fn pipe_key(&mut self, p: &'static Prog, rec: &[u32], sig: u64, (wave64, local, rsrc2): (bool, [u32; 3], u32)) -> (u64, u64, u32, u64) {
        // (Beside the first queue's work without written marks: pipelines of their own.)
        (p.hash, wave64 as u64 | (local[0] as u64) << 1 | (local[1] as u64) << 17 | (local[2] as u64) << 33 | (self.aside as u64) << 63, rsrc2, self.classes_made(p, rec, sig))
    }

    /// A draw (`n` 2) or dispatch (3) the executor refused, said the first times.
    fn not_recorded(&mut self, what: &str, n: usize, e: &str) {
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Relaxed) < 8 {
            crate::warn!("half: frame builder: a {what} not recorded: {e}");
        }
        self.n[n] += 1;
    }

    /// `dispatch` once its record is written.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_recorded(&mut self, p: &'static Prog, w: &'static Writer<'static>, code: u64, user: &[u32], rec: &[u32], sig: u64, groups: Groups, (wave64, local, rsrc2): (bool, [u32; 3], u32), job_at: u64) {
        let key = self.pipe_key(p, rec, sig, (wave64, local, rsrc2));
        // (A pipeline it lacks built now, the engine waiting: a frame without one of its passes
        // leaves wrong values in what the GPU carries to the next frames. `DS_HALF_DRAW_LATER=1`
        // builds it after the frame instead.)
        if !later() && !self.cpipes.contains_key(&key) {
            let classes = self.classes(p, rec);
            let spec = self.marks(super::exec::cs_spec(p, wave64, local, rsrc2, &classes, false, self.ex.gpu.partitioned));
            let t = std::time::Instant::now();
            let made = match self.ex.pipe(p.hash, &p.insts, &p.plan, &spec) {
                Ok(x) => Some(x),
                Err(e) => {
                    static N: AtomicU64 = AtomicU64::new(0);
                    if N.fetch_add(1, Relaxed) < 8 {
                        crate::warn!("half: frame builder: no pipeline for cs {:016x}: {e}", p.hash);
                    }
                    None
                }
            };
            self.built.0 += 1;
            self.built.1 += t.elapsed().as_secs_f64() * 1e3;
            slow_made(t, || format!("cs {:016x}, group {local:?}, rsrc2 {rsrc2:#x}, wave64 {wave64}, classes {classes:?}", p.hash));
            self.cpipes.insert(key, made.map(Box::new));
        }
        // (`DS_HALF_DRAW_WAITAT=<program>[;...]`, a diagnosis: everything before these dispatches done
        // before they begin; 1 for every dispatch.)
        if !K_WAITAT.get().is_empty() && (K_WAITAT.get().contains(&p.hash) || K_WAITAT.get().contains(&1)) {
            self.ex.order();
        }
        let traced = self.traced.contains(&p.hash);
        // (The engine's fill kernel: each thread stores s4-s7 through the V# in s0-s3 at its index,
        // the frame's transient memory cleared with it: the images and fast clears it makes.)
        if p.hash == FILL_KERNEL && user.len() >= 8 {
            if let Groups::Direct(g) = groups {
                let v = crate::gpu::desc::Vsharp::decode(&user[0..4]);
                let stride = (v.stride as u64).max(4);
                let n = (g[0] as u64 * 64 * stride).min(v.num_records as u64 * stride.max(1));
                // (With the card's profile: what each fills, and the images and metadata there.)
                if self.gprof {
                    let (b, e) = (v.base, v.base + n);
                    let name = |a: u64| crate::half::textures::named(a).unwrap_or_default();
                    let t: Vec<String> = self.imgs.targets.keys().filter(|k| k.0 >= b && k.0 < e).map(|k| format!("{:#x} {:?} {}x{}x{} '{}'", k.0, vk::Format::from_raw(k.1), k.2, k.3, k.4, name(k.0))).collect();
                    let m: Vec<String> = self.imgs.metas.iter().filter(|x| *x.0 >= b && *x.0 < e).map(|(m, (k, _))| format!("{m:#x} of {:#x} '{}'", k.0, name(k.0))).chain(self.imgs.depth_metas.iter().filter(|x| *x.0 >= b && *x.0 < e).map(|(m, (k, ..))| format!("{m:#x} of depth {:#x} '{}'", k.0, name(k.0)))).collect();
                    crate::info!("half: frame builder: profile: list {} fills {b:#x}+{n:#x} with {:x?} (stride {stride}, {g:?} groups); targets there: {}; metadata: {}; its allocator {:#x}", self.cur_sub, &user[4..8], t.join(", "), m.join(", "), crate::engine::owner(b));
                }
                self.fills(v.base, v.base + n, user[4..8].iter().all(|&x| x == 0));
            }
        }
        if !self.cpipes.contains_key(&key) {
            if !self.todo_c.iter().any(|t| t.0 == key) {
                let classes = self.classes(p, rec);
                let spec = self.marks(super::exec::cs_spec(p, wave64, local, rsrc2, &classes, false, self.ex.gpu.partitioned));
                self.todo_c.push((key, p, spec));
            }
            LATER.fetch_add(1, Relaxed);
            if traced {
                self.traced_runs.entry(p.hash).or_default()[1] += 1;
            }
            return;
        }
        if traced {
            let e = self.traced_runs.entry(p.hash).or_default();
            if e[0] + e[1] + e[2] == 0 {
                crate::info!("half: frame builder: trace: frame {} program {:016x}'s first dispatch: {groups:?}{}", self.frame + 1, p.hash, match groups {
                    Groups::Indirect(a) if crate::gpu::cp::guest_readable(a, 12) => format!(" (the CPU's view of its arguments: {:?})", unsafe { std::slice::from_raw_parts(a as *const u32, 3) }),
                    _ => String::new(),
                });
            }
            if matches!(self.cpipes.get(&key), Some(Some(_))) {
                e[0] += 1;
            } else {
                e[2] += 1;
            }
        }
        if precheck_progs().contains(&p.hash) && self.frame + 1 == nan_frame() {
            for &b in nan_bases() {
                self.nan_check(p.hash, b, "before cs");
            }
        }
        let Some(Some(pipe)) = self.cpipes.get(&key) else {
            LEFT[2].fetch_add(1, Relaxed);
            self.n[3] += 1;
            return;
        };
        let pipe: *const Pipe = &**pipe;
        // SAFETY: the pipeline stays in `cpipes` while the dispatch is recorded.
        let dispatched = {
            let _p = Prof::new(5);
            self.ex.dispatch(unsafe { &*pipe }, rec, groups)
        };
        match dispatched {
            Ok(()) => {
                self.n[5] += 1;
                self.acts.wrote |= p.writes;
                // (Its name in the card's profile, and its checkpoint where they are on.)
                self.ex.checkpoint(p.hash, false);
                // (`DS_HALF_DRAW_JOBPROBE`: the job block on the card as the dispatch read it, beside
                // the CPU's, and its piece's state.)
                if job_at != 0 {
                    let g: Option<Vec<u32>> = self.ex.read_mirror(job_at, 24).ok().map(|g| g.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
                    let c = job_words(job_at);
                    if g.as_deref() != c.as_ref().map(|c| &c[..]) {
                        crate::info!("half: frame builder: job probe:   on the card {g:x?}, the CPU's {c:x?}: {}, held {}", self.mem.lock().pages.said(job_at), ::native::exec::held_any(job_at, 24));
                    }
                }
                if word_probe().is_some() && self.shot.is_some() {
                    let wr: Vec<(u64, u64)> = w.buffer_ranges(user, code, &mut Guest).into_iter().filter(|(r, _, _)| p.plan.resources.get(*r).is_some_and(|x| x.written)).map(|(_, b, n)| (b, n)).collect();
                    let hash = p.hash;
                    self.word_check(&|| format!("dispatch cs {hash:016x} groups {groups:?}, writing {wr:x?}"));
                }
                self.check(|| format!("cs {:016x} groups {groups:?}", p.hash));
                for (h, b) in std::mem::take(&mut self.nan_due) {
                    self.nan_check(h, b, &format!("cs {groups:?}"));
                }
                if !self.watch_due.is_empty() {
                    self.watch_check(&format!("cs {groups:?}"));
                }
                if zero_watch().is_some() && self.shot.is_some() && self.zero_hit {
                    self.zero_check(&format!("cs {:016x} {groups:?}", p.hash));
                }
            }
            Err(e) => self.not_recorded("dispatch", 3, &e),
        }
    }

    /// `draw` where nothing but the picture is asked for (`quick`).
    fn draw_quick(&mut self, v: &Stage, f: Option<&Stage>, plan: &super::draws::Plan, room: &mut Room) {
        self.now_prog = (v.p.hash, f.map_or(0, |p| p.p.hash));
        // (What it shares with the draw before where their state is one.)
        let mut same = self.same.take();
        let images = |b: &Builder| (b.frame, b.imgs.epoch, b.imgs.moves);
        let one = same.as_ref().is_some_and(|s| s.st == plan.st.keys().0);
        if !one || same.as_ref().is_none_or(|s| s.at != images(self)) {
            let targets = self.draw_targets(plan);
            // (As they are once its targets are found: what its records change is the next draw's to see.)
            let at = images(self);
            match &mut same {
                Some(s) => {
                    if !one {
                        (s.st, s.pipe) = (plan.st.keys().0, None);
                    }
                    (s.targets, s.at) = (targets, at);
                }
                None => same = Some(Box::new(Same { st: plan.st.keys().0, targets, at, pipe: None })),
            }
        }
        if let Some(s) = same.as_mut().filter(|_| !self.lost) {
            self.draw_with(s, v, f, plan, room);
        }
        self.same = same;
    }

    /// A draw of `same`'s state and targets: its records, its pipeline, and into the executor.
    fn draw_with(&mut self, same: &mut Same, v: &Stage, f: Option<&Stage>, plan: &super::draws::Plan, room: &mut Room) {
        let (vs, ph) = (v.p, f.map_or(0, |p| p.p.hash));
        let vrec = self.record(v, room, 0);
        let prec = match (&vrec, f) {
            (Some(_), Some(p)) => self.record(p, room, 1).map(Some),
            _ => Some(None),
        };
        let (Some((vrec, vsig)), Some(prec)) = (vrec, prec) else {
            LEFT[3].fetch_add(1, Relaxed);
            self.n[2] += 1;
            return;
        };
        let (prec, psig) = prec.map_or((None, 0), |(r, c)| (Some(r), c));
        let (vwords, pwords) = (vrec.words(room), prec.as_ref().map(|r| r.words(room)));
        let from = (vs.hash, ph, vsig, psig, plan.base_instance);
        let pipe = match same.pipe.filter(|p| p.0 == from) {
            Some(p) => p.1,
            None => {
                let key = (from, plan.st.keys().1);
                let p = match self.drawn.get(&key) {
                    Some(&p) => p,
                    None => {
                        let Some(p) = self.draw_pipe((vs, vwords, vsig), f.zip(pwords).map(|(p, r)| (p.p, r, psig)), plan) else { return };
                        self.drawn.insert(key, p);
                        p
                    }
                };
                same.pipe = Some((from, p));
                p
            }
        };
        let drawn = {
            let _p = Prof::new(4);
            // SAFETY: a pipeline of `pipes`, where it stays while the builder lives.
            self.ex.draw(unsafe { &*pipe }, vwords, pwords, &same.targets, &plan.dynamic, plan.args)
        };
        self.give(vrec, 0);
        if let Some(r) = prec {
            self.give(r, 1);
        }
        match drawn {
            Ok(()) => {
                self.n[1] += 1;
                self.acts.wrote |= vs.writes || f.is_some_and(|p| p.p.writes);
                self.ex.checkpoint(if ph != 0 { ph } else { vs.hash }, true);
            }
            Err(e) => self.not_recorded("draw", 2, &e),
        }
    }

    /// A draw's pipeline, by its programs, the classes of the images their records bind and its state; one it
    /// lacks is built now, as a dispatch's. None: the draw is left out. (The specs worked out for a pipeline it
    /// lacks alone: formatted as text for the key, they were ~50 of a frame's ~140 ms.)
    fn draw_pipe(&mut self, (vs, vwords, vsig): (&'static Prog, &[u32], u64), f: Option<(&'static Prog, &[u32], u64)>, plan: &super::draws::Plan) -> Option<*const GfxPipe> {
        let ph = f.map_or(0, |p| p.0.hash);
        let pkey = {
            use std::hash::{Hash, Hasher};
            let v = self.classes_made(vs, vwords, vsig);
            let p = f.map_or_else(|| classes_hash(&[]), |(p, r, sig)| self.classes_made(p, r, sig));
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (v, p, &plan.ps, plan.vs_wave64, plan.base_instance, &plan.desc).hash(&mut h);
            (vs.hash, ph, h.finish())
        };
        let (partitioned, solo) = (self.ex.gpu.partitioned, self.solo);
        let classes = |b: &Builder| (b.classes(vs, vwords), f.map_or(Vec::new(), |(p, r, _)| b.classes(p, r)));
        let specs = |(vclasses, pclasses): &(Vec<_>, Vec<_>)| {
            let (v, p) = super::exec::gfx_specs_of(vs, f.map(|p| p.0), vclasses, pclasses, &plan.ps, plan.vs_wave64, plan.base_instance, false, partitioned);
            // (Beside the current renderer no written-bit map on this executor: its stores mark
            // nothing.)
            if solo { (v, p) } else { (::native::exec::unmarked(&v), p.map(|p| ::native::exec::unmarked(&p))) }
        };
        if !later() && !self.pipes.contains_key(&pkey) {
            let t = std::time::Instant::now();
            let cl = classes(self);
            let (vspec, pspec) = specs(&cl);
            let psrc = f.map(|p| p.0);
            let made = match self.ex.gfx_pipe(vs.hash, ph, (&vs.insts, &vs.plan, &vspec), psrc.zip(pspec.as_ref()).map(|(p, s)| (&p.insts[..], &p.plan, s)), &plan.desc) {
                Ok(x) => Some(x),
                Err(e) => {
                    static N: AtomicU64 = AtomicU64::new(0);
                    if N.fetch_add(1, Relaxed) < 8 {
                        crate::warn!("half: frame builder: no pipeline for vs {:016x} ps {ph:016x}: {e}", vs.hash);
                    }
                    None
                }
            };
            self.built.0 += 1;
            self.built.1 += t.elapsed().as_secs_f64() * 1e3;
            slow_made(t, || format!("vs {:016x} ps {ph:016x}, classes {:?} {:?}, {:?}", vs.hash, cl.0, cl.1, plan.desc));
            self.pipes.insert(pkey, made.map(Box::new));
        }
        match self.pipes.get(&pkey) {
            Some(Some(p)) => return Some(&**p),
            Some(None) => {
                LEFT[2].fetch_add(1, Relaxed);
                self.n[2] += 1;
            }
            None => {
                if !self.todo_g.iter().any(|t| t.0 == pkey) {
                    let (vspec, pspec) = specs(&classes(self));
                    self.todo_g.push((pkey, vs, f.map(|p| p.0), vspec, pspec, plan.desc));
                }
                LATER.fetch_add(1, Relaxed);
            }
        }
        None
    }

    fn draw(&mut self, v: &Stage, f: Option<&Stage>, plan: &Result<super::draws::Plan, &'static str>, room: &mut Room) {
        let vs = v.p;
        self.now_prog = (vs.hash, f.map_or(0, |p| p.p.hash));
        let writes = vs.writes || f.is_some_and(|p| p.p.writes);
        let plan = match plan {
            Ok(p) => p,
            Err(e) => {
                *PLAN_REFUSALS.lock().entry(e).or_insert(0) += 1;
                LEFT[1].fetch_add(1, Relaxed);
                self.n[2] += 1;
                return;
            }
        };
        if self.quick {
            return self.draw_quick(v, f, plan, room);
        }
        // (What it shares with the draw before where their state is one.)
        let mut same = self.same.take().filter(|s| s.st == plan.st.keys().0);
        let images = (self.frame, self.imgs.epoch, self.imgs.moves);
        let targets = match same.as_ref().filter(|s| s.at == images) {
            Some(s) => s.targets,
            None => self.draw_targets(plan),
        };
        // (As they are once its targets are found: what its records change is the next draw's to see.)
        let images = (self.frame, self.imgs.epoch, self.imgs.moves);
        // (Diagnosis: a draw into the traced address's colour target, its whole target list.)
        if let Some(&t) = trace_bases().first() {
            if plan.colors.iter().flatten().any(|c| c.key.base == t) {
                static N: AtomicU64 = AtomicU64::new(0);
                if N.fetch_add(1, Relaxed) < 6 {
                    let list: Vec<String> = plan.colors.iter().enumerate().filter_map(|(i, c)| c.as_ref().map(|c| format!("MRT{i} {:#x} {:?} {}x{}x{} slice {} mip {} mask {:x}", c.key.base, c.key.format, c.key.width, c.key.height, c.key.layers, c.slice, c.mip, plan.desc.masks[i]))).collect();
                    crate::info!("half: frame builder: trace: a draw into {t:#x}: exports {:x}, {list:?}, ps state {:?}; vs {:016x} ps {:016x}, viewport {:?}, scissor {:?}, topology {:?} rect {} class {}, args {:?}, extent {:?}", f.map_or(0, |p| p.p.mrt), plan.ps, vs.hash, f.map_or(0, |p| p.p.hash), plan.dynamic.viewport, plan.dynamic.scissor, plan.dynamic.topology, plan.desc.rect, plan.desc.topology_class, plan.args, plan.extent);
                }
            }
        }
        // (Diagnosis: the draws by their first colour target (0: depth only) and depth state.)
        if self.listing || self.shot.is_some() {
            let c = plan.colors.iter().flatten().next();
            let d = &plan.dynamic;
            let k = (c.map_or(0, |c| c.key.base), c.map_or(0, |c| c.key.format.as_raw()), plan.depth.as_ref().map_or(0, |(s, _)| s.key.base), plan.depth.as_ref().map_or(0, |(s, _)| s.key.format.as_raw()), d.z_test, d.z_write, d.z_op.as_raw(), plan.desc.masks[0], plan.ds_clear.is_some());
            let mut g = COLOUR_DRAWS.lock();
            g.entry(k).or_insert((0, vs.hash, f.map_or(0, |p| p.p.hash))).0 += 1;
            if self.shot.is_some() && plan.depth.is_some() {
                let o = d.stencil[0];
                let sk = (c.map_or(0, |c| c.key.base), d.z_op.as_raw(), d.s_test, [o.0.as_raw(), o.1.as_raw(), o.2.as_raw(), o.3.as_raw()], [o.4, o.5, o.6]);
                STENCIL_DRAWS.lock().entry(sk).or_insert((0, vs.hash, f.map_or(0, |p| p.p.hash))).0 += 1;
            }
        }
        if self.lost {
            return;
        }
        // Its records, and the memory they name on the card (first: the classes of the images
        // they bind choose the pipeline's variant).
        self.watch_due.clear();
        self.watch_trace.clear();
        self.zero_hit = false;
        let Some((vrec, vsig)) = self.record(v, room, 0) else {
            LEFT[3].fetch_add(1, Relaxed);
            self.n[2] += 1;
            return;
        };
        // (`DS_HALF_DRAW_TRACE`: a draw into a traced address's colour target, its pixel program's
        // record traced whole, once a frame.)
        self.force_trace = trace_bases().iter().any(|t| plan.colors.iter().flatten().any(|c| c.key.base == *t));
        let (prec, psig) = match f {
            Some(p) => match self.record(p, room, 1) {
                Some((r, c)) => (Some(r), c),
                None => {
                    LEFT[3].fetch_add(1, Relaxed);
                    self.n[2] += 1;
                    self.give(vrec, 0);
                    return;
                }
            },
            None => (None, 0),
        };
        self.force_trace = false;
        let vwords = vrec.words(room);
        let pwords = prec.as_ref().map(|r| r.words(room));
        // Its pipeline, the last draw's where that is like it.
        let from = (vs.hash, f.map_or(0, |p| p.p.hash), vsig, psig, plan.base_instance);
        let pipe = match same.as_ref().and_then(|s| s.pipe).filter(|p| p.0 == from) {
            Some(p) => Some(p.1),
            None => self.draw_pipe((vs, vwords, vsig), f.zip(pwords).map(|(p, r)| (p.p, r, psig)), plan),
        };
        // (For the next draw.)
        let kept = pipe.map(|p| (from, p));
        match &mut same {
            Some(s) => (s.targets, s.at, s.pipe) = (targets, images, kept),
            None => same = Some(Box::new(Same { st: plan.st.keys().0, targets, at: images, pipe: kept })),
        }
        self.same = same;
        let Some(pipe) = pipe else { return };
        // (At a shot: an indirect draw's arguments as the builder's GPU holds them before this
        // draw takes its reads, beside the CPU's, and whether the builder's GPU wrote them.)
        if let (true, ::native::exec::DrawArgs::Indirect { args, max, stride, .. }) = (self.shot.is_some() && self.shot_args < 24, plan.args) {
            self.shot_args += 1;
            let n = (max as u64 * stride as u64).min(64);
            let _ = self.ex.flush().and_then(|_| self.ex.wait_idle());
            let g = self.ex.read_mirror(args & !3, n).ok();
            let cpu: Option<Vec<u32>> = crate::gpu::cp::guest_readable(args & !3, n).then(|| unsafe { std::slice::from_raw_parts((args & !3) as *const u32, (n / 4) as usize) }.to_vec());
            let gw: Option<Vec<u32>> = g.map(|g| g.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
            crate::info!("half: frame builder: shot args: vs {:016x} at {args:#x} ({max} x {stride}): the builder's GPU {gw:x?}, the CPU's {cpu:x?}; {}", vs.hash, self.mem.lock().pages.said(args));
        }
        // SAFETY (below): the pipeline stays in `pipes` while the builder lives.
        // (Diagnosis, `DS_HALF_DRAW_EQUAL_GE=1`: the material pass's EQUAL depth test made
        // greater-or-equal, to tell depths that differ slightly from writes that never happen.)
        let mut dynamic = plan.dynamic;
        // (At a shot: the draws into the packed G-buffer by their stencil test.)
        if self.shot.is_some() && plan.colors.iter().flatten().any(|c| c.key.base == 0x10cb_b000_00) {
            let st = dynamic.stencil[0];
            *self.gbuf_stencil.entry((dynamic.s_test, st.3.as_raw(), st.4, st.5, dynamic.z_op.as_raw())).or_insert(0) += 1;
        }
        if stencil_off() && dynamic.s_test && !dynamic.z_write {
            dynamic.s_test = false;
        }
        if equal_ge() && dynamic.z_test && !dynamic.z_write && dynamic.z_op == vk::CompareOp::EQUAL {
            dynamic.z_op = vk::CompareOp::GREATER_OR_EQUAL;
        }
        let drawn = {
            let _p = Prof::new(4);
            self.ex.draw(unsafe { &*pipe }, vwords, pwords, &targets, &dynamic, plan.args)
        };
        self.give(vrec, 0);
        if let Some(r) = prec {
            self.give(r, 1);
        }
        match drawn {
            Ok(()) => {
                self.n[1] += 1;
                self.acts.wrote |= writes;
                let ph = f.map_or(0, |p| p.p.hash);
                self.ex.checkpoint(if ph != 0 { ph } else { vs.hash }, true);
                self.check(|| format!("vs {:016x} ps {ph:016x} {:?}", vs.hash, plan.args));
                if word_probe().is_some() && self.shot.is_some() {
                    let vh = vs.hash;
                    self.word_check(&|| format!("draw vs {vh:016x} ps {ph:016x}"));
                }
                self.nan_due.clear();
                if !nan_bases().is_empty() && self.frame + 1 == nan_frame() {
                    let hit: Vec<u64> = plan.colors.iter().flatten().map(|c| c.key.base).filter(|b| nan_bases().contains(b)).collect();
                    for b in hit {
                        self.nan_check(ph, b, "draw ps");
                    }
                }
                // (`DS_HALF_DRAW_DEPTHPROBE`: at a shot, the depth at the probes after this draw.)
                if self.shot.is_some() && !depth_probes().is_empty() {
                    if let Some((s, true)) = plan.depth.as_ref().map(|(s, w)| (s, *w || plan.dynamic.z_write)) {
                        if plan.dynamic.z_write && s.key.width == 2560 {
                            let k = self.imgs.by_base.get(&s.key.base).and_then(|ks| ks.iter().copied().filter(|k| k.1 == s.key.format.as_raw() && k.2 == s.key.width && k.3 == s.key.height).max_by_key(|k| k.4));
                            if let Some((img, _, _)) = k.and_then(|k| self.imgs.targets.get(&k)) {
                                let reqs: Vec<(&NImage, u32, u32, u32, u32, u32, u32, u32)> = depth_probes().iter().map(|&(x, y)| (img, 0, 0, x, y, 1, 1, 4)).collect();
                                if let Ok(boxes) = self.ex.read_boxes(&reqs) {
                                    for (i, b) in boxes.iter().enumerate() {
                                        let v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                                        if self.depth_vals.len() <= i {
                                            self.depth_vals.resize(i + 1, u32::MAX);
                                        }
                                        if v != self.depth_vals[i] {
                                            let (x, y) = depth_probes()[i];
                                            crate::info!("half: frame builder: depth probe: frame {}: ({x}, {y}) {} -> {} after draw vs {:016x} ps {ph:016x}, args {:?}, indices {:x?}, reads {:x?}, stencil ref {:#x}", self.frame + 1, f32::from_bits(self.depth_vals[i]), f32::from_bits(v), vs.hash, plan.args, plan.indices, plan.reads, plan.dynamic.stencil[0].4);
                                            self.depth_vals[i] = v;
                                            // (An indirect draw: its arguments on the builder's GPU beside the CPU's.)
                                            if let ::native::exec::DrawArgs::Indirect { args, max, stride, .. } = plan.args {
                                                let n = (max as u64 * stride as u64).min(64);
                                                let g: Option<Vec<u32>> = self.ex.read_mirror(args & !3, n).ok().map(|g| g.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
                                                let c: Option<Vec<u32>> = crate::gpu::cp::guest_readable(args & !3, n).then(|| unsafe { std::slice::from_raw_parts((args & !3) as *const u32, (n / 4) as usize) }.to_vec());
                                                crate::info!("half: frame builder: depth probe:   its arguments on the builder's GPU {g:x?}, the CPU's {c:x?}; {}", self.mem.lock().pages.said(args));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // (`DS_HALF_DRAW_ZEROWATCH`: at a shot, a draw writing the watched image counted.)
                if let (Some(zb), true) = (zero_watch(), self.shot.is_some()) {
                    let writes = plan.colors.iter().flatten().any(|c| c.key.base == zb) || self.watch_trace.iter().any(|(b, st, _)| *st && *b == zb) || self.zero_hit;
                    if writes && self.zero_check(&format!("draw vs {:016x} ps {ph:016x}", vs.hash)) > 0 {
                        // (A draw that left more texels zero: its targets and pixel state.)
                        let list: Vec<String> = plan.colors.iter().enumerate().filter_map(|(i, c)| c.as_ref().map(|c| format!("MRT{i} {:#x} {:?} {}x{}x{} slice {} mask {:x}", c.key.base, c.key.format, c.key.width, c.key.height, c.key.layers, c.slice, plan.desc.masks[i]))).collect();
                        crate::info!("half: frame builder: zero watch:   its exports {:x}, {list:?}, ps state {:?}, args {:?}", f.map_or(0, |p| p.p.mrt), plan.ps, plan.args);
                    }
                }
                // (`DS_HALF_DRAW_NANWATCH`: its colour targets at watched addresses checked too.)
                let watching = self.watching();
                for b in plan.colors.iter().flatten().map(|c| c.key.base) {
                    if watching && nan_watch().contains(&b) && !self.watched.contains(&b) && !self.watch_due.iter().any(|x| x.1 == b) {
                        self.watch_due.push((ph, b));
                    }
                }
                if !self.watch_due.is_empty() {
                    self.watch_check("draw ps");
                }
            }
            Err(e) => self.not_recorded("draw", 2, &e),
        }
    }

    /// A draw's targets, made where they are not yet, and what it tells of their metadata.
    fn draw_targets(&mut self, plan: &super::draws::Plan) -> Targets {
        // (The slices of one address the draw writes: that image's layers at least.)
        let need = |base: u64| plan.colors.iter().flatten().filter(|c| c.key.base == base).map(|c| c.slice + 1).max().unwrap_or(1);
        let mut colors = [None; 8];
        for (i, c) in plan.colors.iter().enumerate() {
            if let Some(s) = c {
                colors[i] = self.target(&s.key, s.mip, s.slice, need(s.key.base));
                if s.meta != 0 {
                    if let Some(id) = self.imgs.by_base.get(&s.key.base).and_then(|ks| ks.iter().copied().filter(|k| k.1 == s.key.format.as_raw() && k.2 == s.key.width && k.3 == s.key.height).max_by_key(|k| k.4)) {
                        self.imgs.metas.insert(s.meta, (id, s.clear));
                    }
                }
            }
        }
        let depth = plan.depth.as_ref().and_then(|(s, w)| self.target(&s.key, s.mip, s.slice, s.slice + 1).map(|v| (v, *w)));
        if let Some((s, _)) = plan.depth.as_ref().filter(|(s, _)| s.stencil != 0) {
            let id = self.imgs.by_base.get(&s.key.base).and_then(|ks| ks.iter().copied().filter(|k| k.1 == s.key.format.as_raw() && k.2 == s.key.width && k.3 == s.key.height).max_by_key(|k| k.4));
            if let Some(id) = id {
                if self.imgs.stencil_of.insert(s.stencil, id) != Some(id) {
                    self.imgs.epoch += 1;
                    self.imgs.moved(s.stencil);
                }
            }
        }
        // (Its HTILE: a fill of zeros there clears it to its clear values, as the current renderer's
        // `fast_clear` takes it; a layered target's layers each by their own metadata. Without it
        // the depth carried every frame's draws, run 20261218-065422.)
        if let Some((s, _)) = plan.depth.as_ref().filter(|(s, _)| s.meta != 0) {
            let id = self.imgs.by_base.get(&s.key.base).and_then(|ks| ks.iter().copied().filter(|k| k.1 == s.key.format.as_raw() && k.2 == s.key.width && k.3 == s.key.height).max_by_key(|k| k.4));
            if let Some(id) = id {
                let layered = crate::gpu::images::ImageKey { layers: id.4.max(2), ..s.key };
                let per = if id.4 > 1 || s.key.layers > 1 { crate::gpu::images::meta_layer_bytes(&layered).unwrap_or(0) } else { 0 };
                self.imgs.depth_metas.insert(s.meta, (id, s.clear, per));
            }
        }
        let ds_clear = plan.ds_clear.map(|(d, st, z, sv)| {
            let mut a = vk::ImageAspectFlags::empty();
            if d {
                a |= vk::ImageAspectFlags::DEPTH;
            }
            if st {
                a |= vk::ImageAspectFlags::STENCIL;
            }
            (a, z, sv)
        });
        Targets { colors, depth, extent: plan.extent, ds_clear }
    }

    /// A burst frame's HDR target, its raw range (`pictures`' line without the picture).
    fn hdr_stats(&mut self) {
        let keys: Vec<TKey> = self.imgs.used.iter().copied().filter(|k| k.1 == vk::Format::R16G16B16A16_SFLOAT.as_raw() && k.2 == 2560 && k.3 == 1440).collect();
        for id in keys {
            let Some((img, _, _)) = self.imgs.targets.get(&id) else { continue };
            let len = id.2 as u64 * id.3 as u64 * 8;
            let Ok(raw) = self.ex.read_level(img, 0, 0, 1, len) else { continue };
            let (mut lo, mut hi, mut bad, mut nz) = (f32::MAX, f32::MIN, 0u64, 0u64);
            for c in raw.chunks_exact(8) {
                for j in 0..3 {
                    let v = super::exec::f16_to_f32(u16::from_le_bytes([c[2 * j], c[2 * j + 1]]));
                    if !v.is_finite() {
                        bad += 1;
                    } else {
                        lo = lo.min(v);
                        hi = hi.max(v);
                        nz += (v != 0.0) as u64;
                    }
                }
            }
            crate::info!("half: frame builder: burst frame {}: {:x} from {lo} to {hi}, {nz} channels not zero, {bad} not finite", self.frame, id.0);
        }
    }

    /// The frame's targets as pictures in the run folder: depth as grey, 8-bit colour as it is.
    fn pictures(&mut self) {
        let Some(dir) = crate::run_dir().map(|d| d.join("half-frames")) else { return };
        let _ = std::fs::create_dir_all(&dir);
        let used = self.imgs.used.clone();
        if let Some(a) = self.display {
            let at = self.imgs.by_base.get(&a).cloned().unwrap_or_default();
            crate::info!("half: frame builder: frame {}'s display buffer at {a:#x}: {}", self.frame, if at.is_empty() { "no image of the builder there".to_string() } else { format!("{at:x?}") });
            // (The picture the frame shows, always: `display-<frame>.png`, at a shot
            // `shot-<name>-display.png`.)
            if let Some(&k) = at.iter().max_by_key(|k| k.2 as u64 * k.3 as u64) {
                if let Some((img, fmt, _)) = self.imgs.targets.get(&k) {
                    let (w, h) = (k.2, k.3);
                    if let Ok(raw) = self.ex.read_level(img, 0, 0, 1, w as u64 * h as u64 * 4) {
                        let rgba: Vec<u8> = match *fmt {
                            vk::Format::A2B10G10R10_UNORM_PACK32 => raw.chunks_exact(4).flat_map(|c| {
                                let v = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                                [((v & 0x3FF) >> 2) as u8, (((v >> 10) & 0x3FF) >> 2) as u8, (((v >> 20) & 0x3FF) >> 2) as u8, 255]
                            }).collect(),
                            vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => raw.chunks_exact(4).flat_map(|c| [c[2], c[1], c[0], 255]).collect(),
                            _ => raw.chunks_exact(4).flat_map(|c| [c[0], c[1], c[2], 255]).collect(),
                        };
                        let name = match &self.shot {
                            Some(sh) => format!("shot-{sh}-display.png"),
                            None => format!("display-{}.png", self.frame),
                        };
                        let _ = std::fs::write(dir.join(name), crate::gpu::png::encode(w, h, &rgba));
                    }
                }
            }
        }
        let most = if self.shot.is_some() { 200 } else { 64 };
        for (k, id) in used.iter().enumerate().take(most) {
            let Some((img, fmt, _)) = self.imgs.targets.get(id) else { continue };
            // (A 3D image, at a shot: the whole volume raw and its channels' ranges.)
            if img.desc.ty3d {
                if *fmt == vk::Format::R16G16B16A16_SFLOAT {
                    let sh = self.shot.clone().unwrap_or_else(|| format!("frame{}", self.frame));
                    let len = id.2 as u64 * id.3 as u64 * img.desc.layers.max(1) as u64 * 8;
                    if let Ok(raw) = self.ex.read_level(img, 0, 0, 1, len) {
                        let mut lo = [f32::MAX; 4];
                        let mut hi = [f32::MIN; 4];
                        let mut bad = 0u64;
                        for c in raw.chunks_exact(8) {
                            for j in 0..4 {
                                let v = super::exec::f16_to_f32(u16::from_le_bytes([c[2 * j], c[2 * j + 1]]));
                                if v.is_finite() {
                                    lo[j] = lo[j].min(v);
                                    hi[j] = hi[j].max(v);
                                } else {
                                    bad += 1;
                                }
                            }
                        }
                        crate::info!("half: frame builder: frame {}: volume {:x} {}x{}x{}: channels from {lo:?} to {hi:?}, {bad} not finite", self.frame, id.0, id.2, id.3, img.desc.layers);
                        if self.shot.is_some() {
                            let _ = std::fs::write(dir.join(format!("shot-{sh}-{k:02}-{:x}-{:?}-{}x{}x{}-3d.bin", id.0, fmt, id.2, id.3, img.desc.layers)), &raw);
                        }
                    }
                }
                continue;
            }
            let (w, h) = (id.2, id.3);
            let bpp: u64 = match *fmt {
                vk::Format::D32_SFLOAT_S8_UINT => 4,
                vk::Format::D32_SFLOAT | vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB | vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::B10G11R11_UFLOAT_PACK32 | vk::Format::R32_SFLOAT | vk::Format::R32_UINT | vk::Format::R16G16_SFLOAT | vk::Format::R16G16_UNORM => 4,
                vk::Format::R16G16B16A16_SFLOAT | vk::Format::R32G32_SFLOAT => 8,
                vk::Format::R16_SFLOAT | vk::Format::R16_UNORM | vk::Format::R8G8_UNORM => 2,
                vk::Format::R8_UNORM => 1,
                _ => {
                    crate::info!("half: frame builder: target {k} {:x} {:?} {}x{} not shown", id.0, fmt, w, h);
                    continue;
                }
            };
            let len = w as u64 * h as u64 * bpp;
            // (A depth target's stencil too: its values counted, and a picture of them.)
            if *fmt == vk::Format::D32_SFLOAT_S8_UINT {
                if let Ok(st) = self.ex.read_level_aspect(img, 0, 0, 1, w as u64 * h as u64, vk::ImageAspectFlags::STENCIL) {
                    let mut hist = std::collections::BTreeMap::new();
                    for &v in &st {
                        *hist.entry(v).or_insert(0u32) += 1;
                    }
                    let top: Vec<_> = { let mut v: Vec<_> = hist.into_iter().collect(); v.sort_by(|a, b| b.1.cmp(&a.1)); v.into_iter().take(8).collect() };
                    crate::info!("half: frame builder: target {k} {:x}'s stencil: values by count {top:?}", id.0);
                    let rgba: Vec<u8> = st.iter().flat_map(|&v| [v, v, v, 255]).collect();
                    let _ = std::fs::write(dir.join(format!("stencil-{}-{k:02}-{:x}.png", self.frame, id.0)), crate::gpu::png::encode(w, h, &rgba));
                }
            }
            let raw = if *fmt == vk::Format::D32_SFLOAT_S8_UINT { self.ex.read_level_aspect(img, 0, 0, 1, len, vk::ImageAspectFlags::DEPTH) } else { self.ex.read_level(img, 0, 0, 1, len) };
            let Ok(raw) = raw else { continue };
            // (The shot's images raw too, layer 0, to compare with the current renderer's dump.)
            if let Some(sh) = &self.shot {
                // (Every layer, up to 8.)
                let n = id.4.clamp(1, 8);
                let all = if n > 1 && *fmt != vk::Format::D32_SFLOAT_S8_UINT { self.ex.read_level(img, 0, 0, n, len * n as u64).ok() } else { None };
                let _ = std::fs::write(dir.join(format!("shot-{sh}-{k:02}-{:x}-{:?}-{w}x{h}x{}.bin", id.0, fmt, if all.is_some() { n } else { 1 })), all.as_deref().unwrap_or(&raw));
            }
            let mut rgba = vec![0u8; (w * h * 4) as usize];
            match *fmt {
                vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => {
                    // (Depth as grey, its range stretched to the frame's own.)
                    let d: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                    let (lo, hi) = d.iter().filter(|v| v.is_finite()).fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
                    let span = (hi - lo).max(1e-6);
                    crate::info!("half: frame builder: target {k} {:x} depth {}x{} from {lo} to {hi}", id.0, w, h);
                    for (i, &v) in d.iter().enumerate() {
                        let g = (((v - lo) / span).clamp(0.0, 1.0) * 255.0) as u8;
                        rgba[4 * i..4 * i + 4].copy_from_slice(&[g, g, g, 255]);
                    }
                }
                vk::Format::R16G16B16A16_SFLOAT => {
                    // (The raw range of its colour channels, and how many are not finite.)
                    let (mut lo, mut hi, mut bad, mut nz) = (f32::MAX, f32::MIN, 0u64, 0u64);
                    for c in raw.chunks_exact(8) {
                        for j in 0..3 {
                            let v = super::exec::f16_to_f32(u16::from_le_bytes([c[2 * j], c[2 * j + 1]]));
                            if !v.is_finite() {
                                bad += 1;
                            } else {
                                lo = lo.min(v);
                                hi = hi.max(v);
                                nz += (v != 0.0) as u64;
                            }
                        }
                    }
                    crate::info!("half: frame builder: target {k} {:x} {:?} {}x{} from {lo} to {hi}, {nz} channels not zero, {bad} not finite", id.0, fmt, w, h);
                    // (Where they are not finite, as a mask beside the picture: red, green, blue
                    // channel by channel.)
                    if bad > 0 {
                        let mut mask = vec![0u8; (w * h * 4) as usize];
                        for (i, c) in raw.chunks_exact(8).enumerate() {
                            for j in 0..3 {
                                let v = super::exec::f16_to_f32(u16::from_le_bytes([c[2 * j], c[2 * j + 1]]));
                                mask[4 * i + j] = if v.is_finite() { 0 } else { 255 };
                            }
                            mask[4 * i + 3] = 255;
                        }
                        let _ = std::fs::write(dir.join(format!("nan-{}-{k:02}-{:x}.png", self.frame, id.0)), crate::gpu::png::encode(w, h, &mask));
                    }
                    for (i, c) in raw.chunks_exact(8).enumerate() {
                        for j in 0..3 {
                            let v = super::exec::f16_to_f32(u16::from_le_bytes([c[2 * j], c[2 * j + 1]]));
                            rgba[4 * i + j] = ((v / (1.0 + v)).clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
                        }
                        rgba[4 * i + 3] = 255;
                    }
                }
                vk::Format::B10G11R11_UFLOAT_PACK32 => {
                    let f = |v: u32, m: u32| -> f32 {
                        let (e, mm) = (v >> m, v & ((1 << m) - 1));
                        if e == 0 { mm as f32 / (1 << m) as f32 * 2f32.powi(-14) } else { (1.0 + mm as f32 / (1 << m) as f32) * 2f32.powi(e as i32 - 15) }
                    };
                    for (i, c) in raw.chunks_exact(4).enumerate() {
                        let v = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        let rgb = [f(v & 0x7FF, 6), f((v >> 11) & 0x7FF, 6), f(v >> 22, 5)];
                        for j in 0..3 {
                            rgba[4 * i + j] = ((rgb[j] / (1.0 + rgb[j])).clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
                        }
                        rgba[4 * i + 3] = 255;
                    }
                }
                vk::Format::R32_SFLOAT | vk::Format::R32_UINT | vk::Format::R16_SFLOAT | vk::Format::R16_UNORM | vk::Format::R8_UNORM | vk::Format::R16G16_SFLOAT | vk::Format::R16G16_UNORM | vk::Format::R8G8_UNORM | vk::Format::R32G32_SFLOAT => {
                    // (One channel as grey, its range stretched to the frame's own.)
                    let v: Vec<f32> = match *fmt {
                        vk::Format::R32_SFLOAT => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
                        vk::Format::R32_UINT => raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32).collect(),
                        vk::Format::R16_SFLOAT => raw.chunks_exact(2).map(|c| super::exec::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
                        vk::Format::R16G16_SFLOAT => raw.chunks_exact(4).map(|c| super::exec::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
                        vk::Format::R16_UNORM => raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as f32).collect(),
                        vk::Format::R16G16_UNORM => raw.chunks_exact(4).map(|c| u16::from_le_bytes([c[0], c[1]]) as f32).collect(),
                        vk::Format::R8G8_UNORM => raw.chunks_exact(2).map(|c| c[0] as f32).collect(),
                        vk::Format::R32G32_SFLOAT => raw.chunks_exact(8).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
                        _ => raw.iter().map(|&b| b as f32).collect(),
                    };
                    let (lo, hi) = v.iter().filter(|x| x.is_finite()).fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
                    let span = (hi - lo).max(1e-6);
                    crate::info!("half: frame builder: target {k} {:x} {:?} {}x{} from {lo} to {hi}", id.0, fmt, w, h);
                    for (i, &x) in v.iter().enumerate() {
                        let g = (((x - lo) / span).clamp(0.0, 1.0) * 255.0) as u8;
                        rgba[4 * i..4 * i + 4].copy_from_slice(&[g, g, g, 255]);
                    }
                }
                vk::Format::A2B10G10R10_UNORM_PACK32 => {
                    for (i, c) in raw.chunks_exact(4).enumerate() {
                        let v = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        rgba[4 * i..4 * i + 4].copy_from_slice(&[((v & 0x3FF) >> 2) as u8, (((v >> 10) & 0x3FF) >> 2) as u8, (((v >> 20) & 0x3FF) >> 2) as u8, 255]);
                    }
                }
                vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => {
                    for (i, c) in raw.chunks_exact(4).enumerate() {
                        rgba[4 * i..4 * i + 4].copy_from_slice(&[c[2], c[1], c[0], 255]);
                    }
                }
                _ => {
                    for (i, c) in raw.chunks_exact(4).enumerate() {
                        rgba[4 * i..4 * i + 4].copy_from_slice(&[c[0], c[1], c[2], 255]);
                    }
                }
            }
            let name = match &self.shot {
                Some(s) => format!("shot-{s}-{k:02}-{:x}-{:?}.png", id.0, fmt),
                None => format!("half-frame-{}-{k:02}-{:x}-{:?}.png", self.frame, id.0, fmt),
            };
            let _ = std::fs::write(dir.join(name), crate::gpu::png::encode(w, h, &rgba));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `native_class` by Vulkan's numbers says what the formats' names say.
    #[test]
    fn classes_as_the_names() {
        use rdna::translate::NumClass as C;
        for raw in 0..=146 {
            let f = vk::Format::from_raw(raw);
            let name = format!("{f:?}");
            let want = if name.contains("_UINT") {
                C::Uint
            } else if name.contains("_SINT") {
                C::Sint
            } else {
                C::Float
            };
            assert_eq!(native_class(f), want, "{name} ({raw})");
        }
    }

    /// A target's slices: the engine's, where they hold the slice drawn; else as before.
    #[test]
    fn slices() {
        assert_eq!(slices_for(1, Some(80)), 80, "the lamps' shadows, whole from the first draw");
        assert_eq!(slices_for(41, Some(80)), 80);
        assert_eq!(slices_for(81, Some(80)), 128, "more than the engine made: another image there");
        assert_eq!((slices_for(1, None), slices_for(3, None), slices_for(4, None)), (1, 4, 4));
        assert_eq!(slices_for(1, Some(1)), 1);
    }

    /// The switches' values as they are written, and a switch set again.
    /// Whose word a label is: the builder's until the same write has come to guest memory.
    #[test]
    fn labels() {
        assert!(!label_is_ours(None, 5, 0), "never written by it");
        assert!(label_is_ours(Some((5, 1)), 5, 1), "in this frame, whatever arrived");
        assert!(label_is_ours(Some((138, 70)), 139, 69), "the frame's label of run 20261219-012200");
        assert!(!label_is_ours(Some((138, 70)), 139, 70), "arrived: the CPU may have written it since");
        assert!(!label_is_ours(Some((10, 3)), 18, 2), "not seen to arrive for too long");
    }

    #[test]
    fn switches() {
        assert_eq!(hexes("0x10cbb00000; 1427e00000"), [0x10_cbb0_0000, 0x14_27e0_0000]);
        assert_eq!(hexes(""), [0u64; 0]);
        assert_eq!(texels("1280,250;640, 300"), [(1280, 250), (640, 300)]);
        assert_eq!(words("0x1009074022"), Some((0x10_0907_4020, 20)));
        assert_eq!(words("1009074020;7"), Some((0x10_0907_4020, 4)));
        assert_eq!(words(""), None);
        assert_eq!(spans("0x12a0200000:168000;1392b00000+5a0000;nonsense"), [(0x12_a020_0000, 0x16_8000), (0x13_92b0_0000, 0x5a_0000)]);
        static K: Knob<Vec<u64>> = Knob::new("DS_HALF_DRAW_NO_SUCH_SWITCH", hexes);
        assert!(K.get().is_empty());
        K.set("ff");
        assert_eq!(K.get()[..], [0xff]);
        K.set("");
        assert!(K.get().is_empty());
        assert!(set_switch("no_such", "1").is_err());
    }

    /// The sRGB formats `gpu_image` gives a storage view as plain ones are six after those.
    #[test]
    fn plain_formats_six_before() {
        for raw in 1..=146 {
            let name = format!("{:?}", vk::Format::from_raw(raw));
            let named = name.contains("_SRGB") && !name.contains("BLOCK");
            assert_eq!(named, matches!(raw, 15 | 22 | 29 | 36 | 43 | 50 | 57), "{name}");
            if named {
                assert_eq!(format!("{:?}", vk::Format::from_raw(raw - 6)), name.replace("_SRGB", "_UNORM"));
            }
            assert_eq!(name.contains("BLOCK"), (131..=146).contains(&raw), "{name}");
        }
    }
}
