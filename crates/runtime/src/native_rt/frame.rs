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

use super::shadow::{self, Guest, Prog};
use ::native::exec::{Exec, GfxPipe, Groups, ImageDesc, NImage, Pipe, Targets};
use ::native::pm4::{Command, DrawState, Regs, Space};
use ::native::record::{Registry, View, Writer};
use agc::tape::{List, Op, Snapshot};
use ash::vk;
use parking_lot::Mutex;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

/// `DS_HALF_DRAW=1`: the frame builder draws a frame every `DS_HALF_DRAW_EVERY` seconds (default 10).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_HALF_DRAW").ok().as_deref() == Some("1"))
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

/// The capture: 0 waiting for a flip to begin a frame after, 1 taking the frame's submissions, 2
/// the builder busy with one (or waiting for its time).
static CAPTURE: AtomicU8 = AtomicU8::new(2);

/// A shot the test script asked for (`dsport-shot: <name>`, the current renderer's at the next
/// flip): the builder takes that frame too, its pictures named after it.
static SHOT: Mutex<Option<String>> = Mutex::new(None);

/// The test script's shot (`hle::kernel::fs`): the builder takes the frame from the next flip on.
pub fn shot(name: &str) {
    if on() {
        *SHOT.lock() = Some(name.to_string());
        // (`DS_HALF_DRAW_DUMP_OLD=1`: the current renderer's images of that moment dumped too,
        // `frame-<flip>/` in the run folder, to compare with the builder's raw ones.)
        if std::env::var("DS_HALF_DRAW_DUMP_OLD").ok().as_deref() == Some("1") {
            super::exec::request_frame_dump();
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
    /// held until its memory has been taken (the third).
    Submission(u32, Arc<Snapshot>, Option<(std::sync::mpsc::SyncSender<()>, Vec<(u64, Vec<u8>)>)>),
    /// The frame's last submission went over.
    End,
}

/// Counts: frames drawn, draws drawn, draws left out (no program, no plan, no pipeline, no record),
/// dispatches left out, bytes copied to the card, submissions taken.
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

fn has_flip(s: &Snapshot) -> bool {
    s.lists.iter().any(|l| l.entries.iter().any(|e| matches!(e.op, Op::Private { op: 1, .. })))
}

/// A submission's kept commands (`shadow::submit`, in the engine's thread): taken while a frame is
/// captured, from the flip before it to its own flip.
pub fn submit(queue: u32, snap: &Arc<Snapshot>) {
    if !on() {
        return;
    }
    let tx = TX.get_or_init(|| {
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
                let _ = g.send(Item::Submission(queue, snap.clone(), Some((atx, copies))));
                if flip {
                    CAPTURE.store(2, Relaxed);
                    let _ = g.send(Item::End);
                }
            }
            let _ = arx.recv_timeout(std::time::Duration::from_secs(60));
        }
        c => {
            if c == 2 {
                COPIES.lock().clear();
            }
            let _ = tx.lock().send(Item::Submission(queue, snap.clone(), None));
            if c == 0 && has_flip(snap) {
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
        "    half: frame builder: {} frames drawn, {} draws and {} dispatches drawn, {} draws left out (no program {}, no plan {}, no pipeline {}, no record {}: dispatches' too), {} dispatches left out, {} waiting for their pipeline, {} MiB copied to the card ({} MiB of them the engine's GPU copies, {} MiB the GPU's kept from earlier frames); {} textures made ({} MiB, {} of them from memory partly mapped), {} put off for the budget, {} image reads as zeros, {} views of the GPU's images ({} of depth targets); {} copies of colour texels into depth targets, {} the other way\n",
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
        KEPT.load(Relaxed) >> 4,
        TEX_COUNTS[0].load(Relaxed),
        TEX_COUNTS[1].load(Relaxed) >> 20,
        TEX_COUNTS[4].load(Relaxed),
        TEX_COUNTS[2].load(Relaxed),
        TEX_COUNTS[3].load(Relaxed),
        GPU_VIEWS.load(Relaxed),
        DEPTH_VIEWS.load(Relaxed),
        ALIAS_COPIES[0].load(Relaxed),
        ALIAS_COPIES[1].load(Relaxed)
    )
}

static LEFT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Diagnosis: a frame's draws into colour targets by (first colour target, its format, depth
/// target, its format, depth test, write, compare, first write mask, a depth clear).
static COLOUR_DRAWS: Mutex<std::collections::BTreeMap<(u64, i32, u64, i32, bool, bool, i32, u8, bool), u32>> = Mutex::new(std::collections::BTreeMap::new());
/// Pieces the GPU wrote kept from an earlier frame (`gpu_written`).
static KEPT: AtomicU64 = AtomicU64::new(0);

/// A 64 KiB piece's hash (FNV-1a over its words): whether the CPU changed it.
fn piece_hash(b: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for c in b.chunks_exact(8) {
        h = (h ^ u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Draws and dispatches left for a later frame, their pipeline built after this one.
static LATER: AtomicU64 = AtomicU64::new(0);

fn run(rx: std::sync::mpsc::Receiver<Item>) {
    // (Its device only after the current renderer's: an instance made before it found no driver,
    // the live check's experience.)
    std::thread::sleep(std::time::Duration::from_secs(20));
    let gpu = match ::native::gpu::Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            crate::error!("half: frame builder: no device: {e}");
            return;
        }
    };
    let name = gpu.name.clone();
    let ex = match Exec::new(gpu, super::exec::SPAN_BASE, super::exec::SPAN_END - super::exec::SPAN_BASE) {
        Ok(mut x) => {
            // (The current renderer's held pages read too: no other source for them here.)
            x.upload_held = true;
            x
        }
        Err(e) => {
            crate::error!("half: frame builder: no executor: {e}");
            return;
        }
    };
    crate::info!("half: frame builder on ({name}): a frame of the kept commands drawn every {} s beside the current renderer", every().as_secs());
    let sync = std::env::var("DS_HALF_DRAW_SYNC").ok().as_deref() == Some("1");
    let mut b = Builder { ex, drawing: false, burst_left: 0, burst_done: false, shot: None, display: None, traced: HashSet::new(), traced_runs: HashMap::new(), effects: std::collections::BTreeMap::new(), traced_buffers: HashSet::new(), readback: Vec::new(), force_trace: false, stacks: HashMap::new(), cpipes: HashMap::new(), todo_g: Vec::new(), todo_c: Vec::new(), sync, lost: false, nth: 0, queues: HashMap::new(), progs: HashMap::new(), pipes: HashMap::new(), imgs: Imgs::default(), views: HashMap::new(), uploaded: HashSet::new(), gpu_written: HashMap::new(), zero: Zeros::default(), tex: Texes::default(), frame: 0 };
    // (Index 0 of each kind of the heap a view of zeros and a sampler: an index nothing wrote is
    // never read.)
    {
        use rdna::translate::{ImageDim, NumClass};
        let mut reg = Reg { ex: &mut b.ex, zero: &mut b.zero, tex: None, imgs: None, trace: None };
        let _ = reg.sampler(&[0; 4], false);
        for storage in [false, true] {
            for class in [NumClass::Float, NumClass::Sint, NumClass::Uint] {
                let _ = reg.zero_view(View { dim: ImageDim::D2, class, depth: false, storage, mips: false });
            }
        }
    }
    let mut last = std::time::Instant::now();
    CAPTURE.store(2, Relaxed);
    loop {
        // Every submission's registers followed; the next frame taken at its time.
        let mut n = 0;
        let mut t0 = std::time::Instant::now();
        loop {
            if CAPTURE.load(Relaxed) == 2 && n == 0 && (last.elapsed() >= every() || SHOT.lock().is_some() || b.burst_left > 0) {
                b.shot = SHOT.lock().take();
                CAPTURE.store(0, Relaxed);
                crate::info!("half: frame builder: frame {} taken from the next flip on{}", b.frame + 1, b.shot.as_ref().map_or(String::new(), |s| format!(" (the shot {s})")));
            }
            match rx.recv_timeout(std::time::Duration::from_millis(100)) {
                Ok(Item::Submission(q, s, ack)) => {
                    b.drawing = ack.is_some();
                    if b.drawing && n == 0 {
                        t0 = std::time::Instant::now();
                    }
                    n += b.drawing as usize;
                    let ack = ack.map(|(a, copies)| {
                        b.lay_copies(&copies);
                        a
                    });
                    for &i in &s.top {
                        b.walk(q, &s, &s.lists[i], 0);
                    }
                    b.drawing = false;
                    if let Some(a) = ack {
                        let _ = a.send(());
                    }
                }
                Ok(Item::End) => break,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(_) => return,
            }
        }
        last = std::time::Instant::now();
        let items = vec![(); n];
        if let Err(e) = b.ex.flush() {
            crate::warn!("half: frame builder: the frame's work not submitted: {e}");
        }
        let _ = b.ex.wait_idle();
        b.frame += 1;
        COUNTS[0].fetch_add(1, Relaxed);
        crate::info!("half: frame builder: frame {} drawn from {} submissions in {:.0} ms: {} draws so far, {} left out", b.frame, items.len(), t0.elapsed().as_secs_f64() * 1e3, COUNTS[1].load(Relaxed), COUNTS[2].load(Relaxed));
        {
            let mut g = COLOUR_DRAWS.lock();
            if b.frame >= 4 && b.frame <= 5 {
                for (k, n) in g.iter() {
                    crate::info!("half: frame builder: frame {}: {n} draws into colour {:x} ({}) with depth {:x} ({}), test {} write {} compare {} mask {:x} clear {}", b.frame, k.0, k.1, k.2, k.3, k.4, k.5, k.6, k.7, k.8);
                }
            }
            g.clear();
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
        if b.burst_left == 0 {
            b.pictures();
        }
        b.imgs.used.clear();
        b.shot = None;
        b.traced.clear();
        // (`DS_HALF_DRAW_TRACE`: the first traced address's 64 bytes as the builder's GPU holds
        // them after the frame, beside the CPU's.)
        for &t in trace_bases() {
            let a = t & !3;
            if let Ok(g) = b.ex.read_mirror(a, 64) {
                let gw: Vec<u32> = g.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                let cw: Vec<u32> = if crate::gpu::cp::guest_readable(a, 64) { unsafe { std::slice::from_raw_parts(a as *const u32, 16) }.to_vec() } else { Vec::new() };
                crate::info!("half: frame builder: trace: frame {}: {a:#x} on the builder's GPU {gw:x?}, the CPU's {cw:x?}", b.frame);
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
        if b.frame == 5 || b.shot.is_some() {
            crate::info!("half: frame builder: frame {}'s command-processor effects by opcode (0x1xxxx: left out): {:x?}", b.frame, b.effects);
        }
        b.effects.clear();
        b.traced_buffers.clear();
        for (h, n) in std::mem::take(&mut b.traced_runs) {
            crate::info!("half: frame builder: trace: frame {}: program {h:016x}: {} recorded, {} waiting for their pipeline, {} left out", b.frame, n[0], n[1], n[2]);
        }
        b.uploaded.clear();
        b.tex.bytes = 0;
        b.build_later();
    }
}

struct Builder {
    ex: Exec,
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
    /// `DS_HALF_DRAW_TRACE_PROG`'s written buffers to read back after the frame.
    readback: Vec<(u64, usize, u64)>,
    /// `DS_HALF_DRAW_TRACE`'s buffers named this frame (program, resource).
    traced_buffers: HashSet<(u64, usize)>,
    /// The frame's command-processor effects by opcode (0x1_0000 | op: left out).
    effects: std::collections::BTreeMap<u32, u32>,
    cpipes: HashMap<(u64, u64, u32, u64), Option<Pipe>>,
    /// Each queue's context stack (the port's private op 12).
    stacks: HashMap<u32, Vec<Vec<u32>>>,
    /// Pipelines a frame lacked, built after it (not while the engine is held).
    todo_g: Vec<((u64, u64, u64), &'static Prog, Option<&'static Prog>, rdna::translate::Spec, Option<rdna::translate::Spec>, ::native::exec::GfxDesc)>,
    todo_c: Vec<((u64, u64, u32, u64), &'static Prog, rdna::translate::Spec)>,
    /// `DS_HALF_DRAW_SYNC=1`: each command waited for, the first the device was lost at named.
    sync: bool,
    lost: bool,
    nth: u64,
    queues: HashMap<u32, (Regs, DrawState)>,
    progs: HashMap<(u64, u8, u16), Option<(&'static Prog, &'static Writer<'static>)>>,
    pipes: HashMap<(u64, u64, u64), Option<GfxPipe>>,
    /// The images the GPU writes (targets and storage images), one per address.
    imgs: Imgs,
    /// Their attachment views by image, format, level and layer.
    views: HashMap<((u64, i32, u32, u32, u32, u32), i32, u32, u32), vk::ImageView>,
    /// The 64 KiB pieces of the game's memory copied to the card this frame.
    uploaded: HashSet<u64>,
    /// The pieces the GPU wrote (a program's written buffers), with a hash of what the CPU held
    /// there when they were copied: copied again in a later frame only once the CPU's content
    /// changed, so what the GPU wrote in one frame (an exposure, a history) is there in the next.
    gpu_written: HashMap<u64, u64>,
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
}

/// `DS_HALF_DRAW_TRACE=<address>[;<address>...]` (hex, `;` `+` or `,` between): the programs whose records name an image
/// at one of these addresses logged, once a frame each, with every image they name and what the
/// builder gave it.
/// `DS_HALF_DRAW_TRACE_PROG=<hash>[;...]`: these programs' records traced whole (every buffer and
/// image), their written buffers read back after the frame beside the CPU's.
fn trace_progs() -> &'static [u64] {
    static B: OnceLock<Vec<u64>> = OnceLock::new();
    B.get_or_init(|| std::env::var("DS_HALF_DRAW_TRACE_PROG").ok().map(|v| v.split([',', ';', '+']).filter_map(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok()).collect()).unwrap_or_default())
}

fn trace_bases() -> &'static [u64] {
    static B: OnceLock<Vec<u64>> = OnceLock::new();
    B.get_or_init(|| std::env::var("DS_HALF_DRAW_TRACE").ok().map(|v| v.split([',', ';', '+']).filter_map(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok()).collect()).unwrap_or_default())
}

type TKey = (u64, i32, u32, u32, u32, u32);

/// The images the GPU writes, one per memory address: the targets draws write and the storage
/// images dispatches write, by key and by base address, their views as storage or sampled
/// images in the heap, and the ones this frame used (for its pictures).
#[derive(Default)]
struct Imgs {
    targets: HashMap<TKey, (NImage, vk::Format, Vec<vk::ImageView>)>,
    by_base: HashMap<u64, Vec<TKey>>,
    /// Each depth target's stencil plane (its own address: DB_STENCIL_READ_BASE).
    stencil_of: HashMap<u64, TKey>,
    /// The image written last at each address: a depth target and a colour image of its texels
    /// (compute writes a depth buffer through an R32 storage view) are kept in step by copies.
    written: HashMap<u64, TKey>,
    views: HashMap<(u64, i32, bool, u32, u32, u8, bool, bool), u32>,
    used: Vec<TKey>,
}

/// The textures the builder made (plain 2D ones, from the game's memory as a frame was taken):
/// their heap indices by T#, the images kept, and this frame's bytes made (`TEX_BUDGET`).
#[derive(Default)]
struct Texes {
    index: HashMap<([u32; 8], u8), u32>,
    /// The images by identity (address, format, size, layers, type, layout, levels): one image
    /// for every T# of it, whatever levels, channel selects or LOD clamp each views.
    by_id: HashMap<(u64, u16, u32, u32, u32, u32, u32, u32), usize>,
    images: Vec<NImage>,
    bytes: u64,
}

/// A format's own class: its view's numeric type, the heap part its index goes in.
fn native_class(f: vk::Format) -> rdna::translate::NumClass {
    let name = format!("{f:?}");
    if name.contains("_UINT") {
        rdna::translate::NumClass::Uint
    } else if name.contains("_SINT") {
        rdna::translate::NumClass::Sint
    } else {
        rdna::translate::NumClass::Float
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
/// only partly mapped.
static TEX_COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Views of the images the GPU writes (targets and storage images) put in the heap.
static GPU_VIEWS: AtomicU64 = AtomicU64::new(0);
/// Of them, depth targets sampled (their depth or stencil aspect).
static DEPTH_VIEWS: AtomicU64 = AtomicU64::new(0);
/// Copies between a depth target and the colour image of its texels: colour into depth, depth
/// into colour.
static ALIAS_COPIES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The views of zeros by kind (dimension, class, storage) and the heap's next free indices.
#[derive(Default)]
struct Zeros {
    views: HashMap<(u8, u8, bool, bool), u32>,
    /// The views themselves (for each part's first index).
    made: HashMap<(u8, u8, bool, bool), vk::ImageView>,
    /// The next free index of each part of the heaps (storage, class): each view in its class's
    /// part, as the pre-walk's registry gives them (`class_part`: a program's dynamic form types
    /// an image by its view's index), the part's first one a view of zeros.
    next: HashMap<(bool, u8), u32>,
    sampler: u32,
    /// The samplers made by S# (and depth comparison), their heap indices.
    samplers: HashMap<([u32; 4], bool), u32>,
    next_sampler: u32,
}

impl Zeros {
    fn take(&mut self, storage: bool, class: rdna::translate::NumClass, n: u32) -> Option<u32> {
        let ((start, end), _) = ::native::gpu::heap_parts(storage, class);
        let e = self.next.entry((storage, class as u8)).or_insert(start + 1);
        let i = *e;
        if i + n > end {
            return None;
        }
        *e += n;
        Some(i)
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
    /// A texture from the game's memory: 2D, 2D arrays, cubes and cube arrays (every level and
    /// layer de-tiled here), 3D (its first level), viewed as the T# and the program's view ask,
    /// with the T#'s channel selects, in its format's own class (`native_class`).
    fn texture(&mut self, t: &[u32; 8], view: View) -> Result<u32, String> {
        use rdna::translate::ImageDim as D;
        let Some(tex) = self.tex.as_deref_mut() else { return Err("no textures".into()) };
        let dim_code = view.dim as u8;
        if let Some(&i) = tex.index.get(&(*t, dim_code)) {
            return Ok(i);
        }
        if view.storage || view.depth {
            return Err("a storage or depth view".into());
        }
        let ts = crate::gpu::desc::Tsharp::decode(t);
        if ts.base == 0 {
            return Err("a null T#".into());
        }
        let layers = ts.depth.max(1);
        // (The view's type from the T#'s and the program's: (view type, first layer, layers).)
        let (vt, first, count_layers, ty3d, cube) = match (ts.ty, view.dim) {
            (9, D::D2) => (vk::ImageViewType::TYPE_2D, 0, 1, false, false),
            (9, D::D2Array) => (vk::ImageViewType::TYPE_2D_ARRAY, 0, 1, false, false),
            (13, D::D2Array) => (vk::ImageViewType::TYPE_2D_ARRAY, 0, layers, false, false),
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
        if size == 0 || size > (256 << 20) {
            return Err("its size".into());
        }
        let made = tex.by_id.contains_key(&(ts.base, ts.format, ts.width, ts.height, layers, ts.ty, ts.sw_mode, levels));
        if !made && tex.bytes + size > TEX_BUDGET {
            TEX_COUNTS[2].fetch_add(1, Relaxed);
            return Err("this frame's budget".into());
        }
        // (Its memory as it stands; a pool's texture partly mapped (streamed levels and layers):
        // its mapped 64 KiB pieces, zeros for the rest.)
        let whole = crate::gpu::cp::guest_readable(ts.base, size);
        let copy;
        let src: &[u8] = if whole {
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
            if !any {
                return Err("its memory".into());
            }
            TEX_COUNTS[2 + 2].fetch_add(1, Relaxed);
            copy = v;
            &copy
        };
        let ident = (ts.base, ts.format, ts.width, ts.height, layers, ts.ty, ts.sw_mode, levels);
        let have = tex.by_id.get(&ident).copied();
        if have.is_none() {
            tex.bytes += size;
            let img = self.ex.make_image(&ImageDesc { format, width: ts.width, height: ts.height, layers: if ty3d { layers } else { image_layers }, levels, ty3d, cube })?;
            let mut buf = Vec::new();
            match &lay {
                Lay::Flat(l) => {
                    for mip in 0..levels {
                        for layer in 0..image_layers {
                            l.detile(src, mip as usize, layer, &mut buf);
                            self.ex.upload_level(&img, mip, layer, 1, &buf)?;
                        }
                    }
                }
                Lay::Vol(l) => {
                    l.detile(src, &mut buf);
                    self.ex.upload_level(&img, 0, 0, 1, &buf)?;
                }
            }
            tex.images.push(img);
            tex.by_id.insert(ident, tex.images.len() - 1);
            TEX_COUNTS[0].fetch_add(1, Relaxed);
            TEX_COUNTS[1].fetch_add(size, Relaxed);
        }
        let img = &tex.images[tex.by_id[&ident]];
        let sel = |s: u16| match s & 7 {
            0 => vk::ComponentSwizzle::ZERO,
            1 => vk::ComponentSwizzle::ONE,
            4 => vk::ComponentSwizzle::R,
            5 => vk::ComponentSwizzle::G,
            6 => vk::ComponentSwizzle::B,
            _ => vk::ComponentSwizzle::A,
        };
        let comps = vk::ComponentMapping { r: sel(ts.dst_sel), g: sel(ts.dst_sel >> 3), b: sel(ts.dst_sel >> 6), a: sel(ts.dst_sel >> 9) };
        // (Its first level the T#'s LOD clamp's whole part (MIN_LOD, 4.8 fixed point) at least: a
        // streamed texture's levels not yet in memory are past it, as the GPU's sampling keeps.)
        let clamp = (ts.min_lod >> 8).min(levels - 1);
        let base = ts.base_level.max(clamp).min(levels - 1);
        let count = (ts.last_level.max(base) - base + 1).min(levels - base);
        let v = self.ex.image_view(img, vt, format, comps, base, count, first, count_layers, false)?;
        let class = native_class(format);
        let i = self.zero.take(false, class, 1).ok_or("the sampled heap's part is full")?;
        self.ex.heap_put_ordered(rdna::translate::native::HEAP_SAMPLED, i, v, vk::Sampler::null());
        tex.index.insert((*t, dim_code), i);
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
        let Reg { ex, zero, imgs, .. } = self;
        let imgs = imgs.as_deref_mut()?;
        let ts = crate::gpu::desc::Tsharp::decode(t);
        let array = matches!(view.dim, ImageDim::D2Array);
        if ts.base == 0 || !(matches!(view.dim, ImageDim::D2) || array) {
            return None;
        }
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
            let vkey = (ts.base, k.1, false, ts.dst_sel as u32 | 0x8000_0000, stencil as u32, class as u8, array, false);
            if !imgs.used.contains(&k) {
                imgs.used.push(k);
            }
            if let Some(&i) = imgs.views.get(&vkey) {
                return Some(i);
            }
            let (img, _, _) = imgs.targets.get(&k)?;
            if stencil && !matches!(img.desc.format, vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT | vk::Format::D16_UNORM_S8_UINT) {
                return None;
            }
            let (vt, layers) = if array { (vk::ImageViewType::TYPE_2D_ARRAY, img.desc.layers.max(1)) } else { (vk::ImageViewType::TYPE_2D, 1) };
            // (The T#'s channel selects, as the current renderer's stencil views take them: the
            // tiles' classification reads the stencil in G, `image_load ... dmask:0x2`.)
            let sel = |s: u16| match s & 7 {
                0 => vk::ComponentSwizzle::ZERO,
                1 => vk::ComponentSwizzle::ONE,
                4 => vk::ComponentSwizzle::R,
                5 => vk::ComponentSwizzle::G,
                6 => vk::ComponentSwizzle::B,
                _ => vk::ComponentSwizzle::A,
            };
            let comps = vk::ComponentMapping { r: sel(ts.dst_sel), g: sel(ts.dst_sel >> 3), b: sel(ts.dst_sel >> 6), a: sel(ts.dst_sel >> 9) };
            let made = if stencil { ex.stencil_view(img, vt, comps, 0, layers) } else { ex.depth_view(img, vt, comps, 0, layers) };
            let v = match made {
                Ok(v) => v,
                Err(e) => {
                    static N: AtomicU64 = AtomicU64::new(0);
                    if N.fetch_add(1, Relaxed) < 8 {
                        crate::warn!("half: frame builder: no {} view of the depth target at {:#x}: {e}", if stencil { "stencil" } else { "depth" }, ts.base);
                    }
                    return None;
                }
            };
            let i = zero.take(false, class, 1)?;
            ex.heap_put_ordered(rdna::translate::native::HEAP_SAMPLED, i, v, vk::Sampler::null());
            imgs.views.insert(vkey, i);
            DEPTH_VIEWS.fetch_add(1, Relaxed);
            return Some(i);
        }
        if view.depth {
            return None;
        }
        let mut fmt = crate::gpu::images::vk_format(ts.format)?;
        let name = format!("{fmt:?}");
        if crate::gpu::images::is_depth(fmt) || name.contains("BLOCK") {
            return None;
        }
        let class = native_class(fmt);
        if view.storage && name.contains("_SRGB") {
            fmt = vk::Format::from_raw(fmt.as_raw() - 6);
        }
        // (An address the engine reuses for passes' short-lived images holds several: the one of
        // this size and texel size, written last where several fit.)
        let tb = crate::gpu::images::texel_bytes(fmt);
        let last = imgs.written.get(&ts.base).copied();
        let key = match imgs.by_base.get(&ts.base).and_then(|ks| ks.iter().copied().filter(|k| k.2 == ts.width && k.3 == ts.height && !crate::gpu::images::is_depth(vk::Format::from_raw(k.1)) && crate::gpu::images::texel_bytes(vk::Format::from_raw(k.1)) == tb).max_by_key(|k| (Some(*k) == last, k.4))) {
            Some(k) => k,
            _ if !view.storage => return None,
            _ => {
                let levels = (ts.max_mip + 1).clamp(1, 16);
                let layers = if array { ts.depth.max(1) } else { 1 };
                let img = ex.make_image(&ImageDesc { format: fmt, width: ts.width, height: ts.height, layers, levels, ty3d: false, cube: false }).ok()?;
                let k = (ts.base, fmt.as_raw(), ts.width, ts.height, layers, levels);
                imgs.targets.insert(k, (img, fmt, Vec::new()));
                imgs.by_base.entry(ts.base).or_default().push(k);
                k
            }
        };
        if !imgs.used.contains(&key) {
            imgs.used.push(key);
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
                imgs.written.insert(ts.base, key);
            }
        }
        if view.storage {
            imgs.written.insert(ts.base, key);
        }
        let vkey = (ts.base, fmt.as_raw(), view.storage, ts.base_level, ts.last_level, class as u8, array, view.mips);
        if let Some(&i) = imgs.views.get(&vkey) {
            return Some(i);
        }
        let (img, _, _) = imgs.targets.get(&key)?;
        let have = img.desc.levels.max(1);
        let base = ts.base_level.min(have - 1);
        let count = if view.storage { 1 } else { (ts.last_level.max(ts.base_level) - ts.base_level + 1).min(have - base) };
        let (vt, layers) = if array { (vk::ImageViewType::TYPE_2D_ARRAY, img.desc.layers.max(1)) } else { (vk::ImageViewType::TYPE_2D, 1) };
        let sel = |s: u16| match s & 7 {
            0 => vk::ComponentSwizzle::ZERO,
            1 => vk::ComponentSwizzle::ONE,
            4 => vk::ComponentSwizzle::R,
            5 => vk::ComponentSwizzle::G,
            6 => vk::ComponentSwizzle::B,
            _ => vk::ComponentSwizzle::A,
        };
        let comps = if view.storage { vk::ComponentMapping::default() } else { vk::ComponentMapping { r: sel(ts.dst_sel), g: sel(ts.dst_sel >> 3), b: sel(ts.dst_sel >> 6), a: sel(ts.dst_sel >> 9) } };
        let n = if view.storage && view.mips { rdna::translate::MIP_VIEWS } else { 1 };
        let binding = if view.storage { rdna::translate::native::HEAP_STORAGE } else { rdna::translate::native::HEAP_SAMPLED };
        let mut made = Vec::new();
        for k in 0..n {
            let level = (base + k).min(have - 1);
            match ex.image_view(img, vt, fmt, comps, if view.storage { level } else { base }, count, 0, layers, view.storage) {
                Ok(v) => made.push(v),
                Err(e) => {
                    static N: AtomicU64 = AtomicU64::new(0);
                    if N.fetch_add(1, Relaxed) < 8 {
                        crate::warn!("half: frame builder: no {} view of the image at {:#x} as {fmt:?}: {e}", if view.storage { "storage" } else { "sampled" }, ts.base);
                    }
                    return None;
                }
            }
        }
        let i = zero.take(view.storage, class, n)?;
        for (k, v) in made.into_iter().enumerate() {
            ex.heap_put_ordered(binding, i + k as u32, v, vk::Sampler::null());
        }
        imgs.views.insert(vkey, i);
        GPU_VIEWS.fetch_add(1, Relaxed);
        Some(i)
    }
}

impl Registry for Reg<'_> {
    fn image(&mut self, t: &[u32; 8], view: View) -> Result<u32, String> {
        let (i, what) = if let Some(i) = self.gpu_image(t, view) {
            (i, "the GPU's image".to_string())
        } else {
            match self.texture(t, view) {
                Ok(i) => (i, "a texture".to_string()),
                Err(e) => {
                    TEX_COUNTS[3].fetch_add(1, Relaxed);
                    (self.zero_view(view), format!("zeros ({e})"))
                }
            }
        };
        if let Some(tr) = self.trace.as_deref_mut() {
            let ts = crate::gpu::desc::Tsharp::decode(t);
            tr.push((ts.base, view.storage, format!("{:#x} {}x{}x{} fmt {} type {} levels {} {:?}{}{}{} -> {i}: {what}", ts.base, ts.width, ts.height, ts.depth, ts.format, ts.ty, ts.max_mip + 1, view.dim, if view.storage { " storage" } else { "" }, if view.depth { " depth" } else { "" }, if view.mips { " mips" } else { "" })));
        }
        Ok(i)
    }
    fn sampler(&mut self, s: &[u32; 4], compare: bool) -> Result<u32, String> {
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
    fn walk(&mut self, queue: u32, s: &Snapshot, l: &List, depth: u32) {
        if depth > 4 {
            return;
        }
        let (mut regs, mut ds) = self.queues.remove(&queue).unwrap_or_default();
        let mut cur = l;
        let mut chains = 0;
        'lists: loop {
            for e in &cur.entries {
                let cmd = super::tape::apply(e, cur, &mut regs, &mut ds);
                match cmd {
                    Some(c @ (Command::Draw { .. } | Command::DrawIndirect { .. })) if self.drawing => self.draw(&regs, &ds, &c),
                    Some(Command::Dispatch { .. } | Command::DispatchIndirect { .. }) if self.drawing && !self.compute_now() => {
                        COUNTS[3].fetch_add(1, Relaxed);
                    }
                    Some(Command::Dispatch { groups, initiator }) if self.drawing => self.dispatch(&regs, Groups::Direct(groups), initiator),
                    Some(Command::DispatchIndirect { addr, initiator }) if self.drawing => {
                        self.upload(addr, 12);
                        self.dispatch(&regs, Groups::Indirect(addr), initiator);
                    }
                    Some(Command::ClearState) => shadow::clear_context(&mut regs),
                    // (The game's flushes, cache operations, label writes and waits: what was
                    // recorded before comes first, as the current renderer orders them.)
                    Some(Command::Effect { op, payload }) if self.drawing => {
                        self.ex.order();
                        self.effect(op, &payload);
                    }
                    // (The context stack, as the pre-walk keeps it: a pass's pushed and cleared
                    // registers come back when it pops them.)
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
                    // (The flip: the display buffer it shows, for the pictures.)
                    Some(Command::Private { op: 1, args }) if self.drawing => {
                        if let Some((b, _)) = args.get(1).and_then(|&i| crate::hle::libs::videoout::display_buffer(i as i32)) {
                            self.display = Some(b.addr);
                        }
                    }
                    // (The Agc branch, the buffer its compare picks, as the pre-walk takes it.)
                    Some(Command::Private { op: 8, args }) => {
                        if let Some((a, n)) = shadow::branch_pick(&args) {
                            if let Some(x) = s.list(a, n) {
                                self.queues.insert(queue, (std::mem::take(&mut regs), ds));
                                self.walk(queue, s, x, depth + 1);
                                let (r, d) = self.queues.remove(&queue).unwrap_or_default();
                                regs = r;
                                ds = d;
                            }
                        }
                    }
                    Some(Command::Call { addr, dwords, chain }) => match s.list(addr, dwords) {
                        Some(x) if chain && chains < 65536 => {
                            chains += 1;
                            cur = x;
                            continue 'lists;
                        }
                        Some(x) => {
                            self.queues.insert(queue, (std::mem::take(&mut regs), ds));
                            self.walk(queue, s, x, depth + 1);
                            let (r, d) = self.queues.remove(&queue).unwrap_or_default();
                            regs = r;
                            ds = d;
                        }
                        None => {}
                    },
                    _ => {}
                }
            }
            break;
        }
        self.queues.insert(queue, (regs, ds));
    }

    fn stage(&mut self, kind: u8, regs: &Regs) -> Option<(&'static Prog, &'static Writer<'static>, u64, Vec<u32>)> {
        let (pgm, rsrc2_reg, user_reg, user_max) = shadow::stage_regs(kind);
        let lo = regs.get(Space::Sh, pgm) as u64;
        let hi = regs.get(Space::Sh, pgm + 1) as u64;
        let addr = (lo | ((hi & 0xFF) << 32)) << 8;
        if addr == 0 {
            return None;
        }
        let nuser = shadow::user_count(kind, regs.get(Space::Sh, rsrc2_reg));
        let user: Vec<u32> = (0..(nuser as usize).min(user_max).min(32)).map(|k| regs.get(Space::Sh, user_reg + k as u32)).collect();
        let e = self.progs.entry((addr, kind, nuser)).or_insert_with(|| match shadow::read_and_make(kind, addr, nuser) {
            Ok((p, _)) => Some(shadow::keep(Box::new(p))),
            Err(e) => {
                static N: AtomicU64 = AtomicU64::new(0);
                if N.fetch_add(1, Relaxed) < 8 {
                    crate::warn!("half: frame builder: no program for kind {kind} at {addr:#x}: {e}");
                }
                None
            }
        });
        e.map(|(p, w)| (p, w, addr, user))
    }

    /// Copies guest [addr, addr+n) to the card's window of it, as it stands now: whole 64 KiB
    /// pieces, each once a frame (a piece not readable whole, only the part asked for).
    fn upload(&mut self, addr: u64, n: u64) {
        const CH: u64 = 64 << 10;
        let n = n.min(256 << 20);
        if n == 0 {
            return;
        }
        let end = addr + n;
        let mut c = addr & !(CH - 1);
        let mut batch: Vec<(u64, &[u8])> = Vec::new();
        while c < end {
            // (A piece the GPU wrote, the CPU's content unchanged since: the GPU's kept.)
            if !self.uploaded.contains(&c) {
                if let Some(&h) = self.gpu_written.get(&c) {
                    if crate::gpu::cp::guest_readable(c, CH) && piece_hash(unsafe { std::slice::from_raw_parts(c as *const u8, CH as usize) }) == h {
                        self.uploaded.insert(c);
                        KEPT.fetch_add(1, Relaxed);
                    } else {
                        self.gpu_written.remove(&c);
                    }
                }
            }
            if !self.uploaded.contains(&c) {
                if crate::gpu::cp::guest_readable(c, CH) {
                    batch.push((c, unsafe { std::slice::from_raw_parts(c as *const u8, CH as usize) }));
                    self.uploaded.insert(c);
                    COUNTS[4].fetch_add(CH, Relaxed);
                } else {
                    let (a, b) = (c.max(addr), (c + CH).min(end));
                    if crate::gpu::cp::guest_readable(a, b - a) {
                        batch.push((a, unsafe { std::slice::from_raw_parts(a as *const u8, (b - a) as usize) }));
                        COUNTS[4].fetch_add(b - a, Relaxed);
                    }
                }
            }
            if batch.len() >= 64 {
                let _ = self.ex.upload_many(&batch);
                batch.clear();
            }
            c += CH;
        }
        if !batch.is_empty() {
            let _ = self.ex.upload_many(&batch);
        }
    }

    /// The program's record written (its images given heap indices, its buffers' memory on the
    /// card) and the classes of the images it binds.
    fn record(&mut self, p: &'static Prog, w: &'static Writer<'static>, code: u64, user: &[u32]) -> Option<(Vec<u32>, Vec<(usize, rdna::translate::NumClass)>)> {
        let mut rec = vec![0u32; w.dwords()];
        let whole = (trace_progs().contains(&p.hash) || std::mem::take(&mut self.force_trace)) && !self.traced.contains(&p.hash);
        let tracing = (!trace_bases().is_empty() || whole) && !self.traced.contains(&p.hash);
        let mut trace = Vec::new();
        let r = {
            let mut reg = Reg { ex: &mut self.ex, zero: &mut self.zero, tex: Some(&mut self.tex), imgs: Some(&mut self.imgs), trace: tracing.then_some(&mut trace) };
            w.write(user, code, &mut Guest, &mut reg, &mut rec)
        };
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
            for (r, base, size) in w.buffer_ranges(user, code, &mut Guest) {
                let res = p.plan.resources.get(r);
                let written = res.is_some_and(|x| x.written);
                crate::info!("half: frame builder: trace:   resource {r} {:?} at {base:#x}+{size:#x}{}", res.map(|x| x.kind), if written { " written" } else { "" });
                if written {
                    self.readback.push((p.hash, r, base));
                }
            }
        } else if tracing && trace.iter().any(|(b, _, _)| trace_bases().contains(b)) {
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
        for (_, base, size) in w.buffer_ranges(user, code, &mut Guest) {
            // (Its pages claimed whole, the CPU's readable or not: a write through a device address
            // into a page never claimed faults, as GPU-only memory, a target's metadata, has none
            // uploaded.)
            let (m, g) = (&mut self.ex.mirror, &self.ex.gpu);
            if size > 0 && m.contains(base, 4) {
                let n = size.min(256 << 20).min(m.base + m.size - base);
                let _ = m.claim(g, base, n);
            }
            self.upload(base, size);
        }
        for (_, addr, dwords) in w.load_sources(user, code, &mut Guest) {
            self.upload(addr, 4 * dwords as u64);
        }
        // (`DS_HALF_DRAW_TRACE`: a buffer of its covering a traced address, named once a frame.)
        if !trace_bases().is_empty() {
            for (r, base, size) in w.buffer_ranges(user, code, &mut Guest) {
                if let Some(&t) = trace_bases().iter().find(|&&t| t >= base && t < base + size.max(4)) {
                    if self.traced_buffers.insert((p.hash, r)) {
                        crate::info!("half: frame builder: trace: frame {} program {:016x} at {code:#x}: resource {r} {:?} at {base:#x}+{size:#x} covers {t:#x}{}", self.frame + 1, p.hash, p.plan.resources.get(r).map(|x| x.kind), if p.plan.resources.get(r).is_some_and(|x| x.written) { ", written" } else { ", read" });
                    }
                }
            }
        }
        // (The pieces its written buffers cover: the GPU's from now on, `gpu_written`.)
        for (r, base, size) in w.buffer_ranges(user, code, &mut Guest) {
            if size == 0 || !p.plan.resources.get(r).is_some_and(|x| x.written) {
                continue;
            }
            const CH: u64 = 64 << 10;
            let end = base + size.min(256 << 20);
            let mut c = base & !(CH - 1);
            while c < end {
                if !self.gpu_written.contains_key(&c) && crate::gpu::cp::guest_readable(c, CH) {
                    let h = piece_hash(unsafe { std::slice::from_raw_parts(c as *const u8, CH as usize) });
                    self.gpu_written.insert(c, h);
                }
                c += CH;
            }
        }
        let classes = classes_of(&p.layout, &rec);
        self.ex.place(w, &p.plan, &mut rec).ok()?;
        Some((rec, classes))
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
                let layers = if need > 1 { need.next_power_of_two().min(2048) } else { 1 };
                let levels = key.levels.max(mip + 1).max(1);
                let d = ImageDesc { format: key.format, width: key.width.max(1), height: key.height.max(1), layers, levels, ty3d: key.ty3d, cube: key.cube };
                match self.ex.make_image(&d) {
                    Ok(img) => {
                        let id = (key.base, key.format.as_raw(), key.width, key.height, layers, levels);
                        self.imgs.targets.insert(id, (img, key.format, Vec::new()));
                        self.imgs.by_base.entry(key.base).or_default().push(id);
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
        if !self.imgs.used.contains(&id) {
            self.imgs.used.push(id);
        }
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
        self.imgs.written.insert(key.base, id);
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
        use ::native::pm4::op as o;
        let w = |k: usize| p.get(k).copied().unwrap_or(0);
        let a64 = |lo: u32, hi: u32| lo as u64 | (hi as u64) << 32;
        *self.effects.entry(op).or_insert(0) += 1;
        let mut wrote: Option<(u64, u64)> = None;
        match op {
            o::RELEASE_MEM => {
                let data_sel = (w(1) >> 29) & 7;
                let a = a64(w(2) & !3, w(3));
                let data = a64(w(4), w(5));
                let vals: Vec<u32> = match data_sel {
                    1 => vec![data as u32],
                    2 => vec![data as u32, (data >> 32) as u32],
                    _ => Vec::new(),
                };
                if !vals.is_empty() {
                    self.upload(a & !0xFFFF, 4);
                    if self.ex.write(a, &vals).is_ok() {
                        wrote = Some((a, 4 * vals.len() as u64));
                    }
                }
            }
            o::WRITE_DATA => {
                let c = w(0);
                let dst = (c >> 8) & 0xF;
                let no_incr = (c >> 16) & 1 != 0;
                if matches!(dst, 1 | 2 | 5) && p.len() > 3 {
                    let vals = if no_incr { vec![*p.last().unwrap()] } else { p[3..].to_vec() };
                    let a = a64(w(1), w(2));
                    self.upload(a, 4 * vals.len() as u64);
                    if self.ex.write(a, &vals).is_ok() {
                        wrote = Some((a, 4 * vals.len() as u64));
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
                    self.upload(dst, bytes);
                    if self.ex.fill(dst, bytes, src as u32).is_ok() {
                        wrote = Some((dst, bytes));
                    }
                } else if matches!(src_sel, 0 | 3) && !sas && self.ex.mirror.contains(src, bytes) && bytes <= 32 << 20 {
                    self.upload(src, bytes);
                    self.upload(dst, bytes);
                    if self.ex.copy(src, dst, bytes).is_ok() {
                        wrote = Some((dst, bytes));
                    }
                } else {
                    *self.effects.entry(0x1_0000 | op).or_insert(0) += 1;
                }
            }
            _ => {}
        }
        if let Some((a, n)) = wrote {
            // (The GPU's from now on, `gpu_written`; and named when it covers a traced range.)
            const CH: u64 = 64 << 10;
            let mut c = a & !(CH - 1);
            while c < a + n.min(256 << 20) {
                if !self.gpu_written.contains_key(&c) && crate::gpu::cp::guest_readable(c, CH) {
                    let h = piece_hash(unsafe { std::slice::from_raw_parts(c as *const u8, CH as usize) });
                    self.gpu_written.insert(c, h);
                }
                c += CH;
            }
            if trace_bases().iter().any(|&b| b <= a + n && a < b + (64 << 10)) {
                crate::info!("half: frame builder: trace: frame {}: effect {op:#x} wrote {a:#x}+{n:#x}", self.frame + 1);
            }
        }
    }

    /// The engine's GPU copies recorded before this submission, laid over the memory on the card
    /// (the pieces they fall in first, so that no later upload of this frame covers them).
    fn lay_copies(&mut self, copies: &[(u64, Vec<u8>)]) {
        if self.compute_now() {
            return;
        }
        for (dst, bytes) in copies {
            self.upload(*dst, bytes.len() as u64);
            if self.ex.upload_many(&[(*dst, &bytes[..])]).is_ok() {
                COPIED.fetch_add(bytes.len() as u64, Relaxed);
            }
        }
    }

    fn compute_now(&self) -> bool {
        compute_from().is_some_and(|n| self.frame + 1 >= n)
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
            self.cpipes.insert(key, made);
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
            self.pipes.insert(key, made);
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
            self.cpipes.insert(key, made);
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
            self.pipes.insert(key, made);
        }
        if ng + nc > 0 {
            crate::info!("half: frame builder: {ng} graphics and {nc} compute pipelines built after the frame in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
    }

    fn dispatch(&mut self, regs: &Regs, groups: Groups, initiator: u32) {
        let Some((p, w, code, user)) = self.stage(0, regs) else {
            LEFT[0].fetch_add(1, Relaxed);
            COUNTS[3].fetch_add(1, Relaxed);
            return;
        };
        let wave64 = initiator & (1 << 15) == 0;
        let local = shadow::dispatch_local(regs);
        let rsrc2 = regs.get(Space::Sh, 0x213);
        if self.lost {
            return;
        }
        // (Its record first: the classes of the images it binds choose the pipeline's variant.)
        let Some((rec, classes)) = self.record(p, w, code, &user) else {
            LEFT[3].fetch_add(1, Relaxed);
            COUNTS[3].fetch_add(1, Relaxed);
            return;
        };
        let key = (p.hash, wave64 as u64 | (local[0] as u64) << 1 | (local[1] as u64) << 17 | (local[2] as u64) << 33, rsrc2, classes_hash(&classes));
        let traced = self.traced.contains(&p.hash);
        if !self.cpipes.contains_key(&key) {
            if !self.todo_c.iter().any(|t| t.0 == key) {
                let spec = ::native::exec::unmarked(&super::exec::cs_spec(p, wave64, local, rsrc2, &classes, false, self.ex.gpu.partitioned));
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
        let Some(Some(pipe)) = self.cpipes.get(&key) else {
            LEFT[2].fetch_add(1, Relaxed);
            COUNTS[3].fetch_add(1, Relaxed);
            return;
        };
        let pipe: *const Pipe = pipe;
        // SAFETY: the pipeline stays in `cpipes` while the dispatch is recorded.
        match self.ex.dispatch(unsafe { &*pipe }, &rec, groups) {
            Ok(()) => {
                COUNTS[5].fetch_add(1, Relaxed);
                self.check(|| format!("cs {:016x} groups {groups:?}", p.hash));
            }
            Err(e) => {
                static N: AtomicU64 = AtomicU64::new(0);
                if N.fetch_add(1, Relaxed) < 8 {
                    crate::warn!("half: frame builder: a dispatch not recorded: {e}");
                }
                COUNTS[3].fetch_add(1, Relaxed);
            }
        }
    }

    fn draw(&mut self, regs: &Regs, ds: &DrawState, cmd: &Command) {
        let Some((vs, vw, vcode, vuser)) = self.stage(2, regs) else {
            LEFT[0].fetch_add(1, Relaxed);
            COUNTS[2].fetch_add(1, Relaxed);
            return;
        };
        let ps = self.stage(1, regs);
        let writes = vs.writes || ps.as_ref().is_some_and(|p| p.0.writes);
        let plan = match super::draws::plan(regs, ds, cmd, ps.as_ref().map(|p| p.0.mrt), writes) {
            Ok(p) => p,
            Err(_) => {
                LEFT[1].fetch_add(1, Relaxed);
                COUNTS[2].fetch_add(1, Relaxed);
                return;
            }
        };
        // (Diagnosis: the colour registers of draws with a pixel program and no colour target.)
        if ps.is_some() && plan.colors.iter().all(|c| c.is_none()) {
            let r = |byte: u32| regs.get(Space::Context, (byte - 0x28000) / 4);
            let t = (r(0x28808), r(0x28238), r(0x2823C), r(0x28714), ps.as_ref().map_or(0, |p| p.0.mrt), r(0x28C60 + 0x10));
            static SEEN: Mutex<Vec<(u32, u32, u32, u32, u32, u32)>> = Mutex::new(Vec::new());
            let mut g = SEEN.lock();
            if g.len() < 12 && !g.contains(&t) {
                g.push(t);
                crate::info!("half: frame builder: a draw with a pixel program and no colour target: CB_COLOR_CONTROL {:08x} CB_TARGET_MASK {:08x} CB_SHADER_MASK {:08x} SPI_SHADER_COL_FORMAT {:08x} exports {:x} CB_COLOR0_INFO {:08x}", t.0, t.1, t.2, t.3, t.4, t.5);
            }
        }
        // Its targets (the slices of one address the draw writes: that image's layers at least).
        let need = |base: u64| plan.colors.iter().flatten().filter(|c| c.key.base == base).map(|c| c.slice + 1).max().unwrap_or(1);
        let mut colors = [None; 8];
        for (i, c) in plan.colors.iter().enumerate() {
            if let Some(s) = c {
                colors[i] = self.target(&s.key, s.mip, s.slice, need(s.key.base));
            }
        }
        let depth = plan.depth.as_ref().and_then(|(s, w)| self.target(&s.key, s.mip, s.slice, s.slice + 1).map(|v| (v, *w)));
        if let Some((s, _)) = plan.depth.as_ref().filter(|(s, _)| s.stencil != 0) {
            let id = self.imgs.by_base.get(&s.key.base).and_then(|ks| ks.iter().copied().filter(|k| k.1 == s.key.format.as_raw() && k.2 == s.key.width && k.3 == s.key.height).max_by_key(|k| k.4));
            if let Some(id) = id {
                self.imgs.stencil_of.insert(s.stencil, id);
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
        let targets = Targets { colors, depth, extent: plan.extent, ds_clear };
        // (Diagnosis: a draw into the traced address's colour target, its whole target list.)
        if let Some(&t) = trace_bases().first() {
            if plan.colors.iter().flatten().any(|c| c.key.base == t) {
                static N: AtomicU64 = AtomicU64::new(0);
                if N.fetch_add(1, Relaxed) < 6 {
                    let list: Vec<String> = plan.colors.iter().enumerate().filter_map(|(i, c)| c.as_ref().map(|c| format!("MRT{i} {:#x} {:?} {}x{}x{} slice {} mip {} mask {:x}", c.key.base, c.key.format, c.key.width, c.key.height, c.key.layers, c.slice, c.mip, plan.desc.masks[i]))).collect();
                    crate::info!("half: frame builder: trace: a draw into {t:#x}: exports {:x}, {list:?}, ps state {:?}", ps.as_ref().map_or(0, |p| p.0.mrt), plan.ps);
                }
            }
        }
        // (Diagnosis: the draws into colour targets, by their first target and depth state.)
        if let Some(c) = plan.colors.iter().flatten().next() {
            let d = &plan.dynamic;
            let k = (c.key.base, c.key.format.as_raw(), plan.depth.as_ref().map_or(0, |(s, _)| s.key.base), plan.depth.as_ref().map_or(0, |(s, _)| s.key.format.as_raw()), d.z_test, d.z_write, d.z_op.as_raw(), plan.desc.masks[0], plan.ds_clear.is_some());
            let mut g = COLOUR_DRAWS.lock();
            *g.entry(k).or_insert(0) += 1;
        }
        if self.lost {
            return;
        }
        // Its records, and the memory they name on the card (first: the classes of the images
        // they bind choose the pipeline's variant).
        let Some((vrec, vclasses)) = self.record(vs, vw, vcode, &vuser) else {
            LEFT[3].fetch_add(1, Relaxed);
            COUNTS[2].fetch_add(1, Relaxed);
            return;
        };
        // (`DS_HALF_DRAW_TRACE`: a draw into a traced address's colour target, its pixel program's
        // record traced whole, once a frame.)
        self.force_trace = trace_bases().iter().any(|t| plan.colors.iter().flatten().any(|c| c.key.base == *t));
        let (prec, pclasses) = match &ps {
            Some((p, w, code, user)) => match self.record(p, w, *code, user) {
                Some((r, c)) => (Some(r), c),
                None => {
                    LEFT[3].fetch_add(1, Relaxed);
                    COUNTS[2].fetch_add(1, Relaxed);
                    return;
                }
            },
            None => (None, Vec::new()),
        };
        self.force_trace = false;
        // Its pipeline.
        let (vspec, pspec) = super::exec::gfx_specs_of(vs, ps.as_ref().map(|p| p.0), &vclasses, &pclasses, &plan.ps, plan.vs_wave64, plan.base_instance, false, self.ex.gpu.partitioned);
        // (No written-bit map on this executor: its stores mark nothing.)
        let (vspec, pspec) = (::native::exec::unmarked(&vspec), pspec.map(|p| ::native::exec::unmarked(&p)));
        let dkey = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            format!("{:?}{:?}{:?}", plan.desc, vspec, pspec).hash(&mut h);
            h.finish()
        };
        let pkey = (vs.hash, ps.as_ref().map_or(0, |p| p.0.hash), dkey);
        if !self.pipes.contains_key(&pkey) {
            if !self.todo_g.iter().any(|t| t.0 == pkey) {
                self.todo_g.push((pkey, vs, ps.as_ref().map(|p| p.0), vspec, pspec, plan.desc));
            }
            LATER.fetch_add(1, Relaxed);
            return;
        }
        if let Some((a, n)) = plan.indices {
            self.upload(a, n);
        }
        for &(a, n) in &plan.reads {
            self.upload(a, n);
        }
        let Some(Some(pipe)) = self.pipes.get(&pkey) else {
            LEFT[2].fetch_add(1, Relaxed);
            COUNTS[2].fetch_add(1, Relaxed);
            return;
        };
        let pipe: *const GfxPipe = pipe;
        // SAFETY: the pipeline stays in `pipes` while the draw is recorded.
        // (Diagnosis, `DS_HALF_DRAW_EQUAL_GE=1`: the material pass's EQUAL depth test made
        // greater-or-equal, to tell depths that differ slightly from writes that never happen.)
        let mut dynamic = plan.dynamic;
        if equal_ge() && dynamic.z_test && !dynamic.z_write && dynamic.z_op == vk::CompareOp::EQUAL {
            dynamic.z_op = vk::CompareOp::GREATER_OR_EQUAL;
        }
        match self.ex.draw(unsafe { &*pipe }, &vrec, prec.as_deref(), &targets, &dynamic, plan.args) {
            Ok(()) => {
                COUNTS[1].fetch_add(1, Relaxed);
                let ph = ps.as_ref().map_or(0, |p| p.0.hash);
                self.check(|| format!("vs {:016x} ps {ph:016x} {:?}", vs.hash, plan.args));
            }
            Err(e) => {
                static N: AtomicU64 = AtomicU64::new(0);
                if N.fetch_add(1, Relaxed) < 8 {
                    crate::warn!("half: frame builder: a draw not recorded: {e}");
                }
                COUNTS[2].fetch_add(1, Relaxed);
            }
        }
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
        }
        for (k, id) in used.iter().enumerate().take(64) {
            let Some((img, fmt, _)) = self.imgs.targets.get(id) else { continue };
            let (w, h) = (id.2, id.3);
            let bpp: u64 = match *fmt {
                vk::Format::D32_SFLOAT_S8_UINT => 4,
                vk::Format::D32_SFLOAT | vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB | vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::B10G11R11_UFLOAT_PACK32 | vk::Format::R32_SFLOAT | vk::Format::R32_UINT | vk::Format::R16G16_SFLOAT | vk::Format::R16G16_UNORM => 4,
                vk::Format::R16G16B16A16_SFLOAT => 8,
                vk::Format::R16_SFLOAT | vk::Format::R16_UNORM => 2,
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
                vk::Format::R32_SFLOAT | vk::Format::R32_UINT | vk::Format::R16_SFLOAT | vk::Format::R16_UNORM | vk::Format::R8_UNORM | vk::Format::R16G16_SFLOAT | vk::Format::R16G16_UNORM => {
                    // (One channel as grey, its range stretched to the frame's own.)
                    let v: Vec<f32> = match *fmt {
                        vk::Format::R32_SFLOAT => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
                        vk::Format::R32_UINT => raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32).collect(),
                        vk::Format::R16_SFLOAT => raw.chunks_exact(2).map(|c| super::exec::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
                        vk::Format::R16G16_SFLOAT => raw.chunks_exact(4).map(|c| super::exec::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
                        vk::Format::R16_UNORM => raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as f32).collect(),
                        vk::Format::R16G16_UNORM => raw.chunks_exact(4).map(|c| u16::from_le_bytes([c[0], c[1]]) as f32).collect(),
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
