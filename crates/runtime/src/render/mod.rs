//! The renderer (docs/native/PLAN.md section 3), the game's own parts. The general parts are the `gpu` layer (`gpulayer` here, the
//! Colossus port's), `agc` (the PS5 library's work and the game's addresses as the card sees them) and `rdna` (the translator, in its
//! `Spec::numbers` form).
//!
//! - [`memory`]: the game's GPU memory imported where it lies as the system maps it, and the page
//!   table translated programs read it through (`agc::space`).
//! - [`made`], [`files`]: the engine's makers of textures, taken over; [`drain`]: its one routine that wrote commands past the library.
//! - [`textures`]: the engine's textures as images, numbered in their descriptors by the makers
//!   (`agc::images`), their pixels detiled and uploaded where they arrive.
//! - [`makers`]: the other functions of the game that form texture and sampler descriptors, and its
//!   clears of targets.
//! - [`buffers`]: the engine's buffers that only the card uses, in the card's own memory.
//! - [`pixels`]: the memory of its textures, whose pixels are in the images.
//! - [`results`]: what the card works out for the processor within a frame.
//! - [`pool`]: how much of the card's memory its textures may take.
//! - [`rays`]: the rays it casts for the processor, read only once it has answered.
//! - [`statics`]: which objects of the static world each view sees, worked out on the processor.
//! - [`particles`]: at which size the engine draws them, by the card's real times.
//! - [`between`]: pictures between the engine's frames.
//! - [`watching`]: test runs watch their own pictures for what flashes, pops or stays behind.

pub mod ahead;
pub mod between;
pub mod book;
pub mod buffers;
pub mod chosen;
pub mod contexts;
pub mod drain;
pub mod eyes;
pub mod files;
pub mod generate;
pub mod heat;
pub mod helpers;
#[cfg(windows)]
pub mod lost;
#[cfg(windows)]
mod room;
pub mod made;
pub mod makers;
pub mod memory;
pub mod needs;
pub mod outside;
pub mod particles;
pub mod pixelform;
pub mod pixels;
pub mod pool;
pub mod present;
pub mod probes;
pub mod rays;
pub mod registers;
pub mod results;
pub mod seen;
pub mod statics;
pub mod swizzle_tables;
pub mod textures;
pub mod tiling;
pub mod upscale;
pub mod watching;

use std::sync::OnceLock;

/// The game's functions the renderer takes over (`own::all`).
pub fn tables() -> Vec<crate::own::Replace> {
    let mut t = made::table();
    t.extend(drain::table());
    t.extend(files::table());
    t.extend(probes::table());
    t.extend(makers::table());
    t.extend(buffers::table());
    t.extend(contexts::table());
    t.extend(statics::rows());
    t.extend(registers::table());
    if !memory::import_all() {
        t.extend(pixels::table());
    }
    t
}

/// Single calls of the game's that come here (`own::all_calls`).
pub fn calls() -> Vec<crate::own::Call> {
    let mut l = pixels::calls();
    l.extend(crate::filemap::calls());
    l.extend(buffers::calls());
    l.extend(results::calls());
    l.extend(rays::calls());
    l.extend(particles::calls());
    l.extend(memory::calls());
    l
}

/// Where the programs and pipelines made for this card and driver are kept. (`DS_NATIVE_CACHE_DIR=<folder>`: another one, under the
/// port's cache folder unless it is a whole path.)
pub fn cache() -> std::path::PathBuf {
    let base = crate::paths().cache.clone();
    match std::env::var_os("DS_NATIVE_CACHE_DIR").filter(|d| !d.is_empty()).map(std::path::PathBuf::from) {
        Some(d) if d.is_absolute() => d,
        Some(d) => base.join(d),
        None => crate::paths().shaders().join("made"),
    }
}

struct Parts {
    gpu: &'static gpulayer::Gpu,
    space: agc::space::Space,
    images: agc::images::Images,
    samplers: agc::samplers::Samplers,
}

static PARTS: OnceLock<Parts> = OnceLock::new();
/// The submissions' builder (`agc::build`), started by `init`.
static BUILDER: OnceLock<std::sync::Arc<agc::build::Builder>> = OnceLock::new();

/// What the game's side gives the builder: its memory, the display's flips, the library's defaults.
struct GameHost;

/// The nanoseconds the card has worked so far, on the engine's frames and on pictures between them.
pub fn worked() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    BUILDER.get().map_or(0, |b| b.counts.card.load(Relaxed) + b.counts.between.load(Relaxed))
}

/// Memory the system has left now, in MiB: of the PC's own, and of what it can still promise.
pub fn memory_left() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain numbers, zero in all of them is one of its values.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: as large as it says.
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 { 0 } else { m.ullAvailPhys.min(m.ullAvailPageFile) >> 20 }
}

/// What the PC has left of its own memory now, in MiB, and what it had when this was asked first (as the program began): the plainest word of how much of it the game takes, other programs aside.
pub fn pc_left() -> (u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    static FIRST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    // SAFETY: plain numbers, zero in all of them is one of its values.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: as large as it says.
    let now = if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 { 0 } else { m.ullAvailPhys >> 20 };
    (now, *FIRST.get_or_init(|| now))
}

/// The last flip's picture went to the window.
static DREW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

impl agc::build::Host for GameHost {
    fn read(&self, addr: u64, out: &mut [u32]) -> bool {
        let n = 4 * out.len() as u64;
        if n == 0 {
            return true;
        }
        if addr & 3 != 0 || !crate::mem::readable(addr, n) {
            return false;
        }
        if buffers::is_ours(addr) || buffers::is_ours(addr + n - 4) {
            return buffers::read(addr, out);
        }
        // SAFETY: readable memory of the game's; its words its own to change meanwhile.
        unsafe { std::ptr::copy_nonoverlapping(addr as *const u32, out.as_mut_ptr(), out.len()) };
        true
    }
    fn steady(&self, addr: u64) -> Option<u64> {
        buffers::steady(addr)
    }
    fn changes(&self) -> u64 {
        buffers::changes()
    }
    fn room(&self, w: &[u32]) -> bool {
        present::room(w[1] as i32)
    }
    fn flip(&self, w: &[u32]) -> Option<agc::build::Flip> {
        // (The library's words: handle, index, mode, argument low, high.)
        let (handle, index) = (w.first().copied()? as i32, w.get(1).copied()? as i32);
        let arg = w.get(3).copied().unwrap_or(0) as u64 | (w.get(4).copied().unwrap_or(0) as u64) << 32;
        // (The flip carries its picture's number: 0, none in the window.)
        let (shown, number) = present::draw(index).unzip();
        DREW.store(number.is_some(), std::sync::atomic::Ordering::Relaxed);
        between::flipped(index, number.unwrap_or(0));
        upscale::follow();
        // (The engine's lists of commands lie in the frame allocators' blocks, those that have a copy on the card.)
        agc::tape::frame_over(&space().map_or(Vec::new(), |s| s.twins()));
        let ticket = match crate::hle::libs::videoout::reserve_flip(handle, index, arg as i64, number.unwrap_or(0)) {
            Ok(t) => t,
            Err(e) => {
                crate::warn!("render: a flip of buffer {index} (handle {handle}) refused by the display: {e:#x}");
                // (What was drawn goes out with the next frame's: no ticket has this number.)
                u64::MAX
            }
        };
        Some(agc::build::Flip { ticket, shown })
    }
    fn flip_done(&self, ticket: u64) {
        // (u64::MAX: a flip the display refused.)
        if ticket & between::TICKET != 0 && ticket != u64::MAX {
            return between::done(ticket);
        }
        crate::latency::done(ticket);
        crate::hle::libs::videoout::commit_flip(ticket);
    }
    fn flipped(&self, frame: u64, ticket: u64) {
        if DREW.load(std::sync::atomic::Ordering::Relaxed) {
            present::of(frame);
        }
        crate::latency::flipped(frame, ticket);
    }
    fn between(&self) -> bool {
        shown_by();
        between::next()
    }
    fn repeats(&self, queue: u32, regs: &agc::regs::Regs, op: agc::tape::Op, words: &[u32], late: bool, next: &dyn Fn() -> Option<u64>) -> agc::build::Again {
        between::repeats(queue, regs, op, words, late, next)
    }
    fn apart(&self, _queue: u32, regs: &agc::regs::Regs, op: agc::tape::Op, _words: &[u32], tag: u64) -> bool {
        between::apart(regs, op, tag)
    }
    fn looks(&self) -> bool {
        crate::turn::hangs()
    }
    fn looked_at(&self, regs: &agc::regs::Regs, op: agc::tape::Op, words: &[u32], tag: u64) -> bool {
        between::looked_at(regs, op, words, tag)
    }
    fn looked_through(&self, tag: u64) {
        between::looked_through(tag)
    }
    fn notes(&self) -> Option<[u32; rdna::translate::notes::WORDS as usize]> {
        between::notes()
    }
    fn watches(&self, program: u64) -> bool {
        between::watches(program)
    }
    fn watched(&self, _queue: u32, regs: &agc::regs::Regs) {
        between::watched(regs)
    }
    fn mark(&self, queue: u32) -> u64 {
        between::mark(queue)
    }
    fn pictures(&self, tag: u64) -> usize {
        between::pictures(tag)
    }
    fn made(&self, waited: std::time::Duration, next: [bool; 2]) -> Option<Vec<agc::build::Picture>> {
        between::made(waited, next)
    }
    fn second(&self) -> bool {
        between::figures()
    }
    fn patience(&self) -> std::time::Duration {
        between::patience()
    }
    fn early(&self, queue: u32, runs: &[agc::build::Run]) -> bool {
        between::early(queue, runs)
    }
    fn before(&self, queue: u32, on: gpulayer::Queue) -> Option<agc::build::Behind> {
        between::before(queue, on)
    }
    fn follows(&self, program: u64) -> bool {
        upscale::follows(program)
    }
    fn put_together(&self, ticket: u64, pieces: usize, views: usize, strange: usize) {
        between::put_together(ticket, pieces, views, strange)
    }
    fn ends_frame(&self, addr: u64) -> bool {
        between::ends_frame(addr)
    }
    fn stamp(&self, addr: u64) -> Option<u32> {
        particles::stamp(addr)
    }
    fn stamped(&self, which: u32, ns: u64) {
        particles::stamped(which, ns);
    }
    fn wraps(&self, pixel: u64) -> bool {
        upscale::wraps(pixel)
    }
    fn counts(&self, addr: u64) -> Option<(u64, u64)> {
        buffers::counts(addr)
    }
    fn around(&self, regs: &agc::regs::Regs, op: agc::tape::Op, words: &[u32]) -> Option<agc::build::Around> {
        upscale::around(regs, op, words)
    }
    fn behind(&self, regs: &agc::regs::Regs, tag: u64, drawn: &[(u64, u64)]) -> Option<agc::build::Behind> {
        upscale::behind(regs, tag, drawn)
    }
    fn buffer_busy(&self, w: &[u32]) -> bool {
        w.len() >= 2 && crate::hle::libs::videoout::buffer_busy(w[0] as i32, w[1] as i32)
    }
    fn cleared(&self) -> Vec<(u32, u32)> {
        // (The context registers' defaults the library reports, as the cleared state.)
        crate::hle::libs::agc_defaults::PUBLIC.iter().filter(|d| matches!(d.table(), 0 | 3)).flat_map(|d| d.regs.iter().copied()).collect()
    }
    fn say(&self, level: u8, text: &str) {
        match level {
            0 => crate::info!("{text}"),
            1 => crate::warn!("{text}"),
            _ => crate::error!("{text}"),
        }
    }
    fn readable_dwords(&self, addr: u64) -> usize {
        if buffers::is_ours(addr) {
            return ((buffers::lent_upto(addr) - addr) / 4) as usize;
        }
        match crate::mem::readable_span(addr) {
            Some((_, e)) if e > addr => ((e - addr) / 4) as usize,
            _ => 0,
        }
    }
    fn start_instance(&self, program: u64) -> Option<u32> {
        crate::hle::libs::agc::instance_offset_slot(program)
    }
    fn switch(&self, name: &str) -> bool {
        // (`DS_RENDER_RECT=0` and `DS_RENDER_ATTACHLESS=0` turn those off, on since the card's hang was found,
        // 2026-12-21; `DS_RENDER_SPLIT=1` turns that on.)
        let v = std::env::var(format!("DS_RENDER_{}", name.to_ascii_uppercase())).ok();
        match name {
            "rect" | "attachless" => v.as_deref() != Some("0"),
            _ => v.as_deref() == Some("1"),
        }
    }
    fn on_a_frame(&self) {
        crate::thread::on_a_frame();
    }
    fn crew(&self) -> Option<usize> {
        // (`DS_RENDER_CREW=<n>`: so many threads record beside the builder's; 0: its own does.)
        std::env::var("DS_RENDER_CREW").ok().and_then(|v| v.trim().parse().ok()).map(|n: usize| n.min(32))
    }
    fn trace(&self) -> u64 {
        // (`DS_RENDER_TRACE=<n>`: the builder's first n commands that do work, said.)
        std::env::var("DS_RENDER_TRACE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
    }
    fn dump(&self) -> (Vec<u64>, Option<std::path::PathBuf>) {
        // (`DS_RENDER_DUMP=<hex address>+<hex address>...`: those programs' words and translations, into the run's
        // folder under local-data, never published.)
        let list: Vec<u64> = std::env::var("DS_RENDER_DUMP").ok().map(|v| v.split(['+', ' ']).filter_map(|a| u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()).collect()).unwrap_or_default();
        let dir = if list.is_empty() { None } else { crate::run_dir().map(|d| d.to_path_buf()) };
        (list, dir)
    }
    fn memory_left(&self) -> Option<fn() -> u64> {
        Some(memory_left)
    }
    fn store(&self) -> Option<(std::path::PathBuf, usize)> {
        // (`DS_RENDER_AHEAD=<threads>`; 0: none made ahead, what is met is kept all the same. Half the processor's threads otherwise.)
        let threads = match std::env::var("DS_RENDER_AHEAD").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
            Some(n) => n.min(64),
            None => std::thread::available_parallelism().map_or(4, |n| (n.get() / 2).max(2)),
        };
        let dir = crate::render::cache();
        let _ = std::fs::create_dir_all(&dir);
        Some((dir.join("programs.bin"), threads))
    }
    fn keep(&self) -> Option<(std::path::PathBuf, u64)> {
        // (`DS_RENDER_KEEP=<flip>`: two frames from that flip on; else as the control channel's `keep` asks.)
        static AT: OnceLock<Option<u64>> = OnceLock::new();
        static FLIPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = FLIPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let at = *AT.get_or_init(|| std::env::var("DS_RENDER_KEEP").ok().and_then(|v| v.trim().parse().ok()));
        let mut g = KEEP.lock();
        let asked = if at == Some(n) {
            Some((format!("flip-{n}"), 2, None))
        } else if g.as_ref().is_some_and(|k| k.2.is_none_or(|to| {
            // (The engine is at the next frame by now: that one's camera there, the one before it not.)
            let near = |back: u64| crate::jitter::marked(crate::jitter::mark().saturating_sub(back)).and_then(|j| j.cam).map(|c| (0..3).all(|k| (c.pos[k] - to[k]).abs() < 1.0));
            near(0) == Some(true) && near(1) == Some(false)
        })) {
            g.take()
        } else {
            None
        };
        drop(g);
        let (name, flips, _) = asked?;
        // (Beside the runs' folders, so that a run's pruning leaves it: local-data/frames, never published.)
        let dir = crate::run_dir()?.parent()?.parent()?.join("frames").join(name);
        Some((dir, flips))
    }
    fn samplers(&self) -> Vec<([u32; 4], u32)> {
        samplers().map(|s| s.all()).unwrap_or_default()
    }
    fn texture_bytes(&self, t: &agc::images::TDesc) -> u64 {
        textures::bytes(t)
    }
    fn outside(&self) -> Vec<(u64, usize)> {
        // (The game's main module: the video player's and the library's programs lie in it.)
        let (mut a, end) = (crate::own::base(), crate::own::base() + 0x400_0000);
        let mut l = Vec::new();
        while a != 0 && a < end {
            match crate::mem::readable_span(a) {
                Some((_, e)) if e > a => {
                    l.push((a, (e.min(end) - a) as usize));
                    a = e;
                }
                _ => a += 0x4000,
            }
        }
        l
    }
    fn frame(&self) -> Option<u64> {
        // (`DS_RENDER_FRAME=<flip>`: that frame said whole, every command with the descriptors it reads.)
        std::env::var("DS_RENDER_FRAME").ok().and_then(|v| v.trim().parse().ok())
    }
    fn watch(&self) -> Vec<(u8, u32)> {
        // (`DS_RENDER_WATCH=c202+s8`: registers by space, c context, s SH, u uconfig, and hex dword index.)
        std::env::var("DS_RENDER_WATCH")
            .ok()
            .map(|v| {
                v.split(['+', ' '])
                    .filter_map(|x| {
                        let x = x.trim();
                        let space = match x.chars().next()? {
                            's' => 0,
                            'c' => 1,
                            'u' => 2,
                            _ => return None,
                        };
                        u32::from_str_radix(&x[1..], 16).ok().map(|r| (space, r))
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
}

/// The player's Texture Filtering: at least this much anisotropic, 0 as the game has it.
pub static ANISO: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The player's choices the renderer answers (`pcsettings::apply`, and once the device is there).
pub fn settings() {
    let Some(s) = samplers() else { return };
    let taste = agc::samplers::Taste { anisotropy: ANISO.load(std::sync::atomic::Ordering::Relaxed) as u32, bias16: upscale::bias16() };
    match s.set(taste) {
        Ok(true) => crate::info!("render: the surfaces' textures filtered {}, their levels {:+.2}", if taste.anisotropy > 1 { format!("{}x anisotropic at least", taste.anisotropy) } else { "as the engine does".into() }, taste.bias16 as f32 / 16.0),
        Ok(false) => {}
        Err(e) => crate::warn!("render: the textures' filtering not changed: {e}"),
    }
}

/// The display took a frame or gave an image back: the builder looks at what waits for that.
pub fn look() {
    if let Some(b) = BUILDER.get() {
        b.look();
    }
}

/// Frames asked to be kept from the next flip on: a name, how many flips.
/// The name, how many, where the camera is to come to first.
type Keep = (String, u64, Option<[f32; 3]>);
static KEEP: parking_lot::Mutex<Option<Keep>> = parking_lot::Mutex::new(None);

/// The next `flips` frames kept on disk (`agc::keep`: local-data/frames/<name>), to be drawn again
/// without the game (crates/agc/examples/frame.rs); `at`: those from the first one on whose camera is put there from somewhere else.
pub fn keep_frames(name: &str, flips: u64, at: Option<[f32; 3]>) {
    *KEEP.lock() = Some((name.to_string(), flips.clamp(1, 8), at));
}

/// How many programs and pipelines there are, in words.
pub fn programs_line() -> String {
    BUILDER.get().map(|b| b.programs.line().chars().take(420).collect()).unwrap_or_default()
}

/// The device, once `init` opened it.
pub fn gpu() -> Option<&'static gpulayer::Gpu> {
    PARTS.get().map(|p| p.gpu)
}

/// The game's addresses as the card sees them, once `init` made them.
pub fn space() -> Option<&'static agc::space::Space> {
    PARTS.get().map(|p| &p.space)
}

/// The engine's textures as images, once `init` made the device.
pub fn images() -> Option<&'static agc::images::Images> {
    PARTS.get().map(|p| &p.images)
}

/// The engine's samplers, once `init` made the device.
pub fn samplers() -> Option<&'static agc::samplers::Samplers> {
    PARTS.get().map(|p| &p.samplers)
}

/// The sampler an S# without a number names (`makers` numbers the engine's), in every entry until
/// another goes in: the plain one, with depth comparison, without the upscalers' bias, both
/// (`rdna::translate::native::SAMPLER_VARIANTS`): linear, repeating. An entry with no sampler is
/// undefined to read.
fn default_samplers(g: &'static gpulayer::Gpu) -> Result<(), String> {
    use gpulayer::{Compare, Filter, SamplerDesc, Wrap};
    let d = SamplerDesc { min: Filter::Linear, mag: Filter::Linear, mip: Filter::Linear, wrap: [Wrap::Repeat; 3], anisotropy: 1, compare: None, bias: 0, min_lod: 0f32.to_bits(), max_lod: 16f32.to_bits(), border: [0; 4] };
    let c = SamplerDesc { compare: Some(Compare::LessEqual), wrap: [Wrap::Clamp; 3], ..d };
    g.samplers_fill(&[d, c, d, c])
}

/// What the renderer's general parts say goes into the port's log.
fn log_here() {
    gpulayer::set_log(gpu_log);
}

fn gpu_log(level: u8, text: &str) {
    match level {
        0 => crate::info!("render: gpu: {text}"),
        1 => crate::warn!("render: gpu: {text}"),
        _ => crate::error!("render: gpu: {text}"),
    }
}

/// A driver that never comes back from a call. A lost card says so to whoever asks (`gpulayer::ON_LOST`); but NVIDIA's driver has kept a call for good now and then (one that hands a picture over, inside
/// Windows), and every other call with it, and then the game stood still for ever. So whenever no frame has come for two seconds somebody asks the card about its work, on a thread of their own,
/// and another one sees whether that ever answers. (After another port of the owner's.)
fn watch_the_driver(gpu: &'static gpulayer::Gpu) {
    use std::sync::atomic::{AtomicBool, Ordering::*};
    /// Seconds without an answer.
    const SILENT: u32 = 30;
    static ASKED: AtomicBool = AtomicBool::new(false);
    let second = || std::thread::sleep(std::time::Duration::from_secs(1));
    let ask = move || {
        let (mut seen, mut still) = (0, 0);
        loop {
            second();
            let n = crate::host::FRAMES.load(Relaxed);
            still = if n == seen { still + 1 } else { 0 };
            seen = n;
            if still >= 2 {
                ASKED.store(true, Release);
                while DEAF.load(Relaxed) {
                    second();
                }
                gpu.finished();
                ASKED.store(false, Release);
            }
        }
    };
    let look = move || {
        let mut looked = 0;
        loop {
            second();
            looked = if ASKED.load(Acquire) { looked + 1 } else { 0 };
            if looked >= SILENT {
                crate::fatal_exit(crate::EXIT_DEVICE_LOST, "the graphics driver doesn't answer any more");
            }
        }
    };
    let _ = std::thread::Builder::new().name("asks-the-card".into()).spawn(ask);
    let _ = std::thread::Builder::new().name("watches-the-card".into()).spawn(look);
}
/// For a test (`deaf`): as if the driver never answered again.
pub static DEAF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// At start, before the game's code runs (its first mapping of GPU memory must find the device): the
/// device and the game's address space. Without them the game cannot run on this renderer: the
/// player is told and the game ends.
pub fn init() {
    gpulayer::set_log(gpu_log);
    let _ = gpulayer::ON_LOST.set(|| {
        let _ = std::fs::write(lost_before(), format!("{AFTER_A_LOSS}\n"));
        let _ = std::thread::Builder::new().name("render-lost".into()).spawn(|| {
            // (The builder's threads first have to say which work the card was in. Until 2026-12-26 the program was gone before they could.)
            let from = std::time::Instant::now();
            while !agc::build::LOSS_TOLD.load(std::sync::atomic::Ordering::Relaxed) && from.elapsed() < std::time::Duration::from_secs(6) {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            std::thread::sleep(std::time::Duration::from_millis(200));
            #[cfg(windows)]
            if matches!(gpulayer::MARKS.load(std::sync::atomic::Ordering::Relaxed), 1 | 2)
                && let Some(d) = crate::RUN_DIR.get()
            {
                lost::look(d);
            }
            crate::fatal_exit(crate::EXIT_DEVICE_LOST, "the graphics device was lost")
        });
    });
    let validate = std::env::var("DS_RENDERER_VALIDATE").ok().as_deref() == Some("1");
    // (Diagnosis of a card that stops answering: a lower limit stops a program whose every invocation loops long, and
    // the watchdog's record names it.)
    if let Some(n) = std::env::var("DS_LOOP_LIMIT").ok().and_then(|v| v.trim().parse::<u32>().ok()).filter(|&n| n > 0) {
        rdna::translate::set_loop_limit(n);
        crate::info!("render: the loop watchdog's limit is {n} blocks an invocation (DS_LOOP_LIMIT)");
    }
    let t = std::time::Instant::now();
    // (What the driver compiled in earlier runs: each pipeline's own binaries in a file of the port's, or where the
    // device can't hand them out its whole cache, `keep_compiled`. NVIDIA's driver holds about a gigabyte for every
    // program of the PC together, and lets go of ours.)
    let _ = std::fs::create_dir_all(crate::render::cache());
    keeps_here();
    // (`DS_RENDER_BETWEEN=<n>`: so many pictures between two frames; the control command `between` changes it.)
    if let Some(n) = std::env::var("DS_RENDER_BETWEEN").ok().and_then(|v| v.trim().parse().ok()) {
        between::set(n);
    }
    // (`DS_RENDER_MARKS=1`: the card leaves a mark at each command, so that one that stands still or is lost says which one it was in. In every test run.)
    gpulayer::MARKS.store(std::env::var("DS_RENDER_MARKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
    #[cfg(windows)]
    if gpulayer::MARKS.load(std::sync::atomic::Ordering::Relaxed) != 0 {
        room::listen();
    }
    // (A session or some after the card was lost the driver says whose each of its addresses is, so that the next loss has a name in the log. Players' PCs have cards that nobody here can try. In the first
    // two of them the card also notes which command it is at, which takes a fifth of its time.)
    if let Some(n) = std::fs::read_to_string(lost_before()).ok().and_then(|t| t.trim().parse::<u32>().ok()).filter(|n| *n > 0) {
        crate::info!("render: the card was lost in one of the last sessions: whose its addresses are is kept in mind ({n} more)");
        gpulayer::WHOSE.store(true, std::sync::atomic::Ordering::Relaxed);
        if n + 2 > AFTER_A_LOSS {
            let _ = gpulayer::MARKS.compare_exchange(0, 3, std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed);
        }
        let _ = if n > 1 { std::fs::write(lost_before(), format!("{}\n", n - 1)) } else { std::fs::remove_file(lost_before()) };
    }
    // (And what each of its addresses and recordings went through, should it be lost: lost.txt in the run's folder.)
    *gpulayer::LOST_FILE.lock() = crate::RUN_DIR.get().map(|d| d.join("lost.txt"));
    let made = device(validate).and_then(|gpu| {
        gpu.stock(stocked());
        upscale::opened(gpu);
        // (Tests: `DS_DEVICE_ONLY=1` ends here, with what is known of the device in the log.)
        if std::env::var("DS_DEVICE_ONLY").is_ok_and(|v| v == "1") {
            crate::mem::note_address_space();
            crate::shutdown(0);
        }
        gpu.leave_marks()?;
        default_samplers(gpu)?;
        // (`DS_RENDER_TABLE=1`: every access looked up in a table of 4 KiB pages, to compare with the windows.)
        let table = std::env::var("DS_RENDER_TABLE").is_ok_and(|v| v.trim() == "1");
        if !table {
            heat::start(gpu);
        }
        let space = agc::space::Space::new(gpu, table)?;
        needs::start(gpu, &space)?;
        Ok(space).map(|space| Parts { gpu, space, images: agc::images::Images::new(gpu), samplers: agc::samplers::Samplers::new(gpu) })
    });
    match made {
        Ok(p) => {
            // (`DS_RENDER_DROP=<n>`: textures from files without their n largest levels, for test runs beside other
            // programs that need the card's memory.)
            if let Some(n) = std::env::var("DS_RENDER_DROP").ok().and_then(|v| v.trim().parse::<u32>().ok()) {
                p.images.without.store(n.min(4), std::sync::atomic::Ordering::Relaxed);
                crate::info!("render: textures from files are made without their {n} largest levels (DS_RENDER_DROP)");
            }
            // (The interface's sheets take 320 MiB as they come: too much for one texture where the whole card has 4 or 6 GB.)
            if small(p.gpu) {
                p.images.most.store(96 << 20, std::sync::atomic::Ordering::Relaxed);
            }
            p.images.packs.store(little(p.gpu), std::sync::atomic::Ordering::Relaxed);
            let c = &p.gpu.caps;
            if let Some(l) = c.luid {
                crate::hostload::set_adapter_luid(l);
            }
            crate::info!(
                "render: {} ({}), {} MiB of video memory, imports aligned to {:#x}, {} lanes usually; device and address space made in {:.0} ms{}",
                c.name,
                c.driver,
                c.video_memory >> 20,
                c.import,
                c.usual_lanes,
                t.elapsed().as_secs_f64() * 1e3,
                if validate { ", validation on" } else { "" }
            );
            if c.name.is_empty() || p.gpu.table_size() < rdna::translate::native::NUMBERS_IMAGE_ENTRIES || p.gpu.samplers_size() < rdna::translate::native::NUMBERS_SAMPLER_ENTRIES {
                crate::error!("render: the device's table holds {} images and {} samplers, fewer than the programs' {} and {}", p.gpu.table_size(), p.gpu.samplers_size(), rdna::translate::native::NUMBERS_IMAGE_ENTRIES, rdna::translate::native::NUMBERS_SAMPLER_ENTRIES);
            }
            // (A card below 12 GB has memory for the slices of its large arrays that hold something, whatever small pages cost there: most of the lamps' shadows, the effects' pictures and, with 4 and 6 GB, the
            // light probes are never filled. Whole they'd take 700 MiB from the textures of a card with 8 GB, and the walls of the Nexus and 3-1 were a blur there, runs 20261230-080833 and -081126. All others
            // have them whole: small pages come and go while programs may look at the array, so the card has to stand still for each, `gpu::pages`, and read in small pages 8-1's scenery took longer, AGC.md 34.
            // Until 2026-12-30 larger cards had 400 MiB of them.)
            if std::env::var_os("GPU_PAGES_MOST").is_none() && little(p.gpu) {
                gpulayer::PAGES_MOST.store(2 << 30, std::sync::atomic::Ordering::Relaxed);
            }
            p.space.watch(Box::new(crate::sections::written));
            p.space.in_use(Box::new(memory::in_use));
            let _ = PARTS.set(p);
            let parts = PARTS.get().unwrap();
            match agc::build::Builder::start(std::sync::Arc::new(GameHost), &parts.space, &parts.images) {
                Ok(b) => {
                    let _ = BUILDER.set(b);
                    if let Some(g) = gpu() {
                        watch_the_driver(g);
                    }
                    // (Of versions in development: the driver's own form, several hundred MiB that nothing reads any more.)
                    let _ = std::fs::remove_file(crate::render::cache().join("pipelines.bin"));
                }
                Err(e) => {
                    crate::error!("render: the submissions' builder could not start: {e}");
                    crate::no_gpu_exit(&e);
                }
            }
        }
        Err(e) => {
            crate::error!("render: the renderer could not start: {e}");
            crate::no_gpu_exit(&e);
        }
    }
}

/// How many sessions after the card was lost its addresses are kept in mind, and where that is noted.
const AFTER_A_LOSS: u32 = 10;
fn lost_before() -> std::path::PathBuf {
    cache().join("card-lost.txt")
}

/// Where what the driver compiles is kept, said before the device is made.
fn keeps_here() {
    *gpulayer::BINARIES.lock() = Some(cache().join("pipelines.kept"));
    *gpulayer::VERSION.lock() = env!("REGALIANT_VERSION").to_string();
}

/// The device, with what the upscalers' libraries ask of it where the player has them; with less of that where it can't be made so (a laptop's
/// driver refused such a device, and the game ended at its start: GitHub issue 63), always on the same card before another one is taken.
pub(crate) fn device(validate: bool) -> Result<&'static gpulayer::Gpu, String> {
    let wishes = upscale::wishes();
    gpulayer::Gpu::new(&[], validate, wishes).inspect(|_| upscale::made(wishes.is_some()))
}

/// How many blocks of 32 MiB of the PC's memory stay ready for what goes over to the card, by how much the PC has: 1-1 has up to 272 MiB of it in use at once while its parts come in.
fn stocked() -> usize {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain numbers, zero in all of them is one of its values.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: as large as it says.
    match if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 { 0 } else { m.ullTotalPhys >> 30 } {
        0..11 => 3,
        11..15 => 6,
        _ => 12,
    }
}

/// Submissions taken (`submit`).
static SUBMITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A submission of command ranges to queue `queue` (`gpu::submit`, from the driver's submit
/// functions): its commands as the engine recorded them (`agc::tape`), with the values they keep in
/// the game's memory read now (the game may write the buffers again at once), handed to the builder.
pub fn submit(queue: u32, buffers: &[(u64, u32)]) {
    let n = SUBMITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n < 4 {
        crate::info!("render: submission {n} to queue {queue:#x}: {} ranges, the first {:#x}+{:#x} dwords", buffers.len(), buffers[0].0, buffers[0].1);
    }
    let Some(b) = BUILDER.get() else { return };
    let host = GameHost;
    buffers.iter().for_each(|b| contexts::submitted(b.1));
    let mut snap = agc::tape::submitted(queue, buffers, &mut |a, out| agc::build::Host::read(&host, a, out));
    // (The camera's view it was drawn for: an upscaler wants to know how that was moved.)
    snap.tag = crate::jitter::mark();
    snap.frame = crate::latency::submitted();
    b.submit(queue, snap);
}

/// Whether the card is one of those with less than 12 GB, by its size. (By what the system lets this program have at the moment until 2026-12-28. That moves with whatever else runs, and on a card near the
/// limit so did the programs' form, `heat`: what was prepared for the one is worth nothing for the other.)
pub fn little(g: &gpulayer::Gpu) -> bool {
    g.memory_whole() < 11520 << 20
}

/// Whether it has little memory and none of it in pages (`gpu::Gpu::has_pages`), as NVIDIA's RTX 50 cards below 12 GB: what most slices of its arrays take for nothing has to come from elsewhere.
pub fn little_and_whole() -> bool {
    gpu().is_some_and(|g| little(g) && !g.has_pages())
}

/// Whether it has less than 6.5 GiB, as those with 4 and 6 GB: what a larger one hardly notices is worth saving there.
pub fn small_card() -> bool {
    gpu().is_some_and(small)
}
fn small(g: &gpulayer::Gpu) -> bool {
    g.memory_whole() < 13 << 29
}

/// How large the finished frame and the interface are drawn: as the largest screen there is, or as the scene where that is larger. The engine makes both at 3840x2160 whatever the screen has: the scene was
/// blown up to that and shrunk again for the window, softer than it was drawn, over 160 MiB of the card's that are filled twice in every frame. None: as the engine has them.
/// `DS_RENDER_SHOWN=<w>x<h>`: so large; 0: as the engine has them.
pub fn shown_at() -> Option<(u32, u32)> {
    static TOLD: std::sync::OnceLock<Option<Option<(u32, u32)>>> = std::sync::OnceLock::new();
    static SCREEN: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();
    let whole = crate::dispmode::output_size();
    if let Some(told) = TOLD.get_or_init(|| std::env::var("DS_RENDER_SHOWN").ok().map(|v| v.trim().split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?))))) {
        return told.and_then(|s| fitted(whole, s));
    }
    // (Of several screens the largest: the window may go there. In exclusive fullscreen the resolution set there.)
    let mut screen = *SCREEN.get_or_init(|| crate::display::monitors().iter().filter_map(|m| crate::display::current_mode(&m.device)).map(|m| (m.w, m.h)).max_by_key(|s| s.0 as u64 * s.1 as u64).unwrap_or(whole));
    if let Some(w) = present::window() {
        screen = if crate::host::window::window_mode() == 2 { w } else { (screen.0.max(w.0), screen.1.max(w.1)) };
    }
    let scene = crate::dispmode::upscale_output().unwrap_or_else(crate::dispmode::render_size);
    fitted(whole, (screen.0.max(scene.0), screen.1.max(scene.1)))
}

/// `whole` as large as it fits a screen. None: it does as it is, or nearly.
fn fitted(whole: (u32, u32), screen: (u32, u32)) -> Option<(u32, u32)> {
    let k = (screen.0 as f32 / whole.0 as f32).min(screen.1 as f32 / whole.1 as f32);
    (k > 0.1 && k < 0.95).then(|| ((whole.0 as f32 * k).round() as u32, (whole.1 as f32 * k).round() as u32))
}

/// A place is on its way (`begins`), or there: the programs the one before drew with can go once this one has been drawn for a while (`agc::programs::Programs::place`, `sweep`).
pub fn place(begins: bool) {
    let Some(b) = BUILDER.get() else { return };
    if begins {
        statics::place();
        // (What the place that ends didn't draw with goes now, should it have been left before that: ten minutes of new places every half minute kept 7,800 pipelines, 2.4 GB.)
        b.programs.sweep();
        b.programs.place();
        return;
    }
    let n = b.programs.places();
    let _ = std::thread::Builder::new().name("programs-rest".into()).spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs(20));
        if b.programs.places() == n {
            b.programs.sweep();
        }
    });
}

/// Whether draws use vertex programs made for their buffers' formats (`agc::programs::Programs::fixed`), to compare in one run.
pub fn formats(yes: bool) {
    if let Some(b) = BUILDER.get() {
        b.programs.fixes.store(yes as u32, std::sync::atomic::Ordering::Relaxed);
        crate::info!("render: vertex programs {}", if yes { "made for their buffers' formats" } else { "that read their buffers' formats when they run" });
    }
}

/// For the status report.
/// `shows 0` or `1` in the control file: that queue, whatever the card has to do (2: by that).
pub static SHOWN: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

/// Which of the card's queues hands frames to the window from here on (`gpulayer::SHOWN_BY_FIRST`), by how busy the card was over the last third of a second. Asked at every flip.
fn shown_by() {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: parking_lot::Mutex<Option<(std::time::Instant, u64)>> = parking_lot::Mutex::new(None);
    let Some(b) = BUILDER.get() else { return };
    let mut g = LAST.lock();
    let now = (std::time::Instant::now(), b.counts.card.load(Relaxed) + b.counts.between.load(Relaxed));
    let Some(old) = g.filter(|l| (now.0 - l.0).as_millis() >= 330) else {
        g.get_or_insert(now);
        return;
    };
    *g = Some(now);
    let was = gpulayer::SHOWN_BY_FIRST.load(Relaxed);
    let first = match SHOWN.load(Relaxed) {
        n @ 0..=1 => n == 1,
        _ => busy(was, now.1.saturating_sub(old.1) as f64 / (now.0 - old.0).as_nanos() as f64),
    };
    gpulayer::SHOWN_BY_FIRST.store(first, Relaxed);
}

/// Whether the card, at work for this `share` of the time, has none to spare: a little less will do where it had none before (`was`). (On an RTX 4090 84 to 93 of 100 are all there is, 2026-12-27.)
fn busy(was: bool, share: f64) -> bool {
    share > if was { 0.74 } else { 0.8 }
}

pub fn status() -> String {
    let mut s = format!("    render: {} submissions taken\n", SUBMITS.load(std::sync::atomic::Ordering::Relaxed));
    if let Some(b) = BUILDER.get() {
        s += &format!("    render: work: {}\n", b.line());
    }
    if let Some(sp) = space() {
        s += &format!("    render: memory: {}\n", sp.line());
        let (n, last) = sp.misses();
        if n > 0 {
            s += &format!("    render: memory: {n} reads through pages the table did not map, the last at {last:#x}\n");
        }
    }
    s += &memory::status();
    s += &made::status();
    s += &registers::status();
    s += &files::status();
    s += &probes::status();
    s += &drain::status();
    s += &format!("    render: commands: {}\n", agc::tape::status());
    s += &textures::status();
    s += &pool::status();
    s += &gpu().map(|g| format!("    render: the memory: {}\n", g.memory_told())).unwrap_or_default();
    s += &textures::shared();
    s += &images().map(|i| format!("    render: the memory: files' textures by their longer side now: {}\n", i.files())).unwrap_or_default();
    s += &images().map(|i| i.kinds(12).iter().map(|l| format!("    render: the memory: files' textures {l}\n")).collect::<String>()).unwrap_or_default();
    s += &images().map(|i| i.largest(24).iter().map(|l| format!("    render: the memory: images {l}\n")).collect::<String>()).unwrap_or_default();
    s += &makers::status();
    s += &contexts::status();
    s += &buffers::status();
    s += &heat::status();
    s += &pixels::status();
    s += &results::status();
    s += &rays::status();
    s += &agc::build::label_kinds().lines().map(|l| format!("    render: labels: {l}\n")).collect::<String>();
    s += &particles::status();
    s += &statics::status();
    s += &present::status();
    s += &between::status();
    if let Some([kept, new, other]) = gpu().and_then(|g| g.binaries()) {
        s += &format!("    render: pipelines: {kept} taken from what is kept, {} compiled by the driver in this session\n", new + other);
    }
    s += &upscale::status();
    s += &watching::status();
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_frame_is_no_larger_than_the_screen() {
        assert_eq!([(1920, 1080), (2560, 1440), (1366, 768), (1920, 1200), (3840, 2160), (5120, 1440)].map(|s| fitted((3840, 2160), s)), [Some((1920, 1080)), Some((2560, 1440)), Some((1365, 768)), Some((1920, 1080)), None, Some((2560, 1440))]);
        // (A wide screen's output, and one that isn't there.)
        assert_eq!((fitted((5120, 2160), (3440, 1440)), fitted((3840, 2160), (0, 0))), (Some((3413, 1440)), None));
    }
}
