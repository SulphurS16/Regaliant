//! Generated pictures (the owner, 2026-12-24: frame generation as an option for players): between every two pictures shown, the engine's and those between them alike, up to
//! three more by NVIDIA's DLSS Frame Generation or one by AMD's FSR (`upscale::generate`).
//!
//! What they are made from: the finished picture without the interface (the output pass drawn once more with an empty layer, `resolve::Resolve::output`), the scene's depth and motion (behind the anti-aliasing, `Resolve::moves`), the camera of both pictures. The interface is laid over what comes of
//! it (`Resolve::lay_over`): given the whole picture, NVIDIA's pulled the ends of the bars along with what moved behind them, whatever it was told of the interface. Made right before the picture is
//! drawn into the window (`present`), in the same commands, and as large as it is shown there (the game's own is 3840x2160 whatever the window is, and what they cost goes by
//! the size): each generated one goes into an image of the window's of its own and is shown first, the finished one after them,
//! each at its share of the time to the next picture (`present::show`). So everything comes that much later: the price of all frame generation, and why it is off by default.
//!
//! A picture nothing is known of (a menu without a scene, a movie, a cut) has none before it.

use crate::jitter::Cam;
use gpulayer::{Access, Commands, Format, Image, ImageDesc, ImageKind, Slots, View, ViewDesc, ViewKind, usage};
use parking_lot::Mutex;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::Instant;
use upscale::Img;
use upscale::generate::{Camera, Generator, Given, Key, Maker};

/// So many between two pictures: the player's choice (0: none); the test channel's over it (`generate <n> [dlss|fsr]`).
static CHOICE: AtomicU32 = AtomicU32::new(0);
/// The maker a test asks for: 0 whichever runs here, NVIDIA's first; 1 NVIDIA's, 2 AMD's.
static ASKED: AtomicU32 = AtomicU32::new(0);
/// Neither runs here, or the one that did stopped (until the choice changes).
static OFF: AtomicBool = AtomicBool::new(false);
/// How many the last picture really had before it.
static LATELY: AtomicU32 = AtomicU32::new(0);
/// Generated; pictures that had none though it is on: nothing known of the scene, a cut, the generator still being made, no image of the window's to spare; failures.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

const FILES: [(Maker, &str, &str); 2] = [(Maker::Dlss, "NVIDIA Corporation", "nvngx_dlssg.dll"), (Maker::Fsr, "Advanced Micro Devices", "amd_fidelityfx_framegeneration_vk.dll")];

pub fn choose(n: u32) {
    let n = n.min(3);
    if CHOICE.swap(n, Relaxed) != n {
        OFF.store(false, Relaxed);
        crate::info!("render: generated pictures: {} between two from now on", if n == 0 { "none".into() } else { n.to_string() });
        // (The window needs more images, or fewer.)
        crate::host::window::RESIZED.store(true, std::sync::atomic::Ordering::SeqCst);
        if n == 0 {
            LATELY.store(0, Relaxed);
        }
    }
}

/// The player's setting (Off, 2x, 3x, 4x). (`DS_RENDER_GENERATE=<n>` holds over it for the whole run.)
pub fn setting(v: u32) {
    static LAST: AtomicU32 = AtomicU32::new(u32::MAX);
    let last = LAST.swap(v, Relaxed);
    if last == v {
        return;
    }
    if last != u32::MAX {
        // (Chosen anew by the player: a maker's library that a start ended in, or that stopped, is tried once more.)
        leaving();
        look();
    }
    let held: Option<u32> = std::env::var("DS_RENDER_GENERATE").ok().and_then(|v| v.trim().parse().ok());
    if let Some(n) = held {
        MOST.fetch_max(n.min(3), Relaxed);
    }
    choose(held.unwrap_or(v));
}

/// A test's: so many, by that maker.
pub fn test(n: u32, maker: &str) {
    ASKED.store(match maker { "dlss" => 1, "fsr" => 2, _ => 0 }, Relaxed);
    if let Some(s) = STATE.lock().as_mut() {
        s.let_go();
    }
    OFF.store(false, Relaxed);
    MOST.fetch_max(n.min(3), Relaxed);
    choose(n);
}

/// Whether what they are made from is to be made with every picture.
pub fn on() -> bool {
    CHOICE.load(Relaxed) > 0 && !OFF.load(Relaxed)
}

/// The most there are between two here: by the card, then by the maker whose library really runs. (`DS_RENDER_GENERATE` and a test's `generate`: as many as they say.)
static MOST: AtomicU32 = AtomicU32::new(1);

/// Pictures to come before each one drawn, if all goes well.
pub fn wanted() -> u32 {
    if on() { CHOICE.load(Relaxed).min(MOST.load(Relaxed)) } else { 0 }
}
/// What the card can have at most, for the menu.
pub fn most() -> u32 {
    super::gpu().map_or(3, |g| dsconfig::table::generated_most(&g.caps.name))
}

/// Images the window needs beyond the usual, with `between` for the pictures between: all that are drawn ahead of their moment (`most_between`), and one.
pub fn images(between: u32) -> u32 {
    match wanted() {
        0 => between,
        n if between == 0 => 2 * n + 1,
        n => (n + 1) * (most_between() as u32 + 1) + 1,
    }
}

/// The most pictures drawn between two of the engine's frames while others are generated: four on the display for each of those frames are enough, and what the window holds of them
/// counts. (None between where three or four are made of each.)
pub fn most_between() -> usize {
    match wanted() {
        0 => super::between::MOST as usize,
        1 => 1,
        _ => 0,
    }
}

/// Pictures shown for each one drawn, as it was lately.
pub fn share() -> u32 {
    1 + LATELY.load(Relaxed)
}

/// Whether the menu offers it: a maker's file is there, and its maker doesn't refuse this device where that is known.
pub fn offers() -> bool {
    FILES.iter().any(|f| crate::render::chosen::library(f.2).is_some()) && !NEITHER.load(Relaxed)
}
/// Known of the device: neither runs.
static NEITHER: AtomicBool = AtomicBool::new(false);

/// The device is open: which of them it runs.
pub fn opened(g: &gpulayer::Gpu) {
    MOST.store(dsconfig::table::generated_most(&g.caps.name), Relaxed);
    look();
}

fn look() {
    let l: Vec<Result<Maker, String>> = FILES
        .iter()
        .map(|&(m, maker, file)| {
            crate::render::chosen::check_signature(&crate::render::chosen::library(file).ok_or_else(|| format!("no {file}"))?, maker)?;
            if note(m, "ended").is_file() {
                return Err("a start ended inside it: chosen anew it is tried once more".into());
            }
            Ok(m)
        })
        .collect();
    NEITHER.store(l.iter().all(|r| r.is_err()), Relaxed);
    crate::info!("render: generated pictures: {}", FILES.iter().zip(&l).map(|(f, r)| match r { Ok(m) => format!("{} may run here", m.name()), Err(e) => format!("not {} ({e})", f.0.name()) }).collect::<Vec<_>>().join("; "));
    *THERE.lock() = l.into_iter().flatten().collect();
}
static THERE: Mutex<Vec<Maker>> = Mutex::new(Vec::new());

fn note(m: Maker, what: &str) -> PathBuf {
    crate::render::cache().join(format!("upscaler-{what}-generate-{m:?}.txt").to_lowercase())
}

/// A picture on its way, as far as the scene goes: noted where its anti-aliasing is recorded.
#[derive(Clone, Copy)]
struct Scene {
    camera: Cam,
    jitter: (f32, f32),
    /// 0: a frame of the engine's; else how far a picture between is on the way from the last one to the next.
    part: f32,
}

/// The scene of the engine's frame that comes next, and of the picture between two that does; the last frame's shift, if generated pictures can come from it.
static NEXT: Mutex<[Option<Scene>; 2]> = Mutex::new([None; 2]);
static LAST: Mutex<Option<(f32, f32)>> = Mutex::new(None);

/// The engine's frame that comes next: its camera, how far its points are shifted for the anti-aliasing.
pub fn frame(camera: Cam, jitter: (f32, f32)) {
    NEXT.lock()[0] = Some(Scene { camera, jitter, part: 0.0 });
}

/// The picture between the last frame and the next that comes next, `part` of the way, seen by this camera.
pub fn between(part: f32, camera: Cam) {
    if on() {
        NEXT.lock()[1] = LAST.lock().map(|jitter| Scene { camera, jitter, part });
    }
}

/// How far things went since the last picture given, for how far a picture's motion says they did: an engine's frame's is from the frame before, that of a picture between from
/// the frame it follows. `last`, `now`: how far on its way each of them is.
fn went(last: f32, now: f32) -> f32 {
    if now > 0.0 { ((now - last) / now).clamp(0.0, 1.0) } else { (1.0 - last).clamp(0.0, 1.0) }
}

/// An image of ours the generators write, or a pass draws to, and programs read. (Let go of in this order: its place in the table first.)
struct Own {
    slots: Slots,
    view: View,
    image: Image,
}

impl Own {
    fn new(gpu: &'static gpulayer::Gpu, format: Format, size: (u32, u32), drawn: bool) -> Result<Own, String> {
        if drawn {
            let u = usage::SAMPLED | usage::COLOR;
            let image = gpu.image(&ImageDesc { kind: ImageKind::D2, format, width: size.0, height: size.1, depth: 1, layers: 1, mips: 1, samples: 1, usage: u, cube: false, recast: false })?;
            let view = gpu.view(&image, &ViewDesc { kind: ViewKind::D2, format, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: gpulayer::IDENTITY, usage: u })?;
            let slots = gpu.slots(1)?;
            gpu.put(&[(slots.first, &view, false)]);
            return Ok(Own { image, view, slots });
        }
        let u = usage::SAMPLED | usage::STORAGE;
        let image = gpu.image(&ImageDesc { kind: ImageKind::D2, format, width: size.0, height: size.1, depth: 1, layers: 1, mips: 1, samples: 1, usage: u, cube: false, recast: false })?;
        let view = gpu.view(&image, &ViewDesc { kind: ViewKind::D2, format, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: gpulayer::IDENTITY, usage: u })?;
        let slots = gpu.slots(1)?;
        gpu.put(&[(slots.first, &view, false), (slots.first, &view, true)]);
        Ok(Own { image, view, slots })
    }
}

struct Made {
    maker: Maker,
    key: Key,
    by: Box<dyn Generator>,
    /// The finished picture and the one without the interface, as large as they are shown.
    whole: [Own; 2],
    /// The generated ones.
    out: Vec<Own>,
    /// Nothing in them yet.
    fresh: bool,
    pictures: u64,
}

#[derive(Default)]
struct State {
    made: Option<Made>,
    making: Option<(Maker, Key, std::thread::JoinHandle<Result<Box<dyn Generator>, String>>)>,
    /// Those of other sizes, until the card is done with them.
    old: Vec<(gpulayer::Point, Made)>,
    /// The picture given last: its camera, how far on its way it was (`Scene::part`), when.
    last: Option<(Cam, f32, Instant)>,
    /// A view of the picture without the interface, and its number.
    bare: Option<(Slots, View, Arc<agc::images::Tex>)>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

impl State {
    fn let_go(&mut self) {
        if let (Some(m), Some(g)) = (self.made.take(), super::gpu()) {
            self.old.push((g.point(), m));
        }
        self.last = None;
    }
}

/// As the makers take it.
fn camera(c: &Cam) -> Camera {
    Camera { proj: c.proj, pos: c.pos, right: c.right, up: c.up, fwd: c.fwd, near: c.near, far: c.far, fov_y: c.fov_y }
}

/// Whether what was before says nothing about this one.
fn cut(a: &Cam, b: &Cam) -> bool {
    let far = (0..3).map(|k| (a.pos[k] - b.pos[k]).powi(2)).sum::<f32>().sqrt();
    let along: f32 = (0..3).map(|k| a.fwd[k] * b.fwd[k]).sum();
    far > 2.0 || along < 0.64 || (a.fov_y / b.fov_y - 1.0).abs() > 0.2
}

/// The finished picture, as it is brought to the window.
pub struct Finished<'a> {
    pub tex: &'a Arc<agc::images::Tex>,
    /// Its number in the card's table, and its values' format.
    pub slot: u32,
    pub format: Format,
    pub hdr: bool,
    /// One between two of the engine's frames.
    pub between: bool,
    /// How large it is shown.
    pub size: (u32, u32),
}

/// The pictures to come before the finished one, `room` at most, and that one itself as large as it is shown: recorded into `c`, their numbers in the card's table. Empty: none.
pub fn before(c: &mut Commands, screen: &mut screen::Screen, f: &Finished, room: usize) -> Vec<u32> {
    let between = f.between;
    let scene = NEXT.lock()[between as usize].take();
    if !on() {
        return Vec::new();
    }
    let mut g = STATE.lock();
    let s = g.get_or_insert_default();
    let r = make(s, c, screen, f, scene, room).unwrap_or_else(|e| {
        COUNTS[5].fetch_add(1, Relaxed);
        crate::error!("render: generated pictures stop until the choice changes: {e}");
        OFF.store(true, Relaxed);
        s.let_go();
        Vec::new()
    });
    LATELY.store((r.len() as u32).saturating_sub(1), Relaxed);
    r
}

fn make(s: &mut State, c: &mut Commands, screen: &mut screen::Screen, f: &Finished, scene: Option<Scene>, room: usize) -> Result<Vec<u32>, String> {
    let gpu = super::gpu().ok_or("no device")?;
    s.old.retain_mut(|o| !gpu.passed(&mut o.0));
    let none = |k: usize| {
        COUNTS[k].fetch_add(1, Relaxed);
        Ok(Vec::new())
    };
    let (from, size) = (f.tex.size(0), f.size);
    let made = super::upscale::for_generated(|with| {
        let frame = scene.is_none_or(|s| s.part == 0.0);
        // (A frame whose last pass wasn't seen has the last one's picture there.)
        let whole = !frame || with.bare_drawn();
        let (Some(scene), true, Some((depth, motion, render)), Some(bare)) = (scene, whole, with.moved(), with.bare().filter(|b| b.size(0) == from)) else {
            s.last = None;
            *LAST.lock() = None;
            return none(1);
        };
        if frame {
            *LAST.lock() = Some(scene.jitter);
        }
        let key = Key { size, format: gpulayer::vk_format(f.format), hdr: f.hdr, render };
        // (The first that runs here, or the one a test asks for.)
        let there = THERE.lock().clone();
        let maker = match ASKED.load(Relaxed) {
            1 => Some(Maker::Dlss),
            2 => Some(Maker::Fsr),
            _ => there.first().copied(),
        }
        .ok_or("neither maker's runs here")?;
        if s.made.as_ref().is_none_or(|m| (m.maker, m.key) != (maker, key)) {
            s.let_go();
            let making = match s.making.take() {
                Some(m) if (m.0, m.1) == (maker, key) => m,
                other => {
                    if let Some(m) = other {
                        std::thread::spawn(move || drop(m.2.join()));
                    }
                    let _ = std::fs::write(note(maker, "ended"), "its making\n");
                    (maker, key, std::thread::Builder::new().name("generator".into()).spawn(move || upscale::generate::available(maker).and_then(|_| upscale::generate::make(maker, key))).map_err(|e| e.to_string())?)
                }
            };
            if !making.2.is_finished() {
                s.making = Some(making);
                return none(3);
            }
            let by = match making.2.join().map_err(|_| "its making ended early".to_string())? {
                Ok(by) => by,
                Err(e) => {
                    let _ = std::fs::remove_file(note(maker, "ended"));
                    // (The other one, where it was only the first of two.)
                    THERE.lock().retain(|m| *m != maker);
                    if ASKED.load(Relaxed) == 0 && !THERE.lock().is_empty() {
                        crate::info!("render: generated pictures: not {}: {e}", maker.name());
                        return none(3);
                    }
                    return Err(e);
                }
            };
            let out = (0..by.most()).map(|_| Own::new(gpu, f.format, size, false)).collect::<Result<Vec<_>, String>>()?;
            crate::info!("render: generated pictures: {} makes up to {} between two, {}x{} {:?}, the scene's {}x{}", maker.name(), by.most(), size.0, size.1, key.format, render.0, render.1);
            if by.most() < MOST.load(Relaxed) {
                // (The other maker's, which makes fewer: the window needs no images for what never comes.)
                MOST.store(by.most(), Relaxed);
                crate::host::window::RESIZED.store(true, std::sync::atomic::Ordering::SeqCst);
            }
            s.made = Some(Made { maker, key, by, whole: [Own::new(gpu, f.format, size, true)?, Own::new(gpu, f.format, size, true)?], out, fresh: true, pictures: 0 });
        }
        let m = s.made.as_mut().unwrap();
        if s.bare.as_ref().is_none_or(|b| !Arc::ptr_eq(&b.2, bare)) {
            let v = gpu.view(&bare.image, &ViewDesc { kind: ViewKind::D2, format: f.format, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: gpulayer::IDENTITY, usage: usage::SAMPLED })?;
            let slots = gpu.slots(1)?;
            gpu.put(&[(slots.first, &v, false)]);
            s.bare = Some((slots, v, bare.clone()));
        }
        let now = Instant::now();
        let last = s.last.replace((scene.camera, scene.part, now)).filter(|l| now - l.2 < std::time::Duration::from_millis(250));
        let before = last.filter(|l| !cut(&l.0, &scene.camera));
        let n = if before.is_some() { (wanted() as usize).min(m.out.len()).min(room) } else { 0 };
        let went = last.map_or(1.0, |l| went(l.1, scene.part));
        COUNTS[2].fetch_add((last.is_some() && before.is_none()) as u64, Relaxed);
        COUNTS[4].fetch_add((before.is_some() && room == 0) as u64, Relaxed);
        c.label("generated pictures");
        // (All it reads was drawn before in this queue.)
        let first = if std::mem::take(&mut m.fresh) { Access::Nothing } else { Access::Work };
        m.out.iter().for_each(|o| c.image(&o.image, first, Access::Work));
        m.whole.iter().for_each(|o| c.image(&o.image, first, Access::Color));
        c.buffers(Access::Work, Access::Work);
        c.barriers();
        // (As they are, in the picture's own terms; the window's come when they are drawn there.)
        for (slot, o) in [f.slot, s.bare.as_ref().unwrap().0.first].into_iter().zip(&m.whole) {
            screen.draw(c, slot, from, &o.view, size, gpulayer::Rect { x: 0, y: 0, width: size.0, height: size.1 }, 0.0, 1.0, None)?;
            c.end();
        }
        m.whole.iter().for_each(|o| c.image(&o.image, Access::Color, Access::Work));
        c.buffers(Access::Work, Access::All);
        c.barriers();
        let of = |o: &Own| Img::of(&o.image, &o.view);
        let plain = of(&m.whole[1]);
        // (Where none is to come, one that is shown nowhere: both makers' keep the picture for the next time as they make one.)
        let to: Vec<Img> = m.out[..n.max(1)].iter().map(of).collect();
        m.pictures += 1;
        let given = Given {
            picture: &plain,
            bare: None,
            covered: None,
            depth: &depth,
            motion: &motion,
            scale: (went, went),
            render,
            jitter: scene.jitter,
            camera: camera(&scene.camera),
            before: before.map(|l| camera(&l.0)),
            dt_ms: last.map_or(16.7, |l| (now - l.2).as_secs_f32() * 1e3),
            number: m.pictures,
        };
        let mut r = Ok(());
        c.lend(|cb| r = m.by.generate(cb, &given, &to));
        r?;
        c.buffers(Access::All, Access::Work);
        c.barriers();
        for o in &m.out[..n] {
            with.lay_over(c, size, m.whole[0].slots.first, m.whole[1].slots.first, o.slots.first, f.hdr);
        }
        c.buffers(Access::Compute, Access::Work);
        c.barriers();
        c.label_end();
        // (It came through its first pictures: a start that ends later wasn't ended by it.)
        if m.pictures == 8 {
            let _ = std::fs::remove_file(note(m.maker, "ended"));
        }
        COUNTS[0].fetch_add(n as u64, Relaxed);
        Ok(m.out[..n].iter().map(|o| o.slots.first).chain([m.whole[0].slots.first]).collect())
    })?;
    made.map_or_else(
        || {
            *LAST.lock() = None;
            COUNTS[1].fetch_add(1, Relaxed);
            Ok(Vec::new())
        },
        Ok,
    )
}

/// An orderly end: a generator being made was not what ended the game.
pub fn leaving() {
    for f in FILES {
        let _ = std::fs::remove_file(note(f.0, "ended"));
    }
}

/// Which one makes them now, and how many it made before the last picture.
pub fn running() -> Option<(&'static str, u32)> {
    let n = LATELY.load(Relaxed);
    let name = STATE.lock().as_ref().and_then(|s| s.made.as_ref().map(|m| m.maker.name()))?;
    (n > 0).then_some((name, n))
}

pub fn status() -> String {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    if (0..6).all(|i| c(i) == 0) {
        return String::new();
    }
    format!("    render: generated pictures: {} made; none before {} pictures of no scene, {} behind a cut, {} while the generator was made, {} for want of an image of the window's; {} failures\n", c(0), c(1), c(2), c(3), c(4), c(5))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cut_is_told_from_a_turn() {
        let c = |x: f32, turn: f32, fov_y: f32| Cam { near: 0.1, far: 3000.0, fov_y, pos: [x, 0.0, 0.0], fwd: [turn.sin(), 0.0, turn.cos()], right: [turn.cos(), 0.0, -turn.sin()], up: [0.0, 1.0, 0.0], proj: [[0.0; 4]; 4] };
        let a = c(0.0, 0.0, 0.75);
        assert!(!cut(&a, &c(0.4, 0.3, 0.76)));
        assert!(cut(&a, &c(3.0, 0.0, 0.75)) && cut(&a, &c(0.0, 1.2, 0.75)) && cut(&a, &c(0.0, 0.0, 0.5)));
    }

    #[test]
    fn the_way_since_the_last_picture() {
        // Frames alone; one picture between, and the frame after it; two between.
        assert_eq!(went(0.0, 0.0), 1.0);
        assert_eq!([went(0.0, 0.5), went(0.5, 0.0)], [1.0, 0.5]);
        let l = [went(0.0, 1.0 / 3.0), went(1.0 / 3.0, 2.0 / 3.0), went(2.0 / 3.0, 0.0)];
        assert!(l.iter().zip([1.0, 0.5, 1.0 / 3.0]).all(|(a, b)| (a - b).abs() < 1e-6), "{l:?}");
        // One of them wasn't given.
        assert!((went(0.0, 2.0 / 3.0) - 1.0).abs() < 1e-6);
    }
}
