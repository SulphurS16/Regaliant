//! The game's anti-aliasing step done by an upscaler (this game's own part of the port's upscaling; `upscale` is the general one).
//!
//! Late in a frame one compute program (`PROGRAM`) brings the scene to rest: it takes the lit picture, its depth, where everything
//! moved, its own last result and a mask of what was drawn over the scene, and leaves the picture exposed, with something the next
//! passes read in its alpha. It goes on running for that alpha. Behind it (`Resolve::behind`) DLSS, FSR or XeSS makes the picture
//! from the same things, and `merge.comp` lays it over the step's, times the exposure.
//!
//! **What the step names** (its code and a kept frame, 2026-12-23): its user data points to two addresses, the view's constants and
//! the pass's own table; there, at 0x70 the picture (half floats, light as it is), at 0x90 its last result, at 0xb0 the motion
//! (parts of the picture's size, from the last frame to this), at 0xd0 the mask, at 0xf0 a buffer that begins with the exposure
//! (written by the card), at 0x100 what it writes. The depth is the scene's depth target.
//!
//! **A picture larger than the scene was drawn** (`Ask::output`). The upscaler's picture then goes into an image of the port's own, and two
//! of the frame's last draws are asked again in the game's own terms (`agc::build::Around`): the scene's composite (`Step::Composite`: the
//! picture with depth of field, bloom and colours) drawn once more at the larger size, reading that image, into another of the port's;
//! and the output pass (`Step::Output`: the composite and the interface's layer to the display) pointed at that one. Their tables are the
//! game's with a few descriptors changed, in memory of the port's own (`agc::space::Space::mine`). The depth of field's tiles, which the
//! composite reads by a point's place over 16, are enlarged to match. The game's own composite is still drawn, for whatever else reads
//! it.
//!
//! **The interface drawn smaller** (Menu & HUD Size): its layer goes into an image of the port's own, smaller about the middle
//! (`layer.comp`), and the output pass reads that one.
//!
//! **Signs**, settled for the released renderer against the render's own shift from frame to frame (docs/NATIVE-UPSCALERS.md): the
//! jitter is how far the picture was drawn from where it belongs, in points, x to the right, y down; the motion goes from where a point
//! is to where it was. XeSS keeps to an exposure of its own.
//!
//! The programs' SPIR-V lies beside their source (glslang, `--target-env vulkan1.3 -Os -g0`; docs/native/BUILD.md).

use agc::build::{Around, Behind, Comes};
use agc::draws::{Gfx, cx, sh};
use agc::images::{How, Images, Kind, TDesc, Tex, number, renumbered};
use agc::regs::Regs;
use agc::space::Space;
use agc::tape::{Op, Snapshot, Space as Regions, Span};
use gpu::{Access, Format, Gpu, Image, ImageDesc, ImageKind, Pipeline, Region, Slots, View, ViewDesc, ViewKind, usage};
use std::sync::Arc;
use upscale::{Backend, Frame, Img, Key, Method};

/// The steps of a frame's end that matter here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// The anti-aliasing (a compute program).
    Resolve,
    /// The scene put together (a pixel program).
    Composite,
    /// The composite and the interface to the display (a pixel program; HDR10's is one of its own).
    Output,
}

/// Their programs: how many words, and the digest's first 16 digits (`agc::programs::digest_of`). The composite and the output pass have
/// several (the settings' effects; HDR10, a picture as large as the display's): all of the game's, their tables alike in what is
/// used here (`agc/examples/whatis.rs`, 2026-12-23). The game's second anti-aliasing program, which knows no motion, is left alone.
const STEPS: [(usize, u64, Step); 12] = [
    (849, 0x728c_69d5_488c_b318, Step::Resolve),
    (695, 0x774c_366a_c2ef_71cd, Step::Composite),
    (675, 0x0498_96d7_7877_17d3, Step::Composite),
    (684, 0x1bf7_fa02_4a7e_d9db, Step::Composite),
    (712, 0x32bf_3303_caf4_51a0, Step::Composite),
    (701, 0xd43d_3a4f_5168_3dc6, Step::Composite),
    (238, 0xba45_706d_879f_7239, Step::Output),
    (273, 0xc04c_9dbd_4e51_b568, Step::Output),
    (185, 0x76e9_ded3_6515_d54b, Step::Output),
    (126, 0x2f3e_dcbd_a7c4_4d99, Step::Output),
    (90, 0xcf40_85f2_ceb7_54e1, Step::Output),
    (38, 0x2a2a_73ed_6df5_e9cd, Step::Output),
];

const COLOR: u64 = 0x70;
const MOTION: u64 = 0xB0;
const MASK: u64 = 0xD0;
const VALUES: u64 = 0xF0;
const OUTPUT: u64 = 0x100;

/// What a run of the step names.
#[derive(Clone)]
pub struct Named {
    pub color: Arc<Tex>,
    pub depth: Arc<Tex>,
    pub motion: Arc<Tex>,
    pub mask: Arc<Tex>,
    pub output: Arc<Tex>,
    /// Their numbers in the card's table, in that order.
    numbers: [u32; 5],
    /// Where the exposure lies, as the game knows it.
    pub exposure: u64,
    pub size: (u32, u32),
    /// The descriptor of what it writes.
    words: [u32; 8],
}

type Read<'a> = &'a dyn Fn(u64, &mut [u32]) -> bool;

fn address(w: &[u32]) -> u64 {
    w[0] as u64 | (w[1] as u64 & 0xFFFF) << 32
}

/// A descriptor of the same kind over other memory, of another size, carrying number `n`.
fn turned(w: &[u32; 8], base: u64, size: (u32, u32), n: u32) -> [u32; 8] {
    let mut v = renumbered(w, n);
    let (x, y) = (size.0 - 1, size.1 - 1);
    v[0] = (base >> 8) as u32;
    v[1] = v[1] & !0xC000_00FF | (base >> 40) as u32 & 0xFF | x << 30;
    v[2] = v[2] & !(0xFFF | 0x3FFF << 14) | x >> 2 & 0xFFF | y << 14;
    v
}

fn found(images: &Images, w: &[u32; 8]) -> Option<Arc<Tex>> {
    let all = images.all_at(TDesc::decode(w).base);
    let n = number(w);
    all.iter().find(|x| n != 0 && x.has_number(n)).or(all.first()).cloned()
}

impl Named {
    /// `user`: the step's user data; `drawn`: the colour and depth targets last drawn into together (the scene's depth is the one that
    /// went with its picture; the step's own registers name none any more, and its descriptor lies where only the card may see it).
    pub fn read(images: &Images, read: &dyn Fn(u64, &mut [u32]) -> bool, user: [u32; 2], drawn: &[(u64, u64)]) -> Result<Named, String> {
        let at = |a: u64| -> Result<u64, String> {
            let mut w = [0u32; 2];
            read(a, &mut w).then(|| w[0] as u64 | (w[1] as u64 & 0xFFFF) << 32).ok_or_else(|| format!("nothing to read at {a:#x}"))
        };
        let table = at((user[0] as u64 | (user[1] as u64 & 0xFFFF) << 32) + 8)?;
        let image = |off: u64, what: &str| -> Result<(Arc<Tex>, u32, [u32; 8]), String> {
            let mut w = [0u32; 8];
            if !read(table + off, &mut w) {
                return Err(format!("no descriptor of the {what} at {:#x}", table + off));
            }
            let x = found(images, &w).ok_or_else(|| format!("no image for the {what} at {:#x}", TDesc::decode(&w).base))?;
            let n = number(&w);
            let n = if n != 0 { n } else { x.first };
            Ok((x, n, w))
        };
        let (color, c, _) = image(COLOR, "picture")?;
        let (motion, m, _) = image(MOTION, "motion")?;
        let (mask, k, _) = image(MASK, "mask")?;
        let (output, o, words) = image(OUTPUT, "result")?;
        let size = (color.t.width, color.t.height);
        let base = color.t.base;
        let depth = drawn
            .iter()
            .rev()
            .filter(|p| p.0 == base)
            .chain(drawn.iter().rev())
            .filter_map(|p| images.target_at(p.1, size.0, size.1, Kind::Depth))
            .find(|x| (x.t.width, x.t.height) == size)
            .ok_or_else(|| format!("no depth image of {}x{} drawn with the picture at {base:#x} ({} pairs of targets)", size.0, size.1, drawn.len()))?;
        for (x, what) in [(&depth, "depth"), (&motion, "motion"), (&mask, "mask"), (&output, "result")] {
            if (x.t.width, x.t.height) != size {
                return Err(format!("the {what} is {}x{}, the picture {}x{}", x.t.width, x.t.height, size.0, size.1));
            }
        }
        let d = depth.first;
        Ok(Named { color, depth, motion, mask, output, numbers: [c, d, m, k, o], exposure: at(table + VALUES)?, size, words })
    }
}

/// How the picture is to be made.
#[derive(Clone, Copy, Debug)]
pub struct Ask {
    pub method: Method,
    /// How large the picture is to be; the scene's own size, or larger.
    pub output: (u32, u32),
    /// DLSS's model (its preset's number; 0: NVIDIA's choice).
    pub preset: u32,
    pub jitter: (f32, f32),
    /// How far things went since the picture the upscaler made last, for how far the frame says they went since the one before it (1: all the
    /// way; less with pictures between frames, which it makes too).
    pub went: f32,
    /// What came before says nothing about this frame.
    pub reset: bool,
    /// For a picture between two frames: the upscaler that made the frame's makes it too, and none is made or put away for it.
    pub again: bool,
    /// The scene's picture as it was drawn in place of the upscaler's (a test: how far each frame was moved).
    pub raw: bool,
    /// How much the picture is sharpened (0: not at all).
    pub crisp: f32,
    pub dt_ms: f32,
    /// The camera's planes and its vertical field of view (radians).
    pub near: f32,
    pub far: f32,
    pub fov_y: f32,
}

/// An image of the port's own, readable and writable by programs under one number. (Let go of in this order: `gpu::Gpu::goes`.)
struct Own {
    slots: Slots,
    view: View,
    image: Image,
}

impl Own {
    fn new(gpu: &'static Gpu, format: Format, size: (u32, u32)) -> Result<Own, String> {
        let u = usage::SAMPLED | usage::STORAGE;
        let image = gpu.image(&ImageDesc { kind: ImageKind::D2, format, width: size.0, height: size.1, depth: 1, layers: 1, mips: 1, samples: 1, usage: u, cube: false, recast: false })?;
        let view = gpu.view(&image, &ViewDesc { kind: ViewKind::D2, format, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: gpu::IDENTITY, usage: u })?;
        let slots = gpu.slots(1)?;
        gpu.put(&[(slots.first, &view, false), (slots.first, &view, true)]);
        Ok(Own { image, view, slots })
    }
    fn img(&self) -> Img {
        Img::of(&self.image, &self.view)
    }
}

struct Made {
    method: Method,
    key: Key,
    backend: Box<dyn Backend>,
    color: Own,
    depth: Own,
    motion: Own,
    mask: Own,
    exposure: Own,
    output: Own,
    /// Its images hold nothing yet; the upscaler has no past.
    fresh: bool,
}

/// An upscaler being made on a thread of its own (its library loaded, its programs compiled: up to some seconds).
struct Making {
    method: Method,
    key: Key,
    thread: std::thread::JoinHandle<Result<Box<dyn Backend>, String>>,
}

/// What the last passes are drawn with when the picture is larger than the scene was drawn.
struct Larger {
    render: (u32, u32),
    output: (u32, u32),
    /// The upscaler's picture, the composite, the depth of field's tiles; the first one's descriptor.
    up: Arc<Tex>,
    composite: Arc<Tex>,
    tiles: Option<(Arc<Tex>, [u32; 8])>,
    words: [u32; 8],
    /// This frame's so far: where the game's step wrote, then where its composite went.
    result: u64,
    into: u64,
}

/// What generated pictures are made from besides the finished ones (`upscale::generate`).
#[derive(Default)]
struct ForGenerated {
    /// Asked for.
    wanted: bool,
    /// The output pass was drawn without the interface since it was last asked.
    drawn: std::sync::atomic::AtomicBool,
    /// The scene's size; its depth and motion as they are read; nothing in them yet.
    moved: Option<((u32, u32), Own, Own, bool)>,
    bare: Option<Bare>,
    /// How much of the scene the interface covers in the last picture recorded, as large as its layer; nothing in it yet. (Taken in the frame itself. Until 2026-12-28 the layer was asked when the generated
    /// pictures were made, which is after the engine has emptied it for the next frame: all the scene behind differed in was laid over the interface at full strength. Hardly anybody saw it on a few bars, but the
    /// loading screens' fog covers everything, and what came into the level behind it stood in it for a picture.)
    cover: Option<((u32, u32), Own, bool)>,
}

/// The finished picture without the interface: the output pass drawn once more with an empty layer.
struct Bare {
    /// Of the display's picture.
    size: (u32, u32),
    format: u16,
    picture: Arc<Tex>,
    /// The layer with nothing on it, and its descriptor; whether that is cleared.
    empty: Arc<Tex>,
    words: [u32; 8],
    clear: bool,
}

/// Memory of the port's own that the game's programs read: tables for so many draws, one after another, and behind them addresses that
/// stand for the port's images.
struct Tables {
    guest: u64,
    host: *mut u8,
    turn: u64,
}
// SAFETY: written by whoever holds it.
unsafe impl Send for Tables {}
const TABLES: u64 = 128;
const TABLE: u64 = 0x800;
const IMAGES: u64 = 0x8_0000;

impl Tables {
    /// `w` where a program finds it: the address.
    fn put(&mut self, w: &[u32]) -> u64 {
        assert!(w.len() as u64 * 4 <= TABLE);
        let at = self.turn % TABLES * TABLE;
        self.turn += 1;
        // SAFETY: inside the megabyte, ours; the draws that read this place before are frames back.
        unsafe { std::ptr::copy_nonoverlapping(w.as_ptr(), self.host.add(at as usize) as *mut u32, w.len()) };
        self.guest + at
    }
}

pub struct Resolve {
    gpu: &'static Gpu,
    larger: Option<Larger>,
    /// The interface's layer drawn smaller, and its descriptor.
    layer: Option<(Arc<Tex>, [u32; 8])>,
    small: Pipeline,
    tables: Option<Tables>,
    inputs: Pipeline,
    merge: Pipeline,
    made: Option<Made>,
    making: Option<Making>,
    /// Upscalers of other sizes, by the submission after which the card is done with them.
    old: Vec<(gpu::Point, Box<dyn Backend>)>,
    /// What the inputs' program counted of what had no number, on the card and as the processor reads it; whether there is nothing in it yet.
    wrong: Option<(gpu::Buffer, gpu::Buffer, bool)>,
    /// How many pictures were recorded.
    given: u32,
    generated: ForGenerated,
    moves: Pipeline,
    over: Pipeline,
    cover: Pipeline,
}

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

impl Resolve {
    pub fn new(gpu: &'static Gpu) -> Result<Resolve, String> {
        let program = |b: &[u8]| gpu.module(&words(b)).and_then(|m| gpu.compute(&m, 0));
        Ok(Resolve { gpu, larger: None, tables: None, layer: None, small: program(include_bytes!("../shaders/layer.comp.spv"))?, inputs: program(include_bytes!("../shaders/inputs.comp.spv"))?, merge: program(include_bytes!("../shaders/merge.comp.spv"))?, made: None, making: None, old: Vec::new(), wrong: None, given: 0, generated: ForGenerated::default(), moves: program(include_bytes!("../shaders/moves.comp.spv"))?, over: program(include_bytes!("../shaders/over.comp.spv"))?, cover: program(include_bytes!("../shaders/cover.comp.spv"))? })
    }

    /// The images of a larger picture go, once no work under way holds them.
    fn let_go(&mut self, images: &Images) {
        if self.larger.take().is_some()
            && let Some(t) = &self.tables
        {
            images.forget(t.guest + IMAGES, 3 * 0x1000);
        }
    }

    /// The upscaler lets go of all it holds (another choice, a change of size).
    pub fn rest(&mut self, images: &Images) {
        self.let_go(images);
        if let Some(m) = self.made.take() {
            self.old.push((self.gpu.point(), m.backend));
        }
    }

    fn tables(&mut self, space: &Space) -> Result<&mut Tables, String> {
        if self.tables.is_none() {
            let (guest, host) = space.mine()?;
            self.tables = Some(Tables { guest, host, turn: 0 });
        }
        Ok(self.tables.as_mut().unwrap())
    }

    /// The images of a picture larger than the scene was drawn.
    fn larger(&mut self, images: &Images, space: &Space, n: &Named, output: (u32, u32)) -> Result<(), String> {
        if self.larger.as_ref().is_some_and(|l| (l.render, l.output) == (n.size, output)) {
            return Ok(());
        }
        self.let_go(images);
        let base = self.tables(space)?.guest + IMAGES;
        let own = |k: u64, kind: Kind| images.make(&turned(&n.words, base + k * 0x1000, output, 0), How { kind, written: true, stencil: None, by_slices: false, real: None }, 0);
        let (up, composite) = (own(0, Kind::Color)?, own(1, Kind::Color)?);
        let words = turned(&n.words, up.t.base, output, up.first);
        self.larger = Some(Larger { render: n.size, output, up, composite, tiles: None, words, result: 0, into: 0 });
        Ok(())
    }

    // --- For generated pictures -------------------------------------------------------------------------------------------------

    /// Whether what they need is made from here on, with every picture; let go otherwise.
    pub fn for_generated(&mut self, images: &Images, on: bool) {
        self.generated.wanted = on;
        if !on {
            self.generated.moved = None;
            self.generated.cover = None;
            if self.generated.bare.take().is_some() && let Some(t) = &self.tables {
                images.forget(t.guest + IMAGES + 4 * 0x1000, 2 * 0x1000);
            }
        }
    }

    /// The scene's depth and motion of the last picture recorded, and its size.
    pub fn moved(&self) -> Option<(Img, Img, (u32, u32))> {
        self.generated.moved.as_ref().map(|m| (m.1.img(), m.2.img(), m.0))
    }

    /// The last picture recorded without its interface.
    pub fn bare(&self) -> Option<&Arc<Tex>> {
        self.generated.bare.as_ref().filter(|b| !b.clear).map(|b| &b.picture)
    }

    /// Whether it was recorded since this was last asked.
    pub fn bare_drawn(&self) -> bool {
        self.generated.drawn.swap(false, std::sync::atomic::Ordering::Relaxed)
    }

    /// Lays the interface over the generated picture with number `made`: `whole` and `plain`, as large as that one, are the finished picture and the same without the interface; `hdr`: they are HDR10's.
    pub fn lay_over(&self, c: &mut gpu::Commands, size: (u32, u32), whole: u32, plain: u32, made: u32, hdr: bool) {
        let Some((l, cover, _)) = &self.generated.cover else { return };
        c.compute(&self.over, &[size.0, size.1, l.0, l.1, cover.slots.first, whole, plain, made, hdr as u32], size.0.div_ceil(8), size.1.div_ceil(8), 1);
    }

    /// Records how much the interface's layer with number `from` covers.
    fn put_cover(&mut self, c: &mut gpu::Commands, from: u32, size: (u32, u32)) -> Result<(), String> {
        let g = &mut self.generated;
        if g.cover.as_ref().is_none_or(|x| x.0 != size) {
            g.cover = Some((size, Own::new(self.gpu, Format::R8, size)?, true));
        }
        let x = g.cover.as_mut().unwrap();
        c.label("what the interface covers");
        c.image(&x.1.image, if std::mem::take(&mut x.2) { Access::Nothing } else { Access::Work }, Access::Compute);
        c.barriers();
        c.compute(&self.cover, &[size.0, size.1, from, x.1.slots.first], size.0.div_ceil(8), size.1.div_ceil(8), 1);
        c.image(&x.1.image, Access::Compute, Access::Work);
        c.barriers();
        c.label_end();
        Ok(())
    }

    /// Records the depth and motion of the picture whose step names `n`.
    fn put_moves(&mut self, c: &mut gpu::Commands, n: &Named) -> Result<(), String> {
        let g = &mut self.generated;
        if g.moved.as_ref().is_none_or(|m| m.0 != n.size) {
            g.moved = Some((n.size, Own::new(self.gpu, Format::R32F, n.size)?, Own::new(self.gpu, Format::RG16F, n.size)?, true));
        }
        let m = g.moved.as_mut().unwrap();
        let from = if std::mem::take(&mut m.3) { Access::Nothing } else { Access::Work };
        c.image(&m.1.image, from, Access::Compute);
        c.image(&m.2.image, from, Access::Compute);
        c.barriers();
        c.compute(&self.moves, &[n.size.0, n.size.1, n.numbers[1], n.numbers[2], m.1.slots.first, m.2.slots.first], n.size.0.div_ceil(8), n.size.1.div_ceil(8), 1);
        Ok(())
    }

    /// The same as work of its own behind the step, where no upscaler has any there.
    pub fn moves(&mut self, n: Named) -> Result<Behind, String> {
        let mut c = self.gpu.commands()?;
        c.label("for generated pictures");
        self.put_moves(&mut c, &n)?;
        c.buffers(Access::Work, Access::Work);
        c.barriers();
        c.label_end();
        Ok(Behind { work: c.finish(), held: vec![n.depth, n.motion], comes: Comes::Anew })
    }

    /// Points of the pictures that had no number so far, frames whose exposure was none (as the card had counted a few frames ago).
    pub fn wrong(&self) -> [u32; 2] {
        let n = self.counted();
        [n[0], n[1]]
    }

    /// The upscalers' pictures recorded so far, and how many the card has made of them: those under way are missing, no others.
    pub fn given(&self) -> (u32, u32) {
        (self.given, self.counted()[2])
    }

    fn counted(&self) -> [u32; 3] {
        // SAFETY: mapped, as large; the card writes it now and then.
        self.wrong.as_ref().map_or([0; 3], |w| unsafe { (w.1.ptr() as *const [u32; 3]).read_volatile() })
    }

    /// The commands that make the picture anew behind the step (`n`), in its place; `exposure`: where the card finds the exposure (0:
    /// nowhere). They go to the queue the step ran in, behind it. None: the upscaler is still being made, the game's own picture stays.
    pub fn behind(&mut self, images: &Images, space: &Space, n: Named, a: &Ask) -> Result<Option<Behind>, String> {
        // (Its commands may still wait to be sent.)
        let gpu = self.gpu;
        self.old.retain_mut(|o| !gpu.passed(&mut o.0));
        let exposure = space.device(n.exposure).unwrap_or(0);
        let output = (a.output.0.max(n.size.0), a.output.1.max(n.size.1));
        // (XeSS keeps to an exposure of its own.)
        let key = Key { render: n.size, output, ldr: false, exposed: exposure != 0 && a.method != Method::Xess, masked: true, preset: a.preset };
        if self.made.as_ref().is_none_or(|m| (m.method, m.key) != (a.method, key)) {
            // (Its work would take the place of the frame's own, which had none: it would never reach the card. An upscaler that began in
            // such a picture was never set up: DLSS black, or its first picture for good, until 2026-12-24.)
            if a.again {
                return Ok(None);
            }
            self.rest(images);
            let making = match self.making.take() {
                Some(x) if (x.method, x.key) == (a.method, key) => x,
                other => {
                    // (One of another size or kind still under way: let go once it is there.)
                    if let Some(x) = other {
                        std::thread::spawn(move || drop(x.thread.join()));
                    }
                    let (m, k) = (a.method, key);
                    Making { method: m, key, thread: std::thread::Builder::new().name("upscaler".into()).spawn(move || upscale::make(m, k)).map_err(|e| e.to_string())? }
                }
            };
            if !making.thread.is_finished() {
                self.making = Some(making);
                return Ok(None);
            }
            let backend = making.thread.join().map_err(|_| "its making ended early".to_string())??;
            let own = |f: Format, s: (u32, u32)| Own::new(self.gpu, f, s);
            self.made = Some(Made {
                method: a.method,
                key,
                backend,
                color: own(Format::RGBA16F, n.size)?,
                depth: own(Format::R32F, n.size)?,
                motion: own(Format::RG16F, n.size)?,
                mask: own(Format::R8, n.size)?,
                exposure: own(Format::R32F, (1, 1))?,
                output: own(Format::RGBA16F, key.output)?,
                fresh: true,
            });
        }
        // Where it goes: into the step's result, or into an image of its own size the last passes are pointed to.
        let to = if output == n.size {
            self.let_go(images);
            n.numbers[4]
        } else {
            self.larger(images, space, &n, output)?;
            let l = self.larger.as_mut().unwrap();
            (l.result, l.into) = (n.output.t.base, 0);
            l.up.first
        };
        if self.wrong.is_none() {
            self.wrong = Some((gpu.buffer(16)?, gpu.readback_buffer(16)?, true));
        }
        let (wrong, told, new) = self.wrong.as_mut().map(|w| (&w.0, &w.1, std::mem::take(&mut w.2))).unwrap();
        let m = self.made.as_mut().unwrap();
        let mut c = self.gpu.commands()?;
        c.label("the upscaler");
        if new {
            c.fill_buffer(wrong, 0, 16, 0);
            c.buffers(Access::CopyTo, Access::Compute);
        }
        let own = [&m.color, &m.depth, &m.motion, &m.mask, &m.exposure, &m.output];
        for x in own {
            // (Their first use: into the layout every image here keeps.)
            c.image(&x.image, if m.fresh { Access::Nothing } else { Access::Compute }, Access::Compute);
        }
        c.barriers();
        let groups = |s: (u32, u32)| (s.0.div_ceil(8), s.1.div_ceil(8));
        // (The program always gets an address it can read: zeros where the game keeps no exposure.)
        let at = if exposure == 0 { space.zero().address } else { exposure };
        let (e, how) = ([at as u32, (at >> 32) as u32], m.fresh as u32 | ((exposure == 0) as u32) << 1);
        let g = groups(n.size);
        let w = [wrong.address as u32, (wrong.address >> 32) as u32];
        let to_ = [&m.color, &m.depth, &m.motion, &m.mask, &m.exposure].map(|o| o.slots.first);
        c.compute(&self.inputs, &[n.size.0, n.size.1, e[0], e[1], w[0], w[1], n.numbers[0], n.numbers[1], n.numbers[2], n.numbers[3], to_[0], to_[1], to_[2], to_[3], to_[4], how], g.0, g.1, 1);
        c.buffers(Access::Compute, Access::Work);
        c.buffers(Access::Work, Access::CopyFrom);
        c.barriers();
        c.copy_buffer(wrong, 0, told, 0, 16);
        let (color, depth, motion, mask, expo, output) = (m.color.img(), m.depth.img(), m.motion.img(), m.mask.img(), m.exposure.img(), m.output.img());
        let f = Frame {
            color: &color,
            mv: &motion,
            depth: &depth,
            mask: Some(&mask),
            exposure: key.exposed.then_some(&expo),
            output: &output,
            size: n.size,
            out_size: key.output,
            jitter: a.jitter,
            mv_scale: (a.went, a.went),
            reset: a.reset || m.fresh,
            dt_ms: a.dt_ms,
            near: a.near,
            far: a.far,
            fov_y: a.fov_y,
        };
        let mut r = Ok(());
        if !a.raw {
            c.lend(|cb| r = m.backend.evaluate(cb, &f));
        }
        r?;
        let from = if a.raw { n.numbers[0] } else { m.output.slots.first };
        m.fresh = false;
        c.buffers(Access::All, Access::Compute);
        c.barriers();
        if self.generated.wanted {
            // (Behind the upscaler: the same step's depth and motion.)
            self.put_moves(&mut c, &n)?;
        }
        let m = self.made.as_mut().unwrap();
        let g = groups(key.output);
        let scale = (n.size.0 as f32 / key.output.0 as f32, n.size.1 as f32 / key.output.1 as f32);
        c.compute(&self.merge, &[key.output.0, key.output.1, scale.0.to_bits(), scale.1.to_bits(), from, n.numbers[4], to, m.exposure.slots.first, if a.raw { 0 } else { a.crisp.to_bits() }], g.0, g.1, 1);
        c.buffers(Access::Work, Access::Work);
        c.barriers();
        c.label_end();
        let mut held = vec![n.color, n.depth, n.motion, n.mask, n.output];
        held.extend(self.larger.as_ref().map(|l| l.up.clone()));
        self.given = self.given.wrapping_add(1);
        Ok(Some(Behind { work: c.finish(), held, comes: Comes::Anew }))
    }

    /// Around the scene's composite, with a larger picture behind the anti-aliasing of this frame: the same draw once more, at its size.
    pub fn composite(&mut self, images: &Images, read: Read, r: &Regs, op: Op, words: &[u32]) -> Option<Around> {
        let (l, tables) = (self.larger.as_mut()?, self.tables.as_mut()?);
        let g = Gfx::of(r).ok()?;
        let into = g.colors[0].filter(|t| (t.width, t.height) == l.render)?;
        // Its table: the view's constants, the pass's own, the samplers.
        let (mut u, mut p) = ([0u32; 6], [0u32; 0x1A0 / 4]);
        if !read(address(&g.ps.user), &mut u) || !read(address(&u[2..]), &mut p) {
            return None;
        }
        let image = |p: &[u32], at: usize| -> [u32; 8] { p[at / 4..at / 4 + 8].try_into().unwrap() };
        let (picture, small) = (image(&p, 0xC0), image(&p, 0x100));
        if l.result == 0 || TDesc::decode(&picture).base != l.result {
            return None;
        }
        // The depth of field's tiles, one for 16x16 points, as many as the larger picture has.
        let tile = |s: (u32, u32)| (s.0.div_ceil(16), s.1.div_ceil(16));
        let from = found(images, &small).filter(|x| (x.t.width, x.t.height) == tile(l.render))?;
        let (tw, th) = tile(l.output);
        if l.tiles.is_none() {
            let base = tables.guest + IMAGES + 2 * 0x1000;
            let x = images.make(&turned(&small, base, (tw, th), 0), How { kind: Kind::Color, written: true, stencil: None, by_slices: false, real: None }, 0).ok()?;
            let w = turned(&small, base, (tw, th), x.first);
            l.tiles = Some((x, w));
        }
        let (tiles, tiles_words) = l.tiles.clone()?;
        let mut c = self.gpu.commands_again(gpu::Queue::Main).ok()?;
        c.label("the depth of field's tiles, enlarged");
        c.image(&from.image, Access::Work, Access::CopyFrom);
        c.image(&tiles.image, Access::Work, Access::CopyTo);
        c.barriers();
        let whole = |s: (u32, u32)| Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [s.0, s.1, 1] };
        c.blit(&from.image, &whole(tile(l.render)), &tiles.image, &whole((tw, th)), false);
        c.image(&from.image, Access::CopyFrom, Access::Work);
        c.image(&tiles.image, Access::CopyTo, Access::Work);
        c.barriers();
        c.label_end();
        // The draw's table with the larger picture and those tiles in it.
        p[0xC0 / 4..0xE0 / 4].copy_from_slice(&l.words);
        p[0x100 / 4..0x120 / 4].copy_from_slice(&tiles_words);
        let pass = tables.put(&p);
        (u[2], u[3]) = (pass as u32, u[3] & 0xFFFF_0000 | (pass >> 32) as u32);
        let user = tables.put(&u);
        // The draw again: into the larger image, over all of it.
        let (w, h) = l.output;
        let scale = (w as f32 / l.render.0 as f32, h as f32 / l.render.1 as f32);
        let c0 = |i: u32| r.ctx[i as usize];
        let float = |i: u32, k: f32| (f32::from_bits(c0(i)) * k).to_bits();
        let base = l.composite.t.base;
        let v = cx::PA_CL_VPORT_XSCALE;
        let sets: Vec<(u32, Vec<u32>)> = vec![
            (cx::CB_COLOR0_BASE, vec![(base >> 8) as u32]),
            (cx::CB_COLOR0_BASE_EXT, vec![(base >> 40) as u32]),
            (cx::CB_COLOR0_ATTRIB2, vec![c0(cx::CB_COLOR0_ATTRIB2) & !0x0FFF_FFFF | (w - 1) << 14 | (h - 1)]),
            (cx::CB_COLOR0_VIEW, vec![0]),
            (cx::DB_DEPTH_CONTROL, vec![0]),
            (v, vec![float(v, scale.0), float(v + 1, scale.0), float(v + 2, scale.1), float(v + 3, scale.1)]),
            (cx::PA_SC_SCREEN_SCISSOR_TL, vec![0, w | h << 16]),
            (cx::PA_SC_WINDOW_SCISSOR_TL, vec![1 << 31, w | h << 16]),
            (cx::PA_SC_GENERIC_SCISSOR_TL, vec![1 << 31, w | h << 16]),
            (cx::PA_SC_VPORT_SCISSOR_0_TL, vec![1 << 31, w | h << 16]),
        ];
        let set = |space: Regions, reg: u32| Op::Set { space, reg, words: Span::default(), filled: false, index: false };
        let mut list: Vec<(Op, Vec<u32>)> = sets.iter().map(|(i, w)| (set(Regions::Context, *i), w.clone())).collect();
        list.push((set(Regions::Sh, sh::PS_USER_DATA_0), vec![user as u32, (user >> 32) as u32]));
        list.push((op, words.to_vec()));
        list.extend(sets.iter().map(|(i, w)| (set(Regions::Context, *i), (0..w.len() as u32).map(|k| c0(i + k)).collect())));
        list.push((set(Regions::Sh, sh::PS_USER_DATA_0), g.ps.user[..2].to_vec()));
        l.into = into.base;
        Some(Around { first: Some(Behind { work: c.finish(), held: vec![from, tiles, l.up.clone(), l.composite.clone()], comes: Comes::Again }), before: None, after: Some(Snapshot::own(&list)) })
    }

    /// The interface's layer `w` drawn at `interface` of its size, as large as the frame it goes over (`into`): the work, and the descriptor of what it goes into.
    fn smaller(&mut self, images: &Images, w: &[u32; 8], interface: f32, into: (u32, u32)) -> Option<(Behind, [u32; 8])> {
        let from = found(images, w)?;
        // (Its own, where it is smaller than the engine knows: the program goes by points.)
        let (size, told) = (from.size(0), (from.t.width, from.t.height));
        if self.layer.as_ref().is_none_or(|l| (l.0.size(0), l.0.t.width, l.0.t.height) != (into, told.0, told.1)) {
            let base = self.tables.as_ref()?.guest + IMAGES + 3 * 0x1000;
            images.forget(base, 0x1000);
            let how = How { kind: Kind::Color, written: true, stencil: None, by_slices: false, real: (into != told).then_some(into) };
            let x = images.make(&turned(w, base, told, 0), how, 0).ok()?;
            let words = turned(w, base, told, x.first);
            self.layer = Some((x, words));
        }
        let (to, words) = self.layer.clone()?;
        let n = number(w);
        let mut c = self.gpu.commands().ok()?;
        c.label("the interface, smaller");
        c.compute(&self.small, &[size.0, size.1, into.0, into.1, (1.0 / interface.max(0.1)).to_bits(), if n != 0 { n } else { from.first }, to.first], into.0.div_ceil(8), into.1.div_ceil(8), 1);
        c.buffers(Access::Work, Access::Work);
        c.barriers();
        c.label_end();
        let mut held = vec![from, to.clone()];
        if self.generated.wanted {
            held.extend(self.empty(&mut c));
            self.put_cover(&mut c, to.first, to.size(0)).ok()?;
        }
        // (A picture between frames has the interface as the frame left it.)
        Some((Behind { work: c.finish(), held, comes: Comes::Never }, words))
    }

    /// Empties the layer that stands for no interface, once.
    fn empty(&mut self, c: &mut gpu::Commands) -> Option<Arc<Tex>> {
        let b = self.generated.bare.as_mut().filter(|b| b.clear)?;
        b.clear = false;
        c.label("an empty interface");
        c.image(&b.empty.image, Access::Work, Access::CopyTo);
        c.barriers();
        c.clear_color(&b.empty.image, 0, 1, [0.0; 4]);
        c.image(&b.empty.image, Access::CopyTo, Access::Work);
        c.barriers();
        c.label_end();
        Some(b.empty.clone())
    }

    /// The finished picture's twin without the interface, for the output pass that draws into `g`'s target with the interface's layer `w`: its address, the empty layer's descriptor, and what goes before the pass:
    /// that layer emptied at first, and how much the interface's covers, where nobody has recorded that already (`covered`).
    fn without(&mut self, images: &Images, g: &Gfx, template: &[u32; 8], w: &[u32; 8], covered: bool) -> Option<(u64, [u32; 8], Option<Behind>)> {
        let into = g.colors[0]?;
        let shown = images.target_at(into.base, into.width, into.height, Kind::Color)?;
        let (size, format) = ((into.width, into.height), shown.t.format);
        let base = self.tables.as_ref()?.guest + IMAGES + 4 * 0x1000;
        let layer = found(images, w)?;
        let n = number(w);
        let n = if n != 0 { n } else { layer.first };
        if self.generated.bare.as_ref().is_none_or(|b| (b.size, b.format, b.picture.real) != (size, format, shown.real)) {
            self.generated.bare = None;
            images.forget(base, 2 * 0x1000);
            let how = || How { kind: Kind::Color, written: true, stencil: None, by_slices: false, real: None };
            let mut t = turned(template, base, size, 0);
            t[1] = t[1] & !(0x1FF << 20) | (format as u32 & 0x1FF) << 20;
            // (As large as the frame's own image.)
            let picture = images.make(&t, How { real: shown.real, ..how() }, 0).ok()?;
            let small = turned(w, base + 0x1000, (8, 8), 0);
            let empty = images.make(&small, how(), 0).ok()?;
            let words = turned(w, base + 0x1000, (8, 8), empty.first);
            self.generated.bare = Some(Bare { size, format, picture, empty, words, clear: true });
        }
        let mut first = None;
        if !covered {
            let mut c = self.gpu.commands().ok()?;
            let mut held = vec![layer.clone()];
            held.extend(self.empty(&mut c));
            // (What drew the layer is done with it.)
            c.buffers(Access::Work, Access::Work);
            c.barriers();
            self.put_cover(&mut c, n, layer.size(0)).ok()?;
            first = Some(Behind { work: c.finish(), held, comes: Comes::Never });
        }
        // (Not emptied yet, and the work that goes before the pass is recorded already: the next frame's turn.)
        let b = self.generated.bare.as_ref().filter(|b| !b.clear)?;
        self.generated.drawn.store(true, std::sync::atomic::Ordering::Relaxed);
        Some((b.picture.t.base, b.words, first))
    }

    /// Around the pass that brings the composite and the interface to the display: pointed at the larger composite, where this frame has
    /// one, and at the interface drawn at `interface` of its size, where that isn't 1. For generated pictures it is drawn once more without the interface
    /// (`op` and `words` draw it).
    #[allow(clippy::too_many_arguments)]
    pub fn output(&mut self, images: &Images, space: &Space, read: Read, r: &Regs, op: Op, words: &[u32], interface: f32) -> Option<Around> {
        if self.larger.as_ref().is_none_or(|l| l.into == 0) && interface >= 1.0 && !self.generated.wanted {
            return None;
        }
        self.tables(space).ok()?;
        let ps = agc::draws::Stage::both(r).1;
        // Its table: the pass's own, the samplers. The pass's: the composite's size and what one point of it is, further on the images.
        let (mut u, mut p) = ([0u32; 4], [0u32; 0x60 / 4]);
        if !read(address(&ps.user), &mut u) || !read(address(&u), &mut p) {
            return None;
        }
        let picture: [u32; 8] = p[0x40 / 4..0x60 / 4].try_into().unwrap();
        let size = |v: (u32, u32)| [v.0 as f32, v.1 as f32, 1.0 / v.0 as f32, 1.0 / v.1 as f32].map(f32::to_bits);
        let mut any = false;
        if let Some(l) = self.larger.as_mut().filter(|l| l.into != 0 && TDesc::decode(&picture).base == l.into) {
            // (Only the programs with a bicubic are told the size.)
            if p[..2] == size(l.render)[..2] {
                p[..4].copy_from_slice(&size(l.output));
            }
            p[0x40 / 4..0x60 / 4].copy_from_slice(&turned(&picture, l.composite.t.base, l.output, l.composite.first));
            l.into = 0;
            any = true;
        }
        let mut first = None;
        if interface < 1.0 {
            let w: [u32; 8] = p[0x20 / 4..0x40 / 4].try_into().unwrap();
            let frame = Gfx::of(r).ok().and_then(|g| g.colors[0]).and_then(|c| images.target_at(c.base, c.width, c.height, Kind::Color));
            if let Some((b, w)) = frame.and_then(|x| self.smaller(images, &w, interface, x.size(0))) {
                p[0x20 / 4..0x40 / 4].copy_from_slice(&w);
                (first, any) = (Some(b), true);
            }
        }
        // (The picture's own terms, without the interface.)
        let mut bare = None;
        if self.generated.wanted {
            let template: [u32; 8] = p[0x40 / 4..0x60 / 4].try_into().unwrap();
            let w: [u32; 8] = p[0x20 / 4..0x40 / 4].try_into().unwrap();
            if let Some((base, empty, clears)) = Gfx::of(r).ok().and_then(|g| self.without(images, &g, &template, &w, first.is_some())) {
                let mut q = p;
                q[0x20 / 4..0x40 / 4].copy_from_slice(&empty);
                bare = Some((base, q));
                first = first.or(clears);
            }
        }
        if !any && bare.is_none() {
            return None;
        }
        let tables = self.tables.as_mut()?;
        let mut table = |p: &[u32]| {
            let pass = tables.put(p);
            let mut u = u;
            (u[0], u[1]) = (pass as u32, u[1] & 0xFFFF_0000 | (pass >> 32) as u32);
            let user = tables.put(&u);
            vec![user as u32, (user >> 32) as u32]
        };
        let set = |space: Regions, reg: u32| Op::Set { space, reg, words: Span::default(), filled: false, index: false };
        let user = set(Regions::Sh, sh::PS_USER_DATA_0);
        let before = any.then(|| Snapshot::own(&[(user, table(&p))]));
        let mut after = Vec::new();
        if let Some((base, q)) = &bare {
            let c0 = |i: u32| r.ctx[i as usize];
            let at = [cx::CB_COLOR0_BASE, cx::CB_COLOR0_BASE_EXT].map(|i| set(Regions::Context, i));
            after.extend([(at[0], vec![(base >> 8) as u32]), (at[1], vec![(base >> 40) as u32]), (user, table(q)), (op, words.to_vec())]);
            after.extend([(at[0], vec![c0(cx::CB_COLOR0_BASE)]), (at[1], vec![c0(cx::CB_COLOR0_BASE_EXT)])]);
        }
        after.push((user, ps.user[..2].to_vec()));
        Some(Around { first, before, after: Some(Snapshot::own(&after)) })
    }
}

/// Where the interface's layer lies, as the output pass whose registers these are names it.
pub fn layer(read: Read, r: &Regs) -> Option<u64> {
    let ps = agc::draws::Stage::both(r).1;
    let (mut u, mut w) = ([0u32; 4], [0u32; 8]);
    (read(address(&ps.user), &mut u) && read(address(&u) + 0x20, &mut w)).then(|| TDesc::decode(&w).base)
}

/// The steps by their programs' words: each program looked at once.
#[derive(Default)]
pub struct Finder(agc::places::ByPlace<Option<Step>>);

impl Finder {
    /// Which step the program at `address` is, if one.
    pub fn step(&self, address: u64, read: Read) -> Option<Step> {
        self.0.get(address, read, || {
            STEPS.iter().find_map(|&(n, digest, step)| {
                let mut w = vec![0u32; n];
                (read(address, &mut w) && (agc::programs::digest_of(&w) >> 64) as u64 == digest).then_some(step)
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A descriptor of the game's (the anti-aliasing step's result in 8-1), pointed at other memory in another size.
    #[test]
    fn a_descriptor_turned_to_another_image() {
        let w = [0x18a1_1d00, 0xc47b_8f00, 0x0167_c27f, 0x91b0_0fac, 0, 0x0070_0000, 0x407b_0000, 0x0010_e463];
        let t = TDesc::decode(&w);
        assert_eq!((t.base, t.width, t.height), (0x18_a11d_0000, 2560, 1440));
        for size in [(3840, 2160), (853, 480), (7680, 4320), (1, 1), (240, 135)] {
            let v = turned(&w, 0x7F_FFF8_1000, size, 1234);
            let u = TDesc::decode(&v);
            assert_eq!((u.base, u.width, u.height, number(&v)), (0x7F_FFF8_1000, size.0, size.1, 1234));
            // (All else as the game has it.)
            assert_eq!((u.format, u.ty, u.levels(), u.layers(), v[3], v[4], v[6], v[7]), (t.format, t.ty, t.levels(), t.layers(), w[3], w[4], w[6], w[7]));
        }
    }
}
