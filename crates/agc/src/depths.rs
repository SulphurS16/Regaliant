//! Depth targets that compute programs write.
//!
//! On the console a depth target is memory like any other: a program reads the scene's depth, works out one half as large and writes that where another depth target
//! lies, against which things are drawn then. Here no program can write a depth image. What such a step wrote got lost until 2026-12-23: the particles at half
//! resolution were drawn over everything that stood before them, and the ambient shadows of characters, which read that depth, weren't there.
//!
//! So a depth target that a program writes gets a twin, an image of plain 32-bit numbers just as large. It stands in the table where programs *write* the texture by that
//! number; where they read it the depth image stays. Behind the step the twin goes over into the depth image. Which steps these are is seen by where the images they
//! write lie (`Twins::written`): no names, nothing about a game.
//!
//! (What was drawn into the target since isn't in the twin: a step that writes only a part of it would bring back what lay beside that before. None does.)

use crate::build::{Behind, Comes, Host};
use crate::images::{Images, Kind, TDesc, Tex, number};
use crate::places::Lies;
use crate::programs::eval_prov;
use crate::regs::ComputeRegs;
use gpu::{Access, Format, Gpu, ImageDesc, ImageKind, Queue, Region, Submission, View, ViewDesc, ViewKind, usage};
use rdna::analysis::{Prov, ResKind};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// A program's images that it writes: where their descriptors' words come from. (What lay there: another may come to.)
struct Writes {
    lies: Lies,
    images: Vec<Vec<Prov>>,
}

/// (Its images and whatever its work needs live as long as the depth image, `Tex::with`, which whoever does that work again holds. Until 2026-12-26 they went with the twin, and a picture in between could
/// still be on its way to them.)
struct Twin {
    of: Arc<Tex>,
    /// The numbers of the table it stands at.
    at: Vec<u32>,
    image: Arc<gpu::Image>,
    views: Arc<Vec<View>>,
    /// Over into the depth image, a level each: recorded once.
    over: Vec<Option<Submission>>,
}

/// What a level's way over needs as long as it is done again: the buffer in between, or where the twin is read and the depth image is drawn to.
#[allow(dead_code)]
enum Needs {
    Buffer(gpu::Buffer),
    Views(gpu::Slots, [View; 2]),
}

/// The pass that draws a twin into its depth image. (Until 2026-12-25 it went through a buffer, 136 us of every frame on an RTX 4090 for half the scene's size: the card gives up what it knows of a
/// depth image that is copied into.)
struct Drawn {
    vertex: gpu::Module,
    pixel: gpu::Module,
    /// By the depth's format.
    made: Vec<(Format, gpu::Pipeline)>,
}

impl Drawn {
    fn new(gpu: &'static Gpu) -> Result<Drawn, String> {
        let words = |b: &[u8]| -> Vec<u32> { b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() };
        Ok(Drawn { vertex: gpu.module(&words(include_bytes!("../shaders/depth.vert.spv")))?, pixel: gpu.module(&words(include_bytes!("../shaders/depth.frag.spv")))?, made: Vec::new() })
    }

    fn pipeline(&mut self, gpu: &'static Gpu, f: Format) -> Result<&gpu::Pipeline, String> {
        if !self.made.iter().any(|m| m.0 == f) {
            let p = gpu.graphics(&gpu::PipelineDesc { vertex: Some(&self.vertex), pixel: Some(&self.pixel), depth: f, samples: 1, ..Default::default() })?;
            self.made.push((f, p));
        }
        Ok(&self.made.iter().find(|m| m.0 == f).unwrap().1)
    }
}

/// This crate's own programs, made once and let go again: the driver compiles them, and what it made is kept for when they are needed. (The passes that draw a twin: the two formats the engine's depths have.)
pub fn own_programs(gpu: &'static Gpu) -> Result<(), String> {
    for words in [rdna::kernels::copies(), rdna::kernels::lod_report()] {
        gpu.compute(&gpu.module(&words)?, 0)?;
    }
    let mut d = Drawn::new(gpu)?;
    for f in [Format(20), Format::D32F] {
        d.pipeline(gpu, f)?;
    }
    Ok(())
}

/// What programs write, by where they lie.
#[derive(Default)]
pub struct Written {
    programs: HashMap<u64, Writes>,
}

impl Written {
    fn of(&mut self, host: &dyn Host, r: &ComputeRegs) -> &[Vec<Prov>] {
        let read = |a: u64, out: &mut [u32]| host.read(a, out);
        let readable = host.readable_dwords(r.address).min(crate::programs::MOST_DWORDS);
        let Some(lies) = Lies::now(r.address, readable, &read) else { return &[] };
        let known = self.programs.get(&r.address).is_some_and(|w| w.lies == lies);
        if !known {
            let words = crate::programs::Programs::code(r.address, readable, &read);
            self.programs.insert(r.address, Writes { lies, images: written_by(&words, r.rsrc2) });
        }
        &self.programs[&r.address].images
    }

    /// The images a step with these registers writes, as its descriptors say now.
    pub fn images(&mut self, host: &dyn Host, r: &ComputeRegs) -> Vec<TDesc> {
        let read = |a: u64, out: &mut [u32]| host.read(a, out);
        let l = self.of(host, r).iter().filter_map(|p| {
            let t: Vec<u32> = (0..8).filter_map(|k| eval_prov(&p[k], &r.user, r.address, &read)).collect();
            Some(TDesc::decode(&<[u32; 8]>::try_from(t).ok()?))
        });
        l.filter(|t| t.base != 0).collect()
    }
}

pub(crate) struct Twins {
    gpu: &'static Gpu,
    programs: Written,
    /// Where depth targets lie, as of the images' version.
    depths: (u64, HashSet<u64>),
    list: Vec<Twin>,
    drawn: Option<Drawn>,
    /// (`Host::switch("lostdepths")`: what such steps write gets lost, as before.)
    off: bool,
}

/// More at once than a game has: the oldest goes.
const MOST: usize = 16;

impl Twins {
    pub fn new(gpu: &'static Gpu, off: bool) -> Twins {
        Twins { gpu, programs: Written::default(), depths: (u64::MAX, HashSet::new()), list: Vec::new(), drawn: None, off }
    }

    /// The depth targets the program of these registers writes, each with the descriptor it writes it by.
    pub fn written(&mut self, host: &dyn Host, images: &Images, r: &ComputeRegs) -> Vec<(Arc<Tex>, [u32; 8])> {
        if self.off {
            return Vec::new();
        }
        let read = |a: u64, out: &mut [u32]| host.read(a, out);
        let written = self.programs.of(host, r);
        if written.is_empty() {
            return Vec::new();
        }
        let v = images.version();
        if self.depths.0 != v {
            self.depths = (v, images.all().iter().filter(|x| x.kind == Kind::Depth).map(|x| x.t.base).collect());
        }
        let mut out = Vec::new();
        for p in written {
            // (The first two words say where it lies: for most that is all.)
            let word = |k: usize| eval_prov(&p[k], &r.user, r.address, &read);
            let (Some(a), Some(b)) = (word(0), word(1)) else { continue };
            let base = TDesc::decode(&[a, b, 0, 0, 0, 0, 0, 0]).base;
            if !self.depths.1.contains(&base) {
                continue;
            }
            let t: Vec<u32> = (0..8).filter_map(word).collect();
            let Ok(t) = <[u32; 8]>::try_from(t) else { continue };
            // (Several textures may lie there, one at a time in use: the one it names by its number.)
            let n = number(&t);
            if let Some(x) = images.all_at(base).into_iter().find(|x| x.kind == Kind::Depth && (n == 0 || x.has_number(n))) {
                out.push((x, t));
            }
        }
        out
    }

    /// What goes behind a step that writes these, in the card's queue `queue`; from here on their twins stand in the table.
    pub fn behind(&mut self, l: &[(Arc<Tex>, [u32; 8])], queue: Queue) -> Result<Vec<Behind>, String> {
        if queue != Queue::Main && self.gpu.caps.beside {
            return Err("a depth target written on the queue beside, where none can be copied into".into());
        }
        l.iter().map(|(x, t)| self.one(x, t)).collect()
    }

    fn one(&mut self, x: &Arc<Tex>, t: &[u32; 8]) -> Result<Behind, String> {
        let i = match self.list.iter().position(|w| Arc::ptr_eq(&w.of, x)) {
            Some(i) => i,
            None => {
                let twin = Twin::new(self.gpu, x)?;
                if self.list.len() >= MOST {
                    self.list.remove(0);
                }
                self.list.push(twin);
                self.list.len() - 1
            }
        };
        let w = &mut self.list[i];
        let n = match number(t) {
            0 => x.first,
            n => n,
        };
        if !w.at.contains(&n) {
            w.stand(self.gpu, n);
        }
        let level = TDesc::decode(t).base_level.min(w.over.len() as u32 - 1);
        if self.drawn.is_none() {
            self.drawn = Some(Drawn::new(self.gpu)?);
        }
        Ok(Behind { work: w.over(self.gpu, level, self.drawn.as_mut().unwrap())?, held: vec![x.clone()], comes: Comes::Again })
    }
}

/// The images a program writes, by where their descriptors' words come from.
fn written_by(words: &[u32], rsrc2: u32) -> Vec<Vec<Prov>> {
    let Ok(insts) = rdna::decode_program(words) else { return Vec::new() };
    let plan = rdna::analysis::analyze(&insts, ((rsrc2 >> 1) & 0x1F).min(16) as u16, 0);
    plan.resources.into_iter().filter(|r| r.written && r.kind == ResKind::Image && r.dwords.len() == 8).map(|r| r.dwords).collect()
}

impl Twin {
    fn new(gpu: &'static Gpu, x: &Arc<Tex>) -> Result<Twin, String> {
        let d = &x.image.desc;
        // (32-bit depths only: the engine's all are.)
        if d.format.depth() != Format::D32F && d.format != Format::D32F && d.format != Format(20) {
            return Err(format!("a depth target in format {:?} written by a program", d.format));
        }
        let of = ImageDesc { kind: ImageKind::D2, format: Format::R32F, usage: usage::STORAGE | usage::SAMPLED, cube: false, recast: false, ..*d };
        let image = gpu.image(&of)?;
        let mut c = gpu.commands()?;
        c.image(&image, Access::Nothing, Access::CopyTo);
        c.barriers();
        (0..of.mips).for_each(|m| c.clear_image(&image, m, 0, of.layers, [0.0; 4], false));
        c.image(&image, Access::CopyTo, Access::Work);
        gpu.submit(vec![c.finish()], &[], None)?;
        let mut views = Vec::new();
        for mip in 0..of.mips {
            for (kind, layers) in [(ViewKind::D2, 1), (ViewKind::D2Array, of.layers)] {
                views.push(gpu.view(&image, &ViewDesc { kind, format: Format::R32F, mip, mips: 1, layer: 0, layers, stencil: false, swizzle: gpu::IDENTITY, usage: usage::STORAGE })?);
            }
        }
        gpu::say(0, &format!("depths: programs write the depth target at {:#x} ({}x{}): it has a twin of {} KiB", x.t.base, x.t.width, x.t.height, image.bytes() >> 10));
        let (image, views) = (Arc::new(image), Arc::new(views));
        x.with(image.clone());
        x.with(views.clone());
        Ok(Twin { of: x.clone(), at: Vec::new(), over: (0..of.mips).map(|_| None).collect(), image, views })
    }

    /// Into the table under this number, where images are written.
    fn stand(&mut self, gpu: &Gpu, n: u32) {
        let l: Vec<(u32, &View, bool)> = self.views.iter().enumerate().map(|(k, v)| (n + k as u32 / 2, v, true)).collect();
        gpu.put(&l);
        self.at.push(n);
    }

    fn over(&mut self, gpu: &'static Gpu, level: u32, drawn: &mut Drawn) -> Result<Submission, String> {
        if let Some(s) = &self.over[level as usize] {
            return Ok(s.clone());
        }
        let d = &self.image.desc;
        let size = [(d.width >> level).max(1), (d.height >> level).max(1), 1];
        let r = Region { mip: level, layer: 0, layers: d.layers, offset: [0; 3], size };
        if d.layers == 1 && self.of.image.desc.usage & usage::DEPTH != 0 {
            let s = self.draw(gpu, level, (size[0], size[1]), drawn)?;
            self.over[level as usize] = Some(s.clone());
            return Ok(s);
        }
        // (Several at once, or one nothing is drawn into: between a number's image and a depth image there is no other way but through a buffer.)
        let between = gpu.buffer(4 * size[0] as u64 * size[1] as u64 * d.layers as u64)?;
        let depth = &self.of.image;
        let mut c = gpu.commands_again(Queue::Main)?;
        c.label("a depth target written by a program");
        c.image(&self.image, Access::Work, Access::CopyFrom);
        c.image(depth, Access::Work, Access::CopyTo);
        c.barriers();
        c.copy_from_image(&self.image, &r, &between, 0, false);
        c.buffers(Access::CopyTo, Access::CopyFrom);
        c.barriers();
        c.copy_to_image(&between, 0, 0, 0, depth, &r, false);
        c.image(&self.image, Access::CopyFrom, Access::Work);
        c.image(depth, Access::CopyTo, Access::Work);
        c.barriers();
        c.label_end();
        let s = c.finish().alone();
        self.of.with(Arc::new(Needs::Buffer(between)));
        self.over[level as usize] = Some(s.clone());
        Ok(s)
    }

    fn draw(&mut self, gpu: &'static Gpu, level: u32, size: (u32, u32), drawn: &mut Drawn) -> Result<Submission, String> {
        let depth = &self.of.image;
        let format = depth.desc.format.depth();
        let view = |i: &gpu::Image, format: Format, usage: u32| gpu.view(i, &ViewDesc { kind: ViewKind::D2, format, mip: level, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: gpu::IDENTITY, usage });
        let (from, to) = (view(&self.image, Format::R32F, usage::SAMPLED)?, view(depth, format, usage::DEPTH)?);
        let slot = gpu.slots(1)?;
        gpu.put(&[(slot.first, &from, false)]);
        let pipe = drawn.pipeline(gpu, format)?;
        let mut c = gpu.commands_again(Queue::Main)?;
        c.label("a depth target written by a program");
        c.buffers(Access::Work, Access::Work);
        c.begin(&gpu::Pass { colors: [None; 8], depth: Some((&to, gpu::Load::Discard, gpu::Load::Keep, false)), width: size.0, height: size.1, layers: 1 });
        c.pipeline(pipe);
        c.topology(gpu::Topology::Triangles);
        c.plain_state();
        c.raster(&gpu::RasterState { depth_test: true, depth_write: true, ..gpu::RasterState::PLAIN });
        let r = gpu::Rect { x: 0, y: 0, width: size.0, height: size.1 };
        c.viewports(&[gpu::Viewport { x: 0.0, y: 0.0, width: size.0 as f32, height: size.1 as f32, min: 0.0, max: 1.0 }], &[r]);
        c.words(0, &[slot.first]);
        c.draw(3, 1, 0, 0);
        c.end();
        c.buffers(Access::Work, Access::Work);
        c.barriers();
        c.label_end();
        self.of.with(Arc::new(Needs::Views(slot, [from, to])));
        Ok(c.finish().alone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `depthmips`' form: one image read, one written, both from the table the first user data point to.
    #[test]
    fn the_images_a_program_writes() {
        // s_load_dwordx8 s[8:15], s[0:1], 0x0; s_load_dwordx8 s[16:23], s[0:1], 0x20; v_mov_b32 v0, 0; v_mov_b32 v1, 0;
        // image_load v2, v[0:1], s[8:15] dmask 1 dim 2d; image_store v2, v[0:1], s[16:23] dmask 1 dim 2d; s_endpgm
        let words = [0xF40C_0200, 0xFA00_0000, 0xF40C_0400, 0xFA00_0020, 0x7E00_0280, 0x7E02_0280, 0xF000_0108, 0x0002_0200, 0xF020_0108, 0x0004_0200, 0xBF81_0000];
        let l = written_by(&words, 2 << 1);
        assert_eq!(l.len(), 1, "{l:?}");
        // Its descriptor lies 32 bytes into that table.
        let table: Vec<u32> = (0..16).map(|k| 0x100 + k).collect();
        let read = |a: u64, out: &mut [u32]| {
            let at = (a - 0x5000) as usize / 4;
            out.copy_from_slice(&table[at..at + out.len()]);
            true
        };
        let got: Vec<Option<u32>> = l[0].iter().map(|p| eval_prov(p, &[0x5000, 0], 0x9000, &read)).collect();
        assert_eq!(got, (8..16).map(|k| Some(0x100 + k)).collect::<Vec<_>>());
    }
}
