//! A finished picture on its way to the window: where it goes, how it is scaled and sharpened, what lies over it. One draw into the
//! image the window offers next (`screen.frag`), and one for each small picture of the port's own. The picture comes in the
//! display's terms, an ordinary one's or HDR10's, and stays in them.
//!
//! The shaders' SPIR-V lies beside their source (glslang, `--target-env vulkan1.3 -Os -g0`; docs/native/BUILD.md).

use gpu::{Access, Commands, Filter, Format, Gpu, Image, ImageDesc, ImageKind, Load, Module, Pass, Pipeline, PipelineDesc, Rect, Region, SamplerDesc, Slots, Topology, View, ViewDesc, ViewKind, Viewport, Wrap, usage};

/// The window's terms where it takes HDR pictures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hdr {
    /// HDR10's curve and BT.2020's colours, as the picture's.
    Curve,
    /// Light in linear units of 80 nits (scRGB).
    Linear,
}

const SMALL: u32 = 1;
const PQ: u32 = 2;
const LINEAR: u32 = 4;

/// White of a small picture on an HDR display, in nits (BT.2408's for graphics).
const NITS: f32 = 203.0;

pub struct Screen {
    gpu: &'static Gpu,
    vertex: Module,
    pixel: Module,
    /// By the window's format: for the picture, for what lies over it.
    made: Vec<(Format, Pipeline, Pipeline)>,
    smoothed: u32,
}

/// A small picture of the port's own (a box of figures, a text field), with alpha.
pub struct Small {
    // (Let go of in this order: its place in the table first.)
    slot: Slots,
    _view: View,
    image: Image,
    pub size: (u32, u32),
    /// The caller's mark of what it holds.
    pub key: u64,
}

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Where a picture goes in a window: the largest rectangle of its shape, centred (all of it where the shapes are within a hundredth).
pub fn place(size: (u32, u32), window: (u32, u32)) -> Rect {
    let (a, b) = (size.0 as u64 * window.1 as u64, window.0 as u64 * size.1 as u64);
    if size.0 == 0 || size.1 == 0 || a.abs_diff(b) * 100 < a.max(b) {
        return Rect { x: 0, y: 0, width: window.0, height: window.1 };
    }
    let s = (window.0 as f64 / size.0 as f64).min(window.1 as f64 / size.1 as f64);
    let w = ((size.0 as f64 * s).round() as u32).clamp(1, window.0.max(1));
    let h = ((size.1 as f64 * s).round() as u32).clamp(1, window.1.max(1));
    Rect { x: (window.0.saturating_sub(w) / 2) as i32, y: (window.1.saturating_sub(h) / 2) as i32, width: w, height: h }
}

/// What draws a picture into a window's image of format `f`, and what lays one over it.
fn both(gpu: &'static Gpu, vertex: &gpu::Module, pixel: &gpu::Module, f: Format) -> Result<(gpu::Pipeline, gpu::Pipeline), String> {
    let mut d = PipelineDesc { vertex: Some(vertex), pixel: Some(pixel), samples: 1, ..Default::default() };
    d.colors[0] = f;
    d.blend[0].mask = 15;
    let whole = gpu.graphics(&d)?;
    // (Over: the colour by its alpha, what is there by the rest; alpha stays.)
    d.blend[0] = gpu::Blend { enable: true, color: [5, 6, 1], alpha: [1, 2, 1], mask: 15 };
    Ok((whole, gpu.graphics(&d)?))
}

/// These made once and let go again, for every format a window can have (`gpu::Swapchain`: the usual two, and HDR's): the driver compiles them, and what it made is kept for when they are needed.
pub fn own_programs(gpu: &'static Gpu) -> Result<(), String> {
    let (vertex, pixel) = programs(gpu)?;
    for f in [Format::BGRA8, Format::RGBA8, Format(24), Format::RGBA16F] {
        both(gpu, &vertex, &pixel, f)?;
    }
    Ok(())
}

fn programs(gpu: &'static Gpu) -> Result<(gpu::Module, gpu::Module), String> {
    Ok((gpu.module(&words(include_bytes!("../shaders/screen.vert.spv")))?, gpu.module(&words(include_bytes!("../shaders/screen.frag.spv")))?))
}

impl Screen {
    /// `sampler`: a place in the device's table of samplers for the one it needs, nobody else's.
    pub fn new(gpu: &'static Gpu, sampler: u32) -> Result<Screen, String> {
        let d = SamplerDesc { min: Filter::Linear, mag: Filter::Linear, mip: Filter::Nearest, wrap: [Wrap::Clamp; 3], anisotropy: 1, compare: None, bias: 0, min_lod: 0, max_lod: 0f32.to_bits(), border: [0; 4] };
        gpu.sampler_at(sampler, &d)?;
        let (vertex, pixel) = programs(gpu)?;
        Ok(Screen { gpu, vertex, pixel, made: Vec::new(), smoothed: sampler })
    }

    fn pipelines(&mut self, f: Format) -> Result<usize, String> {
        if let Some(i) = self.made.iter().position(|m| m.0 == f) {
            return Ok(i);
        }
        let (whole, over) = both(self.gpu, &self.vertex, &self.pixel, f)?;
        self.made.push((f, whole, over));
        Ok(self.made.len() - 1)
    }

    /// Begins a pass over the window's image `to` (it can be drawn to now) and draws the picture `picture` (its place in the table,
    /// readable now) of `size` into `at`, black around it. `over` may follow, then `Commands::end`. `power`: what the
    /// game asks of the display's colours (1: nothing).
    pub fn draw(&mut self, c: &mut Commands, picture: u32, size: (u32, u32), to: &View, window: (u32, u32), at: Rect, sharpen: f32, power: f32, hdr: Option<Hdr>) -> Result<(), String> {
        let p = self.pipelines(to.desc.format)?;
        let mut pass = Pass { colors: [None; 8], depth: None, width: window.0, height: window.1, layers: 1 };
        // (Nothing is left of what was there where the picture covers all.)
        let all = (at.x, at.y, at.width, at.height) == (0, 0, window.0, window.1);
        pass.colors[0] = Some((to, if all { Load::Discard } else { Load::Clear([0.0, 0.0, 0.0, 1.0]) }));
        c.begin(&pass);
        c.pipeline(&self.made[p].1);
        c.topology(Topology::Triangles);
        c.plain_state();
        c.viewports(&[Viewport { x: at.x as f32, y: at.y as f32, width: at.width as f32, height: at.height as f32, min: 0.0, max: 1.0 }], &[at]);
        c.words(0, &[size.0, size.1, 0, 0, picture, self.smoothed, if hdr == Some(Hdr::Linear) { LINEAR } else { 0 }, sharpen.to_bits(), if (power - 1.0).abs() < 0.004 { 0 } else { power.to_bits() }]);
        c.draw(3, 1, 0, 0);
        Ok(())
    }

    /// Begins a pass over the window's image `to` (it can be drawn to now) with nothing in it: black. `over` may follow, then `Commands::end`.
    pub fn blank(&mut self, c: &mut Commands, to: &View, window: (u32, u32)) {
        let mut pass = Pass { colors: [None; 8], depth: None, width: window.0, height: window.1, layers: 1 };
        pass.colors[0] = Some((to, Load::Clear([0.0, 0.0, 0.0, 1.0])));
        c.begin(&pass);
    }

    /// A small picture over it, one of its pixels to one of the window's, its corner at `at`.
    pub fn over(&mut self, c: &mut Commands, s: &Small, to: &View, at: (i32, i32), hdr: Option<Hdr>) -> Result<(), String> {
        let p = self.pipelines(to.desc.format)?;
        let r = Rect { x: at.0, y: at.1, width: s.size.0, height: s.size.1 };
        c.pipeline(&self.made[p].2);
        c.topology(Topology::Triangles);
        c.plain_state();
        c.viewports(&[Viewport { x: r.x as f32, y: r.y as f32, width: r.width as f32, height: r.height as f32, min: 0.0, max: 1.0 }], &[r]);
        let f = match hdr {
            None => 0,
            Some(Hdr::Curve) => PQ,
            Some(Hdr::Linear) => LINEAR,
        };
        c.words(0, &[s.size.0, s.size.1, at.0 as u32, at.1 as u32, s.slot.first, self.smoothed, SMALL | f, 0, NITS.to_bits()]);
        c.draw(3, 1, 0, 0);
        Ok(())
    }

    /// A small picture made of `bgra` (rows from the top, alpha last), its pixels sent with the commands in `c`, outside a pass.
    pub fn small(&self, c: &mut Commands, bgra: &[u8], size: (u32, u32), key: u64) -> Result<Small, String> {
        let n = size.0 as usize * size.1 as usize * 4;
        if n == 0 || bgra.len() < n {
            return Err(format!("a small picture of {}x{} with {} bytes", size.0, size.1, bgra.len()));
        }
        let from = self.gpu.staging_buffer(n as u64)?;
        // SAFETY: mapped, as large, not yet in use.
        unsafe { std::ptr::copy_nonoverlapping(bgra.as_ptr(), from.ptr(), n) };
        let image = self.gpu.image(&ImageDesc { kind: ImageKind::D2, format: Format::BGRA8, width: size.0, height: size.1, depth: 1, layers: 1, mips: 1, samples: 1, usage: usage::SAMPLED, cube: false, recast: false })?;
        let view = self.gpu.view(&image, &ViewDesc { kind: ViewKind::D2, format: Format::BGRA8, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: gpu::IDENTITY, usage: usage::SAMPLED })?;
        let slot = self.gpu.slots(1)?;
        self.gpu.put(&[(slot.first, &view, false)]);
        c.image(&image, Access::Nothing, Access::CopyTo);
        c.barriers();
        c.copy_to_image(&from, 0, size.0, size.1, &image, &Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [size.0, size.1, 1] }, false);
        c.image(&image, Access::CopyTo, Access::Read);
        c.barriers();
        Ok(Small { image, _view: view, slot, size, key })
    }
}

impl Small {
    pub fn bytes(&self) -> u64 {
        self.image.bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::place;
    #[test]
    fn a_picture_keeps_its_shape() {
        let r = place((1920, 1080), (1280, 1024));
        assert_eq!((r.x, r.y, r.width, r.height), (0, 152, 1280, 720));
        let r = place((3840, 2160), (3440, 1440));
        assert_eq!((r.x, r.y, r.width, r.height), (440, 0, 2560, 1440));
        // (1366x768 is 16:9 to less than a hundredth.)
        assert_eq!(place((3840, 2160), (1366, 768)).width, 1366);
    }
}
