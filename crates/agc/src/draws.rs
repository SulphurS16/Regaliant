//! A draw's state, taken apart from the registers the engine's commands set (docs/native/PLAN.md
//! section 3, "State"): its two programs (the vertex stage, NGG, and the pixel stage), the
//! pixel stage's facts its translation depends on, its targets, and what goes into a pipeline and
//! what is set while recording. Register numbers are dword indices of each space (`regs`), from
//! RDNA 2's register map as the port's earlier renderers read it.

use crate::regs::Regs;
use crate::tape::Space;
use rdna::translate::{MrtSpec, PsInput};

/// SH registers of the graphics stages.
pub mod sh {
    /// The pixel stage: program (low, high), RSRC1, RSRC2, user data (32).
    pub const PS_PGM_LO: u32 = 0x008;
    pub const PS_RSRC2: u32 = 0x00B;
    pub const PS_USER_DATA_0: u32 = 0x00C;
    /// The vertex stage, NGG (the merged geometry stage): program, RSRC2, user data (32).
    pub const NGG_PGM_LO: u32 = 0x0C8;
    pub const NGG_RSRC2: u32 = 0x08B;
    pub const NGG_USER_DATA_0: u32 = 0x08C;
}

/// Context registers.
pub mod cx {
    pub const DB_RENDER_CONTROL: u32 = 0x000;
    pub const DB_DEPTH_VIEW: u32 = 0x002;
    pub const DB_STENCIL_CLEAR: u32 = 0x00A;
    pub const DB_DEPTH_CLEAR: u32 = 0x00B;
    pub const PA_SC_SCREEN_SCISSOR_TL: u32 = 0x00C;
    pub const DB_Z_INFO: u32 = 0x010;
    pub const DB_STENCIL_INFO: u32 = 0x011;
    pub const DB_Z_READ_BASE: u32 = 0x012;
    pub const DB_Z_WRITE_BASE: u32 = 0x014;
    pub const DB_Z_READ_BASE_HI: u32 = 0x01A;
    pub const DB_Z_WRITE_BASE_HI: u32 = 0x01C;
    pub const PA_SC_WINDOW_SCISSOR_TL: u32 = 0x081;
    pub const CB_TARGET_MASK: u32 = 0x08E;
    pub const CB_SHADER_MASK: u32 = 0x08F;
    pub const PA_SC_GENERIC_SCISSOR_TL: u32 = 0x090;
    pub const PA_SC_VPORT_SCISSOR_0_TL: u32 = 0x094;
    pub const CB_BLEND_RED: u32 = 0x105;
    pub const DB_STENCIL_CONTROL: u32 = 0x10B;
    pub const DB_STENCILREFMASK: u32 = 0x10C;
    pub const DB_STENCILREFMASK_BF: u32 = 0x10D;
    pub const PA_CL_VPORT_XSCALE: u32 = 0x10F;
    pub const SPI_PS_INPUT_CNTL_0: u32 = 0x191;
    pub const SPI_PS_INPUT_ADDR: u32 = 0x1B4;
    pub const SPI_PS_IN_CONTROL: u32 = 0x1B6;
    pub const SPI_SHADER_Z_FORMAT: u32 = 0x1C4;
    pub const SPI_SHADER_COL_FORMAT: u32 = 0x1C5;
    pub const CB_BLEND0_CONTROL: u32 = 0x1E0;
    pub const DB_DEPTH_CONTROL: u32 = 0x200;
    pub const CB_COLOR_CONTROL: u32 = 0x202;
    pub const DB_SHADER_CONTROL: u32 = 0x203;
    pub const PA_CL_CLIP_CNTL: u32 = 0x204;
    pub const PA_SU_SC_MODE_CNTL: u32 = 0x205;
    pub const PA_CL_VTE_CNTL: u32 = 0x206;
    pub const PA_SC_MODE_CNTL_0: u32 = 0x292;
    pub const VGT_MULTI_PRIM_IB_RESET_EN: u32 = 0x2A5;
    pub const DB_ALPHA_TO_MASK: u32 = 0x2DC;
    pub const PA_SU_POLY_OFFSET_CLAMP: u32 = 0x2DF;
    pub const PA_SU_POLY_OFFSET_FRONT_SCALE: u32 = 0x2E0;
    pub const CB_COLOR0_BASE: u32 = 0x318;
    pub const CB_COLOR0_VIEW: u32 = 0x31B;
    pub const CB_COLOR0_INFO: u32 = 0x31C;
    /// Each target's registers are this far from the previous one's.
    pub const CB_STRIDE: u32 = 0xF;
    pub const CB_COLOR0_BASE_EXT: u32 = 0x390;
    pub const CB_COLOR0_ATTRIB2: u32 = 0x3B0;
    pub const DB_DEPTH_SIZE_XY: u32 = 0x007;
}

/// Uconfig registers.
pub mod uc {
    pub const VGT_PRIMITIVE_TYPE: u32 = 0x242;
    pub const VGT_INDEX_TYPE: u32 = 0x243;
    /// Added to every index of a direct draw (an indirect one's arguments bring their own).
    pub const GE_INDX_OFFSET: u32 = 0x24A;
}

/// A graphics stage's program and registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stage {
    pub address: u64,
    pub rsrc2: u32,
    pub user: [u32; 32],
}

impl Stage {
    #[inline]
    fn of(r: &Regs, pgm: u32, rsrc2: u32, user: u32) -> Stage {
        let (lo, hi) = (r.sh[pgm as usize] as u64, r.sh[pgm as usize + 1] as u64);
        Stage { address: lo << 8 | (hi & 0xFF) << 40, rsrc2: r.sh[rsrc2 as usize], user: r.sh[user as usize..user as usize + 32].try_into().unwrap() }
    }
    /// The vertex and the pixel stage's programs, as the registers name them.
    #[inline]
    pub fn both(r: &Regs) -> (Stage, Stage) {
        (Stage::of(r, sh::NGG_PGM_LO, sh::NGG_RSRC2, sh::NGG_USER_DATA_0), Stage::of(r, sh::PS_PGM_LO, sh::PS_RSRC2, sh::PS_USER_DATA_0))
    }
    /// User SGPRs it receives (RSRC2.USER_SGPR, its high bit in bit 27 on RDNA).
    pub fn user_sgprs(&self) -> u16 {
        (((self.rsrc2 >> 1) & 0x1F) | ((self.rsrc2 >> 27) & 1) << 5).min(32) as u16
    }
}

/// A pixel program's inputs, in place.
#[derive(Clone, Copy)]
pub struct Inputs {
    n: u8,
    l: [PsInput; 32],
}

impl Default for Inputs {
    fn default() -> Inputs {
        Inputs { n: 0, l: [PsInput { param: 0, flat: false, default: None }; 32] }
    }
}

impl std::ops::Deref for Inputs {
    type Target = [PsInput];
    fn deref(&self) -> &[PsInput] {
        &self.l[..self.n as usize]
    }
}

impl FromIterator<PsInput> for Inputs {
    /// (32 at most.)
    fn from_iter<T: IntoIterator<Item = PsInput>>(i: T) -> Inputs {
        let mut o = Inputs::default();
        for x in i.into_iter().take(32) {
            o.l[o.n as usize] = x;
            o.n += 1;
        }
        o
    }
}

impl std::fmt::Debug for Inputs {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl PartialEq for Inputs {
    fn eq(&self, o: &Inputs) -> bool {
        **self == **o
    }
}

impl Eq for Inputs {}

impl std::hash::Hash for Inputs {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        let word = |i: &PsInput| i.param as u32 | (i.flat as u32) << 8 | i.default.map_or(0, |d| d as u32 + 1) << 16;
        for c in self.chunks(2) {
            h.write_u64(word(&c[0]) as u64 | c.get(1).map_or(0, |i| word(i) as u64) << 32);
        }
        h.write_u8(self.n);
    }
}

/// What a pixel program's translation depends on besides its code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PixelFacts {
    pub input_addr: u32,
    /// How much larger its target is for a program that goes by its place there than the image it draws into (`images::How::real`), as floats' bits. 0: as large.
    pub place: [u32; 2],
    pub inputs: Inputs,
    pub mrt: [MrtSpec; 8],
    pub wave64: bool,
    pub early_tests: bool,
    /// The draw's state lets the depth and stencil tests run before a program that writes no memory
    /// (`rdna::translate::Spec::early_ok`, the released renderer's rule): it exports no depth, stencil or
    /// coverage, and it cannot kill or the draw writes neither depth nor stencil. Such a program keeps
    /// its early tests with the LOD statistics' small writes in it.
    pub early_ok: bool,
}

/// A colour target: its memory, its size, the slice and level drawn into.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Target {
    pub base: u64,
    pub width: u32,
    pub height: u32,
    pub slice: u32,
    pub mip: u32,
    /// The format its registers say (CB_COLOR_INFO), where it is one drawn into here: the texture may
    /// have been made in another (an sRGB target's texture read as plain numbers).
    pub format: Option<gpu::Format>,
}

/// The depth target: its memory, size, slice, level, whether it has stencil, and what the draw does
/// to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DepthTarget {
    pub base: u64,
    pub width: u32,
    pub height: u32,
    pub slice: u32,
    pub mip: u32,
    pub stencil: bool,
    /// Depth stays as it is (DB_DEPTH_VIEW.Z_READ_ONLY).
    pub read_only: bool,
}

/// One target's blending as the `gpu` layer takes it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Blend {
    pub enable: bool,
    pub color: [u8; 3],
    pub alpha: [u8; 3],
    pub mask: u8,
}

/// A draw's state.
#[derive(Clone, Debug)]
pub struct Gfx {
    pub vs: Stage,
    pub ps: Stage,
    pub pixel: PixelFacts,
    /// The pixel stage runs: the console launches it only where it exports something (a colour,
    /// SPI_SHADER_COL_FORMAT; depth, stencil or the mask, SPI_SHADER_Z_FORMAT) or is told to run
    /// regardless (DB_SHADER_CONTROL.EXEC_ON_NOOP, for programs that only write memory). Without it a
    /// draw is depth and stencil alone, and the program the registers still name is a stale one:
    /// the library's depth passes clear the context and leave the engine's last pixel program
    /// there, with no inputs set up (run with them, it hung the card, 2026-12-21).
    pub pixel_runs: bool,
    /// The colour targets drawn into (none where the target mask or the pixel stage's export
    /// leaves one out).
    pub colors: [Option<Target>; 8],
    pub blend: [Blend; 8],
    pub depth: Option<DepthTarget>,
    /// The topology class (0 points, 1 lines, 2 triangles) and the topology itself
    /// (`gpu::Topology`'s order: points, lines, line strip, triangles, triangle strip, fan); rect
    /// lists (the console's own) are `rect`.
    pub topology: u8,
    pub rect: bool,
    pub raster: gpu::RasterState,
    pub viewport: gpu::Viewport,
    pub scissor: gpu::Rect,
    pub blend_constants: [f32; 4],
    /// The depth clear a draw makes instead of drawing (DB_RENDER_CONTROL.DEPTH_CLEAR_ENABLE), with
    /// its value; and the stencil's.
    pub clear_depth: Option<f32>,
    pub clear_stencil: Option<u8>,
    pub wide_indices: bool,
    /// The largest index begins a strip or a fan anew (VGT_MULTI_PRIM_IB_RESET_EN).
    pub restart: bool,
    /// Nothing goes on to the rasterizer (PA_CL_CLIP_CNTL.DX_RASTERIZATION_KILL).
    pub undrawn: bool,
    /// The viewport transform is off (PA_CL_VTE_CNTL): the whole target, as the released renderer has it.
    pub whole: bool,
    /// Colour writes are off (CB_COLOR_CONTROL.MODE not normal).
    pub colorless: bool,
    /// The draw only works on the targets' compression data, which nothing here has: CB_COLOR_CONTROL.
    /// MODE eliminating fast clears or decompressing (2, 5, 6), or DB_RENDER_CONTROL making the depth
    /// summary again (bit 4). The library draws such passes before a target is read.
    pub compression_only: bool,
    /// Depth clamped rather than clipped (PA_CL_CLIP_CNTL's near and far clipping off).
    pub clamp: bool,
}

fn f32r(v: u32) -> f32 {
    f32::from_bits(v)
}

/// The console's blend factor as Direct3D 11 numbers it (the `gpu` layer's): one more.
fn factor(f: u32) -> u8 {
    (f & 0x1F) as u8 + 1
}

/// The console's blend function as the `gpu` layer numbers it (1 add, 2 subtract, 3 reverse
/// subtract, 4 min, 5 max).
fn operation(f: u32) -> u8 {
    match f & 7 {
        1 => 2,
        2 => 4,
        3 => 5,
        4 => 3,
        _ => 1,
    }
}

/// The console's comparison (DB_DEPTH_CONTROL's): the same order as the `gpu` layer's.
fn compare(f: u32) -> gpu::Compare {
    gpu::Compare::from_index(f & 7)
}

/// The console's stencil operation (DB_STENCIL_CONTROL's: 0 keep, 1 zero, 2 ones, 3 replace with the test
/// value, 4 replace with the operation's value, 5 and 6 add and subtract up to the limit, 7 invert, 8 and 9
/// add and subtract round it, 10-15 logic) as Direct3D 11 numbers it, less one (the `gpu` layer's): keep,
/// zero, replace, increment clamped, decrement clamped, invert, increment, decrement. (The game uses neither
/// ones nor logic, nor an operation's value other than the test value: the released renderer's census.)
fn stencil_op(o: u32) -> u8 {
    match o & 0xF {
        1 => 1,
        3 | 4 => 2,
        5 => 3,
        6 => 4,
        7 => 5,
        8 => 6,
        9 => 7,
        _ => 0,
    }
}

impl Gfx {
    /// The state of a draw with registers `r` (None: nothing a draw of these registers draws here,
    /// with why).
    pub fn of(r: &Regs) -> Result<Gfx, String> {
        let c = |i: u32| r.get(Space::Context, i);
        let (vs, ps) = Stage::both(r);
        if vs.address == 0 {
            return Err("no vertex stage".into());
        }
        // The pixel stage's facts (as main's renderer specified them).
        let in_control = c(cx::SPI_PS_IN_CONTROL);
        let inputs = (0..in_control & 0x3F)
            .map(|n| {
                let v = c(cx::SPI_PS_INPUT_CNTL_0 + n);
                let off = v & 0x3F;
                PsInput { param: (off & 0x1F) as u8, flat: (v >> 10) & 1 != 0, default: (off & 0x20 != 0).then_some(((v >> 8) & 3) as u8) }
            })
            .collect();
        let col = c(cx::SPI_SHADER_COL_FORMAT);
        let mut mrt = [MrtSpec::default(); 8];
        for (m, slot) in mrt.iter_mut().enumerate() {
            let info = c(cx::CB_COLOR0_INFO + cx::CB_STRIDE * m as u32);
            let class = match (info >> 8) & 7 {
                4 => 2,
                5 => 1,
                _ => 0,
            };
            *slot = MrtSpec { export_format: ((col >> (4 * m)) & 0xF) as u8, class };
        }
        let early_ok = {
            let (shader, control) = (c(cx::DB_SHADER_CONTROL), c(cx::DB_DEPTH_CONTROL));
            let z_write = control & 6 == 6;
            let s_write = control & 1 != 0 && (c(cx::DB_STENCILREFMASK) | c(cx::DB_STENCILREFMASK_BF)) & 0x00FF_0000 != 0 && c(cx::DB_STENCIL_CONTROL) & 0xFF_FFFF != 0;
            let exports = shader & (0x7 | 0x3 << 7) != 0;
            let may_kill = shader & (1 << 6) != 0 || c(cx::DB_ALPHA_TO_MASK) & 1 != 0;
            !exports && (!may_kill || !(z_write || s_write))
        };
        let pixel = PixelFacts { input_addr: c(cx::SPI_PS_INPUT_ADDR), place: [0; 2], inputs, mrt, wave64: (in_control >> 15) & 1 == 0, early_tests: c(cx::DB_SHADER_CONTROL) & (1 << 12) != 0, early_ok };
        let pixel_runs = ps.address != 0 && (col != 0 || c(cx::SPI_SHADER_Z_FORMAT) & 0xF != 0 || c(cx::DB_SHADER_CONTROL) & (1 << 10) != 0);
        // Colour targets and their blending.
        let cb_mode = (c(cx::CB_COLOR_CONTROL) >> 4) & 7;
        let mask = c(cx::CB_TARGET_MASK) & c(cx::CB_SHADER_MASK);
        let mut colors = [None; 8];
        let mut blend = [Blend::default(); 8];
        for m in 0..8u32 {
            let w = (mask >> (4 * m)) & 0xF;
            let info = c(cx::CB_COLOR0_INFO + cx::CB_STRIDE * m);
            if cb_mode != 1 || w == 0 || (col >> (4 * m)) & 0xF == 0 || (info >> 2) & 0x1F == 0 || !pixel_runs {
                continue;
            }
            let base = (c(cx::CB_COLOR0_BASE + cx::CB_STRIDE * m) as u64) << 8 | ((c(cx::CB_COLOR0_BASE_EXT + m) & 0xFF) as u64) << 40;
            if base == 0 {
                continue;
            }
            let view = c(cx::CB_COLOR0_VIEW + cx::CB_STRIDE * m);
            let a2 = c(cx::CB_COLOR0_ATTRIB2 + m);
            colors[m as usize] = Some(Target { base, width: ((a2 >> 14) & 0x3FFF) + 1, height: (a2 & 0x3FFF) + 1, slice: view & 0x1FFF, mip: (view >> 26) & 0xF, format: crate::images::target_format(info) });
            let b = c(cx::CB_BLEND0_CONTROL + m);
            let enable = b & (1 << 30) != 0;
            let separate = b & (1 << 29) != 0;
            let color = [factor(b), factor(b >> 8), operation(b >> 5)];
            let alpha = if separate { [factor(b >> 16), factor(b >> 24), operation(b >> 21)] } else { color };
            blend[m as usize] = Blend { enable, color, alpha, mask: w as u8 };
        }
        // The depth target.
        let zinfo = c(cx::DB_Z_INFO);
        let sinfo = c(cx::DB_STENCIL_INFO);
        let dctl = c(cx::DB_DEPTH_CONTROL);
        let render = c(cx::DB_RENDER_CONTROL);
        let has_z = zinfo & 3 != 0;
        let has_s = sinfo & 1 != 0;
        let depth_view = c(cx::DB_DEPTH_VIEW);
        let zbase = |lo: u32, hi: u32| (c(lo) as u64) << 8 | ((c(hi) & 0xFF) as u64) << 40;
        // (The depth plane's memory as main's renderer reads it: DB_Z_READ_BASE.)
        let zb = zbase(cx::DB_Z_READ_BASE, cx::DB_Z_READ_BASE_HI);
        let _ = (cx::DB_Z_WRITE_BASE, cx::DB_Z_WRITE_BASE_HI);
        let z_test = has_z && dctl & 2 != 0;
        let s_test = has_s && dctl & 1 != 0;
        let clear_depth = (has_z && render & 1 != 0).then(|| f32r(c(cx::DB_DEPTH_CLEAR)));
        let clear_stencil = (has_s && render & 2 != 0).then(|| (c(cx::DB_STENCIL_CLEAR) & 0xFF) as u8);
        let zsize = c(cx::DB_DEPTH_SIZE_XY);
        let depth = ((z_test || s_test || clear_depth.is_some() || clear_stencil.is_some()) && zb != 0).then_some(DepthTarget {
            base: zb,
            width: (zsize & 0x3FFF) + 1,
            height: ((zsize >> 16) & 0x3FFF) + 1,
            slice: (depth_view & 0x7FF) | ((depth_view >> 11) & 3) << 11,
            mip: (depth_view >> 26) & 0xF,
            stencil: has_s,
            read_only: false,
        });
        // Topology.
        let prim = r.get(Space::Uconfig, uc::VGT_PRIMITIVE_TYPE) & 0x3F;
        let (topology, rect) = match prim {
            1 => (0, false),
            2 => (1, false),
            3 => (2, false),
            4 => (3, false),
            5 => (5, false),
            6 => (4, false),
            7 | 0x11 => (3, true),
            p => return Err(format!("primitive type {p:#x}")),
        };
        // Raster state.
        let mode = c(cx::PA_SU_SC_MODE_CNTL);
        let scl = c(cx::DB_STENCIL_CONTROL);
        let refm = c(cx::DB_STENCILREFMASK);
        let refm_bf = c(cx::DB_STENCILREFMASK_BF);
        let face = |ops: [u32; 3], f: u32| gpu::StencilFace { ops: ops.map(stencil_op), compare: (f & 7) as u8 };
        let bias_on = mode & (3 << 11) != 0;
        let raster = gpu::RasterState {
            cull_front: mode & 1 != 0,
            cull_back: mode & 2 != 0,
            front_ccw: mode & 4 == 0,
            bias: if bias_on { [f32r(c(cx::PA_SU_POLY_OFFSET_FRONT_SCALE + 1)), f32r(c(cx::PA_SU_POLY_OFFSET_CLAMP)), f32r(c(cx::PA_SU_POLY_OFFSET_FRONT_SCALE)) / 16.0] } else { [0.0; 3] },
            depth_test: z_test,
            depth_write: z_test && dctl & 4 != 0,
            depth_compare: compare(dctl >> 4),
            stencil: s_test,
            stencil_read: (refm >> 8) as u8,
            stencil_write: (refm >> 16) as u8,
            front: face([scl & 0xF, (scl >> 8) & 0xF, (scl >> 4) & 0xF], dctl >> 8),
            back: if dctl & (1 << 7) != 0 { face([(scl >> 12) & 0xF, (scl >> 20) & 0xF, (scl >> 16) & 0xF], dctl >> 20) } else { face([scl & 0xF, (scl >> 8) & 0xF, (scl >> 4) & 0xF], dctl >> 8) },
            stencil_ref: refm as u8,
        };
        let _ = refm_bf;
        // Viewport 0 (as main's renderer maps it, through the `gpu` layer's flip of y).
        let v = |k: u32| f32r(c(cx::PA_CL_VPORT_XSCALE + k));
        let (xs, xo, ys, yo, zs, zo) = (v(0), v(1), v(2), v(3), v(4), v(5));
        let vte = c(cx::PA_CL_VTE_CNTL);
        let viewport = if vte & 0x3F == 0x3F && xs != 0.0 && ys != 0.0 {
            gpu::Viewport { x: xo - xs, y: yo + ys, width: 2.0 * xs, height: -2.0 * ys, min: zo, max: zo + zs }
        } else {
            gpu::Viewport { x: 0.0, y: 0.0, width: 1.0, height: 1.0, min: 0.0, max: 1.0 }
        };
        // The scissors' intersection (screen, window, generic, viewport 0).
        let mut s = (0i32, 0i32, 16384i32, 16384i32);
        let vport = c(cx::PA_SC_MODE_CNTL_0) & 2 != 0;
        for (tl, bits, on) in [(cx::PA_SC_SCREEN_SCISSOR_TL, 0xFFFF, true), (cx::PA_SC_WINDOW_SCISSOR_TL, 0x7FFF, true), (cx::PA_SC_GENERIC_SCISSOR_TL, 0x7FFF, true), (cx::PA_SC_VPORT_SCISSOR_0_TL, 0x7FFF, vport)] {
            if !on {
                continue;
            }
            let (a, b) = (c(tl), c(tl + 1));
            let (x0, y0, x1, y1) = ((a & bits) as i32, ((a >> 16) & bits) as i32, (b & bits) as i32, ((b >> 16) & bits) as i32);
            if x1 > x0 && y1 > y0 {
                s = (s.0.max(x0), s.1.max(y0), s.2.min(x1), s.3.min(y1));
            }
        }
        let scissor = gpu::Rect { x: s.0, y: s.1, width: (s.2 - s.0).max(0) as u32, height: (s.3 - s.1).max(0) as u32 };
        let bc = [0, 1, 2, 3].map(|k| f32r(c(cx::CB_BLEND_RED + k)));
        Ok(Gfx {
            vs,
            ps,
            pixel,
            pixel_runs,
            colors,
            blend,
            depth,
            topology,
            rect,
            raster,
            viewport,
            scissor,
            blend_constants: bc,
            clear_depth,
            clear_stencil,
            wide_indices: r.get(Space::Uconfig, uc::VGT_INDEX_TYPE) & 3 == 1,
            restart: c(cx::VGT_MULTI_PRIM_IB_RESET_EN) & 1 != 0 && matches!(prim, 3 | 5 | 6),
            undrawn: c(cx::PA_CL_CLIP_CNTL) & (1 << 22) != 0,
            whole: !(vte & 0x3F == 0x3F && xs != 0.0 && ys != 0.0),
            colorless: cb_mode != 1,
            compression_only: matches!(cb_mode, 2 | 5 | 6) || render & (1 << 4) != 0,
            clamp: c(cx::PA_CL_CLIP_CNTL) & (3 << 26) != 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::stencil_op;

    /// Against Vulkan's names through the `gpu` layer's order (keep, zero, replace, increment clamped, decrement
    /// clamped, invert, increment, decrement): 4 came out as an increment until 2026-12-22, and the lights that ask
    /// the stencil plane what they may touch were lost.
    #[test]
    fn stencil_operations_are_the_consoles() {
        let names = ["keep", "zero", "replace", "add to the limit", "subtract to the limit", "invert", "add", "subtract"];
        let l: Vec<&str> = (0..10).map(|o| names[stencil_op(o) as usize]).collect();
        assert_eq!(l, ["keep", "zero", "keep", "replace", "replace", "add to the limit", "subtract to the limit", "invert", "add", "subtract"]);
        assert_eq!(stencil_op(0x34), stencil_op(4));
    }
}
