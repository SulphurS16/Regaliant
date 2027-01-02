//! A thin layer of our own over the system's graphics interface: memory, images, buffers, one table of resources, pipelines,
//! recording, submitting, presenting. Vulkan 1.3 is its first implementation (`vk`); what the rest of the renderer sees is
//! named here in no graphics interface's terms, so another one (Metal) is another implementation and not another renderer.
//!
//! The base path uses only what AMD, Intel, NVIDIA and Mesa drivers all offer. Anything beyond is in `Caps`, asked for by
//! feature and never by maker, and can be switched off (`GPU_WITHOUT`) to try its fallback.

pub mod declare;
mod format;
pub mod guard;
mod vk;

pub use format::{Format, FormatClass};
pub use vk::{
    TELL_WAITS, WAITS, WINDOW_TRY,
    IDLE_MS, KEEP_BEGUN, LOST_FILE, SHOWN_BY_FIRST, MARKS, WHOSE, PAGES_MOST,
    BINARIES, VERSION, SAID_IN_PLAY, Buffer, CACHE_READ, Commands, Extras, GLOBALS_BYTES, HIGH_ENTRIES, Gpu, Grown, Image, LagStep, Latency, Mark, Sleep, Timing, MappedRange, SHARED_BUFFERS, Meets, Memory, Module, Pages, Part, Pass, Pipeline, Point, Present, Query, REST, Raw, Refusal, Semaphore, Showing, Slots, Submission, Surface, Swapchain, Unkept, View, vk_format,
};

/// How many threads the processor runs at once for this program: fewer than it has where the player, or a test, keeps the program to some of them.
/// (The standard library's count doesn't look at that on Windows.)
pub fn processors() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let all = std::thread::available_parallelism().map_or(4, |n| n.get());
        #[cfg(windows)]
        {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn GetCurrentProcess() -> *mut std::ffi::c_void;
                fn GetProcessAffinityMask(process: *mut std::ffi::c_void, own: *mut usize, system: *mut usize) -> i32;
            }
            let (mut own, mut system) = (0usize, 0usize);
            // SAFETY: this process's own, and two words of ours.
            if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut own, &mut system) } != 0 && own != 0 && own != system {
                return (own.count_ones() as usize).min(all);
            }
        }
        all
    })
}

/// What a device can do beyond the base path.
#[derive(Clone, Debug, Default)]
pub struct Caps {
    pub name: String,
    pub driver: String,
    /// The maker's PCI number, and the card's; the device as other interfaces of the system know it.
    pub vendor: u32,
    pub device: u32,
    pub uuid: [u8; 16],
    /// The card's name for Windows' own counters, where the system gives one.
    pub luid: Option<[u8; 8]>,
    pub dual_source: bool,
    pub wide_fill: bool,
    pub anisotropy: f32,
    pub storage_read_any: bool,
    pub flush_denormals: bool,
    pub custom_border: bool,
    /// Reads outside buffers give zero, and an index may point to nothing.
    pub robust: bool,
    pub uniform_align: u64,
    pub storage_align: u64,
    /// Bytes of video memory the processor can write directly.
    pub direct_memory: u64,
    pub video_memory: u64,
    /// A card of its own, not part of the processor.
    pub discrete: bool,
    pub timestamps_ns: f64,
    /// Counts of samples are exact, not just whether there were any.
    pub exact_samples: bool,
    /// Pipelines can be joined from parts made ahead, at once (`Gpu::join`).
    pub parts: bool,
    /// Whether depth is clamped instead of clipped is set while recording (`Commands::clamp_depth`), not in the pipeline.
    pub dynamic_clamp: bool,
    /// Pixel programs can read a triangle's three corners.
    pub barycentric: bool,
    /// Pixel programs can ask the other three pixels of their block of 2x2 (the quad operations of Vulkan 1.1, in that stage).
    pub quads: bool,
    /// Pipelines may have a geometry stage (`PipelineDesc::geometry`; Metal has none).
    pub geometry: bool,
    /// The fewest and most lanes a compute program's subgroup can be asked to have, and how many it has unasked.
    pub lanes: (u32, u32),
    pub usual_lanes: u32,
    /// Lanes that went apart meet again where the program's structure says so, for modules that ask for it (`declare::meets`).
    pub reconverge: bool,
    /// The widths of floats a module may declare that its values can be NaNs and infinities for (`declare::nan_rules`; bit 0: 16, 1: 32,
    /// 2: 64).
    pub nan_widths: u32,
    /// The driver brings lanes together and treats those that are off, and NaNs, as the translated programs expect without being asked:
    /// seen on NVIDIA's from Turing to the RTX 40 series.
    pub lanes_seen: bool,
    /// Depth is cleared as a pass begins, not by the command for it: on AMD's cards (`Commands::clear_depth`).
    pub passes_clear: bool,
    /// The card is told of the end of every draw that is tested against depth: the RX 9000s (`Commands::drawn`).
    pub ends_draws: bool,
    /// One queue sees what another wrote once that is done, without a wait that says so (NVIDIA's cards, whose memory has one cache for all): `Gpu::sent_to`.
    pub across: bool,
    /// The device's addresses are 48 bits whose highest one goes on above them, as the processor's do: Intel's cards. Where only 48 are kept (`rdna::translate::Spec::signed`) the rest is filled in again.
    pub signed: bool,
    /// A ballot doesn't count the pixels outside a triangle, as Vulkan allows: pixel programs read their neighbours by slopes (`rdna::translate::Spec::quad_slopes`). NVIDIA's cards count them.
    pub quad_slopes: bool,
    /// The card itself waits until the window has given an image back, not the processor by a fence: Intel's driver signals none (`Swapchain::ask`).
    pub window_by_card: bool,
    /// AMD's older compiler makes the programs, that of its Windows drivers for the RX 5000 and 6000 and the cards before: it loses one of two subtractions (`rdna::translate::Spec::one_step`).
    pub one_step: bool,
    /// Bytes of group memory of a compute program.
    pub group_memory: u32,
    /// What the address and size of the process's own memory must be multiples of for `Gpu::import`; 0: it can't.
    pub import: u64,
    /// Images may stay in one layout for every use at no cost.
    pub one_layout: bool,
    /// A pass may have targets a pipeline of its draws knows nothing of (`Format::NONE` in its place): they stay as they are.
    pub loose_targets: bool,
    /// Presents carry numbers (`Swapchain::present`).
    pub ids: bool,
    /// A present can be waited for until it is shown (`Latency::wait_shown`).
    pub present_wait: bool,
    /// The driver itself says when to begin a frame: NVIDIA's Reflex (`Latency::sleep`), AMD's Anti-Lag 2 (`Gpu::anti_lag`).
    pub reflex: bool,
    pub anti_lag: bool,
    /// The device's clock can be read together with the processor's (`Gpu::when`).
    pub clocks: bool,
    /// There is a queue for compute work beside the one for everything (`Queue::Beside`).
    pub beside: bool,
}

/// Where work goes. The device goes on with both at once: work in one has an order with work in the other only where a submission
/// says what it comes after (`Gpu::submit_on`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Queue {
    #[default]
    Main,
    /// Compute work and copies only.
    Beside,
    /// Copies and fills of buffers only (`Queue::Main` where the device has no engine for them).
    Copies,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageKind {
    D2,
    D3,
}

/// What an image is used for.
pub mod usage {
    pub const SAMPLED: u32 = 1;
    pub const STORAGE: u32 = 2;
    pub const COLOR: u32 = 4;
    pub const DEPTH: u32 = 8;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageDesc {
    pub kind: ImageKind,
    pub format: Format,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub layers: u32,
    pub mips: u32,
    pub samples: u32,
    pub usage: u32,
    pub cube: bool,
    /// Its views may be of any format whose texels are as large (a compressed image's: of texels as
    /// large as its blocks, one level and one slice a view), and be written where that format can be.
    /// Not for depth images.
    pub recast: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ViewKind {
    D2,
    D2Array,
    Cube,
    CubeArray,
    D3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ViewDesc {
    pub kind: ViewKind,
    pub format: Format,
    pub mip: u32,
    pub mips: u32,
    pub layer: u32,
    pub layers: u32,
    /// Seen as depth (or stencil) and not as colour.
    pub stencil: bool,
    /// Which channel each component reads: 0-3, 4 zero, 5 one.
    pub swizzle: [u8; 4],
    pub usage: u32,
}

pub const IDENTITY: [u8; 4] = [0, 1, 2, 3];

/// What an access needs to have happened before it, and leaves behind it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Access {
    /// Contents that don't matter (a new image, or one written whole next).
    #[default]
    Nothing,
    /// Read by shaders of any stage.
    Read,
    /// Read and written by shaders.
    Storage,
    Color,
    Depth,
    /// Tested against, and read by shaders, at once.
    DepthRead,
    CopyFrom,
    CopyTo,
    Present,
    /// Indices, constants, indirect arguments.
    Input,
    /// Everything compute programs do: read and write, their groups counted by the card; and small writes among them.
    Compute,
    /// Arguments of draws and dispatches the card reads. (A barrier that names them stops NVIDIA's cards whole: 8 us, 40 to 70
    /// while other programs use the card, where one between everything else takes 0.9: examples/barriers.rs, 2026-12-22.)
    Arguments,
    /// Indices.
    Indices,
    /// Everything work does but reading its arguments.
    Work,
    /// Read by the processor out of the PC's memory, told by a word the card writes there next (`examples/label.rs`). Vulkan makes nothing seen by the processor that no barrier names it for.
    Host,
    /// Everything: a full stop between all that comes before and all that comes after.
    All,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Filter {
    Nearest,
    Linear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Wrap {
    Repeat,
    Mirror,
    Clamp,
    Border,
    MirrorOnce,
}

/// Comparisons, in the order every interface numbers them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Compare {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

impl Compare {
    pub fn from_index(i: u32) -> Compare {
        use Compare::*;
        [Never, Less, Equal, LessEqual, Greater, NotEqual, GreaterEqual, Always][i as usize & 7]
    }
}

/// A sampler (floats by their bits, so that it can be a key).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerDesc {
    pub min: Filter,
    pub mag: Filter,
    pub mip: Filter,
    pub wrap: [Wrap; 3],
    pub anisotropy: u8,
    pub compare: Option<Compare>,
    pub bias: u32,
    pub min_lod: u32,
    pub max_lod: u32,
    pub border: [u32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Blend {
    pub enable: bool,
    /// Direct3D 11's numbers of the factors and operations: source, destination, operation; then for alpha. (Factors 20 and 21:
    /// the constant's alpha and one minus it, which Direct3D 11 lacks.)
    pub color: [u8; 3],
    pub alpha: [u8; 3],
    pub mask: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Topology {
    Points,
    Lines,
    LineStrip,
    #[default]
    Triangles,
    TriangleStrip,
    TriangleFan,
}

/// All that is fixed in a pipeline. What isn't here is set while recording: viewport, scissor, culling, winding, depth and
/// stencil tests, depth bias, blend constants, the topology within its class.
#[derive(Clone, Default)]
pub struct PipelineDesc<'a> {
    pub vertex: Option<&'a Module>,
    /// A geometry stage between the vertex and the pixel stages (`Caps::geometry`).
    pub geometry: Option<&'a Module>,
    pub pixel: Option<&'a Module>,
    pub topology: Topology,
    /// The largest index ends a strip or a fan and begins the next (indexed draws of those alone).
    pub restart: bool,
    pub blend: [Blend; 8],
    pub colors: [Format; 8],
    pub depth: Format,
    pub samples: u8,
    pub wireframe: bool,
    pub clamp_depth: bool,
    pub alpha_to_coverage: bool,
    /// Nothing goes on to the rasterizer: for programs that only write buffers.
    pub undrawn: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min: f32,
    pub max: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct StencilFace {
    /// Direct3D 11's numbers, less one: fail, depth fail, pass.
    pub ops: [u8; 3],
    pub compare: u8,
}

/// The state set while recording.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RasterState {
    pub cull_front: bool,
    pub cull_back: bool,
    pub front_ccw: bool,
    pub bias: [f32; 3],
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: Compare,
    pub stencil: bool,
    pub stencil_read: u8,
    pub stencil_write: u8,
    pub front: StencilFace,
    pub back: StencilFace,
    pub stencil_ref: u8,
}

impl RasterState {
    /// Everything is drawn, nothing tested.
    pub const PLAIN: RasterState = {
        let face = StencilFace { ops: [0; 3], compare: 7 };
        RasterState {
            cull_front: false,
            cull_back: false,
            front_ccw: false,
            bias: [0.0; 3],
            depth_test: false,
            depth_write: false,
            depth_compare: Compare::Always,
            stencil: false,
            stencil_read: 255,
            stencil_write: 255,
            front: face,
            back: face,
            stencil_ref: 0,
        }
    };
}

/// What happens to a target when a pass begins.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Load {
    Keep,
    Discard,
    Clear([f32; 4]),
}

/// A part of an image a copy touches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub mip: u32,
    pub layer: u32,
    pub layers: u32,
    pub offset: [i32; 3],
    pub size: [u32; 3],
}

/// Called once should the device be lost, after what is known of it was logged: nothing is drawn any more. (From whichever thread met it, with locks of this
/// layer's held: whoever ends the program does it on a thread of its own.)
pub static ON_LOST: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

/// Told whenever this layer is about to call the driver, and for what (test runs: whether there is room on the stack).
pub static ENTERED: std::sync::OnceLock<fn(&'static str)> = std::sync::OnceLock::new();
#[inline]
pub(crate) fn entered(what: &'static str) {
    if let Some(f) = ENTERED.get() {
        f(what);
    }
}

/// Where messages of this crate go.
pub type Log = fn(level: u8, text: &str);
static LOG: std::sync::OnceLock<Log> = std::sync::OnceLock::new();
pub fn set_log(f: Log) {
    LOG.set(f).ok();
}
/// Writes a message the way this crate's own go (0 a note, 1 a warning, 2 an error).
pub fn say(level: u8, text: &str) {
    log(level, format_args!("{text}"));
}
pub(crate) fn log(level: u8, text: std::fmt::Arguments) {
    match LOG.get() {
        Some(f) => f(level, &text.to_string()),
        None => eprintln!("gpu: {text}"),
    }
}
#[macro_export]
#[doc(hidden)]
macro_rules! gpu_log {
    ($l:expr, $($a:tt)*) => { $crate::log($l, format_args!($($a)*)) };
}
