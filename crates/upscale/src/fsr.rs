//! AMD FidelityFX Super Resolution through the FidelityFX API (FSR SDK
//! 2.4.0: AMD's signed `amd_fidelityfx_loader_vk.dll`, which picks
//! `amd_fidelityfx_upscaler_vk.dll` beside it; the API's structures as its
//! MIT-licensed headers declare them). Native AA: render size = output size;
//! upscaling: the finished picture (LDR, exposed) from the render size up.

use ash::vk;
use std::ffi::c_void;
use std::sync::OnceLock;

use crate::{Backend, Frame, Img, Key};
use crate::device as ctx;

type Context = *mut c_void;
type CreateFn = unsafe extern "C" fn(*mut Context, *mut Header, *const c_void) -> u32;
type DestroyFn = unsafe extern "C" fn(*mut Context, *const c_void) -> u32;
type DispatchFn = unsafe extern "C" fn(*mut Context, *const Header) -> u32;
type MessageFn = unsafe extern "C" fn(u32, *const u16);

struct Api {
    create: CreateFn,
    destroy: DestroyFn,
    dispatch: DispatchFn,
    configure: DispatchFn,
}

// (Function pointers into a library loaded for the session.)
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

fn api() -> Result<&'static Api, String> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    if let Some(why) = crate::refused(crate::Method::Fsr) {
        return Err(why);
    }
    API.get_or_init(|| unsafe {
        // (The upscaler first, by its path: the loader's load by name then
        // finds it loaded.)
        crate::load_library("amd_fidelityfx_upscaler_vk.dll")?;
        let lib = crate::load_library("amd_fidelityfx_loader_vk.dll")?;
        Ok(Api {
            create: std::mem::transmute::<*const c_void, CreateFn>(crate::symbol(lib, "ffxCreateContext")?),
            destroy: std::mem::transmute::<*const c_void, DestroyFn>(crate::symbol(lib, "ffxDestroyContext")?),
            dispatch: std::mem::transmute::<*const c_void, DispatchFn>(crate::symbol(lib, "ffxDispatch")?),
            configure: std::mem::transmute::<*const c_void, DispatchFn>(crate::symbol(lib, "ffxConfigure")?),
        })
    })
    .as_ref()
    .map_err(|e| e.clone())
}

#[repr(C)]
struct Header {
    ty: u64,
    next: *mut Header,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Dim {
    w: u32,
    h: u32,
}

#[repr(C)]
struct CreateUpscale {
    header: Header,
    flags: u32,
    max_render: Dim,
    max_upscale: Dim,
    message: Option<MessageFn>,
}

#[repr(C)]
struct VkDeviceContext {
    device: vk::Device,
    pdev: vk::PhysicalDevice,
    get_device_proc_addr: vk::PFN_vkGetDeviceProcAddr,
}

#[repr(C)]
struct CreateBackendVk {
    header: Header,
    device: VkDeviceContext,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ResourceDesc {
    ty: u32,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    mips: u32,
    flags: u32,
    usage: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Resource {
    resource: *mut c_void,
    desc: ResourceDesc,
    state: u32,
}

#[repr(C)]
struct DispatchUpscale {
    header: Header,
    command_list: *mut c_void,
    color: Resource,
    depth: Resource,
    motion_vectors: Resource,
    exposure: Resource,
    reactive: Resource,
    transparency: Resource,
    output: Resource,
    jitter: [f32; 2],
    mv_scale: [f32; 2],
    render_size: Dim,
    upscale_size: Dim,
    enable_sharpening: bool,
    sharpness: f32,
    frame_time_delta: f32,
    pre_exposure: f32,
    reset: bool,
    camera_near: f32,
    camera_far: f32,
    camera_fov_vertical: f32,
    view_space_to_meters: f32,
    flags: u32,
}

const TYPE_CREATE_UPSCALE: u64 = 0x0001_0000;
const TYPE_DISPATCH_UPSCALE: u64 = 0x0001_0001;
const TYPE_BACKEND_VK: u64 = 0x0100_0003;

const ENABLE_HIGH_DYNAMIC_RANGE: u32 = 1 << 0;
const ENABLE_DEPTH_INVERTED: u32 = 1 << 3;
const ENABLE_DEPTH_INFINITE: u32 = 1 << 4;
const ENABLE_AUTO_EXPOSURE: u32 = 1 << 5;

const RESOURCE_TYPE_TEXTURE2D: u32 = 2;
const USAGE_READ_ONLY: u32 = 0;
const USAGE_UAV: u32 = 1 << 1;
/// FFX_API_RESOURCE_STATE_UNORDERED_ACCESS: VK_IMAGE_LAYOUT_GENERAL, where
/// the port keeps its images (the library transitions as it needs and back).
const STATE_UNORDERED_ACCESS: u32 = 1 << 1;

fn surface_format(f: vk::Format) -> u32 {
    match f {
        vk::Format::R16G16B16A16_SFLOAT => 4,
        vk::Format::R16G16_SFLOAT => 18,
        vk::Format::R32_SFLOAT => 28,
        vk::Format::R32G32_SFLOAT => 6,
        vk::Format::R8G8B8A8_UNORM => 10,
        // (What it is told of particles. Without its number the library made a view of no format at all, and nothing was told: 2026-12-28, another port of the owner's.)
        vk::Format::R8_UNORM => 25,
        // (The finished picture's possible formats, upscaling.)
        vk::Format::R32G32B32A32_SFLOAT => 3,
        vk::Format::R8G8B8A8_SRGB => 12,
        vk::Format::B8G8R8A8_UNORM => 14,
        vk::Format::B8G8R8A8_SRGB => 15,
        vk::Format::B10G11R11_UFLOAT_PACK32 => 16,
        vk::Format::A2B10G10R10_UNORM_PACK32 => 17,
        _ => 0,
    }
}

fn resource(i: &Img, usage: u32) -> Resource {
    Resource {
        resource: ash::vk::Handle::as_raw(i.image) as *mut c_void,
        desc: ResourceDesc { ty: RESOURCE_TYPE_TEXTURE2D, format: surface_format(i.format), width: i.width, height: i.height, depth: 1, mips: 1, flags: 0, usage },
        state: STATE_UNORDERED_ACCESS,
    }
}

const NO_RESOURCE: Resource = Resource { resource: std::ptr::null_mut(), desc: ResourceDesc { ty: 0, format: 0, width: 0, height: 0, depth: 0, mips: 0, flags: 0, usage: 0 }, state: 0 };

unsafe extern "C" fn message(ty: u32, text: *const u16) {
    if text.is_null() {
        return;
    }
    let mut n = 0;
    while unsafe { *text.add(n) } != 0 && n < 4096 {
        n += 1;
    }
    let s = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(text, n) });
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
        crate::say!("upscaler: FSR {}: {}", if ty == 0 { "error" } else { "warning" }, s.trim());
    }
}

/// The library frees its views of a picture's images three pictures later, by count, not when the card is through with them (`FFX_MAX_QUEUED_FRAMES`, four, in its `ffx_vk.cpp`). With pictures between frames and
/// generated ones there are up to twelve under way. So it gets a function of ours for that, which keeps them until nothing uses them any more. (Another port of the owner's, 2026-12-28.)
static DESTROY_VIEW: OnceLock<vk::PFN_vkDestroyImageView> = OnceLock::new();
struct View(vk::Device, vk::ImageView);
impl Drop for View {
    fn drop(&mut self) {
        if let Some(f) = DESTROY_VIEW.get() {
            // SAFETY: a view of the library's own, which it has let go; the card is through with it.
            unsafe { f(self.0, self.1, std::ptr::null()) };
        }
    }
}
unsafe extern "system" fn destroy_view(d: vk::Device, v: vk::ImageView, _: *const vk::AllocationCallbacks<'_>) {
    if v == vk::ImageView::null() {
        return;
    }
    match crate::gpu() {
        Some(g) => g.let_go(View(d, v)),
        None => drop(View(d, v)),
    }
}
unsafe extern "system" fn function(d: vk::Device, name: *const std::ffi::c_char) -> vk::PFN_vkVoidFunction {
    // SAFETY: the loader's own function with the library's arguments; what it finds has the type of the function it stands for.
    unsafe {
        let f = (ctx().instance.fp_v1_0().get_device_proc_addr)(d, name)?;
        if std::ffi::CStr::from_ptr(name) != c"vkDestroyImageView" {
            return Some(f);
        }
        let _ = DESTROY_VIEW.set(std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkDestroyImageView>(f));
        Some(std::mem::transmute::<vk::PFN_vkDestroyImageView, unsafe extern "system" fn()>(destroy_view))
    }
}

/// Held while the library is at work: its loader knows all contexts, and one is made on a thread of its own here while another one works.
static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn alone() -> std::sync::MutexGuard<'static, ()> {
    ALONE.lock().unwrap_or_else(|e| e.into_inner())
}

pub struct Fsr {
    ctx: Context,
}

// (The context is used by one thread at a time: `upscale::STATE`'s lock.)
unsafe impl Send for Fsr {}

impl Fsr {
    pub fn new(k: Key) -> Result<Fsr, String> {
        let a = api()?;
        let c = ctx();
        let mut backend = CreateBackendVk {
            header: Header { ty: TYPE_BACKEND_VK, next: std::ptr::null_mut() },
            device: VkDeviceContext { device: c.device.handle(), pdev: c.pdev, get_device_proc_addr: function },
        };
        let mut desc = CreateUpscale {
            header: Header { ty: TYPE_CREATE_UPSCALE, next: &mut backend.header },
            // (The scene before exposure, HDR, with its exposure or the library's
            // own; or the finished picture, LDR.
            // Reversed depth with an infinite far plane either way.)
            flags: ENABLE_DEPTH_INVERTED | ENABLE_DEPTH_INFINITE | if k.ldr { 0 } else { ENABLE_HIGH_DYNAMIC_RANGE | if k.exposed { 0 } else { ENABLE_AUTO_EXPOSURE } },
            max_render: Dim { w: k.render.0, h: k.render.1 },
            max_upscale: Dim { w: k.output.0, h: k.output.1 },
            message: Some(message),
        };
        let mut ctx: Context = std::ptr::null_mut();
        let r = {
            let _alone = alone();
            unsafe { (a.create)(&mut ctx, &mut desc.header, std::ptr::null()) }
        };
        if r != 0 || ctx.is_null() {
            return Err(format!("ffxCreateContext returned {r}"));
        }
        Ok(Fsr { ctx })
    }
}

impl Backend for Fsr {
    fn evaluate(&mut self, cb: vk::CommandBuffer, f: &Frame) -> Result<(), String> {
        let a = api()?;
        let d = DispatchUpscale {
            header: Header { ty: TYPE_DISPATCH_UPSCALE, next: std::ptr::null_mut() },
            command_list: ash::vk::Handle::as_raw(cb) as *mut c_void,
            color: resource(f.color, USAGE_READ_ONLY),
            depth: resource(f.depth, USAGE_READ_ONLY),
            motion_vectors: resource(f.mv, USAGE_READ_ONLY),
            exposure: f.exposure.map_or(NO_RESOURCE, |e| resource(e, USAGE_READ_ONLY)),
            reactive: f.mask.map_or(NO_RESOURCE, |m| resource(m, USAGE_READ_ONLY)),
            transparency: NO_RESOURCE,
            output: resource(f.output, USAGE_UAV),
            jitter: [f.jitter.0, f.jitter.1],
            mv_scale: [f.mv_scale.0, f.mv_scale.1],
            render_size: Dim { w: f.size.0, h: f.size.1 },
            upscale_size: Dim { w: f.out_size.0, h: f.out_size.1 },
            enable_sharpening: false,
            sharpness: 0.0,
            frame_time_delta: f.dt_ms,
            pre_exposure: 1.0,
            reset: f.reset,
            // (An infinite far plane, `ENABLE_DEPTH_INFINITE`.)
            camera_near: f.near,
            camera_far: f32::MAX,
            camera_fov_vertical: f.fov_y,
            view_space_to_meters: 1.0,
            flags: 0,
        };
        let r = {
            let _alone = alone();
            unsafe { (a.dispatch)(&mut self.ctx, &d.header) }
        };
        if r != 0 {
            return Err(format!("ffxDispatch returned {r}"));
        }
        Ok(())
    }
}

impl Drop for Fsr {
    fn drop(&mut self) {
        if let Ok(a) = api() {
            let _alone = alone();
            unsafe { (a.destroy)(&mut self.ctx, std::ptr::null()) };
        }
    }
}

// ---------------------------------------------------------------------------
// Pictures between two (`generate`): FSR Frame Generation, without its swapchain (`NO_SWAPCHAIN`): the picture alone

const GENERATOR: &str = "amd_fidelityfx_framegeneration_vk.dll";
const TYPE_CREATE_GENERATION: u64 = 0x0002_0001;
const TYPE_CONFIGURE_GENERATION: u64 = 0x0002_0002;
const TYPE_DISPATCH_GENERATION: u64 = 0x0002_0003;
const TYPE_PREPARE_GENERATION: u64 = 0x0002_000C;
const TYPE_GENERATION_VERSION: u64 = 0x0002_000E;
/// The headers' version these structures are from (4.0.2).
const GENERATION_VERSION: u32 = 4 << 22 | 2;
const GENERATION_DEPTH_INVERTED: u32 = 1 << 3;
const GENERATION_HIGH_DYNAMIC_RANGE: u32 = 1 << 5;
/// The library makes the picture and leaves the window alone.
const NO_SWAPCHAIN: u32 = 1 << 3;

#[repr(C)]
struct CreateGeneration {
    header: Header,
    flags: u32,
    display: Dim,
    max_render: Dim,
    format: u32,
}

#[repr(C)]
struct Version {
    header: Header,
    version: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Rect {
    left: i32,
    top: i32,
    width: i32,
    height: i32,
}

#[repr(C)]
struct ConfigureGeneration {
    header: Header,
    swapchain: *mut c_void,
    present_callback: *const c_void,
    present_context: *mut c_void,
    generation_callback: *const c_void,
    generation_context: *mut c_void,
    enabled: bool,
    allow_async: bool,
    bare: Resource,
    flags: u32,
    only_generated: bool,
    rect: Rect,
    frame: u64,
}

#[repr(C)]
struct PrepareGeneration {
    header: Header,
    frame: u64,
    flags: u32,
    command_list: *mut c_void,
    render: Dim,
    jitter: [f32; 2],
    mv_scale: [f32; 2],
    dt_ms: f32,
    reset: bool,
    near: f32,
    far: f32,
    fov_y: f32,
    meters: f32,
    depth: Resource,
    motion: Resource,
    pos: [f32; 3],
    up: [f32; 3],
    right: [f32; 3],
    fwd: [f32; 3],
}

#[repr(C)]
struct DispatchGeneration {
    header: Header,
    command_list: *mut c_void,
    picture: Resource,
    outputs: [Resource; 4],
    generated: u32,
    reset: bool,
    /// 0 an ordinary display's, 1 HDR10's.
    transfer: u32,
    luminance: [f32; 2],
    rect: Rect,
    frame: u64,
}

/// Whether FSR's frame generation can run here.
pub(crate) fn generates() -> Result<(), String> {
    if !crate::folders().iter().any(|d| d.join(GENERATOR).is_file()) {
        return Err(format!("AMD's {GENERATOR} is not in the upscalers folder"));
    }
    crate::available(crate::Method::Fsr)
}

/// FSR Frame Generation for one size of pictures.
pub(crate) struct Between {
    ctx: Context,
    key: crate::generate::Key,
}

// (Used by one thread at a time.)
unsafe impl Send for Between {}

impl Between {
    pub fn new(key: crate::generate::Key) -> Result<Between, String> {
        let a = api()?;
        // (By its path, before the loader looks for it by its name.)
        static LOADED: OnceLock<Result<isize, String>> = OnceLock::new();
        LOADED.get_or_init(|| crate::load_library(GENERATOR)).as_ref().map_err(|e| e.clone())?;
        let c = ctx();
        let format = surface_format(key.format);
        if format == 0 {
            return Err(format!("FSR knows no pictures in {:?}", key.format));
        }
        let mut backend = CreateBackendVk {
            header: Header { ty: TYPE_BACKEND_VK, next: std::ptr::null_mut() },
            device: VkDeviceContext { device: c.device.handle(), pdev: c.pdev, get_device_proc_addr: function },
        };
        let mut version = Version { header: Header { ty: TYPE_GENERATION_VERSION, next: &mut backend.header }, version: GENERATION_VERSION };
        let mut desc = CreateGeneration {
            header: Header { ty: TYPE_CREATE_GENERATION, next: &mut version.header },
            flags: GENERATION_DEPTH_INVERTED | if key.hdr { GENERATION_HIGH_DYNAMIC_RANGE } else { 0 },
            display: Dim { w: key.size.0, h: key.size.1 },
            max_render: Dim { w: key.render.0, h: key.render.1 },
            format,
        };
        let mut ctx: Context = std::ptr::null_mut();
        let r = {
            let _alone = alone();
            unsafe { (a.create)(&mut ctx, &mut desc.header, std::ptr::null()) }
        };
        if r != 0 || ctx.is_null() {
            return Err(format!("FSR Frame Generation not made ({r})"));
        }
        Ok(Between { ctx, key })
    }
}

impl crate::generate::Generator for Between {
    fn most(&self) -> u32 {
        1
    }

    fn generate(&mut self, cb: vk::CommandBuffer, g: &crate::generate::Given, to: &[Img]) -> Result<(), String> {
        let a = api()?;
        let _alone = alone();
        let list = ash::vk::Handle::as_raw(cb) as *mut c_void;
        let whole = Rect { left: 0, top: 0, width: self.key.size.0 as i32, height: self.key.size.1 as i32 };
        let said = |what: &str, r: u32| if r == 0 { Ok(()) } else { Err(format!("FSR Frame Generation: {what} returned {r}")) };
        let c = ConfigureGeneration {
            header: Header { ty: TYPE_CONFIGURE_GENERATION, next: std::ptr::null_mut() },
            swapchain: std::ptr::null_mut(),
            present_callback: std::ptr::null(),
            present_context: std::ptr::null_mut(),
            generation_callback: std::ptr::null(),
            generation_context: std::ptr::null_mut(),
            enabled: true,
            allow_async: false,
            bare: g.bare.map_or(NO_RESOURCE, |i| resource(i, USAGE_READ_ONLY)),
            flags: NO_SWAPCHAIN,
            only_generated: false,
            rect: whole,
            frame: g.number,
        };
        // SAFETY: the descriptions live through the calls; the context is this thread's for now; the images are in the general layout.
        said("its setting", unsafe { (a.configure)(&mut self.ctx, &c.header) })?;
        let v = &g.camera;
        let p = PrepareGeneration {
            header: Header { ty: TYPE_PREPARE_GENERATION, next: std::ptr::null_mut() },
            frame: g.number,
            flags: 0,
            command_list: list,
            render: Dim { w: g.render.0, h: g.render.1 },
            jitter: [g.jitter.0, g.jitter.1],
            mv_scale: [g.scale.0, g.scale.1],
            dt_ms: g.dt_ms.clamp(1.0, 100.0),
            reset: g.before.is_none(),
            near: v.near,
            far: v.far,
            fov_y: v.fov_y,
            meters: 1.0,
            depth: resource(g.depth, USAGE_READ_ONLY),
            motion: resource(g.motion, USAGE_READ_ONLY),
            pos: v.pos,
            up: v.up,
            right: v.right,
            fwd: v.fwd,
        };
        said("its preparation", unsafe { (a.dispatch)(&mut self.ctx, &p.header) })?;
        let Some(o) = to.first() else { return Ok(()) };
        let d = DispatchGeneration {
            header: Header { ty: TYPE_DISPATCH_GENERATION, next: std::ptr::null_mut() },
            command_list: list,
            picture: resource(g.picture, USAGE_READ_ONLY),
            outputs: [resource(o, USAGE_UAV), NO_RESOURCE, NO_RESOURCE, NO_RESOURCE],
            generated: 1,
            reset: g.before.is_none(),
            transfer: self.key.hdr as u32,
            luminance: if self.key.hdr { [0.0, 1000.0] } else { [0.0, 0.0] },
            rect: whole,
            frame: g.number,
        };
        said("the picture", unsafe { (a.dispatch)(&mut self.ctx, &d.header) })
    }
}

impl Drop for Between {
    fn drop(&mut self) {
        if let Ok(a) = api() {
            let _alone = alone();
            unsafe { (a.destroy)(&mut self.ctx, std::ptr::null()) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    /// The structures' sizes and fields' places as the headers' C layout has them (64 bits).
    #[test]
    fn as_the_headers_lay_them_out() {
        assert_eq!((size_of::<Resource>(), size_of::<CreateGeneration>(), size_of::<Version>()), (48, 40, 24));
        assert_eq!([offset_of!(ConfigureGeneration, enabled), offset_of!(ConfigureGeneration, bare), offset_of!(ConfigureGeneration, flags), offset_of!(ConfigureGeneration, rect), offset_of!(ConfigureGeneration, frame), size_of::<ConfigureGeneration>()], [56, 64, 112, 120, 136, 144]);
        assert_eq!([offset_of!(PrepareGeneration, command_list), offset_of!(PrepareGeneration, dt_ms), offset_of!(PrepareGeneration, depth), offset_of!(PrepareGeneration, pos), size_of::<PrepareGeneration>()], [32, 64, 88, 184, 232]);
        assert_eq!([offset_of!(DispatchGeneration, picture), offset_of!(DispatchGeneration, outputs), offset_of!(DispatchGeneration, generated), offset_of!(DispatchGeneration, transfer), offset_of!(DispatchGeneration, rect), offset_of!(DispatchGeneration, frame), size_of::<DispatchGeneration>()], [24, 72, 264, 272, 284, 304, 312]);
    }
}
