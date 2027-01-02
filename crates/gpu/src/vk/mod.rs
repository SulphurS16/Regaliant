//! The layer on Vulkan 1.3.

mod anti_lag;
mod binary;
mod commands;
mod diary;
mod fault;
mod graves;
mod latency;
mod memory;
mod pages;
mod pipeline;
mod query;
mod resources;
mod rest;
mod swapchain;

pub use anti_lag::Step as LagStep;
pub use binary::{SAID_IN_PLAY, Unkept};
pub use commands::{Commands, Meets, Pass, Submission};
pub use commands::{IDLE_MS, KEEP_BEGUN, SHOWN_BY_FIRST};
pub use diary::LOST_FILE;
pub use fault::{MARKS, WHOSE};
pub use latency::{Latency, Mark, Sleep, Timing};
pub use memory::{MappedRange, Memory};
pub use pages::{Grown, MOST as PAGES_MOST, Pages};
pub use pipeline::{Module, Part, Pipeline};
pub use query::Query;
/// What one piece of work on the device signals and another waits for.
pub type Semaphore = vk::Semaphore;
pub use resources::{Buffer, GLOBALS_BYTES, HIGH_ENTRIES, Image, SHARED_BUFFERS, Slots, View, vk_format};
pub use commands::{TELL_WAITS, WAITS};
pub use swapchain::{Present, Refusal, Showing, Surface, Swapchain, WINDOW_TRY};

use crate::{Caps, Queue, gpu_log};
use ash::{khr, vk};
use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_char};
use std::sync::atomic::{AtomicU64, Ordering::*};

/// The device. Made once and kept for the program's life, so everything holds a plain reference to it.
pub struct Gpu {
    _entry: ash::Entry,
    pub(crate) instance: ash::Instance,
    pub(crate) pdev: vk::PhysicalDevice,
    pub(crate) dev: ash::Device,
    pub(crate) swap: khr::swapchain::Device,
    /// Only with `Caps::present_wait`, `Caps::reflex`, `Caps::anti_lag`, `Caps::clocks`.
    pub(crate) waits: Option<khr::present_wait::Device>,
    pub(crate) latency: Option<ash::nv::low_latency2::Device>,
    pub(crate) anti_lag: Option<anti_lag::Update>,
    pub(crate) clocks: Option<latency::Clocks>,
    pub(crate) calibration: Mutex<Option<latency::Calibration>>,
    /// One driver call on the window's swapchain at a time (`latency`).
    pub(crate) swap_calls: Mutex<()>,
    /// Which frame the work submitted now belongs to, by the number it is presented with (`set_frame`).
    pub(crate) frame: AtomicU64,
    /// To see memory of the process (`Caps::import`).
    pub(crate) host_memory: Option<HostMemory>,
    pub(crate) dynamic: ash::ext::extended_dynamic_state3::Device,
    pub(crate) stats: Option<khr::pipeline_executable_properties::Device>,
    pub(crate) tells_code: bool,
    pub(crate) surface: khr::surface::Instance,
    /// What a window's HDR10 frames were made for; a screen that is the window's own.
    pub(crate) hdr: Option<ash::ext::hdr_metadata::Device>,
    pub(crate) alone: Option<ash::ext::full_screen_exclusive::Device>,
    debug: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    pub(crate) debug_dev: Option<ash::ext::debug_utils::Device>,
    /// By `Queue`; the first in place of those the device doesn't have.
    queue: Mutex<[vk::Queue; 3]>,
    /// One that only hands frames to the window (`showing`). None: the first one does.
    shows: Option<Mutex<vk::Queue>>,
    pub(crate) family: u32,
    /// By `Queue`: their families; every different one once, where there are several.
    pub(crate) families: [u32; 3],
    pub(crate) sharing: Vec<u32>,
    pub caps: Caps,
    pub(crate) memory: memory::Allocator,
    pub(crate) table: resources::Table,
    pub(crate) layout: vk::PipelineLayout,
    /// The pipeline caches (`CACHES`; what is made of a program goes to the one its words' hash names).
    pub(crate) caches: Vec<vk::PipelineCache>,
    pub(crate) queries: query::Queries,
    /// By `Queue`: its value is the last of its submissions the device finished. (All are counted together, whichever queue they go to.)
    timelines: [vk::Semaphore; 3],
    /// By `Queue`: its submissions the device wasn't done with when it was asked last, in order.
    open: Mutex<[VecDeque<u64>; 3]>,
    submitted: AtomicU64,
    finished: AtomicU64,
    /// By `Queue`: the last submission there that work in every other one may need (`submit`'s: uploads, the tables).
    common: [AtomicU64; 3],
    /// For each queue, how far of each of the others its work has waited for.
    seen: [[AtomicU64; 3]; 3],
    /// The last submission whose garbage has been freed (`freed_through`).
    freed: AtomicU64,
    /// What to free once nothing names it.
    pub(crate) garbage: rest::Rest<Garbage>,
    free_commands: Mutex<Vec<(u64, commands::Recorder)>>,
    recorders: std::sync::atomic::AtomicUsize,
    /// Small work that goes ahead of the next submission, and how many pieces it is (`Gpu::soon`).
    small: Mutex<Option<(Commands, u32)>>,
    /// Recordings begun ahead by the cleaner.
    ready_commands: Mutex<Vec<commands::Recorder>>,
    /// Asks the cleaner to look what the device is done with.
    clean: (Mutex<bool>, Condvar),
    /// `told_work`.
    pub(crate) work: [AtomicU64; 17],
    pub(crate) fault: fault::Fault,
    /// Buffers may have nothing behind them, and reads there give zeros.
    pub(crate) sparse: bool,
    /// Several parts of such a buffer can lie over the same memory (`buffer_in_pages`).
    pub(crate) aliased: bool,
    /// Images may have their memory in pages (`pages`): the blocks it comes from, and the queue that is told, where it does nothing else.
    pub(crate) pages_on: bool,
    /// Bytes of the images whose memory comes in pages, by their whole size (`pages::MOST`).
    pub(crate) paged: AtomicU64,
    pub(crate) pool: pages::Pool,
    pub(crate) graves: graves::Graves,
    /// A queue's count says that the device is lost.
    gone: std::sync::atomic::AtomicBool,
    binds: Option<Mutex<vk::Queue>>,
    /// Compiled pipelines kept by the port (`binary`), where the device can.
    pub(crate) binaries: Option<binary::Binaries>,
    /// The same where it can't.
    pub(crate) apart: Option<binary::Apart>,
    pub(crate) guard: crate::guard::Guard,
    /// The system says how much of the card's memory this program may have (`memory_share`).
    says_budget: bool,
    /// How often the driver found no memory for a recording or a submission, and when last (`Gpu::short`).
    shorts: AtomicU64,
    short_at: Mutex<Option<std::time::Instant>>,
}

/// Pipeline caches, kept in one file: NVIDIA's driver holds a limited amount in one cache and lets the oldest go for anything new
/// (2026-12-21, `gnm/examples/partcache.rs`: with the game's 654 MiB cache 20,000 parts were compiled again, 23 ms each, and the file
/// grew by 1 MiB; every start compiled some 15,000 parts). Spread over several, each stays below that. With eight, each held 61 to 65.5
/// MiB, 509.5 MiB in all, after a day of runs: the pipelines a start makes from the store came to more, the oldest were let go at every
/// start, and from one run to the next starts compiled 6,000 to 16,000 parts again (runs 20261221-051943 to -052819). Thirty-two hold
/// up to about 2 GiB.
pub const CACHES: usize = 32;
/// A point among the recordings (`Gpu::point`).
pub struct Point {
    begun: u64,
    at: Option<u64>,
}

/// What is let go stays for so many submissions more at least, some two frames' of two queues (and until the recordings begun before were sent: `rest`).
pub const REST: u64 = 48;
/// So long the driver is asked again where it finds no memory.
pub(crate) const PATIENT: std::time::Duration = std::time::Duration::from_secs(4);
/// Bytes of pipeline caches read at the start (0: a first start, or the driver changed).
pub static CACHE_READ: AtomicU64 = AtomicU64::new(0);
const CACHES_MAGIC: &[u8; 8] = b"SOTCPC32";

/// Several caches' data in one file: the magic, then each one's length (u64) and data. Anything else is no cache (one of an older
/// build, kept in one piece, is let go: it was full).
fn caches_split(b: &[u8]) -> Vec<&[u8]> {
    let mut out = vec![&b[0..0]; CACHES];
    if !b.starts_with(CACHES_MAGIC) {
        return out;
    }
    let mut at = 8;
    for o in out.iter_mut() {
        let Some(n) = b.get(at..at + 8).map(|x| u64::from_le_bytes(x.try_into().unwrap()) as usize) else { break };
        let Some(d) = b.get(at + 8..at + 8 + n) else { break };
        *o = d;
        at += 8 + n;
    }
    out
}

/// The version of whoever uses this, set before `Gpu::new`: what a driver crashed on is asked for again by another one (it may be made otherwise, or never have been the driver's fault).
pub static VERSION: Mutex<String> = Mutex::new(String::new());
/// Where the compiled pipelines are kept (`binary`); set before `Gpu::new`. None: not kept.
pub static BINARIES: Mutex<Option<std::path::PathBuf>> = Mutex::new(None);

// SAFETY: Vulkan's objects may be used from any thread; those that need one user at a time are behind locks.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

/// What libraries of other makers want of a device before it is opened (`Gpu::new`): given where it has it.
pub trait Extras {
    fn instance(&self) -> Vec<CString>;
    fn device(&self, i: vk::Instance, p: vk::PhysicalDevice) -> Vec<CString>;
    /// Structures of features by their type, alive as long as the library.
    fn features(&self, i: vk::Instance, p: vk::PhysicalDevice) -> Vec<(vk::StructureType, *const std::ffi::c_void)>;
    /// Around the one call that makes the device; `with`: the extensions it is made with, everybody's.
    fn making(&self, _with: &[&CStr], make: &mut dyn FnMut()) {
        make();
    }
    /// The card couldn't be opened with what they ask for. Whether they ask for less from now on: then the same card is tried once more before the next one gets its turn.
    fn less(&self, _why: &str) -> bool {
        false
    }
}
pub struct Raw<'a> {
    pub instance: &'a ash::Instance,
    pub physical: vk::PhysicalDevice,
    pub device: &'a ash::Device,
}

/// The one function of `VK_EXT_external_memory_host`.
pub(crate) struct HostMemory {
    device: vk::Device,
    get: vk::PFN_vkGetMemoryHostPointerPropertiesEXT,
}
impl HostMemory {
    /// # Safety
    /// As the interface says.
    pub unsafe fn get_memory_host_pointer_properties(&self, kind: vk::ExternalMemoryHandleTypeFlags, p: *const std::ffi::c_void, out: &mut vk::MemoryHostPointerPropertiesEXT) -> Result<(), vk::Result> {
        unsafe { (self.get)(self.device, kind, p, out) }.result()
    }
}

pub(crate) enum Garbage {
    Image(vk::Image, Memory),
    View(vk::ImageView),
    /// Entries of the table.
    Slots(u32, u32),
    /// With its address.
    Buffer(vk::Buffer, Memory, u64),
    /// Memory behind parts of an image.
    Pages(Vec<pages::Run>),
    Pipeline(vk::Pipeline, Vec<std::sync::Arc<Part>>),
    /// What frees itself as it is dropped (another maker's library's).
    Other(Box<dyn std::any::Any + Send>),
}

/// A structure with one switch, for extensions newer than the bindings. Some have a second one (unified layouts': for video), which
/// stays off: left out here, whatever lay in the padding was asked for.
#[repr(C)]
struct Switch {
    ty: i32,
    next: *mut std::ffi::c_void,
    on: u32,
    other: u32,
}
impl Switch {
    fn new(ty: i32) -> Switch {
        Switch { ty, next: std::ptr::null_mut(), on: 0, other: 0 }
    }
}

pub(crate) fn err<T>(what: &str, r: Result<T, vk::Result>) -> Result<T, String> {
    r.map_err(|e| format!("{what}: {e}"))
}

unsafe extern "system" fn on_message(sev: vk::DebugUtilsMessageSeverityFlagsEXT, _ty: vk::DebugUtilsMessageTypeFlagsEXT, d: *const vk::DebugUtilsMessengerCallbackDataEXT, _u: *mut std::ffi::c_void) -> vk::Bool32 {
    static SEEN: Mutex<Vec<(i32, u32)>> = Mutex::new(Vec::new());
    // SAFETY: the layer's message, valid during the call.
    let (id, text) = unsafe { ((*d).message_id_number, if (*d).p_message.is_null() { "".into() } else { CStr::from_ptr((*d).p_message).to_string_lossy() }) };
    let mut seen = SEEN.lock();
    let n = match seen.iter_mut().find(|x| x.0 == id) {
        Some(x) => {
            x.1 += 1;
            x.1
        }
        None => {
            seen.push((id, 1));
            1
        }
    };
    drop(seen);
    if n <= 3 {
        gpu_log!(if sev.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) { 2 } else { 1 }, "validation ({n}): {text}");
    }
    vk::FALSE
}

/// Extras this run does without (`GPU_WITHOUT=geometry,robust,...`), to try the fallbacks on a device that has them.
fn without(what: &str) -> bool {
    std::env::var("GPU_WITHOUT").is_ok_and(|v| v.split([',', '+']).any(|x| x.trim() == what))
}

fn with(what: &str) -> bool {
    std::env::var("GPU_WITH").is_ok_and(|v| v.split([',', '+']).any(|x| x.trim() == what))
}

impl Gpu {
    /// Opens the best device, or the next one where that lacks something or can't be opened. `cache`: the pipeline cache kept from earlier runs.
    pub fn new(cache: &[u8], validate: bool, extras: Option<&dyn Extras>) -> Result<&'static Gpu, String> {
        let mut first = None;
        for k in 0.. {
            let mut r = Self::open(cache, validate, extras, k);
            while let Err(e) = &r
                && extras.is_some_and(|x| x.less(e))
            {
                gpu_log!(1, "{e}");
                r = Self::open(cache, validate, extras, k);
            }
            match r {
                Ok(Some(g)) => return Ok(g),
                Ok(None) => break,
                // (No fault of the card's: Vulkan itself isn't there.)
                Err(e) if first.as_ref() == Some(&e) => break,
                Err(e) => {
                    gpu_log!(1, "{e}");
                    first.get_or_insert(e);
                }
            }
        }
        Err(first.unwrap_or_else(|| "no graphics device with Vulkan 1.3".into()))
    }

    /// Opens the device that is the best but `after`. None: there is none.
    fn open(cache: &[u8], validate: bool, extras: Option<&dyn Extras>, after: usize) -> Result<Option<&'static Gpu>, String> {
        // SAFETY: Vulkan's own rules, followed throughout this function.
        unsafe {
            let entry = ash::Entry::load().map_err(|e| format!("no Vulkan: {e}"))?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3).application_name(c"native").engine_name(c"native");
            let have: Vec<vk::ExtensionProperties> = entry.enumerate_instance_extension_properties(None).unwrap_or_default();
            let has = |n: &CStr| have.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
            let mut exts: Vec<*const c_char> = Vec::new();
            for n in [khr::surface::NAME, khr::win32_surface::NAME, khr::xlib_surface::NAME, khr::wayland_surface::NAME, ash::ext::metal_surface::NAME, ash::ext::swapchain_colorspace::NAME, khr::get_surface_capabilities2::NAME] {
                if has(n) {
                    exts.push(n.as_ptr());
                }
            }
            // (`GPU_LABELS=1`: the frame's passes and levels named for frame debuggers and Nsight's GPU Trace, without validation.)
            let labels = has(ash::ext::debug_utils::NAME) && (validate || std::env::var("GPU_LABELS").is_ok_and(|v| v != "0"));
            let debug = has(ash::ext::debug_utils::NAME) && validate;
            // (Test runs that leave marks keep a diary too: which object each address belongs to, by the driver's own word.)
            // (After a lost device the game asks for this too, `WHOSE`.)
            let diary = (fault::MARKS.load(Relaxed) != 0 || fault::WHOSE.load(Relaxed)) && has(ash::ext::debug_utils::NAME) && !without("diary");
            if labels || diary {
                exts.push(ash::ext::debug_utils::NAME.as_ptr());
            }
            let more: Vec<CString> = extras.map(|e| e.instance()).unwrap_or_default();
            for e in &more {
                if has(e) && !exts.iter().any(|&p| CStr::from_ptr(p) == e.as_c_str()) {
                    exts.push(e.as_ptr());
                }
            }
            let mut flags = vk::InstanceCreateFlags::empty();
            if has(khr::portability_enumeration::NAME) {
                exts.push(khr::portability_enumeration::NAME.as_ptr());
                flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
            }
            let layer = c"VK_LAYER_KHRONOS_validation".as_ptr();
            let layers: Vec<*const c_char> = if validate && entry.enumerate_instance_layer_properties().unwrap_or_default().iter().any(|l| l.layer_name_as_c_str() == Ok(c"VK_LAYER_KHRONOS_validation")) { vec![layer] } else { vec![] };
            if validate {
                // (Said either way: a run under the checks that says nothing else has to be told from one without.)
                gpu_log!(1, "{}", if layers.is_empty() { "no validation layer found" } else { "Vulkan's own checks are on" });
            }
            let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(&exts).enabled_layer_names(&layers).flags(flags), None).map_err(|e| format!("Vulkan instance: {e}"))?;
            let debug = if debug {
                let d = ash::ext::debug_utils::Instance::new(&entry, &instance);
                let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                    .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
                    .message_type(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION | vk::DebugUtilsMessageTypeFlagsEXT::GENERAL | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE)
                    .pfn_user_callback(Some(on_message));
                d.create_debug_utils_messenger(&info, None).ok().map(|m| (d, m))
            } else if diary {
                let d = ash::ext::debug_utils::Instance::new(&entry, &instance);
                let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                    .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::INFO)
                    .message_type(vk::DebugUtilsMessageTypeFlagsEXT::DEVICE_ADDRESS_BINDING)
                    .pfn_user_callback(Some(diary::on_binding));
                d.create_debug_utils_messenger(&info, None).ok().map(|m| (d, m))
            } else {
                None
            };
            // The device: one that does Vulkan 1.3 with what the base path needs, a discrete one before an integrated one.
            let offline = std::env::var("GPU_OFFLINE").is_ok_and(|v| v == "1");
            let mut there: Vec<(u32, vk::PhysicalDevice, u32)> = Vec::new();
            for p in err("devices", instance.enumerate_physical_devices())? {
                let props = instance.get_physical_device_properties(p);
                let name = props.device_name_as_c_str().unwrap_or(c"?").to_string_lossy().into_owned();
                if props.api_version < vk::API_VERSION_1_3 {
                    gpu_log!(0, "{name}: Vulkan {}.{} only", vk::api_version_major(props.api_version), vk::api_version_minor(props.api_version));
                    continue;
                }
                let fam = instance.get_physical_device_queue_family_properties(p).iter().position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE));
                // (`GPU_OFFLINE=1`: AMD's driver told to go on without a card, `AMDVLK_NULL_GPU`, has no queues; it compiles as for one.)
                let Some(fam) = fam.or(offline.then_some(0)) else { continue };
                let wanted = std::env::var("GPU_DEVICE").is_ok_and(|v| name.to_lowercase().contains(&v.to_lowercase()));
                let score = match props.device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 3,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
                    vk::PhysicalDeviceType::VIRTUAL_GPU => 1,
                    _ => 0,
                } + if wanted { 100 } else { 0 };
                there.push((score, p, fam as u32));
            }
            there.sort_by_key(|x| std::cmp::Reverse(x.0));
            let Some(&(_, pdev, family)) = there.get(after) else { return Ok(None) };
            let dev_exts: Vec<vk::ExtensionProperties> = instance.enumerate_device_extension_properties(pdev).unwrap_or_default();
            let dhas = |n: &CStr| dev_exts.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
            let mut f_border = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
            let mut f_robust = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
            let mut f_parts = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
            let mut f_dynamic = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
            let mut f_slopes = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
            let mut f_corners = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
            let mut f_meet = Switch::new(1000434000); // VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR
            let mut f_layout = Switch::new(1000527000); // VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
            if dhas(ash::ext::robustness2::NAME) {
                f2 = f2.push_next(&mut f_robust);
            }
            if dhas(ash::ext::custom_border_color::NAME) {
                f2 = f2.push_next(&mut f_border);
            }
            let parts = dhas(ash::ext::graphics_pipeline_library::NAME) && dhas(khr::pipeline_library::NAME) && !without("parts");
            if parts {
                f2 = f2.push_next(&mut f_parts);
            }
            let dynamic = dhas(ash::ext::extended_dynamic_state3::NAME) && !without("dynamic");
            if dynamic {
                f2 = f2.push_next(&mut f_dynamic);
            }
            // (Taken by the upscalers' programs where it is there; the same structure under its first name.)
            const SLOPES: &CStr = c"VK_KHR_compute_shader_derivatives";
            let slopes = dhas(SLOPES);
            if slopes {
                f2 = f2.push_next(&mut f_slopes);
            }
            let corners = dhas(khr::fragment_shader_barycentric::NAME) && !without("corners");
            if corners {
                f2 = f2.push_next(&mut f_corners);
            }
            const MEET: &CStr = c"VK_KHR_shader_maximal_reconvergence";
            const LAYOUT: &CStr = c"VK_KHR_unified_image_layouts";
            const LOOSE: &CStr = c"VK_EXT_dynamic_rendering_unused_attachments";
            let loose = dhas(LOOSE) && !without("loose");
            // (Presents with numbers, waiting for one until it is shown, Reflex, AMD's Anti-Lag 2: `latency`, `anti_lag`.)
            let mut f_ids = vk::PhysicalDevicePresentIdFeaturesKHR::default();
            let mut f_waits = vk::PhysicalDevicePresentWaitFeaturesKHR::default();
            let mut f_lag = anti_lag::Features::new(false);
            let (ids, lag) = (dhas(khr::present_id::NAME) && !without("present_id"), dhas(anti_lag::NAME) && !without("anti_lag"));
            let waits = ids && dhas(khr::present_wait::NAME) && !without("present_wait");
            let pretend_lag = std::env::var("GPU_WITH").is_ok_and(|v| v.split(',').any(|w| w == "anti_lag"));
            let mut f_loose = Switch::new(1000499000);
            let (meet, layout) = (dhas(MEET) && !without("reconverge"), dhas(LAYOUT) && !without("layout"));
            // (`GPU_COLD=1` tries a first start: nothing kept is used.)
            // **Not on AMD's RX 9000s**, where each pipeline has a cache of its own in its place, as on cards whose driver hands no binaries out (`binary::Apart`). All six losses of such cards came while prepared pipelines drew, and a player who
            // didn't have them prepared never lost the card (GitHub issue 88, 2027-01-01): so what AMD's newer compiler makes is no fault, and what its driver makes again out of handed-over binaries may be. Nobody here has such a card: **a
            // guess that fits, not proven**. The RX 5000 and 6000, which have AMD's older compiler, play from binaries without harm.
            let p_device = instance.get_physical_device_properties(pdev);
            let doubted = p_device.vendor_id == 0x1002 && (0x7550..0x75A0).contains(&p_device.device_id) && !with("binaries") || without("binaries");
            let keep = !doubted && dhas(binary::NAME) && dhas(khr::maintenance5::NAME) && BINARIES.lock().is_some() && !std::env::var("GPU_BINARIES").is_ok_and(|v| v == "0") && !std::env::var("GPU_COLD").is_ok_and(|v| v == "1");
            let (mut f_binary, mut f_m5) = (Switch::new(binary::FEATURES), Switch::new(1000470000));
            if ids {
                f2 = f2.push_next(&mut f_ids);
            }
            if waits {
                f2 = f2.push_next(&mut f_waits);
            }
            if lag {
                f2 = f2.push_next(&mut f_lag);
            }
            // (Structures this version of the bindings doesn't know: put in front of the chain by hand.)
            let mut chain = f2.p_next;
            if meet {
                f_meet.next = chain;
                chain = &raw mut f_meet as *mut _;
            }
            if layout {
                f_layout.next = chain;
                chain = &raw mut f_layout as *mut _;
            }
            if loose {
                f_loose.next = chain;
                chain = &raw mut f_loose as *mut _;
            }
            if keep {
                f_binary.next = chain;
                f_m5.next = &raw mut f_binary as *mut _;
                chain = &raw mut f_m5 as *mut _;
            }
            f2.p_next = chain;
            instance.get_physical_device_features2(pdev, &mut f2);
            // (The device's clock read with the processor's, under its new name or its old one.)
            let clock_name = [khr::calibrated_timestamps::NAME, ash::ext::calibrated_timestamps::NAME].into_iter().find(|n| dhas(n)).filter(|_| !without("clocks"));
            let clock_name = clock_name.filter(|n| {
                let domains = if *n == khr::calibrated_timestamps::NAME {
                    khr::calibrated_timestamps::Instance::new(&entry, &instance).get_physical_device_calibrateable_time_domains(pdev)
                } else {
                    ash::ext::calibrated_timestamps::Instance::new(&entry, &instance).get_physical_device_calibrateable_time_domains(pdev)
                };
                domains.unwrap_or_default().contains(&vk::TimeDomainKHR::DEVICE)
            });
            let f = f2.features;
            let ids = ids && f_ids.present_id != 0;
            let waits = ids && waits && f_waits.present_wait != 0;
            let reflex = ids && dhas(ash::nv::low_latency2::NAME) && !without("reflex");
            let mut p_float = vk::PhysicalDeviceFloatControlsProperties::default();
            let mut p_driver = vk::PhysicalDeviceDriverProperties::default();
            let mut p_parts = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
            let mut p_host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            let mut p_lanes = vk::PhysicalDeviceSubgroupProperties::default();
            let mut p_sizes = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut p_index = vk::PhysicalDeviceDescriptorIndexingProperties::default();
            let mut p_id = vk::PhysicalDeviceIDProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p_id).push_next(&mut p_float).push_next(&mut p_driver).push_next(&mut p_lanes).push_next(&mut p_sizes).push_next(&mut p_index);
            let host = dhas(ash::ext::external_memory_host::NAME) && !without("import");
            if host {
                p2 = p2.push_next(&mut p_host);
            }
            if parts {
                p2 = p2.push_next(&mut p_parts);
            }
            let mut p_binary = binary::Properties::new();
            if keep {
                p_binary.next = p2.p_next;
                p2.p_next = &raw mut p_binary as *mut _;
            }
            instance.get_physical_device_properties2(pdev, &mut p2);
            let limits = p2.properties.limits;
            // (Which driver and card compiled what: the mark of the store of compiled pipelines.)
            let p = &p2.properties;
            let identity = [&p.vendor_id.to_le_bytes()[..], &p.device_id.to_le_bytes(), &p.driver_version.to_le_bytes(), &p.pipeline_cache_uuid].concat();
            let (vendor, device) = (p.vendor_id, p.device_id);
            // Memory in pages (`pages`): **not on NVIDIA's RTX 50 cards** (device numbers from 0x2B80 on). The one RTX 5060 Ti with 8 GB we have a log of was lost at every arrival in 1-1 (GitHub issue 85), while other
            // RTX 50 cards with 16 GB and more play there, and so does an RTX 3070 Ti with 8 GB. Only cards with little memory had their large arrays and longest lists in pages. It isn't proven that these
            // were it: no such card is here.
            let newest = vendor == 0x10DE && device >= 0x2B80;
            let sparse = f.sparse_binding != 0 && f.sparse_residency_buffer != 0 && p2.properties.sparse_properties.residency_non_resident_strict != 0 && !newest && !without("sparse");
            // (Images whose memory comes in pages: read where there is none, they give zeros as well.)
            let pages_on = sparse && f.sparse_residency_image2_d != 0 && !offline && !without("pages");
            // (`GPU_PAGES_MOST=<MiB>`: another bound for all of them, to compare.)
            if let Some(n) = std::env::var("GPU_PAGES_MOST").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
                pages::MOST.store(n << 20, Relaxed);
            }
            let aliased = sparse && f.sparse_residency_aliased != 0 && !offline && !without("parts");
            let name = p2.properties.device_name_as_c_str().unwrap_or(c"?").to_string_lossy().into_owned();
            let missing: Vec<&str> = [
                ("dynamic rendering", f13.dynamic_rendering),
                ("synchronization2", f13.synchronization2),
                ("descriptor indexing", f12.descriptor_indexing),
                ("partially bound descriptors", f12.descriptor_binding_partially_bound),
                ("runtime descriptor arrays", f12.runtime_descriptor_array),
                ("updates after binding", f12.descriptor_binding_sampled_image_update_after_bind & f12.descriptor_binding_storage_image_update_after_bind & f12.descriptor_binding_update_unused_while_pending),
                ("addresses of buffers", f12.buffer_device_address),
                ("timeline semaphores", f12.timeline_semaphore),
                ("queries reset by the processor", f12.host_query_reset),
                ("independent blending", f.independent_blend),
                ("indirect draws that begin at any instance", f.draw_indirect_first_instance),
                ("the base instance in programs", f11.shader_draw_parameters),
                ("block-compressed textures", f.texture_compression_bc),
                ("writes to images of any format", f.shader_storage_image_write_without_format),
                ("reads of written images of any format", f.shader_storage_image_read_without_format),
                ("64-bit integers in shaders", f.shader_int64),
                ("clip distances", f.shader_clip_distance),
            ]
            .iter()
            .filter(|x| x.1 == vk::FALSE)
            .map(|x| x.0)
            .collect();
            if !missing.is_empty() {
                return Err(format!("{name} lacks: {}", missing.join(", ")));
            }
            let mem_props = instance.get_physical_device_memory_properties(pdev);
            let direct = mem_props.memory_types_as_slice().iter().filter(|t| t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE)).map(|t| mem_props.memory_heaps[t.heap_index as usize].size).max().unwrap_or(0);
            let robust = f_robust.robust_buffer_access2 != 0 && f_robust.null_descriptor != 0 && !without("robust");
            let mut caps = Caps {
                driver: format!("{} {}", p_driver.driver_name_as_c_str().unwrap_or(c"?").to_string_lossy(), p_driver.driver_info_as_c_str().unwrap_or(c"?").to_string_lossy()),
                name,
                vendor,
                device,
                uuid: p_id.device_uuid,
                luid: (p_id.device_luid_valid != 0).then_some(p_id.device_luid),
                dual_source: f.dual_src_blend != 0 && !without("dual_source"),
                wide_fill: f.fill_mode_non_solid != 0,
                anisotropy: if f.sampler_anisotropy != 0 { limits.max_sampler_anisotropy } else { 1.0 },
                storage_read_any: f.shader_storage_image_read_without_format != 0,
                flush_denormals: p_float.shader_denorm_flush_to_zero_float32 != 0,
                custom_border: f_border.custom_border_color_without_format != 0 && f_border.custom_border_colors != 0 && !without("border"),
                robust,
                uniform_align: limits.min_uniform_buffer_offset_alignment.max(16),
                storage_align: limits.min_storage_buffer_offset_alignment.max(16),
                direct_memory: if without("direct") { 0 } else { direct },
                video_memory: mem_props.memory_heaps_as_slice().iter().filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).map(|h| h.size).max().unwrap_or(0),
                discrete: instance.get_physical_device_properties(pdev).device_type == vk::PhysicalDeviceType::DISCRETE_GPU,
                timestamps_ns: limits.timestamp_period as f64,
                exact_samples: f.occlusion_query_precise != 0,
                parts: parts && f_parts.graphics_pipeline_library != 0 && p_parts.graphics_pipeline_library_fast_linking != 0 && p_parts.graphics_pipeline_library_independent_interpolation_decoration != 0,
                dynamic_clamp: dynamic && f_dynamic.extended_dynamic_state3_depth_clamp_enable != 0 && f.depth_clamp != 0,
                barycentric: f_corners.fragment_shader_barycentric != 0,
                quads: p_lanes.supported_operations.contains(vk::SubgroupFeatureFlags::QUAD) && p_lanes.supported_stages.contains(vk::ShaderStageFlags::FRAGMENT) && !without("quads"),
                geometry: f.geometry_shader != 0 && !without("geometry"),
                lanes: if f13.subgroup_size_control != 0 && p_sizes.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE) { (p_sizes.min_subgroup_size, p_sizes.max_subgroup_size) } else { (p_lanes.subgroup_size, p_lanes.subgroup_size) },
                usual_lanes: p_lanes.subgroup_size,
                reconverge: f_meet.on != 0,
                nan_widths: p_float.shader_signed_zero_inf_nan_preserve_float16 | p_float.shader_signed_zero_inf_nan_preserve_float32 << 1 | p_float.shader_signed_zero_inf_nan_preserve_float64 << 2,
                lanes_seen: vendor == 0x10DE && (0x1E00..0x2B80).contains(&device) && !without("lanes"),
                // (`GPU_WITH=<name>[+<name>...]`: tried on another card.)
                passes_clear: vendor == 0x1002 || with("passes_clear"),
                // (By their numbers: 0x755x the RX 9070s, 0x759x the RX 9060s.)
                ends_draws: (vendor == 0x1002 && (0x7550..0x75A0).contains(&device) && !without("ends_draws") || with("ends_draws")) && dhas(ash::amd::buffer_marker::NAME),
                across: vendor == 0x10de && !without("across"),
                signed: vendor == 0x8086 || with("signed"),
                quad_slopes: vendor != 0x10de || with("quad_slopes"),
                window_by_card: vendor == 0x8086 || with("window_by_card"),
                // (Its newer drivers, for the RX 7000 and later, say LLPC there.)
                one_step: vendor == 0x1002 && p_driver.driver_info_as_c_str().is_ok_and(|i| i.to_string_lossy().contains("proprietary shader compiler")) || with("one_step"),
                group_memory: limits.max_compute_shared_memory_size,
                import: if host { p_host.min_imported_host_pointer_alignment } else { 0 },
                one_layout: f_layout.on != 0,
                beside: false,
                loose_targets: f_loose.on != 0,
                ids,
                present_wait: waits,
                reflex,
                anti_lag: lag && f_lag.anti_lag != 0 || pretend_lag,
                clocks: clock_name.is_some(),
            };
            let mut want = vk::PhysicalDeviceFeatures {
                geometry_shader: caps.geometry as u32,
                sparse_binding: sparse as u32,
                sparse_residency_buffer: sparse as u32,
                sparse_residency_image2_d: pages_on as u32,
                sparse_residency_aliased: aliased as u32,
                draw_indirect_first_instance: f.draw_indirect_first_instance,
                robust_buffer_access: f.robust_buffer_access,
                image_cube_array: f.image_cube_array,
                independent_blend: 1,
                dual_src_blend: f.dual_src_blend,
                multi_draw_indirect: f.multi_draw_indirect,
                depth_clamp: f.depth_clamp,
                depth_bias_clamp: f.depth_bias_clamp,
                fill_mode_non_solid: f.fill_mode_non_solid,
                depth_bounds: f.depth_bounds,
                sampler_anisotropy: f.sampler_anisotropy,
                texture_compression_bc: 1,
                occlusion_query_precise: f.occlusion_query_precise,
                vertex_pipeline_stores_and_atomics: f.vertex_pipeline_stores_and_atomics,
                fragment_stores_and_atomics: f.fragment_stores_and_atomics,
                shader_image_gather_extended: f.shader_image_gather_extended,
                shader_storage_image_read_without_format: f.shader_storage_image_read_without_format,
                shader_storage_image_write_without_format: 1,
                shader_clip_distance: 1,
                shader_int64: 1,
                shader_int16: f.shader_int16,
                ..Default::default()
            };
            let mut w13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true).synchronization2(true).maintenance4(f13.maintenance4 != 0).subgroup_size_control(f13.subgroup_size_control != 0).compute_full_subgroups(f13.compute_full_subgroups != 0).shader_demote_to_helper_invocation(f13.shader_demote_to_helper_invocation != 0);
            let mut w12 = vk::PhysicalDeviceVulkan12Features::default()
                .descriptor_indexing(true)
                .descriptor_binding_partially_bound(true)
                .descriptor_binding_update_unused_while_pending(true)
                .buffer_device_address(true)
                .descriptor_binding_sampled_image_update_after_bind(true)
                .descriptor_binding_storage_image_update_after_bind(true)
                .runtime_descriptor_array(true)
                .shader_sampled_image_array_non_uniform_indexing(f12.shader_sampled_image_array_non_uniform_indexing != 0)
                .shader_storage_image_array_non_uniform_indexing(f12.shader_storage_image_array_non_uniform_indexing != 0)
                .timeline_semaphore(true)
                .host_query_reset(true)
                .shader_output_layer(f12.shader_output_layer != 0)
                .draw_indirect_count(f12.draw_indirect_count != 0)
                .sampler_filter_minmax(false);
            let mut w11 = vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(f11.shader_draw_parameters != 0);
            let mut w_robust = vk::PhysicalDeviceRobustness2FeaturesEXT::default().robust_buffer_access2(robust).null_descriptor(robust).robust_image_access2(robust && f_robust.robust_image_access2 != 0);
            let mut w_border = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default().custom_border_colors(caps.custom_border).custom_border_color_without_format(caps.custom_border);
            let mut w_dynamic = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default().extended_dynamic_state3_depth_clamp_enable(true);
            let mut w_parts = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default().graphics_pipeline_library(true);
            let mut names: Vec<*const c_char> = vec![];
            for n in [khr::swapchain::NAME, c"VK_KHR_portability_subset"] {
                if dhas(n) {
                    names.push(n.as_ptr());
                }
            }
            let hdr = dhas(khr::swapchain::NAME) && dhas(ash::ext::hdr_metadata::NAME);
            if hdr {
                names.push(ash::ext::hdr_metadata::NAME.as_ptr());
            }
            let alone = dhas(khr::swapchain::NAME) && has(khr::get_surface_capabilities2::NAME) && dhas(ash::ext::full_screen_exclusive::NAME) && !without("alone");
            if alone {
                names.push(ash::ext::full_screen_exclusive::NAME.as_ptr());
            }
            let mut w_mutable = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default().mutable_descriptor_type(true);
            // (Structures of yes and no: where asked for and offered, taken. `at` and `n`: the first one's offset and how many.)
            let join = |to: *mut u8, from: *const u8, have: *const u8, at: usize, n: usize| {
                for o in (0..n).map(|i| at + 4 * i) {
                    if std::ptr::read_unaligned(from.add(o) as *const u32) != 0 && std::ptr::read_unaligned(have.add(o) as *const u32) != 0 {
                        std::ptr::write_unaligned(to.add(o) as *mut u32, 1);
                    }
                }
            };
            for (ty, p) in extras.map(|e| e.features(instance.handle(), pdev)).unwrap_or_default() {
                let n = |size: usize| (size - 16) / 4;
                match ty {
                    vk::StructureType::PHYSICAL_DEVICE_FEATURES_2 => join(&raw mut want as *mut u8, (p as *const u8).add(16), &raw const f as *const u8, 0, std::mem::size_of::<vk::PhysicalDeviceFeatures>() / 4),
                    vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES => join(&raw mut w12 as *mut u8, p as *const u8, &raw const f12 as *const u8, 16, n(std::mem::size_of::<vk::PhysicalDeviceVulkan12Features>())),
                    vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES => join(&raw mut w13 as *mut u8, p as *const u8, &raw const f13 as *const u8, 16, n(std::mem::size_of::<vk::PhysicalDeviceVulkan13Features>())),
                    _ => {}
                }
            }
            let prio = [1.0f32; 3];
            // (Another family that computes: work there goes on beside the drawing. And one that only copies.)
            let all = instance.get_physical_device_queue_family_properties(pdev);
            let of = |yes: vk::QueueFlags, no: vk::QueueFlags| all.iter().position(|q| q.queue_flags.contains(yes) && !q.queue_flags.intersects(no) && q.timestamp_valid_bits > 0).map(|f| f as u32);
            //
            // (**Not on NVIDIA's cards before the RTX 20 and GTX 16** (Turing, 0x1E00 and up). A GTX 1060, a GTX 1070 Ti and a Tesla V100 stood still with both queues in the middle of harmless work, after seconds or minutes, and the
            // driver gave up without an address (0.3.3, GitHub issues 94, 98 and 103). On the V100 the processor also saw a label of the second queue's before all that was written ahead of it, which ended the game (issue 101,
            // AGC.md 36). They gain little from a second queue. Not tried on one: nobody here has such a card.)
            let old = vendor == 0x10de && device < 0x1E00 && !with("beside");
            let beside = of(vk::QueueFlags::COMPUTE, vk::QueueFlags::GRAPHICS).filter(|_| !without("beside") && !old);
            let copies = beside.and_then(|_| of(vk::QueueFlags::TRANSFER, vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)).filter(|_| !without("copies"));
            caps.beside = beside.is_some();
            let sharing: Vec<u32> = [Some(family), beside, copies].into_iter().flatten().collect();
            // (Handing a frame to the window may wait for the display: in a queue of its own where the first one's family has another.)
            let shows = all.get(family as usize).is_some_and(|q| q.queue_count > 1) && !without("shows");
            // (Pages are put behind images by a queue that does nothing else, where there is one more in any of these families: the others go on meanwhile.)
            let more = |f: u32, n: u32| all.get(f as usize).is_some_and(|q| q.queue_count > n && q.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING));
            let binds = sharing.iter().map(|&f| (f, 1 + (shows && f == family) as u32)).find(|&(f, n)| pages_on && more(f, n));
            let queues: Vec<_> = sharing
                .iter()
                .copied()
                .map(|f| {
                    let n = 1 + (shows && f == family) as usize + binds.is_some_and(|b| b.0 == f) as usize;
                    vk::DeviceQueueCreateInfo::default().queue_family_index(f).queue_priorities(&prio[..n])
                })
                .collect();
            let mut info = vk::DeviceCreateInfo::default().queue_create_infos(if offline { &[] } else { &queues }).enabled_features(&want).push_next(&mut w11).push_next(&mut w12).push_next(&mut w13);
            if robust {
                names.push(ash::ext::robustness2::NAME.as_ptr());
                info = info.push_next(&mut w_robust);
            }
            if caps.parts {
                names.extend([khr::pipeline_library::NAME.as_ptr(), ash::ext::graphics_pipeline_library::NAME.as_ptr()]);
                info = info.push_next(&mut w_parts);
            }
            if caps.dynamic_clamp {
                names.push(ash::ext::extended_dynamic_state3::NAME.as_ptr());
                info = info.push_next(&mut w_dynamic);
            }
            let mut w_slopes = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default().compute_derivative_group_quads(f_slopes.compute_derivative_group_quads != 0).compute_derivative_group_linear(f_slopes.compute_derivative_group_linear != 0);
            if slopes {
                names.push(SLOPES.as_ptr());
                info = info.push_next(&mut w_slopes);
            }
            let mut w_corners = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default().fragment_shader_barycentric(true);
            if caps.barycentric {
                names.push(khr::fragment_shader_barycentric::NAME.as_ptr());
                info = info.push_next(&mut w_corners);
            }
            if host {
                names.push(ash::ext::external_memory_host::NAME.as_ptr());
            }
            let (mut w_meet, mut w_layout, mut w_loose) = (Switch::new(1000434000), Switch::new(1000527000), Switch::new(1000499000));
            let (mut w_binary, mut w_m5) = (Switch::new(binary::FEATURES), Switch::new(1000470000));
            let keep = keep && f_binary.on != 0 && f_m5.on != 0;
            let mut w_cache = Switch::new(binary::INTERNAL_CACHE);
            if keep && p_binary.control != 0 {
                w_cache.on = 1;
                w_cache.next = info.p_next as *mut _;
                info.p_next = &raw const w_cache as *const _;
            }
            for (on, name, w) in [(caps.reconverge, MEET, &mut w_meet), (caps.one_layout, LAYOUT, &mut w_layout), (caps.loose_targets, LOOSE, &mut w_loose), (keep, khr::maintenance5::NAME, &mut w_m5), (keep, binary::NAME, &mut w_binary)] {
                if on {
                    names.push(name.as_ptr());
                    w.on = 1;
                    w.next = info.p_next as *mut _;
                    info.p_next = w as *const Switch as *const _;
                }
            }
            // (`GPU_STATS=1`: the driver says how large each program came out, `Pipeline::stats`; nothing comes from a store then. `code`: what it made of it too, `Pipeline::code`.)
            let tells_code = std::env::var("GPU_STATS").is_ok_and(|v| v == "code");
            let stats = dhas(khr::pipeline_executable_properties::NAME) && (tells_code || std::env::var("GPU_STATS").is_ok_and(|v| v == "1"));
            let mut w_stats = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default().pipeline_executable_info(true);
            if stats {
                names.push(khr::pipeline_executable_properties::NAME.as_ptr());
                info = info.push_next(&mut w_stats);
            }
            if caps.custom_border {
                names.push(ash::ext::custom_border_color::NAME.as_ptr());
                info = info.push_next(&mut w_border);
            }
            let says_budget = dhas(ash::ext::memory_budget::NAME);
            if says_budget {
                names.push(ash::ext::memory_budget::NAME.as_ptr());
            }
            let mut w_ids = vk::PhysicalDevicePresentIdFeaturesKHR::default().present_id(true);
            let mut w_waits = vk::PhysicalDevicePresentWaitFeaturesKHR::default().present_wait(true);
            if caps.ids {
                names.push(khr::present_id::NAME.as_ptr());
                info = info.push_next(&mut w_ids);
            }
            if caps.present_wait {
                names.push(khr::present_wait::NAME.as_ptr());
                info = info.push_next(&mut w_waits);
            }
            if caps.reflex {
                names.push(ash::nv::low_latency2::NAME.as_ptr());
            }
            let mut w_lag = anti_lag::Features::new(true);
            if caps.anti_lag && !pretend_lag {
                names.push(anti_lag::NAME.as_ptr());
                info = info.push_next(&mut w_lag);
            }
            if let Some(n) = clock_name {
                names.push(n.as_ptr());
            }
            // (What matters most where the card's memory is full: `memory::priority`.)
            let ranked = dhas(ash::ext::memory_priority::NAME) && !without("priority");
            let mut w_ranked = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default().memory_priority(true);
            if ranked {
                names.push(ash::ext::memory_priority::NAME.as_ptr());
                info = info.push_next(&mut w_ranked);
            }
            // (Why it was lost, should it be.)
            let faults = dhas(ash::ext::device_fault::NAME);
            let mut w_fault = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
            if faults && diary && matches!(fault::MARKS.load(Relaxed), 1 | 2) && diary::LOST_FILE.lock().is_some() {
                // (Test runs: with the driver's own report, where it has one.)
                let mut has = vk::PhysicalDeviceFaultFeaturesEXT::default();
                instance.get_physical_device_features2(pdev, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut has));
                w_fault = w_fault.device_fault_vendor_binary(has.device_fault_vendor_binary != 0);
            }
            // (`GPU_DIAGNOSTICS=1`: NVIDIA's report with names and more about the program that failed. Programs may be made anew for it.)
            let mut w_diagnostics = vk::DeviceDiagnosticsConfigCreateInfoNV::default().flags(vk::DeviceDiagnosticsConfigFlagsNV::from_raw(std::env::var("GPU_DIAGNOSTICS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)));
            let mut w_diagnose = vk::PhysicalDeviceDiagnosticsConfigFeaturesNV::default().diagnostics_config(true);
            if !w_diagnostics.flags.is_empty() && dhas(ash::nv::device_diagnostics_config::NAME) {
                names.push(ash::nv::device_diagnostics_config::NAME.as_ptr());
                info = info.push_next(&mut w_diagnose).push_next(&mut w_diagnostics);
            }
            if faults {
                names.push(ash::ext::device_fault::NAME.as_ptr());
                info = info.push_next(&mut w_fault);
            }
            // (Which object an address belongs to: `diary`.)
            let mut w_binding = vk::PhysicalDeviceAddressBindingReportFeaturesEXT::default().report_address_binding(true);
            if diary && dhas(ash::ext::device_address_binding_report::NAME) {
                names.push(ash::ext::device_address_binding_report::NAME.as_ptr());
                info = info.push_next(&mut w_binding);
            }
            diary::ON.store(diary && matches!(fault::MARKS.load(Relaxed), 1 | 2), Relaxed);
            let mark = match fault::MARKS.load(Relaxed) {
                0 if caps.ends_draws => Some((1, ash::amd::buffer_marker::NAME)),
                0 => None,
                2 => Some((2, ash::nv::device_diagnostic_checkpoints::NAME)),
                _ => Some((1, ash::amd::buffer_marker::NAME)),
            }
            .filter(|m| dhas(m.1));
            names.extend(mark.map(|m| m.1.as_ptr()));
            let marks = mark.map_or(0, |m| m.0);
            // (What the vendors' libraries ask for beyond that, where the device has it.)
            let more: Vec<CString> = extras.map(|e| e.device(instance.handle(), pdev)).unwrap_or_default();
            for e in &more {
                if dhas(e) && !names.iter().any(|&p| CStr::from_ptr(p) == e.as_c_str()) {
                    names.push(e.as_ptr());
                }
            }
            if names.iter().any(|&p| CStr::from_ptr(p) == ash::ext::mutable_descriptor_type::NAME) {
                info = info.push_next(&mut w_mutable);
            }
            let info = info.enabled_extension_names(&names);
            let mut made = None;
            let mut make = || made = Some(instance.create_device(pdev, &info, None));
            match extras {
                Some(x) => x.making(&names.iter().map(|&p| CStr::from_ptr(p)).collect::<Vec<_>>(), &mut make),
                None => make(),
            }
            let dev = made.ok_or("device: it wasn't asked for")?.map_err(|e| format!("device: {e}"))?;
            let families = [family, beside.unwrap_or(family), copies.unwrap_or(family)];
            let queue = families.map(|f| if offline { vk::Queue::null() } else { dev.get_device_queue(f, 0) });
            let shows = shows.then(|| Mutex::new(dev.get_device_queue(family, 1)));
            let binds = binds.map(|(f, n)| Mutex::new(dev.get_device_queue(f, n)));
            let binaries = if keep && !stats { binary::Binaries::new(&instance, &dev, BINARIES.lock().clone(), &identity) } else { None };
            let guard = crate::guard::Guard::new(BINARIES.lock().clone(), &format!("{} {}", caps.driver, VERSION.lock()).trim().chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' { c } else { '-' }).collect::<String>());
            let cold = std::env::var("GPU_COLD").is_ok_and(|v| v == "1");
            let apart = BINARIES.lock().clone().filter(|_| binaries.is_none() && !stats && !cold).map(|p| binary::Apart::new(&dev, &p, &identity));
            if let Some((n, bytes)) = binaries.as_ref().map(|b| b.held()).or(apart.as_ref().map(|b| b.held())) {
                gpu_log!(0, "compiled pipelines kept by the port: {n} ({} MiB)", bytes >> 20);
            }
            let fault = fault::Fault::new(&instance, &dev, faults, marks, caps.ends_draws);
            let timeline = || {
                let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
                err("timeline", dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None))
            };
            let timelines = [timeline()?, timeline()?, timeline()?];
            let table = resources::Table::new(&dev, p_index.max_descriptor_set_update_after_bind_sampled_images.min(p_index.max_descriptor_set_update_after_bind_storage_images).min(p_index.max_per_stage_descriptor_update_after_bind_storage_images).min(p_index.max_per_stage_descriptor_update_after_bind_sampled_images), p_index.max_update_after_bind_descriptors_in_all_pools, !without("two_tables"))?;
            let queries = query::Queries::new(&dev)?;
            let sets = [table.layout];
            let pc = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::ALL).size(128)];
            let layout = err("pipeline layout", dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&pc), None))?;
            let mut caches = Vec::new();
            let mut read = 0;
            for d in caches_split(cache) {
                caches.push(match dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(d), None) {
                    Ok(c) => {
                        read += d.len();
                        c
                    }
                    Err(e) => {
                        gpu_log!(1, "pipeline cache: {} MiB refused ({e}), starting empty", d.len() >> 20);
                        err("pipeline cache", dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None))?
                    }
                });
            }
            gpu_log!(0, "pipeline caches: {} MiB read in {CACHES}", read >> 20);
            CACHE_READ.store(read as u64, Relaxed);
            gpu_log!(0, "{} ({}), {} MiB, {} MiB written directly", caps.name, caps.driver, caps.video_memory >> 20, caps.direct_memory >> 20);
            let yes = |b: bool| if b { "yes" } else { "no" };
            gpu_log!(0, "numbered presents {}, waiting until shown {}, Reflex {}, Anti-Lag 2 {}, the device's clock {}", yes(caps.ids), yes(caps.present_wait), yes(caps.reflex), yes(caps.anti_lag), yes(caps.clocks));
            let lag = if pretend_lag { Some(anti_lag::stand_in as anti_lag::Update) } else { instance.get_device_proc_addr(dev.handle(), c"vkAntiLagUpdateAMD".as_ptr()).map(|f| std::mem::transmute::<unsafe extern "system" fn(), anti_lag::Update>(f)) };
            let clocks = clock_name.map(|n| if n == khr::calibrated_timestamps::NAME { latency::Clocks::Khr(khr::calibrated_timestamps::Device::new(&instance, &dev)) } else { latency::Clocks::Ext(ash::ext::calibrated_timestamps::Device::new(&instance, &dev)) });
            let g: &'static Gpu = Box::leak(Box::new(Gpu {
                waits: caps.present_wait.then(|| khr::present_wait::Device::new(&instance, &dev)),
                latency: caps.reflex.then(|| ash::nv::low_latency2::Device::new(&instance, &dev)),
                anti_lag: lag.filter(|_| caps.anti_lag),
                clocks,
                calibration: Mutex::new(None),
                swap_calls: Mutex::new(()),
                frame: AtomicU64::new(0),
                swap: khr::swapchain::Device::new(&instance, &dev),
                host_memory: if host { instance.get_device_proc_addr(dev.handle(), c"vkGetMemoryHostPointerPropertiesEXT".as_ptr()).map(|f| HostMemory { device: dev.handle(), get: std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkGetMemoryHostPointerPropertiesEXT>(f) }) } else { None },
                dynamic: ash::ext::extended_dynamic_state3::Device::new(&instance, &dev),
                stats: stats.then(|| khr::pipeline_executable_properties::Device::new(&instance, &dev)),
                tells_code,
                surface: khr::surface::Instance::new(&entry, &instance),
                hdr: hdr.then(|| ash::ext::hdr_metadata::Device::new(&instance, &dev)),
                alone: alone.then(|| ash::ext::full_screen_exclusive::Device::new(&instance, &dev)),
                debug_dev: labels.then(|| ash::ext::debug_utils::Device::new(&instance, &dev)),
                debug,
                memory: memory::Allocator::new(mem_props, true, ranked, caps.direct_memory),
                _entry: entry,
                instance,
                pdev,
                dev,
                queue: Mutex::new(queue),
                shows,
                family,
                families,
                sharing,
                caps,
                table,
                layout,
                caches,
                queries,
                timelines,
                open: Mutex::default(),
                submitted: AtomicU64::new(0),
                finished: AtomicU64::new(0),
                common: Default::default(),
                seen: Default::default(),
                freed: AtomicU64::new(0),
                garbage: rest::Rest::new(),
                free_commands: Mutex::new(Vec::new()),
                recorders: Default::default(),
                small: Mutex::new(None),
                ready_commands: Mutex::new(Vec::new()),
                clean: (Mutex::new(false), Condvar::new()),
                work: [const { AtomicU64::new(0) }; 17],
                fault,
                sparse,
                aliased,
                pages_on,
                paged: AtomicU64::new(0),
                pool: Default::default(),
                graves: Default::default(),
                gone: Default::default(),
                binds,
                binaries,
                apart,
                guard,
                says_budget,
                shorts: AtomicU64::new(0),
                short_at: Mutex::new(None),
            }));
            // (Every entry of the table of images names nothing until an image is put there: one that was never written is
            // undefined for a program that reads it anyway.)
            g.empty_slots(0, g.table.size);
            if !g.caps.robust {
                gpu_log!(1, "this device can't make entries of the table that name nothing (VK_EXT_robustness2's null descriptors): a program that reads an entry no image is in may fail");
            }
            std::thread::Builder::new().name("cleaner".into()).spawn(move || g.cleaner()).map_err(|e| e.to_string())?;
            // (`GPU_IDLE_MS=<n>`: recorders nobody asked for so long go, 3000 by itself.)
            if let Some(n) = std::env::var("GPU_IDLE_MS").ok().and_then(|v| v.trim().parse().ok()) {
                IDLE_MS.store(n, Relaxed);
            }
            // (`GPU_NAMES=1`: what is destroyed while the table still names it is said. `GPU_ALONE=1`: memory goes back the moment it is let go of. Both before the first image is made.)
            let set = |v: &str| std::env::var(v).is_ok_and(|x| x.trim() == "1");
            resources::names::ON.store(set("GPU_NAMES"), Relaxed);
            resources::names::STALE.store(set("GPU_STALE"), Relaxed);
            memory::ALONE.store(set("GPU_ALONE"), Relaxed);
            // (`GPU_GRAVES=<MiB>`: what is let go of is looked at before anything else gets it.)
            if let Some(n) = std::env::var("GPU_GRAVES").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&n| n > 0) {
                graves::MOST.store(n << 20, Relaxed);
                std::thread::Builder::new().name("graves".into()).spawn(move || g.keep_graves()).map_err(|e| e.to_string())?;
            }
            g.room();
            Ok(Some(g))
        }
    }

    /// NVIDIA's driver sets memory aside on the card for what programs keep out of the registers: for every lane the card can run as much as the greediest program made so far keeps, and it takes a new,
    /// larger room, with work running, as soon as a greedier one is made. Programs that keep much there have cost players of other games their device (NVIDIA's bug 6822663). So a small program that keeps as
    /// much as the greediest of the game's (768 bytes a lane, 154 MiB on an RTX 4090) is made here, before there is any work, and stays: the room is taken once. (`GPU_ROOM=0`: not.)
    fn room(&'static self) {
        if self.caps.vendor != 0x10de || std::env::var("GPU_ROOM").is_ok_and(|v| v.trim() == "0") {
            return;
        }
        let words: Vec<u32> = include_bytes!("../../shaders/room.comp.spv").chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        match self.module(&words).and_then(|m| self.compute(&m, 0)) {
            Ok(p) => std::mem::forget(p),
            Err(e) => gpu_log!(1, "no room was made ahead for what programs keep out of the registers: {e}"),
        }
    }

    /// Graphics pipelines and parts made under 5 ms (found in a cache) and over (compiled), and their microseconds.
    pub fn pipelines_made(&self) -> [u64; 4] {
        pipeline::MADE.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
    }
    /// By kind: whole, vertex input, before the rasterizer, pixel program, targets and blending; found and compiled each.
    pub fn pipelines_by_kind(&self) -> [u64; 10] {
        pipeline::KINDS.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Pipelines made from binaries the port kept, compiled and kept, compiled and not kept (`binary`); None without them.
    pub fn binaries(&self) -> Option<[u64; 3]> {
        self.binaries.as_ref().map(|b| &b.counts).or(self.apart.as_ref().map(|b| &b.counts)).map(|c| c.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)))
    }

    /// The device as the vendors' libraries want it; for nothing else.
    pub fn raw(&self) -> Raw<'_> {
        Raw { instance: &self.instance, physical: self.pdev, device: &self.dev }
    }

    /// The pipeline cache, to keep for the next run.
    pub fn cache_data(&self) -> Vec<u8> {
        let mut out = CACHES_MAGIC.to_vec();
        for &c in &self.caches {
            // SAFETY: the device's own cache.
            let d = unsafe { self.dev.get_pipeline_cache_data(c) }.unwrap_or_default();
            out.extend_from_slice(&(d.len() as u64).to_le_bytes());
            out.extend_from_slice(&d);
        }
        out
    }

    /// The number the next submission gets.
    pub fn next_submission(&self) -> u64 {
        self.submitted.load(Acquire) + 1
    }

    /// The last submission a queue is through with, by its own count. None: the device is lost. (**A lost device says that everything is done**, the highest number there is, on NVIDIA's driver: whoever
    /// waited went on as if nothing had happened, and until 2026-12-26 nobody said where the card had been.)
    pub(crate) fn through(&self, queue: usize) -> Option<u64> {
        // SAFETY: the device's own semaphore.
        let n = unsafe { self.dev.get_semaphore_counter_value(self.timelines[queue]) }.unwrap_or(0);
        if n == u64::MAX {
            self.gone.store(true, Release);
        }
        (n != u64::MAX).then_some(n)
    }

    /// The last submission that is finished with all before it, whichever queue they went to.
    pub fn finished(&self) -> u64 {
        // (Every submission up to this one is among the open ones, or finished.)
        let mut v = self.submitted.load(Acquire);
        let mut open = self.open.lock();
        for (k, l) in open.iter_mut().enumerate() {
            if l.is_empty() {
                continue;
            }
            let done = self.through(k).unwrap_or(0);
            while l.front().is_some_and(|&n| n <= done) {
                l.pop_front();
            }
            if let Some(&n) = l.front() {
                v = v.min(n - 1);
            }
        }
        drop(open);
        self.finished.fetch_max(v, AcqRel).max(v)
    }

    /// Waits until the device has finished submission `n` and all before it. False: it stopped answering.
    pub fn wait(&self, n: u64) -> bool {
        self.wait_for(n, None)
    }

    /// Waits until the device has finished submission `n`, which went to `queue`, and all before it there.
    pub fn wait_on(&self, queue: Queue, n: u64) -> bool {
        self.wait_for(n, Some(self.there(queue)))
    }

    /// Whether the device is through with submission `n`, which went to `queue`, and all before it there within so many milliseconds. True also where it is lost (`wait_on` says so).
    pub fn done_within(&self, queue: Queue, n: u64, ms: u64) -> bool {
        crate::entered("a wait for some time");
        // SAFETY: the device's own semaphore.
        let r = unsafe { self.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[self.timelines[self.there(queue) as usize]]).values(&[n]), ms * 1_000_000) };
        r != Err(vk::Result::TIMEOUT)
    }

    /// Whether the device is through with submission `n`, which went to `queue`, by that queue's own count as it stands now. (False where it is lost.)
    pub fn is_through(&self, queue: Queue, n: u64) -> bool {
        n <= self.finished.load(Acquire) || self.through(self.there(queue) as usize).is_some_and(|v| v >= n)
    }

    /// The queue asked for, or the first in its place.
    pub(crate) fn there(&self, queue: Queue) -> Queue {
        if self.families[queue as usize] == self.family { Queue::Main } else { queue }
    }

    fn wait_for(&self, n: u64, one: Option<Queue>) -> bool {
        crate::entered("a wait");
        if self.finished.load(Acquire) >= n {
            return true;
        }
        let mut last = self.open.lock().each_ref().map(|l| l.iter().rev().find(|&&x| x <= n).copied());
        if let Some(q) = one {
            last.iter_mut().enumerate().filter(|x| x.0 != q as usize).for_each(|x| *x.1 = None);
        }
        let (s, v): (Vec<_>, Vec<_>) = self.timelines.iter().zip(last).filter_map(|(&s, v)| Some((s, v?))).unzip();
        if s.is_empty() {
            return true;
        }
        // SAFETY: the device's own semaphores.
        let r = unsafe { self.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&s).values(&v), 10_000_000_000) };
        if let Err(e) = r {
            gpu_log!(2, "waiting for submission {n} (finished {}): {e}", self.finished());
            if e == vk::Result::ERROR_DEVICE_LOST {
                self.lost();
            }
            return false;
        }
        if (0..self.timelines.len()).any(|k| self.through(k).is_none()) {
            self.lost();
            return false;
        }
        if one.is_none() {
            self.finished.fetch_max(n, AcqRel);
        }
        true
    }

    /// Submissions from now on belong to the frame presented with this number (Reflex; 0 for none).
    pub fn set_frame(&self, id: u64) {
        self.frame.store(id, Relaxed);
    }

    /// The driver found no memory for what it makes by itself: said, and for a while what can go goes (`tight`).
    pub(crate) fn short(&self, what: &str, e: vk::Result) {
        let n = self.shorts.fetch_add(1, AcqRel) + 1;
        *self.short_at.lock() = Some(std::time::Instant::now());
        if n <= 16 || n.is_power_of_two() {
            gpu_log!(1, "{what}: {e} ({n} times so far)");
        }
    }

    /// `f` again as long as the driver finds no memory for it, for `PATIENT` at the most: what other programs hold comes and goes.
    pub(crate) fn patient<T>(&self, what: &str, mut f: impl FnMut() -> Result<T, vk::Result>) -> Result<T, String> {
        let from = std::time::Instant::now();
        loop {
            match f() {
                Err(e @ (vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY)) if from.elapsed() < PATIENT => {
                    self.short(what, e);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                r => return err(what, r),
            }
        }
    }

    /// How often the driver found no memory for a recording or a submission.
    pub fn shorts(&self) -> u64 {
        self.shorts.load(Acquire)
    }

    pub(crate) fn retire(&self, g: Garbage) {
        self.garbage.put(g, self.submitted.load(Acquire) + REST);
    }

    /// Something that frees what it has on the device by itself as it is dropped (another maker's library): it is once nothing recorded so far names it and the device is through with it.
    pub fn let_go<T: Send + 'static>(&self, x: T) {
        self.retire(Garbage::Other(Box::new(x)));
    }

    /// A point behind everything recorded so far, sent or not (`passed`): for what isn't this layer's and is named in recordings, another maker's.
    pub fn point(&self) -> Point {
        Point { begun: self.garbage.begun(), at: None }
    }

    /// Whether the device is done with all that was recorded before that point.
    pub fn passed(&self, p: &mut Point) -> bool {
        if p.at.is_none() && self.garbage.sent(p.begun) {
            p.at = Some(self.submitted.load(Acquire));
        }
        p.at.is_some_and(|n| self.finished() >= n)
    }

    /// What was done beside the drawing since the last question, for people: submissions by queue, small work sent and how much was in it, pages bound, what the cleaner gave back and how long each of
    /// its parts took.
    pub fn told_work(&self) -> String {
        let n: Vec<u64> = self.work.iter().map(|x| x.swap(0, Relaxed)).collect();
        let ms = |i: usize| n[i] as f64 / 1e3;
        format!(
            "submissions {} {} {}, small work {} times with {} in it, pages bound {} times in {:.0} ms; given back: images {}, views {}, entries {}, buffers {}, pages {}, pipelines {}; the cleaner: entries {:.0} ms, recordings {:.0}, freeing {:.0}, blocks {:.0}",
            n[0], n[1], n[2], n[3], n[4], n[5], ms(6), n[7], n[8], n[9], n[10], n[11], n[12], ms(13), ms(14), ms(15), ms(16)
        )
    }

    /// Has what the device no longer uses freed. Called once a frame.
    pub fn collect(&self) {
        if let Err(e) = self.flush() {
            gpu_log!(1, "small work: {e}");
        }
        *self.clean.0.lock() = true;
        self.clean.1.notify_one();
    }

    /// The cleaner, a thread of its own: both freeing things and making a recording ready to be used again can take longer than
    /// the threads that draw have.
    fn cleaner(&'static self) {
        let (mut asked, mut tight, mut full, mut refused, mut short) = (std::time::Instant::now(), false, false, None::<std::time::Instant>, None::<std::time::Instant>);
        loop {
            {
                let mut g = self.clean.0.lock();
                while !std::mem::take(&mut *g) {
                    self.clean.1.wait(&mut g);
                }
            }
            let timed = |i: usize, f: &mut dyn FnMut()| {
                let t = std::time::Instant::now();
                f();
                self.work[i].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
            };
            if self.gone.load(Acquire) {
                self.lost();
            }
            timed(13, &mut || drop(self.turn()));
            timed(14, &mut || self.make_ready());
            timed(15, &mut || self.free_garbage());
            // (How full the card is is asked at most four times a second.)
            if asked.elapsed() > std::time::Duration::from_millis(250) {
                asked = std::time::Instant::now();
                tight = (self.memory.rests() || self.pool.rests()) && self.tight();
                full = tight && self.full();
            }
            timed(16, &mut || self.memory.tidy(&self.dev, tight, full));
            // (Where the driver has none, asked again a second later.)
            if short.is_none_or(|t| t.elapsed() > std::time::Duration::from_secs(1)) {
                short = (!self.memory.ahead(&self.dev, tight)).then(std::time::Instant::now);
            }
            if let Some(m) = self.pool.rested(full) {
                // SAFETY: no page of it is in use, and nobody finds it any more.
                unsafe { self.dev.free_memory(m, None) };
            }
            // (One empty block for pages in advance. Where the device has no room for it, asked for again a second later.)
            if refused.is_none_or(|t| t.elapsed() > std::time::Duration::from_secs(1)) {
                refused = self.pool.wants().and_then(|ty| self.block_of_pages(ty).err()).map(|_| std::time::Instant::now());
            }
        }
    }

    /// Everything retired before submission `n` - `REST` was given back to the device (`free_garbage` ran with `n` finished): memory
    /// of the process that a buffer imported (`import`) is no longer held by the device once this reaches the submission that
    /// was next when the buffer went (`next_submission` then, plus `REST`).
    pub fn freed_through(&self) -> u64 {
        self.freed.load(Acquire)
    }

    /// Something nothing names or reads any more goes back to the device.
    fn destroy(&'static self, g: Garbage) {
        // SAFETY: no submission names it any more, nor does the table.
        unsafe {
            match g {
                Garbage::Image(i, m) => {
                    if resources::names::on() {
                        resources::names::image_gone(i);
                    }
                    self.dev.destroy_image(i, None);
                    let what = if graves::on() { self.graves.named(vk::Handle::as_raw(i)) } else { String::new() };
                    if !self.to_grave(&m, || what) {
                        self.memory.free(&self.dev, m);
                    }
                }
                Garbage::View(v) => {
                    if resources::names::on() {
                        resources::names::view_gone(v);
                    }
                    self.dev.destroy_image_view(v, None)
                }
                Garbage::Slots(first, count) => self.table.free(first, count),
                Garbage::Buffer(b, m, address) => {
                    let what = if graves::on() { self.fault.of(address) } else { String::new() };
                    self.fault.freed(address);
                    self.dev.destroy_buffer(b, None);
                    if address == graves::HERE || !self.to_grave(&m, || what) {
                        self.memory.free(&self.dev, m);
                    }
                }
                Garbage::Pages(l) if graves::on() => self.pages_to_graves(l),
                Garbage::Pages(l) => self.pool.give(&l),
                Garbage::Pipeline(p, parts) => {
                    self.dev.destroy_pipeline(p, None);
                    drop(parts);
                }
                Garbage::Other(x) => drop(x),
            }
        }
    }

    fn free_garbage(&'static self) {
        let done = self.finished();
        let rest::Due { over: due, through, lost } = self.garbage.due(&self.submitted, done, std::time::Instant::now());
        if let Some(n) = lost {
            gpu_log!(1, "recording {n} wasn't sent for half a minute: what was let go since doesn't wait for it any longer");
        }
        // (Entries of the table and what they named leave it together, step by step: `goes`. Everything else is gone at once. Whoever drops a texture lets go of its entries first, so they are never due after it.)
        let (mut rows, mut gone) = (Vec::new(), Vec::new());
        for g in due {
            let kind = match g { Garbage::Image(..) => 7, Garbage::View(..) => 8, Garbage::Slots(..) => 9, Garbage::Buffer(..) => 10, Garbage::Pages(..) => 11, Garbage::Pipeline(..) => 12, Garbage::Other(..) => 12 };
            self.work[kind].fetch_add(1, Relaxed);
            match g {
                Garbage::Slots(first, count) => rows.push((first, count)),
                Garbage::Image(..) | Garbage::View(..) | Garbage::Pages(..) => gone.push(g),
                g => self.destroy(g),
            }
        }
        if !rows.is_empty() || !gone.is_empty() && self.table.goes() {
            self.goes(rows, gone);
        } else {
            gone.into_iter().for_each(|g| self.destroy(g));
        }
        self.freed.fetch_max(through, AcqRel);
        if resources::names::on() {
            static LAST: AtomicU64 = AtomicU64::new(0);
            let (looked, said) = resources::names::told();
            if looked / 4000 > LAST.swap(looked / 4000, Relaxed) {
                gpu_log!(0, "names: {looked} views and images destroyed so far, {said} of them while the table named them");
            }
        }
    }

    /// Video memory in use by this layer and reserved from the device, in bytes.
    pub fn memory_used(&self) -> (u64, u64) {
        self.memory.used()
    }

    /// A block of images the device only reads whose few images fit into the others: once they are made again elsewhere it goes back to the system. Its number (`Image::block`), and their bytes.
    pub fn closing(&self) -> Option<(u32, u64)> {
        self.memory.closing()
    }
    /// So many blocks of the PC's memory for copying to the card stay ready from now on, whatever else goes, and are made at once: for the time before anything is drawn. A 32nd of
    /// the card, half a GiB at the most, stays of what large images leave, for the next ones (`memory::Allocator::stock`).
    pub fn stock(&self, blocks: usize) {
        self.memory.stock(&self.dev, blocks, (self.memory_whole() / 32).min(512 << 20));
    }
    /// It isn't to go after all.
    pub fn keep_block(&self, block: u32) {
        self.memory.keep(block)
    }
    /// Whether most of the card's memory is taken, by what the system lets this program have; or the driver just found none for itself.
    pub fn tight(&self) -> bool {
        self.taken(70)
    }
    /// Whether nearly all of it is. (A little rests until then: where nothing did, a card of 8 GB asked its driver 1,900 times in two minutes of 1-1 for textures' memory it had just let go of, and the frame
    /// waited with it now and then.)
    pub fn full(&self) -> bool {
        self.taken(88)
    }
    fn taken(&self, hundredths: u64) -> bool {
        self.short_at.lock().is_some_and(|t| t.elapsed() < std::time::Duration::from_secs(20)) || self.memory_share().is_some_and(|(used, may)| used > may / 100 * hundredths)
    }
    /// Bytes of the card's memory that rest, for whoever needs some next: they count as used in `memory_share`.
    pub fn memory_resting(&self) -> u64 {
        self.memory.resting()
    }

    /// What the driver has of the card's memory beside the blocks of this layer, in bytes.
    pub fn memory_beside(&self) -> u64 {
        let ours: u64 = self.memory.census().iter().filter(|x| x.0 != "the PC's").map(|x| x.3).sum::<u64>() + self.pool.told().1;
        self.memory_share().map_or(0, |m| m.0).saturating_sub(ours)
    }

    /// Where the memory goes, for people: the blocks this layer has by what they are, and what the driver has of the card's beside them (pipelines, the swapchain, tables, other libraries).
    pub fn memory_told(&self) -> String {
        let l = self.memory.census();
        let mib = |n: u64| n >> 20;
        let (blocks_of_pages, all_pages, pages) = self.pool.told();
        let blocks: Vec<String> = l.iter().map(|(whose, what, n, all, used)| format!("{whose} for {what} {} MiB in {n} blocks ({} in use)", mib(*all), mib(*used))).collect();
        let blocks = [blocks, if blocks_of_pages > 0 { vec![format!("the card's in pages for images {} MiB in {blocks_of_pages} blocks ({} in use)", mib(all_pages), mib(pages))] } else { vec![] }].concat();
        let card: u64 = l.iter().filter(|x| x.0 != "the PC's").map(|x| x.3).sum::<u64>() + all_pages;
        let rest = self.memory_share().map_or(String::new(), |(used, _)| format!("; {} MiB of the card's beside them, {} recordings", mib(used.saturating_sub(card)), self.recorders()));
        format!("{}{rest}", blocks.join(", "))
    }

    /// The card's own memory: what this program has of it, and how much the system lets it have as things stand (it falls while
    /// other programs need some). None: the device doesn't say. `GPU_BUDGET_MIB=<n>`: no more than that, as on a smaller card.
    pub fn memory_share(&self) -> Option<(u64, u64)> {
        if !self.says_budget {
            return None;
        }
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
        // SAFETY: the structures above.
        unsafe { self.instance.get_physical_device_memory_properties2(self.pdev, &mut p) };
        let m = p.memory_properties;
        let i = m.memory_heaps_as_slice().iter().enumerate().filter(|h| h.1.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).max_by_key(|h| h.1.size)?.0;
        static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let most = *MOST.get_or_init(|| std::env::var("GPU_BUDGET_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(u64::MAX, |n| n << 20));
        Some((b.heap_usage[i], b.heap_budget[i].min(most)))
    }

    /// How large the card's own memory is, whoever uses it at the moment. `GPU_BUDGET_MIB`: as on a card of that size.
    pub fn memory_whole(&self) -> u64 {
        static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let most = *MOST.get_or_init(|| std::env::var("GPU_BUDGET_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(u64::MAX, |n| n << 20));
        self.caps.video_memory.min(most)
    }

    pub fn validating(&self) -> bool {
        self.debug.is_some()
    }
    /// Whether commands can be named (`Commands::label`).
    pub fn labels(&self) -> bool {
        self.debug_dev.is_some()
    }
}
