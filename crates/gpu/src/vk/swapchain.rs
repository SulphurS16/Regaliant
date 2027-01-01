//! Showing frames in a window.
//!
//! The window's images are taken ahead, with a fence that is looked at and never waited for (`Swapchain::take`): no queue of the
//! device ever waits for the window system (the released renderer met a driver that gave an image back only once another frame was
//! handed over, while the queue that would have made it waited for that image). Handing a frame over (`Swapchain::present`) may
//! keep its caller until the display has room: where the device has a queue to spare that happens there, and nobody else waits.
//!
//! **Intel's driver signals no such fence** (`Caps::window_by_card`; an Arc B390, 101.9175, GitHub issue 104: 2 images of 660 asked for; and another port of the owner's on another Arc, whose way this is). There, and
//! wherever not one image came for two seconds, the card waits by itself: an image is ours as soon as the window names it, and the work that draws it, sent alone, waits for a semaphore (`gives`).

use super::latency::{Latency, Shared};
use super::resources::{Image, View};
use super::{Gpu, err};
use crate::{Format, IDENTITY, ImageDesc, ImageKind, ViewDesc, ViewKind, gpu_log, usage};
use ash::vk;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Present {
    /// Wait for the display's refresh.
    Wait,
    /// The newest frame at each refresh.
    Newest,
    /// At once.
    Immediate,
}

/// How a window's frames are to be shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Showing {
    pub mode: Present,
    /// For HDR10 pictures, where the window takes them.
    pub hdr: bool,
    /// The monitor (Windows' handle) whose screen the window is to have for itself.
    pub alone: Option<isize>,
    /// Images beyond the usual.
    pub more: u32,
}

/// Why the window took nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// It changed (its size, its display's mode): `Swapchain::resize` first.
    Changed,
    /// It is gone as the driver sees it: `Swapchain::again`.
    Lost,
    Other(String),
}

fn refusal(e: vk::Result) -> Refusal {
    match e {
        vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT => Refusal::Changed,
        vk::Result::ERROR_SURFACE_LOST_KHR => Refusal::Lost,
        e => Refusal::Other(e.to_string()),
    }
}

/// The window, by its handles.
#[derive(Clone, Copy)]
pub struct Surface {
    raw: vk::SurfaceKHR,
    #[cfg(windows)]
    of: (isize, isize),
}
unsafe impl Send for Surface {}

pub struct Swapchain {
    gpu: &'static Gpu,
    surface: Surface,
    raw: vk::SwapchainKHR,
    images: Vec<Image>,
    /// Each to draw to.
    views: Vec<View>,
    /// The window takes HDR pictures: HDR10's curve, or (true) linear light.
    pub hdr: Option<bool>,
    /// The screen is the window's own.
    pub alone: bool,
    /// By image: signalled by the work that draws it, waited for by its present.
    ready: Vec<vk::Semaphore>,
    /// Signalled once the window gave the image `asked` names back.
    given: vk::Fence,
    asked: Option<usize>,
    /// The card waits for its images, not the processor: a semaphore nobody uses now, and the one each image came with last. (It is free again once the window names that image anew: what waited for it is over by then.)
    by_card: bool,
    spare: Option<vk::Semaphore>,
    came: Vec<Option<vk::Semaphore>>,
    /// Since when it has been asked without giving any; an image has come before.
    since: Option<std::time::Instant>,
    ever: bool,
    /// Images asked for and not handed over yet, and how many the window keeps for itself at least.
    out: usize,
    least: usize,
    pub width: u32,
    pub height: u32,
    pub how: Showing,
    /// Counted at every change: images of an earlier one can't be presented.
    pub version: u64,
    /// The window takes HDR10 pictures if asked to.
    pub offers_hdr: bool,
    /// For other threads: waiting until a present is shown, Reflex (`latency`).
    shared: std::sync::Arc<Shared>,
    /// Its images can be copied from (`Access::CopyFrom`).
    pub readable: bool,
}
unsafe impl Send for Swapchain {}

impl Gpu {
    #[cfg(windows)]
    /// A window's surface, by its handles.
    pub fn surface(&self, hinstance: isize, hwnd: isize) -> Result<Surface, String> {
        let i = ash::khr::win32_surface::Instance::new(&self._entry, &self.instance);
        // SAFETY: the caller's window, alive as long as the program.
        let raw = err("surface", unsafe { i.create_win32_surface(&vk::Win32SurfaceCreateInfoKHR::default().hinstance(hinstance).hwnd(hwnd), None) })?;
        // SAFETY: plain query.
        if !unsafe { self.surface.get_physical_device_surface_support(self.pdev, self.family, raw) }.unwrap_or(false) {
            // SAFETY: just made, unused.
            unsafe { self.surface.destroy_surface(raw, None) };
            return Err("the device can't present in this window".into());
        }
        Ok(Surface { raw, of: (hinstance, hwnd) })
    }

    /// Without its images yet: `resize` makes them.
    pub fn swapchain(&'static self, surface: Surface) -> Result<Swapchain, String> {
        // SAFETY: a plain fence.
        let given = err("fence", unsafe { self.dev.create_fence(&Default::default(), None) })?;
        Ok(Swapchain {
            gpu: self,
            surface,
            raw: vk::SwapchainKHR::null(),
            images: vec![],
            views: vec![],
            hdr: None,
            alone: false,
            ready: vec![],
            given,
            asked: None,
            by_card: self.caps.window_by_card,
            spare: None,
            came: vec![],
            since: None,
            ever: false,
            out: 0,
            least: 0,
            width: 0,
            height: 0,
            how: Showing { mode: Present::Wait, hdr: false, alone: None, more: 0 },
            version: 0,
            offers_hdr: false,
            readable: false,
            shared: Shared::new(),
        })
    }
}

/// HDR10's mastering metadata: BT.2020's primaries and D65's white, a display of 1,000 nits (what the picture really reaches is
/// the player's to set).
fn mastering() -> vk::HdrMetadataEXT<'static> {
    let xy = |x: f32, y: f32| vk::XYColorEXT { x, y };
    vk::HdrMetadataEXT::default()
        .display_primary_red(xy(0.708, 0.292))
        .display_primary_green(xy(0.170, 0.797))
        .display_primary_blue(xy(0.131, 0.046))
        .white_point(xy(0.3127, 0.3290))
        .max_luminance(1000.0)
        .min_luminance(0.001)
        .max_content_light_level(1000.0)
        .max_frame_average_light_level(400.0)
}

/// Ways to make the window's images, to compare (bits: 1 and 2 the driver may take the screen for the window, 4 without copies from them, 8 without the maker's low latency).
pub static WINDOW_TRY: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

impl Swapchain {
    /// Everything submitted and handed over so far is through: what the window's images were used for is over.
    fn quiet(&mut self) {
        let g = self.gpu;
        if self.by_card {
            // (One that was named and never drawn: its semaphore is left to itself.)
            if let Some(i) = self.asked.take() {
                self.came[i] = None;
            }
        } else if self.asked.take().is_some() {
            // SAFETY: the swapchain's own fence, asked for with that image. (Never given back: a fence of its own from here on.)
            unsafe {
                if g.dev.wait_for_fences(&[self.given], true, 1_000_000_000).is_err() {
                    if let Ok(f) = g.dev.create_fence(&Default::default(), None) {
                        self.given = f;
                    }
                } else {
                    let _ = g.dev.reset_fences(&[self.given]);
                }
            }
        }
        g.wait(g.next_submission() - 1);
        // (Whichever queue frames went by: which one that is changes with how busy the card is (`SHOWN_BY_FIRST`), and the last ones may be on their way in the other. In the first one the presents are over once an
        // empty submission behind them is: waited for with the queue let go.)
        // SAFETY: the queues are held where they are used, the fence is this function's own.
        unsafe {
            if let Some(q) = &g.shows {
                let _ = g.dev.queue_wait_idle(*q.lock());
            }
            let Ok(f) = g.dev.create_fence(&Default::default(), None) else { return };
            if g.with_queue(|q| g.dev.queue_submit(q, &[], f).is_ok()) {
                let _ = g.dev.wait_for_fences(&[f], true, 5_000_000_000);
            }
            g.dev.destroy_fence(f, None);
        }
    }

    /// The images and what goes with them go, `quiet` by now.
    fn let_go(&mut self) {
        self.views.clear();
        for i in self.images.drain(..) {
            std::mem::forget(i); // (the swapchain's own)
        }
        // SAFETY: nothing uses them any more.
        unsafe { self.ready.drain(..).chain(self.came.drain(..).flatten()).chain(self.spare.take()).for_each(|s| self.gpu.dev.destroy_semaphore(s, None)) };
        self.since = None;
    }

    /// The window as the driver saw it is gone (`Refusal::Lost`): seen anew. `resize` next.
    pub fn again(&mut self) -> Result<(), String> {
        #[cfg(windows)]
        {
            self.quiet();
            self.let_go();
            // SAFETY: nothing uses them any more.
            unsafe {
                if self.raw != vk::SwapchainKHR::null() {
                    let _l = self.gpu.swap_calls.lock();
                    self.shared.raw.store(0, std::sync::atomic::Ordering::Release);
                    self.gpu.swap.destroy_swapchain(std::mem::take(&mut self.raw), None);
                }
                self.gpu.surface.destroy_surface(self.surface.raw, None);
            }
            self.surface = self.gpu.surface(self.surface.of.0, self.surface.of.1)?;
        }
        Ok(())
    }

    /// Made again for the window as it is, shown as `how` says as far as the window can. Ok(false): nothing to show it on now
    /// (minimized), and nothing changed.
    pub fn resize(&mut self, size: (u32, u32), how: Showing) -> Result<bool, String> {
        let g = self.gpu;
        // SAFETY: the old swapchain goes once nothing uses it.
        unsafe {
            let caps = err("surface capabilities", g.surface.get_physical_device_surface_capabilities(g.pdev, self.surface.raw))?;
            let e = if caps.current_extent.width != u32::MAX { caps.current_extent } else { vk::Extent2D { width: size.0, height: size.1 } };
            if e.width == 0 || e.height == 0 {
                return Ok(false);
            }
            let formats = err("surface formats", g.surface.get_physical_device_surface_formats(g.pdev, self.surface.raw))?;
            let wide = [(vk::Format::A2B10G10R10_UNORM_PACK32, vk::ColorSpaceKHR::HDR10_ST2084_EXT, false), (vk::Format::R16G16B16A16_SFLOAT, vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT, true)];
            let wide = wide.iter().find_map(|w| formats.iter().find(|f| f.format == w.0 && f.color_space == w.1).map(|f| (f, w.2)));
            self.offers_hdr = wide.is_some();
            let wide = wide.filter(|_| how.hdr);
            let plain = |f: &&vk::SurfaceFormatKHR| f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR;
            let f = wide.map(|w| w.0).or(formats.iter().filter(plain).find(|f| f.format == vk::Format::B8G8R8A8_UNORM)).or(formats.iter().filter(plain).find(|f| f.format == vk::Format::R8G8B8A8_UNORM)).or(formats.first()).ok_or("the window has no format")?;
            let modes = g.surface.get_physical_device_surface_present_modes(g.pdev, self.surface.raw).unwrap_or_default();
            // (Asked for the newest at each refresh, a window that has no such thing, as with AMD's driver, shows each: a picture that is torn is only for who asked for that.)
            let want: &[vk::PresentModeKHR] = match how.mode {
                Present::Wait => &[],
                Present::Newest => &[vk::PresentModeKHR::MAILBOX],
                Present::Immediate => &[vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX],
            };
            let pm = want.iter().copied().find(|m| modes.contains(m)).unwrap_or(vk::PresentModeKHR::FIFO);
            // (One is shown, one waits, the card draws the third, and the next frame's commands name the fourth by then.)
            let n = ((caps.min_image_count + 2).max(4) + how.more).min(if caps.max_image_count == 0 { u32::MAX } else { caps.max_image_count });
            self.readable = caps.supported_usage_flags.contains(vk::ImageUsageFlags::TRANSFER_SRC);
            let use_ = vk::ImageUsageFlags::COLOR_ATTACHMENT | (caps.supported_usage_flags & if WINDOW_TRY.load(std::sync::atomic::Ordering::Relaxed) & 4 != 0 { vk::ImageUsageFlags::empty() } else { vk::ImageUsageFlags::TRANSFER_SRC });
            // (The screen for itself only where it was asked for: a driver may otherwise change a display's mode for a window that
            // covers it.)
            let tried = WINDOW_TRY.load(std::sync::atomic::Ordering::Relaxed);
            let shared = if tried & 1 != 0 { vk::FullScreenExclusiveEXT::DEFAULT } else if tried & 2 != 0 { vk::FullScreenExclusiveEXT::ALLOWED } else { vk::FullScreenExclusiveEXT::DISALLOWED };
            let mut own_info = vk::SurfaceFullScreenExclusiveInfoEXT::default().full_screen_exclusive(if how.alone.is_some() { vk::FullScreenExclusiveEXT::APPLICATION_CONTROLLED } else { shared });
            let mut own_screen = vk::SurfaceFullScreenExclusiveWin32InfoEXT::default().hmonitor(how.alone.unwrap_or(0) as vk::HMONITOR);
            let mut info = vk::SwapchainCreateInfoKHR::default()
                .surface(self.surface.raw)
                .min_image_count(n)
                .image_format(f.format)
                .image_color_space(f.color_space)
                .image_extent(e)
                .image_array_layers(1)
                .image_usage(use_)
                .pre_transform(caps.current_transform)
                .composite_alpha(if caps.supported_composite_alpha.contains(vk::CompositeAlphaFlagsKHR::OPAQUE) { vk::CompositeAlphaFlagsKHR::OPAQUE } else { vk::CompositeAlphaFlagsKHR::INHERIT })
                .present_mode(pm)
                .clipped(true)
                .old_swapchain(self.raw);
            if g.alone.is_some() {
                info = info.push_next(&mut own_info);
                if how.alone.is_some() {
                    info = info.push_next(&mut own_screen);
                }
            }
            // (Reflex is allowed on every swapchain where the driver has it; whether it is on is set by `Latency::set_sleep`.)
            let mut latency = vk::SwapchainLatencyCreateInfoNV::default().latency_mode_enable(true);
            if g.caps.reflex && tried & 8 == 0 {
                info = info.push_next(&mut latency);
            }
            self.quiet();
            // (Nobody else asks anything of it from here on until there is another.)
            let calls = g.swap_calls.lock();
            self.shared.raw.store(0, std::sync::atomic::Ordering::Release);
            if let (Some(x), true) = (&g.alone, self.alone) {
                let _ = x.release_full_screen_exclusive_mode(self.raw);
                self.alone = false;
            }
            let made = err("swapchain", g.swap.create_swapchain(&info, None));
            // (Retired by the attempt, whether it came to anything or not.)
            self.let_go();
            if self.raw != vk::SwapchainKHR::null() {
                g.swap.destroy_swapchain(std::mem::take(&mut self.raw), None);
            }
            self.version += 1;
            (self.out, self.least) = (0, caps.min_image_count as usize);
            self.how = how;
            (self.width, self.height) = (0, 0);
            self.raw = made?;
            {
                use vk::Handle;
                self.shared.raw.store(self.raw.as_raw(), std::sync::atomic::Ordering::Release);
            }
            drop(calls);
            let d = ImageDesc { kind: ImageKind::D2, format: match f.format { vk::Format::R8G8B8A8_UNORM => Format::RGBA8, vk::Format::A2B10G10R10_UNORM_PACK32 => Format(24), vk::Format::R16G16B16A16_SFLOAT => Format::RGBA16F, _ => Format::BGRA8 }, width: e.width, height: e.height, depth: 1, layers: 1, mips: 1, samples: 1, usage: usage::COLOR, cube: false, recast: false };
            for i in err("swapchain images", g.swap.get_swapchain_images(self.raw))? {
                let i = Image::borrowed(g, i, d, f.format);
                self.views.push(g.view(&i, &ViewDesc { kind: ViewKind::D2, format: d.format, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: IDENTITY, usage: usage::COLOR })?);
                self.images.push(i);
                self.ready.push(err("semaphore", g.dev.create_semaphore(&Default::default(), None))?);
                self.came.push(None);
            }
            self.hdr = wide.map(|w| w.1);
            if let (Some(false), Some(x)) = (self.hdr, &g.hdr) {
                x.set_hdr_metadata(&[self.raw], &[mastering()]);
            }
            if let (Some(x), true) = (&g.alone, how.alone.is_some()) {
                match x.acquire_full_screen_exclusive_mode(self.raw) {
                    Ok(()) => self.alone = true,
                    Err(e) => gpu_log!(1, "the screen is not the window's own ({e}): shown without borders"),
                }
            }
            (self.width, self.height) = (e.width, e.height);
            if g.caps.reflex {
                self.latency().apply();
            }
            gpu_log!(0, "the window's frames: {}x{} {:?} {:?}, {} images, {pm:?}{}", e.width, e.height, f.format, f.color_space, self.images.len(), if self.alone { ", the screen its own" } else { "" });
            Ok(true)
        }
    }

    /// Whether there is anything to draw on (`resize`).
    pub fn there(&self) -> bool {
        !self.images.is_empty()
    }

    /// An image to draw on that the window is done with; None: not yet. The next one is asked for at once, so that it is there when
    /// the next frame wants it.
    pub fn take(&mut self) -> Result<Option<usize>, Refusal> {
        self.ask()?;
        let g = self.gpu;
        if !self.by_card && !self.ever && self.there() && self.since.get_or_insert_with(std::time::Instant::now).elapsed() > std::time::Duration::from_secs(2) {
            gpu_log!(1, "the window gave no image for two seconds: the card waits for them by itself from now on");
            self.by_card = true;
            return Err(Refusal::Changed);
        }
        let Some(i) = self.asked else { return Ok(None) };
        if self.by_card {
            self.asked = None;
            return Ok(Some(i));
        }
        // SAFETY: the swapchain's own fence.
        match unsafe { g.dev.get_fence_status(self.given) } {
            Ok(true) if !super::without("given") => {}
            Ok(_) => return Ok(None),
            Err(e) => return Err(refusal(e)),
        }
        self.ever = true;
        // SAFETY: signalled, waited for by nobody.
        unsafe { g.dev.reset_fences(&[self.given]) }.map_err(refusal)?;
        self.asked = None;
        Ok(Some(i))
    }

    /// Asks for the next image, if none is asked for. (Never for more than the window can give before one is handed over: Vulkan lets the asking itself wait then, whatever time it is
    /// given. Until 2026-12-24 it did: with generated pictures and pictures between together a game stood still for half a second at every frame, run 20261224-163154.)
    fn ask(&mut self) -> Result<(), Refusal> {
        if self.asked.is_some() || !self.there() || self.out + self.least > self.images.len() {
            return Ok(());
        }
        let s = match self.spare.take() {
            _ if !self.by_card => vk::Semaphore::null(),
            Some(s) => s,
            // SAFETY: plain object creation.
            None => unsafe { self.gpu.dev.create_semaphore(&Default::default(), None) }.map_err(refusal)?,
        };
        // SAFETY: the fence is not in use: no image is asked for. Nor is the semaphore. (A driver may name none to somebody who doesn't wait at all.)
        let got = {
            let _l = self.gpu.swap_calls.lock();
            unsafe { if self.by_card { self.gpu.swap.acquire_next_image(self.raw, 500_000, s, vk::Fence::null()) } else { self.gpu.swap.acquire_next_image(self.raw, 0, vk::Semaphore::null(), self.given) } }
        };
        if self.by_card {
            self.spare = match got {
                Ok((i, _)) => self.came[i as usize].replace(s),
                Err(_) => Some(s),
            };
        }
        match got {
            Ok((i, _)) => {
                self.asked = Some(i as usize);
                self.out += 1;
            }
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => {}
            Err(e) => return Err(refusal(e)),
        }
        Ok(())
    }

    /// An image to draw to (`take` gave it; its contents are nothing), and what the work that draws it has to signal.
    pub fn image(&self, i: usize) -> (&Image, &View, vk::Semaphore) {
        (&self.images[i], &self.views[i], self.ready[i])
    }

    /// What the work that draws this image has to wait for first (`Caps::window_by_card`).
    pub fn gives(&self, i: usize) -> Option<vk::Semaphore> {
        self.came.get(i).copied().flatten().filter(|_| self.by_card)
    }

    /// The window's frames for other threads: waiting until a present is shown, Reflex.
    pub fn latency(&self) -> Latency {
        Latency::new(self.gpu, self.shared.clone())
    }

    /// Hands an image over, its work submitted. May wait for the display. `id`: its number, greater than any before (`Caps::ids`); 0 for none.
    pub fn present(&mut self, i: usize, id: u64) -> Result<(), Refusal> {
        let (w, s, k) = ([self.ready[i]], [self.raw], [i as u32]);
        let ids = [id];
        let mut numbered = vk::PresentIdKHR::default().present_ids(&ids);
        let info = vk::PresentInfoKHR::default().wait_semaphores(&w).swapchains(&s).image_indices(&k);
        let info = if self.gpu.caps.ids && id != 0 { info.push_next(&mut numbered) } else { info };
        let r = {
            let _l = self.gpu.swap_calls.lock();
            // SAFETY: the queue is held, and the swapchain by the lock; the image was taken and drawn.
            self.gpu.showing(|q| unsafe { self.gpu.swap.queue_present(q, &info) })
        };
        self.out = self.out.saturating_sub(1);
        // (The next one as soon as the window has it: asked for now, it is there when a frame wants it.)
        let next = if r.is_ok() { self.ask() } else { Ok(()) };
        match r {
            Ok(false) => next,
            Ok(true) => {
                // (Shown, but not as well as it could be. Some say so for good: made again only for another size.)
                // SAFETY: plain query.
                let now = unsafe { self.gpu.surface.get_physical_device_surface_capabilities(self.gpu.pdev, self.surface.raw) };
                if now.is_ok_and(|c| c.current_extent.width != u32::MAX && (c.current_extent.width, c.current_extent.height) != (self.width, self.height)) { Err(Refusal::Changed) } else { next }
            }
            Err(e) => Err(refusal(e)),
        }
    }
}

impl Drop for Swapchain {
    fn drop(&mut self) {
        self.quiet();
        self.let_go();
        let _l = self.gpu.swap_calls.lock();
        self.shared.raw.store(0, std::sync::atomic::Ordering::Release);
        // SAFETY: nothing uses them any more.
        unsafe {
            if self.raw != vk::SwapchainKHR::null() {
                self.gpu.swap.destroy_swapchain(self.raw, None);
            }
            self.gpu.surface.destroy_surface(self.surface.raw, None);
            self.gpu.dev.destroy_fence(self.given, None);
        }
    }
}
