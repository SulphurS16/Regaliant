//! Recording and submitting. One recording has one thread; different ones are made in parallel.

use super::diary::{self, Step};
use super::pipeline::{compare_index, stencil_op};
use super::resources::{Buffer, Image, View, compare};
use super::{Gpu, Pipeline, err};
use crate::{Access, Load, Queue, RasterState, Rect, Region, Topology, Viewport};
use ash::vk;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::time::{Duration, Instant};

pub(crate) struct Recorder {
    pub pool: vk::CommandPool,
    pub raw: vk::CommandBuffer,
    /// Which copy of the table is bound in it.
    pub copy: usize,
    /// The queue its pool is for.
    pub queue: Queue,
    /// It may be submitted more than once.
    pub again: bool,
    /// For a part of a frame; else for something small, an upload or a copy.
    pub large: bool,
    /// When the device was done with it last.
    pub used: Instant,
}

/// Recorders nobody asked for this long go. **The driver keeps what a recording took of the card's memory for the next one with the same recorder, for good**: with small and large ones taken
/// out of one heap each came to hold as much as the largest it ever had, and the hundreds a loading screen asks for at once stayed (2026-12-25: 1.2 to 1.9 GiB after a few places; what a recorder
/// that goes held is used again for others, `examples/lists.rs`).
pub static IDLE_MS: AtomicU64 = AtomicU64::new(3000);
/// Frames are handed to the window through the first queue, as where the card has no other. The card changes to the window's queue and back for each like to another program: with a busy card 2 to 4 % fewer
/// frames (SPEED.md). With time to spare that queue shows them more evenly. So the host goes by how busy the card is (`render::shown_by`).
pub static SHOWN_BY_FIRST: AtomicBool = AtomicBool::new(false);
/// Tests: they go as they went until 2026-12-26, begun already, and the device is lost with them (`examples/stress.rs`).
pub static KEEP_BEGUN: AtomicBool = AtomicBool::new(false);

/// A recording's number among those begun (`rest`), until it is sent or thrown away.
struct Begun(&'static Gpu, u64);

impl Drop for Begun {
    fn drop(&mut self) {
        self.0.garbage.end(self.1);
    }
}

pub struct Commands {
    gpu: &'static Gpu,
    begun: Begun,
    queue: Queue,
    r: Option<Recorder>,
    cmd: vk::CommandBuffer,
    images: Vec<vk::ImageMemoryBarrier2<'static>>,
    /// Stages and accesses of memory barriers asked for since the last `barriers`.
    memory: vk::MemoryBarrier2<'static>,
    set: Set,
}

/// The state a recording has set so far: what is asked for again the same isn't sent again. (Every pipeline leaves all of it
/// to be set while recording, so that it outlasts a change of pipelines.)
#[derive(Default)]
struct Set {
    /// Graphics, compute.
    pipelines: [vk::Pipeline; 2],
    view: Option<(Viewport, Rect)>,
    raster: Option<RasterState>,
    topology: Option<Topology>,
    blend: Option<[u32; 4]>,
    clamp: Option<bool>,
    index: Option<(vk::Buffer, u64, bool)>,
}

/// Whether `now` isn't what is set; it is then.
fn new<T: PartialEq>(set: &mut Option<T>, now: T) -> bool {
    let other = set.as_ref() != Some(&now);
    if other {
        *set = Some(now);
    }
    other
}

// SAFETY: a recording moves between threads only as a whole.
unsafe impl Send for Commands {}

/// A finished recording, to submit: once, or as often as wanted where it was begun for that (`Gpu::commands_again`). Whoever keeps a
/// copy of it keeps its memory.
#[derive(Clone)]
pub struct Submission(Arc<Held>);

struct Held {
    r: Option<Recorder>,
    gpu: &'static Gpu,
    /// The last submission it was part of.
    last: AtomicU64,
    begun: Begun,
    /// The driver found no memory for it: it can't be sent.
    broken: bool,
    /// It was sent once.
    sent: AtomicBool,
    /// What it names lives as long as it does (`Submission::alone`).
    alone: AtomicBool,
}
unsafe impl Send for Held {}
unsafe impl Sync for Held {}

impl Submission {
    pub fn again(&self) -> bool {
        self.0.r.as_ref().is_some_and(|r| r.again)
    }

    /// One that is kept for good, to be sent over and over, and whose maker keeps all it names as long: nothing else that is let go waits for it. (What any other that may come again names stays
    /// until its last copy is gone.)
    pub fn alone(self) -> Submission {
        self.0.alone.store(true, Release);
        self
    }

    /// The driver had no memory for all of it. It is left out wherever it is sent (`Gpu::submit`): whoever made it does without its work, or makes it again.
    pub fn broken(&self) -> bool {
        self.0.broken
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        if let Some(r) = self.r.take() {
            diary::step(r.pool, Step::LetGo, self.last.load(Acquire));
            self.gpu.free_commands.lock().push((self.last.load(Acquire), r));
        }
    }
}

/// A set of targets to draw into.
pub struct Pass<'a> {
    pub colors: [Option<(&'a View, Load)>; 8],
    /// The view, what happens to its depth and to its stencil, whether it is only tested against.
    pub depth: Option<(&'a View, Load, Load, bool)>,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
}

/// Stages, accesses and layout of an access. (Every image stays in the general layout but a window's: the programs find
/// textures by themselves, so nobody here knows which ones a draw reads.)
fn of(a: Access) -> (vk::PipelineStageFlags2, vk::AccessFlags2, vk::ImageLayout) {
    use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
    let shaders = S::PRE_RASTERIZATION_SHADERS | S::FRAGMENT_SHADER | S::COMPUTE_SHADER;
    let tests = S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
    match a {
        Access::Nothing => (S::NONE, A::NONE, L::UNDEFINED),
        Access::Read => (shaders, A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ, L::GENERAL),
        Access::Storage => (shaders, A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE, L::GENERAL),
        Access::Color => (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE, L::GENERAL),
        Access::Depth => (tests, A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE, L::GENERAL),
        Access::DepthRead => (tests | shaders, A::DEPTH_STENCIL_ATTACHMENT_READ | A::SHADER_SAMPLED_READ, L::GENERAL),
        Access::CopyFrom => (S::ALL_TRANSFER, A::TRANSFER_READ, L::GENERAL),
        Access::CopyTo => (S::ALL_TRANSFER, A::TRANSFER_WRITE, L::GENERAL),
        Access::Present => (S::NONE, A::NONE, L::PRESENT_SRC_KHR),
        Access::Input => (S::INDEX_INPUT | S::DRAW_INDIRECT | shaders, A::INDEX_READ | A::UNIFORM_READ | A::INDIRECT_COMMAND_READ | A::SHADER_STORAGE_READ, L::GENERAL),
        Access::Compute => (
            S::COMPUTE_SHADER | S::DRAW_INDIRECT | S::ALL_TRANSFER,
            A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE | A::UNIFORM_READ | A::INDIRECT_COMMAND_READ | A::TRANSFER_READ | A::TRANSFER_WRITE,
            L::GENERAL,
        ),
        Access::Arguments => (S::DRAW_INDIRECT, A::INDIRECT_COMMAND_READ, L::GENERAL),
        Access::Indices => (S::INDEX_INPUT, A::INDEX_READ, L::GENERAL),
        Access::Work => (
            shaders | tests | S::COLOR_ATTACHMENT_OUTPUT | S::INDEX_INPUT | S::ALL_TRANSFER,
            A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE | A::UNIFORM_READ | A::INDEX_READ | A::TRANSFER_READ | A::TRANSFER_WRITE
                | A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
            L::GENERAL,
        ),
        Access::All => (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE, L::GENERAL),
        Access::Host => (S::HOST, A::HOST_READ, L::GENERAL),
    }
}

const WRITES: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw() | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE.as_raw() | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw() | vk::AccessFlags2::TRANSFER_WRITE.as_raw() | vk::AccessFlags2::MEMORY_WRITE.as_raw(),
);

fn layers(i: &Image, r: &Region, aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers { aspect_mask: aspect & i.aspect, mip_level: r.mip, base_array_layer: r.layer, layer_count: r.layers }
}

/// What a queue that only copies knows of stages and accesses, and one that computes too.
const COPIES: (vk::PipelineStageFlags2, vk::AccessFlags2) = (
    vk::PipelineStageFlags2::from_raw(vk::PipelineStageFlags2::HOST.as_raw() | vk::PipelineStageFlags2::ALL_TRANSFER.as_raw() | vk::PipelineStageFlags2::ALL_COMMANDS.as_raw()),
    vk::AccessFlags2::from_raw(vk::AccessFlags2::HOST_READ.as_raw() | vk::AccessFlags2::TRANSFER_READ.as_raw() | vk::AccessFlags2::TRANSFER_WRITE.as_raw() | vk::AccessFlags2::MEMORY_READ.as_raw() | vk::AccessFlags2::MEMORY_WRITE.as_raw()),
);
const BESIDE: (vk::PipelineStageFlags2, vk::AccessFlags2) = (
    vk::PipelineStageFlags2::from_raw(
        vk::PipelineStageFlags2::HOST.as_raw() | vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw() | vk::PipelineStageFlags2::DRAW_INDIRECT.as_raw() | vk::PipelineStageFlags2::ALL_TRANSFER.as_raw() | vk::PipelineStageFlags2::ALL_COMMANDS.as_raw(),
    ),
    vk::AccessFlags2::from_raw(
        vk::AccessFlags2::HOST_READ.as_raw()
            | vk::AccessFlags2::SHADER_SAMPLED_READ.as_raw()
            | vk::AccessFlags2::SHADER_STORAGE_READ.as_raw()
            | vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw()
            | vk::AccessFlags2::UNIFORM_READ.as_raw()
            | vk::AccessFlags2::INDIRECT_COMMAND_READ.as_raw()
            | vk::AccessFlags2::TRANSFER_READ.as_raw()
            | vk::AccessFlags2::TRANSFER_WRITE.as_raw()
            | vk::AccessFlags2::MEMORY_READ.as_raw()
            | vk::AccessFlags2::MEMORY_WRITE.as_raw(),
    ),
);

/// What pipelines a queue takes.
fn points(q: Queue) -> &'static [vk::PipelineBindPoint] {
    match q {
        Queue::Main => &[vk::PipelineBindPoint::GRAPHICS, vk::PipelineBindPoint::COMPUTE],
        Queue::Beside => &[vk::PipelineBindPoint::COMPUTE],
        Queue::Copies => &[],
    }
}

/// `GPU_BREAK=<n>`, a test: every nth of a frame's recordings, and of those that have to go through (`sure`), is as if the driver had had no memory for it. `GPU_BREAK=s<n>`: only of the latter.
fn breaks(sure: bool) -> bool {
    static EVERY: std::sync::LazyLock<Option<(bool, u64)>> = std::sync::LazyLock::new(|| {
        let v = std::env::var("GPU_BREAK").ok()?;
        let n = v.trim().trim_start_matches('s');
        n.parse().ok().filter(|&n| n > 0).map(|k| (n.len() < v.trim().len(), k))
    });
    static COUNT: AtomicU64 = AtomicU64::new(0);
    EVERY.is_some_and(|(only, n)| (sure || !only) && (COUNT.fetch_add(1, Relaxed) + 1).is_multiple_of(n))
}

/// What each submission waits for, while it is asked for (`agc::build::TRACE`): its number, its queue, how many recordings, for each wait the queue and the submission there.
pub static WAITS: parking_lot::Mutex<std::collections::VecDeque<Waits>> = parking_lot::Mutex::new(std::collections::VecDeque::new());
pub static TELL_WAITS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
type Waits = (u64, usize, usize, Vec<(usize, u64)>);

/// What a submission has to do with images of a window's (`Swapchain::image`): what it waits for until they are given back, where the card does that itself, and what says that they are drawn.
#[derive(Clone, Default)]
pub struct Meets {
    pub waits: Vec<vk::Semaphore>,
    pub signals: Vec<vk::Semaphore>,
}

impl Gpu {
    /// A recording for `queue` that `f` makes, again where the driver had no memory for it.
    pub fn surely(&'static self, queue: Queue, f: &dyn Fn(&mut Commands)) -> Result<Submission, String> {
        let from = Instant::now();
        loop {
            // (Small ones of the first queue have recorders of their own: `IDLE_MS`.)
            let mut c = self.recording(queue, false, queue != Queue::Main)?;
            f(&mut c);
            let s = c.finished(true, true);
            if !s.broken() {
                return Ok(s);
            }
            if from.elapsed() > super::PATIENT {
                return Err("the driver has no memory for a recording".into());
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// A new recording for something small.
    pub fn commands(&'static self) -> Result<Commands, String> {
        self.recording(Queue::Main, false, false)
    }

    /// A new recording for `queue` (`Queue::Main` where the device has no such one), as large as a part of a frame.
    pub fn commands_on(&'static self, queue: Queue) -> Result<Commands, String> {
        self.recording(queue, false, true)
    }

    /// The same, to be submitted more than once.
    pub fn commands_again(&'static self, queue: Queue) -> Result<Commands, String> {
        self.recording(queue, true, true)
    }

    fn recording(&'static self, queue: Queue, again: bool, large: bool) -> Result<Commands, String> {
        crate::entered("a recording begun");
        let queue = self.there(queue);
        let ready = {
            let mut g = self.ready_commands.lock();
            // (Each kind is begun ahead as what it was: those for more than once were made anew every time until 2026-12-23, forty a frame, and
            // piled up here.)
            // (The one done with last first: those not needed any more stay behind, and go.)
            g.iter().rposition(|r| r.queue == queue && r.again == again && r.large == large).map(|i| g.remove(i))
        };
        let mut r = match ready {
            Some(r) => r,
            None => {
                let done = self.finished();
                let free = {
                    let mut g = self.free_commands.lock();
                    g.iter().position(|x| x.0 <= done && x.1.queue == queue && x.1.large == large).map(|i| g.swap_remove(i).1)
                };
                self.begin(free, queue, again, large)?
            }
        };
        // (**The table is bound as it is now, not when the recording was begun ahead**: a set changed since would make that void. Until 2026-12-25 it was bound then, and every change, a texture put
        // in another's place, had all that waited begun again. While textures came in after a load that was up to 2,400 of them a few dozen times a second: the cleaner's thread never got through,
        // more were made in their place, and the card, whose memory for commands went back and forth, took up to three times as long for a frame.)
        diary::step(r.pool, Step::Taken, again as u64 | (large as u64) << 1 | (queue as u64) << 2);
        let (table, copy) = self.table.set();
        r.copy = copy;
        for &p in points(queue) {
            // SAFETY: a recording just begun, nothing else in it.
            unsafe { self.dev.cmd_bind_descriptor_sets(r.raw, p, self.layout, 0, &[table], &[]) };
        }
        Ok(Commands { gpu: self, begun: Begun(self, self.garbage.begin()), queue, cmd: r.raw, r: Some(r), images: Vec::new(), memory: Default::default(), set: Set::default() })
    }

    /// How many recordings there are, in work, done or begun ahead.
    pub fn recorders(&self) -> usize {
        self.recorders.load(Relaxed)
    }

    /// Begins the recordings the device is done with again, ahead of who needs them.
    pub(crate) fn make_ready(&self) {
        let done = self.finished();
        let mut free = Vec::new();
        self.free_commands.lock().retain_mut(|x| {
            let over = x.0 <= done;
            if over {
                free.push(Recorder { pool: x.1.pool, raw: x.1.raw, copy: 0, queue: x.1.queue, again: x.1.again, large: x.1.large, used: Instant::now() });
            }
            !over
        });
        let gone: Vec<Recorder> = {
            let mut g = self.ready_commands.lock();
            let most = Duration::from_millis(IDLE_MS.load(Relaxed));
            let idle = |r: &Recorder| r.used.elapsed() > most;
            let old = (0..g.len()).filter(|&i| idle(&g[i])).take(32).collect::<Vec<_>>();
            old.into_iter().rev().map(|i| g.remove(i)).collect()
        };
        for r in gone {
            self.recorders.fetch_sub(1, Relaxed);
            diary::step(r.pool, Step::Gone, done);
            // (**First its memory back, then the pool**: it waits here begun already. NVIDIA's driver, 621.40, gives the memory of a pool that goes with a recording under way to others while it
            // is still in use: some launch of a program elsewhere holds nothing but zeros then, and the device is lost, `SKEDCHECK16_CTA_THREAD_DIMENSION_ZERO` in Windows' log or a write to address
            // 0. Vulkan allows it. That was behind all the losses of 2026-12-25 and 26: `examples/stress.rs` lost the device in six runs of six, after 2 to 64 seconds, and never so.)
            // SAFETY: the device is done with it, and nobody records into it.
            unsafe {
                if !KEEP_BEGUN.load(Relaxed) {
                    let _ = self.dev.reset_command_pool(r.pool, vk::CommandPoolResetFlags::RELEASE_RESOURCES);
                }
                self.dev.destroy_command_pool(r.pool, None);
            }
        }
        let l: Vec<_> = free.into_iter().filter_map(|r| { let (q, again, large) = (r.queue, r.again, r.large); self.begin(Some(r), q, again, large) }.map_err(|e| crate::say(2, &e)).ok()).collect();
        self.ready_commands.lock().extend(l);
    }

    /// A recording begun: one the device is done with, or a new one.
    fn begin(&self, free: Option<Recorder>, queue: Queue, again: bool, large: bool) -> Result<Recorder, String> {
        // SAFETY: a pool is reset and used only once the device has finished its commands.
        unsafe {
            let mut r = match free {
                Some(r) => {
                    diary::step(r.pool, Step::Begun, self.finished.load(Acquire));
                    self.patient("reset commands", || self.dev.reset_command_pool(r.pool, vk::CommandPoolResetFlags::empty()))?;
                    r
                }
                None => {
                    self.recorders.fetch_add(1, Relaxed);
                    let family = self.families[queue as usize];
                    let pool = self.patient("command pool", || self.dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::TRANSIENT), None))?;
                    let raw = self.patient("commands", || self.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)))?[0];
                    diary::step(pool, Step::Made, vk::Handle::as_raw(raw));
                    Recorder { pool, raw, copy: 0, queue, again, large, used: Instant::now() }
                }
            };
            (r.again, r.large) = (again, large);
            // (Its next submission may come before the last is done.)
            let flags = if again { vk::CommandBufferUsageFlags::SIMULTANEOUS_USE } else { vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT };
            self.patient("begin commands", || self.dev.begin_command_buffer(r.raw, &vk::CommandBufferBeginInfo::default().flags(flags)))?;
            Ok(r)
        }
    }

    /// Submits recordings in order as one; waits for what `wait` names first (an image to draw on), signals what `signal`
    /// names after. Returns the submission's number.
    ///
    /// They go to the first queue, and whatever is submitted to the others after this comes after them.
    pub fn submit(&self, l: Vec<Submission>, wait: &[vk::Semaphore], signal: impl IntoIterator<Item = vk::Semaphore>) -> Result<u64, String> {
        let n = self.submitted_to(Queue::Main, l, 0, wait, signal)?;
        self.common[0].fetch_max(n, AcqRel);
        Ok(n)
    }

    /// Submits recordings of `queue` in order as one, once submission `after` and all before it are done, as far as they went to
    /// other queues (of its own a queue begins them in their order: what waits for what there is said by barriers). `signal`: once
    /// they are done (`Swapchain::image`).
    pub fn submit_on(&self, queue: Queue, l: Vec<Submission>, after: u64, meets: &Meets) -> Result<u64, String> {
        self.submitted_to(self.there(queue), l, after, &meets.waits, meets.signals.iter().copied())
    }

    /// The same, for what work in every queue may need: whatever is submitted elsewhere after this comes after it.
    pub fn submit_for_all(&self, queue: Queue, l: Vec<Submission>, after: u64) -> Result<u64, String> {
        let queue = self.there(queue);
        let n = self.submitted_to(queue, l, after, &[], None)?;
        self.common[queue as usize].fetch_max(n, AcqRel);
        Ok(n)
    }

    /// Records something small (an upload, a copy) that everything submitted from now on, to any queue, comes after: `f` adds it to one recording for all of them, which goes ahead of the next
    /// submission. (Each its own until 2026-12-25: thousands of them while a place loaded, each with memory of the card's for its commands, 700 MiB at the most.)
    pub fn soon<T>(&'static self, f: impl FnOnce(&mut Commands) -> T) -> Result<T, String> {
        let mut g = self.small.lock();
        if g.is_none() {
            *g = Some((self.commands()?, 0));
        }
        let (c, n) = g.as_mut().unwrap();
        let r = f(c);
        *n += 1;
        if *n >= 256 {
            self.send_small(&mut g)?;
        }
        Ok(r)
    }

    /// What `soon` recorded so far goes now.
    pub fn flush(&self) -> Result<(), String> {
        self.send_small(&mut self.small.lock())
    }

    /// (With it held until it is sent: whoever submits meanwhile comes after.)
    fn send_small(&self, g: &mut Option<(Commands, u32)>) -> Result<(), String> {
        if let Some((c, many)) = g.take() {
            let s = c.finish();
            if s.broken() {
                crate::gpu_log!(2, "the driver had no memory for {many} uploads and copies of images, which are left out");
            }
            self.work[3].fetch_add(1, Relaxed);
            self.work[4].fetch_add(many as u64, Relaxed);
            let n = self.sent_to(Queue::Main, vec![s], 0, &[], None)?;
            self.common[0].fetch_max(n, AcqRel);
        }
        Ok(())
    }

    fn submitted_to(&self, queue: Queue, l: Vec<Submission>, after: u64, wait: &[vk::Semaphore], signal: impl IntoIterator<Item = vk::Semaphore>) -> Result<u64, String> {
        self.flush()?;
        self.sent_to(queue, l, after, wait, signal)
    }

    fn sent_to(&self, queue: Queue, mut l: Vec<Submission>, after: u64, wait: &[vk::Semaphore], signal: impl IntoIterator<Item = vk::Semaphore>) -> Result<u64, String> {
        crate::entered("work sent");
        // (**One the driver had no memory for must not be sent**: it holds launches of programs without what they need, and the card is lost with them, a write at address 0 and
        // `CTA_THREAD_DIMENSION_ZERO` in Windows' log. 2026-12-25.)
        l.retain(|s| !s.0.broken);
        // (**Nor one again that was begun for once**: the driver may use up what it holds the first time. A picture in between that came back to a view it had left did so until 2026-12-25.)
        for s in l.iter().filter(|s| s.0.sent.swap(true, AcqRel) && !s.again()) {
            static TIMES: AtomicU64 = AtomicU64::new(0);
            let n = TIMES.fetch_add(1, Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                crate::gpu_log!(2, "a recording begun for one submission is sent again (its last was {}, {n} times so far)", s.0.last.load(Acquire));
            }
        }
        let infos: Vec<_> = l.iter().map(|s| vk::CommandBufferSubmitInfo::default().command_buffer(s.0.r.as_ref().unwrap().raw)).collect();
        let mut waits: Vec<_> = wait.iter().map(|&s| vk::SemaphoreSubmitInfo::default().semaphore(s).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)).collect();
        let q = self.queue.lock();
        let n = self.submitted.load(Acquire) + 1;
        let done = self.finished.load(Acquire);
        for (k, l) in self.open.lock().iter().enumerate().filter(|x| x.0 != queue as usize) {
            // (What all work may need, and what it was told to come after.)
            let v = l.iter().rev().find(|&&x| x <= after).copied().unwrap_or(0).max(self.common[k].load(Acquire));
            // (Not what is done by now, asked of the queue itself: NVIDIA's cards show one queue what another wrote without being told. **For all others the wait stays, once for whatever is newly done there**: by
            // Vulkan's rules nothing else shows it to this queue. Until 2026-12-30 it was left out on them too.)
            let lenient = self.caps.across;
            if lenient && v <= done {
                continue;
            }
            // SAFETY: the device's own semaphore.
            let now = unsafe { self.dev.get_semaphore_counter_value(self.timelines[k]) }.unwrap_or(0);
            let seen = &self.seen[queue as usize][k];
            let v = if v > now { v } else if lenient || now == u64::MAX || now <= seen.load(Acquire) { continue } else { now };
            seen.fetch_max(v, AcqRel);
            waits.push(vk::SemaphoreSubmitInfo::default().semaphore(self.timelines[k]).value(v).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS));
        }
        let mut signals = vec![vk::SemaphoreSubmitInfo::default().semaphore(self.timelines[queue as usize]).value(n).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        for s in signal {
            signals.push(vk::SemaphoreSubmitInfo::default().semaphore(s).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS));
        }
        if TELL_WAITS.load(Relaxed) {
            // (Which of the queue's own the wait is for: 0 to 3 by its line, 9 a semaphore of the window's.)
            let l = waits.iter().map(|w| (self.timelines.iter().position(|t| *t == w.semaphore).unwrap_or(9), w.value)).collect();
            let mut g = WAITS.lock();
            g.push_back((n, queue as usize, infos.len(), l));
            if g.len() > 4096 {
                g.pop_front();
            }
        }
        let info = vk::SubmitInfo2::default().command_buffer_infos(&infos).wait_semaphore_infos(&waits).signal_semaphore_infos(&signals);
        // (Which frame's work it is, for Reflex.)
        let frame = self.frame.load(Relaxed);
        let mut belongs = vk::LatencySubmissionPresentIdNV::default().present_id(frame);
        let info = [if self.caps.reflex && frame != 0 { info.push_next(&mut belongs) } else { info }];
        // SAFETY: the queue is held; the recordings are finished, and submitted once but for those begun for more.
        // (Those that are kept for good read entries of their own alone, or none, and stay with the copy of the table they were made with: were they counted, that copy would never be out of use while they are
        // sent with every frame and the card is behind. Then nothing that is let go of would leave the table, and none of its memory come back, with Low Latency off on a slow card.)
        l.iter().filter(|s| !s.0.alone.load(Acquire)).for_each(|s| self.table.used(s.0.r.as_ref().unwrap().copy, n));
        self.work[queue as usize].fetch_add(1, Relaxed);
        l.iter().for_each(|s| diary::step(s.0.r.as_ref().unwrap().pool, Step::Sent, n));
        let mut r = unsafe { self.dev.queue_submit2(q[queue as usize], &info, vk::Fence::null()) };
        // (No memory for it: nothing happened, and it may be asked again.)
        let from = Instant::now();
        while let Err(e @ (vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY)) = r
            && from.elapsed() < super::PATIENT
        {
            self.short("submit", e);
            std::thread::sleep(Duration::from_millis(5));
            // SAFETY: as above.
            r = unsafe { self.dev.queue_submit2(q[queue as usize], &info, vk::Fence::null()) };
        }
        if r == Err(vk::Result::ERROR_DEVICE_LOST) {
            // (With the queues free again: what is said of it asks them how far they had come, `GPU_MARKS`. Held, that stood still for good, 2026-12-25.)
            drop(q);
            self.lost();
            return Err("submit: the device is lost".into());
        }
        err("submit", r)?;
        self.open.lock()[queue as usize].push_back(n);
        self.submitted.store(n, Release);
        drop(q);
        for s in &l {
            // (Not `swap`: one that is sent again meanwhile by another thread must not count as done earlier.)
            // (**What one that may come again names stays until nobody has a copy of it any more** (`Begun`): until 2026-12-26 it counted as over with its first sending. What was let go between that and
            // the next, a picture in between, was used again or gone when the card came to it.)
            if s.0.last.fetch_max(n, AcqRel) == 0 && (!s.again() || s.0.alone.load(Acquire)) {
                self.garbage.end(s.0.begun.1);
            }
        }
        Ok(n)
    }

    /// `f` while nobody else uses `q`: for a library that submits work of its own to the device's queues. None of ours, or none: nobody uses any of them.
    pub fn alone<T>(&self, q: vk::Queue, f: impl FnOnce() -> T) -> T {
        let held = self.queue.lock();
        let shows = self.shows.as_ref();
        if held.contains(&q) && q != vk::Queue::null() {
            return f();
        }
        let _shows = shows.map(|s| s.lock());
        f()
    }

    pub(crate) fn with_queue<T>(&self, f: impl FnOnce(vk::Queue) -> T) -> T {
        let q = self.queue.lock();
        f(q[0])
    }

    /// `f` while the device stands still: all that was submitted is over, and nothing more is until `f` returns. For what no work may see half done: other memory behind a part of an image or a buffer
    /// (`pages`). It is given the queue for that.
    pub(crate) fn still<T>(&self, f: impl FnOnce(vk::Queue) -> T) -> T {
        let t = Instant::now();
        let held = self.queue.lock();
        let (s, v): (Vec<_>, Vec<_>) = self.timelines.iter().zip(self.open.lock().each_ref().map(|l| l.back().copied())).filter_map(|(&s, v)| Some((s, v?))).unzip();
        if !s.is_empty() {
            // SAFETY: the device's own semaphores. (A device that is lost or hangs: `f` finds out.)
            let _ = unsafe { self.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&s).values(&v), 10_000_000_000) };
        }
        let r = match &self.binds {
            Some(q) => f(*q.lock()),
            None => f(held[0]),
        };
        drop(held);
        self.work[5].fetch_add(1, Relaxed);
        self.work[6].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        r
    }

    /// The queue that hands frames to the window now.
    pub(crate) fn showing<T>(&self, f: impl FnOnce(vk::Queue) -> T) -> T {
        match self.shows.as_ref().filter(|_| !SHOWN_BY_FIRST.load(Relaxed)) {
            Some(q) => f(*q.lock()),
            None => f(self.queue.lock()[0]),
        }
    }
}

impl Commands {
    pub fn finish(self) -> Submission {
        let large = self.r.as_ref().is_some_and(|r| r.large);
        self.finished(large, false)
    }

    fn finished(mut self, breakable: bool, sure: bool) -> Submission {
        crate::entered("a recording ended");
        self.barriers();
        // SAFETY: the recording was begun by `commands`.
        let mut r = unsafe { self.gpu.dev.end_command_buffer(self.cmd) };
        if breakable && breaks(sure) {
            r = Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        }
        if let Err(e) = r {
            self.gpu.short("a recording", e);
        }
        if let Some(x) = &self.r {
            diary::step(x.pool, Step::Ended, r.is_err() as u64);
        }
        Submission(Arc::new(Held { r: self.r.take(), gpu: self.gpu, last: AtomicU64::new(0), begun: self.begun, broken: r.is_err(), sent: AtomicBool::new(false), alone: AtomicBool::new(false) }))
    }

    pub fn gpu(&self) -> &'static Gpu {
        self.gpu
    }
    pub(crate) fn raw(&self) -> vk::CommandBuffer {
        self.cmd
    }
    /// Leaves `n` as a mark once the device comes here, or once it is through with all before (`over`; `fault::MARKS`, else nothing).
    #[inline]
    pub fn mark(&mut self, over: bool, n: u32) {
        self.gpu.fault.mark(self.cmd, self.queue, over, n);
    }

    /// A draw that is tested against depth was just recorded, and `n` is its mark: where `Caps::ends_draws` says so the card reports its end.
    ///
    /// The RX 9000s have a fault in their summaries of depth (HiZ and HiS), which can stop the card. Mesa's driver has every draw into such a depth followed by the event of a pipeline's end
    /// (`BOTTOM_OF_PIPE_TS`, `radv_cmd_buffer.c`: "should workaround the hang"; a later change of theirs says it doesn't help in every case), and a mark of this kind is that event. Whether AMD's own driver does
    /// something of the kind isn't known. All four losses players' RX 9070s had were in the pass with the most such draws, 1-1's surfaces. **Not proven to be their cause**: nobody here has such a card. If it isn't,
    /// the mark says which draw the card had got through last, and the log which ones came next.
    #[inline]
    pub fn drawn(&mut self, n: u32) {
        if self.gpu.caps.ends_draws {
            self.gpu.fault.mark(self.cmd, self.queue, true, n);
        }
    }

    /// Runs a compute program of the port's own, with `words` as its constants.
    pub fn compute(&mut self, p: &Pipeline, words: &[u32], x: u32, y: u32, z: u32) {
        self.pipeline(p);
        self.words(0, words);
        self.dispatch(x, y, z);
    }

    /// Lets another maker's library record, outside any pass, after the barriers asked for. Nothing set before holds after it
    /// but the table.
    pub fn lend(&mut self, f: impl FnOnce(vk::CommandBuffer)) {
        self.barriers();
        f(self.cmd);
        // (**What was set is asked for anew**: the library bound its own programs. Until 2026-12-26 the program that had been bound before counted as bound still, and the next launch of it was one of the
        // library's.)
        self.set = Set::default();
        for &p in points(self.queue) {
            // SAFETY: as when the recording was begun.
            unsafe { self.gpu.dev.cmd_bind_descriptor_sets(self.cmd, p, self.gpu.layout, 0, &[self.gpu.table.copy(self.r.as_ref().map_or(0, |r| r.copy))], &[]) };
        }
    }

    // --- Ordering -----------------------------------------------------------------------------------------------------

    /// `of`, as far as this recording's queue knows it.
    fn of(&self, a: Access) -> (vk::PipelineStageFlags2, vk::AccessFlags2, vk::ImageLayout) {
        let (s, x, l) = of(a);
        match self.queue {
            Queue::Main => (s, x, l),
            Queue::Beside => (s & BESIDE.0, x & BESIDE.1, l),
            Queue::Copies => (s & COPIES.0, x & COPIES.1, l),
        }
    }

    /// The queue it is for.
    pub fn queue(&self) -> Queue {
        self.queue
    }

    /// Asks for an image (all of it) to go from one access to another; `barriers` carries it out.
    pub fn image(&mut self, i: &Image, from: Access, to: Access) {
        // (Two changes of one image have an order only in two barriers. Levels of it, all changed at once, don't meet.)
        if self.images.iter().any(|b| b.image == i.raw && b.subresource_range.level_count == vk::REMAINING_MIP_LEVELS) {
            self.barriers();
        }
        let ((s0, a0, l0), (s1, a1, l1)) = (self.of(from), self.of(to));
        self.images.push(
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(s0)
                .src_access_mask(a0 & WRITES)
                .dst_stage_mask(s1)
                .dst_access_mask(a1)
                .old_layout(l0)
                .new_layout(l1)
                .image(i.raw)
                .subresource_range(vk::ImageSubresourceRange { aspect_mask: i.aspect, base_mip_level: 0, level_count: vk::REMAINING_MIP_LEVELS, base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS }),
        );
    }

    /// The same for one mip level of an image.
    pub fn image_mip(&mut self, i: &Image, mip: u32, from: Access, to: Access) {
        if self.images.iter().any(|b| b.image == i.raw && b.subresource_range.base_mip_level == mip) {
            self.barriers();
        }
        self.image(i, from, to);
        let r = &mut self.images.last_mut().unwrap().subresource_range;
        (r.base_mip_level, r.level_count) = (mip, 1);
    }

    /// Asks for the results of one kind of access to buffers to be seen by another.
    pub fn buffers(&mut self, from: Access, to: Access) {
        let ((s0, a0, _), (s1, a1, _)) = (self.of(from), self.of(to));
        self.memory.src_stage_mask |= s0;
        self.memory.src_access_mask |= a0 & WRITES;
        self.memory.dst_stage_mask |= s1;
        self.memory.dst_access_mask |= a1;
    }

    pub fn has_barriers(&self) -> bool {
        !self.images.is_empty() || !self.memory.src_stage_mask.is_empty()
    }

    /// Carries out what was asked for. Not within a pass.
    pub fn barriers(&mut self) {
        if !self.has_barriers() {
            return;
        }
        let m = [self.memory];
        let mut d = vk::DependencyInfo::default().image_memory_barriers(&self.images);
        if !self.memory.src_stage_mask.is_empty() {
            d = d.memory_barriers(&m);
        }
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_pipeline_barrier2(self.cmd, &d) };
        self.images.clear();
        self.memory = Default::default();
    }

    // --- Passes and state ---------------------------------------------------------------------------------------------

    pub fn begin(&mut self, p: &Pass) {
        self.barriers();
        let load = |l: Load| match l {
            Load::Keep => vk::AttachmentLoadOp::LOAD,
            Load::Discard => vk::AttachmentLoadOp::DONT_CARE,
            Load::Clear(_) => vk::AttachmentLoadOp::CLEAR,
        };
        let n = p.colors.iter().rposition(|c| c.is_some()).map_or(0, |i| i + 1);
        let colors: Vec<_> = p.colors[..n]
            .iter()
            .map(|c| match c {
                None => vk::RenderingAttachmentInfo::default(),
                Some((v, l)) => {
                    let a = vk::RenderingAttachmentInfo::default().image_view(v.raw).image_layout(vk::ImageLayout::GENERAL).load_op(load(*l)).store_op(vk::AttachmentStoreOp::STORE);
                    if let Load::Clear(c) = l { a.clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: *c } }) } else { a }
                }
            })
            .collect();
        let mut info = vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: p.width, height: p.height } }).layer_count(p.layers.max(1)).color_attachments(&colors);
        let ds = |v: &View, l: Load, ro: bool| {
            let a = vk::RenderingAttachmentInfo::default()
                .image_view(v.raw)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(load(l))
                .store_op(if ro { vk::AttachmentStoreOp::NONE } else { vk::AttachmentStoreOp::STORE });
            if let Load::Clear(c) = l { a.clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: c[0], stencil: c[1] as u32 } }) } else { a }
        };
        let (d, s);
        if let Some((v, dl, sl, ro)) = p.depth {
            d = ds(v, dl, ro);
            s = ds(v, sl, ro);
            info = info.depth_attachment(&d);
            if v.desc.format.depth().class() == crate::FormatClass::DepthStencil {
                info = info.stencil_attachment(&s);
            }
        }
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_begin_rendering(self.cmd, &info) };
    }

    pub fn end(&mut self) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_end_rendering(self.cmd) };
    }

    /// Clears targets of the pass under way.
    pub fn clear_targets(&mut self, colors: &[(u32, [f32; 4])], depth: Option<f32>, stencil: Option<u8>, area: Rect, layers: u32) {
        let mut l: Vec<_> = colors.iter().map(|&(i, c)| vk::ClearAttachment { aspect_mask: vk::ImageAspectFlags::COLOR, color_attachment: i, clear_value: vk::ClearValue { color: vk::ClearColorValue { float32: c } } }).collect();
        let mut aspect = vk::ImageAspectFlags::empty();
        if depth.is_some() {
            aspect |= vk::ImageAspectFlags::DEPTH;
        }
        if stencil.is_some() {
            aspect |= vk::ImageAspectFlags::STENCIL;
        }
        if !aspect.is_empty() {
            l.push(vk::ClearAttachment { aspect_mask: aspect, color_attachment: 0, clear_value: vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: depth.unwrap_or(0.0), stencil: stencil.unwrap_or(0) as u32 } } });
        }
        let r = [vk::ClearRect { rect: rect(area), base_array_layer: 0, layer_count: layers.max(1) }];
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_clear_attachments(self.cmd, &l, &r) };
    }

    pub fn pipeline(&mut self, p: &Pipeline) {
        if std::mem::replace(&mut self.set.pipelines[p.compute as usize], p.raw) == p.raw {
            return;
        }
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_bind_pipeline(self.cmd, if p.compute { vk::PipelineBindPoint::COMPUTE } else { vk::PipelineBindPoint::GRAPHICS }, p.raw) };
    }

    pub fn topology(&mut self, t: Topology) {
        if !new(&mut self.set.topology, t) {
            return;
        }
        let t = super::pipeline::topology(t);
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_set_primitive_topology(self.cmd, t) };
    }

    /// Viewports and scissors, as many of each. y points up in clip space (Direct3D's way), whatever the interface's own is.
    pub fn viewports(&mut self, v: &[Viewport], s: &[Rect]) {
        match (v, s) {
            ([v], [s]) if !new(&mut self.set.view, (*v, *s)) => return,
            ([_], [_]) => {}
            _ => self.set.view = None,
        }
        let mut vs = [vk::Viewport::default(); 16];
        let mut ss = [vk::Rect2D::default(); 16];
        for (i, (v, r)) in v.iter().zip(s).enumerate().take(16) {
            vs[i] = vk::Viewport { x: v.x, y: v.y + v.height, width: v.width.max(1.0), height: -v.height, min_depth: v.min.clamp(0.0, 1.0), max_depth: v.max.clamp(0.0, 1.0) };
            if v.height == 0.0 {
                vs[i].height = -1.0;
            }
            ss[i] = rect(*r);
        }
        let n = v.len().clamp(1, 16);
        // SAFETY: recording.
        unsafe {
            self.gpu.dev.cmd_set_viewport_with_count(self.cmd, &vs[..n]);
            self.gpu.dev.cmd_set_scissor_with_count(self.cmd, &ss[..n]);
        }
    }

    /// Culling, depth, stencil and bias; what equals `last` isn't recorded again.
    pub fn raster(&mut self, s: &RasterState) {
        let last = self.set.raster.replace(*s);
        let last = last.as_ref();
        if last == Some(s) {
            return;
        }
        let d = &self.gpu.dev;
        let c = self.cmd;
        // SAFETY: recording.
        unsafe {
            let new = |f: fn(&RasterState, &RasterState) -> bool| last.is_none_or(|l| !f(s, l));
            if new(|a, b| (a.cull_front, a.cull_back) == (b.cull_front, b.cull_back)) {
                let mut m = vk::CullModeFlags::NONE;
                if s.cull_front {
                    m |= vk::CullModeFlags::FRONT;
                }
                if s.cull_back {
                    m |= vk::CullModeFlags::BACK;
                }
                d.cmd_set_cull_mode(c, m);
            }
            if new(|a, b| a.front_ccw == b.front_ccw) {
                d.cmd_set_front_face(c, if s.front_ccw { vk::FrontFace::COUNTER_CLOCKWISE } else { vk::FrontFace::CLOCKWISE });
            }
            if new(|a, b| a.bias == b.bias) {
                let on = s.bias[0] != 0.0 || s.bias[2] != 0.0;
                d.cmd_set_depth_bias_enable(c, on);
                if on {
                    d.cmd_set_depth_bias(c, s.bias[0], s.bias[1], s.bias[2]);
                }
            }
            if new(|a, b| (a.depth_test, a.depth_write, a.depth_compare) == (b.depth_test, b.depth_write, b.depth_compare)) {
                d.cmd_set_depth_test_enable(c, s.depth_test);
                d.cmd_set_depth_write_enable(c, s.depth_test && s.depth_write);
                d.cmd_set_depth_compare_op(c, compare(s.depth_compare));
            }
            if new(|a, b| (a.stencil, a.stencil_read, a.stencil_write, a.front, a.back, a.stencil_ref) == (b.stencil, b.stencil_read, b.stencil_write, b.front, b.back, b.stencil_ref)) {
                d.cmd_set_stencil_test_enable(c, s.stencil);
                if s.stencil {
                    for (face, f) in [(vk::StencilFaceFlags::FRONT, s.front), (vk::StencilFaceFlags::BACK, s.back)] {
                        d.cmd_set_stencil_op(c, face, stencil_op(f.ops[0]), stencil_op(f.ops[2]), stencil_op(f.ops[1]), compare_index(f.compare));
                    }
                }
                let both = vk::StencilFaceFlags::FRONT_AND_BACK;
                if !s.stencil && last.is_none() {
                    d.cmd_set_stencil_op(c, both, vk::StencilOp::KEEP, vk::StencilOp::KEEP, vk::StencilOp::KEEP, vk::CompareOp::ALWAYS);
                }
                d.cmd_set_stencil_compare_mask(c, both, s.stencil_read as u32);
                d.cmd_set_stencil_write_mask(c, both, s.stencil_write as u32);
                d.cmd_set_stencil_reference(c, both, s.stencil_ref as u32);
            }
        }
    }

    /// No culling, no depth, no stencil: a plain draw of one's own.
    pub fn plain_state(&mut self) {
        self.raster(&RasterState::PLAIN);
        self.blend_constants([0.0; 4]);
        if self.gpu.caps.dynamic_clamp {
            self.clamp_depth(false);
        }
    }

    /// Depth beyond the viewport's range clamped instead of cut off (`Caps::dynamic_clamp`).
    pub fn clamp_depth(&mut self, on: bool) {
        if !new(&mut self.set.clamp, on) {
            return;
        }
        // SAFETY: recording.
        unsafe { self.gpu.dynamic.cmd_set_depth_clamp_enable(self.cmd, on) };
    }

    pub fn blend_constants(&mut self, c: [f32; 4]) {
        if !new(&mut self.set.blend, c.map(f32::to_bits)) {
            return;
        }
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_set_blend_constants(self.cmd, &c) };
    }

    // --- Resources of draws and dispatches ----------------------------------------------------------------------------

    /// Words of push constants from word `at` on.
    pub fn words(&mut self, at: u32, w: &[u32]) {
        // SAFETY: recording; the words are plain data.
        unsafe { self.gpu.dev.cmd_push_constants(self.cmd, self.gpu.layout, vk::ShaderStageFlags::ALL, at * 4, std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 4)) };
    }

    pub fn index_buffer(&mut self, b: &Buffer, offset: u64, wide: bool) {
        if !new(&mut self.set.index, (b.raw, offset, wide)) {
            return;
        }
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_bind_index_buffer(self.cmd, b.raw, offset, if wide { vk::IndexType::UINT32 } else { vk::IndexType::UINT16 }) };
    }

    // --- Work ---------------------------------------------------------------------------------------------------------

    pub fn draw(&mut self, count: u32, instances: u32, first: u32, first_instance: u32) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_draw(self.cmd, count, instances, first, first_instance) };
    }
    pub fn draw_indexed(&mut self, count: u32, instances: u32, first: u32, base: i32, first_instance: u32) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_draw_indexed(self.cmd, count, instances, first, base, first_instance) };
    }
    /// `count` draws whose arguments lie `stride` bytes apart.
    pub fn draw_indirect(&mut self, b: &Buffer, offset: u64, indexed: bool, count: u32, stride: u32) {
        // SAFETY: recording.
        unsafe { if indexed { self.gpu.dev.cmd_draw_indexed_indirect(self.cmd, b.raw, offset, count, stride) } else { self.gpu.dev.cmd_draw_indirect(self.cmd, b.raw, offset, count, stride) } };
    }
    /// As many draws as the word at `at` in `counts` says, no more than `most`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_counted(&mut self, b: &Buffer, offset: u64, counts: &Buffer, at: u64, indexed: bool, most: u32, stride: u32) {
        // SAFETY: recording.
        unsafe { if indexed { self.gpu.dev.cmd_draw_indexed_indirect_count(self.cmd, b.raw, offset, counts.raw, at, most, stride) } else { self.gpu.dev.cmd_draw_indirect_count(self.cmd, b.raw, offset, counts.raw, at, most, stride) } };
    }
    /// Whether a program is bound for launches (`compute`), or draws. Without one the driver writes a launch full of zeros and the device is lost with it: such work is left out, and it is said.
    #[inline]
    fn bound(&self, compute: bool) -> bool {
        let there = self.set.pipelines[compute as usize] != vk::Pipeline::null();
        if !there {
            static TIMES: AtomicU64 = AtomicU64::new(0);
            let n = TIMES.fetch_add(1, Relaxed) + 1;
            if n.is_power_of_two() {
                crate::gpu_log!(2, "work without a program was left out ({n} times so far): {}", std::backtrace::Backtrace::force_capture());
            }
        }
        there
    }

    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        if !self.bound(true) {
            return;
        }
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_dispatch(self.cmd, x, y, z) };
    }
    pub fn dispatch_indirect(&mut self, b: &Buffer, offset: u64) {
        if !self.bound(true) {
            return;
        }
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_dispatch_indirect(self.cmd, b.raw, offset) };
    }

    // --- Copies (images in CopyFrom and CopyTo) -----------------------------------------------------------------------

    pub fn copy_buffer(&mut self, from: &Buffer, at: u64, to: &Buffer, offset: u64, size: u64) {
        let r = [vk::BufferCopy { src_offset: at, dst_offset: offset, size }];
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_copy_buffer(self.cmd, from.raw, to.raw, &r) };
    }
    /// Several stretches at once: where from, where to, how many bytes.
    pub fn copy_buffer_parts(&mut self, from: &Buffer, to: &Buffer, parts: &[(u64, u64, u64)]) {
        let l: Vec<_> = parts.iter().filter(|p| p.2 > 0).map(|&(a, b, n)| vk::BufferCopy { src_offset: a, dst_offset: b, size: n }).collect();
        // (In calls of a bounded size.)
        for l in l.chunks(4096) {
            // SAFETY: recording; the stretches lie inside both.
            unsafe { self.gpu.dev.cmd_copy_buffer(self.cmd, from.raw, to.raw, l) };
        }
    }

    /// From a buffer whose rows are `row` texels (0: tight) to an image.
    pub fn copy_to_image(&mut self, from: &Buffer, at: u64, row: u32, rows: u32, to: &Image, r: &Region, stencil: bool) {
        let c = [self.buffer_image(at, row, rows, to, r, stencil)];
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_copy_buffer_to_image(self.cmd, from.raw, to.raw, vk::ImageLayout::GENERAL, &c) };
    }
    pub fn copy_from_image(&mut self, from: &Image, r: &Region, to: &Buffer, at: u64, stencil: bool) {
        let c = [self.buffer_image(at, 0, 0, from, r, stencil)];
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_copy_image_to_buffer(self.cmd, from.raw, vk::ImageLayout::GENERAL, to.raw, &c) };
    }
    fn buffer_image(&self, at: u64, row: u32, rows: u32, i: &Image, r: &Region, stencil: bool) -> vk::BufferImageCopy {
        let aspect = if stencil { vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::COLOR | vk::ImageAspectFlags::DEPTH };
        vk::BufferImageCopy {
            buffer_offset: at,
            buffer_row_length: row,
            buffer_image_height: rows,
            image_subresource: layers(i, r, aspect),
            image_offset: vk::Offset3D { x: r.offset[0], y: r.offset[1], z: r.offset[2] },
            image_extent: vk::Extent3D { width: r.size[0], height: r.size[1], depth: r.size[2] },
        }
    }

    pub fn copy_image(&mut self, from: &Image, a: &Region, to: &Image, b: &Region) {
        let all = vk::ImageAspectFlags::COLOR | vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let c = [vk::ImageCopy {
            src_subresource: layers(from, a, all),
            src_offset: vk::Offset3D { x: a.offset[0], y: a.offset[1], z: a.offset[2] },
            dst_subresource: layers(to, b, all),
            dst_offset: vk::Offset3D { x: b.offset[0], y: b.offset[1], z: b.offset[2] },
            extent: vk::Extent3D { width: a.size[0], height: a.size[1], depth: a.size[2] },
        }];
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_copy_image(self.cmd, from.raw, vk::ImageLayout::GENERAL, to.raw, vk::ImageLayout::GENERAL, &c) };
    }

    pub fn resolve(&mut self, from: &Image, a: &Region, to: &Image, b: &Region) {
        let c = [vk::ImageResolve {
            src_subresource: layers(from, a, vk::ImageAspectFlags::COLOR),
            src_offset: vk::Offset3D::default(),
            dst_subresource: layers(to, b, vk::ImageAspectFlags::COLOR),
            dst_offset: vk::Offset3D::default(),
            extent: vk::Extent3D { width: a.size[0], height: a.size[1], depth: 1 },
        }];
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_resolve_image(self.cmd, from.raw, vk::ImageLayout::GENERAL, to.raw, vk::ImageLayout::GENERAL, &c) };
    }

    /// Scales part of an image into part of another.
    pub fn blit(&mut self, from: &Image, a: &Region, to: &Image, b: &Region, linear: bool) {
        let o = |r: &Region| [vk::Offset3D { x: r.offset[0], y: r.offset[1], z: r.offset[2] }, vk::Offset3D { x: r.offset[0] + r.size[0] as i32, y: r.offset[1] + r.size[1] as i32, z: r.offset[2] + r.size[2] as i32 }];
        let c = [vk::ImageBlit { src_subresource: layers(from, a, from.aspect), src_offsets: o(a), dst_subresource: layers(to, b, to.aspect), dst_offsets: o(b) }];
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_blit_image(self.cmd, from.raw, vk::ImageLayout::GENERAL, to.raw, vk::ImageLayout::GENERAL, &c, if linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST }) };
    }

    /// Clears mip `mip` of `layers` layers of a colour image in CopyTo.
    pub fn clear_color(&mut self, i: &Image, mip: u32, layers: u32, c: [f32; 4]) {
        let r = [vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: mip, level_count: 1, base_array_layer: 0, layer_count: layers }];
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_clear_color_image(self.cmd, i.raw, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: c }, &r) };
    }

    pub fn fill_buffer(&mut self, b: &Buffer, offset: u64, size: u64, word: u32) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_fill_buffer(self.cmd, b.raw, offset, size & !3, word) };
    }

    /// Writes a few words into a buffer, in order with the copies around it.
    pub fn write_buffer(&mut self, b: &Buffer, offset: u64, words: &[u32]) {
        // SAFETY: recording; the words are plain data.
        unsafe { self.gpu.dev.cmd_update_buffer(self.cmd, b.raw, offset, std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4)) };
    }

    /// Clears layers of one level of a colour image; `whole`: the numbers are whole ones, by their bits.
    pub fn clear_image(&mut self, i: &Image, mip: u32, layer: u32, layers: u32, c: [f32; 4], whole: bool) {
        let r = [vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: mip, level_count: 1, base_array_layer: layer, layer_count: layers }];
        let v = if whole { vk::ClearColorValue { uint32: c.map(|x| x as u32) } } else { vk::ClearColorValue { float32: c } };
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_clear_color_image(self.cmd, i.raw, vk::ImageLayout::GENERAL, &v, &r) };
    }

    /// The same for depth, stencil or both. Not within a pass.
    ///
    /// **On AMD's cards a pass of its own clears them** (`Caps::passes_clear`): behind the command for it (`vkCmdClearDepthStencilImage`) an RX 9070 XT stops in a pass that draws depth, time and again, and its driver
    /// (26.12.1) tells no address. Another project traced that on such a card on 2026-12-19: 0 of 4 runs stopped with this, all of them with the command, whatever else was changed. We have no such card: two of
    /// them were lost in 1-1 with 0.3.0, with no address either.
    pub fn clear_depth(&mut self, i: &Image, mip: u32, layer: u32, layers: u32, depth: Option<f32>, stencil: Option<u8>) {
        let size = |n: u32| (n >> mip).max(1);
        let look = crate::ViewDesc {
            kind: if layers > 1 { crate::ViewKind::D2Array } else { crate::ViewKind::D2 },
            format: i.desc.format,
            mip,
            mips: 1,
            layer,
            layers: layers.max(1),
            stencil: false,
            swizzle: crate::IDENTITY,
            usage: crate::usage::DEPTH,
        };
        let view = if self.gpu.caps.passes_clear && i.desc.usage & crate::usage::DEPTH != 0 { self.gpu.view(i, &look).ok() } else { None };
        if let Some(v) = view {
            // (Around it whoever records this waits as for a copy, and is waited for as one.)
            self.buffers(Access::CopyTo, Access::Depth);
            let load = |asked: bool| if asked { Load::Clear([depth.unwrap_or(0.0), stencil.unwrap_or(0) as f32, 0.0, 0.0]) } else { Load::Keep };
            self.begin(&Pass { colors: [None; 8], depth: Some((&v, load(depth.is_some()), load(stencil.is_some()), false)), width: size(i.desc.width), height: size(i.desc.height), layers: layers.max(1) });
            self.end();
            self.buffers(Access::Depth, Access::CopyTo);
            self.barriers();
            return;
        }
        let mut aspect = vk::ImageAspectFlags::empty();
        if depth.is_some() {
            aspect |= vk::ImageAspectFlags::DEPTH;
        }
        if stencil.is_some() {
            aspect |= vk::ImageAspectFlags::STENCIL;
        }
        let r = [vk::ImageSubresourceRange { aspect_mask: aspect & i.aspect, base_mip_level: mip, level_count: 1, base_array_layer: layer, layer_count: layers }];
        let v = vk::ClearDepthStencilValue { depth: depth.unwrap_or(0.0), stencil: stencil.unwrap_or(0) as u32 };
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_clear_depth_stencil_image(self.cmd, i.raw, vk::ImageLayout::GENERAL, &v, &r) };
    }

    /// Names what follows until `label_end`, for frame debuggers.
    pub fn label(&mut self, name: &str) {
        if let Some(d) = &self.gpu.debug_dev {
            let n = std::ffi::CString::new(name).unwrap_or_default();
            // SAFETY: recording.
            unsafe { d.cmd_begin_debug_utils_label(self.cmd, &vk::DebugUtilsLabelEXT::default().label_name(&n)) };
        }
    }
    pub fn label_end(&mut self) {
        if let Some(d) = &self.gpu.debug_dev {
            // SAFETY: recording.
            unsafe { d.cmd_end_debug_utils_label(self.cmd) };
        }
    }
}

fn rect(r: Rect) -> vk::Rect2D {
    vk::Rect2D { offset: vk::Offset2D { x: r.x.max(0), y: r.y.max(0) }, extent: vk::Extent2D { width: r.width, height: r.height } }
}
