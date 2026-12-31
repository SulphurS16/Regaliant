//! What is known when the device is lost: the address its programs reached for, and what lies there or lay there.

use super::Gpu;
use crate::gpu_log;
use ash::vk;
use parking_lot::Mutex;
use std::collections::{BTreeMap, VecDeque};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::*};

#[derive(Default)]
pub(crate) struct Fault {
    get: Option<vk::PFN_vkGetDeviceFaultInfoEXT>,
    /// Buffers with addresses: where, how long, of which kind, how many submissions there were when each was made.
    there: Mutex<BTreeMap<u64, (u64, &'static str, u64)>>,
    gone: Mutex<VecDeque<(u64, u64, &'static str, u64)>>,
    said: AtomicBool,
    /// Marks in the recordings (`MARKS`, `Commands::mark`).
    marker: Option<ash::amd::buffer_marker::Device>,
    /// NVIDIA's own (`MARKS` 2).
    checkpoints: Option<ash::nv::device_diagnostic_checkpoints::Device>,
    marks: OnceLock<super::Buffer>,
    /// `Caps::ends_draws`.
    ends: bool,
}

/// Every command leaves two marks the device writes itself, when it comes to it and when it is through with it: to find the one it stands still in or was lost in (`Gpu::came_to`;
/// devices with `VK_AMD_buffer_marker`, NVIDIA's too). Set before the device is made. 0: none. 2: NVIDIA's checkpoints in their place, as until 2026-12-26: all six runs that were lost with a
/// write to address 0 had them, in recordings that are sent more than once, and they told nothing afterwards (to try whether they are the cause). 3: the marks alone, without the diary of a test run.
pub static MARKS: AtomicU32 = AtomicU32::new(0);
/// Which object each address belongs to is written down by the driver's own word, set before `Gpu::new` (with `MARKS` always): it costs next to nothing, and a lost device's address has a name.
pub static WHOSE: AtomicBool = AtomicBool::new(false);

/// How far apart a queue's marks are.
const APART: u64 = 64;

impl Fault {
    /// `known`: the device tells (`VK_EXT_device_fault`).
    pub fn new(instance: &ash::Instance, dev: &ash::Device, known: bool, marks: u32, ends: bool) -> Fault {
        // SAFETY: the extension's own function by its name.
        let get = known.then(|| unsafe { instance.get_device_proc_addr(dev.handle(), c"vkGetDeviceFaultInfoEXT".as_ptr()) }).flatten();
        // SAFETY: the name's own type.
        Fault { get: get.map(|f| unsafe { std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkGetDeviceFaultInfoEXT>(f) }), marker: (marks == 1).then(|| ash::amd::buffer_marker::Device::new(instance, dev)), checkpoints: (marks == 2).then(|| ash::nv::device_diagnostic_checkpoints::Device::new(instance, dev)), ends, ..Default::default() }
    }

    /// A mark of queue `queue`: `over` once all before it is done, else as soon as the queue comes to it.
    #[inline]
    pub fn mark(&self, cmd: vk::CommandBuffer, queue: super::Queue, over: bool, n: u32) {
        if let Some(m) = self.checkpoints.as_ref().filter(|_| !over) {
            // SAFETY: the recording is under way; the mark is only a number.
            unsafe { m.cmd_set_checkpoint(cmd, n as usize as *const std::ffi::c_void) };
        }
        // (Those cards keep what is written as they come to a command to themselves: after a loss there stood one of a hundred frames before, 2026-12-30.)
        if self.ends && !over {
            return;
        }
        if let (Some(f), Some(b)) = (&self.marker, self.marks.get()) {
            let stage = if over { vk::PipelineStageFlags::BOTTOM_OF_PIPE } else { vk::PipelineStageFlags::TOP_OF_PIPE };
            // SAFETY: the recording is under way; the marks' own buffer, which is never given back.
            unsafe { f.cmd_write_buffer_marker(cmd, stage, b.raw, (queue as u64 * 2 + over as u64) * APART, n) };
        }
    }
    pub fn made(&self, address: u64, size: u64, what: &'static str, submitted: u64) {
        if address != 0 {
            self.there.lock().insert(address, (size, what, submitted));
        }
    }
    pub fn freed(&self, address: u64) {
        if address == 0 {
            return;
        }
        if let Some((size, what, n)) = self.there.lock().remove(&address) {
            let mut g = self.gone.lock();
            g.push_back((address, size, what, n));
            if g.len() > 20_000 {
                g.pop_front();
            }
        }
    }
    /// A buffer by its address, in words.
    pub fn of(&self, address: u64) -> String {
        self.there.lock().get(&address).map_or_else(String::new, |(n, w, s)| format!("a buffer ({w}) of {n} bytes at {address:#x} made after submission {s}"))
    }
    fn what(&self, a: u64) -> String {
        let l = self.there.lock();
        let before = l.range(..=a).next_back().map(|(b, (n, w, s))| (*b, *n, *w, *s));
        // (Made after the submission that stopped: a program under way came to it too early.)
        if let Some((b, n, w, s)) = before.filter(|x| a < x.0 + x.1) {
            return format!("byte {} of a buffer of {n} ({w}), made after submission {s}", a - b);
        }
        if let Some(x) = self.gone.lock().iter().rev().find(|x| (x.0..x.0 + x.1).contains(&a)) {
            return format!("byte {} of a buffer of {} that is gone ({}), made after submission {}", a - x.0, x.1, x.2, x.3);
        }
        before.map_or("before all buffers".into(), |(b, n, w, _)| format!("{} bytes behind the end of a buffer of {n} ({w})", a - b - n))
    }
}

impl Gpu {
    /// The device is lost: nothing it was asked for comes any more.
    pub fn is_lost(&self) -> bool {
        self.fault.said.load(Relaxed) || self.gone.load(Relaxed)
    }

    /// The device is lost: says what it knows of it, once.
    pub(crate) fn lost(&self) {
        if self.fault.said.swap(true, Relaxed) {
            return;
        }
        // (At once, before anything else is asked: where each queue was.)
        for (q, came, through, _) in self.came_to() {
            gpu_log!(2, "the device is lost: its {q:?} queue came to mark {came:#x} and was through with {through:#x}, {} submissions had been made", self.submitted.load(Relaxed));
        }
        self.say_lost();
        if let Some(f) = crate::ON_LOST.get() {
            f();
        }
    }
    fn say_lost(&self) {
        let Some(get) = self.fault.get else { return gpu_log!(2, "the device is lost; it doesn't say why") };
        let mut n = vk::DeviceFaultCountsEXT::default();
        // SAFETY: the extension's two-step question, with room for as much as it says.
        unsafe {
            // (Asked again for a second where it has nothing to say: it may not know yet.)
            let from = std::time::Instant::now();
            let mut first = get(self.dev.handle(), &mut n, std::ptr::null_mut());
            while n.address_info_count == 0 && n.vendor_info_count == 0 && from.elapsed() < std::time::Duration::from_secs(1) {
                std::thread::sleep(std::time::Duration::from_millis(100));
                n = vk::DeviceFaultCountsEXT::default();
                first = get(self.dev.handle(), &mut n, std::ptr::null_mut());
            }
            let mut at = vec![vk::DeviceFaultAddressInfoEXT::default(); n.address_info_count as usize];
            let mut own = vec![vk::DeviceFaultVendorInfoEXT::default(); n.vendor_info_count as usize];
            // (The driver's own report is only taken in test runs: lost.nv-gpudmp beside `LOST_FILE`, which NVIDIA's `nv-aftermath-format` reads.)
            let report = super::diary::LOST_FILE.lock().as_ref().filter(|_| matches!(MARKS.load(Relaxed), 1 | 2)).map(|f| f.with_extension("nv-gpudmp"));
            let binary = n.vendor_binary_size;
            if report.is_none() {
                n.vendor_binary_size = 0;
            }
            let mut raw = vec![0u64; n.vendor_binary_size.div_ceil(8) as usize];
            let mut info = vk::DeviceFaultInfoEXT { p_address_infos: at.as_mut_ptr(), p_vendor_infos: own.as_mut_ptr(), p_vendor_binary_data: if raw.is_empty() { std::ptr::null_mut() } else { raw.as_mut_ptr().cast() }, ..Default::default() };
            let second = get(self.dev.handle(), &mut n, &mut info);
            if let Some(f) = report.filter(|_| !raw.is_empty()) {
                let b = std::slice::from_raw_parts(raw.as_ptr().cast::<u8>(), (n.vendor_binary_size as usize).min(raw.len() * 8));
                let _ = std::fs::write(f, b);
            }
            let took = from.elapsed().as_millis();
            gpu_log!(
                2,
                "the device is lost: {} ({} addresses, {} notes and {binary} bytes of the driver's own; it answered {first:?} and {second:?} after {took} ms)",
                std::ffi::CStr::from_ptr(info.description.as_ptr()).to_string_lossy(),
                n.address_info_count,
                n.vendor_info_count
            );
            for a in at.iter().take(n.address_info_count as usize) {
                gpu_log!(2, "  {:?} at {:#x} (to {:#x}): {}{}", a.address_type, a.reported_address, a.address_precision, self.fault.what(a.reported_address), super::diary::whose(a.reported_address).map_or(String::new(), |w| format!("; the driver's {w}")));
            }
            for v in own.iter().take(n.vendor_info_count as usize) {
                gpu_log!(2, "  {} ({:#x}, {:#x})", std::ffi::CStr::from_ptr(v.description.as_ptr()).to_string_lossy(), v.vendor_fault_code, v.vendor_fault_data);
            }
        }
        super::diary::write();
        // (Several programs that ask for more of the card's memory than it has: the losses of 2026-12-25 and 26 came in such minutes.)
        if let Some((used, may)) = self.memory_share() {
            gpu_log!(2, "  this program had {} MiB of the card's memory, {} MiB may it have as things stand", used >> 20, may >> 20);
        }
        // (Where Windows' log names an address, `ESR 0x40702c=<address / 256>` of a launch the card refused, this tells whose it was.)
        if let Some(f) = std::env::var_os("GPU_LOST_FILE") {
            let mut l: Vec<String> = self.fault.there.lock().iter().map(|(a, (n, w, s))| format!("there {a:x} {n:x} {w} {s}")).collect();
            l.extend(self.fault.gone.lock().iter().map(|(a, n, w, s)| format!("gone {a:x} {n:x} {w} {s}")));
            l.push(format!("submitted {} finished {}", self.submitted.load(Relaxed), self.finished.load(Relaxed)));
            let _ = std::fs::write(f, l.join("\n"));
        }
    }

    /// (Tests: the diary as it stands now, into `LOST_FILE`, and our own buffers by their addresses into `buffers`.)
    pub fn write_diary(&self, buffers: &std::path::Path) {
        super::diary::write();
        let l: Vec<String> = self.fault.there.lock().iter().map(|(a, (n, w, s))| format!("there {a:x} {n:x} {w} {s}")).collect();
        let _ = std::fs::write(buffers, l.join("\n"));
    }

    /// From now on recordings leave marks (`MARKS`).
    pub fn leave_marks(&'static self) -> Result<(), String> {
        if self.fault.marker.is_some() && self.fault.marks.get().is_none() {
            let b = self.readback_buffer(6 * APART)?;
            // SAFETY: mapped, and as long.
            unsafe { std::ptr::write_bytes(b.ptr(), 0, 6 * APART as usize) };
            let _ = self.fault.marks.set(b);
        }
        Ok(())
    }

    /// For each queue: the mark it came to last, the last it was through with, and the last of its submissions that is done. (It can be asked while the device stands still and after it was lost.)
    pub fn came_to(&self) -> Vec<(super::Queue, u32, u32, u64)> {
        let mut l = Vec::new();
        for (k, q) in [super::Queue::Main, super::Queue::Beside, super::Queue::Copies].into_iter().enumerate() {
            if k > 0 && self.there(q) == super::Queue::Main {
                continue;
            }
            // SAFETY: mapped memory of the marks' buffer, which the device may write; its own semaphore.
            let of = |over: u64| self.fault.marks.get().map_or(0, |b| unsafe { std::ptr::read_volatile(b.ptr().add(((k as u64 * 2 + over) * APART) as usize) as *const u32) });
            let done = self.through(k).unwrap_or(0);
            l.push((q, of(0), of(1), done));
        }
        l
    }
}
