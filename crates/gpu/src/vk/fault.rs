//! What is known when the device is lost: the address its programs reached for, and what lies there or lay there.

use super::Gpu;
use crate::gpu_log;
use ash::vk;
use parking_lot::Mutex;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering::*};

#[derive(Default)]
pub(crate) struct Fault {
    get: Option<vk::PFN_vkGetDeviceFaultInfoEXT>,
    /// Buffers with addresses: where, how long, of which kind, how many submissions there were when each was made.
    there: Mutex<BTreeMap<u64, (u64, &'static str, u64)>>,
    gone: Mutex<VecDeque<(u64, u64, &'static str, u64)>>,
    said: AtomicBool,
    /// Marks in the recordings (`MARKS`, `Commands::mark`), and those the queues had come to when the device was lost.
    pub marks: Option<ash::nv::device_diagnostic_checkpoints::Device>,
    pub came_to: Mutex<Vec<(super::Queue, String, u64)>>,
}

/// Every command leaves a mark, for finding the one the device was lost in (NVIDIA's devices; `Gpu::came_to`). Set before the device is made.
pub static MARKS: AtomicBool = AtomicBool::new(false);

impl Fault {
    /// `known`: the device tells (`VK_EXT_device_fault`).
    pub fn new(instance: &ash::Instance, dev: &ash::Device, known: bool, marks: bool) -> Fault {
        // SAFETY: the extension's own function by its name.
        let get = known.then(|| unsafe { instance.get_device_proc_addr(dev.handle(), c"vkGetDeviceFaultInfoEXT".as_ptr()) }).flatten();
        // SAFETY: the name's own type.
        Fault { get: get.map(|f| unsafe { std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkGetDeviceFaultInfoEXT>(f) }), marks: marks.then(|| ash::nv::device_diagnostic_checkpoints::Device::new(instance, dev)), ..Default::default() }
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
    /// The device is lost: says what it knows of it, once.
    pub(crate) fn lost(&self) {
        if self.fault.said.swap(true, Relaxed) {
            return;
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
            let _ = get(self.dev.handle(), &mut n, std::ptr::null_mut());
            let mut at = vec![vk::DeviceFaultAddressInfoEXT::default(); n.address_info_count as usize];
            let mut own = vec![vk::DeviceFaultVendorInfoEXT::default(); n.vendor_info_count as usize];
            n.vendor_binary_size = 0;
            let mut info = vk::DeviceFaultInfoEXT { p_address_infos: at.as_mut_ptr(), p_vendor_infos: own.as_mut_ptr(), ..Default::default() };
            let _ = get(self.dev.handle(), &mut n, &mut info);
            gpu_log!(2, "the device is lost: {}", std::ffi::CStr::from_ptr(info.description.as_ptr()).to_string_lossy());
            for a in at.iter().take(n.address_info_count as usize) {
                gpu_log!(2, "  {:?} at {:#x} (to {:#x}): {}", a.address_type, a.reported_address, a.address_precision, self.fault.what(a.reported_address));
            }
            for v in own.iter().take(n.vendor_info_count as usize) {
                gpu_log!(2, "  {} ({:#x}, {:#x})", std::ffi::CStr::from_ptr(v.description.as_ptr()).to_string_lossy(), v.vendor_fault_code, v.vendor_fault_data);
            }
        }
        // (Where Windows' log names an address, `ESR 0x40702c=<address / 256>` of a launch the card refused, this tells whose it was.)
        if let Some(f) = std::env::var_os("GPU_LOST_FILE") {
            let mut l: Vec<String> = self.fault.there.lock().iter().map(|(a, (n, w, s))| format!("there {a:x} {n:x} {w} {s}")).collect();
            l.extend(self.fault.gone.lock().iter().map(|(a, n, w, s)| format!("gone {a:x} {n:x} {w} {s}")));
            l.push(format!("submitted {} finished {}", self.submitted.load(Relaxed), self.finished.load(Relaxed)));
            let _ = std::fs::write(f, l.join("\n"));
        }
        if let Some(m) = &self.fault.marks {
            let queues = *self.queue.lock();
            for (k, q) in [super::Queue::Main, super::Queue::Beside].into_iter().zip(queues) {
                if k != super::Queue::Main && self.there(k) == super::Queue::Main {
                    continue;
                }
                // SAFETY: the queue is held by nobody now (a lost device takes no more work); room for as many as it says.
                let l = unsafe {
                    let mut l = vec![vk::CheckpointDataNV::default(); m.get_queue_checkpoint_data_len(q)];
                    m.get_queue_checkpoint_data(q, &mut l);
                    l
                };
                for c in &l {
                    let (stage, mark) = (format!("{:?}", c.stage), c.p_checkpoint_marker as u64);
                    gpu_log!(2, "  the {k:?} queue's {stage} had come to mark {mark:#x}");
                    self.fault.came_to.lock().push((k, stage, mark));
                }
            }
        }
    }

    /// The marks each queue had come to when the device was lost: the queue, the stage, the mark.
    pub fn came_to(&self) -> Vec<(super::Queue, String, u64)> {
        self.fault.came_to.lock().clone()
    }
}
