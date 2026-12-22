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
}

impl Fault {
    /// `known`: the device tells (`VK_EXT_device_fault`).
    pub fn new(instance: &ash::Instance, dev: &ash::Device, known: bool) -> Fault {
        // SAFETY: the extension's own function by its name.
        let get = known.then(|| unsafe { instance.get_device_proc_addr(dev.handle(), c"vkGetDeviceFaultInfoEXT".as_ptr()) }).flatten();
        // SAFETY: the name's own type.
        Fault { get: get.map(|f| unsafe { std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkGetDeviceFaultInfoEXT>(f) }), ..Default::default() }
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
            if g.len() > 2000 {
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
    }
}
