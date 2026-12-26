//! Where the graphics driver is called on one of the game's small stacks (test runs, `DS_RENDER_MARKS`).
//!
//! The game's jobs have 16 KiB each. What the console's system would do for them runs on a stack of ours (`hle::libs::fiber::on_host_stack`), but functions of the engine that we replaced are entered on the
//! job's own. NVIDIA's driver got by with what is left there; Vulkan's checks didn't (runs 20261226-072211 and -074008, the second ended by it), and nobody knows what other makers' drivers take, or
//! an overlay that puts itself in between. So the graphics layer says when it is entered, and whoever comes on such a stack is listed, with how much was left.

use parking_lot::Mutex;
use std::collections::BTreeMap;

type Way = (u32, u64, Vec<usize>);
static SEEN: Mutex<BTreeMap<(&'static str, [usize; 4]), Way>> = Mutex::new(BTreeMap::new());

/// The graphics layer is about to call the driver (`gpulayer::ENTERED`).
pub fn entered(what: &'static str) {
    if crate::hle::libs::fiber::on_fiber_stack().is_none() {
        return;
    }
    let mut at = [std::ptr::null_mut::<std::ffi::c_void>(); 24];
    // SAFETY: as many as there is room for.
    let n = unsafe { windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(1, at.len() as u32, at.as_mut_ptr(), std::ptr::null_mut()) } as usize;
    let l: Vec<usize> = at[..n].iter().map(|&p| p as usize).collect();
    let key = std::array::from_fn(|k| l.get(k).copied().unwrap_or(0));
    let left = (&raw const at as u64).saturating_sub(crate::hle::libs::fiber::stack_lo());
    let mut g = SEEN.lock();
    let e = g.entry((what, key)).or_insert((0, u64::MAX, l));
    (e.0, e.1) = (e.0 + 1, e.1.min(left));
}

/// From now on.
pub fn listen() {
    let _ = gpulayer::ENTERED.set(entered);
    let _ = std::thread::Builder::new().name("render-room".into()).spawn(|| {
        let mut told = 0;
        loop {
            std::thread::sleep(std::time::Duration::from_secs(15));
            let l: Vec<_> = SEEN.lock().iter().map(|(k, w)| (k.0, w.clone())).collect();
            if l.len() == told {
                continue;
            }
            told = l.len();
            for (what, (n, left, at)) in l {
                let names: Vec<String> = at.iter().map(|&a| crate::exception::host_symbol(a as u64)).filter(|s| !s.contains("core::") && !s.contains("std::")).map(|s| s.split(" at ").next().unwrap_or("").to_string()).collect();
                crate::info!("render: the driver called on a job's own stack: {what}, {n} times, {left} bytes left at the least: {}", names.join(" <- "));
            }
        }
    });
}
