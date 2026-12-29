//! What happened to every recording, and which object each address of the device's belonged to, for test runs (with `fault::MARKS`): written into a file when the device is lost.
//!
//! Seven times on 2026-12-25 and 26 the device was lost with a launch of a program that held nothing but zeros (`SKEDCHECK16_CTA_THREAD_DIMENSION_ZERO` in Windows' log, then a write to address 0). Such a
//! launch lies in memory the driver keeps for a recording, and Windows' log names where: `ESR 0x40702c=<address / 256>`. The driver tells which object its memory is for, its own hidden ones too, and when it
//! is given back (`VK_EXT_device_address_binding_report`). So the address leads to a recording's pool, and this to all that was done with that: local-data/scripts/newr/lostwho.py.

use ash::vk;
use parking_lot::Mutex;
use std::collections::{BTreeMap, VecDeque};
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::Instant;

/// It is kept.
pub(crate) static ON: AtomicBool = AtomicBool::new(false);
/// Where it goes when the device is lost.
pub static LOST_FILE: Mutex<Option<std::path::PathBuf>> = Mutex::new(None);

/// What a recording comes through: made, begun anew, taken by somebody, ended, sent (with the submission's number), let go (with its last submission's), thrown away.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Step {
    Made,
    Begun,
    Taken,
    Ended,
    Sent,
    LetGo,
    Gone,
}

struct Bound {
    size: u64,
    kind: i32,
    handle: u64,
    /// One of the driver's own.
    hidden: bool,
    since: u64,
}

/// (Microseconds, the pool, what, a number.)
static STEPS: Mutex<VecDeque<(u64, u64, Step, u64)>> = Mutex::new(VecDeque::new());
static BOUND: Mutex<BTreeMap<u64, Bound>> = Mutex::new(BTreeMap::new());
static UNBOUND: Mutex<VecDeque<(u64, Bound, u64)>> = Mutex::new(VecDeque::new());

fn now() -> u64 {
    static FROM: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    FROM.get_or_init(Instant::now).elapsed().as_micros() as u64
}

#[inline]
pub(crate) fn step(pool: vk::CommandPool, what: Step, n: u64) {
    if ON.load(Relaxed) {
        let mut l = STEPS.lock();
        if l.len() >= 600_000 {
            l.pop_front();
        }
        l.push_back((now(), vk::Handle::as_raw(pool), what, n));
    }
}

/// Whose the address `a` is or was, by the driver's own word. None: it never said.
pub(crate) fn whose(a: u64) -> Option<String> {
    let ms = |t: u64| now().saturating_sub(t) as f64 / 1e3;
    let of = |b: &Bound| format!("{:?} {:#x} of {} bytes{}, there since {:.0} ms before", vk::ObjectType::from_raw(b.kind), b.handle, b.size, if b.hidden { " (its own)" } else { "" }, ms(b.since));
    let l = BOUND.lock();
    if let Some((_, b)) = l.range(..=a).rev().take(64).find(|(from, b)| a < **from + b.size) {
        return Some(of(b));
    }
    // (Else what lies nearest before it, and what lay there last.)
    if let Some((_, b, to)) = UNBOUND.lock().iter().rev().find(|(from, b, _)| (*from..*from + b.size).contains(&a)) {
        return Some(format!("{}, gone {:.0} ms before", of(b), ms(*to)));
    }
    (!l.is_empty()).then(|| format!("nothing: {} stretches are there, {}", l.len(), l.range(..=a).next_back().map_or("none before it".into(), |(from, b)| format!("the last before it ends {} bytes earlier, {}", a - from - b.size, of(b)))))
}

/// The driver says that a stretch of addresses is some object's from now on, or no more.
pub(crate) unsafe extern "system" fn on_binding(_sev: vk::DebugUtilsMessageSeverityFlagsEXT, _ty: vk::DebugUtilsMessageTypeFlagsEXT, d: *const vk::DebugUtilsMessengerCallbackDataEXT, _u: *mut std::ffi::c_void) -> vk::Bool32 {
    // SAFETY: the driver's message, valid during the call; what hangs on it is told by its kind.
    unsafe {
        let mut p = (*d).p_next as *const vk::BaseInStructure;
        while !p.is_null() {
            if (*p).s_type == vk::StructureType::DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT {
                let b = &*(p as *const vk::DeviceAddressBindingCallbackDataEXT);
                let (kind, handle) = if (*d).object_count > 0 && !(*d).p_objects.is_null() { ((*(*d).p_objects).object_type.as_raw(), (*(*d).p_objects).object_handle) } else { (0, 0) };
                if b.binding_type == vk::DeviceAddressBindingTypeEXT::BIND {
                    let hidden = b.flags.contains(vk::DeviceAddressBindingFlagsEXT::INTERNAL_OBJECT);
                    BOUND.lock().insert(b.base_address, Bound { size: b.size, kind, handle, hidden, since: now() });
                } else if let Some(x) = BOUND.lock().remove(&b.base_address) {
                    let mut g = UNBOUND.lock();
                    if g.len() >= 200_000 {
                        g.pop_front();
                    }
                    g.push_back((b.base_address, x, now()));
                }
            }
            p = (*p).p_next as *const vk::BaseInStructure;
        }
    }
    vk::FALSE
}

/// Writes all of it (`LOST_FILE`), the newest last. (Microseconds since the first line of it; the last line says when that was written.)
pub(crate) fn write() {
    let Some(f) = LOST_FILE.lock().clone().filter(|_| ON.load(Relaxed)) else { return };
    let Ok(f) = std::fs::File::create(&f) else { return };
    let mut w = std::io::BufWriter::new(f);
    for (a, b) in BOUND.lock().iter() {
        let _ = writeln!(w, "there {a:x} {:x} {} {:x} {} {}", b.size, b.kind, b.handle, b.hidden as u8, b.since);
    }
    for (a, b, to) in UNBOUND.lock().iter() {
        let _ = writeln!(w, "gone {a:x} {:x} {} {:x} {} {} {to}", b.size, b.kind, b.handle, b.hidden as u8, b.since);
    }
    for (t, pool, what, n) in STEPS.lock().iter() {
        let _ = writeln!(w, "step {t} {pool:x} {what:?} {n}");
    }
    let _ = writeln!(w, "now {}", now());
    let _ = w.flush();
}
