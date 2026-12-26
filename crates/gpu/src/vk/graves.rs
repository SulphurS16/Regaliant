//! Memory that was let go of, looked at before anything else gets it (test runs, `GPU_GRAVES=<MiB>`, how much may lie here at once).
//!
//! What is let go of rests until no recording names it any more and the device is through with all of them (`rest`); then its memory is somebody else's, or the system's. Something that still writes
//! there then spoils what it is by that time: another picture, or the driver's own commands, and the device is lost. No check of Vulkan's sees that where the writer has the bare address, or stands in a
//! recording that is sent once more. So here such memory is filled with a pattern, kept back a few seconds, and compared: whatever isn't the pattern any more was written too late, and it is said what
//! had lain there, when it went and what was written.

use super::{Buffer, Gpu, Memory, pages};
use crate::gpu_log;
use ash::vk;
use parking_lot::{Condvar, Mutex};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// So many bytes may lie here (0: nothing does, as for players).
pub(crate) static MOST: AtomicU64 = AtomicU64::new(0);
/// The address a buffer over a grave is given, so that its own end isn't one more.
pub(crate) const HERE: u64 = 1;
const PATTERN: u32 = 0xDEAD_A11E;
/// How long it rests.
const REST: Duration = Duration::from_secs(5);
/// Looked at in pieces of this many bytes.
const PIECE: u64 = 32 << 20;

struct Grave {
    /// A buffer over the memory; the memory goes with it, unless it came in pages.
    over: Buffer,
    pages: Vec<pages::Run>,
    what: String,
    /// When it was let go for good, and the number of submissions there were.
    since: Instant,
    at: u64,
}

#[derive(Default)]
pub(crate) struct Graves {
    new: Mutex<VecDeque<Grave>>,
    wake: Condvar,
    held: AtomicU64,
    /// What images are, by their handles.
    names: Mutex<HashMap<u64, String>>,
    /// Looked at, bytes; found written to.
    pub seen: AtomicU64,
    pub spoilt: AtomicU64,
}

pub(crate) fn on() -> bool {
    MOST.load(Relaxed) > 0
}

impl Graves {
    pub fn name(&self, handle: u64, what: String) {
        self.names.lock().insert(handle, what);
    }
    pub fn named(&self, handle: u64) -> String {
        self.names.lock().remove(&handle).unwrap_or_default()
    }
}

impl Gpu {
    /// A buffer over memory something else was in. None: that kind can't have one.
    fn over(&'static self, m: &Memory, ty: u32) -> Option<Buffer> {
        let size = m.size / 256 * 256;
        let usage = vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        // SAFETY: plain object creation over memory nothing else is in.
        unsafe {
            let raw = self.dev.create_buffer(&self.buffer_info().size(size).usage(usage), None).ok()?;
            let req = self.dev.get_buffer_memory_requirements(raw);
            if size == 0 || req.size > m.size || m.offset % req.alignment != 0 || req.memory_type_bits >> ty & 1 == 0 || self.dev.bind_buffer_memory(raw, m.raw, m.offset).is_err() {
                self.dev.destroy_buffer(raw, None);
                return None;
            }
            Some(Buffer { gpu: self, raw, memory: *m, size, address: HERE })
        }
    }

    fn bury(&'static self, over: Buffer, pages: Vec<pages::Run>, what: String) -> bool {
        self.graves.held.fetch_add(over.size, Relaxed);
        self.graves.new.lock().push_back(Grave { over, pages, what, since: Instant::now(), at: self.submitted.load(Relaxed) });
        self.graves.wake.notify_one();
        true
    }

    /// Memory nothing names any more: false, it goes as always.
    pub(crate) fn to_grave(&'static self, m: &Memory, what: impl FnOnce() -> String) -> bool {
        if !on() || self.graves.held.load(Relaxed) + m.size > MOST.load(Relaxed) {
            return false;
        }
        let Some(ty) = self.memory.type_of(m) else { return false };
        self.over(m, ty).is_some_and(|b| self.bury(b, Vec::new(), what()))
    }

    /// The same for pages of images.
    pub(crate) fn pages_to_graves(&'static self, l: Vec<pages::Run>) {
        for r in l {
            let (m, ty) = self.pool.memory_of(&r);
            let one = (on() && self.graves.held.load(Relaxed) + m.size <= MOST.load(Relaxed)).then(|| self.over(&m, ty)).flatten();
            match one {
                Some(mut b) => {
                    b.memory = Memory::NONE;
                    self.bury(b, vec![r], "pages of an image".into());
                }
                None => self.pool.give(&[r]),
            }
        }
    }

    /// The thread that keeps them.
    pub(crate) fn keep_graves(&'static self) {
        let Ok(read) = self.readback_buffer(PIECE) else { return };
        let mut l: VecDeque<Grave> = VecDeque::new();
        let mut told = Instant::now();
        loop {
            let new: Vec<Grave> = {
                let mut g = self.graves.new.lock();
                if g.is_empty() {
                    self.graves.wake.wait_for(&mut g, Duration::from_millis(50));
                }
                g.drain(..).collect()
            };
            if !new.is_empty() {
                let r = self.commands().and_then(|mut c| {
                    new.iter().for_each(|g| c.fill_buffer(&g.over, 0, g.over.size, PATTERN));
                    self.submit(vec![c.finish()], &[], None)
                });
                if let Err(e) = r {
                    return gpu_log!(1, "graves: {e}");
                }
                l.extend(new);
            }
            // (Where they come to more than may lie here the oldest goes early: at most a third of its time.)
            let full = self.graves.held.load(Relaxed) > MOST.load(Relaxed) / 4 * 3;
            while l.front().is_some_and(|g| g.since.elapsed() > if full { REST / 3 } else { REST }) {
                let g = l.pop_front().unwrap();
                self.look_at(&g, &read);
                self.graves.held.fetch_sub(g.over.size, Relaxed);
                self.pool.give(&g.pages);
            }
            if told.elapsed() > Duration::from_secs(10) {
                told = Instant::now();
                gpu_log!(0, "graves: {} MiB looked at so far, {} written to too late; {} MiB in {} lie here", self.graves.seen.load(Relaxed) >> 20, self.graves.spoilt.load(Relaxed), self.graves.held.load(Relaxed) >> 20, l.len());
            }
        }
    }

    fn look_at(&'static self, g: &Grave, read: &Buffer) {
        let mut at = 0;
        // (How many words, the first and the last of them, which values.)
        let (mut n, mut first, mut last) = (0u64, u64::MAX, 0);
        let mut values: HashMap<u32, u32> = HashMap::new();
        let mut head = Vec::new();
        while at < g.over.size {
            let size = (g.over.size - at).min(PIECE);
            let r = self.commands().and_then(|mut c| {
                c.buffers(crate::Access::All, crate::Access::CopyFrom);
                c.barriers();
                c.copy_buffer(&g.over, at, read, 0, size);
                c.buffers(crate::Access::CopyTo, crate::Access::Host);
                c.barriers();
                self.submit(vec![c.finish()], &[], None)
            });
            match r {
                Ok(k) if self.wait(k) => {}
                r => return gpu_log!(1, "graves: {} could not be looked at ({r:?})", g.what),
            }
            // SAFETY: mapped, as long as that, and the device is through with it.
            let w = unsafe { std::slice::from_raw_parts(read.ptr() as *const u32, size as usize / 4) };
            for (i, &x) in w.iter().enumerate().filter(|x| *x.1 != PATTERN) {
                let o = at + 4 * i as u64;
                (n, first, last) = (n + 1, first.min(o), last.max(o));
                if values.len() < 4096 {
                    *values.entry(x).or_default() += 1;
                }
                if head.len() < 12 {
                    head.push(x);
                }
            }
            at += size;
        }
        self.graves.seen.fetch_add(g.over.size, Relaxed);
        if n > 0 {
            self.graves.spoilt.fetch_add(1, Relaxed);
            let zero = values.get(&0).copied().unwrap_or(0);
            gpu_log!(
                2,
                "graves: WRITTEN TO TOO LATE: {} of {} KiB, let go of at submission {} {:.1} s ago: {n} words from byte {first:#x} to {last:#x}, {} values, zero {zero} times, the first {head:08x?}",
                g.what,
                g.over.size >> 10,
                g.at,
                g.since.elapsed().as_secs_f32(),
                values.len()
            );
        }
    }
}
