//! Diagnosis (`DS_RENDER_NEEDS=1`; `pixels`: only what pixel programs come to): which of the game's memory the card really comes to, window by window (64 KiB). Every program notes how far from each place it looked up it goes (`rdna`'s `MARKS`),
//! the recorder what it hands over itself (`Space::ask`). `needs <name>` (control command) puts them together since the last time, into needs-<name>.txt in the run's folder.
//!
//! The programs name the notes' buffer, a new one at each start: none of them can be kept. A folder of its own for them (`DS_NATIVE_CACHE_DIR=needs-cache`, emptied before), two minutes to make them.

use gpulayer::{Access, Buffer, Gpu};
use parking_lot::Mutex;
use rdna::translate::mem::{MARKS, MARK_SLOTS};
use std::collections::BTreeSet;
use std::sync::OnceLock;
use std::sync::atomic::Ordering::Relaxed;

static NOTES: OnceLock<Buffer> = OnceLock::new();
/// All windows the card came to so far.
static ALL: Mutex<BTreeSet<u64>> = Mutex::new(BTreeSet::new());

fn wanted() -> bool {
    std::env::var("DS_RENDER_NEEDS").is_ok_and(|v| matches!(v.trim(), "1" | "pixels"))
}

/// Before the first program is made.
pub fn start(gpu: &'static Gpu, space: &agc::space::Space) -> Result<(), String> {
    if !wanted() {
        return Ok(());
    }
    let b = gpu.buffer(MARK_SLOTS as u64 * 4)?;
    clear(gpu, &b)?;
    MARKS.store(b.address, Relaxed);
    rdna::translate::mem::MARKS_PIXELS.store(std::env::var("DS_RENDER_NEEDS").is_ok_and(|v| v.trim() == "pixels"), Relaxed);
    space.ask();
    let _ = NOTES.set(b);
    crate::info!("render: needs: every program notes which of the game's memory it comes to");
    Ok(())
}

fn clear(gpu: &'static Gpu, b: &Buffer) -> Result<(), String> {
    let mut c = gpu.commands()?;
    c.buffers(Access::Work, Access::CopyTo);
    c.barriers();
    c.fill_buffer(b, 0, b.size, 0);
    c.buffers(Access::CopyTo, Access::Work);
    c.barriers();
    gpu.submit(vec![c.finish()], &[], None).map(drop)
}

/// Whether the card came to window `w` (an address >> 16) so far; None: nobody asked.
pub fn came(w: u64) -> Option<bool> {
    NOTES.get().map(|_| ALL.lock().contains(&w))
}

pub fn tell(name: &str) {
    let (Some(b), Some(space), Some(gpu)) = (NOTES.get(), super::space(), super::gpu()) else {
        return crate::warn!("render: needs: not asked for at the start (DS_RENDER_NEEDS=1)");
    };
    if let Err(e) = told(name, b, space, gpu) {
        crate::error!("render: needs: {e}");
    }
}

fn told(name: &str, b: &Buffer, space: &agc::space::Space, gpu: &'static Gpu) -> Result<(), String> {
    let back = gpu.readback_buffer(b.size)?;
    let mut c = gpu.commands()?;
    c.buffers(Access::Work, Access::CopyFrom);
    c.barriers();
    c.copy_buffer(b, 0, &back, 0, b.size);
    let n = gpu.submit(vec![c.finish()], &[], None)?;
    if !gpu.wait(n) {
        return Err("the card stopped answering".into());
    }
    // SAFETY: the readback buffer, mapped, the card done with it.
    let l = unsafe { std::slice::from_raw_parts(back.ptr() as *const u32, b.size as usize / 4) };
    let mut now: BTreeSet<u64> = space.used.lock().as_mut().map(|u| u.drain().collect()).unwrap_or_default();
    let handed = now.len();
    for p in space.places() {
        for w in p.guest >> 16..(p.guest + p.size).div_ceil(1 << 16) {
            let d = p.device((w << 16).max(p.guest));
            for s in [d >> 16, (d + 0xFFFF) >> 16] {
                now.extend(w..w + l[(s % l.len() as u64) as usize] as u64);
            }
        }
    }
    clear(gpu, b)?;
    // By whose memory it is.
    let mut by = std::collections::BTreeMap::<String, u64>::new();
    {
        let m = crate::mem::MEM.lock();
        for &w in &now {
            *by.entry(m.find(w << 16).map_or("nobody's".into(), |v| format!("{:?} {}", v.kind, v.name))).or_default() += 1;
        }
    }
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for &w in &now {
        match runs.last_mut() {
            Some(x) if x.0 + x.1 == w => x.1 += 1,
            _ => runs.push((w, 1)),
        }
    }
    if let Some(d) = crate::run_dir() {
        let _ = std::fs::write(d.join(format!("needs-{name}.txt")), runs.iter().map(|(w, n)| format!("{:x} {:x}\n", w << 16, n << 16)).collect::<String>());
    }
    let new = {
        let mut g = ALL.lock();
        let was = g.len();
        g.extend(&now);
        g.len() - was
    };
    crate::info!(
        "render: needs {name}: the card came to {} windows ({} MiB) in {} stretches, {handed} of them handed over by the recorder, {new} for the first time: {}",
        now.len(),
        now.len() >> 4,
        runs.len(),
        by.iter().map(|(k, n)| format!("{:.1} MiB {k}", *n as f64 / 16.0)).collect::<Vec<_>>().join(", ")
    );
    crate::info!("render: needs {name}: of the card's own buffers by where they are made: {}", super::buffers::came(&now));
    Ok(())
}
