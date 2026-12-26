//! After the card was lost in a test run (`DS_RENDER_MARKS`): where in the driver's own memory the work lies that the card refused.
//!
//! Windows' log names a refused launch of a program (`ESR 0x40702c=<its address / 256>`), and nothing else does. The commands that sent it off hold that number, in memory the driver has mapped into this
//! process, with our marks' numbers about it (`gpulayer::MARKS`): so every place that holds it is noted with what stands around it, and the regions it was found in are kept whole. `lostwho.py` in the
//! tests' folder reads them.

use std::io::Write;
use std::path::Path;
use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, PAGE_READWRITE, VirtualQuery};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// The launches the card refused in the last half minute, by Windows' log, each once.
fn refused() -> Vec<u32> {
    use std::os::windows::process::CommandExt;
    const NO_WINDOW: u32 = 0x0800_0000;
    let query = "/q:*[System[Provider[@Name='nvlddmkm'] and (EventID=13) and TimeCreated[timediff(@SystemTime) <= 30000]]]";
    for _ in 0..12 {
        if let Ok(o) = std::process::Command::new("wevtutil").args(["qe", "System", query, "/rd:true", "/f:xml", "/c:40"]).creation_flags(NO_WINDOW).output() {
            let text = String::from_utf8_lossy(&o.stdout).into_owned();
            let mut l: Vec<u32> = text.split("0x40702c=0x").skip(1).filter_map(|t| u32::from_str_radix(t.split(|c: char| !c.is_ascii_hexdigit()).next()?, 16).ok()).collect();
            l.sort_unstable();
            l.dedup();
            if !text.trim().is_empty() {
                crate::info!("render: Windows' log on the lost card: {}", text.split("<Data>").skip(2).step_by(2).map(|t| t.split('<').next().unwrap_or("").trim()).collect::<Vec<_>>().join(" | ").chars().take(400).collect::<String>());
                return l;
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    Vec::new()
}

/// This process's memory at an address, as much of it as there is.
fn read(at: usize, into: &mut [u8]) -> bool {
    let mut n = 0usize;
    // SAFETY: a read of our own memory that fails where there is none.
    unsafe { ReadProcessMemory(GetCurrentProcess(), at as *const _, into.as_mut_ptr() as *mut _, into.len(), &mut n) != 0 && n == into.len() }
}

/// The head of the macro that writes and starts a launch (NVIDIA's driver 621.40 on an RTX 4090, `crates/gpu/examples/chains.rs`).
const LAUNCH: u32 = 0xA044_2EE4;
const STEP: usize = 1 << 20;

/// Goes through this process's memory but the game's, a region after the other: its place, its size, how it may be used, of which kind; how many launches stand in it, and where one of `l` does. `quick`:
/// only plain memory, and 64 KiB of every MiB of it (all of it takes half a minute where much is paged out).
fn regions(l: &[u32], quick: bool, mut each: impl FnMut(&MEMORY_BASIC_INFORMATION, u32, &[(usize, u32)])) -> u64 {
    let mut b = vec![0u8; STEP];
    let (from, mut at, mut seen) = (std::time::Instant::now(), 0x1_0000usize, 0u64);
    // SAFETY: plain numbers.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: only asks.
    while unsafe { VirtualQuery(at as *const _, &mut m, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } != 0 && from.elapsed().as_secs() < 120 {
        let (base, size) = (m.BaseAddress as usize, m.RegionSize);
        at = base + size;
        // (The game's own memory holds none of it.)
        let game = (crate::mem::GUEST_BASE..crate::mem::GUEST_END).contains(&(base as u64));
        if m.State != MEM_COMMIT || m.Protect & (PAGE_GUARD | PAGE_NOACCESS) != 0 || game || quick && (m.Protect != PAGE_READWRITE || size < 1 << 20 || size > 1 << 29) {
            continue;
        }
        let (mut launches, mut hits) = (0, Vec::new());
        for o in (0..size).step_by(STEP) {
            let n = if quick { 1 << 16 } else { STEP }.min(size - o);
            if !read(base + o, &mut b[..n]) {
                continue;
            }
            seen += n as u64;
            for (i, c) in b[..n].chunks_exact(4).enumerate() {
                let v = u32::from_le_bytes(c.try_into().unwrap());
                launches += (v == LAUNCH) as u32;
                if l.contains(&v) {
                    hits.push((base + o + 4 * i, v));
                }
            }
        }
        each(&m, launches, &hits);
    }
    seen
}

fn copy(base: usize, size: usize) -> Vec<u8> {
    let mut b = vec![0u8; size];
    b.chunks_mut(STEP).enumerate().for_each(|(k, c)| drop(read(base + k * STEP, c)));
    b
}

/// Looks for them; lost-launch.txt and lost-region-*.bin in the run's folder: the refused launch's places, and all of the driver's memory that holds launches of programs.
pub fn look(dir: &Path) {
    let l = refused();
    if l.is_empty() {
        crate::info!("render: Windows' log names no launch the card refused");
    }
    let Ok(f) = std::fs::File::create(dir.join("lost-launch.txt")) else { return };
    let mut w = std::io::BufWriter::new(f);
    let from = std::time::Instant::now();
    let (mut hits, mut kept, mut n) = (0, 0u64, 0);
    let seen = regions(&l, false, |m, launches, found| {
        let (base, size) = (m.BaseAddress as usize, m.RegionSize);
        for (at, v) in found.iter().take(400) {
            hits += 1;
            let _ = writeln!(w, "hit {at:x} value {v:x} region {base:x} {size:x} protect {:x} kind {:x}", m.Protect, m.Type);
        }
        if launches >= 4 && kept + (size as u64) < 1 << 30 {
            let _ = std::fs::write(dir.join(format!("lost-region-{base:x}.bin")), copy(base, size));
            let _ = writeln!(w, "region {base:x} {size:x} protect {:x} kind {:x} launches {launches}", m.Protect, m.Type);
            (kept, n) = (kept + size as u64, n + 1);
        }
    });
    let _ = w.flush();
    crate::info!("render: the launch the card refused is named in {hits} places; {n} regions of the driver's launches kept, {} MiB; {} MiB looked through in {:.1} s", kept >> 20, seen >> 20, from.elapsed().as_secs_f32());
}

/// The control command `pushes <name>`: the driver's own commands as they stand now, to pushes-<name>-*.bin in the run's folder. (With `spans <pieces> <name> steps` under way and marks in the recordings
/// the pieces can be found in them: `pushof.py`. They are looked for first, which takes a second or two, and then copied within some hundredths of one: what is recorded meanwhile is torn.)
pub fn pushes(dir: &Path, name: &str) {
    let mut l = Vec::new();
    let first = std::time::Instant::now();
    let seen = regions(&[], true, |m, launches, _| {
        if launches > 0 {
            l.push((m.BaseAddress as usize, m.RegionSize));
        }
    });
    let from = std::time::Instant::now();
    let copies: Vec<_> = l.iter().map(|&(b, n)| (b, copy(b, n))).collect();
    let took = from.elapsed().as_secs_f32() * 1e3;
    for (b, v) in &copies {
        let _ = std::fs::write(dir.join(format!("pushes-{name}-{b:x}.bin")), v);
    }
    crate::info!("pushes {name}: {} regions, {} MiB, copied in {took:.0} ms; {} MiB looked through in {:.1} s", copies.len(), copies.iter().map(|c| c.1.len()).sum::<usize>() >> 20, seen >> 20, first.elapsed().as_secs_f32());
}
