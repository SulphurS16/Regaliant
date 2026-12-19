//! `DS_SAMPLE_THREADS=native-list+native-exec` (diagnosis): where the named native threads spend
//! their time. About every `DS_SAMPLE_US` microseconds (default 1000) each is suspended, its
//! instruction pointer read and it is resumed; the counts go to the run folder every
//! `DS_SAMPLE_EVERY` seconds (default 30) as `samples-<thread>.txt`, one line a place: the count
//! and `<module>+0x<offset>`, the program's own as `dsport+0x...` for tools/symbolize.ps1. A flat
//! profile (no call stacks): enough to see which work a stage's time goes to. A sample outside the
//! program (a system call, a copy) is counted by its callers too, `callers-<thread>.txt`: the first
//! four return addresses of the program's on its stack, and of a thread of the game's the game's own
//! (`callers`). While the chain of a few frames is recorded (`half chain <frames>`, `solo::mark`) each
//! sample is kept with its time and thread as well, `half-samples.csv` on the chain's clock.
//!
//! The suspension lasts a few microseconds; a thread suspended while it holds a lock holds the
//! others up that long. Never on in a measurement of frame times.

use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Starts the sampler when `DS_SAMPLE_THREADS` names threads.
pub fn start() {
    let Ok(names) = std::env::var("DS_SAMPLE_THREADS") else { return };
    // (Names apart by commas, or by `+` where the run's variables are themselves comma-separated.)
    let names: Vec<String> = names.split([',', '+']).map(|n| n.trim().to_string()).filter(|n| !n.is_empty()).collect();
    if names.is_empty() {
        return;
    }
    let us = std::env::var("DS_SAMPLE_US").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1000u64).max(100);
    let every = std::env::var("DS_SAMPLE_EVERY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(30u64).max(5);
    crate::info!("sample: the threads {names:?} sampled every {us} us, the counts written every {every} s (DS_SAMPLE_THREADS)");
    let _ = std::thread::Builder::new().name("dsport-sampler".into()).spawn(move || run(names, us, every));
}

#[cfg(windows)]
fn run(names: Vec<String>, us: u64, every: u64) {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, GetThreadContext};
    use windows_sys::Win32::System::LibraryLoader::{GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW, GetModuleHandleExW, GetModuleHandleW};
    use windows_sys::Win32::System::Threading::{OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME};
    // CONTEXT_AMD64 | CONTEXT_CONTROL: the instruction pointer among the control registers.
    const CONTEXT_CONTROL: u32 = 0x0010_0001;
    let exe = unsafe { GetModuleHandleW(std::ptr::null()) } as u64;
    let mut targets: Vec<(u32, String, HANDLE)> = Vec::new();
    let mut counts: HashMap<String, HashMap<(u64, u64), u64>> = HashMap::new();
    let mut outside: HashMap<String, HashMap<((u64, u64), [u64; 6]), u64>> = HashMap::new();
    let text = text_of(exe);
    let mut game: Vec<(u64, u64, String)> = Vec::new();
    // (The game's code pages found readable, or not.)
    let mut pages: HashMap<u64, bool> = HashMap::new();
    type Line = (u64, u32, (u64, u64), [u64; 6]);
    let mut line: Vec<Line> = Vec::new();
    let mut stack = vec![0u64; 1024];
    let mut modules: HashMap<u64, String> = HashMap::new();
    let (mut refreshed, mut written) = (Instant::now() - Duration::from_secs(10), Instant::now());
    let mut taken = 0u64;
    loop {
        let timed = crate::native_rt::solo::chaining();
        if !timed {
            std::thread::sleep(Duration::from_micros(us));
            if !line.is_empty() {
                timeline(&std::mem::take(&mut line), &modules, &game, exe, &targets);
            }
        }
        if refreshed.elapsed() >= Duration::from_secs(2) {
            refreshed = Instant::now();
            if let Some(m) = crate::loader::MODULES.try_read() {
                game = m.iter().map(|x| (x.base, x.base + x.size, x.name.clone())).collect();
            }
            // (The port's own native threads by name; the title's threads by a prefix of theirs,
            // pooled under the prefix: `BPE JobWorkerThread` samples all thirteen workers as one.)
            let mut found = crate::thread::native_threads().into_iter().filter(|(_, n)| names.contains(n)).collect::<Vec<_>>();
            if let Some(list) = crate::thread::THREADS.try_lock() {
                for t in list.iter() {
                    let (tid, gn) = (t.host_tid.load(std::sync::atomic::Ordering::Relaxed) as u32, t.name.lock().clone());
                    if tid == 0 || t.exit_ms.load(std::sync::atomic::Ordering::Relaxed) != 0 {
                        continue;
                    }
                    if let Some(n) = names.iter().find(|n| gn.starts_with(n.as_str())) {
                        found.push((tid, n.clone()));
                    }
                }
            }
            for (tid, name) in found {
                if !targets.iter().any(|t| t.0 == tid) {
                    let h = unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, tid) };
                    if !h.is_null() {
                        crate::info!("sample: thread {name} ({tid}) sampled");
                        targets.push((tid, name, h));
                    }
                }
            }
        }
        for (tid, name, h) in &targets {
            let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
            ctx.ContextFlags = CONTEXT_CONTROL;
            let mut held = 0usize;
            let rip = unsafe {
                if SuspendThread(*h) == u32::MAX {
                    continue;
                }
                let ok = GetThreadContext(*h, &mut ctx) != 0;
                // (Its stack's newest words, to the end of the page after the next at most and not past
                // what is mapped: a thread of the game's may stand near its stack's end.)
                if ok && !(text.0..text.1).contains(&ctx.Rip) {
                    let end = region_end(ctx.Rsp).min((ctx.Rsp + 8191) & !4095);
                    held = (end.saturating_sub(ctx.Rsp) as usize / 8).min(stack.len());
                    for (k, w) in stack[..held].iter_mut().enumerate() {
                        *w = std::ptr::read_volatile((ctx.Rsp as *const u64).add(k));
                    }
                }
                ResumeThread(*h);
                if !ok {
                    continue;
                }
                ctx.Rip
            };
            // The module holding the address (cached by base), the program itself named dsport.
            let mut m = std::ptr::null_mut();
            let base = if unsafe { GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, rip as *const u16, &mut m) } != 0 { m as u64 } else { 0 };
            if base != 0 && !modules.contains_key(&base) {
                let name = if base == exe {
                    "dsport".to_string()
                } else {
                    let mut buf = [0u16; 260];
                    let n = unsafe { GetModuleFileNameW(m, buf.as_mut_ptr(), buf.len() as u32) } as usize;
                    let path = String::from_utf16_lossy(&buf[..n]);
                    path.rsplit(['\\', '/']).next().unwrap_or("?").trim_end_matches(".dll").trim_end_matches(".DLL").to_string()
                };
                modules.insert(base, name);
            }
            *counts.entry(name.clone()).or_default().entry((base, rip.wrapping_sub(base))).or_insert(0) += 1;
            let mut c = [0u64; 6];
            if held > 0 {
                for (x, v) in c.iter_mut().zip(callers(&stack[..held], text).take(4)) {
                    *x = v;
                }
                // (The game's: the first two.)
                let of = |a: u64| game.iter().any(|g| a >= g.0 + 8 && a < g.1);
                let theirs = stack[..held].iter().copied().filter(|&a| of(a) && *pages.entry((a - 8) >> 12).or_insert_with(|| crate::exception::readable(a - 8)) && called(a));
                for (x, v) in c[4..].iter_mut().zip(theirs) {
                    *x = v;
                }
                *outside.entry(name.clone()).or_default().entry(((base, rip.wrapping_sub(base)), c)).or_insert(0) += 1;
            }
            if timed {
                line.push((::native::exec::clock_ns(), *tid, (base, rip.wrapping_sub(base)), c));
            }
            taken += 1;
        }
        if written.elapsed() >= Duration::from_secs(every) {
            written = Instant::now();
            let Some(dir) = crate::run_dir() else { continue };
            for (thread, c) in &counts {
                let total: u64 = c.values().sum();
                let mut v: Vec<(&(u64, u64), &u64)> = c.iter().collect();
                v.sort_by(|a, b| b.1.cmp(a.1));
                let mut t = format!("# {thread}: {total} samples (every {us} us)\n");
                for ((base, off), n) in v.iter().take(4000) {
                    let m = if *base == 0 { "?" } else { modules.get(base).map(String::as_str).unwrap_or("?") };
                    t.push_str(&format!("{n} {m}+0x{off:x}\n"));
                }
                let _ = std::fs::write(dir.join(format!("samples-{thread}.txt")), t);
            }
            for (thread, c) in &outside {
                let mut v: Vec<_> = c.iter().collect();
                v.sort_by(|a, b| b.1.cmp(a.1));
                let mut t = String::new();
                for (((base, off), callers), n) in v.iter().take(4000) {
                    let m = if *base == 0 { "?" } else { modules.get(base).map(String::as_str).unwrap_or("?") };
                    let name = |x: u64| game.iter().find(|g| x >= g.0 && x < g.1).map_or_else(|| format!("dsport+0x{:x}", x.wrapping_sub(exe)), |g| format!("{}+0x{:x}", g.2, x - g.0));
                    t.push_str(&format!("{n} {m}+0x{off:x} <- {}\n", callers.iter().filter(|&&x| x != 0).map(|&x| name(x)).collect::<Vec<_>>().join(" <- ")));
                }
                let _ = std::fs::write(dir.join(format!("callers-{thread}.txt")), t);
            }
            crate::info!("sample: {taken} samples so far written to the run folder");
        }
        let _ = CloseHandle;
    }
}

/// The samples taken while the chain was recorded: microseconds on its clock, the thread and its name,
/// the place, the callers.
#[cfg(windows)]
fn timeline(line: &[(u64, u32, (u64, u64), [u64; 6])], modules: &HashMap<u64, String>, game: &[(u64, u64, String)], exe: u64, targets: &[(u32, String, windows_sys::Win32::Foundation::HANDLE)]) {
    let t0 = crate::native_rt::solo::chain_start();
    let name = |x: u64| game.iter().find(|g| x >= g.0 && x < g.1).map_or_else(|| format!("dsport+0x{:x}", x.wrapping_sub(exe)), |g| format!("{}+0x{:x}", g.2, x - g.0));
    let mut t = String::from("us,thread,name,place,callers\n");
    for (at, tid, (base, off), c) in line {
        let place = if *base == 0 { name(*off) } else { format!("{}+0x{off:x}", modules.get(base).map(String::as_str).unwrap_or("?")) };
        let who = targets.iter().find(|x| x.0 == *tid).map_or("?", |x| x.1.as_str());
        t.push_str(&format!("{:.1},{tid},{who},{place},{}\n", (*at as f64 - t0 as f64) / 1e3, c.iter().filter(|&&x| x != 0).map(|&x| name(x)).collect::<Vec<_>>().join(" <- ")));
    }
    if let Some(d) = crate::run_dir() {
        let _ = std::fs::write(d.join("half-samples.csv"), t);
    }
    crate::info!("sample: {} samples while the chain was recorded written", line.len());
}

/// The program's code, from and to, by its sections (`.text`).
#[cfg(windows)]
fn text_of(exe: u64) -> (u64, u64) {
    // SAFETY: the program's own headers, mapped for as long as it runs.
    unsafe {
        let r32 = |a: u64| std::ptr::read_unaligned(a as *const u32);
        let pe = exe + r32(exe + 0x3C) as u64;
        let (n, opt) = (std::ptr::read_unaligned((pe + 6) as *const u16) as u64, std::ptr::read_unaligned((pe + 20) as *const u16) as u64);
        for k in 0..n {
            let s = pe + 24 + opt + 40 * k;
            if std::slice::from_raw_parts(s as *const u8, 5) == b".text" {
                return (exe + r32(s + 12) as u64, exe + r32(s + 12) as u64 + r32(s + 8) as u64);
            }
        }
    }
    (0, 0)
}

/// The return addresses into the program's code among a stack's newest words: each just behind a call.
#[cfg(windows)]
fn callers(stack: &[u64], text: (u64, u64)) -> impl Iterator<Item = u64> + '_ {
    stack.iter().copied().filter(move |&a| a >= text.0 + 8 && a < text.1 && called(a))
}

/// Whether code address `a`, the eight bytes before it readable, stands just behind a call.
#[cfg(windows)]
fn called(a: u64) -> bool {
    // SAFETY: the caller's.
    let b = unsafe { std::slice::from_raw_parts((a - 7) as *const u8, 7) };
    // (call rel32; call [rip + x]; call reg; call [reg + x8].)
    b[2] == 0xE8 || (b[1] == 0xFF && b[2] == 0x15) || (b[5] == 0xFF && b[6] & 0x38 == 0x10) || (b[4] == 0xFF && b[5] & 0xF8 == 0x50)
}

/// Where the mapped memory address `a` lies in ends.
#[cfg(windows)]
fn region_end(a: u64) -> u64 {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, MEM_COMMIT, VirtualQuery};
    // SAFETY: a query of this process's own memory.
    unsafe {
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if VirtualQuery(a as *const _, &mut m, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) == 0 || m.State != MEM_COMMIT {
            return a;
        }
        m.BaseAddress as u64 + m.RegionSize as u64
    }
}

#[cfg(not(windows))]
fn run(_names: Vec<String>, _us: u64, _every: u64) {}
