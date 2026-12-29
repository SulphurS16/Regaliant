//! Where the engine's jobs spend their time (diagnosis): `jobsample <seconds> <name>` in the control file looks about a thousand times a second at what each of the game's job workers does, and
//! writes jobsample-<name>.txt to the run's folder: how often, whose work it was (the job's function, main, render, idle), where it stood, and the game's return addresses on its stack.
//! local-data/scripts/newr/jobwhere.py reads it. (`sample` is the same for our own threads.)
//! `jobsample <seconds> <name> times`: all of the game's threads and ours, each line with when it was: what each was at while a picture stood still (a line whenever that changed; stalls.py reads it).
//! `jobsample <seconds> <name> times:<start of their names>`: only those, every look with how many cycles the thread had had by then, a word that begins with `c` (late.py reads it). A thread that waits for a processor
//! holds up whoever looks at it, so all threads at once can't be looked at closely while the processor has too much to do.

use std::collections::HashMap;
use std::time::{Duration, Instant};

#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtQueryInformationThread(thread: *mut std::ffi::c_void, what: i32, out: *mut u8, size: u32, got: *mut u32) -> i32;
}

/// Where a thread's own block of data lies (its stack's bounds are the second and third word).
fn block(h: *mut std::ffi::c_void) -> u64 {
    let mut b = [0u64; 6];
    // SAFETY: THREAD_BASIC_INFORMATION, 48 bytes; its second word is asked for.
    if unsafe { NtQueryInformationThread(h, 0, b.as_mut_ptr() as *mut u8, 48, std::ptr::null_mut()) } == 0 { b[1] } else { 0 }
}

const DEEP: usize = 14;
/// Of our own callers, the newest.
const OURS: usize = 10;

/// A library's name and how far into it.
fn place(a: u64) -> String {
    use windows_sys::Win32::System::LibraryLoader::{GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW, GetModuleHandleExW};
    // (One of the game's other modules.)
    if let Some(x) = crate::loader::MODULES.read().iter().find(|x| a >= x.base && a < x.base + x.size) {
        return format!("{}+{:x}", x.name.replace(' ', "_"), a - x.base);
    }
    let mut m = std::ptr::null_mut();
    let mut buf = [0u16; 260];
    // SAFETY: asks which library an address lies in.
    let n = unsafe {
        if GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, a as *const u16, &mut m) == 0 {
            return format!("?+{a:x}");
        }
        GetModuleFileNameW(m, buf.as_mut_ptr(), 260) as usize
    };
    let path = String::from_utf16_lossy(&buf[..n]);
    format!("{}+{:x}", path.rsplit(['\\', '/']).next().unwrap_or("?").replace(' ', "_"), a.wrapping_sub(m as u64))
}

/// `of`: threads of our own whose names begin so (empty: the game's workers).
pub fn begin(seconds: u64, name: &str, of: &str) {
    let (name, of) = (name.to_string(), of.to_string());
    let _ = std::thread::Builder::new().name("job-sampler".into()).spawn(move || run(seconds, &name, &of));
}

fn run(seconds: u64, name: &str, of: &str) {
    use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, GetThreadContext, ReadProcessMemory};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThread, OpenThread, ResumeThread, SetThreadPriority, SuspendThread, THREAD_GET_CONTEXT, THREAD_PRIORITY_TIME_CRITICAL, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME};
    // SAFETY: this thread's own setting.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL) };
    crate::jobtrace::WHOSE.store(of.is_empty(), std::sync::atomic::Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(300));
    let some = of.strip_prefix("times:");
    let times = of == "times" || some.is_some();
    let mut names: Vec<(u32, String)> = crate::thread::THREADS.lock().iter().map(|t| (t.host_tid.load(std::sync::atomic::Ordering::Relaxed) as u32, t.name.lock().clone())).collect();
    if times {
        names.extend(crate::thread::own_threads().into_iter().filter(|t| t.1 != "job-sampler"));
        if let Some(some) = some {
            names.retain(|x| x.1.starts_with(some));
            names.sort();
            names.dedup();
        }
    }
    let ids: Vec<u32> = if times {
        names.iter().map(|x| x.0).collect()
    } else if of.is_empty() {
        crate::thread::THREADS.lock().iter().filter(|t| t.name.lock().starts_with("BPE JobWorker")).map(|t| t.host_tid.load(std::sync::atomic::Ordering::Relaxed) as u32).collect()
    } else {
        crate::thread::own_threads().into_iter().filter(|t| t.1.starts_with(of)).map(|t| t.0).collect()
    };
    let mut whom = Vec::new();
    let threads: Vec<_> = ids
        .into_iter()
        .filter(|&t| t != 0)
        // SAFETY: threads of this program.
        .map(|t| (t, unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, t) }))
        .filter(|x| !x.1.is_null())
        .map(|(t, h)| {
            whom.push(names.iter().find(|x| x.0 == t).map_or(String::new(), |x| x.1.clone()));
            (h, block(h))
        })
        .collect();
    // (What changed, and when: when the round began, whose, where it stood, who had called it.)
    let mut steps: Vec<(u32, u16, u64, [u64; DEEP], [u64; OURS], u64)> = Vec::with_capacity(if times { 300_000 } else { 0 });
    let mut last = vec![(0u64, [0u64; DEEP]); threads.len()];
    let began = crate::log::elapsed_ms();
    // (Whose return addresses are kept: the game's, or for our threads this program's.)
    // SAFETY: this program's own module.
    let own = unsafe { windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(std::ptr::null()) } as u64;
    let (base, code) = if of.is_empty() || times { (crate::own::base(), 0x1e8_0000) } else { (own, 0x90_0000) };
    let (mut seen, mut whose): (HashMap<(u64, u64, [u64; DEEP]), u32>, HashMap<u64, Option<u64>>) = Default::default();
    let mut stack = vec![0u64; 3072];
    let (from, mut rounds) = (Instant::now(), 0u32);
    while from.elapsed() < Duration::from_secs(seconds) {
        crate::thread::short_sleep(Duration::from_micros(700));
        rounds += 1;
        let at = from.elapsed().as_micros() as u32;
        for (k, &(h, teb)) in threads.iter().enumerate() {
            // SAFETY: one of this program's threads, stopped for as long as its registers and the newest part of its stack are read (nothing is allocated meanwhile: it may hold the heap's lock).
            let (rip, top, held) = unsafe {
                let mut c: CONTEXT = std::mem::zeroed();
                c.ContextFlags = 0x0010_0001;
                if SuspendThread(h) == u32::MAX {
                    continue;
                }
                let ok = GetThreadContext(h, &mut c) != 0;
                let (mut held, mut top) = (0, 0);
                if ok && teb != 0 {
                    top = std::ptr::read_volatile((teb + 8) as *const u64);
                    if c.Rsp < top {
                        // (Copied by the system, which stops where nothing is mapped: between two stacks the bounds are another's for a moment. Asking what is mapped takes milliseconds here.)
                        held = (((top - c.Rsp) / 8) as usize).min(stack.len());
                        let copy = |n: usize, to: *mut u64| ReadProcessMemory(GetCurrentProcess(), c.Rsp as *const _, to as *mut _, n * 8, std::ptr::null_mut()) != 0;
                        if !copy(held, stack.as_mut_ptr()) {
                            held = held.min(((((c.Rsp + 4096) & !4095) - c.Rsp) / 8) as usize);
                            if !copy(held, stack.as_mut_ptr()) {
                                held = 0;
                            }
                        }
                    }
                }
                ResumeThread(h);
                if !ok {
                    continue;
                }
                (c.Rip, top, held)
            };
            let job = *whose.entry(top).or_insert_with(|| crate::jobtrace::on_stack(top).map(|_| top).or_else(|| crate::hle::libs::fiber::behind(top)));
            let job = job.and_then(crate::jobtrace::on_stack).unwrap_or(0);
            let mut l = [0u64; DEEP];
            let mut n = 0;
            for &a in &stack[..held] {
                if a > base + 8 && a < base + code {
                    // SAFETY: the game's code, mapped as long as it runs.
                    let b = unsafe { std::slice::from_raw_parts((a - 7) as *const u8, 7) };
                    if b[2] == 0xE8 || (b[1] == 0xFF && b[2] == 0x15) || (b[5] == 0xFF && b[6] & 0x38 == 0x10) || (b[4] == 0xFF && b[5] & 0xF8 == 0x50) {
                        l[n] = a - base;
                        n += 1;
                        if n == DEEP {
                            break;
                        }
                    }
                }
            }
            if times {
                if (some.is_some() || last[k] != (rip, l)) && steps.len() < steps.capacity() {
                    last[k] = (rip, l);
                    let mut cycles = 0u64;
                    if some.is_some() {
                        // SAFETY: a thread of this program's, opened to be asked.
                        unsafe { windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime(h, &mut cycles) };
                    }
                    // (Our own callers too, where it isn't the game's code that stands there.)
                    let (mut mine, mut n) = ([0u64; OURS], 0);
                    if !(rip >= base && rip < base + code) {
                        for &a in &stack[..held] {
                            if a > own + 0x1000 && a < own + 0x90_0000 {
                                // SAFETY: this program's own code.
                                let b = unsafe { std::slice::from_raw_parts((a - 7) as *const u8, 7) };
                                if b[2] == 0xE8 || (b[1] == 0xFF && b[2] == 0x15) || (b[5] == 0xFF && b[6] & 0x38 == 0x10) || (b[4] == 0xFF && b[5] & 0xF8 == 0x50) {
                                    mine[n] = a - own;
                                    n += 1;
                                    if n == OURS {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    steps.push((if some.is_some() { from.elapsed().as_micros() as u32 } else { at }, k as u16, rip, l, mine, cycles));
                }
                continue;
            }
            *seen.entry((job, rip, l)).or_default() += 1;
        }
    }
    crate::jobtrace::WHOSE.store(false, std::sync::atomic::Ordering::SeqCst);
    let took = from.elapsed().as_secs_f64();
    let mut l: Vec<_> = seen.into_iter().collect();
    l.sort_by_key(|x| std::cmp::Reverse(x.1));
    let mut s = format!("# {rounds} rounds in {took:.2} s of {} threads, at frame {}\n", threads.len(), crate::host::FRAMES.load(std::sync::atomic::Ordering::Relaxed));
    let game = crate::own::base();
    let stands = |rip: u64| if rip >= game && rip < game + 0x1e8_0000 { format!("g{:x}", rip - game) } else if rip >= own && rip < own + 0x400_0000 { format!("p{:x}", rip - own) } else { format!("s{}", place(rip)) };
    if times {
        use std::fmt::Write;
        let _ = writeln!(s, "# began {began:.3}");
        whom.iter().enumerate().for_each(|(k, n)| drop(writeln!(s, "# {k} {n}")));
        let mut known: HashMap<u64, String> = HashMap::new();
        for (t, k, rip, c, mine, cycles) in &steps {
            let _ = write!(s, "{t} {k} {}", known.entry(*rip).or_insert_with(|| stands(*rip)));
            c.iter().take_while(|&&x| x != 0).for_each(|x| drop(write!(s, " {x:x}")));
            mine.iter().take_while(|&&x| x != 0).for_each(|x| drop(write!(s, " p{x:x}")));
            if *cycles != 0 {
                let _ = write!(s, " c{cycles}");
            }
            s.push('\n');
        }
    }
    for ((job, rip, c), n) in l {
        use std::fmt::Write;
        let at = stands(rip);
        let _ = write!(s, "{n} {job:x} {at}");
        c.iter().take_while(|&&x| x != 0).for_each(|x| drop(write!(s, " {x:x}")));
        s.push('\n');
    }
    if let Some(d) = crate::run_dir() {
        let _ = std::fs::write(d.join(format!("jobsample-{name}.txt")), s);
        crate::info!("jobsample {name}: {rounds} rounds in {took:.1} s");
    }
    for (h, _) in threads {
        // SAFETY: opened above.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(h) };
    }
}
