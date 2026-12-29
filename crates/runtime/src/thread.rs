//! Guest threads: each guest thread is a host thread running guest code natively
//! on its own stack, with its TLS slot pointing at the guest thread pointer.

use parking_lot::{Condvar, Mutex};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};

std::arch::global_asm!(
    // u64 ds_guest_thread_call(entry, a0, a1, *mut saved_rsp)  [sysv64]
    ".globl ds_guest_thread_call",
    "ds_guest_thread_call:",
    "push rbp",
    "mov rbp, rsp",
    "push rbx",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "sub rsp, 8",
    "mov [rcx], rsp",
    "mov rax, rdi",
    "mov rdi, rsi",
    "mov rsi, rdx",
    "call rax",
    "ds_guest_thread_resume:",
    "add rsp, 8",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbx",
    "pop rbp",
    "ret",
    // ! ds_guest_thread_exit(saved_rsp, value)  [sysv64]
    ".globl ds_guest_thread_exit",
    "ds_guest_thread_exit:",
    "mov rsp, rdi",
    "mov rax, rsi",
    "jmp ds_guest_thread_resume",
);

unsafe extern "sysv64" {
    fn ds_guest_thread_call(entry: u64, a0: u64, a1: u64, saved_rsp: *mut u64) -> u64;
    fn ds_guest_thread_exit(saved_rsp: u64, value: u64) -> !;
}

pub const THREAD_MAGIC: u64 = 0x4453_5448_5245_4144; // "DSTHREAD"
pub const PTHREAD_KEYS_MAX: usize = 256;

pub struct GuestThread {
    pub magic: u64,
    pub id: u64,
    pub name: Mutex<String>,
    pub tp: AtomicU64,
    pub entry: u64,
    pub arg: u64,
    pub stack_size: u64,
    pub detached: AtomicBool,
    pub exited: Mutex<Option<u64>>,
    pub exit_cv: Condvar,
    pub saved_rsp: AtomicU64,
    pub errno: AtomicI32,
    pub priority: AtomicI32,
    pub affinity: AtomicU64,
    pub specific: Mutex<Vec<u64>>,
    pub host_tid: AtomicU64,
    /// Set while the thread is blocked inside an HLE wait (stall diagnostics).
    pub wait: Mutex<Option<WaitInfo>>,
    /// Milliseconds since process start when the thread exited (0 = running).
    pub exit_ms: AtomicU64,
}

/// What a guest thread is blocked on inside an HLE wait.
pub struct WaitInfo {
    pub what: &'static str,
    pub obj: u64,
    pub since: std::time::Instant,
    /// Object-specific details (owner, count, ...); must not block.
    pub detail: Option<fn(u64) -> String>,
}

/// Clears the current thread's wait record when dropped.
pub struct WaitGuard(Option<&'static GuestThread>);

impl Drop for WaitGuard {
    fn drop(&mut self) {
        if let Some(t) = self.0 {
            *t.wait.lock() = None;
        }
    }
}

/// Records that the current guest thread is about to block on `obj`.
pub fn waiting(what: &'static str, obj: u64, detail: Option<fn(u64) -> String>) -> WaitGuard {
    let t = current();
    if let Some(t) = t {
        *t.wait.lock() = Some(WaitInfo { what, obj, since: std::time::Instant::now(), detail });
    }
    WaitGuard(t)
}

/// "blocked 1.2s in mutex 0x... <detail>" for a thread inside an HLE wait.
pub fn describe_wait(t: &GuestThread) -> Option<String> {
    let w = t.wait.try_lock()?;
    let w = w.as_ref()?;
    let mut s = format!("blocked {:.2}s in {} {:#x}", w.since.elapsed().as_secs_f64(), w.what, w.obj);
    if let Some(d) = w.detail {
        s.push(' ');
        s.push_str(&d(w.obj));
    }
    Some(s)
}

/// Guest thread id -> name, without blocking (diagnostics).
pub fn name_of(id: u64) -> String {
    match THREADS.try_lock() {
        Some(list) => list.iter().find(|t| t.id == id).map(|t| format!("{id} '{}'", t.name())).unwrap_or_else(|| id.to_string()),
        None => id.to_string(),
    }
}

impl GuestThread {
    pub fn handle(&'static self) -> u64 {
        self as *const _ as u64
    }
    pub fn name(&self) -> String {
        self.name.lock().clone()
    }
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);
pub static THREADS: Mutex<Vec<&'static GuestThread>> = Mutex::new(Vec::new());

thread_local! {
    static CURRENT: Cell<Option<&'static GuestThread>> = const { Cell::new(None) };
}

pub fn current() -> Option<&'static GuestThread> {
    CURRENT.with(|c| c.get())
}

/// Validates a guest-supplied thread handle.
pub fn from_handle(h: u64) -> Option<&'static GuestThread> {
    if h == 0 {
        return None;
    }
    let threads = THREADS.lock();
    threads.iter().copied().find(|t| t.handle() == h && t.magic == THREAD_MAGIC)
}

pub fn new_thread(name: &str, entry: u64, arg: u64, stack_size: u64, priority: i32) -> &'static GuestThread {
    let t: &'static GuestThread = Box::leak(Box::new(GuestThread {
        magic: THREAD_MAGIC,
        id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
        name: Mutex::new(name.to_string()),
        tp: AtomicU64::new(0),
        entry,
        arg,
        stack_size,
        detached: AtomicBool::new(false),
        exited: Mutex::new(None),
        exit_cv: Condvar::new(),
        saved_rsp: AtomicU64::new(0),
        errno: AtomicI32::new(0),
        priority: AtomicI32::new(priority),
        affinity: AtomicU64::new(0x7F),
        specific: Mutex::new(vec![0; PTHREAD_KEYS_MAX]),
        host_tid: AtomicU64::new(0),
        wait: Mutex::new(None),
        exit_ms: AtomicU64::new(0),
    }));
    let tp = crate::tls::alloc_thread_area(t.handle());
    t.tp.store(tp, Ordering::SeqCst);
    THREADS.lock().push(t);
    t
}

/// Binds the calling host thread to a guest thread (TLS slot + current pointer).
pub fn enter(t: &'static GuestThread) {
    CURRENT.with(|c| c.set(Some(t)));
    crate::tls::set_current_tp(t.tp.load(Ordering::SeqCst));
    crate::log::set_thread_name(&t.name());
    t.host_tid.store(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } as u64, Ordering::SeqCst);
    crate::exception::arm_watch_current_thread(true);
    crate::host::cpus::game();
}

/// The port's own threads (the renderer's, the window's, sound's, all but the game's and the driver's): their ids and names, looked up
/// again once a second at most. For the diagnoses and the performance figures.
pub fn own_threads() -> Vec<(u32, String)> {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next};
    type Looked = (Option<std::time::Instant>, Vec<(u32, String)>);
    static KNOWN: Mutex<Looked> = Mutex::new((None, Vec::new()));
    let mut g = KNOWN.lock();
    if g.0.is_some_and(|t| t.elapsed().as_secs() < 1) {
        return g.1.clone();
    }
    // (Not to be had while a thread is being made: the last answer.)
    let Some(game) = THREADS.try_lock().map(|l| l.iter().map(|t| t.host_tid.load(Ordering::Relaxed) as u32).collect::<Vec<_>>()) else { return g.1.clone() };
    let mut l = Vec::new();
    // SAFETY: a snapshot of the system's threads, read as its functions ask and closed.
    unsafe {
        let pid = windows_sys::Win32::System::Threading::GetCurrentProcessId();
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snap == INVALID_HANDLE_VALUE {
            return g.1.clone();
        }
        let mut e: THREADENTRY32 = std::mem::zeroed();
        e.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
        let mut more = Thread32First(snap, &mut e) != 0;
        while more {
            if e.th32OwnerProcessID == pid && !game.contains(&e.th32ThreadID) {
                let name = crate::guestprof::thread_description(e.th32ThreadID);
                if !name.is_empty() {
                    l.push((e.th32ThreadID, name));
                }
            }
            more = Thread32Next(snap, &mut e) != 0;
        }
        CloseHandle(snap);
    }
    *g = (Some(std::time::Instant::now()), l.clone());
    l
}

/// The game's threads that run now, by the system's numbers.
pub fn game_threads() -> Vec<u32> {
    THREADS.lock().iter().filter(|t| t.exited.try_lock().is_some_and(|e| e.is_none())).map(|t| t.host_tid.load(Ordering::Relaxed) as u32).filter(|&tid| tid != 0).collect()
}

/// Whether `apply_power_optout` holds a 1 ms timer resolution.
static TIMER_PERIOD_HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `tune power_optout` (FINDINGS.md 2026-10-22): on, the process opts out of
/// Windows' power throttling (execution speed, and the rule that drops the
/// timer-resolution guarantee for a window that is hidden, occluded or
/// minimized) and asks for a 1 ms timer resolution (`timeBeginPeriod`: a
/// process keeps the 15.6 ms tick for timed waits otherwise; our sleeps use
/// high-resolution waitable timers, but timed waits on condition variables
/// and events round to the tick); off, the system's defaults.
pub fn apply_power_optout(on: bool) {
    use windows_sys::Win32::Media::{timeBeginPeriod, timeEndPeriod};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, ProcessPowerThrottling, SetProcessInformation, PROCESS_POWER_THROTTLING_CURRENT_VERSION, PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION, PROCESS_POWER_THROTTLING_STATE};
    // Controlled with the state bits clear: throttling off. Not controlled: the system decides.
    let control = |mask: u32| {
        let state = PROCESS_POWER_THROTTLING_STATE { Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION, ControlMask: mask, StateMask: 0 };
        unsafe { SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &state as *const _ as *const core::ffi::c_void, std::mem::size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32) != 0 }
    };
    // (Windows 10 doesn't know the second, whose rule it doesn't have either, and refuses the call as a whole: a tester's log, 2026-12-28.)
    let set = if on { control(PROCESS_POWER_THROTTLING_EXECUTION_SPEED | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION) || control(PROCESS_POWER_THROTTLING_EXECUTION_SPEED) } else { control(0) };
    let held = TIMER_PERIOD_HELD.load(Ordering::Relaxed);
    let timer = if on && !held {
        let ok = unsafe { timeBeginPeriod(1) } == 0;
        TIMER_PERIOD_HELD.store(ok, Ordering::Relaxed);
        ok
    } else if !on && held {
        unsafe { timeEndPeriod(1) };
        TIMER_PERIOD_HELD.store(false, Ordering::Relaxed);
        true
    } else {
        true
    };
    crate::info!(
        "power throttling {} and timer resolution {} (`tune power_optout` {}){}",
        if on { "opted out" } else { "left to the system" },
        if on { "1 ms" } else { "the system's" },
        on as u8,
        if set && timer { "" } else { "; a call failed" }
    );
}

/// Runs guest code `entry(a0, a1)` on the current (already entered) thread.
/// Returns when the function returns or the thread calls pthread_exit.
pub fn run_entry(t: &'static GuestThread, entry: u64, a0: u64, a1: u64) -> u64 {
    unsafe { ds_guest_thread_call(entry, a0, a1, t.saved_rsp.as_ptr()) }
}

/// Terminates the current guest thread with `value` (pthread_exit semantics).
pub fn exit_current(value: u64) -> ! {
    let t = current().expect("pthread_exit on a non-guest thread");
    run_key_destructors(t);
    crate::hle::libs::fiber::leave_fibers();
    let rsp = t.saved_rsp.load(Ordering::SeqCst);
    unsafe { ds_guest_thread_exit(rsp, value) }
}

fn finish(t: &'static GuestThread, value: u64) {
    t.exit_ms.store(crate::log::elapsed_ms() as u64, Ordering::SeqCst);
    *t.exited.lock() = Some(value);
    t.exit_cv.notify_all();
    crate::debug!("thread '{}' exited with {:#x}", t.name(), value);
}

pub fn run_key_destructors(t: &'static GuestThread) {
    // POSIX: up to PTHREAD_DESTRUCTOR_ITERATIONS rounds.
    for _ in 0..4 {
        let mut any = false;
        for key in 0..PTHREAD_KEYS_MAX {
            let val = {
                let mut s = t.specific.lock();
                std::mem::replace(&mut s[key], 0)
            };
            if val == 0 {
                continue;
            }
            if let Some(dtor) = crate::hle::kernel::pthread::key_destructor(key) {
                any = true;
                unsafe {
                    crate::hle::call_guest(dtor, &[val]);
                }
            }
        }
        if !any {
            break;
        }
    }
}

/// A thread of the game's that has little to do each time, but whose late work is heard, goes before the others: the one the game gives the console's highest priority (256, all others have 700), which orders the
/// next pieces of sound (`sound`), and the two that make a film's sound (the console has a processor for each); those that read the sounds from the disk go before the picture's work.
fn first(t: &GuestThread) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_TIME_CRITICAL};
    let name = t.name();
    let p = match name.as_str() {
        _ if t.priority.load(Ordering::Relaxed) <= 256 => THREAD_PRIORITY_TIME_CRITICAL,
        "Bink Snd" | "RADSS Thread" => THREAD_PRIORITY_TIME_CRITICAL,
        "snd_stream_parsing_thread" | "snd_stream_reader_thread" => THREAD_PRIORITY_ABOVE_NORMAL,
        _ => return,
    };
    // SAFETY: this thread's own priority.
    unsafe { SetThreadPriority(GetCurrentThread(), p) };
    crate::info!("thread '{name}' goes before the others ({p})");
}

/// How far the renderer's threads (`on_a_frame`) go before the others: 0 not at all, 1 above normal, 2 highest.
pub static FRAME_PRIORITY: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(1);

/// The calling thread, one of the renderer's, does what every frame waits for: it goes before the engine's thirteen job workers, which poll for work and fill a processor of eight threads by themselves.
/// (As on 8 threads in 1-1, 2026-12-28: 64 frames a second where there were 60, and 72 with four threads to record instead of two. The engine's main and render thread before the workers too made the late
/// frames later, 38 ms and not 24 for one in a hundred, and five threads to record were slower than four.)
pub fn on_a_frame() {
    thread_local!(static APPLIED: std::cell::Cell<i32> = const { std::cell::Cell::new(0) });
    let p = FRAME_PRIORITY.load(Ordering::Relaxed);
    if APPLIED.get() != p {
        APPLIED.set(p);
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
        // SAFETY: this thread's own priority (THREAD_PRIORITY_NORMAL 0, ABOVE_NORMAL 1, HIGHEST 2).
        unsafe { SetThreadPriority(GetCurrentThread(), p) };
    }
}

/// Raises the calling thread (a sampler) above every thread it samples: at a lower priority
/// than the front end's threads (above normal, `gpu::prio`) it ran only when one of them
/// blocked, so its samples found them idle far more often than they were (2026-11-15: the
/// graphics workers sampled 22% busy while their thread cycles were 98% in their runs).
pub fn sampler_priority() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_TIME_CRITICAL};
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL) };
}

/// Creates a host thread whose whole stack is committed up front. PS4 code does
/// not probe the stack, so lazily grown (guard-page) Windows stacks would fault
/// when a large frame is touched below the guard page.
/// Sleeps about `d` on a high-resolution waitable timer the calling thread
/// keeps (std's `thread::sleep` creates and closes one per call: in the
/// command processors' 100 us polling sleeps that was ~4.5% of the compute
/// queues' busy samples in `ZwClose` alone, run 20261014-161648). Falls back
/// to `thread::sleep` when the timer cannot be made.
pub fn short_sleep(d: std::time::Duration) {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Threading::{CreateWaitableTimerExW, SetWaitableTimer, WaitForSingleObject, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, INFINITE, TIMER_ALL_ACCESS};
    struct Timer(HANDLE);
    impl Drop for Timer {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CloseHandle(self.0) };
            }
        }
    }
    thread_local! {
        static TIMER: Timer = Timer(unsafe { CreateWaitableTimerExW(std::ptr::null(), std::ptr::null(), CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS) });
    }
    // Zero: yield as std's sleep does (Sleep(0)).
    if d.is_zero() || crate::host::tune::timer_sleep() == 0 {
        std::thread::sleep(d);
        return;
    }
    // Relative due time in 100 ns units (negative), at least one unit.
    let due = -((d.as_nanos() / 100).clamp(1, i64::MAX as u128) as i64);
    let slept = TIMER
        .try_with(|t| !t.0.is_null() && unsafe { SetWaitableTimer(t.0, &due, 0, None, std::ptr::null(), 0) } != 0 && unsafe { WaitForSingleObject(t.0, INFINITE) } == 0)
        .unwrap_or(false);
    if !slept {
        std::thread::sleep(d);
    }
}

/// An event a waiting thread can be woken with before its time (`sleep_or_wake`): auto-reset,
/// kept for the process's life.
pub struct Waker(isize);

impl Waker {
    pub fn new() -> Waker {
        use windows_sys::Win32::System::Threading::CreateEventW;
        Waker(unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) } as isize)
    }

    /// Ends the waiting thread's sleep (or its next one).
    pub fn wake(&self) {
        if self.0 != 0 {
            unsafe { windows_sys::Win32::System::Threading::SetEvent(self.0 as _) };
        }
    }
}

/// Sleeps about `d` on the calling thread's high-resolution timer as `short_sleep` does, or
/// until `waker` is woken; true when woken. (Without the timer or the event: `short_sleep`.)
pub fn sleep_or_wake(d: std::time::Duration, waker: &Waker) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Threading::{CancelWaitableTimer, CreateWaitableTimerExW, SetWaitableTimer, WaitForMultipleObjects, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, INFINITE, TIMER_ALL_ACCESS};
    struct Timer(HANDLE);
    impl Drop for Timer {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CloseHandle(self.0) };
            }
        }
    }
    thread_local! {
        static TIMER: Timer = Timer(unsafe { CreateWaitableTimerExW(std::ptr::null(), std::ptr::null(), CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS) });
    }
    if waker.0 == 0 || d.is_zero() {
        short_sleep(d);
        return false;
    }
    let due = -((d.as_nanos() / 100).clamp(1, i64::MAX as u128) as i64);
    let r = TIMER.try_with(|t| {
        if t.0.is_null() || unsafe { SetWaitableTimer(t.0, &due, 0, None, std::ptr::null(), 0) } == 0 {
            return None;
        }
        let handles = [waker.0 as HANDLE, t.0];
        let r = unsafe { WaitForMultipleObjects(2, handles.as_ptr(), 0, INFINITE) };
        if r == 0 {
            unsafe { CancelWaitableTimer(t.0) };
        }
        Some(r == 0)
    });
    match r {
        Ok(Some(woken)) => woken,
        _ => {
            short_sleep(d);
            false
        }
    }
}

pub fn spawn_host(name: &str, stack_size: usize, f: Box<dyn FnOnce() + Send>) -> std::io::Result<()> {
    use windows_sys::Win32::System::Threading::{CreateThread, SetThreadDescription};
    unsafe extern "system" fn proc_(param: *mut std::ffi::c_void) -> u32 {
        let f = unsafe { Box::from_raw(param as *mut Box<dyn FnOnce() + Send>) };
        f();
        0
    }
    let stack = (stack_size + 0xFFFF) & !0xFFFF;
    let param = Box::into_raw(Box::new(f)) as *mut std::ffi::c_void;
    let mut tid = 0u32;
    let h = unsafe { CreateThread(std::ptr::null(), stack, Some(proc_), param, 0, &mut tid) };
    if h.is_null() {
        drop(unsafe { Box::from_raw(param as *mut Box<dyn FnOnce() + Send>) });
        return Err(std::io::Error::last_os_error());
    }
    let wname: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
    unsafe {
        SetThreadDescription(h, wname.as_ptr());
        windows_sys::Win32::Foundation::CloseHandle(h);
    }
    Ok(())
}

/// Starts a host thread that runs a guest thread function.
pub fn spawn(t: &'static GuestThread) -> std::io::Result<()> {
    let host_stack = (t.stack_size as usize).max(256 << 10) + (1 << 20);
    spawn_host(
        &t.name(),
        host_stack,
        Box::new(move || {
            enter(t);
            first(t);
            crate::debug!("thread '{}' start entry={:#x} arg={:#x}", t.name(), t.entry, t.arg);
            let v = run_entry(t, t.entry, t.arg, 0);
            run_key_destructors(t);
            finish(t, v);
        }),
    )
}

pub fn join(t: &'static GuestThread) -> u64 {
    let mut g = t.exited.lock();
    let _w = if g.is_none() { Some(waiting("join", t.handle(), Some(|h| format!("thread {}", unsafe { &*(h as *const GuestThread) }.name())))) } else { None };
    while g.is_none() {
        t.exit_cv.wait(&mut g);
    }
    g.unwrap()
}
