//! What the launcher asks of the system: the graphics card the game would use (the runtime's own choice: the last discrete Vulkan device with graphics and compute, else the first) with its video
//! memory and driver, the memory and the processor; the programs it starts and those that run; room on a disk. Windows' own ways are the ones tried; the others are written for later.

use ash::vk;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::time::Duration;

#[derive(Clone, Debug, Default)]
pub struct Gpu {
    pub name: String,
    /// Shown to the player (NVIDIA's numbering on NVIDIA cards).
    pub driver_text: String,
    pub vendor: u32,
    /// Device-local memory in bytes.
    pub vram: u64,
    pub api: u32,
    /// VK_KHR_fragment_shader_barycentric with its feature (the game's shaders use it).
    pub barycentric: bool,
    /// Geometry shaders (the game's stand-in without barycentrics).
    pub geometry: bool,
}

pub const VENDOR_NVIDIA: u32 = 0x10DE;
pub const VENDOR_AMD: u32 = 0x1002;
pub const VENDOR_INTEL: u32 = 0x8086;

fn driver_text(vendor: u32, v: u32) -> String {
    if vendor == VENDOR_NVIDIA {
        format!("{}.{:02}", (v >> 22) & 0x3FF, (v >> 14) & 0xFF)
    } else if vendor == VENDOR_INTEL {
        format!("{}.{}", v >> 14, v & 0x3FFF)
    } else {
        format!("{}.{}.{}", vk::api_version_major(v), vk::api_version_minor(v), vk::api_version_patch(v))
    }
}

/// The graphics card the game would use, read once (it makes a Vulkan instance). Err: what the system said, for the log.
pub fn gpu() -> Result<Gpu, String> {
    static GPU: std::sync::OnceLock<Result<Gpu, String>> = std::sync::OnceLock::new();
    GPU.get_or_init(gpu_query).clone()
}

fn gpu_query() -> Result<Gpu, String> {
    unsafe {
        let entry = ash::Entry::load().map_err(|_| "no Vulkan".to_string())?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).map_err(|e| format!("Vulkan did not start, {e}"))?;
        let mut chosen: Option<Gpu> = None;
        for pd in instance.enumerate_physical_devices().unwrap_or_default() {
            let p = instance.get_physical_device_properties(pd);
            let qfs = instance.get_physical_device_queue_family_properties(pd);
            if !qfs.iter().any(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)) {
                continue;
            }
            let discrete = p.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
            if chosen.is_none() || discrete {
                let m = instance.get_physical_device_memory_properties(pd);
                let vram = m.memory_heaps[..m.memory_heap_count as usize].iter().filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).map(|h| h.size).max().unwrap_or(0);
                // (`DS_SIM_VRAM_MIB=<n>`, a test of a smaller card, as the game reads it: the card
                // shown with that much.)
                let vram = std::env::var("DS_SIM_VRAM_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&m| m >= 512).map_or(vram, |m| vram.min(m << 20));
                let has_ext = instance.enumerate_device_extension_properties(pd).unwrap_or_default().iter().any(|e| std::ffi::CStr::from_ptr(e.extension_name.as_ptr()) == ash::khr::fragment_shader_barycentric::NAME);
                let barycentric = has_ext && {
                    let mut b = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
                    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut b);
                    instance.get_physical_device_features2(pd, &mut f2);
                    b.fragment_shader_barycentric != 0
                };
                let geometry = instance.get_physical_device_features(pd).geometry_shader != 0;
                chosen = Some(Gpu {
                    name: std::ffi::CStr::from_ptr(p.device_name.as_ptr()).to_string_lossy().into_owned(),
                    driver_text: driver_text(p.vendor_id, p.driver_version),
                    vendor: p.vendor_id,
                    vram,
                    api: p.api_version,
                    barycentric,
                    geometry,
                });
            }
        }
        instance.destroy_instance(None);
        chosen.ok_or_else(|| "no card with Vulkan".to_string())
    }
}

/// The installed memory in bytes (`DS_SIM_MEMORY_GB=<n>`, a test: that much). 0: not known.
pub fn memory() -> u64 {
    if let Some(gb) = std::env::var("DS_SIM_MEMORY_GB").ok().and_then(|v| v.parse::<f64>().ok()) {
        return (gb * (1u64 << 30) as f64) as u64;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // SAFETY: a record of the size it says it has.
        unsafe {
            let mut m: MEMORYSTATUSEX = std::mem::zeroed();
            m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
            if GlobalMemoryStatusEx(&mut m) == 0 { 0 } else { m.ullTotalPhys }
        }
    }
    #[cfg(target_os = "linux")]
    {
        let t = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        t.lines().find_map(|l| l.strip_prefix("MemTotal:")?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()).map_or(0, |k| k << 10)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    said("sysctl", &["-n", "hw.memsize"]).and_then(|t| t.trim().parse().ok()).unwrap_or(0)
}

/// The logical processors (`DS_SIM_THREADS=<n>`, a test: that many).
pub fn threads() -> usize {
    if let Some(n) = std::env::var("DS_SIM_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0) {
        return n;
    }
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
}

/// What a program of the system's writes.
#[cfg(not(windows))]
fn said(program: &str, args: &[&str]) -> Option<String> {
    let o = Command::new(program).args(args).output().ok()?;
    o.status.success().then(|| String::from_utf8_lossy(&o.stdout).into_owned())
}

/// A program started to work without a window: below the others, and gone with the launcher however that ends.
pub fn spawn_quiet(cmd: &mut Command) -> std::io::Result<Child> {
    #[cfg(windows)]
    {
        const NO_WINDOW: u32 = 0x0800_0000;
        const BELOW_NORMAL: u32 = 0x0000_4000;
        system::spawn_in_job(cmd, NO_WINDOW | BELOW_NORMAL)
    }
    #[cfg(not(windows))]
    cmd.spawn()
}
/// Ends all of those that still run, and waits a little for it.
pub fn end_quiet() {
    #[cfg(windows)]
    system::end_job(3000);
}

/// Lets that program's window come to the front, which only the one in front may do.
pub fn let_in_front(pid: u32) {
    #[cfg(windows)]
    // SAFETY: a number.
    unsafe {
        windows_sys::Win32::UI::WindowsAndMessaging::AllowSetForegroundWindow(pid)
    };
    #[cfg(not(windows))]
    let _ = pid;
}

/// Keeps the PC from sleeping while something long runs (`on`), or lets it again. (Said on the window's thread: it holds as long as that one says so.)
pub fn keep_awake(on: bool) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Power::{ES_CONTINUOUS, ES_SYSTEM_REQUIRED, SetThreadExecutionState};
        // SAFETY: two bits for this thread.
        unsafe { SetThreadExecutionState(if on { ES_CONTINUOUS | ES_SYSTEM_REQUIRED } else { ES_CONTINUOUS }) };
    }
    #[cfg(not(windows))]
    let _ = on;
}

/// Whether process `pid` runs and is the game: a running marker left by a session that crashed can name a process id the system gave another program since (the release review of 2026-11-20).
pub fn game_runs(pid: u32) -> bool {
    let Some(p) = program_of(pid) else { return false };
    let name = p.file_stem().map(|n| n.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    matches!(name.as_str(), "regaliant" | "dsport" | "dsnative")
}
/// The program file of a process that runs.
fn program_of(pid: u32) -> Option<PathBuf> {
    #[cfg(windows)]
    return system::program_of(pid);
    #[cfg(target_os = "linux")]
    return std::fs::read_link(format!("/proc/{pid}/exe")).ok();
    #[cfg(not(any(windows, target_os = "linux")))]
    return said("ps", &["-p", &pid.to_string(), "-o", "comm="]).map(|t| PathBuf::from(t.trim())).filter(|p| !p.as_os_str().is_empty());
}
/// Waits until a process has ended: its exit code, 0 where that isn't known.
pub fn wait_for(pid: u32) -> u32 {
    #[cfg(windows)]
    return system::wait_for(pid);
    #[cfg(not(windows))]
    {
        while program_of(pid).is_some() {
            std::thread::sleep(Duration::from_millis(500));
        }
        0
    }
}
/// The game runs from this folder, started by whomever (the launcher's own quiet work doesn't count).
pub fn game_in(dir: &Path) -> bool {
    #[cfg(windows)]
    {
        // (Its own work is told by the job it is in. A process that begins or ends at this very moment is there already, or still, and not in the job: until 0.3.2 the launcher took its own question about the
        // shaders for the game behind a download, and Update had to be pressed twice. So the game is what is there for longer and never was in the job.)
        let mut games: Option<Vec<u32>> = None;
        for look in 0..4 {
            if look > 0 {
                std::thread::sleep(Duration::from_millis(120));
            }
            let mut own = system::job_processes();
            let there = system::processes_in(dir);
            own.extend(system::job_processes());
            let now: Vec<u32> = there.iter().filter(|(pid, n)| n.eq_ignore_ascii_case(dsconfig::paths::GAME_EXE) && !own.contains(pid)).map(|p| p.0).collect();
            let kept: Vec<u32> = games.map_or(now.clone(), |g| g.into_iter().filter(|p| now.contains(p)).collect());
            if kept.is_empty() {
                return false;
            }
            games = Some(kept);
        }
        true
    }
    #[cfg(target_os = "linux")]
    {
        let game = dsconfig::paths::game_exe_in(dir);
        std::fs::read_dir("/proc").into_iter().flatten().flatten().any(|e| std::fs::read_link(e.path().join("exe")).is_ok_and(|p| p == game))
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let game = dsconfig::paths::game_exe_in(dir).to_string_lossy().into_owned();
        said("ps", &["-axo", "comm="]).is_some_and(|t| t.lines().any(|l| l.trim() == game))
    }
}

/// Free room on the disk that holds `p` (bytes), if known. (`DS_SIM_FREE_GB=<n>`, a test: that much.)
pub fn free_space(p: &Path) -> Option<u64> {
    if let Some(gb) = std::env::var("DS_SIM_FREE_GB").ok().and_then(|v| v.parse::<f64>().ok()) {
        return Some((gb * (1u64 << 30) as f64) as u64);
    }
    let mut dir = p.to_path_buf();
    while !dir.is_dir() {
        dir = dir.parent()?.to_path_buf();
    }
    #[cfg(windows)]
    {
        let (w, mut free) = (wide(&dir.display().to_string()), 0u64);
        // SAFETY: a text ending in 0, and a number to write to.
        (unsafe { windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(w.as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut()) } != 0).then_some(free)
    }
    #[cfg(not(windows))]
    said("df", &["-Pk", dir.to_str()?])?.lines().nth(1)?.split_whitespace().nth(3)?.parse::<u64>().ok().map(|k| k << 10)
}

/// Bytes as GB with one decimal.
pub fn gb(b: u64) -> String {
    format!("{:.1} GB", b as f64 / (1u64 << 30) as f64)
}

/// A folder of the player's own that the system has a name for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Known {
    Documents,
    SavedGames,
    Desktop,
    /// The menu programs are started from.
    Programs,
}
pub fn known(k: Known) -> Option<PathBuf> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Com::CoTaskMemFree;
        use windows_sys::Win32::UI::Shell::{FOLDERID_Desktop, FOLDERID_Documents, FOLDERID_Programs, FOLDERID_SavedGames, SHGetKnownFolderPath};
        let id = match k { Known::Documents => FOLDERID_Documents, Known::SavedGames => FOLDERID_SavedGames, Known::Desktop => FOLDERID_Desktop, Known::Programs => FOLDERID_Programs };
        let mut p: *mut u16 = std::ptr::null_mut();
        // SAFETY: the system's own string, read and given back.
        unsafe {
            let ok = SHGetKnownFolderPath(&id, 0, std::ptr::null_mut(), &mut p) == 0 && !p.is_null();
            let path = ok.then(|| {
                let n = (0..).take_while(|&i| *p.add(i) != 0).count();
                PathBuf::from(String::from_utf16_lossy(std::slice::from_raw_parts(p, n)))
            });
            CoTaskMemFree(p as *const _);
            path
        }
    }
    #[cfg(not(windows))]
    {
        let home = std::env::var_os("HOME").map(PathBuf::from)?;
        let of = |name: &str| std::env::var_os(name).map(PathBuf::from);
        Some(match k {
            Known::Documents => of("XDG_DOCUMENTS_DIR").unwrap_or_else(|| home.join("Documents")),
            Known::SavedGames => return None,
            Known::Desktop => of("XDG_DESKTOP_DIR").unwrap_or_else(|| home.join("Desktop")),
            Known::Programs => of("XDG_DATA_HOME").unwrap_or_else(|| home.join(".local").join("share")).join("applications"),
        })
    }
}

/// What a launcher an update started gives the one that started it: "I am up". On Windows a named event, which every launcher since 0.1.9 knows; elsewhere a file.
pub struct Signal {
    #[cfg(windows)]
    event: windows_sys::Win32::Foundation::HANDLE,
    #[cfg(not(windows))]
    file: PathBuf,
}
impl Signal {
    #[cfg(windows)]
    fn name(pid: u32) -> Vec<u16> {
        wide(&format!("Local\\RegaliantUpdateReady-{pid}"))
    }
    #[cfg(not(windows))]
    fn at(pid: u32, folder: &Path) -> PathBuf {
        folder.join(format!("up-{pid}"))
    }
    /// The one that waits makes it (`pid`: its own).
    pub fn new(pid: u32, folder: &Path) -> Result<Signal, String> {
        #[cfg(windows)]
        {
            let _ = folder;
            // SAFETY: a name ending in 0; the handle is this one's until it is dropped.
            let event = unsafe { windows_sys::Win32::System::Threading::CreateEventW(std::ptr::null(), 1, 0, Self::name(pid).as_ptr()) };
            if event.is_null() { Err(std::io::Error::last_os_error().to_string()) } else { Ok(Signal { event }) }
        }
        #[cfg(not(windows))]
        {
            let file = Self::at(pid, folder);
            let _ = std::fs::remove_file(&file);
            Ok(Signal { file })
        }
    }
    /// Waits for it so long.
    pub fn given(&self, wait: Duration) -> bool {
        #[cfg(windows)]
        // SAFETY: the event made above.
        return unsafe { windows_sys::Win32::System::Threading::WaitForSingleObject(self.event, wait.as_millis() as u32) } == windows_sys::Win32::Foundation::WAIT_OBJECT_0;
        #[cfg(not(windows))]
        {
            std::thread::sleep(wait);
            self.file.exists()
        }
    }
    /// The one that has come up gives it to the one that waits (`pid`: that one's).
    pub fn give(pid: u32, folder: &Path) {
        #[cfg(windows)]
        {
            use windows_sys::Win32::Foundation::CloseHandle;
            use windows_sys::Win32::System::Threading::{EVENT_MODIFY_STATE, OpenEventW, SetEvent};
            let _ = folder;
            // SAFETY: a name ending in 0; the handle is closed again.
            unsafe {
                let e = OpenEventW(EVENT_MODIFY_STATE, 0, Self::name(pid).as_ptr());
                if !e.is_null() {
                    SetEvent(e);
                    CloseHandle(e);
                }
            }
        }
        #[cfg(not(windows))]
        let _ = std::fs::write(Self::at(pid, folder), "");
    }
}
#[cfg(windows)]
impl Drop for Signal {
    fn drop(&mut self) {
        // SAFETY: its own handle, once.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(self.event) };
    }
}

/// The devices that play sound now: the system's own name for each, which the game keeps (`audio-device.txt`), and the one people read. (As the runtime lists them, `audio::output_devices`.)
pub fn audio_devices() -> Vec<(String, String)> {
    // (The system's objects for it want a thread of their own kind.)
    #[cfg(windows)]
    let mut l = std::thread::spawn(|| system::audio_devices().unwrap_or_default()).join().unwrap_or_default();
    #[cfg(not(windows))]
    let mut l: Vec<(String, String)> = Vec::new();
    l.sort_by(|a, b| a.1.cmp(&b.1));
    l
}

/// A time as the port's files are named by it (`YYYYMMDD-HHMMSS`, UTC), as the player's clock had it.
pub fn local(stamp: &str) -> String {
    let n = |a: usize, b: usize| stamp.get(a..b).and_then(|t| t.parse::<u16>().ok());
    let (Some(y), Some(mo), Some(d), Some(h), Some(mi)) = (n(0, 4), n(4, 6), n(6, 8), n(9, 11), n(11, 13)) else { return stamp.to_string() };
    #[cfg(windows)]
    let (y, mo, d, h, mi) = {
        use windows_sys::Win32::Foundation::SYSTEMTIME;
        use windows_sys::Win32::System::Time::SystemTimeToTzSpecificLocalTime;
        let utc = SYSTEMTIME { wYear: y, wMonth: mo, wDay: d, wHour: h, wMinute: mi, ..Default::default() };
        let mut t = utc;
        // SAFETY: two times of the system's own form.
        if unsafe { SystemTimeToTzSpecificLocalTime(std::ptr::null(), &utc, &mut t) } == 0 { (y, mo, d, h, mi) } else { (t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute) }
    };
    format!("{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}")
}

/// Another launcher that is open already comes to the front. Whether there is one. (Windows: found by its window's class, which all launchers since 0.1.0 have.)
pub fn show_other(class: &str) -> bool {
    #[cfg(windows)]
    {
        use windows_sys::Win32::UI::WindowsAndMessaging::{FindWindowW, SW_RESTORE, SetForegroundWindow, ShowWindow};
        // SAFETY: a name ending in 0; another program's window, asked to show itself.
        unsafe {
            let w = FindWindowW(wide(class).as_ptr(), std::ptr::null());
            if !w.is_null() {
                ShowWindow(w, SW_RESTORE);
                SetForegroundWindow(w);
            }
            !w.is_null()
        }
    }
    #[cfg(not(windows))]
    {
        let _ = class;
        false
    }
}

#[cfg(windows)]
pub fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

#[cfg(windows)]
mod system {
    use super::*;

    /// The launcher's job for the shader preparation's steps (created at the first): it ends its
    /// processes when the launcher ends, however it ends (a launcher that crashed or was ended had
    /// left a hidden step running for hours, holding the game's data folder: the review of
    /// 2026-11-20). The launcher itself and the game started by Play are not in it.
    static JOB: std::sync::OnceLock<isize> = std::sync::OnceLock::new();

    fn job() -> Option<windows_sys::Win32::Foundation::HANDLE> {
        use windows_sys::Win32::System::JobObjects::{CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE};
        let h = *JOB.get_or_init(|| unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return 0;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if SetInformationJobObject(job, JobObjectExtendedLimitInformation, &info as *const _ as *const std::ffi::c_void, std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32) == 0 {
                return 0;
            }
            job as isize
        });
        (h != 0).then_some(h as windows_sys::Win32::Foundation::HANDLE)
    }

    /// The processes in the launcher's job now (the preparation's steps and their hosted games; the
    /// launcher and Play's game are not in it): after a step's host ended, any left are that step's,
    /// e.g. a game process the graphics driver holds, which Windows cannot end until a restart.
    pub fn job_processes() -> Vec<u32> {
        use windows_sys::Win32::System::JobObjects::{JobObjectBasicProcessIdList, QueryInformationJobObject};
        let Some(j) = job() else { return Vec::new() };
        // (JOBOBJECT_BASIC_PROCESS_ID_LIST: two u32 counts, then the ids as pointer-sized words.)
        let mut buf = vec![0usize; 1 + 256];
        let mut ret = 0u32;
        let ok = unsafe { QueryInformationJobObject(j, JobObjectBasicProcessIdList, buf.as_mut_ptr() as *mut std::ffi::c_void, (buf.len() * std::mem::size_of::<usize>()) as u32, &mut ret) };
        if ok == 0 {
            return Vec::new();
        }
        let n = ((buf[0] as u64 >> 32) as usize).min(256);
        buf[1..1 + n].iter().map(|&p| p as u32).collect()
    }

    /// Ends every process in the launcher's job now and waits up to `wait_ms` for them to end.
    pub fn end_job(wait_ms: u32) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::{OpenProcess, WaitForSingleObject, PROCESS_SYNCHRONIZE};
        let pids = job_processes();
        let Some(j) = job() else { return };
        if pids.is_empty() {
            return;
        }
        unsafe { windows_sys::Win32::System::JobObjects::TerminateJobObject(j, 1) };
        let t = std::time::Instant::now();
        for &pid in &pids {
            let left = (wait_ms as u128).saturating_sub(t.elapsed().as_millis()) as u32;
            unsafe {
                let h = OpenProcess(PROCESS_SYNCHRONIZE, 0, pid);
                if !h.is_null() {
                    WaitForSingleObject(h, left);
                    CloseHandle(h);
                }
            }
        }
    }

    /// Starts `cmd` (its creation flags given, `CREATE_SUSPENDED` added here) in the launcher's job,
    /// then lets it run: its own processes (the hosted game) are in the job from their start.
    pub fn spawn_in_job(cmd: &mut std::process::Command, flags: u32) -> std::io::Result<std::process::Child> {
        use std::os::windows::io::AsRawHandle;
        use std::os::windows::process::CommandExt;
        const CREATE_SUSPENDED: u32 = 0x0000_0004;
        let mut child = cmd.creation_flags(flags | CREATE_SUSPENDED).spawn()?;
        if let Some(j) = job() {
            unsafe { windows_sys::Win32::System::JobObjects::AssignProcessToJobObject(j, child.as_raw_handle() as windows_sys::Win32::Foundation::HANDLE) };
        }
        if resume_threads(child.id()) == 0 {
            let _ = child.kill();
            return Err(std::io::Error::other("its process could not be resumed"));
        }
        Ok(child)
    }

    /// Resumes the threads of process `pid` (a process created suspended has one); how many.
    fn resume_threads(pid: u32) -> u32 {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD, THREADENTRY32};
        use windows_sys::Win32::System::Threading::{OpenThread, ResumeThread, THREAD_SUSPEND_RESUME};
        let mut n = 0;
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if snap == INVALID_HANDLE_VALUE {
                return 0;
            }
            let mut te: THREADENTRY32 = std::mem::zeroed();
            te.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
            let mut ok = Thread32First(snap, &mut te) != 0;
            while ok {
                if te.th32OwnerProcessID == pid {
                    let t = OpenThread(THREAD_SUSPEND_RESUME, 0, te.th32ThreadID);
                    if !t.is_null() {
                        if ResumeThread(t) != u32::MAX {
                            n += 1;
                        }
                        CloseHandle(t);
                    }
                }
                ok = Thread32Next(snap, &mut te) != 0;
            }
            CloseHandle(snap);
        }
        n
    }

    /// The program file of a process that runs.
    pub fn program_of(pid: u32) -> Option<PathBuf> {
        use windows_sys::Win32::Foundation::{CloseHandle, STILL_ACTIVE};
        use windows_sys::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW};
        // SAFETY: a handle for asking only, closed again; a name's room and its length.
        unsafe {
            let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h.is_null() {
                return None;
            }
            let (mut code, mut buf, mut n) = (0u32, [0u16; 1024], 1024u32);
            let runs = GetExitCodeProcess(h, &mut code) != 0 && code == STILL_ACTIVE as u32 && QueryFullProcessImageNameW(h, PROCESS_NAME_WIN32, buf.as_mut_ptr(), &mut n) != 0;
            CloseHandle(h);
            runs.then(|| PathBuf::from(String::from_utf16_lossy(&buf[..n as usize])))
        }
    }

    pub fn wait_for(pid: u32) -> u32 {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::{GetExitCodeProcess, INFINITE, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE, WaitForSingleObject};
        // SAFETY: a handle for waiting and asking, closed again.
        unsafe {
            let h = OpenProcess(PROCESS_SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h.is_null() {
                return 0;
            }
            WaitForSingleObject(h, INFINITE);
            let mut code = 0u32;
            GetExitCodeProcess(h, &mut code);
            CloseHandle(h);
            code
        }
    }

    /// The processes (other than this one) whose program file is in `dir`, with their file names: a
    /// game started without the launcher keeps its program files in use.
    pub fn processes_in(dir: &std::path::Path) -> Vec<(u32, String)> {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW, TH32CS_SNAPPROCESS};
        use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW};
        let want = dir.to_string_lossy().trim_end_matches('\\').to_ascii_lowercase();
        let me = std::process::id();
        let mut out = Vec::new();
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if snap == INVALID_HANDLE_VALUE {
                return out;
            }
            let mut pe: PROCESSENTRY32W = std::mem::zeroed();
            pe.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
            let mut ok = Process32FirstW(snap, &mut pe) != 0;
            while ok {
                if pe.th32ProcessID != me && pe.th32ProcessID != 0 {
                    let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pe.th32ProcessID);
                    if !h.is_null() {
                        let mut buf = [0u16; 1024];
                        let mut n = buf.len() as u32;
                        if QueryFullProcessImageNameW(h, PROCESS_NAME_WIN32, buf.as_mut_ptr(), &mut n) != 0 {
                            let path = String::from_utf16_lossy(&buf[..n as usize]);
                            if let Some((d, name)) = path.rsplit_once('\\') {
                                if d.to_ascii_lowercase() == want {
                                    out.push((pe.th32ProcessID, name.to_string()));
                                }
                            }
                        }
                        CloseHandle(h);
                    }
                }
                ok = Process32NextW(snap, &mut pe) != 0;
            }
            CloseHandle(snap);
        }
        out
    }

    /// The active render endpoints.
    pub fn audio_devices() -> windows::core::Result<Vec<(String, String)>> {
        use windows::Win32::Foundation::PROPERTYKEY;
        use windows::Win32::Media::Audio::{DEVICE_STATE_ACTIVE, IMMDeviceEnumerator, MMDeviceEnumerator, eRender};
        use windows::Win32::System::Com::StructuredStorage::PropVariantClear;
        use windows::Win32::System::Com::{CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree, STGM_READ};
        use windows::Win32::System::Variant::VT_LPWSTR;
        // (PKEY_Device_FriendlyName.)
        const FRIENDLY_NAME: PROPERTYKEY = PROPERTYKEY { fmtid: windows::core::GUID::from_u128(0xa45c254e_df1c_4efd_8020_67d146a850e0), pid: 14 };
        // SAFETY: COM on this thread, which ends with it; the system's own texts, read and given back.
        unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
            let all: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
            let col = all.EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE)?;
            let mut out = Vec::new();
            for i in 0..col.GetCount()? {
                let Ok(d) = col.Item(i) else { continue };
                let Ok(raw) = d.GetId() else { continue };
                let id = raw.to_string().unwrap_or_default();
                CoTaskMemFree(Some(raw.0 as *const _));
                let mut name = String::new();
                if let Ok(mut v) = d.OpenPropertyStore(STGM_READ).and_then(|s| s.GetValue(&FRIENDLY_NAME)) {
                    if v.Anonymous.Anonymous.vt == VT_LPWSTR {
                        name = v.Anonymous.Anonymous.Anonymous.pwszVal.to_string().unwrap_or_default();
                    }
                    let _ = PropVariantClear(&mut v);
                }
                if !id.is_empty() {
                    out.push((id, if name.is_empty() { format!("{}", i + 1) } else { name }));
                }
            }
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_the_system_says() {
        // This very test: it runs, from its own folder, and isn't the game.
        let me = std::env::current_exe().unwrap();
        assert_eq!(program_of(std::process::id()).map(|p| p.file_name().map(|n| n.to_ascii_lowercase())), Some(me.file_name().map(|n| n.to_ascii_lowercase())));
        assert!(!game_runs(std::process::id()) && !game_in(me.parent().unwrap()));
        assert!(memory() > 1 << 30 && threads() > 0 && free_space(&me).is_some_and(|f| f > 0));
        assert_eq!((local("20261224-120000").len(), local("nonsense").as_str()), (16, "nonsense"));
    }

    /// The launcher's own question to the game's program is never the game, at whatever moment it is looked for; one somebody started is.
    #[cfg(windows)]
    #[test]
    fn its_own_quiet_work_is_not_the_game() {
        let d = std::env::temp_dir().join(format!("regaliant-quiet-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let exe = d.join(dsconfig::paths::GAME_EXE);
        std::fs::copy(Path::new(&std::env::var("SystemRoot").unwrap()).join("System32").join("where.exe"), &exe).unwrap();
        let quiet = |c: &mut Command| -> Child { c.arg("nothing").stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()); spawn_quiet(c).unwrap() };
        let done = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| while !done.load(std::sync::atomic::Ordering::Relaxed) { let _ = quiet(&mut Command::new(&exe)).wait(); });
            let wrong = (0..60).filter(|_| game_in(&d)).count();
            done.store(true, std::sync::atomic::Ordering::Relaxed);
            assert_eq!(wrong, 0);
        });
        // (One that runs for longer than the look takes.)
        std::fs::copy(Path::new(&std::env::var("SystemRoot").unwrap()).join("System32").join("ping.exe"), &exe).unwrap();
        let mut game = Command::new(&exe).args(["-n", "5", "127.0.0.1"]).stdout(std::process::Stdio::null()).spawn().unwrap();
        assert!(game_in(&d));
        let _ = game.kill();
        let _ = game.wait();
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn one_tells_another_that_it_is_up() {
        let d = std::env::temp_dir();
        let pid = std::process::id() ^ 0x5A5A_0000;
        let s = Signal::new(pid, &d).unwrap();
        assert!(!s.given(Duration::from_millis(10)));
        Signal::give(pid, &d);
        assert!(s.given(Duration::from_millis(10)));
    }
}
