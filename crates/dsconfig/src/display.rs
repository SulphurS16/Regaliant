//! Monitors and display modes as Windows lists them, and the display choices kept in
//! display.txt (`paths::Paths::display_file`): shared by the runtime (the PC tab's Monitor,
//! Resolution and Refresh Rate, exclusive fullscreen) and the launcher (its Display page, before
//! a start). display.txt: `monitor=<GDI device name>` (empty: the primary monitor),
//! `resolution=<w>x<h>` (empty: the desktop's) and `refresh=<Hz>` (0: the desktop's rate, or the
//! highest one at another resolution).

use std::path::Path;
#[cfg(windows)]
use windows_sys::Win32::Devices::Display::*;
#[cfg(windows)]
use windows_sys::Win32::Foundation::{LPARAM, RECT};
#[cfg(windows)]
use windows_sys::Win32::Graphics::Gdi::*;

/// A monitor as Windows lists it now.
#[derive(Clone, Debug, Default)]
pub struct Monitor {
    /// The GDI device name (`\\.\DISPLAY1`).
    pub device: String,
    /// The monitor's own name (its EDID's), else the device name.
    pub name: String,
    /// Its area on the desktop: left, top, right, bottom.
    pub rect: [i32; 4],
    pub primary: bool,
    /// Windows' HDR (advanced color) supported and turned on for it.
    pub hdr_supported: bool,
    pub hdr_on: bool,
    /// The brightness Windows gives SDR content on it in HDR mode, in nits (80 by default).
    pub sdr_white_nits: f32,
}

/// A display mode (32 bits per pixel, not interlaced).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Mode {
    pub w: u32,
    pub h: u32,
    pub hz: u32,
}

#[cfg(windows)]
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

#[cfg(windows)]
fn from_wide(w: &[u16]) -> String {
    let n = w.iter().position(|&c| c == 0).unwrap_or(w.len());
    String::from_utf16_lossy(&w[..n])
}

/// Whether a display can show HDR, and whether Windows shows it in HDR now. An ordinary display whose colours Windows manages by itself
/// (Windows 11's Auto Color Management) has "advanced colour" on as well and is none: the older question can't tell them apart but by
/// its bit for that, the newer one says it outright.
#[cfg(windows)]
unsafe fn hdr_of(p: &DISPLAYCONFIG_PATH_INFO) -> (bool, bool) {
    /// Windows 11 24H2's answer (`DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO_2`, kind 15).
    #[repr(C)]
    struct Newer {
        header: DISPLAYCONFIG_DEVICE_INFO_HEADER,
        bits: u32,
        encoding: i32,
        per_channel: u32,
        /// 0 ordinary, 1 wide colours, 2 HDR.
        mode: i32,
    }
    unsafe {
        let mut n: Newer = std::mem::zeroed();
        (n.header.r#type, n.header.size) = (15, std::mem::size_of::<Newer>() as u32);
        (n.header.adapterId, n.header.id) = (p.targetInfo.adapterId, p.targetInfo.id);
        if DisplayConfigGetDeviceInfo(&mut n.header) == 0 {
            return (n.bits & 1 << 4 != 0, n.mode == 2);
        }
        let mut o: DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO = std::mem::zeroed();
        (o.header.r#type, o.header.size) = (DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO, std::mem::size_of::<DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO>() as u32);
        (o.header.adapterId, o.header.id) = (p.targetInfo.adapterId, p.targetInfo.id);
        let v = if DisplayConfigGetDeviceInfo(&mut o.header) == 0 { o.Anonymous.value } else { 0 };
        hdr_by(v)
    }
}

/// The older answer's bits: 0 the display takes it, 1 on, 2 wide colours only, 3 switched off by force.
#[cfg(windows)]
fn hdr_by(v: u32) -> (bool, bool) {
    (v & 1 != 0, v & 0b1110 == 0b0010)
}

#[cfg(windows)]
/// Per GDI device name: the monitor's own name and its HDR state (DisplayConfig).
pub fn targets() -> Vec<(String, String, bool, bool, f32)> {
    let mut out = Vec::new();
    unsafe {
        let (mut np, mut nm) = (0u32, 0u32);
        if GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut np, &mut nm) != 0 {
            return out;
        }
        let mut paths: Vec<DISPLAYCONFIG_PATH_INFO> = vec![std::mem::zeroed(); np as usize];
        let mut modes: Vec<DISPLAYCONFIG_MODE_INFO> = vec![std::mem::zeroed(); nm as usize];
        if QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &mut np, paths.as_mut_ptr(), &mut nm, modes.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return out;
        }
        paths.truncate(np as usize);
        for p in &paths {
            let mut src: DISPLAYCONFIG_SOURCE_DEVICE_NAME = std::mem::zeroed();
            src.header.r#type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
            src.header.size = std::mem::size_of::<DISPLAYCONFIG_SOURCE_DEVICE_NAME>() as u32;
            src.header.adapterId = p.sourceInfo.adapterId;
            src.header.id = p.sourceInfo.id;
            if DisplayConfigGetDeviceInfo(&mut src.header) != 0 {
                continue;
            }
            let device = from_wide(&src.viewGdiDeviceName);
            let mut tgt: DISPLAYCONFIG_TARGET_DEVICE_NAME = std::mem::zeroed();
            tgt.header.r#type = DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_NAME;
            tgt.header.size = std::mem::size_of::<DISPLAYCONFIG_TARGET_DEVICE_NAME>() as u32;
            tgt.header.adapterId = p.targetInfo.adapterId;
            tgt.header.id = p.targetInfo.id;
            let name = if DisplayConfigGetDeviceInfo(&mut tgt.header) == 0 { from_wide(&tgt.monitorFriendlyDeviceName) } else { String::new() };
            let (supported, on) = hdr_of(p);
            let mut white: DISPLAYCONFIG_SDR_WHITE_LEVEL = std::mem::zeroed();
            white.header.r#type = DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL;
            white.header.size = std::mem::size_of::<DISPLAYCONFIG_SDR_WHITE_LEVEL>() as u32;
            white.header.adapterId = p.targetInfo.adapterId;
            white.header.id = p.targetInfo.id;
            // In thousandths of 80 nits.
            let nits = if DisplayConfigGetDeviceInfo(&mut white.header) == 0 && white.SDRWhiteLevel > 0 { white.SDRWhiteLevel as f32 / 1000.0 * 80.0 } else { 80.0 };
            out.push((device, name, supported, on, nits));
        }
    }
    out
}

#[cfg(windows)]
unsafe extern "system" fn enum_monitor(h: HMONITOR, _dc: HDC, _r: *mut RECT, data: LPARAM) -> windows_sys::core::BOOL {
    let list = unsafe { &mut *(data as *mut Vec<Monitor>) };
    let mut mi: MONITORINFOEXW = unsafe { std::mem::zeroed() };
    mi.monitorInfo.cbSize = std::mem::size_of::<MONITORINFOEXW>() as u32;
    if unsafe { GetMonitorInfoW(h, &mut mi as *mut MONITORINFOEXW as *mut MONITORINFO) } != 0 {
        let r = mi.monitorInfo.rcMonitor;
        let device = from_wide(&mi.szDevice);
        list.push(Monitor {
            name: device.clone(),
            device,
            rect: [r.left, r.top, r.right, r.bottom],
            primary: mi.monitorInfo.dwFlags & windows_sys::Win32::UI::WindowsAndMessaging::MONITORINFOF_PRIMARY != 0,
            sdr_white_nits: 80.0,
            ..Default::default()
        });
    }
    1
}

#[cfg(windows)]
/// The monitors Windows lists now, the primary first, then left to right.
pub fn monitors() -> Vec<Monitor> {
    let mut list: Vec<Monitor> = Vec::new();
    unsafe { EnumDisplayMonitors(std::ptr::null_mut(), std::ptr::null(), Some(enum_monitor), &mut list as *mut Vec<Monitor> as LPARAM) };
    let t = targets();
    for m in list.iter_mut() {
        if let Some((_, name, sup, on, nits)) = t.iter().find(|x| x.0.eq_ignore_ascii_case(&m.device)) {
            if !name.is_empty() {
                m.name = name.clone();
            }
            (m.hdr_supported, m.hdr_on, m.sdr_white_nits) = (*sup, *on, *nits);
        }
    }
    list.sort_by_key(|m| (!m.primary, m.rect[0], m.rect[1]));
    list
}

#[cfg(windows)]
pub fn devmode() -> DEVMODEW {
    let mut dm: DEVMODEW = unsafe { std::mem::zeroed() };
    dm.dmSize = std::mem::size_of::<DEVMODEW>() as u16;
    dm
}

#[cfg(windows)]
/// A monitor's modes (32 bits per pixel, progressive), largest and fastest first.
pub fn modes(device: &str) -> Vec<Mode> {
    let dev = wide(device);
    let mut out = Vec::new();
    let mut i = 0u32;
    loop {
        let mut dm = devmode();
        if unsafe { EnumDisplaySettingsExW(dev.as_ptr(), i, &mut dm, 0) } == 0 {
            break;
        }
        i += 1;
        let interlaced = unsafe { dm.Anonymous2.dmDisplayFlags } & DM_INTERLACED != 0;
        if dm.dmBitsPerPel == 32 && !interlaced && dm.dmPelsWidth >= 640 && dm.dmPelsHeight >= 480 && dm.dmDisplayFrequency > 1 {
            out.push(Mode { w: dm.dmPelsWidth, h: dm.dmPelsHeight, hz: dm.dmDisplayFrequency });
        }
        if i > 4096 {
            break;
        }
    }
    out.sort_by(|a, b| (b.w * b.h, b.w, b.hz).cmp(&(a.w * a.h, a.w, a.hz)));
    out.dedup();
    out
}

#[cfg(windows)]
/// A monitor's mode now.
pub fn current_mode(device: &str) -> Option<Mode> {
    let dev = wide(device);
    let mut dm = devmode();
    (unsafe { EnumDisplaySettingsExW(dev.as_ptr(), ENUM_CURRENT_SETTINGS, &mut dm, 0) } != 0).then_some(Mode { w: dm.dmPelsWidth, h: dm.dmPelsHeight, hz: dm.dmDisplayFrequency })
}

#[cfg(windows)]
/// Its mode in the registry (what Windows puts back when the port's mode ends).
pub fn registry_mode(device: &str) -> Option<Mode> {
    let dev = wide(device);
    let mut dm = devmode();
    (unsafe { EnumDisplaySettingsExW(dev.as_ptr(), ENUM_REGISTRY_SETTINGS, &mut dm, 0) } != 0).then_some(Mode { w: dm.dmPelsWidth, h: dm.dmPelsHeight, hz: dm.dmDisplayFrequency })
}

#[cfg(windows)]
/// The signal Windows sends `device`'s monitor now: its colour encoding (RGB, YCbCr 4:4:4,
/// 4:2:2 or 4:2:0) and bits per colour channel (DisplayConfig's advanced colour information).
pub fn signal(device: &str) -> Option<(&'static str, u32)> {
    unsafe {
        let (mut np, mut nm) = (0u32, 0u32);
        if GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut np, &mut nm) != 0 {
            return None;
        }
        let mut paths: Vec<DISPLAYCONFIG_PATH_INFO> = vec![std::mem::zeroed(); np as usize];
        let mut modes: Vec<DISPLAYCONFIG_MODE_INFO> = vec![std::mem::zeroed(); nm as usize];
        if QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &mut np, paths.as_mut_ptr(), &mut nm, modes.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return None;
        }
        paths.truncate(np as usize);
        for p in &paths {
            let mut src: DISPLAYCONFIG_SOURCE_DEVICE_NAME = std::mem::zeroed();
            src.header.r#type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
            src.header.size = std::mem::size_of::<DISPLAYCONFIG_SOURCE_DEVICE_NAME>() as u32;
            src.header.adapterId = p.sourceInfo.adapterId;
            src.header.id = p.sourceInfo.id;
            if DisplayConfigGetDeviceInfo(&mut src.header) != 0 || !from_wide(&src.viewGdiDeviceName).eq_ignore_ascii_case(device) {
                continue;
            }
            let mut aci: DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO = std::mem::zeroed();
            aci.header.r#type = DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO;
            aci.header.size = std::mem::size_of::<DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO>() as u32;
            aci.header.adapterId = p.targetInfo.adapterId;
            aci.header.id = p.targetInfo.id;
            if DisplayConfigGetDeviceInfo(&mut aci.header) != 0 {
                return None;
            }
            let enc = match aci.colorEncoding {
                0 => "RGB",
                1 => "YCbCr 4:4:4",
                2 => "YCbCr 4:2:2",
                3 => "YCbCr 4:2:0",
                _ => "other",
            };
            return Some((enc, aci.bitsPerColorChannel));
        }
    }
    None
}

/// Linux and macOS: monitors and modes come with the window's platform part (SDL 3, the
/// rebuild's step 4). Until then none are listed and the game keeps the desktop's mode.
#[cfg(not(windows))]
mod other {
    use super::{Mode, Monitor};

    pub fn targets() -> Vec<(String, String, bool, bool, f32)> {
        Vec::new()
    }

    pub fn monitors() -> Vec<Monitor> {
        Vec::new()
    }

    pub fn modes(_device: &str) -> Vec<Mode> {
        Vec::new()
    }

    pub fn current_mode(_device: &str) -> Option<Mode> {
        None
    }

    pub fn registry_mode(_device: &str) -> Option<Mode> {
        None
    }

    pub fn signal(_device: &str) -> Option<(&'static str, u32)> {
        None
    }
}
#[cfg(not(windows))]
pub use other::*;

/// The display choices (display.txt).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Choice {
    /// The monitor's GDI device name (empty: the primary).
    pub monitor: String,
    /// The fullscreen resolution (None: the desktop's).
    pub res: Option<(u32, u32)>,
    /// The fullscreen refresh rate in Hz (0: automatic).
    pub hz: u32,
}

/// Reads display.txt (missing or unreadable: the defaults).
pub fn read_choice(path: &Path) -> Choice {
    let mut c = Choice::default();
    for (k, v) in crate::paths::read_kv(path) {
        match k.as_str() {
            "monitor" => c.monitor = v,
            "resolution" => c.res = v.split_once('x').and_then(|(w, h)| Some((w.trim().parse().ok()?, h.trim().parse().ok()?))),
            "refresh" => c.hz = v.parse().unwrap_or(0),
            _ => {}
        }
    }
    c
}

/// Writes display.txt.
pub fn write_choice(path: &Path, c: &Choice) -> std::io::Result<()> {
    let res = c.res.map(|(w, h)| format!("{w}x{h}")).unwrap_or_default();
    std::fs::write(path, format!("# Display choices (the PC tab's Monitor, Resolution and Refresh Rate); written by the port\nmonitor={}\nresolution={res}\nrefresh={}\n", c.monitor, c.hz))
}

/// The game's frame rate limits, as its settings number them: the name, and the frames a second (0: as many as the display shows; `u32::MAX`: no limit at all).
pub const LIMITS: [(&str, u32); 10] =
    [("30 FPS", 30), ("60 FPS", 60), ("90 FPS", 90), ("120 FPS", 120), ("144 FPS", 144), ("165 FPS", 165), ("240 FPS", 240), ("Display Rate", 0), ("Unlimited", u32::MAX), ("Custom", CUSTOM)];
/// The entry for a number of the player's own (`Setting_PC_FrameLimitNumber`: from, to, and what it is until it is chosen).
pub const CUSTOM: u32 = u32::MAX - 1;
pub const NUMBERS: (u32, u32, u32) = (30, 500, 100);

/// The frames a second that limit `choice` of `LIMITS` stands for (0: the display's rate, `u32::MAX`: none), `number` the player's own.
pub fn limit_fps(choice: u32, number: u32) -> u32 {
    match LIMITS[(choice as usize).min(LIMITS.len() - 1)].1 {
        CUSTOM => number.clamp(NUMBERS.0, NUMBERS.1),
        n => n,
    }
}

/// Which of them the setting of 0.2.3 and before stands for (30, 60, uncapped, which showed every frame at a refresh of the display's).
pub fn limit_of_old(v: u32) -> u32 {
    match v {
        0 => 0,
        2 => 7,
        _ => 1,
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::hdr_by;

    #[test]
    fn a_display_whose_colours_windows_manages_is_no_hdr_one() {
        assert_eq!([0b0000, 0b0001, 0b0011, 0b0111, 0b1011].map(hdr_by), [(false, false), (true, false), (true, true), (true, false), (true, false)]);
    }
}

#[cfg(test)]
mod limits {
    use super::*;

    #[test]
    fn an_old_limit_stays_what_it_was() {
        let of = |v| LIMITS[limit_of_old(v) as usize].1;
        assert_eq!([of(0), of(1), of(2), of(9)], [30, 60, 0, 60]);
    }

    #[test]
    fn a_number_of_ones_own_counts_only_where_it_is_chosen() {
        let custom = LIMITS.iter().position(|l| l.1 == CUSTOM).unwrap() as u32;
        assert_eq!([limit_fps(custom, 141), limit_fps(custom, 5), limit_fps(custom, 9000), limit_fps(1, 141), limit_fps(7, 141), limit_fps(8, 141)], [141, 30, 500, 60, 0, u32::MAX]);
    }
}
