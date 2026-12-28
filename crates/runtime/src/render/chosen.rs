//! Which upscaler the player chose, and what is asked of the makers' files before they are used.

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::*};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Off = 0,
    Xess = 1,
    Dlss = 2,
    Fsr = 3,
}

impl Kind {
    pub fn parse(v: &str) -> Kind {
        match v.trim().to_ascii_lowercase().as_str() {
            "xess" => Kind::Xess,
            "dlss" => Kind::Dlss,
            "fsr" => Kind::Fsr,
            _ => Kind::Off,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Kind::Off => "TAA",
            Kind::Xess => "XeSS",
            Kind::Dlss => "DLSS",
            Kind::Fsr => "FSR",
        }
    }
}

/// The one chosen (`Kind` as a number; u8::MAX: not read yet).
static CHOICE: AtomicU8 = AtomicU8::new(u8::MAX);

/// The upscaler chosen now: the PC tab's Anti-Aliasing (`DS_UPSCALER` at the start).
pub fn choice() -> Kind {
    match CHOICE.load(Relaxed) {
        1 => Kind::Xess,
        2 => Kind::Dlss,
        3 => Kind::Fsr,
        u8::MAX => {
            let k = Kind::parse(&std::env::var("DS_UPSCALER").unwrap_or_default());
            CHOICE.store(k as u8, Relaxed);
            k
        }
        _ => Kind::Off,
    }
}

/// Another choice, from the next frame on. One that can't run here leaves the game's own TAA (`upscale::active`).
pub fn choose(v: &str) {
    let k = Kind::parse(v);
    if CHOICE.swap(k as u8, Relaxed) != k as u8 {
        crate::info!("upscaler: {} chosen{}", k.name(), if k == Kind::Off || super::upscale::offers(k) { "" } else { " (it can't run here, the game's TAA stays)" });
    }
}

/// The scene's view: the largest the TAA ran for within `HOLD` flips (width, height, the last flip).
static MAIN_VIEW: parking_lot::Mutex<(u32, u32, u64)> = parking_lot::Mutex::new((0, 0, 0));
const HOLD: u64 = 120;
/// TAA steps left as they are (a smaller view beside the scene's).
pub static SMALL_VIEWS: AtomicU64 = AtomicU64::new(0);

/// Whether the TAA at `w`x`h` in flip `frame` is the scene's: the size it last had, a larger one, the render size in effect, or any once the
/// scene's has not run for `HOLD` flips. (A menu's preview of the character has a TAA of its own.)
pub fn main_view(w: u32, h: u32, frame: u64) -> bool {
    let mut m = MAIN_VIEW.lock();
    let (mw, mh, at) = *m;
    if (w, h) == (mw, mh) || (w, h) == crate::dispmode::render_size() || u64::from(w) * u64::from(h) > u64::from(mw) * u64::from(mh) || frame > at + HOLD {
        if (w, h) != (mw, mh) && mw != 0 {
            crate::info!("upscaler: the scene's view is {w}x{h} now (it was {mw}x{mh}, last at flip {at})");
        }
        *m = (w, h, frame);
        return true;
    }
    drop(m);
    if SMALL_VIEWS.fetch_add(1, Relaxed) == 0 {
        crate::info!("upscaler: the TAA at {w}x{h} keeps its own result (a smaller view beside the scene's {mw}x{mh}, such as a menu's preview of the character)");
    }
    false
}

/// The folders of the makers' libraries: `DS_UPSCALER_DIR`, else `upscalers` beside the program and among the player's things, where the launcher puts NVIDIA's.
pub fn folders() -> Vec<PathBuf> {
    std::env::var_os("DS_UPSCALER_DIR").map_or_else(|| crate::paths().upscaler_folders().to_vec(), |d| vec![PathBuf::from(d)])
}
/// One of the libraries, in the first of them that has it.
pub fn library(name: &str) -> Option<PathBuf> {
    folders().into_iter().map(|d| d.join(name)).find(|p| p.is_file())
}

fn wide(p: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    p.as_os_str().encode_wide().chain(std::iter::once(0)).collect()
}

/// Checks that `path` carries a valid Authenticode signature whose signer's
/// name starts with `publisher` (no revocation check, nothing fetched from
/// the network). DS_UPSCALER_UNSIGNED=1 skips it (development builds).
pub fn check_signature(path: &Path, publisher: &str) -> Result<(), String> {
    use windows_sys::Win32::Security::Cryptography::{CERT_NAME_SIMPLE_DISPLAY_TYPE, CertGetNameStringW};
    use windows_sys::Win32::Security::WinTrust::*;
    if std::env::var("DS_UPSCALER_UNSIGNED").is_ok_and(|v| v == "1") {
        return Ok(());
    }
    let wide = wide(path);
    // SAFETY: plain structures for WinVerifyTrust, alive until its state is
    // closed; the signer's certificate is read before that.
    unsafe {
        let mut file: WINTRUST_FILE_INFO = std::mem::zeroed();
        file.cbStruct = std::mem::size_of::<WINTRUST_FILE_INFO>() as u32;
        file.pcwszFilePath = wide.as_ptr();
        let mut data: WINTRUST_DATA = std::mem::zeroed();
        data.cbStruct = std::mem::size_of::<WINTRUST_DATA>() as u32;
        data.dwUIChoice = WTD_UI_NONE;
        data.fdwRevocationChecks = WTD_REVOKE_NONE;
        data.dwUnionChoice = WTD_CHOICE_FILE;
        data.Anonymous.pFile = &mut file;
        data.dwStateAction = WTD_STATEACTION_VERIFY;
        data.dwProvFlags = WTD_CACHE_ONLY_URL_RETRIEVAL;
        let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
        let r = WinVerifyTrust(std::ptr::null_mut(), &mut action, &mut data as *mut WINTRUST_DATA as *mut c_void);
        // (The signer: the first certificate of the first signer's chain.)
        let mut signer = String::new();
        if r == 0 {
            let prov = WTHelperProvDataFromStateData(data.hWVTStateData);
            let sgnr = if prov.is_null() { std::ptr::null_mut() } else { WTHelperGetProvSignerFromChain(prov, 0, 0, 0) };
            if !sgnr.is_null() && (*sgnr).csCertChain > 0 && !(*sgnr).pasCertChain.is_null() {
                let cert = (*(*sgnr).pasCertChain).pCert;
                if !cert.is_null() {
                    let mut buf = [0u16; 256];
                    let n = CertGetNameStringW(cert, CERT_NAME_SIMPLE_DISPLAY_TYPE, 0, std::ptr::null(), buf.as_mut_ptr(), buf.len() as u32);
                    if n > 1 {
                        signer = String::from_utf16_lossy(&buf[..n as usize - 1]);
                    }
                }
            }
        }
        data.dwStateAction = WTD_STATEACTION_CLOSE;
        WinVerifyTrust(std::ptr::null_mut(), &mut action, &mut data as *mut WINTRUST_DATA as *mut c_void);
        if r != 0 {
            return Err(format!("{} has no valid signature (WinVerifyTrust {:#x})", path.display(), r as u32));
        }
        if !signer.starts_with(publisher) {
            return Err(format!("{} is signed by {signer:?}, not {publisher}", path.display()));
        }
        Ok(())
    }
}

/// A file's version from its version resource (`a.b.c.d`; None: no file or no version).
pub fn file_version(path: &Path) -> Option<String> {
    use windows_sys::Win32::Storage::FileSystem::{GetFileVersionInfoSizeW, GetFileVersionInfoW, VerQueryValueW, VS_FIXEDFILEINFO};
    let w = wide(path);
    unsafe {
        let mut h = 0u32;
        let n = GetFileVersionInfoSizeW(w.as_ptr(), &mut h);
        if n == 0 {
            return None;
        }
        let mut buf = vec![0u8; n as usize];
        if GetFileVersionInfoW(w.as_ptr(), 0, n, buf.as_mut_ptr().cast()) == 0 {
            return None;
        }
        let root: [u16; 2] = [u16::from(b'\\'), 0];
        let mut p: *mut core::ffi::c_void = std::ptr::null_mut();
        let mut len = 0u32;
        if VerQueryValueW(buf.as_ptr().cast(), root.as_ptr(), &mut p, &mut len) == 0 || p.is_null() || (len as usize) < std::mem::size_of::<VS_FIXEDFILEINFO>() {
            return None;
        }
        let fi = &*(p as *const VS_FIXEDFILEINFO);
        Some(format!("{}.{}.{}.{}", fi.dwFileVersionMS >> 16, fi.dwFileVersionMS & 0xffff, fi.dwFileVersionLS >> 16, fi.dwFileVersionLS & 0xffff))
    }
}
