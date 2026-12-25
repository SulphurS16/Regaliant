//! NVIDIA's DLSS files. nvngx_dlss.dll (DLSS) and nvngx_dlssg.dll (its frame generation) are NVIDIA's software
//! under NVIDIA's licenses and never part of the port's package: the player's own copies (README). While one is missing the Image page offers to fetch the missing ones from NVIDIA's own
//! repository on GitHub (the DLSS SDK's v310.9.16 release, the same as Streamline SDK 2.14.16's copies) once the player accepts NVIDIA's
//! license. Each download must be exactly that file (its size and SHA-256), and the game checks NVIDIA's signature before it loads it, as for any copy. (Players' suggestion of 2026-11-26
//! evening: copying the file by hand kept many from DLSS. Frame generation's file since 2026-12-01: a player who downloaded DLSS's earlier is offered the one missing. 0.2.0 to 0.2.3 fetched
//! Reflex's NvLowLatencyVk.dll too, which the renderer since then has no use for.)

use crate::log::Failed;
use std::path::{Path, PathBuf};

/// DLSS's file's name in the upscalers folder.
pub const FILE: &str = "nvngx_dlss.dll";
/// Frame generation's.
pub const FG_FILE: &str = "nvngx_dlssg.dll";

/// One of NVIDIA's files: its name, its place in NVIDIA's repository on GitHub, its size, SHA-256
/// and license.
struct NvFile {
    name: &'static str,
    url: &'static str,
    size: u64,
    sha256: &'static str,
    license: &'static str,
}

const FILES: [NvFile; 2] = [
    NvFile {
        name: FILE,
        url: "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Windows_x86_64/rel/nvngx_dlss.dll",
        size: 58_956_912,
        sha256: "d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e",
        license: LICENSE,
    },
    NvFile {
        name: FG_FILE,
        url: "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Windows_x86_64/rel/nvngx_dlssg.dll",
        size: 7_506_544,
        sha256: "8d59d49b36410dd6b62fef2503a5871d347415bd85d943fa0848563a95dd50c7",
        license: LICENSE,
    },
];

/// NVIDIA's license for DLSS's files.
const LICENSE: &str = "https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt";

fn missing(dir: &Path) -> Vec<&'static NvFile> {
    FILES.iter().filter(|f| !dir.join(f.name).is_file()).collect()
}
/// Not all of them are in the upscalers folder.
pub fn wanted(dir: &Path) -> bool {
    !missing(dir).is_empty()
}
/// NVIDIA's licenses for those that aren't.
pub fn licenses(dir: &Path) -> Vec<&'static str> {
    let mut l: Vec<&str> = missing(dir).iter().map(|f| f.license).collect();
    l.dedup();
    l
}

/// The missing files' downloads into `dir` (each resumed where an earlier try stopped), checked, then named; `far` is told how far all of it is.
pub fn fetch(dir: &Path, far: &dyn Fn(f32)) -> Result<(), Failed> {
    // (The folder first: Windows may refuse changes to it, as it refused a player's update folder, 2026-12-02.)
    std::fs::create_dir_all(dir).and_then(|_| crate::update::writable(dir)).map_err(|e| Failed("DLSS can't be put in the port's folder. Move the port to another folder.", format!("the upscalers folder, {e}")))?;
    let list = missing(dir);
    let all: u64 = list.iter().map(|f| f.size).sum();
    let mut before = 0u64;
    for f in list {
        let part: PathBuf = dir.join(format!("{}.part", f.name));
        crate::update::download(f.url, &part, f.size, &|k| far((before as f32 + k * f.size as f32) / all as f32))?;
        let got = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        let sha = dsconfig::sha::file_sha256(&part).unwrap_or_default();
        if got != f.size || !sha.eq_ignore_ascii_case(f.sha256) {
            let _ = std::fs::remove_file(&part);
            return Err(Failed("The download isn't right. Nothing was changed.", format!("{} is not NVIDIA's file as released", f.name)));
        }
        let to = dir.join(f.name);
        if to.exists() {
            // (One appeared meanwhile, the player's own: it stays.)
            let _ = std::fs::remove_file(&part);
        } else {
            std::fs::rename(&part, &to).map_err(|e| Failed("DLSS can't be put in the port's folder. Move the port to another folder.", format!("{}, {e}", f.name)))?;
        }
        before += f.size;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_what_is_missing_is_wanted() {
        let d = std::env::temp_dir().join(format!("launcher-dlss-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        assert!(wanted(&d) && licenses(&d) == [LICENSE]);
        std::fs::write(d.join(FILE), "x").unwrap();
        assert!(wanted(&d) && missing(&d)[0].name == FG_FILE);
        std::fs::write(d.join(FG_FILE), "x").unwrap();
        assert!(!wanted(&d) && fetch(&d, &|_| {}).is_ok());
        std::fs::remove_dir_all(&d).unwrap();
    }
}
