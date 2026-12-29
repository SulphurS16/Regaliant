//! NVIDIA's DLSS files. nvngx_dlss.dll (DLSS) and nvngx_dlssg.dll (its frame generation) are NVIDIA's software under NVIDIA's licenses and never part of the port's package: the player's own copies (README). DLSS
//! stands in the settings' list on every card that can do it, and whoever chooses it without them is asked whether to fetch them from NVIDIA's own repository on GitHub (the DLSS SDK's v310.9.16 release, the same
//! as Streamline SDK 2.14.16's copies), which is to accept NVIDIA's license. Each download must be exactly that file (its size and SHA-256), and the game checks NVIDIA's signature before it loads it, as for any copy.
//!
//! They go among the player's things (`Paths::own_upscalers`), where every later version of the port finds them. Until 2026-12-28 they lay beside the program, and a new version unzipped somewhere else hadn't got
//! them: a tester had DLSS chosen in the launcher and not in the game.

use crate::log::Failed;
use dsconfig::paths::Paths;
use std::path::{Path, PathBuf};

/// DLSS's file's name in the upscalers folder.
pub const FILE: &str = "nvngx_dlss.dll";
/// Frame generation's.
pub const FG_FILE: &str = "nvngx_dlssg.dll";

/// Where NVIDIA's repository on GitHub gives its files, before and behind their names, and what as: GitHub's servers for files, and its interface for programs. Some lines reach only one of them (a player's download
/// failed, GitHub issue 84), and the files are checked wherever they come from.
const PLACES: [(&str, &str, &str); 2] = [
    ("https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Windows_x86_64/rel/", "", "application/octet-stream"),
    ("https://api.github.com/repos/NVIDIA/DLSS/contents/lib/Windows_x86_64/rel/", "?ref=v310.9.16", "application/vnd.github.raw+json"),
];
/// So often a file is tried at the most, by each way in turn, each time from where the last one stopped.
const TRIES: usize = 4;

/// One of NVIDIA's files: its name, its size and SHA-256.
struct NvFile {
    name: &'static str,
    size: u64,
    sha256: &'static str,
}

const FILES: [NvFile; 2] = [
    NvFile {
        name: FILE,
        size: 58_956_912,
        sha256: "d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e",
    },
    NvFile {
        name: FG_FILE,
        size: 7_506_544,
        sha256: "8d59d49b36410dd6b62fef2503a5871d347415bd85d943fa0848563a95dd50c7",
    },
];

/// NVIDIA's license for DLSS's files.
pub const LICENSE: &str = "https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt";
/// Upscaling's number for DLSS.
pub const CODE: u32 = 2;

/// A card that can do DLSS, by the name its maker gives those.
pub fn rtx() -> bool {
    crate::sys::gpu().is_ok_and(|g| g.vendor == crate::sys::VENDOR_NVIDIA && g.name.contains("RTX"))
}

fn missing(p: &Paths) -> Vec<&'static NvFile> {
    FILES.iter().filter(|f| p.library(f.name).is_none()).collect()
}
/// What lies beside this version's program, fetched by an earlier launcher or put there by hand, is kept among the player's things as well.
pub fn keep(p: &Paths) -> std::io::Result<()> {
    let own = p.own_upscalers();
    for f in &FILES {
        let (from, to) = (p.upscalers().join(f.name), own.join(f.name));
        if from.is_file() && !to.exists() {
            std::fs::create_dir_all(&own)?;
            let part = own.join(format!("{}.part", f.name));
            std::fs::copy(&from, &part)?;
            std::fs::rename(&part, &to)?;
        }
    }
    Ok(())
}

/// The missing files' downloads into the player's folder (each resumed where an earlier try stopped), checked, then named; `far` is told how far all of it is.
pub fn fetch(p: &Paths, far: &dyn Fn(f32)) -> Result<(), Failed> {
    const CANT: &str = "The file can't be saved. {}";
    let dir = p.own_upscalers();
    // (The folder first: Windows may refuse changes to it, as it refused a player's update folder, 2026-12-02.)
    std::fs::create_dir_all(&dir).and_then(|_| crate::update::writable(&dir)).map_err(|e| Failed(CANT, e.to_string()))?;
    let list = missing(p);
    let all: u64 = list.iter().map(|f| f.size).sum();
    let mut before = 0u64;
    for f in list {
        let part: PathBuf = dir.join(format!("{}.part", f.name));
        let far = |k: f32| far((before as f32 + k * f.size as f32) / all as f32);
        // (`DS_NVIDIA_FROM=<folder>`, for tests without the network: the same file from there, checked the same way.)
        match std::env::var_os("DS_NVIDIA_FROM") {
            Some(from) => {
                std::fs::copy(Path::new(&from).join(f.name), &part).map_err(|e| Failed(CANT, e.to_string()))?;
                far(1.0);
            }
            None => {
                // (`DS_NVIDIA_PLACE=1`, for tests: the second way first.)
                let first = std::env::var("DS_NVIDIA_PLACE").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(0);
                let mut k = 0;
                loop {
                    let (before, behind, as_what) = PLACES[(first + k) % PLACES.len()];
                    match crate::update::download_as(&format!("{before}{}{behind}", f.name), as_what, &part, f.size, &far) {
                        Ok(()) => break,
                        Err(e) if crate::update::stopped(&e) && k + 1 < TRIES => {
                            crate::log::log(p, &format!("DLSS: {}, tried another way", e.1));
                            k += 1;
                            std::thread::sleep(std::time::Duration::from_secs(1));
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
        }
        let got = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        let sha = dsconfig::sha::file_sha256(&part).unwrap_or_default();
        if got != f.size || !sha.eq_ignore_ascii_case(f.sha256) {
            let _ = std::fs::remove_file(&part);
            return Err(Failed("The download is damaged. Nothing was changed.", format!("{} is not NVIDIA's file as released", f.name)));
        }
        let to = dir.join(f.name);
        if to.exists() {
            // (One appeared meanwhile, the player's own: it stays.)
            let _ = std::fs::remove_file(&part);
        } else {
            std::fs::rename(&part, &to).map_err(|e| Failed(CANT, e.to_string()))?;
        }
        before += f.size;
    }
    Ok(())
}

/// For the game, which reaches no network itself (`--fetch-dlss`): how far it is in percent, a line each, then `ready`, or what is wrong.
pub fn for_the_game(p: &Paths) {
    use std::io::Write;
    let tell = |t: &str| {
        let mut o = std::io::stdout();
        let _ = writeln!(o, "{t}").and_then(|()| o.flush());
    };
    let last = std::cell::Cell::new(u32::MAX);
    let r = fetch(p, &|f| {
        let n = (f * 100.0) as u32;
        if last.replace(n) != n {
            tell(&n.to_string());
        }
    });
    match r {
        Ok(()) => tell("ready"),
        Err(e) => tell(&format!("{} ({})", e.0, e.1)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_what_is_missing_is_fetched_and_what_there_is_stays_the_players() {
        let d = std::env::temp_dir().join(format!("launcher-dlss-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let p = Paths { layout: dsconfig::paths::Layout::Portable, exe_dir: d.join("port"), user: d.join("user"), cache: d.join("user"), root: None };
        assert_eq!(missing(&p).len(), 2);
        std::fs::create_dir_all(p.upscalers()).unwrap();
        std::fs::write(p.upscalers().join(FILE), "x").unwrap();
        assert_eq!(missing(&p).iter().map(|f| f.name).collect::<Vec<_>>(), [FG_FILE]);
        // A new version in another folder finds what the last one had.
        keep(&p).unwrap();
        let next = Paths { exe_dir: d.join("next"), ..p.clone() };
        assert_eq!((next.library(FILE), missing(&next).len()), (Some(d.join("user").join("upscalers").join(FILE)), 1));
        std::fs::write(next.own_upscalers().join(FG_FILE), "x").unwrap();
        assert!(missing(&next).is_empty() && fetch(&next, &|_| {}).is_ok());
        std::fs::remove_dir_all(&d).unwrap();
    }
}
