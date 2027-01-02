//! The player's own copy of the game: a folder or a `.zar` archive, checked when it is chosen (`dsconfig::game`), the folder made into an archive, and what this PC brings for it.

use crate::log::Failed;
use crate::sys;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// Another place than inside the game's folder for an archive of it: the folders resolved, compared as the system names them, the letters' case aside, whether the place is there already or not.
pub fn outside(from: &Path, to: &Path) -> bool {
    !dsconfig::savefolder::within(to.parent().unwrap_or(to), from)
}
/// The bytes the game's folder holds, with its update's where that has one of its own, and about how many its archive will. (The tested copy's is 66.0% of it, 2026-11-23: a little more is counted with.)
pub fn sizes(from: &[PathBuf]) -> Option<(u64, u64)> {
    dsconfig::zar::folders_size(from).ok().map(|(_, bytes)| (bytes, bytes / 100 * 68))
}
/// The name an archive of it gets at first, beside it.
pub fn archive_of(from: &Path) -> PathBuf {
    from.with_file_name(format!("{}.zar", from.file_name().map_or_else(|| "Demon's Souls".into(), |n| n.to_string_lossy().into_owned())))
}

/// Makes an archive of the game's folder, its update put in, which stay as they are. `far`: how much is done, 0 to 1. Its size, and the folder's. (What is there of it when it is stopped or fails is removed.)
pub fn compress(from: &dsconfig::game::Game, to: &Path, far: &(dyn Fn(f32) + Sync), stop: &AtomicBool) -> Result<(u64, u64), Failed> {
    if sizes(&from.source.folders()).is_some_and(|s| sys::free_space(to.parent().unwrap_or(to)).is_some_and(|f| f < s.1)) {
        return Err(Failed("There isn't enough room there.", format!("{} has too little room", to.display())));
    }
    // (Every logical processor but one: the launcher and the PC go on answering.)
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(1).max(1);
    sys::keep_awake(true);
    let shown = std::sync::atomic::AtomicU32::new(0);
    let r = dsconfig::zar::write_folders(&from.source.folders(), from.outdated(), to, dsconfig::zar::LEVEL, threads, &|d, t| {
        let k = (d as f32 / t.max(1) as f32 * 1000.0) as u32;
        if shown.swap(k, Relaxed) != k {
            far(k as f32 / 1000.0);
        }
        !stop.load(Relaxed)
    });
    sys::keep_awake(false);
    r.map(|w| (w.bytes_out, w.bytes_in)).map_err(|e| match e.kind() {
        std::io::ErrorKind::Interrupted => Failed("Stopped. No archive was kept.", "stopped".into()),
        _ => Failed("The archive can't be made. The disk may be full.", e.to_string()),
    })
}

/// The folder an archive is unpacked into: one with its name, in the one that was chosen.
pub fn folder_of(archive: &Path, chosen: &Path) -> PathBuf {
    chosen.join(archive.file_stem().map_or_else(|| "Demon's Souls".into(), |n| n.to_string_lossy().trim_end_matches(['.', ' ']).to_string()))
}
/// The bytes its files take in a folder.
pub fn unpacked(archive: &Path) -> Option<u64> {
    let a = dsconfig::zar::Archive::open(archive).ok()?;
    Some(a.files_under(a.lookup("")?).iter().filter_map(|p| a.lookup(p)).map(|n| a.file_size(n)).sum())
}

/// Makes a folder of the game's archive again, which stays as it is. `far` and `stop` as in `compress`.
pub fn unpack(archive: &Path, to: &Path, far: &(dyn Fn(f32) + Sync), stop: &AtomicBool) -> Result<(u64, u64), Failed> {
    if unpacked(archive).zip(sys::free_space(to.parent().unwrap_or(to))).is_some_and(|(need, free)| free < need) {
        return Err(Failed("There isn't enough room there.", format!("{} has too little room", to.display())));
    }
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(1).clamp(1, 8);
    sys::keep_awake(true);
    let shown = std::sync::atomic::AtomicU32::new(0);
    let r = dsconfig::zar::unpack(archive, to, threads, &|d, t| {
        let k = (d as f32 / t.max(1) as f32 * 1000.0) as u32;
        if shown.swap(k, Relaxed) != k {
            far(k as f32 / 1000.0);
        }
        !stop.load(Relaxed)
    });
    sys::keep_awake(false);
    r.map_err(|e| match e.kind() {
        std::io::ErrorKind::Interrupted => Failed("Stopped. No folder was kept.", "stopped".into()),
        _ => Failed("The game can't be unpacked. The disk may be full.", e.to_string()),
    })
}

/// What this PC brings: a name and what it is, a line each.
pub fn this_pc() -> Vec<(&'static str, String)> {
    let mut l = Vec::new();
    if let Ok(g) = sys::gpu() {
        l.push(("Graphics Card", format!("{}, {}", g.name, sys::gb(g.vram))));
        l.push(("Graphics Driver", g.driver_text));
    }
    if sys::memory() > 0 {
        l.push(("Memory", sys::gb(sys::memory())));
    }
    l
}
/// What may go wrong with it, the worst first.
pub fn doubts() -> Vec<&'static str> {
    let mut l = Vec::new();
    match sys::gpu() {
        Ok(g) => {
            if g.api < ash::vk::API_VERSION_1_3 {
                l.push("The game needs Vulkan 1.3. Updating your graphics driver may help.");
            }
            if !g.barycentric && !g.geometry {
                l.push("This graphics card lacks something the game needs. Surfaces will look faceted.");
            }
            // (The game's textures keep to what the card has left.)
            if g.vram < 3584 << 20 {
                l.push("The game needs a graphics card with at least 4 GB.");
            } else if g.vram < 5632 << 20 {
                l.push("This graphics card has little memory. The Low preset helps.");
            }
            if matches!(g.vendor, sys::VENDOR_AMD | sys::VENDOR_INTEL) {
                l.push("The port wasn't tested on AMD and Intel cards yet. Please report how it runs.");
            }
        }
        Err(_) => l.push("The game needs Vulkan 1.3. Updating your graphics driver may help."),
    }
    let mem = sys::memory();
    if mem > 0 && mem < 15 << 30 {
        l.push("The game needs 16 GB of memory.");
    } else if mem > 0 && mem < 30 << 30 {
        l.push("With this much memory, keep 30 GB free on the system drive.");
    }
    if sys::threads() < 8 {
        l.push("This processor may be slow for the game.");
    }
    l
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_archive_stays_out_of_the_game() {
        let d = std::env::temp_dir().join(format!("launcher-game-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("Game").join("ui")).unwrap();
        assert!(!outside(&d.join("Game"), &d.join("Game").join("a.zar")) && !outside(&d.join("Game"), &d.join("Game").join("ui").join("a.zar")));
        assert!(outside(&d.join("Game"), &d.join("a.zar")) && outside(&d.join("Game"), &d.join("Game 2").join("a.zar")));
        assert_eq!(archive_of(&d.join("Game")), d.join("Game.zar"));
        std::fs::remove_dir_all(&d).unwrap();
    }
}
