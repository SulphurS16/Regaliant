//! Uninstall: removes what Regaliant added to this PC, at the player's word, and the saves only when that says so too (issue #19 and the owner's request of 2026-11-25).
//!
//! - Removed: the program files the package holds, by name only (`PACKAGE_FILES`: a player may
//!   have put the package in a folder with other files, even the game's), the prepared shaders,
//!   logs and the game's runtime folders (the cache folder), the settings (the user folder), and
//!   the shortcuts it made.
//! - Kept always: the game's folder and its .zar archive (Regaliant only reads them), add-on
//!   packages ("Add-ons" folders: the player's own), the player's own `nvngx_dlss.dll`,
//!   `nvngx_dlssg.dll` and `NvLowLatencyVk.dll`.
//! - Saves (each Save Folder's saves, the save backups, the PS5 Saves import folder, the trophy
//!   progress): kept unless the player chooses to delete them.
//!
//! The launcher's own program file can't be deleted while it runs, only moved: it goes to the folder for things that go by themselves, as in the owner's other ports (on another drive it
//! can't, and the player is told what to delete). Until 0.1.9 a hidden command deleted it after the launcher closed, the pattern antivirus programs flag as self-deleting malware: Kaspersky
//! reported 0.1.8's launcher as "selfdel" (issue #11's comments, 2026-11-26).

use dsconfig::paths::{LAUNCHER_EXE, Layout, Paths};
use std::path::{Path, PathBuf};

/// The files a package holds besides the launcher itself (`scripts\package.ps1`'s allowlist), and
/// the portable layout's marker.
pub(crate) const PACKAGE_FILES: &[&str] = &[
    "regaliant.exe",
    "SDL3.dll",
    "README.txt",
    "portable.txt",
    "upscalers\\libxess.dll",
    "upscalers\\libxess.license.txt",
    "upscalers\\libxess.third-party-programs.txt",
    "upscalers\\sl.interposer.dll",
    "upscalers\\sl.common.dll",
    "upscalers\\sl.dlss.dll",
    "upscalers\\sl.dlss_g.dll",
    "upscalers\\sl.reflex.dll",
    "upscalers\\sl.pcl.dll",
    "upscalers\\streamline.license.txt",
    "upscalers\\streamline.3rd-party-licenses.md",
    "upscalers\\amd_fidelityfx_loader_vk.dll",
    "upscalers\\amd_fidelityfx_upscaler_vk.dll",
    "upscalers\\amd_fidelityfx_framegeneration_vk.dll",
    "upscalers\\fidelityfx.license.md",
];

/// Names in the settings folder kept with the saves (unless the player deletes them), as name
/// prefixes: the PS5 import folder is renamed "PS5 Saves (imported <time>)" after an import and
/// holds the player's own decrypted PS5 saves (the review of 2026-11-25 night).
const SAVE_ENTRIES: &[&str] = &["saves", "save-backups", "PS5 Saves", "achievements.txt", "save-folder.txt"];
/// Of those, the ones that hold saves (the question is asked only when one of them has any).
const SAVE_HOLDERS: &[&str] = &["saves", "save-backups", "PS5 Saves"];
/// Add-on packages: the player's own, always kept.
const ADDONS: &str = "Add-ons";

/// The saves folders of the Save Folder's other two choices (Documents, Saved Games) that this
/// install used: the one its save-folder.txt names. Another install may keep its saves in the
/// other one, and a folder this install never used is never touched.
pub fn other_save_folders(paths: &Paths) -> Vec<PathBuf> {
    let used = std::fs::read_to_string(paths.save_folder_record()).unwrap_or_default();
    let used = used.trim().trim_end_matches(['\\', '/']).to_lowercase();
    let mut v: Vec<PathBuf> = [1, 2].iter().filter_map(|k| crate::saves::chosen_folder(*k)).collect();
    v.retain(|f| !used.is_empty() && f.to_string_lossy().trim_end_matches(['\\', '/']).to_lowercase() == used);
    v
}

/// Removes `p` (a file or a folder with all it holds); what stays is named.
fn remove(p: &Path, failed: &mut Vec<String>) {
    let r = if p.is_dir() { std::fs::remove_dir_all(p) } else { std::fs::remove_file(p) };
    if r.is_err() && p.exists() {
        failed.push(p.display().to_string());
    }
}
/// The same for a file that may be in use by this very program.
fn remove_running(p: &Path, failed: &mut Vec<String>) {
    let aside = std::env::temp_dir().join(format!("{}-{}", std::process::id(), p.file_name().unwrap_or_default().to_string_lossy()));
    if std::fs::remove_file(p).is_err() && p.exists() && std::fs::rename(p, aside).is_err() {
        failed.push(p.display().to_string());
    }
}

/// Whether entry `name` starts with one of `keep` (case-insensitive).
fn kept_name(name: &str, keep: &[&str]) -> bool {
    keep.iter().any(|k| name.len() >= k.len() && name[..k.len()].eq_ignore_ascii_case(k))
}

/// Whether `p` must stay whatever folder it is in: a game archive (.zar), or the game folder the
/// launcher uses or a folder holding it (a player may have put the game inside Regaliant's own
/// folders; the review of 2026-11-25 night).
pub fn protected(p: &Path, game: Option<&Path>) -> bool {
    if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("zar")) {
        return true;
    }
    // (Game files by what they hold, whatever the records say: game.txt may be gone already.)
    if p.is_dir() && holds_game(p, 4) {
        return true;
    }
    // (Compared lowercase with one separator: paths may mix / and \.)
    let norm = |q: &Path| q.to_string_lossy().to_lowercase().replace('/', "\\").trim_end_matches('\\').to_string();
    game.is_some_and(|g| {
        let (g, p) = (norm(g), norm(p));
        g == p || g.starts_with(&format!("{p}\\"))
    })
}

/// Whether folder `dir` holds a game's files within `depth` levels: an `eboot.bin`, an `sce_sys`
/// folder or a .zar archive.
fn holds_game(dir: &Path, depth: u32) -> bool {
    let Ok(rd) = std::fs::read_dir(dir) else { return false };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().to_lowercase();
        let is_dir = e.file_type().is_ok_and(|t| t.is_dir());
        if (!is_dir && (name == "eboot.bin" || name.ends_with(".zar"))) || (is_dir && name == "sce_sys") {
            return true;
        }
        if is_dir && depth > 1 && holds_game(&e.path(), depth - 1) {
            return true;
        }
    }
    false
}

/// Removes the entries of `dir` except those `keep` names (prefixes) and the protected ones, then
/// `dir` itself when that left it empty.
fn clear_folder(dir: &Path, keep: &[&str], game: Option<&Path>, failed: &mut Vec<String>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if kept_name(&name, keep) || protected(&e.path(), game) {
            continue;
        }
        remove(&e.path(), failed);
    }
    let _ = std::fs::remove_dir(dir);
}

/// Whether any of `places` (folders) holds anything.
pub fn saves_found(places: &[PathBuf]) -> bool {
    places.iter().any(|p| std::fs::read_dir(p).is_ok_and(|mut rd| rd.next().is_some()))
}

/// Whether `p` is one of this layout's own folders: in the installed layout a folder named after
/// the app, in the portable one the `user` folder beside the programs. Nothing else is cleared.
fn ours(paths: &Paths, p: &Path) -> bool {
    match paths.layout {
        Layout::Installed => p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(dsconfig::paths::APP_FOLDER)),
        Layout::Portable => p.parent() == Some(paths.exe_dir.as_path()) && p.file_name().is_some_and(|n| n.eq_ignore_ascii_case("user")),
        Layout::Dev => false,
    }
}

/// The folders that hold saves: the settings folder's (the PS5 import folder by its prefix) and
/// `others` (`other_save_folders`).
pub fn save_places(paths: &Paths, others: &[PathBuf]) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&paths.user) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if kept_name(&name, SAVE_HOLDERS) && e.file_type().is_ok_and(|t| t.is_dir()) {
                v.push(e.path());
            }
        }
    }
    v.extend(others.iter().cloned());
    v
}

/// The removal itself, once the player has said so (`others`: `other_save_folders`): what couldn't go.
pub fn perform(paths: &Paths, others: &[PathBuf], delete_saves: bool) -> Vec<String> {
    let (user, cache) = (&paths.user, &paths.cache);
    let mut failed = Vec::new();
    // (The game folder the launcher uses, read before its record goes: never removed.)
    let game = paths.chosen_game();
    let game = game.as_deref();
    crate::shortcuts::remove_all(&shortcuts(paths));
    // Prepared shaders, logs, the runtime folders (add-ons kept).
    if ours(paths, cache) && cache != user {
        clear_folder(cache, &[ADDONS], game, &mut failed);
    }
    // Settings, and the saves when asked (add-ons kept).
    if ours(paths, user) {
        let mut keep = vec![ADDONS];
        if !delete_saves {
            keep.extend_from_slice(SAVE_ENTRIES);
        }
        clear_folder(user, &keep, game, &mut failed);
    }
    if delete_saves {
        for f in others {
            if f.is_dir() && !protected(f, game) {
                remove(f, &mut failed);
                // (The backups the game keeps beside them, then their "Demon's Souls" folder
                // when nothing else is in it.)
                if let Some(parent) = f.parent() {
                    let backups = parent.join("save-backups");
                    if backups.is_dir() && !protected(&backups, game) {
                        remove(&backups, &mut failed);
                    }
                    let _ = std::fs::remove_dir(parent);
                }
            }
        }
    }
    // The program files, by name.
    let up = paths.exe_dir.join("upscalers");
    for f in PACKAGE_FILES.iter().copied().chain([LAUNCHER_EXE]) {
        let p = paths.exe_dir.join(f.replace('\\', std::path::MAIN_SEPARATOR_STR));
        if p.is_file() {
            remove_running(&p, &mut failed);
        }
    }
    // The update's own folders (earlier versions' backups, unfinished updates) and its journal.
    for p in crate::update::own_files(&paths.exe_dir) {
        remove(&p, &mut failed);
    }
    // (The folders only when nothing else is in them.)
    let _ = std::fs::remove_dir(&up);
    let _ = std::fs::remove_dir(&paths.exe_dir);
    failed
}

/// Where the shortcuts made are listed.
pub fn shortcuts(paths: &Paths) -> PathBuf {
    paths.user.join("shortcuts.txt")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A portable install in a temporary folder: everything Regaliant adds goes, the saves only
    /// when asked, while add-ons, the player's DLSS file, a game folder, an archive and another
    /// file beside the programs stay.
    #[test]
    fn removes_only_its_own() {
        let root = std::env::temp_dir().join(format!("regaliant-uninstall-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let put = |p: &str| {
            let f = root.join(p);
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(f, b"x").unwrap();
        };
        let programs = ["regaliant.exe", "regaliant-launcher.exe", "SDL3.dll", "README.txt", "portable.txt", "upscalers/libxess.dll", "upscalers/nvngx_dlss.dll", "upscalers/sl.dlss.dll"];
        // (Inside the settings folder too: the renamed PS5 import folder, an archive and the game
        // folder the launcher uses, which a player may have put there.)
        let data = [
            "user/pcsettings.txt",
            "user/shaders/a.bin",
            "user/logs/x/dsport.log",
            "user/saves/u/SAVEDATA0PlayerProfile0/USR-DATA",
            "user/save-backups/b",
            "user/Add-ons/pkg",
            "user/PS5 Saves (imported 20261125-120000)/SAVEDATA0PlayerProfile0/USR-DATA",
            "user/mygame.zar",
            "user/games/PPSA01341-app0/eboot.bin",
        ];
        let others = ["PPSA01341-app0/eboot.bin", "game.zar", "notes.txt"];
        for f in programs.iter().chain(&data).chain(&others) {
            put(f);
        }
        std::fs::write(root.join("user/game.txt"), root.join("user/games/PPSA01341-app0").to_string_lossy().as_bytes()).unwrap();
        let paths = Paths::for_exe(&root.join("regaliant-launcher.exe"));
        assert_eq!(paths.layout, Layout::Portable);
        // (A Save Folder choice stands in for Documents' inside the test's own folder: the PC's own
        // folders are never touched by a test. Its backups beside it go with it.)
        put("docs/My Games/Demon's Souls/saves/u/SAVEDATA0PlayerProfile0/USR-DATA");
        put("docs/My Games/Demon's Souls/save-backups/b");
        let others = vec![root.join("docs/My Games/Demon's Souls/saves")];
        assert!(saves_found(&save_places(&paths, &others)));
        let failed = perform(&paths, &others, false);
        assert!(failed.is_empty(), "{failed:?}");
        for gone in ["regaliant.exe", "regaliant-launcher.exe", "SDL3.dll", "README.txt", "portable.txt", "upscalers/libxess.dll", "upscalers/sl.dlss.dll", "user/pcsettings.txt", "user/shaders", "user/logs", "user/game.txt"] {
            assert!(!root.join(gone).exists(), "{gone} left");
        }
        let always = ["upscalers/nvngx_dlss.dll", "user/Add-ons/pkg", "user/mygame.zar", "user/games/PPSA01341-app0/eboot.bin", "PPSA01341-app0/eboot.bin", "game.zar", "notes.txt"];
        for stays in always.iter().chain(&["user/saves/u/SAVEDATA0PlayerProfile0/USR-DATA", "user/save-backups/b", "user/PS5 Saves (imported 20261125-120000)/SAVEDATA0PlayerProfile0/USR-DATA"]) {
            assert!(root.join(stays).exists(), "{stays} removed");
        }
        // Then the saves too; add-ons, archives and the game's files still stay.
        assert!(root.join("docs/My Games/Demon's Souls/saves/u/SAVEDATA0PlayerProfile0/USR-DATA").exists());
        // (Portable: its marker went with the programs, so its folders are told apart from here on.)
        let failed = perform(&paths, &others, true);
        assert!(failed.is_empty(), "{failed:?}");
        for gone in ["user/saves", "user/save-backups", "user/PS5 Saves (imported 20261125-120000)", "docs/My Games/Demon's Souls"] {
            assert!(!root.join(gone).exists(), "{gone} left");
        }
        for stays in always {
            assert!(root.join(stays).exists(), "{stays} removed");
        }
        // A settings folder with only its record of the save folder asks nothing.
        std::fs::create_dir_all(root.join("user")).unwrap();
        std::fs::write(root.join("user/save-folder.txt"), b"x").unwrap();
        assert!(!saves_found(&save_places(&paths, &[])));
        let _ = std::fs::remove_dir_all(&root);
    }
}
