//! The save folder (Controls, Sound & Saves: Save Folder) and the import of saves made elsewhere, both
//! applied when the port starts: the title keeps its saves open while it runs.
//!
//! What becomes of the saves when the folder changes, and why none of them gets lost, stands in `dsconfig::savefolder`. Then the saves a player copied into the save folder in another
//! layout (another program's `_SaveData`, a title's folder without the user folder above it:
//! `dsconfig::saves::misplaced`) are imported and their folder renamed "<name> (imported
//! <time>)". Import PS5 Saves takes the saves in the folder "PS5 Saves" (`import_dir`): a
//! decrypted PS5 save or another program's save folder (`dsconfig::saves`), keeps the saves it
//! replaces in save-backups, and renames the folder when done.

use dsconfig::savefolder::{self, Begin, OWN};
use std::path::{Path, PathBuf};

/// The folder the import reads (`import_dir`).
pub const IMPORT_DIR: &str = "PS5 Saves";

/// Where the import looks: the checkout's root in development, else the settings' folder.
pub fn import_dir(paths: &dsconfig::paths::Paths) -> PathBuf {
    paths.root.as_ref().unwrap_or(&paths.user).join(IMPORT_DIR)
}

fn known_folder(id: &windows::core::GUID) -> Option<PathBuf> {
    use windows::Win32::UI::Shell::{KF_FLAG_DEFAULT, SHGetKnownFolderPath};
    unsafe {
        let p = SHGetKnownFolderPath(id, KF_FLAG_DEFAULT, None).ok()?;
        let s = p.to_string().ok();
        windows::Win32::System::Com::CoTaskMemFree(Some(p.0 as *const _));
        s.map(PathBuf::from)
    }
}

/// The saves' folder of a Save Folder option (0, or a known folder Windows does not give: the
/// port's own).
pub fn folder(option: u32, paths: &dsconfig::paths::Paths) -> PathBuf {
    use windows::Win32::UI::Shell::{FOLDERID_Documents, FOLDERID_SavedGames};
    let port = paths.saves();
    match option {
        1 => known_folder(&FOLDERID_Documents).map(|d| d.join("My Games").join("Demon's Souls").join("saves")).unwrap_or(port),
        2 => known_folder(&FOLDERID_SavedGames).map(|d| d.join("Demon's Souls").join("saves")).unwrap_or(port),
        OWN => savefolder::own(paths).unwrap_or(port),
        _ => port,
    }
}

/// What the game's page offers: the folder the player picked stands there by its path, as long as there is one.
pub fn offered(l: &'static [dsconfig::table::One]) -> Vec<(u32, String)> {
    let own = savefolder::own(crate::paths());
    let own = own.map(|p| {
        // (What the port put into it says nothing of where it is; and the end of a long one says more than its beginning.)
        let shown = p.parent().filter(|_| p.ends_with("Demon's Souls/saves")).and_then(|p| p.parent()).unwrap_or(&p).display().to_string();
        let n = shown.chars().count();
        if n > 26 { format!("...{}", shown.chars().skip(n - 23).collect::<String>()) } else { shown }
    });
    l.iter().filter(|o| o.0 != OWN || own.is_some()).map(|o| (o.0, if o.0 == OWN { own.clone().unwrap_or_default() } else { o.1.to_string() })).collect()
}

/// The saves' folder for this start (after `super::init`): the Save Folder setting's, the saves with them; then a pending import.
pub fn start(paths: &dsconfig::paths::Paths, title: &str) -> PathBuf {
    let option = super::store::value("Setting_PC_SaveFolder").unwrap_or(0);
    // (Safe mode has every setting as it comes, but the saves are the player's: they stay where they are. Until 0.3.2 such a start took the port's own folder, with whatever state the saves had been left in there.)
    let dir = if super::safe() { savefolder::used(paths).unwrap_or_else(|| paths.saves()) } else { folder(option, paths) };
    let dir = match savefolder::begin(paths, &dir) {
        Begin::Here(said) => {
            said.iter().for_each(|s| crate::info!("saves: {s}"));
            dir
        }
        Begin::Stays(was, why) => {
            crate::warn!("saves: {why}; they stay in {}", was.display());
            was
        }
        Begin::Gone(at) => {
            crate::error!("saves: the save folder {} isn't there: the game doesn't start without its saves", at.display());
            crate::player_error(&format!("The folder {} isn't there. Connect its drive, or choose another one in the launcher.", at.display()));
            crate::log::flush();
            std::process::exit(crate::EXIT_EARLY as i32);
        }
    };
    if let Err(e) = std::fs::create_dir_all(&dir) {
        crate::warn!("saves: cannot make the save folder {}: {e}", dir.display());
    }
    // Saves a player copied into the save folder in another layout (2026-11-26 evening: saves
    // from another program put there by hand were not seen: the port reads
    // `<saves>\<user>\<title>\<save>`).
    for m in dsconfig::saves::misplaced(&dir, title) {
        if import(&m, &dir, title, "saves copied into the save folder") > 0 {
            let stamp = crate::utc_stamp();
            let to = m.with_file_name(format!("{} (imported {stamp})", m.file_name().unwrap_or_default().to_string_lossy()));
            match std::fs::rename(&m, &to) {
                Ok(()) => crate::info!("saves: {} renamed to {}", m.display(), to.display()),
                Err(e) => {
                    // (Else it is imported again at every start, over the progress made since:
                    // the review of 2026-11-27.)
                    let marked = std::fs::write(m.join(dsconfig::saves::IMPORTED_MARK), format!("imported {stamp}\n")).is_ok();
                    crate::warn!("saves: renaming {} failed: {e}; {}", m.display(), if marked { "marked as imported instead" } else { "it could not be marked either: it is imported again at the next start" });
                }
            }
        }
    }
    if super::store::value("Setting_PC_ImportSaves") == Some(1) {
        let from = import_dir(paths);
        if import(&from, &dir, title, "Import PS5 Saves") > 0 {
            let stamp = crate::utc_stamp();
            let to = from.with_file_name(format!("{} (imported {stamp})", from.file_name().unwrap_or_default().to_string_lossy()));
            match std::fs::rename(&from, &to) {
                Ok(()) => crate::info!("saves: {} renamed to {}", from.display(), to.display()),
                Err(e) => crate::warn!("saves: renaming {} failed: {e}", from.display()),
            }
        }
        super::store::set_value("Setting_PC_ImportSaves", 0);
    }
    dir
}

/// Imports the saves found in `from` into `saves` (`dsconfig::saves::import`: the current ones
/// kept in save-backups first) and logs what it did (`why`: what asked for it). Returns how many.
pub fn import(from: &Path, saves: &Path, title: &str, why: &str) -> usize {
    let r = dsconfig::saves::import(from, saves, title, &crate::utc_stamp());
    for k in &r.kept {
        crate::info!("saves: import ({why}): the current save kept in {}", k.display());
    }
    for (name, src, n) in &r.imported {
        crate::info!("saves: import ({why}): {name} imported from {} ({n} files)", src.display());
    }
    for note in &r.notes {
        crate::warn!("saves: import ({why}): {note}");
    }
    r.imported.len()
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_import_writes_where_the_game_reads() {
        // (The save-data module's paths are `<saves>\<user id>\<title>`: the import's user folder
        // is that id's.)
        assert_eq!(crate::hle::libs::app::USER_ID.to_string(), dsconfig::saves::USER);
    }
}
