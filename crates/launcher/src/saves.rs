//! The saves: the folder they are in, the backups the game makes before a session first changes a save (and before an import or a restore, and by hand), putting one back, and the import of
//! saves made elsewhere (a decrypted PS5 save, another program's save folder: `dsconfig::saves`). Backups live beside the save folder:
//! `save-backups/<user>/<title>/<save>/<UTC time>[-before-...|-by-hand]`, as the runtime writes and prunes them.

use crate::sys::{Known, known};
use dsconfig::paths::Paths;
use dsconfig::savefolder;
use dsconfig::saves::USER;
use std::path::{Path, PathBuf};

/// The folder of a Save Folder choice (the runtime's `pcsettings::saves::folder`). None: the port's own, or one the system doesn't have.
pub fn chosen_folder(paths: &Paths, option: u32) -> Option<PathBuf> {
    match option {
        savefolder::OWN => savefolder::own(paths),
        1 => known(Known::Documents).map(|d| d.join("My Games").join("Demon's Souls").join("saves")),
        2 => known(Known::SavedGames).map(|d| d.join("Demon's Souls").join("saves")),
        _ => None,
    }
}
/// The folder the saves are in now: the one the game last used, else that of the Save Folder choice.
pub fn folder(paths: &Paths, option: u32) -> PathBuf {
    savefolder::used(paths).or_else(|| chosen_folder(paths, option)).unwrap_or_else(|| paths.saves())
}
/// The setting's number for a folder: one of its own three where it is that.
pub fn option_of(paths: &Paths, to: &Path) -> u32 {
    if savefolder::same(to, &paths.saves()) {
        return 0;
    }
    [1, 2].into_iter().find(|k| chosen_folder(paths, *k).is_some_and(|f| savefolder::same(to, &f))).unwrap_or(savefolder::OWN)
}

/// The folder all backups of the saves in a folder are in.
pub use dsconfig::savefolder::backups_root;

/// Why a backup was made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    Playing,
    ByHand,
    Import,
    Restore,
    /// Other saves took its place as the player's went to that folder.
    Move,
}
impl Why {
    pub fn said(self) -> &'static str {
        match self {
            Why::Playing => "While Playing",
            Why::ByHand => "By Hand",
            Why::Import => "Before an Import",
            Why::Restore => "Before a Restore",
            Why::Move => "Before a Move",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Backup {
    /// What the player reads of the save.
    pub save: String,
    /// When it was made (`YYYYMMDD-HHMMSS`, UTC).
    pub stamp: String,
    pub why: Why,
    /// The save's place, and the backup's.
    dir: PathBuf,
    from: PathBuf,
}

/// What a save is called.
pub fn label(save: &str) -> String {
    match save {
        "SAVEDATA0PlayerProfile0" => "Characters".into(),
        "SAVEDATA0OptionsProfile0" => "Options".into(),
        s => s.trim_start_matches("SAVEDATA0").to_string(),
    }
}
fn folders(p: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(p).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    v.sort();
    v
}

/// The backups of the saves in the first of `all`, the newest first: those beside it, and those beside every folder they were in before. (Until 0.3.2 only the first ones, so whoever took another folder found none of
/// the backups they had.)
pub fn backups(all: &[PathBuf]) -> Vec<Backup> {
    let Some(saves) = all.first() else { return Vec::new() };
    let mut l: Vec<Backup> = Vec::new();
    let mut roots: Vec<PathBuf> = all.iter().map(|d| backups_root(d)).collect();
    roots.dedup();
    for (root, save) in roots.iter().flat_map(|r| folders(r).into_iter().flat_map(|user| folders(&user)).flat_map(|title| folders(&title)).map(move |s| (r, s))) {
        let Ok(rel) = save.strip_prefix(root) else { continue };
        let name = save.file_name().unwrap_or_default().to_string_lossy();
        for from in folders(&save) {
            let stamp = from.file_name().unwrap_or_default().to_string_lossy().into_owned();
            let why = if stamp.contains("-before-move") { Why::Move } else if stamp.contains("-before-import") { Why::Import } else if stamp.contains("-before-restore") { Why::Restore } else if stamp.contains("-by-hand") { Why::ByHand } else { Why::Playing };
            l.push(Backup { save: label(&name), stamp: stamp.chars().take(15).collect(), why, dir: saves.join(rel), from });
        }
    }
    l.sort_by(|a, b| b.stamp.cmp(&a.stamp).then(a.save.cmp(&b.save)));
    l
}

fn copy_dir(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for e in std::fs::read_dir(from)? {
        let e = e?;
        let target = to.join(e.file_name());
        if e.file_type()?.is_dir() {
            copy_dir(&e.path(), &target)?;
        } else {
            std::fs::copy(e.path(), &target)?;
        }
    }
    Ok(())
}

/// A place for a new backup of a save (two within one second stand beside each other).
fn place(backups: &Path, why: &str) -> PathBuf {
    let stamp = dsconfig::utc_stamp();
    let names = std::iter::once(format!("{stamp}{why}")).chain((2..).map(|k| format!("{stamp}{why}-{k}")));
    names.map(|n| backups.join(n)).find(|p| !p.exists()).unwrap()
}

/// Copies a save there and says whether all of it is there (a copy with a part missing is taken away again).
fn keep(save: &Path, to: &Path) -> std::io::Result<()> {
    copy_dir(save, to).inspect_err(|_| {
        let _ = std::fs::remove_dir_all(to);
    })
}

/// Puts a backup back over its save. The save as it is now is kept as a backup first; where something fails it stays, or comes back.
pub fn restore(b: &Backup) -> std::io::Result<()> {
    // (Beside it first, whole; then it takes the save's place in two renames.)
    let part = |n: &str| b.dir.with_file_name(format!(".{}-{n}", b.dir.file_name().unwrap_or_default().to_string_lossy()));
    let (new, old) = (part("restoring"), part("replaced"));
    for p in [&new, &old] {
        let _ = std::fs::remove_dir_all(p);
    }
    keep(&b.from, &new)?;
    if b.dir.is_dir() {
        keep(&b.dir, &place(b.from.parent().unwrap_or(&b.from), "-before-restore")).and_then(|_| std::fs::rename(&b.dir, &old)).inspect_err(|_| {
            let _ = std::fs::remove_dir_all(&new);
        })?;
    }
    std::fs::rename(&new, &b.dir).inspect_err(|_| {
        let _ = std::fs::rename(&old, &b.dir);
        let _ = std::fs::remove_dir_all(&new);
    })?;
    let _ = std::fs::remove_dir_all(&old);
    Ok(())
}

/// Keeps a copy of every save there is. How many.
pub fn back_up(saves: &Path) -> std::io::Result<usize> {
    let mut n = 0;
    for dir in dsconfig::saves::find(&saves.join(USER)) {
        let Ok(rel) = dir.strip_prefix(saves) else { continue };
        keep(&dir, &place(&backups_root(saves).join(rel), "-by-hand"))?;
        n += 1;
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_backup_comes_back_and_what_it_replaced_is_kept() {
        let d = std::env::temp_dir().join(format!("launcher-saves-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let saves = d.join("saves");
        let save = saves.join(USER).join("PPSA01341").join("SAVEDATA0PlayerProfile0");
        std::fs::create_dir_all(save.join("sce_sys")).unwrap();
        std::fs::write(save.join("USR-DATA"), "one").unwrap();
        std::fs::write(save.join("sce_sys").join("param.bin"), "p").unwrap();
        assert_eq!((back_up(&saves).unwrap(), backups(std::slice::from_ref(&saves)).len()), (1, 1));
        std::fs::write(save.join("USR-DATA"), "two").unwrap();
        std::fs::write(save.join("later"), "x").unwrap();
        let l = backups(std::slice::from_ref(&saves));
        assert_eq!((l[0].save.as_str(), l[0].why, l[0].stamp.len()), ("Characters", Why::ByHand, 15));
        restore(&l[0]).unwrap();
        // Whole as it was: nothing of the later state stays beside it, and that is a backup now.
        assert_eq!(std::fs::read_to_string(save.join("USR-DATA")).unwrap(), "one");
        assert!(!save.join("later").exists() && save.join("sce_sys").join("param.bin").is_file());
        let l = backups(std::slice::from_ref(&saves));
        let kept = l.iter().find(|b| b.why == Why::Restore).unwrap();
        assert_eq!((l.len(), std::fs::read_to_string(kept.from.join("USR-DATA")).unwrap().as_str(), kept.from.join("later").is_file()), (2, "two", true));
        assert_eq!(folders(save.parent().unwrap()), [save.clone()]);
        // One the game made as it ran, and one before an import.
        std::fs::create_dir_all(backups_root(&saves).join("1/PPSA01341/SAVEDATA0OptionsProfile0/20260101-101010-before-import-2")).unwrap();
        std::fs::create_dir_all(backups_root(&saves).join("1/PPSA01341/SAVEDATA0OptionsProfile0/20260101-101011")).unwrap();
        let l = backups(std::slice::from_ref(&saves));
        assert_eq!(l[2..].iter().map(|b| (b.save.as_str(), b.why)).collect::<Vec<_>>(), [("Options", Why::Playing), ("Options", Why::Import)]);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
