//! Moves the folder of prepared shaders, logs and the game's working folders to another drive or folder (issues #41 and #19, a full C: drive): the General page's Move. Within one drive the
//! folder is renamed. To another drive its files are copied, each checked by its size, and only then does the settings folder's `cache-folder.txt` name the new folder (removed when the default
//! is chosen again), the programs the launcher starts are handed it (`DSPORT_CACHE`) and the old folder goes. A failed or stopped copy removes what it made and leaves the files where they were.
//! A chosen folder that already holds Regaliant's files is used as it is (the system installed anew, a drive moved by hand). Only the installed layout: a portable copy keeps its files beside it.

use crate::log::Failed;
use dsconfig::paths::{self, Paths};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// Room left on the new drive beyond the files (logs and shaders grow while the game runs).
const MARGIN: u64 = 512 << 20;

/// What came of a move.
#[derive(Clone, Debug, PartialEq)]
pub struct Moved {
    pub to: PathBuf,
    /// The old folder couldn't go.
    pub left: Option<PathBuf>,
}

/// The folder the processes the launcher starts use (they inherit its environment): one answer
/// for all of them, also when the record changes while they run.
pub fn hand_over(dir: &Path) {
    // SAFETY: Windows guards the process's environment block with its own lock (the std
    // functions call SetEnvironmentVariableW and GetEnvironmentVariableW and take std's lock as
    // well), and nothing in the launcher reads the environment through the C runtime.
    unsafe { std::env::set_var(paths::CACHE_ENV, dir) };
}

/// The folder Regaliant's files go to for a picked folder, and the folder the record names: a
/// picked folder named Regaliant is taken as that folder itself (not a Regaliant folder in it).
fn target(picked: &Path) -> (PathBuf, PathBuf) {
    match (picked.file_name(), picked.parent()) {
        (Some(n), Some(parent)) if n.to_string_lossy().eq_ignore_ascii_case(paths::APP_FOLDER) => (parent.to_path_buf(), picked.to_path_buf()),
        _ => (picked.to_path_buf(), picked.join(paths::APP_FOLDER)),
    }
}

/// `p` spelled one way for comparisons: its nearest existing folder resolved (drive letters,
/// links, `..`), the rest appended, lower case, no trailing separator.
fn norm(p: &Path) -> String {
    let mut base = p.to_path_buf();
    let mut rest = Vec::new();
    loop {
        if let Ok(mut c) = std::fs::canonicalize(&base) {
            for r in rest.iter().rev() {
                c.push(r);
            }
            return c.to_string_lossy().to_lowercase().trim_end_matches('\\').to_string();
        }
        match (base.file_name().map(|n| n.to_os_string()), base.parent()) {
            (Some(n), Some(parent)) => {
                rest.push(n);
                base = parent.to_path_buf();
            }
            _ => return p.to_string_lossy().to_lowercase().trim_end_matches('\\').to_string(),
        }
    }
}

/// Whether `a` is `b` or inside it.
fn inside(a: &Path, b: &Path) -> bool {
    let (a, b) = (norm(a), norm(b));
    a == b || a.strip_prefix(&b).is_some_and(|r| r.starts_with('\\'))
}

/// Why Regaliant's files cannot go to `to` (from `from`), if they cannot.
fn refuse(from: &Path, to: &Path, game: Option<&Path>, user: &Path) -> Option<&'static str> {
    if norm(to) == norm(from) {
        return Some("They are in that folder already.");
    }
    if inside(to, from) || inside(from, to) || inside(to, user) || inside(user, to) || game.is_some_and(|g| inside(to, g) || inside(g, from)) {
        return Some("That folder can't be used. Choose one apart from the game and the port.");
    }
    None
}

/// Whether `p` is a folder with something in it.
fn non_empty(p: &Path) -> bool {
    std::fs::read_dir(p).is_ok_and(|mut r| r.next().is_some())
}

/// Whether `p` holds Regaliant's files (its prepared shaders, logs or working folders).
fn is_regaliant(p: &Path) -> bool {
    ["shaders", "logs", "runtime"].iter().any(|d| p.join(d).is_dir())
}

/// The bytes of the files in `p`.
fn tree_size(p: &Path) -> u64 {
    let Ok(rd) = std::fs::read_dir(p) else { return 0 };
    rd.flatten()
        .map(|e| match e.file_type() {
            Ok(t) if t.is_dir() => tree_size(&e.path()),
            Ok(_) => e.metadata().map_or(0, |m| m.len()),
            Err(_) => 0,
        })
        .sum()
}

/// Copies the folder `from` into `to` (not there, or empty): every file, each checked by its
/// size, `copied` counting the bytes, `cancel` stopping before the next file. A link is refused
/// (its target would not move with it). Errors name the file.
fn copy_tree(from: &Path, to: &Path, copied: &AtomicU64, cancel: &AtomicBool) -> Result<(), String> {
    let mut stack = vec![PathBuf::new()];
    while let Some(rel) = stack.pop() {
        let (src, dst) = (from.join(&rel), to.join(&rel));
        std::fs::create_dir_all(&dst).map_err(|e| format!("{}, {e}", dst.display()))?;
        for e in std::fs::read_dir(&src).map_err(|e| format!("{}, {e}", src.display()))? {
            if cancel.load(Relaxed) {
                return Err("stopped".into());
            }
            let e = e.map_err(|e| format!("{}, {e}", src.display()))?;
            let s = e.path();
            let t = e.file_type().map_err(|e| format!("{}, {e}", s.display()))?;
            if t.is_symlink() {
                return Err(format!("{} is a link, which is not moved", s.display()));
            }
            if t.is_dir() {
                stack.push(rel.join(e.file_name()));
                continue;
            }
            let d = dst.join(e.file_name());
            let n = std::fs::copy(&s, &d).map_err(|e| format!("{}, {e}", s.display()))?;
            let m = std::fs::metadata(&d).map_err(|e| format!("{}, {e}", d.display()))?.len();
            if m != n {
                return Err(format!("{}, {m} bytes written of {n}", d.display()));
            }
            copied.fetch_add(n, Relaxed);
        }
    }
    Ok(())
}

/// Records `to` as the folder (`chosen` is the folder the record names; the default folder is
/// recorded by removing the record).
fn record(user: &Path, chosen: &Path, to: &Path) -> Result<(), String> {
    let r = if norm(to) == norm(&Paths::default_cache()) { paths::clear_cache_pointer(user) } else { paths::write_cache_pointer(user, chosen) };
    r.map_err(|e| format!("{}, {e}", user.join(paths::CACHE_POINTER).display()))
}

/// Removes the old folder (only a folder named Regaliant). What couldn't go.
fn remove_old(from: &Path) -> Option<PathBuf> {
    if !from.file_name().is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(paths::APP_FOLDER)) {
        return Some(from.to_path_buf());
    }
    (std::fs::remove_dir_all(from).is_err() && from.exists()).then(|| from.to_path_buf())
}

/// Within one drive: the folder renamed to `to` (an empty `to` taken out first). False when
/// that cannot be done (another drive, files in use): the copy does it then.
fn rename(from: &Path, to: &Path) -> bool {
    if !from.is_dir() {
        return false;
    }
    if to.is_dir() && !non_empty(to) {
        let _ = std::fs::remove_dir(to);
    }
    std::fs::rename(from, to).is_ok()
}

/// The move to a folder the player picked, from its start to its end. `far` is told how far it is; it stops before the next file once `stop` says so.
pub fn go(p: &Paths, picked: &Path, far: &(dyn Fn(f32) + Sync), stop: &AtomicBool) -> Result<Moved, Failed> {
    let from = &p.cache;
    let (chosen, to) = target(picked);
    if let Some(why) = refuse(from, &to, p.chosen_game().as_deref(), &p.user) {
        return Err(Failed(why, format!("{} was picked", to.display())));
    }
    let noted = |e: String| Failed("The folder can't be changed. The disk may be full.", e);
    // (A Regaliant folder with files there already: used as it is, or left alone.)
    if non_empty(&to) {
        if !is_regaliant(&to) {
            return Err(Failed("That folder holds other files. Choose another one.", format!("{} was picked", to.display())));
        }
        record(&p.user, &chosen, &to).map_err(noted)?;
        return Ok(Moved { to, left: Some(from.clone()).filter(|f| non_empty(f)) });
    }
    // Within one drive: at once.
    if rename(from, &to) {
        return match record(&p.user, &chosen, &to) {
            Ok(()) => Ok(Moved { to, left: None }),
            Err(e) => {
                let _ = std::fs::rename(&to, from);
                Err(noted(e))
            }
        };
    }
    let total = tree_size(from);
    if crate::sys::free_space(&chosen).is_some_and(|f| f < total + MARGIN) {
        return Err(Failed("There isn't enough room there.", format!("{} has too little room for {}", chosen.display(), crate::sys::gb(total))));
    }
    // To another drive: copied, checked and recorded, then the old folder goes.
    let (copied, done) = (AtomicU64::new(0), AtomicBool::new(false));
    let r = std::thread::scope(|s| {
        s.spawn(|| {
            while !done.load(Relaxed) {
                far(copied.load(Relaxed) as f32 / total.max(1) as f32);
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
        });
        let r = copy_tree(from, &to, &copied, stop).and_then(|_| if stop.load(Relaxed) { Err("stopped".into()) } else { record(&p.user, &chosen, &to) });
        done.store(true, Relaxed);
        r
    });
    if let Err(e) = r {
        // (What it made goes: `to` was not there or empty.)
        let _ = std::fs::remove_dir_all(&to);
        return Err(Failed(if stop.load(Relaxed) { "Stopped. Everything is where it was." } else { "The folder can't be moved. Everything is where it was." }, e));
    }
    Ok(Moved { left: remove_old(from), to })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("launcher-cachemove-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn targets_and_refusals() {
        assert_eq!(target(Path::new("E:\\Games")), (PathBuf::from("E:\\Games"), PathBuf::from("E:\\Games\\Regaliant")));
        assert_eq!(target(Path::new("E:\\regaliant")), (PathBuf::from("E:\\"), PathBuf::from("E:\\regaliant")));
        assert_eq!(target(Path::new("E:\\")), (PathBuf::from("E:\\"), PathBuf::from("E:\\Regaliant")));
        let d = tmp("refuse");
        let from = d.join("Local").join("Regaliant");
        let user = d.join("Roaming").join("Regaliant");
        std::fs::create_dir_all(&from).unwrap();
        std::fs::create_dir_all(&user).unwrap();
        let game = d.join("Game");
        std::fs::create_dir_all(&game).unwrap();
        // (One spelling: case, a trailing separator, `..`.)
        assert!(refuse(&from, &d.join("LOCAL").join("regaliant\\"), None, &user).is_some());
        assert!(refuse(&from, &d.join("Game").join("..").join("Local").join("Regaliant"), None, &user).is_some());
        assert!(refuse(&from, &from.join("Regaliant"), None, &user).is_some());
        assert!(refuse(&from, &d.join("Roaming").join("Regaliant"), None, &user).is_some());
        assert!(refuse(&from, &game.join("Regaliant"), Some(&game), &user).is_some());
        assert!(refuse(&from, &d.join("Other").join("Regaliant"), Some(&game), &user).is_none());
        assert!(inside(&d.join("a").join("b"), &d.join("A")));
        assert!(!inside(&d.join("ab"), &d.join("a")));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn copies_every_file_and_stops() {
        let d = tmp("copy");
        let from = d.join("from");
        for (f, n) in [("a.txt", 10usize), ("logs/20261201-1/dsport.log", 5000), ("shaders/pipelines/x.bin", 70_000), ("empty/.keep", 0)] {
            let p = from.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, vec![7u8; n]).unwrap();
        }
        std::fs::create_dir_all(from.join("bare")).unwrap();
        let to = d.join("to").join("Regaliant");
        let copied = AtomicU64::new(0);
        copy_tree(&from, &to, &copied, &AtomicBool::new(false)).unwrap();
        assert_eq!(copied.load(Relaxed), 75_010);
        assert_eq!(tree_size(&to), tree_size(&from));
        assert!(to.join("bare").is_dir() && to.join("empty").join(".keep").is_file());
        assert_eq!(std::fs::read(to.join("shaders/pipelines/x.bin")).unwrap(), vec![7u8; 70_000]);
        assert!(is_regaliant(&to) && !is_regaliant(&from.join("logs")));
        let stopped = d.join("stopped");
        assert_eq!(copy_tree(&from, &stopped, &AtomicU64::new(0), &AtomicBool::new(true)), Err("stopped".into()));
        assert_eq!(remove_old(&d.join("from")), Some(d.join("from")));
        assert!(remove_old(&to).is_none() && !to.exists());
        let _ = std::fs::remove_dir_all(&d);
    }
    #[test]
    fn a_move_is_written_down_and_a_filled_folder_is_used_as_it_is() {
        let d = tmp("go");
        let p = Paths { layout: paths::Layout::Installed, exe_dir: d.join("port"), user: d.join("Roaming").join("Regaliant"), cache: d.join("Local").join("Regaliant"), root: None };
        std::fs::create_dir_all(p.cache.join("shaders")).unwrap();
        std::fs::write(p.cache.join("shaders").join("a.bin"), "x").unwrap();
        let (none, stop) = (|_: f32| {}, AtomicBool::new(false));
        let new = d.join("Other");
        std::fs::create_dir_all(&new).unwrap();
        let m = go(&p, &new, &none, &stop).unwrap();
        assert_eq!(m, Moved { to: new.join("Regaliant"), left: None });
        assert!(!p.cache.exists() && m.to.join("shaders").join("a.bin").is_file());
        assert_eq!(paths::read_cache_pointer(&p.user).unwrap(), Some(m.to.clone()));
        // The new one is this copy's from now on; back to a folder that holds other things: refused.
        let q = Paths { cache: m.to.clone(), ..p.clone() };
        assert_eq!(go(&q, &new, &none, &stop).unwrap_err().0, "They are in that folder already.");
        std::fs::create_dir_all(d.join("Full").join("Regaliant")).unwrap();
        std::fs::write(d.join("Full").join("Regaliant").join("mine.txt"), "x").unwrap();
        assert!(go(&q, &d.join("Full"), &none, &stop).unwrap_err().0.contains("other files"));
        // One that holds Regaliant's own files is taken as it is, and the old one stays.
        std::fs::create_dir_all(d.join("Before").join("Regaliant").join("logs")).unwrap();
        let m = go(&q, &d.join("Before"), &none, &stop).unwrap();
        assert_eq!((m.left, q.cache.join("shaders").join("a.bin").is_file()), (Some(q.cache.clone()), true));
        let _ = std::fs::remove_dir_all(&d);
    }
}
