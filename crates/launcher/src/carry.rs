//! A new version goes on where the one before it left off.
//!
//! As a download comes, the player's things lie in the system's places for them (`dsconfig::paths`), which every version reads: there is nothing to do. A portable copy has them in its own
//! folder, so a new version unzipped into another folder beside it would begin empty, or with what an installed copy had long ago. So at its first start the launcher looks for the copy that was
//! used last, in the folders beside its own and in the system's places, and where that is another one than its own takes over what is the player's: settings, keys, the game's place, saves and
//! their backups, achievements, add-ons, NVIDIA's files, and the shaders made for this card (`shaders`, minutes of work). Everything is copied. Nothing is changed or taken away there, and
//! nothing that is here already is written over. Game files are never copied: the settings say where they are.
//!
//! Only a copy that is new does so. One with things of its own in its folder isn't, nor one that has been started before with the things in the system's places (`STARTED` there names them), nor
//! one an update has put in place: whoever plays with two copies in turn keeps two.
//!
//! (After the owner's other ports: docs/PROVENANCE.md.)

use crate::{dlss, uninstall};
use dsconfig::paths::{GAME_EXE, LAUNCHER_EXE, Layout, PORTABLE_MARKER, Paths};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// What isn't taken along: what is made anew, what is only true of the copy it is in, and the shaders, which are taken by themselves.
const ITS_OWN: [&str; 15] = [
    "shaders", "logs", "runtime", "update", "running.txt", "shader-progress.txt", "shader-progress.stop", "game-whole.txt", "safe-mode-display.txt", "save-folder.txt", "save-folders.txt", "cache-folder.txt", "shortcuts.txt", STAGE, STARTED,
];
/// What is half written, by the ends of the names.
const HALF: [&str; 4] = [".new", ".part", ".tmp", ".stop"];
/// All of it is put together here first.
const STAGE: &str = ".taken-over";
/// The folders of the copies that were started with the things in the system's places, a line each, beside the settings there.
const STARTED: &str = "copies.txt";
const ADDONS: &str = "Add-ons";

/// The copy that was used last, and it isn't this one.
#[derive(Clone, Debug)]
pub struct Earlier {
    pub paths: Paths,
    used: String,
}

/// Something of the player's is there.
fn has_things(p: &Paths) -> bool {
    p.settings_file().is_file() || p.game_file().is_file() || !dsconfig::saves::find(&p.saves()).is_empty()
}
/// When a copy was used last, as the port's files are named by the time: its newest session, or the newest of what it wrote.
fn last_used(p: &Paths) -> String {
    let session = std::fs::read_dir(p.logs()).into_iter().flatten().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| n.len() >= 15 && n.as_bytes()[8] == b'-' && n.starts_with("20"));
    let files = [p.settings_file(), p.game_file()].into_iter().chain(dsconfig::saves::find(&p.saves()).into_iter().map(|d| d.join("USR-DATA")));
    let written = files.filter_map(|f| f.metadata().and_then(|m| m.modified()).ok()?.duration_since(std::time::UNIX_EPOCH).ok()).map(|t| dsconfig::stamp_of(t.as_secs() as i64));
    session.map(|n| n[..15].to_string()).chain(written).max().unwrap_or_default()
}
fn portable(folder: &Path) -> Paths {
    let user = folder.join("user");
    Paths { layout: Layout::Portable, exe_dir: folder.to_path_buf(), cache: user.clone(), user, root: None }
}

/// What came of it at a start.
#[derive(Clone, Debug)]
pub enum Carried {
    /// There was nothing to take over.
    Nothing,
    /// The copy before is still running: later.
    Later,
    Done(Earlier),
    /// Not all of it, and why.
    Failed(String),
}
/// This copy's places, with the things of the one before taken over where it is new. (`updated`: an update has just put it in place.)
pub fn here(p: Paths, updated: bool) -> (Paths, Carried) {
    // (Not where everything was given a place of its own.)
    if std::env::var_os("DSPORT_HOME").is_some_and(|h| !h.is_empty()) {
        return (p, Carried::Nothing);
    }
    let installed = Paths::installed(&p.exe_dir);
    let Some(e) = find(&p, &installed).filter(|_| !updated) else {
        note_start(&p);
        return (p, Carried::Nothing);
    };
    if crate::sys::game_in(&e.paths.exe_dir) {
        return (p, Carried::Later);
    }
    match take(&e, &p) {
        Ok(p) => (p, Carried::Done(e)),
        Err(why) => (Paths::for_exe(&p.exe_dir.join(LAUNCHER_EXE)), Carried::Failed(why)),
    }
}

/// This copy was started before with the things in the system's places.
fn started(p: &Paths) -> bool {
    std::fs::read_to_string(p.user.join(STARTED)).unwrap_or_default().lines().any(|l| Path::new(l.trim()) == p.exe_dir)
}
fn note_start(p: &Paths) {
    if p.layout == Layout::Installed && !started(p) {
        // (The last twenty will do.)
        let known = std::fs::read_to_string(p.user.join(STARTED)).unwrap_or_default();
        let mut l: Vec<&str> = known.lines().collect();
        let here = p.exe_dir.to_string_lossy();
        l.push(&here);
        let _ = std::fs::create_dir_all(&p.user).and_then(|_| std::fs::write(p.user.join(STARTED), l[l.len().saturating_sub(20)..].join("\n") + "\n"));
    }
}

/// The copy to go on from, for the one in `p`. None: this one has its own things, or there is no other. (Not for a build in its project.)
fn find(p: &Paths, installed: &Paths) -> Option<Earlier> {
    if p.layout == Layout::Dev {
        return None;
    }
    // (What the system's places hold is this copy's own, unless it is portable.)
    let mine = has_things(p);
    if mine && (p.layout == Layout::Portable || started(p)) {
        return None;
    }
    let here = p.exe_dir.canonicalize().ok();
    let beside = p.exe_dir.parent().and_then(|d| std::fs::read_dir(d).ok()).into_iter().flatten().flatten().map(|e| e.path());
    let mut l: Vec<Paths> = beside.filter(|d| d.join(PORTABLE_MARKER).is_file() && (d.join(GAME_EXE).is_file() || d.join(LAUNCHER_EXE).is_file()) && d.canonicalize().ok() != here).map(|d| portable(&d)).collect();
    if p.layout == Layout::Portable {
        l.push(installed.clone());
    }
    let e = l.into_iter().filter(has_things).map(|paths| Earlier { used: last_used(&paths), paths }).max_by(|a, b| a.used.cmp(&b.used))?;
    (!mine || e.used > last_used(p)).then_some(e)
}

/// Copies a folder or a file whole. Links inside are left out: what they lead to isn't this copy's.
fn copy(from: &Path, to: &Path) -> io::Result<()> {
    if from.is_dir() {
        std::fs::create_dir_all(to)?;
        for e in std::fs::read_dir(from)? {
            let e = e?;
            if !e.file_type()?.is_symlink() {
                copy(&e.path(), &to.join(e.file_name()))?;
            }
        }
        return Ok(());
    }
    let n = std::fs::copy(from, to)?;
    if std::fs::metadata(to)?.len() == n { Ok(()) } else { Err(io::Error::other("not all of it was written")) }
}
/// Moves what lies in one folder to another. What is there already stays as it is.
fn settle(from: &Path, to: &Path) -> io::Result<()> {
    if !to.exists() {
        return std::fs::rename(from, to);
    }
    if from.is_dir() && to.is_dir() {
        for e in std::fs::read_dir(from)? {
            let e = e?;
            settle(&e.path(), &to.join(e.file_name()))?;
        }
    }
    Ok(())
}

/// Takes over what is the player's, all but the shaders. This copy's places from then on (what was portable stays so). An error: this copy is as new as before, and the next start tries again.
fn take(e: &Earlier, p: &Paths) -> Result<Paths, String> {
    let to = if p.layout == Layout::Portable { p.clone() } else { portable(&p.exe_dir) };
    let stage = to.user.join(STAGE);
    let r = (|| -> io::Result<()> {
        let _ = std::fs::remove_dir_all(&stage);
        std::fs::create_dir_all(&stage)?;
        let game = e.paths.chosen_game();
        let mut names = Vec::new();
        for x in std::fs::read_dir(&e.paths.user)? {
            let name = x?.file_name().to_string_lossy().into_owned();
            let from = e.paths.user.join(&name);
            let own = ITS_OWN.iter().any(|o| name.eq_ignore_ascii_case(o)) || HALF.iter().any(|h| name.to_ascii_lowercase().ends_with(h));
            // (A player may have put the game itself in there.)
            if !own && !uninstall::protected(&from, game.as_deref()) {
                copy(&from, &stage.join(&name))?;
                names.push(name);
            }
        }
        // Where the saves are, if that is a folder of the player's choice, and where they were before.
        dsconfig::savefolder::taken_over(&e.paths, &to, &stage)?;
        names.extend(["save-folder.txt", "save-folders.txt"].map(String::from).into_iter().filter(|n| stage.join(n).is_file()));
        // What is the player's beside the programs: add-ons, and NVIDIA's files. (Only what this copy hasn't got.)
        let beside = [ADDONS.to_string()].into_iter().chain([dlss::FILE, dlss::FG_FILE].map(|f| format!("upscalers/{f}")));
        for n in beside.filter(|n| e.paths.exe_dir != to.exe_dir && e.paths.exe_dir.join(n).exists() && !to.exe_dir.join(n).exists()) {
            let part = to.exe_dir.join(format!("{n}.part"));
            std::fs::create_dir_all(part.parent().unwrap_or(&to.exe_dir))?;
            copy(&e.paths.exe_dir.join(&n), &part)?;
            std::fs::rename(&part, to.exe_dir.join(&n))?;
        }
        // (With any of these last ones a copy isn't new any more.)
        names.sort_by_key(|n| (matches!(n.as_str(), "saves" | "game.txt" | "pcsettings.txt"), n == "pcsettings.txt"));
        for n in &names {
            settle(&stage.join(n), &to.user.join(n))?;
        }
        if p.layout != Layout::Portable {
            std::fs::write(to.exe_dir.join(PORTABLE_MARKER), "")?;
        }
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&stage);
    r.map(|_| to).map_err(|e| e.to_string())
}

/// The shaders made for this card by the copy before: where they are, and where they go. None: there are none, or this copy has its own.
pub fn shaders(e: &Earlier, p: &Paths) -> Option<(PathBuf, PathBuf)> {
    let (from, to) = (e.paths.shaders().join("made"), p.shaders().join("made"));
    (from.is_dir() && !to.exists()).then_some((from, to))
}
/// Takes those over too. `far`: how much is done, 0 to 1. (Whole or not at all: without them the game makes them anew.)
pub fn take_shaders(from: &Path, to: &Path, far: &dyn Fn(f32), stop: &AtomicBool) -> Result<(), String> {
    let part = to.with_extension("part");
    let _ = std::fs::remove_dir_all(&part);
    let r = (|| -> Result<(), String> {
        let files: Vec<(PathBuf, u64)> = std::fs::read_dir(from).map_err(|e| e.to_string())?.flatten().filter_map(|e| Some((e.path(), e.metadata().ok().filter(|m| m.is_file())?.len()))).collect();
        let all: u64 = files.iter().map(|f| f.1).sum();
        if crate::sys::free_space(to).is_some_and(|f| f < all + (4 << 30)) {
            return Err("there is too little room for them".into());
        }
        std::fs::create_dir_all(&part).map_err(|e| e.to_string())?;
        let mut done = 0u64;
        for (f, _) in &files {
            let (mut a, mut b) = (std::fs::File::open(f).map_err(|e| e.to_string())?, std::fs::File::create(part.join(f.file_name().unwrap_or_default())).map_err(|e| e.to_string())?);
            let mut piece = vec![0u8; 8 << 20];
            loop {
                let n = io::Read::read(&mut a, &mut piece).map_err(|e| e.to_string())?;
                if n == 0 {
                    break;
                }
                if stop.load(Relaxed) {
                    return Err("stopped".into());
                }
                io::Write::write_all(&mut b, &piece[..n]).map_err(|e| e.to_string())?;
                done += n as u64;
                far(done as f32 / all.max(1) as f32);
            }
        }
        std::fs::rename(&part, to).map_err(|e| e.to_string())
    })();
    if r.is_err() {
        let _ = std::fs::remove_dir_all(&part);
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put(p: &Path, text: &str) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }
    fn read(p: PathBuf) -> Option<String> {
        std::fs::read_to_string(p).ok()
    }
    /// Every file below a folder with what is in it, for seeing that nothing there was touched.
    fn all(d: &Path) -> Vec<(PathBuf, String)> {
        let mut l: Vec<(PathBuf, String)> = std::fs::read_dir(d).unwrap().flatten().flat_map(|e| if e.path().is_dir() { all(&e.path()) } else { vec![(e.path(), read(e.path()).unwrap())] }).collect();
        l.sort();
        l
    }

    #[test]
    fn a_portable_copy_goes_on_in_a_new_folder() {
        let t = std::env::temp_dir().join(format!("launcher-carry-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&t);
        let (old, older, new) = (t.join("Regaliant-0.2.3"), t.join("Regaliant-0.2.0"), t.join("Regaliant-0.3.0"));
        for (d, day) in [(&older, "20301101-100000"), (&old, "20301201-100000")] {
            put(&d.join(GAME_EXE), "");
            put(&d.join(PORTABLE_MARKER), "");
            put(&d.join("user/pcsettings.txt"), day);
            put(&d.join("user/logs").join(day).join("dsport.log"), "log");
        }
        let save = "saves/1/PPSA01341/SAVEDATA0PlayerProfile0/USR-DATA";
        for (n, what) in [
            ("game.txt", "D:\\Game"), (save, "save"), ("save-backups/1/x/USR-DATA", "backup"), ("achievements.txt", "3"), ("controls.txt", "keys"), ("save-folder.txt", &old.join("user/saves").display().to_string()), ("save-folders.txt", &format!("a print\t{}\n", old.join("user/saves").display())), ("own-save-folder.txt", "E:\\Cloud\\saves\n"), ("running.txt", "pid 1"), ("Add-ons/a.pkg", "addon"),
            ("shaders/made/pipelines.kept", "made"), ("shaders/native-store/x", "of no use"), ("controls.txt.new", "half"), ("mine.zar", "a game"), ("games/PPSA01341-app0/eboot.bin", "a game"),
        ] {
            put(&old.join("user").join(n), what);
        }
        put(&old.join("upscalers").join(dlss::FILE), "dlss");
        // (Another port's folder, and one that was never used.)
        put(&t.join("other/game.exe"), "");
        put(&t.join("other/user/pcsettings.txt"), "0");
        put(&t.join("unused").join(GAME_EXE), "");
        put(&t.join("unused").join(PORTABLE_MARKER), "");
        let before = all(&old);
        put(&new.join(LAUNCHER_EXE), "");
        // As the download comes, with an installed copy that was used before the portable one.
        let system = t.join("system").join("Regaliant");
        let p = Paths { layout: Layout::Installed, exe_dir: new.clone(), user: system.clone(), cache: system.clone(), root: None };
        put(&system.join("pcsettings.txt"), "installed");
        let set = |f: &Path| std::fs::File::options().write(true).open(f).unwrap().set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000)).unwrap();
        set(&system.join("pcsettings.txt"));
        let e = find(&p, &p).unwrap();
        assert_eq!(e.paths.exe_dir, old);
        // (Something of its own is there already.)
        put(&new.join("user/controls.txt"), "its own");
        let q = take(&e, &p).unwrap();
        assert_eq!((q.layout, q.user.clone()), (Layout::Portable, new.join("user")));
        let has = |n: &str| read(new.join("user").join(n));
        assert_eq!(["pcsettings.txt", "game.txt", save, "save-backups/1/x/USR-DATA", "achievements.txt", "Add-ons/a.pkg", "controls.txt"].map(|n| has(n).unwrap()), ["20301201-100000", "D:\\Game", "save", "backup", "3", "addon", "its own"]);
        // Where its saves are is its own folder now, and the one the player picked before is known here too.
        let mine = new.join("user/saves").display().to_string();
        assert_eq!(["save-folder.txt", "save-folders.txt", "own-save-folder.txt"].map(|n| has(n).unwrap().replace('\\', "/")), [format!("{mine}\n"), format!("a print\t{mine}\n"), "E:/Cloud/saves\n".to_string()].map(|t| t.replace('\\', "/")));
        for n in ["running.txt", "logs", "shaders", "controls.txt.new", "mine.zar", "games", STAGE] {
            assert!(!new.join("user").join(n).exists(), "{n}");
        }
        assert!(new.join(PORTABLE_MARKER).is_file() && read(new.join("upscalers").join(dlss::FILE)).as_deref() == Some("dlss"));
        // The shaders by themselves.
        let (from, to) = shaders(&e, &q).unwrap();
        assert!(take_shaders(&from, &to, &|_| {}, &AtomicBool::new(true)).is_err() && !to.exists());
        take_shaders(&from, &to, &|_| {}, &AtomicBool::new(false)).unwrap();
        assert_eq!((has("shaders/made/pipelines.kept").as_deref(), shaders(&e, &q)), (Some("made"), None));
        // Nothing of the old copy, or of the installed one, is other than it was; and it is done once.
        assert_eq!((all(&old), read(system.join("pcsettings.txt")).as_deref()), (before, Some("installed")));
        assert!(find(&q, &p).is_none());

        // One that was started before with the things in the system's places stays with them, whatever was used last.
        note_start(&p);
        note_start(&p);
        assert_eq!((find(&p, &p).is_none(), read(system.join(STARTED))), (true, Some(format!("{}\n", new.display()))));
        std::fs::remove_file(system.join(STARTED)).unwrap();
        assert!(find(&p, &p).is_some());

        // An installed copy that was used later stays the one that counts, and a build in its project takes nothing.
        put(&system.join("logs").join("20310101-000000").join("dsport.log"), "log");
        assert!(find(&p, &p).is_none());
        assert!(find(&Paths { layout: Layout::Dev, user: t.join("none"), ..p.clone() }, &p).is_none());
        // One made portable by hand goes on from whichever was used last as well: the installed one, else a copy beside it.
        let hand = t.join("by hand");
        put(&hand.join(LAUNCHER_EXE), "");
        put(&hand.join(PORTABLE_MARKER), "");
        assert_eq!(find(&portable(&hand), &p).unwrap().paths.user, system);
        assert_eq!(find(&portable(&hand), &Paths { user: t.join("none"), cache: t.join("none"), ..p.clone() }).unwrap().paths.exe_dir, old);
        std::fs::remove_dir_all(&t).unwrap();
    }
}
