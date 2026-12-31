//! Where the player's saves lie, and what happens to them when that changes. The launcher changes it at once, the game at its next start (the runtime's `pcsettings::saves`), both by what is here.
//!
//! The setting Save Folder is a number: the port's own folder, Documents, the system's folder for saved games, or one the player picked (`OWN`, its path is kept in `OWN_FILE`). The folder in use is written down in
//! `save-folder.txt`, by whichever program used it last, and those that were in use before with what lay in them then (`BEFORE`).
//!
//! **No save gets lost when it changes** (the owner, 2026-12-31):
//! - The saves in use go along. They are copied beside their places first, each read back and compared, and only when all of them are there do they take those places. A mark stands there meanwhile (`COMING`), so
//!   that a copy that was cut off half way is never taken for the saves.
//! - Only then is the new folder the one in use. Whatever goes wrong before, a full disk, a drive that is pulled out, the power, leaves the old one in use, and nobody ever changes anything in that.
//! - A folder that holds other saves isn't written over without the player's word (`There::Others`), and then those are kept as backups first. One the saves came from, and in which nothing has changed
//!   since, only holds an older state of the same ones: they go along again. (Once the player takes other saves for theirs, no folder of before holds that any more.) (By the rule the port had until 0.3.2, a folder with any saves in it was simply used. Whoever went back to an earlier one had the state of the day
//!   they had left it.)
//! - A folder that isn't there any more, its drive unplugged, is said and not begun anew (`Begin::Gone`).
//!
//! Only the game's own saves are looked at, copied or replaced, whatever else lies in the folder the player picked, and they get a folder of their own in it (`place`).

use crate::paths::Paths;
use crate::saves::{find, save_name};
use std::collections::BTreeMap;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

/// The setting's number for a folder of the player's own.
pub const OWN: u32 = 3;
const OWN_FILE: &str = "own-save-folder.txt";
const BEFORE: &str = "save-folders.txt";
/// The saves' folders have this one above them, wherever they lie outside the port's own.
const NAME: &str = "Demon's Souls";
/// In a folder that saves are taking their places in just now.
const COMING: &str = "not-all-saves-are-here-yet.txt";
/// A file that is there whole, beside its place.
const NEW: &str = "coming";
/// So long another program may be in the way of one file. (A virus scanner looks at each right after it was written.)
const PATIENCE: Duration = Duration::from_millis(if cfg!(test) { 1200 } else { 4000 });

fn patiently<T>(mut f: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    let until = Instant::now() + PATIENCE;
    loop {
        let from = Instant::now();
        match files::again(&mut f) {
            // (What is settled comes back at once.)
            Err(_) if Instant::now() < until && from.elapsed() > Duration::from_millis(100) => {}
            r => return r,
        }
    }
}

// ---- What is written down ------------------------------------------------------------------------------------------------------------------------------------

fn line(file: &Path) -> Option<PathBuf> {
    files::read_text(file).ok().flatten().map(|s| PathBuf::from(s.trim())).filter(|p| !p.as_os_str().is_empty())
}
/// The folder in use: the one the game or the launcher used last.
pub fn used(p: &Paths) -> Option<PathBuf> {
    line(&p.save_folder_record()).map(|at| at_home(p, at))
}
/// What is written down for the port's own folder is where that was then. A portable copy that was moved, renamed or made from another one has it where it is now. (Told by its last two names, `user/saves`. The same ones
/// can only stand at the end of another place if the player picked another copy's folder.)
fn at_home(p: &Paths, at: PathBuf) -> PathBuf {
    let tail = |d: &Path| d.components().rev().take(2).map(|c| c.as_os_str().to_string_lossy().to_lowercase()).collect::<Vec<_>>();
    let home = p.saves();
    if tail(&at) == tail(&home) && !own(p).is_some_and(|o| same(&o, &at)) { home } else { at }
}
/// The folder the player picked, if they did.
pub fn own(p: &Paths) -> Option<PathBuf> {
    line(&p.user.join(OWN_FILE)).filter(|p| p.is_absolute())
}
pub fn set_own(p: &Paths, to: &Path) -> io::Result<()> {
    std::fs::create_dir_all(&p.user)?;
    files::replace_for_good(&p.user.join(OWN_FILE), format!("{}\n", to.display()).as_bytes())
}
/// The player picked `to`, one of their own: the saves lie there from now on (`go`). An error: nothing has changed.
pub fn go_own(p: &Paths, from: &Path, to: &Path, along: bool) -> io::Result<bool> {
    let before = own(p);
    // (Before the folder is in use, so that it is never in use without being known as the player's.)
    set_own(p, to)?;
    go(p, from, to, along).inspect_err(|_| {
        let _ = match &before {
            Some(b) => set_own(p, b),
            None => std::fs::remove_file(p.user.join(OWN_FILE)),
        };
    })
}
fn use_from_now_on(p: &Paths, dir: &Path) -> io::Result<()> {
    std::fs::create_dir_all(&p.user)?;
    files::replace_for_good(&p.save_folder_record(), format!("{}\n", dir.display()).as_bytes())
}
/// The folders that were in use before, each with what lay in it as it was left (nothing of it, if the saves in use didn't come from there).
fn left(p: &Paths) -> Vec<(String, PathBuf)> {
    let t = files::read_text(&p.user.join(BEFORE)).ok().flatten().unwrap_or_default();
    t.lines().filter_map(|l| l.split_once('\t')).map(|(print, at)| (print.to_string(), at_home(p, PathBuf::from(at.trim())))).collect()
}
/// A new copy of the port goes on with the things of an old one, which are put together in `into` for its own folder: where the saves are, and were before. What lay in the old copy's own folder lies in the new one's.
pub fn taken_over(old: &Paths, new: &Paths, into: &Path) -> io::Result<()> {
    let to = |at: &Path| at.strip_prefix(&old.user).map_or_else(|_| at.to_path_buf(), |way| new.user.join(way));
    if let Some(at) = used(old) {
        std::fs::write(into.join(p_name(&new.save_folder_record())), format!("{}\n", to(&at).display()))?;
    }
    let l: String = left(old).iter().map(|(print, at)| format!("{print}\t{}\n", to(at).display())).collect();
    if l.is_empty() { Ok(()) } else { std::fs::write(into.join(BEFORE), l) }
}
fn p_name(p: &Path) -> PathBuf {
    p.file_name().map(PathBuf::from).unwrap_or_default()
}
/// `goes_on`: the saves used from now on are those of `dir`.
fn leave(p: &Paths, dir: &Path, goes_on: bool) -> io::Result<()> {
    let mut l = left(p);
    l.retain(|x| !same(&x.1, dir));
    l.push((if goes_on { print(dir)? } else { String::new() }, dir.into()));
    if !goes_on {
        l.iter_mut().for_each(|x| x.0.clear());
    }
    let text: String = l.iter().map(|(print, at)| format!("{print}\t{}\n", at.display())).collect();
    files::replace_for_good(&p.user.join(BEFORE), text.as_bytes())
}
/// Every folder this copy of the port has had its saves in, the one in use first: whoever looks for backups finds them in all.
pub fn all(p: &Paths) -> Vec<PathBuf> {
    let mut l: Vec<PathBuf> = Vec::new();
    for d in used(p).into_iter().chain([p.saves()]).chain(left(p).into_iter().rev().map(|x| x.1)) {
        if !l.iter().any(|x| same(x, &d)) {
            l.push(d);
        }
    }
    l
}

/// Whether two paths are one folder. (Windows takes capitals for the same, and either stroke.)
pub fn same(a: &Path, b: &Path) -> bool {
    let of = |p: &Path| {
        let t = p.canonicalize().unwrap_or_else(|_| p.to_path_buf()).display().to_string();
        let t = t.strip_prefix(r"\\?\").unwrap_or(&t).trim_end_matches(['/', '\\']).to_string();
        if cfg!(windows) { t.replace('/', "\\").to_lowercase() } else { t }
    };
    a == b || of(a) == of(b)
}
/// Whether `p` lies in `dir`, or is it.
pub fn within(p: &Path, dir: &Path) -> bool {
    p.ancestors().any(|a| same(a, dir))
}

// ---- The saves in a folder -----------------------------------------------------------------------------------------------------------------------------------

/// `<user>/<title>`: a player's number, and the letters and digits of a game.
fn a_players(user: &str) -> bool {
    !user.is_empty() && user.len() <= 10 && user.bytes().all(|b| b.is_ascii_digit())
}
fn a_title(t: &str) -> bool {
    t.len() == 9 && t.is_ascii() && t[..4].bytes().all(|b| b.is_ascii_uppercase()) && t[4..].bytes().all(|b| b.is_ascii_digit())
}
fn names(dir: &Path) -> Vec<(String, PathBuf)> {
    let mut l: Vec<_> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| (e.file_name().to_string_lossy().into_owned(), e.path())).collect();
    l.sort();
    l
}
/// The folders of the port's own kind there, `<user>/<title>`.
fn titles(dir: &Path) -> Vec<(PathBuf, PathBuf)> {
    let users = names(dir).into_iter().filter(|(n, p)| a_players(n) && p.is_dir());
    users.flat_map(|(u, p)| names(&p).into_iter().filter(|(n, p)| a_title(n) && p.is_dir()).map(move |(t, p)| (Path::new(&u).join(t), p))).collect()
}
/// Every file of the saves in a folder by its way from there. (What the game has begun to write and never finished isn't one; what is whole and waits beside its place is: the runtime's `savedata`.)
fn files_in(dir: &Path) -> io::Result<BTreeMap<PathBuf, PathBuf>> {
    fn into(at: &Path, way: &Path, l: &mut BTreeMap<PathBuf, PathBuf>) -> io::Result<()> {
        for e in std::fs::read_dir(at)? {
            let e = e?;
            let name = e.file_name().to_string_lossy().into_owned();
            let to = way.join(&name);
            if e.file_type()?.is_dir() {
                if at.file_name().is_some_and(|n| n == ".staging") && !at.join(format!("{name}.whole")).exists() {
                    continue;
                }
                into(&e.path(), &to, l)?;
            } else if !name.ends_with(&format!(".{NEW}")) && !name.ends_with(".new") && !name.ends_with(".tmp") {
                l.insert(to, e.path());
            }
        }
        Ok(())
    }
    let mut l = BTreeMap::new();
    for (way, at) in titles(dir) {
        for (name, p) in names(&at).into_iter().filter(|(n, p)| p.is_dir() && (save_name(n).is_some() || n == ".staging" || n == "sdmemory")) {
            into(&p, &way.join(name), &mut l)?;
        }
        for (name, p) in names(&at).into_iter().filter(|(_, p)| p.is_file()) {
            l.insert(way.join(name), p);
        }
    }
    Ok(l)
}
fn is_whole(dir: &Path) -> bool {
    !dir.join(COMING).exists()
}
/// Whether there are saves of the game in the port's own layout, all of them.
pub fn has(dir: &Path) -> bool {
    is_whole(dir) && files_in(dir).is_ok_and(|l| l.keys().any(|f| f.file_name().is_some_and(|n| n == "USR-DATA")))
}
/// What the saves of a folder are, in one number.
fn print(dir: &Path) -> io::Result<String> {
    let mut h = crate::sha::Sha256::new()?;
    for (way, at) in files_in(dir)? {
        let b = files::read(&at)?.unwrap_or_default();
        let way: Vec<String> = way.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
        h.update(format!("{}\n{}\n", way.join("/"), b.len()).as_bytes())?;
        h.update(&b)?;
    }
    Ok(crate::sha::hex(&h.finish()?))
}

/// Where the saves go when the player points at a folder: into one of their own in it, so that they never lie among other things. A folder that holds the port's saves already is taken as it is, or the
/// one of them the player pointed into.
pub fn place(picked: &Path) -> PathBuf {
    let holds = |d: &Path| titles(d).iter().any(|(_, t)| names(t).iter().any(|(n, p)| save_name(n).is_some() && p.join("USR-DATA").is_file()));
    for d in [picked.to_path_buf(), picked.join("saves"), picked.join(NAME).join("saves"), picked.join(NAME), picked.join("Regaliant").join("saves")] {
        if holds(&d) {
            return d;
        }
    }
    if let Some(d) = picked.ancestors().skip(1).take(3).find(|d| holds(d) && titles(d).iter().any(|(_, t)| within(picked, t) || within(t, picked))) {
        return d.into();
    }
    if picked.file_name().is_some_and(|n| n.eq_ignore_ascii_case(NAME)) { picked.join("saves") } else { picked.join(NAME).join("saves") }
}

/// What a folder holds that the saves in use are to go to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum There {
    /// No saves, or some of a copy that was cut off.
    Nothing,
    /// The very same.
    Same,
    /// The state the saves had when they were left there, and nobody has touched them since.
    Older,
    /// Others: the player says which are to be used.
    Others,
}
pub fn there(p: &Paths, from: &Path, to: &Path) -> io::Result<There> {
    if !has(to) {
        return Ok(There::Nothing);
    }
    let now = print(to)?;
    if from.is_dir() && has(from) && print(from)? == now {
        return Ok(There::Same);
    }
    Ok(if left(p).iter().any(|(print, at)| !print.is_empty() && *print == now && same(at, to)) { There::Older } else { There::Others })
}

// ---- The change ----------------------------------------------------------------------------------------------------------------------------------------------

fn beside(at: &Path) -> PathBuf {
    let mut n = at.as_os_str().to_owned();
    n.push(format!(".{NEW}"));
    n.into()
}
/// Copies one file beside its place there, on the disk and read back.
fn bring(from: &Path, to: &Path) -> io::Result<()> {
    use io::Write;
    let b = patiently(|| std::fs::read(from))?;
    let new = beside(to);
    patiently(|| std::fs::create_dir_all(to.parent().unwrap_or(to)))?;
    patiently(|| {
        let mut f = std::fs::File::create(&new)?;
        f.write_all(&b)?;
        // (It is as old as it was: the game shows when a save was made.)
        if let Ok(t) = std::fs::metadata(from).and_then(|m| m.modified()) {
            let _ = f.set_modified(t);
        }
        f.sync_all()
    })?;
    if patiently(|| std::fs::read(&new))? != b {
        return Err(io::Error::other(format!("{} came out differently there", from.display())));
    }
    Ok(())
}
/// Whether the port can write there at all.
fn writable(dir: &Path) -> io::Result<()> {
    patiently(|| std::fs::create_dir_all(dir))?;
    let f = dir.join(format!("write-test-{}.{NEW}", std::process::id()));
    let r = patiently(|| std::fs::write(&f, "x"));
    let _ = patiently(|| std::fs::remove_file(&f));
    r
}
/// The backups of a folder of saves lie beside it.
pub fn backups_root(saves: &Path) -> PathBuf {
    saves.parent().unwrap_or(saves).join("save-backups")
}
/// Keeps the saves of a folder as backups. An error: not all of them are.
fn keep(dir: &Path) -> io::Result<()> {
    let stamp = crate::utc_stamp();
    for save in find(dir) {
        let Ok(way) = save.strip_prefix(dir) else { continue };
        let root = backups_root(dir).join(way);
        let to = (1..).map(|k| root.join(if k == 1 { format!("{stamp}-before-move") } else { format!("{stamp}-before-move-{k}") })).find(|p| !p.exists()).unwrap();
        let mut l = BTreeMap::new();
        fn into(at: &Path, way: &Path, l: &mut BTreeMap<PathBuf, PathBuf>) -> io::Result<()> {
            for e in std::fs::read_dir(at)? {
                let e = e?;
                let to = way.join(e.file_name());
                if e.file_type()?.is_dir() { into(&e.path(), &to, l)? } else { drop(l.insert(to, e.path())) }
            }
            Ok(())
        }
        into(&save, Path::new(""), &mut l)?;
        let all = l.iter().try_for_each(|(way, at)| {
            let to = to.join(way);
            bring(at, &to)?;
            patiently(|| std::fs::rename(beside(&to), &to))
        });
        if let Err(e) = all {
            let _ = std::fs::remove_dir_all(&to);
            return Err(e);
        }
    }
    Ok(())
}

/// The saves lie in `to` from now on, those of `from` with them if they go `along`. Whether any did. An error: nothing has changed, and `from` stays the folder in use.
pub fn go(p: &Paths, from: &Path, to: &Path, along: bool) -> io::Result<bool> {
    writable(to)?;
    let l = if along && from.is_dir() && !same(from, to) { files_in(from)? } else { BTreeMap::new() };
    if !l.is_empty() {
        // What a change that was cut off has left beside the places goes first.
        for (_, t) in titles(to) {
            fn sweep(at: &Path) {
                for (n, p) in names(at) {
                    if p.is_dir() { sweep(&p) } else if n.ends_with(&format!(".{NEW}")) { let _ = std::fs::remove_file(p); }
                }
            }
            sweep(&t);
        }
        let first = is_whole(to) && !has(to);
        // All of them whole beside their places. Until then nothing of what is there has changed.
        let all = l.iter().try_for_each(|(way, at)| bring(at, &to.join(way)));
        if let Err(e) = all.and_then(|()| if is_whole(to) { keep(to) } else { Ok(()) }) {
            for way in l.keys() {
                let _ = std::fs::remove_file(beside(&to.join(way)));
            }
            if first {
                empty(to);
            }
            return Err(e);
        }
        let mark = to.join(COMING);
        let told = format!("Regaliant is copying saves here from {}.\r\nIf this file stays, the copy isn't whole. Choose this folder again in the launcher.\r\n", from.display());
        files::replace_for_good(&mark, told.as_bytes())?;
        for way in l.keys() {
            let at = to.join(way);
            unlock(&at);
            patiently(|| std::fs::rename(beside(&at), &at))?;
        }
        // (What else lies in one of these saves' folders was the other's.)
        let whole: std::collections::BTreeSet<PathBuf> = l.keys().filter_map(|w| save_of(w)).collect();
        for (way, at) in files_in(to)?.into_iter().filter(|(w, _)| !l.contains_key(w)) {
            if save_of(&way).is_some_and(|s| whole.contains(&s)) || way.components().any(|c| c.as_os_str() == ".staging") {
                unlock(&at);
                patiently(|| std::fs::remove_file(&at))?;
            }
        }
        patiently(|| std::fs::remove_file(&mark))?;
    }
    if from.is_dir() && !same(from, to) {
        leave(p, from, !l.is_empty() || !has(from) || print(from)? == print(to)?)?;
    }
    use_from_now_on(p, to)?;
    Ok(!l.is_empty())
}
/// `<user>/<title>/<save>` of a file's way.
fn save_of(way: &Path) -> Option<PathBuf> {
    let l: Vec<Component> = way.components().take(4).collect();
    (l.len() == 4).then(|| l[..3].iter().collect())
}
/// Windows replaces no file that is write-protected, and one a player copied from somewhere may be.
fn unlock(p: &Path) {
    #[cfg(windows)]
    if let Ok(m) = std::fs::metadata(p) {
        let mut may = m.permissions();
        if may.readonly() {
            may.set_readonly(false);
            let _ = std::fs::set_permissions(p, may);
        }
    }
    let _ = p;
}
/// The saves in a folder go, at the player's word, and the backups beside it with them; whatever else lies there stays. What couldn't go.
pub fn clear(dir: &Path) -> Vec<PathBuf> {
    let backups = backups_root(dir);
    let l: Vec<PathBuf> = titles(dir).into_iter().chain(titles(&backups)).map(|t| t.1).collect();
    let stay = l.into_iter().filter(|t| std::fs::remove_dir_all(t).is_err() && t.exists()).collect();
    empty(dir);
    empty(&backups);
    if let Some(up) = dir.parent().filter(|u| u.file_name().is_some_and(|n| n == NAME)) {
        let _ = std::fs::remove_dir(up);
    }
    stay
}
/// Folders with nothing in them go, from the deepest up.
fn empty(at: &Path) {
    for (_, p) in names(at).into_iter().filter(|x| x.1.is_dir()) {
        empty(&p);
    }
    let _ = std::fs::remove_dir(at);
}

// ---- The game's start ----------------------------------------------------------------------------------------------------------------------------------------

/// Where the saves are for this start of the game.
#[derive(Debug)]
pub enum Begin {
    /// In the folder asked for; what happened on the way, for the log.
    Here(Option<String>),
    /// They couldn't go there, and stay where they were.
    Stays(PathBuf, String),
    /// The folder they are in isn't there. Nothing is begun anew in its place: the player is told.
    Gone(PathBuf),
}
/// The game begins, and `dir` is the folder its setting names. (Nobody can be asked here: other saves that lie there are used as they are, and none are written over.)
pub fn begin(p: &Paths, dir: &Path) -> Begin {
    // (Nothing is written down yet: saves in the port's own folder are the player's all the same.)
    let before = used(p).or_else(|| Some(p.saves()).filter(|s| has(s)));
    let gone = |d: &Path| !d.is_dir() && !same(d, &p.saves());
    let was = before.as_deref().filter(|b| !same(b, dir));
    if gone(dir) {
        if before.is_some() && was.is_none() {
            return Begin::Gone(dir.into());
        }
        if let Err(e) = writable(dir) {
            return match was.filter(|w| w.is_dir()) {
                Some(w) => Begin::Stays(w.into(), format!("{} can't be used, {e}", dir.display())),
                None => Begin::Gone(dir.into()),
            };
        }
    }
    let Some(was) = was else {
        let r = std::fs::create_dir_all(dir).and_then(|()| if used(p).is_none() { use_from_now_on(p, dir) } else { Ok(()) });
        return Begin::Here(r.err().map(|e| format!("the save folder {}: {e}", dir.display())));
    };
    if gone(was) {
        // (An older state of theirs, or none, isn't taken for the saves.)
        return if matches!(there(p, was, dir), Ok(There::Others)) { settled(p, was, dir, false) } else { Begin::Gone(was.into()) };
    }
    match there(p, was, dir) {
        Ok(There::Nothing | There::Older) => settled(p, was, dir, true),
        Ok(There::Same | There::Others) => settled(p, was, dir, false),
        Err(e) => Begin::Stays(was.into(), format!("the saves can't be read, {e}")),
    }
}
fn settled(p: &Paths, was: &Path, dir: &Path, along: bool) -> Begin {
    match go(p, was, dir, along) {
        Ok(went) => Begin::Here(Some(format!("the save folder is now {}, it was {}: {}", dir.display(), was.display(), if went { "the saves went along" } else { "the saves there are used" }))),
        Err(e) => Begin::Stays(was.into(), format!("the saves can't be copied to {}, {e}", dir.display())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paths::Layout;

    fn tmp(name: &str) -> (PathBuf, Paths) {
        let d = std::env::temp_dir().join(format!("dsconfig-savefolder-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let user = d.join("user");
        std::fs::create_dir_all(&user).unwrap();
        (d.clone(), Paths { layout: Layout::Portable, exe_dir: d.join("program"), user: user.clone(), cache: user, root: None })
    }
    const PLAYER: &str = "1/PPSA01341/SAVEDATA0PlayerProfile0";
    const OPTIONS: &str = "1/PPSA01341/SAVEDATA0OptionsProfile0";
    fn write(saves: &Path, what: &str) {
        for (s, t) in [(PLAYER, "characters"), (OPTIONS, "options")] {
            std::fs::create_dir_all(saves.join(s).join("sce_sys")).unwrap();
            std::fs::write(saves.join(s).join("USR-DATA"), format!("{t} {what}")).unwrap();
            std::fs::write(saves.join(s).join("sce_sys/param.bin"), "p").unwrap();
        }
    }
    fn read(saves: &Path) -> String {
        std::fs::read_to_string(saves.join(PLAYER).join("USR-DATA")).unwrap_or_default()
    }
    fn backups(saves: &Path) -> Vec<String> {
        find(&backups_root(saves)).iter().chain(&names(&backups_root(saves).join(PLAYER)).into_iter().map(|x| x.1).collect::<Vec<_>>()).filter_map(|p| std::fs::read_to_string(p.join("USR-DATA")).ok()).collect()
    }
    fn hidden(at: &Path) -> bool {
        // (Nothing half done is left.)
        fn any(at: &Path) -> bool {
            names(at).iter().any(|(n, p)| n.ends_with(&format!(".{NEW}")) || n == COMING || p.is_dir() && any(p))
        }
        any(at)
    }

    #[test]
    fn a_copy_that_is_moved_or_taken_over_knows_where_the_saves_are() {
        let (d, p) = tmp("moved");
        let picked = place(&d.join("other drive"));
        write(&p.saves(), "one");
        assert!(matches!(begin(&p, &p.saves()), Begin::Here(None)));
        // The whole folder is renamed: its own folder is where it is now, and no drive is missing.
        let q = Paths { user: d.join("renamed"), cache: d.join("renamed"), ..p.clone() };
        std::fs::rename(&p.user, &q.user).unwrap();
        std::fs::rename(&q.user, d.join("deeper")).unwrap();
        std::fs::create_dir_all(d.join("new place")).unwrap();
        std::fs::rename(d.join("deeper"), d.join("new place/user")).unwrap();
        let q = Paths { user: d.join("new place/user"), cache: d.join("new place/user"), ..q };
        assert_eq!(used(&q), Some(q.saves()));
        assert!(matches!(begin(&q, &q.saves()), Begin::Here(None)));
        // With the saves in a folder of the player's: that stays, and what is left in its own is known as the older state it is.
        assert!(go_own(&q, &q.saves(), &picked, true).unwrap());
        write(&picked, "two");
        std::fs::create_dir_all(d.join("third")).unwrap();
        std::fs::rename(&q.user, d.join("third/user")).unwrap();
        let r = Paths { user: d.join("third/user"), cache: d.join("third/user"), ..q };
        assert_eq!((used(&r), there(&r, &picked, &r.saves()).unwrap(), all(&r)), (Some(picked.clone()), There::Older, vec![picked.clone(), r.saves()]));
        // Another copy goes on from it, one of another kind.
        let n = Paths { layout: Layout::Installed, exe_dir: d.join("n"), user: d.join("AppData/Regaliant"), cache: d.join("n"), root: None };
        std::fs::create_dir_all(n.saves()).unwrap();
        write(&n.saves(), "one");
        std::fs::copy(r.user.join(OWN_FILE), n.user.join(OWN_FILE)).unwrap();
        taken_over(&r, &n, &n.user).unwrap();
        assert_eq!((used(&n), there(&n, &picked, &n.saves()).unwrap(), all(&n)), (Some(picked.clone()), There::Older, vec![picked.clone(), n.saves()]));
        assert!(matches!(begin(&n, &picked), Begin::Here(None)));
        // And one that never left its own folder has them in the new one's.
        let m = Paths { user: d.join("m/user"), cache: d.join("m/user"), ..r.clone() };
        write(&m.saves(), "one");
        assert!(matches!(begin(&m, &m.saves()), Begin::Here(None)));
        let k = Paths { user: d.join("k"), cache: d.join("k"), ..n };
        std::fs::create_dir_all(&k.user).unwrap();
        taken_over(&m, &k, &k.user).unwrap();
        assert_eq!(used(&k), Some(k.saves()));
        // Another copy's folder that the player picked is that one, though it is called as their own is.
        assert!(!go_own(&r, &picked, &m.saves(), false).unwrap());
        assert_eq!(used(&r), Some(m.saves()));
        // One that can't be had changes nothing of what is known.
        std::fs::write(d.join("a file"), "x").unwrap();
        assert!(go_own(&r, &m.saves(), &d.join("a file/saves"), true).is_err());
        assert_eq!((own(&r), used(&r)), (Some(m.saves()), Some(m.saves())));
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn the_saves_go_along_and_come_back_as_they_are() {
        let (d, p) = tmp("along");
        let (a, b) = (p.saves(), place(&d.join("other drive")));
        assert_eq!(b, d.join("other drive").join(NAME).join("saves"));
        write(&a, "one");
        assert_eq!(there(&p, &a, &b).unwrap(), There::Nothing);
        assert!(go(&p, &a, &b, true).unwrap());
        assert_eq!((read(&b).as_str(), read(&a).as_str(), used(&p), hidden(&b)), ("characters one", "characters one", Some(b.clone()), false));
        assert_eq!(std::fs::read(b.join(PLAYER).join("sce_sys/param.bin")).unwrap(), b"p");
        // Played on there, then back: what lies in the first folder is an older state, and doesn't come back to life.
        write(&b, "two");
        std::fs::write(a.join(PLAYER).join("USR-DATA"), "characters one").unwrap();
        assert_eq!(there(&p, &b, &a).unwrap(), There::Older);
        assert!(matches!(begin(&p, &a), Begin::Here(Some(_))));
        assert_eq!((read(&a).as_str(), read(&b).as_str(), used(&p)), ("characters two", "characters two", Some(a.clone())));
        // (And even that older state is a backup.)
        assert!(backups(&a).contains(&"characters one".to_string()));
        assert_eq!(there(&p, &a, &b).unwrap(), There::Same);
        // All folders are known, for the backups in them.
        assert_eq!(all(&p).len(), 2);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn other_saves_are_never_written_over_unasked() {
        let (d, p) = tmp("others");
        let (a, b) = (p.saves(), d.join("cloud/saves"));
        write(&a, "a new game");
        write(&b, "a hundred hours");
        assert_eq!(there(&p, &a, &b).unwrap(), There::Others);
        // The game can't ask: they are used as they are.
        assert!(matches!(begin(&p, &b), Begin::Here(Some(_))));
        assert_eq!((read(&b).as_str(), read(&a).as_str(), used(&p)), ("characters a hundred hours", "characters a new game", Some(b.clone())));
        // Those of the first folder aren't an older state of these: whoever goes back is asked again.
        assert_eq!(there(&p, &b, &a).unwrap(), There::Others);
        // Whoever says so has their own there, and the others are kept.
        use_from_now_on(&p, &a).unwrap();
        std::fs::write(b.join("holiday.txt"), "the player's").unwrap();
        std::fs::write(b.join(PLAYER).join("later"), "x").unwrap();
        assert!(go(&p, &a, &b, true).unwrap());
        assert_eq!((read(&b).as_str(), backups(&b)), ("characters a new game", vec!["characters a hundred hours".to_string()]));
        // What was part of the other save alone is gone from it, and nothing else in the folder was touched.
        assert!(!b.join(PLAYER).join("later").exists() && b.join("holiday.txt").is_file() && !hidden(&b));
        // Somebody played with a folder that was left: those are other saves again.
        write(&a, "played with another version");
        assert_eq!(there(&p, &b, &a).unwrap(), There::Others);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_copy_that_was_cut_off_is_never_the_saves() {
        let (d, p) = tmp("cut");
        let (a, b) = (p.saves(), d.join("new/saves"));
        write(&a, "whole");
        use_from_now_on(&p, &a).unwrap();
        // The power went while the files were still beside their places.
        std::fs::create_dir_all(b.join(PLAYER)).unwrap();
        std::fs::write(beside(&b.join(PLAYER).join("USR-DATA")), "characters wh").unwrap();
        assert!(!has(&b));
        assert_eq!(there(&p, &a, &b).unwrap(), There::Nothing);
        // Or as they took them: one is there, one isn't.
        write(&b, "half");
        std::fs::remove_dir_all(b.join(OPTIONS)).unwrap();
        std::fs::write(b.join(COMING), "").unwrap();
        assert!(!has(&b));
        assert_eq!((there(&p, &a, &b).unwrap(), used(&p)), (There::Nothing, Some(a.clone())));
        assert!(go(&p, &a, &b, true).unwrap());
        assert_eq!((read(&b).as_str(), hidden(&b), has(&b), backups(&b).len()), ("characters whole", false, true, 0));
        assert_eq!(std::fs::read_to_string(b.join(OPTIONS).join("USR-DATA")).unwrap(), "options whole");
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The disk is full, or the drive is pulled out, half way: a file of the saves can't be written there.
    #[test]
    fn what_goes_wrong_leaves_everything_as_it_was() {
        let (d, p) = tmp("wrong");
        let (a, b, c) = (p.saves(), d.join("b/saves"), d.join("c/saves"));
        write(&a, "mine");
        use_from_now_on(&p, &a).unwrap();
        // (A folder where the last file's new form would go: it can't be written.)
        let blocked = |saves: &Path| {
            let at = beside(&saves.join(PLAYER).join("USR-DATA"));
            std::fs::create_dir_all(&at).unwrap();
            std::fs::write(at.join("in the way"), "x").unwrap();
        };
        blocked(&b);
        assert!(go(&p, &a, &b, true).is_err());
        assert_eq!((read(&a).as_str(), has(&b), used(&p)), ("characters mine", false, Some(a.clone())));
        // The same where other saves lie: they stay as they are.
        write(&c, "theirs");
        blocked(&c);
        assert!(go(&p, &a, &c, true).is_err());
        assert_eq!((read(&c).as_str(), std::fs::read_to_string(c.join(OPTIONS).join("USR-DATA")).unwrap().as_str(), has(&c)), ("characters theirs", "options theirs", true));
        // The game goes on where the saves are, and tries again the next time.
        assert!(matches!(begin(&p, &b), Begin::Stays(w, _) if w == a));
        std::fs::remove_dir_all(beside(&b.join(PLAYER).join("USR-DATA"))).unwrap();
        assert!(matches!(begin(&p, &b), Begin::Here(Some(_))) && read(&b) == "characters mine" && !hidden(&b));
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_drive_that_is_gone_is_said_and_nothing_is_begun_anew() {
        let (d, p) = tmp("gone");
        let (a, b) = (p.saves(), d.join("stick").join(NAME).join("saves"));
        write(&a, "old");
        assert!(matches!(begin(&p, &a), Begin::Here(None)));
        assert!(matches!(begin(&p, &b), Begin::Here(Some(_))));
        write(&b, "new");
        std::fs::rename(d.join("stick"), d.join("unplugged")).unwrap();
        assert!(matches!(begin(&p, &b), Begin::Gone(g) if g == b) && !b.exists());
        // The setting says the port's own folder again: an older state lies there, and isn't taken for the saves.
        assert!(matches!(begin(&p, &a), Begin::Gone(g) if g == b) && read(&a) == "characters old");
        // Whoever says so in the launcher goes on with it.
        assert!(!go(&p, &b, &a, false).unwrap());
        assert!(matches!(begin(&p, &a), Begin::Here(None)));
        // It is back.
        std::fs::rename(d.join("unplugged"), d.join("stick")).unwrap();
        assert_eq!((there(&p, &a, &b).unwrap(), read(&b).as_str()), (There::Others, "characters new"));
        // The port's own folder may go at any time: it is made anew.
        std::fs::remove_dir_all(&a).unwrap();
        assert!(matches!(begin(&p, &a), Begin::Here(None)) && a.is_dir());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_picked_folder_and_where_the_saves_go_in_it() {
        let (d, _) = tmp("place");
        let own = |at: &str| d.join(at).join(NAME).join("saves");
        assert_eq!(place(&d.join("empty")), own("empty"));
        assert_eq!(place(&d.join(NAME)), d.join(NAME).join("saves"));
        // A folder of saves, what lies in it, and the one above it.
        write(&d.join("moved/saves"), "x");
        for at in ["moved", "moved/saves", "moved/saves/1", "moved/saves/1/PPSA01341", "moved/saves/1/PPSA01341/SAVEDATA0PlayerProfile0"] {
            assert_eq!(place(&d.join(at)), d.join("moved/saves"), "{at}");
        }
        write(&own("cloud"), "x");
        assert_eq!(place(&d.join("cloud")), own("cloud"));
        // Saves of a console, or of another program, aren't the port's: they get no company.
        std::fs::create_dir_all(d.join("ps5/PPSA01341/sdimg_SAVEDATA0PlayerProfile0")).unwrap();
        std::fs::write(d.join("ps5/PPSA01341/sdimg_SAVEDATA0PlayerProfile0/USR-DATA"), "x").unwrap();
        assert_eq!(place(&d.join("ps5")), own("ps5"));
        // Its saves go, and nothing else in it.
        std::fs::write(d.join("moved/saves/holiday.txt"), "x").unwrap();
        std::fs::create_dir_all(d.join("moved/save-backups").join(PLAYER).join("20260101-101010")).unwrap();
        assert!(clear(&d.join("moved/saves")).is_empty() && !d.join("moved/saves/1").exists() && !d.join("moved/save-backups").exists() && d.join("moved/saves/holiday.txt").is_file());
        assert!(clear(&own("cloud")).is_empty() && !d.join("cloud").join(NAME).exists() && d.join("cloud").is_dir());
        assert!(within(&d.join("moved/saves/1"), &d.join("moved")) && !within(&d.join("moved"), &d.join("moved/saves")) && same(&d.join("moved"), &d.join("moved/")));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A save that is whole and couldn't be put in its place yet (the runtime's `commit_dir`) is the newest there is: it goes along as it lies.
    #[test]
    fn a_save_that_waits_goes_along() {
        let (d, p) = tmp("waits");
        let (a, b) = (p.saves(), d.join("b/saves"));
        write(&a, "older");
        let stage = a.join("1/PPSA01341/.staging");
        for (n, t) in [("SAVEDATA0PlayerProfile0", "characters newest"), ("SAVEDATA0OptionsProfile0", "options half")] {
            std::fs::create_dir_all(stage.join(n)).unwrap();
            std::fs::write(stage.join(n).join("USR-DATA"), t).unwrap();
        }
        std::fs::write(stage.join("SAVEDATA0PlayerProfile0.whole"), "").unwrap();
        assert!(go(&p, &a, &b, true).unwrap());
        let there = b.join("1/PPSA01341/.staging");
        assert_eq!(std::fs::read_to_string(there.join("SAVEDATA0PlayerProfile0/USR-DATA")).unwrap(), "characters newest");
        assert!(there.join("SAVEDATA0PlayerProfile0.whole").is_file() && !there.join("SAVEDATA0OptionsProfile0").exists());
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Another program holds files, as a virus scanner does: for a moment it is waited for, for long nothing changes.
    #[test]
    #[cfg(windows)]
    fn whoever_holds_a_file_is_waited_for() {
        use std::os::windows::fs::OpenOptionsExt;
        let (d, p) = tmp("held");
        let (a, b) = (p.saves(), d.join("b/saves"));
        write(&a, "mine");
        write(&b, "theirs");
        use_from_now_on(&p, &a).unwrap();
        let mut may = std::fs::metadata(b.join(OPTIONS).join("USR-DATA")).unwrap().permissions();
        may.set_readonly(true);
        std::fs::set_permissions(b.join(OPTIONS).join("USR-DATA"), may).unwrap();
        // (1: others may read it, but neither write, move nor replace it.)
        let held = std::fs::OpenOptions::new().read(true).share_mode(1).open(b.join(PLAYER).join("USR-DATA")).unwrap();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(700));
            drop(held);
        });
        assert!(go(&p, &a, &b, true).unwrap());
        t.join().unwrap();
        assert_eq!((read(&b).as_str(), hidden(&b), used(&p)), ("characters mine", false, Some(b.clone())));
        // Held for good as the files take their places: the old folder stays the one in use, whole, and the new one is no folder of saves until it is chosen again.
        let c = d.join("c/saves");
        write(&c, "theirs");
        let held = std::fs::OpenOptions::new().read(true).share_mode(1).open(c.join(PLAYER).join("USR-DATA")).unwrap();
        assert!(go(&p, &b, &c, true).is_err());
        assert_eq!((read(&b).as_str(), has(&c), used(&p)), ("characters mine", false, Some(b.clone())));
        assert!(backups(&c).contains(&"characters theirs".to_string()));
        drop(held);
        assert!(go(&p, &b, &c, true).unwrap() && read(&c) == "characters mine" && !hidden(&c));
        std::fs::remove_dir_all(&d).unwrap();
    }
}
