//! Whether all of the game's files are there. Until 0.3.0 the launcher only looked for the main folders: a copy in two very long folder names, one in the other, had lost 47,000 files on its way there, was
//! let play, and ended after the character creation.
//!
//! The game brings an index of its own, what each of its files needs (`INDEX`), and that names all of them: 223,231 in Europe's 1.07, every one of them there in a whole copy. Only the program, its libraries
//! and the system's own (`sce_sys`) aren't in it, and those are looked at by `game`. So the list is the player's own copy's, whichever release it is, and the port carries none.

use crate::game::Game;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

/// The index, within the game.
pub const INDEX: &str = "workspaces/_ps5/cp11.cwks._ps5.dependencies";
/// The voices, a folder for each language. (A console may hold those of some languages alone: each is a part of the game by itself.)
const VOICES: &str = "sound/streams/02_dialogue/";
/// As long as a file's whole path can be on Windows for most programs that copy or unpack. One that would be longer never gets there, and hardly any of them says so.
const LONGEST: usize = 259;

/// The mesh one with a mark of its own at its name's end is made of ("wall_d97b4a9f.cmsh" of "wall.cmsh"): the marked one holds colours alone, and names the other, whose shape they are painted on. Each of the
/// 19,542 in Europe's 1.07 has its plain one beside it. Where a copy lacks the marked one the port hands out the plain one: the same shape, without that paint.
pub fn plain(name: &str) -> Option<String> {
    let (stem, mark) = name.strip_suffix(".cmsh")?.rsplit_once('_')?;
    (mark.len() == 8 && mark.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))).then(|| format!("{stem}.cmsh"))
}

/// Whether a missing file is missed by nobody: a marked mesh that only casts a shadow, which has no colours, with its plain one there. (The file with the longest path in the game is one,
/// levels/m04_tower_of_latria/.../..._inner_wall_instalodshadow_d97b4a9f.cmsh, a wall of Upper Latria's towers from afar. A dump many players have lost it: thirteen logs since 0.1.10, and 0.3.1 told them all to copy
/// the game again, which brings nothing back, 2026-12-30.)
fn missed_by_nobody(name: &str, there: &dyn Fn(&str) -> bool) -> bool {
    name.contains("_instalodshadow_") && plain(name).is_some_and(|p| there(&p))
}

/// The files that aren't there.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Missing {
    /// Their names within the game, in order.
    pub files: Vec<String>,
    /// It is the folder's path that kept them out: with theirs behind it, it is longer than Windows allows.
    pub too_long: bool,
}

/// The names in the index: "$/" and the name, a zero byte behind it. (By that alone, whatever stands around them.)
fn names(index: &[u8]) -> HashSet<&str> {
    let mut l = HashSet::new();
    let mut at = 0;
    while let Some(i) = index[at..].windows(2).position(|w| w == b"$/") {
        let from = at + i + 2;
        let n = index[from..].iter().position(|b| !(0x20..0x7f).contains(b)).unwrap_or(index.len() - from);
        at = from + n;
        if index.get(at) == Some(&0)
            && let Ok(name) = std::str::from_utf8(&index[from..at])
            && !name.is_empty()
        {
            l.insert(name);
        }
    }
    l
}

/// What of `files` (names in the folder `dir`, small letters) isn't in the folder on the disk. An empty one is none: its copy was cut short.
fn not_in(dir: &Path, files: &mut Vec<(String, &str)>) {
    let there = |p: &Path| match std::fs::metadata(p) {
        Ok(m) => m.is_file() && m.len() > 0,
        // (There, and not to be looked at just now.)
        Err(e) => e.kind() != io::ErrorKind::NotFound,
    };
    match std::fs::read_dir(dir) {
        Ok(l) => {
            // (What the folder itself says of each. Of a link it says nothing: that is asked.)
            let l: HashSet<String> = l.flatten().filter(|e| e.metadata().is_ok_and(|m| m.is_file() && m.len() > 0) || there(&e.path())).map(|e| e.file_name().to_string_lossy().to_lowercase()).collect();
            files.retain(|f| !l.contains(&f.0));
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(_) => files.retain(|f| !there(&dir.join(f.1))),
    }
}

/// Which of the game's files aren't there, in its folder or its update's, or in its archive. `far`: how much is looked at, 0 to 1. None: `stop` ended it before.
pub fn missing(g: &Game, far: &(dyn Fn(f32) + Sync), stop: &AtomicBool) -> io::Result<Option<Missing>> {
    let index = match g.source.read(INDEX) {
        Ok(b) => b,
        // (Nothing is known of the others without it, and the game can't do without it either.)
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Some(Missing { files: vec![INDEX.into()], too_long: false })),
        Err(e) => return Err(e),
    };
    let names = names(&index);
    let folders = g.source.folders();
    let gone: Vec<String> = if folders.is_empty() {
        names.iter().filter(|n| g.source.len(n).unwrap_or(0) == 0).map(|n| n.to_string()).collect()
    } else {
        // (Folder by folder: 20,000 of them are listed much sooner than 223,000 files are asked for.)
        let mut dirs: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for n in &names {
            let (dir, file) = n.rsplit_once('/').unwrap_or(("", n));
            dirs.entry(dir).or_default().push(file);
        }
        let dirs: Vec<(&str, Vec<&str>)> = dirs.into_iter().collect();
        let (next, all) = (AtomicUsize::new(0), Mutex::new(Vec::new()));
        std::thread::scope(|s| {
            for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(2, 8) {
                s.spawn(|| {
                    let mut own = Vec::new();
                    while !stop.load(Relaxed) {
                        let i = next.fetch_add(1, Relaxed);
                        let Some((dir, files)) = dirs.get(i) else { break };
                        let mut left: Vec<(String, &str)> = files.iter().map(|f| (f.to_lowercase(), *f)).collect();
                        for f in &folders {
                            if !left.is_empty() {
                                not_in(&dir.split('/').fold(f.clone(), |p, d| p.join(d)), &mut left);
                            }
                        }
                        own.extend(left.iter().map(|f| if dir.is_empty() { f.1.to_string() } else { format!("{dir}/{}", f.1) }));
                        if i % 64 == 0 {
                            far(i as f32 / dirs.len() as f32);
                        }
                    }
                    all.lock().unwrap_or_else(|e| e.into_inner()).append(&mut own);
                });
            }
        });
        all.into_inner().unwrap_or_else(|e| e.into_inner())
    };
    if stop.load(Relaxed) {
        return Ok(None);
    }
    // (Only what the game can't do without.)
    let gone = {
        let l: HashSet<&str> = gone.iter().map(|n| n.as_str()).collect();
        let there = |n: &str| names.contains(n) && !l.contains(n);
        let keep: Vec<bool> = gone.iter().map(|n| !missed_by_nobody(n, &there)).collect();
        let mut keep = keep.into_iter();
        gone.into_iter().filter(|_| keep.next() == Some(true)).collect::<Vec<String>>()
    };
    let at: Vec<usize> = folders.iter().map(|f| f.as_os_str().to_string_lossy().encode_utf16().count() + 1).collect();
    let long = gone.iter().filter(|n| at.iter().any(|a| a + n.len() > LONGEST)).count();
    let too_long = cfg!(windows) && long * 2 > gone.len();
    let mut files = if too_long { gone } else { spoken(&names, gone) };
    files.sort();
    Ok(Some(Missing { files, too_long }))
}

/// `gone` without the voices of languages of which there is nothing, as long as there is another language's.
fn spoken(names: &HashSet<&str>, gone: Vec<String>) -> Vec<String> {
    let of = |n: &str| n.strip_prefix(VOICES).and_then(|n| n.split_once('/')).map(|n| n.0.to_string());
    let count = |l: &mut dyn Iterator<Item = &str>| l.filter_map(of).fold(HashMap::<String, usize>::new(), |mut m, v| {
        *m.entry(v).or_default() += 1;
        m
    });
    let (all, lost) = (count(&mut names.iter().copied()), count(&mut gone.iter().map(|n| n.as_str())));
    let none = |v: &String| lost.get(v) == all.get(v);
    if all.keys().all(none) {
        return gone;
    }
    gone.into_iter().filter(|n| !of(n).is_some_and(|v| none(&v))).collect()
}

/// What tells one copy from another, without a look at its files: once it was found whole it needn't be looked through again.
pub fn mark(g: &Game) -> String {
    let when = |t: Option<std::time::SystemTime>| t.and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
    let mut l: Vec<String> = g.source.folders().iter().map(|f| f.display().to_string()).collect();
    if l.is_empty() {
        l.push(format!("{}, {} bytes", g.app.display(), std::fs::metadata(&g.app).map_or(0, |m| m.len())));
    }
    l.push(format!("{INDEX}, {} bytes, {}", g.source.len(INDEX).unwrap_or(0), when(g.source.modified(INDEX))));
    l.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zar::Source;
    use std::path::PathBuf;

    fn index(l: &[&str]) -> Vec<u8> {
        // (Numbers before the names, one of them such that a name follows right behind a byte that isn't zero, and what only looks like one.)
        let mut b = vec![4, 0, 0, 0, b'$', b'/', 1, 0, 0x24, 0x2f, 0, 0x5a, 0x01];
        for n in l {
            b.extend(format!("$/{n}\0").as_bytes());
        }
        b
    }
    fn put(root: &Path, l: &[&str]) {
        for n in l {
            let p = root.join(n);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"x").unwrap();
        }
    }
    fn game(source: Source) -> Game {
        Game { id: "PPSA01341".into(), app: source.path().to_path_buf(), source, code_dir: String::new(), modules: Vec::new(), version: crate::game::VERSION.into() }
    }
    fn look(g: &Game) -> Missing {
        missing(g, &|_| {}, &AtomicBool::new(false)).unwrap().unwrap()
    }
    fn folder(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("dsconfig-whole-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn what_the_index_names_is_looked_for_in_the_game_and_its_update() {
        let d = folder("both");
        let (app, update) = (d.join("app"), d.join("update"));
        let all = ["ui/a.ctxt", "ui/_ps5/B.ctxr", "levels/m01/c.cmsh", "top.txt"];
        put(&app, &["ui/a.ctxt", "levels/m01/c.cmsh"]);
        std::fs::create_dir_all(update.join("workspaces/_ps5")).unwrap();
        // Without the index only that is known.
        assert_eq!(look(&game(Source::Dir(app.clone()))).files, [INDEX]);
        std::fs::write(update.join(INDEX), index(&all)).unwrap();
        put(&update, &["ui/_ps5/b.ctxr"]);
        let both = game(Source::Updated { update: update.clone(), game: app.clone() });
        assert_eq!(look(&both), Missing { files: vec!["top.txt".into()], too_long: false });
        // One that was cut short to nothing is none.
        std::fs::write(app.join("ui/a.ctxt"), b"").unwrap();
        put(&app, &["top.txt"]);
        assert_eq!(look(&both).files, ["ui/a.ctxt"]);
        put(&update, &["ui/a.ctxt"]);
        assert_eq!(look(&both), Missing::default());
        // A copy is known again as long as it is the same one.
        let was = mark(&both);
        assert_eq!(was, mark(&both));
        std::fs::write(update.join(INDEX), index(&all[1..])).unwrap();
        assert_ne!(was, mark(&both));
        // Its archive the same way.
        let zar = d.join("both.zar");
        crate::zar::write_folders(&both.source.folders(), &[], &zar, 3, 2, &|_, _| true).unwrap();
        let z = game(Source::open(&zar).unwrap());
        assert_eq!(look(&z), Missing::default());
        std::fs::write(update.join(INDEX), index(&["ui/a.ctxt", "ui/no.ctxt"])).unwrap();
        std::fs::remove_file(&zar).unwrap();
        crate::zar::write_folders(&both.source.folders(), &[], &zar, 3, 2, &|_, _| true).unwrap();
        assert_eq!(look(&game(Source::open(&zar).unwrap())).files, ["ui/no.ctxt"]);
        assert!(missing(&both, &|_| {}, &AtomicBool::new(true)).unwrap().is_none());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn voices_a_console_never_had_arent_missing() {
        let d = folder("voices");
        let v = |l: &str, n: u32| format!("{VOICES}{l}/_cmn/v{n}.at9");
        let all: Vec<String> = ["en", "de", "fr"].iter().flat_map(|l| (0..3).map(|n| v(l, n))).chain(["ui/a.ctxt".to_string()]).collect();
        let all: Vec<&str> = all.iter().map(|n| n.as_str()).collect();
        std::fs::create_dir_all(d.join("workspaces/_ps5")).unwrap();
        std::fs::write(d.join(INDEX), index(&all)).unwrap();
        put(&d, &[&v("en", 0), &v("en", 1), &v("en", 2), &v("de", 0), &v("de", 2), "ui/a.ctxt"]);
        let g = game(Source::Dir(d.clone()));
        assert_eq!(look(&g).files, [v("de", 1)]);
        // Without any voices something is wrong.
        std::fs::remove_dir_all(d.join("sound")).unwrap();
        assert_eq!(look(&g).files.len(), 9);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_shadow_nobody_misses_isnt_missing() {
        assert_eq!(plain("a/b_wall_instalodshadow_d97b4a9f.cmsh").as_deref(), Some("a/b_wall_instalodshadow.cmsh"));
        assert_eq!([plain("a/b_wall_instalodshadow.cmsh"), plain("a/wall_d97b4a9f.cmdl"), plain("a/wall_D97B4A9F.cmsh"), plain("a/wall_basement.cmsh")], [None, None, None, None]);
        let d = folder("shadow");
        let (shadow, near) = ("levels/m04/wall_instalodshadow_d97b4a9f.cmsh", "levels/m04/wall_instalod0_950cdca5.cmsh");
        let plains = [shadow, near].map(|n| plain(n).unwrap());
        std::fs::create_dir_all(d.join("workspaces/_ps5")).unwrap();
        std::fs::write(d.join(INDEX), index(&[shadow, near, &plains[0], &plains[1]])).unwrap();
        put(&d, &[near, &plains[0], &plains[1]]);
        let g = game(Source::Dir(d.clone()));
        assert_eq!(look(&g), Missing::default());
        // One that is seen has lost its colours, and without the plain one there is nothing in its place.
        std::fs::remove_file(d.join(near)).unwrap();
        assert_eq!(look(&g).files, [near]);
        std::fs::remove_file(d.join(&plains[0])).unwrap();
        assert_eq!(look(&g).files, [near.to_string(), plains[0].clone(), shadow.to_string()]);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A folder whose path is so long that a part of the files never gets there: said, and only then.
    #[cfg(windows)]
    #[test]
    fn a_path_too_long_is_told() {
        let d = folder("long");
        let deep = d.join("n".repeat(230usize.saturating_sub(d.as_os_str().len() + 1)));
        let (short, long) = ("ui/a.ctxt", "coredata/enginesupport/shaders/_ps5/a.csdr");
        std::fs::create_dir_all(deep.join("workspaces/_ps5")).unwrap();
        std::fs::write(deep.join(INDEX), index(&[short, long, "coredata/enginesupport/shaders/_ps5/b.csdr"])).unwrap();
        put(&deep, &[short]);
        let g = game(Source::Dir(deep.clone()));
        assert_eq!((look(&g).files.len(), look(&g).too_long), (2, true));
        // (What gets there in spite of it is found, however long its path.)
        put(&deep, &[long]);
        assert_eq!(look(&g).files.len(), 1);
        std::fs::remove_file(deep.join(short)).unwrap();
        put(&deep, &["coredata/enginesupport/shaders/_ps5/b.csdr"]);
        assert_eq!(look(&g), Missing { files: vec![short.into()], too_long: false });
        let _ = std::fs::remove_dir_all(&d);
    }
}
