//! The game folder's checks: Demon's Souls (PS5, any region's release) at version 01.007.000, with its
//! executable and its two libraries decrypted, and its data folders. The runtime checks the
//! same at start and the launcher when a folder is chosen; both show `Problem`'s text. The game
//! can also be a `.zar` archive of that folder (`zar`, since 2026-11-23), read in place, and its
//! update can lie in a folder of its own beside it (`Source::Updated`, since 2026-12-26): what
//! the update has stands in the place of the game's.

use crate::zar::Source;
use std::path::{Path, PathBuf};

/// The release the port was made with (Europe).
pub const TITLE_ID: &str = "PPSA01341";

/// The releases the port ran with: Europe's and the Americas'. Their 1.07
/// update is the same game: Sony's two update packages are byte for byte the same in 51.6 of
/// their 53.8 GB and differ only in a 28 MB metadata area of the last 110 MB, smaller than the
/// executable (FINDINGS.md 2026-12-01 "The US release"); the US copy was run as Europe's.
/// Japan's (PPSA01339) and Asia's (PPSA01340) are taken too, and nobody here has seen one: 13 of
/// the 14 parts of Europe's update come from Japan's package by Sony's own lists (the owner's
/// Port Advisor, 2026-12-25), so very likely their program is the same one.
pub const RELEASES: [(&str, &str); 2] = [("PPSA01341", "Europe"), ("PPSA01342", "the Americas")];
/// Every release the game's own program names, with its region (the last one was never found for sale).
const IDS: [(&str, &str); 5] = [("PPSA01339", "Japan"), ("PPSA01340", "Asia"), RELEASES[0], RELEASES[1], ("PPSA01888", "Asia")];

/// The region a release was made for (None: another id).
pub fn release_region(id: &str) -> Option<&'static str> {
    IDS.iter().find(|(r, _)| *r == id).map(|(_, region)| *region)
}
/// Whether the port ran with this release.
pub fn release_tested(id: &str) -> bool {
    RELEASES.iter().any(|(r, _)| *r == id)
}

/// Whether a version card is Demon's Souls', by its title id or by the name it gives the game. (Its version counts then, and the executable's fingerprint says whether its code is the tested one.)
fn is_demons_souls(card: &Card) -> bool {
    release_region(&card.id).is_some() || card.name.replace('\u{2019}', "'").eq_ignore_ascii_case("Demon's Souls")
}
/// The one version the port supports.
pub const VERSION: &str = "01.007.000";
/// How a player knows it.
pub const CALLED: &str = "1.07";
/// The application folder's usual name (Europe's release).
pub const APP_DIR: &str = "PPSA01341-app0";
/// The decrypted executable this port was made and tested with (SHA-256).
pub const TESTED_EBOOT: &str = "4a6ca8a2904d02a9ff11aebcb10379c89974cd9bff1a37e09c21a7e782447674";
/// The title's own libraries the port loads (decrypted, in `sce_module`).
pub const MODULES: [&str; 2] = ["libc.prx", "libSceNpCppWebApi.prx"];
/// Data folders every complete copy holds.
const DATA_DIRS: [&str; 8] = ["cp11demonssouls", "levels", "sound", "text", "textures", "ui", "movies", "characters"];

#[derive(Clone, Debug)]
pub struct Game {
    /// The title id (`TITLE_ID`, or another region's release).
    pub id: String,
    /// The application folder (data and `sce_sys`), mounted read-only; an archive's own file.
    pub app: PathBuf,
    /// The game's files: the application folder, or the archive.
    pub source: Source,
    /// The decrypted executable's folder in `source` ("" or "decrypted").
    pub code_dir: String,
    /// Where the title's own libraries (`MODULES`) lie in `source`.
    pub modules: Vec<String>,
    pub version: String,
}

impl std::fmt::Debug for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Source({})", self.display())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Problem {
    NotFound,
    /// An archive without the game's folder in its root or one folder down.
    NotFoundInArchive,
    /// An archive that could not be opened (its reason).
    Archive(String),
    OtherGame(String),
    Version(String),
    Param(String),
    NoExecutable,
    Encrypted,
    NoModule(String),
    EncryptedModule(String),
    /// A SELF container the port cannot rebuild an ELF from: (its file, why), such as one cut
    /// short by a copy or with compressed segments (`self_file`).
    Unusable(String, String),
    MissingData(String),
}

/// What the player reads (their language's by `words::t`).
impl std::fmt::Display for Problem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Problem::NotFound => write!(f, "The game isn't in this folder."),
            Problem::NotFoundInArchive => write!(f, "The game isn't in this archive. It must hold eboot.bin and sce_sys."),
            Problem::Archive(_) => write!(f, "The archive can't be read. It may be damaged."),
            Problem::OtherGame(id) => write!(f, "This is {id}. The port needs Demon's Souls."),
            Problem::Version(_) => write!(f, "Update {CALLED} is missing. Put it in the game's folder or beside it."),
            Problem::Param(_) => write!(f, "{} can't be read. Copy it again.", "sce_sys\\param.json"),
            Problem::NoExecutable => write!(f, "{} is missing.", "eboot.bin"),
            Problem::Encrypted => write!(f, "{} is still encrypted. The port needs decrypted files.", "eboot.bin"),
            Problem::NoModule(m) => write!(f, "{m} is missing."),
            Problem::EncryptedModule(m) => write!(f, "{m} is still encrypted. The port needs decrypted files."),
            Problem::Unusable(file, _) => write!(f, "{file} can't be read. Copy it again."),
            Problem::MissingData(d) => write!(f, "{d} is missing."),
        }
    }
}

impl Problem {
    /// What the player isn't told: the reason as the system or the reader gave it, for the log.
    pub fn why(&self) -> Option<&str> {
        match self {
            Problem::Archive(e) | Problem::Param(e) | Problem::Unusable(_, e) => Some(e),
            _ => None,
        }
    }
}

fn has_param(d: &Path) -> bool {
    d.join("sce_sys").join("param.json").is_file()
}

/// A folder's folders, by name. (So many at most: somebody may choose a whole disk.)
fn folders(dir: &Path) -> Vec<PathBuf> {
    let mut l: Vec<PathBuf> = std::fs::read_dir(dir).map(|l| l.flatten().take(4000).map(|e| e.path()).filter(|p| p.is_dir()).collect()).unwrap_or_default();
    l.sort();
    l.truncate(300);
    l
}
/// The folders with a version card in `dir` and in its folders.
fn with_cards(dir: &Path) -> Vec<PathBuf> {
    folders(dir).into_iter().flat_map(|d| if has_param(&d) { vec![d] } else { folders(&d).into_iter().filter(|d| has_param(d)).collect() }).collect()
}
/// All of the game's data is there.
fn whole(d: &Path) -> bool {
    whole_with(d, d)
}
/// All of the game's data is in one of the two folders or the other.
fn whole_with(a: &Path, b: &Path) -> bool {
    DATA_DIRS.iter().all(|x| a.join(x).is_dir() || b.join(x).is_dir())
}

/// The application folder at or under `dir`: `dir` itself, one of its folders, or one further down (a dump's folder holding the application folder). Of several games' the one that is Demon's Souls,
/// of its folders the one with all of its data.
pub fn locate(dir: &Path) -> Option<PathBuf> {
    if has_param(dir) {
        return Some(dir.to_path_buf());
    }
    let mut l = with_cards(dir);
    l.sort_by_key(|d| (!card(&Source::Dir(d.clone())).is_ok_and(|c| is_demons_souls(&c)), !whole(d)));
    l.into_iter().next()
}

/// The game of the application folder `app`, put together with its update where that lies in a folder of its own: beside it, in it, or one folder further. Which of the two folders was chosen is all
/// the same.
fn put_together(app: PathBuf) -> Result<Source, Problem> {
    let here = card(&Source::Dir(app.clone()))?;
    if !is_demons_souls(&here) {
        return Err(Problem::OtherGame(here.id));
    }
    let done = here.version == VERSION;
    if done && whole(&app) {
        return Ok(Source::Dir(app));
    }
    // The same release's other folders. (The nearest first.)
    let mut near = with_cards(&app);
    near.extend(app.parent().map(with_cards).unwrap_or_default());
    near.extend(app.parent().and_then(|p| p.parent()).map(with_cards).unwrap_or_default());
    let mut near = near.into_iter().filter(|d| *d != app).filter_map(|d| card(&Source::Dir(d.clone())).ok().filter(|c| c.id == here.id).map(|c| (d, c)));
    if done {
        // (An update by itself. Without the game its missing data is told.)
        return Ok(match near.find(|(d, _)| whole_with(d, &app)) {
            Some((game, _)) => Source::Updated { update: app, game },
            None => Source::Dir(app),
        });
    }
    match near.find(|(_, c)| c.version == VERSION) {
        Some((update, _)) if whole(&update) => Ok(Source::Dir(update)),
        Some((update, _)) => Ok(Source::Updated { update, game: app }),
        None => Err(Problem::Version(here.version)),
    }
}

/// What one of the game's executables is (`exe_state`).
#[derive(Debug, PartialEq, Eq)]
enum Exe {
    /// Not there, unreadable or shorter than a signature.
    Missing,
    /// A plain ELF, or a SELF container with its segments decrypted.
    Usable,
    Encrypted,
    /// A SELF container that cannot be rebuilt into an ELF, and why.
    Unusable(String),
}

/// What `rel` in the game's files is: a decrypted executable or not, and why not.
fn exe_state(src: &Source, rel: &str) -> Exe {
    let Ok(f) = src.open_file(rel) else { return Exe::Missing };
    let mut b = [0u8; 4];
    if !matches!(f.read_at(0, &mut b), Ok(4)) {
        return Exe::Missing;
    }
    if b == *b"\x7fELF" {
        return Exe::Usable;
    }
    if !crate::self_file::is_self(&b) {
        return Exe::Encrypted;
    }
    // (A SELF container whose segments are decrypted holds a usable ELF: `self_file`.)
    match src.read(rel) {
        Err(e) => Exe::Unusable(e.to_string()),
        Ok(bytes) => match crate::self_file::decrypted_elf(&bytes) {
            Ok(_) => Exe::Usable,
            Err(e) if e == crate::self_file::ENCRYPTED => Exe::Encrypted,
            Err(e) => Exe::Unusable(e),
        },
    }
}

/// A module's ELF: the file itself, or the ELF its decrypted SELF container holds (issue #8).
pub fn executable_bytes(src: &Source, rel: &str) -> Result<Vec<u8>, String> {
    let bytes = src.read(rel).map_err(|e| format!("{rel}, {e}"))?;
    if crate::self_file::is_self(&bytes) {
        return crate::self_file::decrypted_elf(&bytes).map_err(|e| format!("{rel}, {e}"));
    }
    Ok(bytes)
}

/// What a copy's version card (`sce_sys/param.json`) says: the title id, the version, the game's name in its first language.
struct Card {
    id: String,
    version: String,
    name: String,
}
fn card(src: &Source) -> Result<Card, Problem> {
    let t = src.read("sce_sys/param.json").map_err(|e| Problem::Param(e.to_string()))?;
    let v: serde_json::Value = serde_json::from_slice(&t).map_err(|e| Problem::Param(e.to_string()))?;
    let get = |k: &str| v.get(k).and_then(|x| x.as_str()).map(|s| s.trim().to_string());
    let words = v.get("localizedParameters");
    let name = words.and_then(|w| w.get(w.get("defaultLanguage")?.as_str()?)?.get("titleName")?.as_str()).unwrap_or_default().to_string();
    Ok(Card { id: get("titleId").ok_or_else(|| Problem::Param("no titleId".into()))?, version: get("contentVersion").ok_or_else(|| Problem::Param("no contentVersion".into()))?, name })
}

/// The languages a copy has the texts and the voices of, by the game's numbers for them (`table::LANGUAGES`).
pub fn languages(src: &Source) -> (Vec<u32>, Vec<u32>) {
    use crate::table::LANGUAGES;
    let texts = LANGUAGES.iter().filter(|l| src.is_file(&format!("text/common/_cmn/ui.{}.ctxt", l.code)));
    let voices = LANGUAGES.iter().filter(|l| l.voices.is_some_and(|v| src.is_dir(&format!("sound/streams/02_dialogue/{v}"))));
    (texts.map(|l| l.number).collect(), voices.map(|l| l.number).collect())
}

/// Checks the game folder at or under `dir`, or the archive `dir` (`.zar`).
pub fn check(dir: &Path) -> Result<Game, Problem> {
    let source = if crate::zar::is_archive_path(dir) {
        let s = Source::open(dir).map_err(|e| Problem::Archive(e.to_string()))?;
        if !s.is_file("sce_sys/param.json") {
            return Err(Problem::NotFoundInArchive);
        }
        s
    } else {
        put_together(locate(dir).ok_or(Problem::NotFound)?)?
    };
    let its = card(&source)?;
    if !is_demons_souls(&its) {
        return Err(Problem::OtherGame(its.id));
    }
    if its.version != VERSION {
        return Err(Problem::Version(its.version));
    }
    let (id, version) = (its.id, its.version);
    // (Before the program: an update by itself lacks both, and this says it best.)
    if let Some(d) = DATA_DIRS.iter().find(|d| !source.is_dir(d)) {
        return Err(Problem::MissingData(d.to_string()));
    }
    // The decrypted executable: in `decrypted\` (as dumps keep it beside the encrypted one) or
    // the application folder's own. (The update's, where that has a folder of its own: the game's is an older one.)
    let newest = match &source {
        Source::Updated { update, .. } => Source::Dir(update.clone()),
        s => s.clone(),
    };
    let decrypted = exe_state(&newest, "decrypted/eboot.bin");
    let code_dir = if decrypted == Exe::Usable {
        "decrypted"
    } else {
        match (decrypted, exe_state(&newest, "eboot.bin")) {
            (_, Exe::Usable) => "",
            // (Neither usable: the decrypted copy's reason first, as the one the player meant.)
            (Exe::Unusable(why), _) => return Err(Problem::Unusable("decrypted\\eboot.bin".into(), why)),
            (_, Exe::Unusable(why)) => return Err(Problem::Unusable("eboot.bin".into(), why)),
            (Exe::Encrypted, _) | (_, Exe::Encrypted) => return Err(Problem::Encrypted),
            _ => return Err(Problem::NoExecutable),
        }
    };
    // The libraries: beside the executable, or where the game keeps its decrypted ones, or its own.
    let mut modules = Vec::new();
    for m in MODULES {
        let own = format!("sce_module/{m}");
        let first = if code_dir.is_empty() { own.clone() } else { format!("{code_dir}/{own}") };
        let l = [first, format!("decrypted/{own}"), own];
        match l.iter().find(|rel| exe_state(&source, rel) == Exe::Usable) {
            Some(rel) => modules.push(rel.clone()),
            // (None: what is wrong with the first of them that is there.)
            None => {
                return Err(match l.iter().map(|rel| (rel, exe_state(&source, rel))).find(|x| x.1 != Exe::Missing) {
                    Some((_, Exe::Encrypted)) => Problem::EncryptedModule(m.into()),
                    Some((rel, Exe::Unusable(why))) => Problem::Unusable(rel.replace('/', "\\"), why),
                    _ => Problem::NoModule(m.into()),
                });
            }
        }
    }
    Ok(Game { id, app: source.path().to_path_buf(), source, code_dir: code_dir.to_string(), modules, version })
}

impl PartialEq for Game {
    fn eq(&self, o: &Game) -> bool {
        (&self.app, &self.id, &self.version, &self.code_dir, &self.modules) == (&o.app, &o.id, &o.version, &o.code_dir, &o.modules)
    }
}

impl Game {
    /// What an archive of it leaves out (`zar::write_folders`): the older version's decrypted program, which would be taken for the game's there.
    pub fn outdated(&self) -> &'static [&'static str] {
        if matches!(self.source, Source::Updated { .. }) && self.code_dir.is_empty() { &["decrypted/eboot.bin"] } else { &[] }
    }
}

/// Whether the executable is the one the port was tested with (its SHA-256).
pub fn tested_executable(g: &Game) -> std::io::Result<bool> {
    let rel = if g.code_dir.is_empty() { "eboot.bin".to_string() } else { format!("{}/eboot.bin", g.code_dir) };
    // (A decrypted SELF container: the ELF it holds, rebuilt byte for byte, is what is compared.)
    let f = g.source.open_file(&rel)?;
    let mut head = [0u8; 4];
    if f.read_at(0, &mut head)? == 4 && crate::self_file::is_self(&head) {
        let elf = executable_bytes(&g.source, &rel).map_err(std::io::Error::other)?;
        let mut sha = crate::sha::Sha256::new()?;
        sha.update(&elf)?;
        return Ok(crate::sha::hex(&sha.finish()?) == TESTED_EBOOT);
    }
    if !g.source.is_archive() {
        return Ok(crate::sha::file_sha256(&g.source.host(&rel))? == TESTED_EBOOT);
    }
    let mut sha = crate::sha::Sha256::new()?;
    let mut buf = vec![0u8; 8 << 20];
    let mut off = 0u64;
    loop {
        let n = f.read_at(off, &mut buf)?;
        if n == 0 {
            break;
        }
        sha.update(&buf[..n])?;
        off += n as u64;
    }
    Ok(crate::sha::hex(&sha.finish()?) == TESTED_EBOOT)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake(root: &Path, version: &str, decrypted_dir: bool) -> PathBuf {
        let app = root.join(APP_DIR);
        std::fs::create_dir_all(app.join("sce_sys")).unwrap();
        std::fs::write(app.join("sce_sys").join("param.json"), format!("{{\"titleId\": \"PPSA01341\", \"contentVersion\": \"{version}\"}}")).unwrap();
        for d in DATA_DIRS {
            std::fs::create_dir_all(app.join(d)).unwrap();
        }
        let code = if decrypted_dir { app.join("decrypted") } else { app.clone() };
        std::fs::create_dir_all(code.join("sce_module")).unwrap();
        std::fs::write(code.join("eboot.bin"), b"\x7fELF....").unwrap();
        if decrypted_dir {
            // (The retail container beside it: a SELF whose segments are encrypted.)
            std::fs::write(app.join("eboot.bin"), crate::self_file::tests::encrypted_sample()).unwrap();
        }
        for m in MODULES {
            std::fs::write(code.join("sce_module").join(m), b"\x7fELF....").unwrap();
        }
        app
    }

    fn say(app: &Path, id: &str, version: &str, name: &str) {
        std::fs::create_dir_all(app.join("sce_sys")).unwrap();
        let t = format!("{{\"titleId\": \"{id}\", \"contentVersion\": \"{version}\", \"localizedParameters\": {{\"defaultLanguage\": \"en-GB\", \"en-GB\": {{\"titleName\": \"{name}\"}}}}}}");
        std::fs::write(app.join("sce_sys").join("param.json"), t).unwrap();
    }
    fn folder(name: &str) -> PathBuf {
        let tmp = std::env::temp_dir().join(format!("dsconfig-game-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        tmp
    }

    #[test]
    fn every_regions_release() {
        assert_eq!(release_region("PPSA01341"), Some("Europe"));
        assert_eq!(release_region("PPSA01342"), Some("the Americas"));
        assert_eq!((release_region("PPSA01339"), release_tested("PPSA01339"), release_tested("PPSA01342")), (Some("Japan"), false, true));
        // (A dump: its folder named by its id under the dump's folder, found by the folder search one level down, beside other games; its title id taken as it is.)
        let tmp = folder("regions");
        let eu = fake(&tmp.join("staging"), VERSION, true);
        let mut at = eu;
        for id in ["PPSA01342", "PPSA01339", "PPSA01340", "PPSA01888"] {
            let dump = tmp.join(format!("Demon-Souls-{id}"));
            std::fs::create_dir_all(&dump).unwrap();
            let app = dump.join(format!("{id}-app0"));
            std::fs::rename(&at, &app).unwrap();
            say(&app, id, VERSION, "Demon's Souls");
            say(&dump.join("PPSA00000-app0"), "PPSA00000", "01.000.000", "Another Game");
            assert_eq!(locate(&dump).as_deref(), Some(app.as_path()));
            for d in [&dump, &app] {
                let g = check(d).unwrap();
                assert_eq!((g.id.as_str(), g.app.clone()), (id, app.clone()));
            }
            at = app;
        }
        // An id nobody knows with the game's name on its card; another game.
        say(&at, "PPSA09999", VERSION, "Demon\u{2019}s Souls");
        assert_eq!(check(&at).unwrap().id, "PPSA09999");
        say(&at, "PPSA09999", VERSION, "Demon's Crest");
        assert_eq!(check(&at).unwrap_err(), Problem::OtherGame("PPSA09999".into()));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn an_update_in_a_folder_of_its_own() {
        let tmp = folder("update");
        // The game as it was on the disc, its program encrypted beside a decrypted one of that version, and its libraries.
        let app = fake(&tmp, "01.000.000", true);
        std::fs::write(app.join("ui").join("a.txt"), b"old").unwrap();
        std::fs::write(app.join("ui").join("b.txt"), b"b").unwrap();
        assert_eq!(check(&app).unwrap_err(), Problem::Version("01.000.000".into()));
        // The update beside it: its program, one library, one changed file, one new.
        let update = tmp.join("PPSA01341-patch0");
        say(&update, "PPSA01341", VERSION, "Demon's Souls");
        for (f, t) in [("eboot.bin", "\x7fELFnew"), ("sce_module/libc.prx", "\x7fELFnew"), ("ui/A.TXT", "new"), ("text/c.txt", "c")] {
            let p = f.split('/').fold(update.clone(), |p, c| p.join(c));
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, t).unwrap();
        }
        // Whichever of them is chosen, or the folder they lie in.
        let same = |g: &Game| {
            assert_eq!((g.app.clone(), g.code_dir.as_str(), g.version.as_str()), (app.clone(), "", VERSION));
            assert_eq!(g.modules, ["sce_module/libc.prx", "decrypted/sce_module/libSceNpCppWebApi.prx"]);
            let read = |f: &str| String::from_utf8(g.source.read(f).unwrap()).unwrap();
            assert_eq!((read("eboot.bin").as_str(), read("ui/a.txt").as_str(), read("ui/b.txt").as_str(), read("text/c.txt").as_str()), ("\x7fELFnew", "new", "b", "c"));
        };
        for d in [&app, &update, &tmp] {
            same(&check(d).unwrap());
        }
        let g = check(&app).unwrap();
        let mut l: Vec<String> = g.source.list("ui").unwrap().into_iter().map(|e| e.name.to_lowercase()).collect();
        l.sort();
        assert_eq!(l, ["a.txt", "b.txt"]);
        assert_eq!(g.source.files_under("ui").len(), 2);
        assert!(g.source.is_dir("levels") && g.source.is_file("text/c.txt") && !g.source.is_file("text/d.txt") && g.source.list("nothing").is_err());
        // An archive of both is the updated game.
        let zar = tmp.join("both.zar");
        crate::zar::write_folders(&g.source.folders(), g.outdated(), &zar, 3, 2, &|_, _| true).unwrap();
        let z = check(&zar).unwrap();
        assert_eq!((z.version.as_str(), z.code_dir.as_str(), z.modules[1].as_str()), (VERSION, "", "decrypted/sce_module/libSceNpCppWebApi.prx"));
        assert_eq!(z.source.read("eboot.bin").unwrap(), b"\x7fELFnew");
        assert_eq!(z.source.read("ui/a.txt").unwrap(), b"new");
        // The update in the game's own folder, or one folder further down; another region's doesn't count.
        let (inside, further) = (app.join("update"), tmp.join("Updates").join("1.07"));
        std::fs::rename(&update, &inside).unwrap();
        same(&check(&app).unwrap());
        std::fs::create_dir_all(further.parent().unwrap()).unwrap();
        std::fs::rename(&inside, &further).unwrap();
        same(&check(&app).unwrap());
        say(&further, "PPSA01342", VERSION, "Demon's Souls");
        assert_eq!(check(&app).unwrap_err(), Problem::Version("01.000.000".into()));
        // A game without what its update brings whole (a disc's without the films).
        say(&further, "PPSA01341", VERSION, "Demon's Souls");
        std::fs::remove_dir_all(app.join("text")).unwrap();
        same(&check(&app).unwrap());
        same(&check(&tmp).unwrap());
        let beside = tmp.join("PPSA01341-patch0");
        std::fs::rename(&further, &beside).unwrap();
        same(&check(&beside).unwrap());
        std::fs::rename(&beside, &further).unwrap();
        std::fs::create_dir_all(app.join("text")).unwrap();
        say(&further, "PPSA01342", VERSION, "Demon's Souls");
        // An update without its game says what is missing; one that brings everything needs no other folder.
        assert_eq!(check(&further).unwrap_err(), Problem::MissingData("cp11demonssouls".into()));
        say(&app, "PPSA01342", "01.000.000", "Demon's Souls");
        for d in DATA_DIRS {
            std::fs::create_dir_all(further.join(d)).unwrap();
        }
        std::fs::write(further.join("sce_module").join(MODULES[1]), b"\x7fELF").unwrap();
        assert_eq!(check(&app).unwrap().app, further);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn checks() {
        let tmp = std::env::temp_dir().join(format!("dsconfig-game-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let dump = tmp.join("Demon-Souls-dump");
        let app = fake(&dump, VERSION, true);
        // (The dump's folder, the application folder, and the folder above the dump.)
        for d in [&dump, &app, &tmp] {
            let g = check(d).unwrap();
            assert_eq!(g.app, app);
            assert_eq!(g.source.host("decrypted/eboot.bin"), app.join("decrypted").join("eboot.bin"));
            assert_eq!(g.code_dir, "decrypted");
        }
        // (A library in the decrypted folder cut short: named with that folder.)
        let s = crate::self_file::tests::sample().1;
        let libc = app.join("decrypted").join("sce_module").join("libc.prx");
        std::fs::write(&libc, &s[..s.len() - 0x40]).unwrap();
        assert!(matches!(check(&dump).unwrap_err(), Problem::Unusable(f, why) if f == "decrypted\\sce_module\\libc.prx" && why.contains("past its end")));
        std::fs::remove_file(&libc).unwrap();
        assert_eq!(check(&dump).unwrap_err(), Problem::NoModule("libc.prx".into()));
        // (The decrypted copy cut short beside an encrypted one: the decrypted copy's reason.)
        std::fs::write(app.join("decrypted").join("eboot.bin"), &s[..s.len() - 0x40]).unwrap();
        let e = check(&dump).unwrap_err();
        assert!(matches!(&e, Problem::Unusable(f, why) if f == "decrypted\\eboot.bin" && why.contains("past its end")), "{e:?}");
        assert!(!e.to_string().contains(';'), "{e}");
        std::fs::remove_dir_all(app.join("decrypted")).unwrap();
        assert_eq!(check(&dump).unwrap_err(), Problem::Encrypted);
        // (A container cut short by a copy says why; an empty file is a missing one.)
        std::fs::write(app.join("eboot.bin"), &s[..s.len() - 0x40]).unwrap();
        assert!(matches!(check(&dump).unwrap_err(), Problem::Unusable(f, why) if f == "eboot.bin" && why.contains("past its end")));
        std::fs::write(app.join("eboot.bin"), b"").unwrap();
        assert_eq!(check(&dump).unwrap_err(), Problem::NoExecutable);
        // (The decrypted container itself is used as it is.)
        std::fs::write(app.join("eboot.bin"), &s).unwrap();
        std::fs::create_dir_all(app.join("sce_module")).unwrap();
        for m in MODULES {
            std::fs::write(app.join("sce_module").join(m), &s).unwrap();
        }
        assert_eq!((check(&dump).unwrap().app, check(&dump).unwrap().code_dir.as_str()), (app.clone(), ""));
        assert!(!Problem::Unusable("eboot.bin".into(), "x".into()).to_string().contains(';'));
        std::fs::remove_dir_all(&tmp).unwrap();

        let app = fake(&tmp, "01.006.000", false);
        assert_eq!(check(&tmp).unwrap_err(), Problem::Version("01.006.000".into()));
        std::fs::remove_dir_all(&tmp).unwrap();
        let app2 = fake(&tmp, VERSION, false);
        assert_eq!(app, app2);
        assert_eq!(check(&tmp).unwrap().code_dir, "");
        std::fs::remove_dir_all(app2.join("ui")).unwrap();
        assert_eq!(check(&tmp).unwrap_err(), Problem::MissingData("ui".into()));
        std::fs::remove_dir_all(&tmp).unwrap();
        assert_eq!(check(&tmp).unwrap_err(), Problem::NotFound);
        assert!(!Problem::Encrypted.to_string().contains(';'));
    }

    #[test]
    fn archives() {
        let tmp = std::env::temp_dir().join(format!("dsconfig-game-zar-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let dump = tmp.join("dump");
        let app = fake(&dump, VERSION, true);
        let zar = tmp.join("game.zar");
        crate::zar::write_folder(&dump, &zar, 3, 2, &|_, _| true).unwrap();
        let g = check(&zar).unwrap();
        assert_eq!(g.code_dir, "decrypted");
        assert!(g.source.is_archive() && g.app == zar);
        assert!(!tested_executable(&g).unwrap());
        // The folder's own check: as before, the source its folder.
        let f = check(&dump).unwrap();
        assert_eq!((f.app.clone(), f.code_dir.as_str()), (app.clone(), "decrypted"));
        // Without the game: not found in it; not an archive: refused.
        std::fs::remove_dir_all(app.join("sce_sys")).unwrap();
        let other = tmp.join("other.zar");
        crate::zar::write_folder(&dump, &other, 3, 2, &|_, _| true).unwrap();
        assert_eq!(check(&other).unwrap_err(), Problem::NotFoundInArchive);
        std::fs::write(tmp.join("junk.zar"), b"not an archive at all, just text, long enough for a footer........................................................................................................").unwrap();
        assert!(matches!(check(&tmp.join("junk.zar")), Err(Problem::Archive(_))));
        assert!(!Problem::NotFoundInArchive.to_string().contains(';'));
        std::fs::remove_dir_all(&tmp).unwrap();
    }
}
