//! A new player's first start: the programs the game will need, made before it asks for them, so that nothing stutters at its first
//! use (docs/native/PLAN.md, "Programs").
//!
//! The port carries a list of what its test runs needed and in what order (`programs.list`, `agc::outline`): fingerprints and the
//! draws' states, nothing of the game. The programs themselves come from the player's own files, are translated and compiled here
//! and kept in the renderer's store, from which every later start has them at once. `programs.have` beside the store says which list
//! has been worked through (another list, a newer port's, only adds what is new in it), and for which card, driver and translator
//! everything in the store was made last: with another one it is made again.

use agc::bundles;

/// Written by `crates/agc/examples/outline.rs` out of the stores of test runs.
static LIST: &[u8] = include_bytes!("programs.list");

fn have_file() -> std::path::PathBuf {
    crate::render::cache().join("programs.have")
}

/// This list's name.
fn name() -> String {
    format!("{:032x}", agc::programs::digest_of(&LIST.chunks(4).map(|c| c.iter().rev().fold(0u32, |a, &b| a << 8 | b as u32)).collect::<Vec<_>>()))
}

/// `programs.have`: the list worked through into the store, and what all of it was made for last (`made_for`).
fn have() -> (String, String) {
    let s = std::fs::read_to_string(have_file()).unwrap_or_default();
    let mut l = s.lines().map(|l| l.trim().to_string());
    (l.next().unwrap_or_default(), l.next().unwrap_or_default())
}

/// The card, its driver and the translator, in one name.
fn made_for(g: &gpulayer::Gpu, windows: bool) -> String {
    let c = &g.caps;
    let mark = u128::from_le_bytes(agc::made::mark(c, windows));
    format!("{mark:032x} {} {}", c.name, c.driver).replace(['\r', '\n'], " ")
}

/// Whether this list has been worked through into the store at hand.
fn done(programs: &agc::programs::Programs) -> bool {
    programs.known() != 0 && have().0 == name()
}

/// The list's records with the programs out of the game's files; None: said why.
fn records(code_dir: &str) -> Option<Vec<Vec<u8>>> {
    let t = std::time::Instant::now();
    let Some(mut o) = agc::outline::Outline::read(LIST) else {
        crate::error!("render: the list of programs to make ahead can't be read");
        return None;
    };
    let src = crate::game::source();
    let list = |d: &str| src.list(d).map(|v| v.into_iter().map(|e| (e.name, e.dir)).collect()).unwrap_or_default();
    let read = |p: &str| src.read(p).map_err(|e| e.to_string());
    let mut n = 0;
    let mut offer = |programs: &[bundles::Program]| {
        for p in programs {
            let from = bundles::Object::parse(&p.object).and_then(|x| x.program_offset()).unwrap_or(0) as usize / 4;
            o.offer(p.code.get(from..).unwrap_or(&[]));
            n += 1;
        }
    };
    let (bundles, bad) = bundles::read_game_with(&list, &read);
    bundles.iter().for_each(|b| offer(&b.programs));
    // (The executable's own programs, a handful: from the plain executable the port runs.)
    let exe = crate::game::join(code_dir, "eboot.bin");
    let own = read(&exe).and_then(|b| if b.starts_with(b"\x7fELF") { bundles::executable_bundle(&exe, &b) } else { Err("not a plain executable".into()) });
    match &own {
        Ok(b) => offer(&b.programs),
        Err(e) => crate::info!("render: the executable's own programs are made when they are needed: {e}"),
    }
    let (wanted, missing) = o.missing();
    crate::info!("render: {n} programs in the game's files ({} files not read) looked at in {:.1} s: {wanted} on the list, {missing} not found", bad.len(), t.elapsed().as_secs_f64());
    (n > 0).then(|| o.filled())
}

/// Everything on the list and in the store is made for `whom`: noted, for the next start and the launcher.
fn note_done(whom: &str) {
    let text = format!("{}\n{whom}\n", name());
    if std::fs::read_to_string(have_file()).is_ok_and(|s| s == text) {
        return;
    }
    let new = have_file().with_extension("new");
    if let Err(e) = std::fs::write(&new, text).and_then(|_| files::again(|| std::fs::rename(&new, have_file()))) {
        crate::warn!("render: which programs were made ahead could not be noted: {e}");
    }
}

/// What the renderers before this one kept in the player's folders, up to 4 GB that nothing reads any more, by their own names: in the
/// folder for shaders, and beside it.
const OLD: [&str; 16] = [
    "native-store",
    "native-translations",
    "native-prep",
    "pipelines",
    "translations",
    "native-pipelines.bin",
    "shader-specs.txt",
    "shader-specs.code",
    "prepared.txt",
    "prepare-progress.txt",
    "prepare-progress.stop",
    "prepare-progress.health",
    "store-identity.txt",
    "crashed.txt",
    "crash-suspect.txt",
    "programs.txt",
];
const OLD_BESIDE: [&str; 6] = ["native-prep", "prepare", "dlss-check.txt", "streamline-ok.txt", "streamline-deaths.txt", "streamline-crashed.txt"];

/// Lets that go, on a thread of its own, once everything is made for this renderer and a session before this one has ended as it should
/// (`ended_well`): whoever goes back to the version before after a first look still has it.
pub fn old_stores(paths: &dsconfig::paths::Paths, ended_well: bool) {
    // (A checkout's folders are its own business.)
    if paths.layout == dsconfig::paths::Layout::Dev || !ended_well || have().0 != name() {
        return;
    }
    let (shaders, cache) = (paths.shaders(), paths.cache.clone());
    let _ = std::thread::Builder::new().name("old-stores".into()).spawn(move || {
        let n = let_go(&shaders, &OLD) + let_go(&cache, &OLD_BESIDE);
        if n > 0 {
            crate::info!("render: what the renderers before this one kept is gone: {n} files and folders");
        }
    });
}

fn let_go(dir: &std::path::Path, names: &[&str]) -> usize {
    let gone = |n: &&str| {
        let p = dir.join(n);
        // (A link's own entry, never what it leads to.)
        match std::fs::symlink_metadata(&p) {
            Ok(m) if m.is_dir() => std::fs::remove_dir_all(&p).is_ok(),
            Ok(_) => std::fs::remove_file(&p).is_ok(),
            Err(_) => false,
        }
    };
    names.iter().filter(|n| gone(n)).count()
}

/// What the launcher asks (`--check`): the card, its driver, and whether the game's programs are made for them. It opens a device and
/// reads a note, nothing more, and changes nothing.
pub fn check() -> Result<Vec<String>, String> {
    super::log_here();
    let g = gpulayer::Gpu::new(&[], false, None)?;
    // (Every card the renderer runs on has the windows, `agc::space`: only a test run is without.)
    let (list, whom) = have();
    let kept = |f: &str| std::fs::metadata(crate::render::cache().join(f)).is_ok_and(|m| m.len() > 1 << 20);
    // (Where the device hands no compiled pipelines out they are in the driver's own form, `compiled_file`.)
    let made = list == name() && whom == made_for(g, true) && kept("programs.bin") && (kept("pipelines.kept") || kept("pipelines.bin"));
    Ok(vec![format!("device = {}", g.caps.name), format!("driver = {}", g.caps.driver), format!("prepared = {}", if made { "yes" } else { "no" })])
}

/// The preparation as a run of its own, without the game (`--prepare`): everything in the store and on the list compiled for this card
/// and driver, on all of the processor but two threads. Its progress goes into `progress` as the launcher reads it (thousandths), and
/// a file beside it ending in `.stop` ends it; what was made stays. Exit status: 0 done, 2 the game's files not read, 3 no device,
/// 4 stopped.
pub fn prepare(code_dir: &str, progress: &std::path::Path) -> i32 {
    let t = std::time::Instant::now();
    super::log_here();
    let cache = crate::render::cache();
    let _ = std::fs::create_dir_all(&cache);
    let stop = progress.with_extension("stop");
    let _ = std::fs::remove_file(&stop);
    *gpulayer::BINARIES.lock() = Some(cache.join("pipelines.kept"));
    let made = gpulayer::Gpu::new(&[], false, None).and_then(|g| agc::space::Space::new(g, false).map(|s| (g, s)));
    let (g, space) = match made {
        Ok(x) => x,
        Err(e) => {
            crate::error!("prepare: no device: {e}");
            return 3;
        }
    };
    let whom = made_for(g, space.windows().is_some());
    let programs = std::sync::Arc::new(agc::programs::Programs::new(g, space.windows().is_some(), (Vec::new(), None)));
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().saturating_sub(2).max(2));
    programs.memory(super::memory_left);
    programs.warm(&cache.join("programs.bin"), threads);
    if !done(&programs) {
        match records(code_dir) {
            Some(l) => {
                programs.more(l, threads, || {});
            }
            None => return 2,
        }
    }
    let write = |f: f64| {
        let new = progress.with_extension("tmp");
        let _ = std::fs::write(&new, format!("{} 1000\n", (f * 1000.0) as u32)).and_then(|_| std::fs::rename(&new, progress));
    };
    let mut said = 0;
    let mut stopping = false;
    loop {
        let (n, of) = programs.warmed();
        write(programs.progress());
        if n >= of {
            break;
        }
        if !stopping && stop.exists() {
            crate::info!("prepare: asked to stop: nothing more is begun");
            programs.stop();
            stopping = true;
        }
        let s = t.elapsed().as_secs() / 10;
        if s > said {
            said = s;
            crate::info!("prepare: {:.0}% after {} s: {}", programs.progress() * 100.0, s * 10, programs.line());
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    if !stopping {
        note_done(&whom);
    }
    let _ = std::fs::remove_file(progress);
    let _ = std::fs::remove_file(&stop);
    crate::info!("prepare: {} in {:.1} s on {threads} threads: {}", if stopping { "stopped" } else { "done" }, t.elapsed().as_secs_f64(), programs.line());
    if stopping { 4 } else { 0 }
}

/// The list has been worked through in this session.
static LISTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The list is being read: what it asks for isn't counted yet.
static READING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Before the game's own code starts, once the window is there: waits while much is still to be made (a first start without the
/// launcher's preparation, another driver, a newer port), and says so in the window. A start that finds everything made isn't held up:
/// what little there is to do is done beside it. (`DS_RENDER_WAIT=0`: not.)
pub fn before_the_game() {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(b) = super::BUILDER.get() else { return };
    if std::env::var("DS_RENDER_WAIT").is_ok_and(|v| v.trim() == "0") {
        return;
    }
    let t = std::time::Instant::now();
    let p = &b.programs;
    let mut said = None;
    loop {
        let (made, of) = p.warmed();
        let reading = READING.load(Relaxed);
        // (The store's own are made in some seconds from what is kept compiled: those need no wait.)
        if !reading && (made >= of || said.is_none() && t.elapsed().as_secs_f32() > 3.0 && p.progress() > 0.9) {
            break;
        }
        let k = (p.progress() * 100.0) as u32;
        if t.elapsed().as_secs_f32() > 3.0 && said != Some(k) {
            if said.is_none() {
                crate::info!("render: the game waits for its programs: {made} of {of} made");
            }
            // (For tests, `DS_NOTICE_SHOTS=1`: pictures of this screen, the control file isn't read yet.)
            if std::env::var_os("DS_NOTICE_SHOTS").is_some() && k % 20 == 0 {
                super::present::burst(format!("notice{k}"), 1, 1280);
            }
            said = Some(k);
            super::present::notice(&crate::textbox::Content {
                title: "Preparing the game for this PC".into(),
                text: if reading { "0%".into() } else { format!("{k}%") },
                placeholder: String::new(),
                max_len: 0,
                caret: false,
                hint: "This takes a few minutes the first time and again after a driver update.".into(),
                keys: None,
                list: None,
            });
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    if said.is_some() {
        crate::info!("render: the game goes on after {:.1} s of preparation", t.elapsed().as_secs_f64());
    }
    // (The launcher's answer: noted once nothing is left to be made. What little is left now is made beside the game.)
    let (programs, whom) = (b.programs.clone(), super::gpu().map(|g| made_for(g, super::space().is_some_and(|s| s.windows().is_some()))).unwrap_or_default());
    let _ = std::thread::Builder::new().name("render-noted".into()).spawn(move || {
        while { let (made, of) = programs.warmed(); made < of } || READING.load(Relaxed) {
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
        if done(&programs) || LISTED.load(Relaxed) {
            note_done(&whom);
        }
    });
}

/// Starts it on a thread of its own, once the game's files are known (`crate::game`). (`DS_RENDER_AHEAD=0` or `DS_RENDER_LIST=0`: not.)
pub fn start(code_dir: String) {
    let Some(b) = super::BUILDER.get() else { return };
    let off = |v: &str| std::env::var(v).is_ok_and(|v| v.trim() == "0");
    if off("DS_RENDER_AHEAD") || off("DS_RENDER_LIST") || b.programs.dumping() {
        return;
    }
    if done(&b.programs) {
        return;
    }
    let programs = b.programs.clone();
    READING.store(true, std::sync::atomic::Ordering::Relaxed);
    let run = move || {
        let l = records(&code_dir);
        // (The game waits for them, `before_the_game`: all of the processor but what the window needs.)
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get().saturating_sub(2).max(2));
        // (Noted only once all are made: a start that ends before goes on from where it was the next time.)
        if l.is_some_and(|l| programs.more(l, threads, || LISTED.store(true, std::sync::atomic::Ordering::Relaxed)) == 0) {
            crate::info!("render: all of them are in the store already");
        }
        READING.store(false, std::sync::atomic::Ordering::Relaxed);
    };
    if std::thread::Builder::new().name("render-list".into()).spawn(run).is_err() {
        READING.store(false, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_what_the_old_ones_kept_goes() {
        let d = std::env::temp_dir().join(format!("dsport-old-{}", std::process::id()));
        for f in ["native-store/pack.dat", "pipelines/a/b.bin", "prepared.txt", "made/programs.bin", "mine.txt"] {
            let p = d.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, "x").unwrap();
        }
        assert_eq!(super::let_go(&d, &super::OLD), 3);
        assert!(d.join("made/programs.bin").is_file() && d.join("mine.txt").is_file() && !d.join("pipelines").exists());
        assert_eq!(super::let_go(&d, &super::OLD), 0);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
