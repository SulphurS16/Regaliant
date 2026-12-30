//! A new player's first start: the programs the game will need, made before it asks for them, so that nothing stutters at its first
//! use (docs/native/PLAN.md, "Programs").
//!
//! The port carries a list of what its test runs needed and in what order (`programs.list`, `agc::outline`): fingerprints and the
//! draws' states, nothing of the game. The programs themselves come from the player's own files, are translated and compiled here
//! and kept in the renderer's store, from which every later start has them at once. `programs.have` beside the store says which list
//! has been worked through (another list, a newer port's, only adds what is new in it), and for which card, driver and translator
//! everything in the store was made last: with another one it is made again.
//!
//! Test runs don't come everywhere: two thirds of the game's programs aren't on the list, most of them effects, one for every spell and blow, the largest several seconds of compiling each. The files and
//! the rules the list brings (`agc::guess`) say how those will be used too. The launcher has them made after the list's, and calls it done with the last of them (`prepare`; until 2026-12-27 with the
//! list's). Whoever plays before that has them made as the engine reads them with a place, behind its loading screen (`bundle`).

use agc::bundles;

/// Written by `crates/agc/examples/outline.rs` out of the stores of test runs.
static LIST: &[u8] = include_bytes!("programs.list");

fn have_file() -> std::path::PathBuf {
    crate::render::cache().join("programs.have")
}

/// A thread that gives way to the game's, which load the place meanwhile.
fn calm() {
    // SAFETY: this thread's own priority.
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
}

/// The engine has read this file of shader programs, whole (`hle::libs::ampr`): what of it was drawn or run with before is taken from the disk, and what nobody has made yet is made now, in case it is wanted.
/// (`DS_RENDER_GUESS=0`: neither.)
pub fn bundle(bytes: &[u8]) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| !std::env::var("DS_RENDER_GUESS").is_ok_and(|v| v.trim() == "0")) {
        return;
    }
    let Some(b) = super::BUILDER.get() else { return };
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let threads = *THREADS.get_or_init(|| {
        b.programs.rules(rules(super::gpu().is_none_or(|g| g.caps.dynamic_clamp)));
        (gpulayer::processors() / 3).clamp(1, 8)
    });
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let all = *ALL.get_or_init(|| super::gpu().is_some_and(|g| have() == (name(), made_for(g, super::space().is_some_and(|s| s.windows().is_some())), true)));
    crate::hle::libs::fiber::with_room(|| b.programs.in_case(bytes, threads, calm, crate::loading::busy, !all));
}

/// The port's own programs, compiled before anything needs them, like the game's. Each is made where it is first needed, and some of that is only in play: the first picture in between with a figure, sparks or
/// fog in it. On a device that never made them the driver took 8 to 170 ms for each, once for every new player. (The release's own first start showed it, 2026-12-27: the stores of test runs had them from before.)
fn ours(g: &'static gpulayer::Gpu) {
    let t = std::time::Instant::now();
    let words = |b: &[u8]| -> Vec<u32> { b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() };
    let made = || -> Result<(), String> {
        for p in between::PROGRAMS {
            g.compute(&g.module(&words(p))?, 0)?;
        }
        resolve::Resolve::new(g)?;
        agc::depths::own_programs(g)?;
        screen::own_programs(g)
    };
    match made() {
        Ok(()) => crate::info!("render: the port's own programs are there after {:.2} s", t.elapsed().as_secs_f64()),
        Err(e) => crate::warn!("render: not all of the port's own programs could be made ahead: {e}"),
    }
}

/// This list's name.
fn name() -> String {
    format!("{:032x}", agc::programs::digest_of(&LIST.chunks(4).map(|c| c.iter().rev().fold(0u32, |a, &b| a << 8 | b as u32)).collect::<Vec<_>>()))
}

/// `programs.have`: the list worked through into the store, what all of it was made for last (`made_for`), and whether every other program of the game's was too.
fn have() -> (String, String, bool) {
    let s = std::fs::read_to_string(have_file()).unwrap_or_default();
    let mut l = s.lines().map(|l| l.trim().to_string());
    (l.next().unwrap_or_default(), l.next().unwrap_or_default(), l.next().is_some_and(|l| l == "all"))
}

/// Which programs are made anew though the translator's mark stayed, so that a player keeps all others (`agc::known::again`, `asks`): the preparation makes them, not the first minutes of play. Behind 0.3.1 those are
/// 2 compute programs and the pipelines of 37 for pixels: ".2".
const ROUND: &str = ".2";

/// The card, its driver and the translator, in one name.
fn made_for(g: &gpulayer::Gpu, windows: bool) -> String {
    let c = &g.caps;
    let mark = u128::from_le_bytes(agc::made::mark(c, windows));
    format!("{mark:032x}{ROUND} {} {}", c.name, c.driver).replace(['\r', '\n'], " ")
}

/// Whether this list has been worked through into the store at hand.
fn done(programs: &agc::programs::Programs) -> bool {
    programs.known() != 0 && have().0 == name()
}

/// The game's files of programs.
fn game_bundles() -> (Vec<bundles::Bundle>, usize) {
    let src = crate::game::source();
    let list = |d: &str| src.list(d).map(|v| v.into_iter().map(|e| (e.name, e.dir)).collect()).unwrap_or_default();
    let read = |p: &str| src.read(p).map_err(|e| e.to_string());
    let (b, bad) = bundles::read_game_with(&list, &read);
    (b, bad.len())
}

/// The rules for what no test run met. `clamps`: the card can clamp depth as it draws, as the one could that they were made on.
fn rules(clamps: bool) -> Vec<agc::guess::Pass> {
    let mut l = agc::outline::passes(LIST);
    if !clamps {
        l.iter_mut().for_each(|p| p.key.clamp = false);
    }
    l
}

/// The list's records with the programs out of the game's files; None: said why. `clamps`: as for `rules`.
fn records(code_dir: &str, (bundles, bad): &(Vec<bundles::Bundle>, usize), clamps: bool) -> Option<Vec<Vec<u8>>> {
    let t = std::time::Instant::now();
    let Some(mut o) = agc::outline::Outline::read(LIST) else {
        crate::error!("render: the list of programs to make ahead can't be read");
        return None;
    };
    let mut n = 0;
    let mut offer = |programs: &[bundles::Program]| {
        for p in programs {
            let from = bundles::Object::parse(&p.object).and_then(|x| x.program_offset()).unwrap_or(0) as usize / 4;
            o.offer(p.code.get(from..).unwrap_or(&[]));
            n += 1;
        }
    };
    bundles.iter().for_each(|b| offer(&b.programs));
    // (The executable's own programs, a handful: from the plain executable the port runs.)
    let exe = crate::game::join(code_dir, "eboot.bin");
    let own = crate::game::source().read(&exe).map_err(|e| e.to_string()).and_then(|b| if b.starts_with(b"\x7fELF") { bundles::executable_bundle(&exe, &b) } else { Err("not a plain executable".into()) });
    match &own {
        Ok(b) => offer(&b.programs),
        Err(e) => crate::info!("render: the executable's own programs are made when they are needed: {e}"),
    }
    let (wanted, missing) = o.missing();
    crate::info!("render: {n} programs in the game's files ({bad} files not read) looked at in {:.1} s: {wanted} on the list, {missing} not found", t.elapsed().as_secs_f64());
    (n > 0).then(|| if clamps { o.filled() } else { agc::outline::without_clamp(o.filled()) })
}

/// Everything on the list and in the store is made for `whom` (`all`: and whatever else the game's files hold, by the rules): noted, for the next start and the launcher.
fn note_done(whom: &str, all: bool) {
    // (What was once made stays, whoever notes it next.)
    let all = all || have() == (name(), whom.to_string(), true);
    let text = format!("{}\n{whom}\n{}", name(), if all { "all\n" } else { "" });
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

/// How long everything takes where it was timed last, in seconds, and how many programs a second that PC compiles then (`pace`): the owner's, a Ryzen 9 5900X with nothing else to do. It took 498 s on 2026-12-28 in the morning;
/// since then the large programs take a third of their time, some 3 of 10 of everything (AGC.md 44, worked out from a sample). Beside two other ports it took 522 s that night. (To be timed anew whenever the list, the
/// rules or the translator change: `--prepare` says both at its end, docs/native/TESTING.md.)
const TIMED: (f64, f64) = (350.0, 1080.0);

/// How many threads the preparation takes: all, and it gives way to everything else on the PC (`give_way`). (`DS_PREPARE_THREADS`: as a smaller processor. All but two until 2026-12-28: with 8 that was a tenth slower.)
fn threads() -> usize {
    std::env::var("DS_PREPARE_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or_else(|| gpulayer::processors().max(2))
}

/// This program goes behind the others, the driver's own threads with it.
fn give_way() {
    // SAFETY: this process's own priority.
    unsafe {
        use windows_sys::Win32::System::Threading::{BELOW_NORMAL_PRIORITY_CLASS, GetCurrentProcess, SetPriorityClass};
        SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
    }
}

/// How many programs a second this PC compiles on so many threads, tried for a moment with one of the port's own. Each time its third word is another (which tool made it, nothing else, as with `GPU_COLD`),
/// or the driver would take it from what it kept.
fn pace(g: &'static gpulayer::Gpu, threads: usize) -> Option<f64> {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    let words: Vec<u32> = between::ONWARD.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let salt = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u32) | 1;
    let (next, made) = (AtomicU32::new(0), AtomicU32::new(0));
    // (Two rounds, the first unmeasured: the driver's own start and the processor waking up.)
    let round = |n: u32| {
        let t = std::time::Instant::now();
        let (end, before) = (next.load(Relaxed) + n, made.load(Relaxed));
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| loop {
                    let k = next.fetch_add(1, Relaxed);
                    if k >= end {
                        return;
                    }
                    let mut w = words.clone();
                    w[2] = salt.wrapping_mul(2 * k + 1);
                    if g.module(&w).and_then(|m| g.compute(&m, 0)).is_ok() {
                        made.fetch_add(1, Relaxed);
                    }
                });
            }
        });
        next.store(end, Relaxed);
        (made.load(Relaxed) - before) as f64 / t.elapsed().as_secs_f64().max(1e-3)
    };
    round(threads as u32);
    let p = round(4 * threads as u32);
    (p > 0.0).then_some(p)
}

/// About how many minutes the preparation still takes on this PC, and how many programs a second it compiles.
fn minutes(g: &'static gpulayer::Gpu, whom: &str) -> Option<(u32, f64)> {
    // (Where all was made in an earlier round, only its few are left.)
    let few = have() == (name(), whom.replacen(ROUND, "", 1), true);
    let (left, pace) = (1.0 - if few { 0.95 } else { part(whom) }, pace(g, threads())?);
    Some(((TIMED.0 * left * TIMED.1 / pace / 60.0).round().max(1.0) as u32, pace))
}

fn part_file() -> std::path::PathBuf {
    crate::render::cache().join("programs.part")
}
/// How much of everything a preparation made before it was stopped, for this list and `whom`.
fn part(whom: &str) -> f64 {
    let s = std::fs::read_to_string(part_file()).unwrap_or_default();
    let mut l = s.lines();
    if l.next() == Some(&*name()) && l.next() == Some(whom) { l.next().and_then(|v| v.parse::<f64>().ok()).map_or(0.0, |v| (v / 1000.0).clamp(0.0, 1.0)) } else { 0.0 }
}
fn note_part(whom: &str, f: f64) {
    let _ = std::fs::write(part_file(), format!("{}\n{whom}\n{}\n", name(), (f * 1000.0) as u32));
}

/// What the launcher asks (`--check`): the card, its driver, whether the game's programs are made for them, and if not, about how long that takes here. It opens a device, reads a note and compiles for a
/// moment, nothing more, and changes nothing.
pub fn check() -> Result<Vec<String>, String> {
    super::log_here();
    let g = gpulayer::Gpu::new(&[], false, None)?;
    super::heat::tell(g);
    // (Every card the renderer runs on has the windows, `agc::space`: only a test run is without.)
    let (list, whom, all) = have();
    let kept = |f: &str| std::fs::metadata(crate::render::cache().join(f)).is_ok_and(|m| m.len() > 1 << 20);
    let here = made_for(g, true);
    let made = list == name() && whom == here && kept("programs.bin") && kept("pipelines.kept");
    let mut l = vec![format!("device = {}", g.caps.name), format!("driver = {}", g.caps.driver), format!("prepared = {}", if made && all { "all" } else if made { "yes" } else { "no" })];
    if !(made && all) {
        l.extend(minutes(g, &here).into_iter().flat_map(|(m, pace)| [format!("minutes = {m}"), format!("pace = {pace:.0}")]));
    }
    Ok(l)
}

/// The preparation as a run of its own, without the game (`--prepare`): everything in the store and on the list compiled for this card
/// and driver, on all of the processor, behind whatever else runs. Its progress goes into `progress` as the launcher reads it (thousandths), and
/// a file beside it ending in `.stop` ends it; what was made stays. Exit status: 0 done, 2 the game's files not read, 3 no device,
/// 4 stopped.
pub fn prepare(code_dir: &str, progress: &std::path::Path) -> i32 {
    let t = std::time::Instant::now();
    give_way();
    super::log_here();
    let cache = crate::render::cache();
    let _ = std::fs::create_dir_all(&cache);
    let stop = progress.with_extension("stop");
    let _ = std::fs::remove_file(&stop);
    super::keeps_here();
    // (The very device the game opens, with what the upscalers ask for: the driver gives a pipeline another name on one with other features, and what was made here would be made again at the first
    // start. Seen on 2026-12-27 as a card without anything beyond the weakest, where XeSS asks for some of it; with everything there the names are the same.)
    let made = super::device(false).and_then(|g| {
        super::heat::tell(g);
        agc::space::Space::new(g, false).map(|s| (g, s))
    });
    let (g, space) = match made {
        Ok(x) => x,
        Err(e) => {
            crate::error!("prepare: no device: {e}");
            return 3;
        }
    };
    let whom = made_for(g, space.windows().is_some());
    let own = std::thread::Builder::new().name("render-ours".into()).spawn(move || ours(g));
    let programs = std::sync::Arc::new(agc::programs::Programs::new(g, space.windows().is_some(), (Vec::new(), None)));
    let threads = threads();
    let pace = pace(g, threads).unwrap_or(0.0);
    crate::info!("prepare: this PC compiles {pace:.0} programs a second on {threads} threads");
    programs.memory(super::memory_left);
    programs.warm(&cache.join("programs.bin"), threads);
    let files = game_bundles();
    if !done(&programs) {
        match records(code_dir, &files, g.caps.dynamic_clamp) {
            Some(l) => {
                programs.more(l, threads, || {});
            }
            None => return 2,
        }
    }
    // (What comes after those counts from the start on: it is one wait for the player.)
    let rest = rest_of_the_game(&programs, &files.0, threads, g.caps.dynamic_clamp);
    drop(files);
    let write = |f: f64| {
        let new = progress.with_extension("tmp");
        let _ = std::fs::write(&new, format!("{} 1000\n", (f * 1000.0) as u32)).and_then(|_| std::fs::rename(&new, progress));
    };
    let mut said = 0;
    let mut stopping = false;
    let noted = std::cell::Cell::new(0);
    // (Every ten seconds, for whoever ends it without a word.)
    let note = |f: f64| {
        let s = t.elapsed().as_secs() / 10;
        if noted.replace(s) != s {
            note_part(&whom, f);
        }
    };
    loop {
        note(programs.progress());
        let (n, of) = programs.warmed();
        write(programs.progress().min(0.999));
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
        note_done(&whom, false);
        crate::info!("prepare: what play is known to need is there after {:.1} s on {threads} threads: {}", t.elapsed().as_secs_f64(), programs.line());
        if make_rest(&programs, rest, threads, &|| {
            if !programs.stopped() && stop.exists() {
                crate::info!("prepare: asked to stop: nothing more is begun");
                programs.stop();
            }
            write(programs.progress().min(0.999));
            note(programs.progress());
        }) {
            note_done(&whom, true);
            write(1.0);
            let _ = std::fs::remove_file(part_file());
        } else {
            stopping = true;
        }
    }
    if stopping {
        note_part(&whom, programs.progress());
    }
    if let Ok(own) = own {
        let _ = own.join();
    }
    let _ = std::fs::remove_file(progress);
    let _ = std::fs::remove_file(&stop);
    crate::info!("prepare: {} after {:.1} s (`TIMED`: with {pace:.0} programs a second): {}", if stopping { "stopped" } else { "done" }, t.elapsed().as_secs_f64(), programs.line());
    println!("{} after {:.0} s", if stopping { "Stopped" } else { "The shaders are ready" }, t.elapsed().as_secs_f64());
    if stopping { 4 } else { 0 }
}

/// What the rules say of everything that isn't on the list and not made yet, the longest first, and counted in the progress from now on.
fn rest_of_the_game(programs: &agc::programs::Programs, bundles: &[bundles::Bundle], threads: usize, clamps: bool) -> Vec<agc::programs::Cases> {
    let t = std::time::Instant::now();
    programs.rules(rules(clamps));
    let (next, all) = (std::sync::atomic::AtomicUsize::new(0), parking_lot::Mutex::new(Vec::new()));
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                while let Some(b) = bundles.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                    let c = programs.cases_of(&b.programs);
                    all.lock().extend(c);
                }
            });
        }
    });
    let mut l = all.into_inner();
    l.sort_by_key(|c: &agc::programs::Cases| std::cmp::Reverse(c.weight));
    let weight: u64 = l.iter().map(|c| c.weight).sum();
    programs.count_cases(weight);
    crate::info!("prepare: {} files of programs hold what no test run met, about {} s of compiling, found in {:.1} s", l.len(), weight / 1000, t.elapsed().as_secs_f64());
    l
}

/// Everything play is known to need is there. The rest is made now, until it is done or `programs` is stopped. Whether it is all done. `tell`: called ten times a second.
fn make_rest(programs: &agc::programs::Programs, l: Vec<agc::programs::Cases>, threads: usize, tell: &dyn Fn()) -> bool {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let (next, left) = (AtomicUsize::new(0), AtomicUsize::new(threads));
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                calm();
                while let Some(c) = l.get(next.fetch_add(1, Relaxed)).filter(|_| !programs.stopped()) {
                    programs.make_cases(c, true, &|| false);
                }
                left.fetch_sub(1, Relaxed);
            });
        }
        while left.load(Relaxed) > 0 {
            tell();
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    });
    !programs.stopped()
}

/// The list has been worked through in this session.
static LISTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// What no test run met is still to be made, and the game waits for it as well: nobody prepared before (`start`).
static RESTING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The list is being read: what it asks for isn't counted yet.
static READING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The player wants to play at once, though not everything is made (`--at-once`, the launcher's Play Anyway): the rest is made beside the game, by threads that give way to it.
pub static AT_ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Before the game's own code starts, once the window is there: waits until every program of the game's is made (a first start without the launcher's preparation, another driver, a newer port), and says
/// so in the window. A start that finds everything made isn't held up.
/// (`DS_RENDER_WAIT=0`, or the player's own wish, `AT_ONCE`: not. Until 2026-12-26 it went on once nine tenths were there, and the rest was made beside the first minutes of play.)
pub fn before_the_game() {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(b) = super::BUILDER.get() else { return };
    if AT_ONCE.load(Relaxed) || std::env::var("DS_RENDER_WAIT").is_ok_and(|v| v.trim() == "0") {
        return noted(b);
    }
    let t = std::time::Instant::now();
    let p = &b.programs;
    let mut said = None;
    loop {
        let (made, of) = p.warmed();
        let reading = READING.load(Relaxed);
        if !reading && made >= of && !RESTING.load(Relaxed) {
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
    noted(b);
}
/// Once nothing is left to be made it is noted, on a thread of its own.
fn noted(b: &agc::build::Builder) {
    // (With everything prepared nothing is to be compiled in play: the log says what is.)
    if have().2 {
        gpulayer::SAID_IN_PLAY.store(200, std::sync::atomic::Ordering::Relaxed);
    }
    // (The launcher's answer: noted once nothing is left to be made. What little is left now is made beside the game.)
    let (programs, whom) = (b.programs.clone(), super::gpu().map(|g| made_for(g, super::space().is_some_and(|s| s.windows().is_some()))).unwrap_or_default());
    let _ = std::thread::Builder::new().name("render-noted".into()).spawn(move || {
        while { let (made, of) = programs.warmed(); made < of } || READING.load(std::sync::atomic::Ordering::Relaxed) {
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
        if done(&programs) || LISTED.load(std::sync::atomic::Ordering::Relaxed) {
            note_done(&whom, false);
        }
    });
}

/// Started past the launcher, and not prepared for this card and driver yet: the launcher is opened as if Play had been pressed there, and asks whether to do that first. (Only the player has it begun: the owner,
/// 2026-12-28. Without a launcher beside it, and in tests, the game prepares itself, `before_the_game`.) True: it is open, and this program has nothing more to do.
pub fn over_to_the_launcher() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    // (`DS_ASK_LAUNCHER=1`: in a test too.)
    let test = std::env::var_os("DS_ASK_LAUNCHER").is_none() && ["DS_WINDOW_BEHIND", "DS_RENDER_AHEAD", "DS_RENDER_LIST", "DS_RENDER_REST", "DS_RENDER_WAIT"].iter().any(|v| std::env::var_os(v).is_some());
    let launcher = crate::paths().exe_dir.join(dsconfig::paths::LAUNCHER_EXE);
    if AT_ONCE.load(Relaxed) || test || super::BUILDER.get().is_none() || !launcher.is_file() {
        return false;
    }
    let whom = super::gpu().map(|g| made_for(g, super::space().is_some_and(|s| s.windows().is_some()))).unwrap_or_default();
    have() != (name(), whom, true) && std::process::Command::new(launcher).current_dir(&crate::paths().exe_dir).arg("--play").spawn().is_ok()
}

/// Starts it on a thread of its own, once the game's files are known (`crate::game`). (`DS_RENDER_AHEAD=0` or `DS_RENDER_LIST=0`: not.)
pub fn start(code_dir: String) {
    let Some(b) = super::BUILDER.get() else { return };
    let off = |v: &str| std::env::var(v).is_ok_and(|v| v.trim() == "0");
    if off("DS_RENDER_AHEAD") || off("DS_RENDER_LIST") || b.programs.dumping() {
        return;
    }
    // (From what is kept some ten milliseconds, beside everything else.)
    if let Some(g) = super::gpu() {
        let _ = std::thread::Builder::new().name("render-ours".into()).spawn(move || ours(g));
    }
    let ahead = AT_ONCE.load(std::sync::atomic::Ordering::Relaxed);
    let whom = super::gpu().map(|g| made_for(g, super::space().is_some_and(|s| s.windows().is_some()))).unwrap_or_default();
    // (Test runs leave out what no test run met: `DS_RENDER_REST=0`.)
    let rest = !ahead && !off("DS_RENDER_REST") && have() != (name(), whom.clone(), true);
    if done(&b.programs) && !rest {
        return;
    }
    let programs = b.programs.clone();
    READING.store(true, std::sync::atomic::Ordering::Relaxed);
    RESTING.store(rest, std::sync::atomic::Ordering::Relaxed);
    let run = move || {
        let files = game_bundles();
        let clamps = super::gpu().is_none_or(|g| g.caps.dynamic_clamp);
        let l = if done(&programs) { Some(Vec::new()) } else { records(&code_dir, &files, clamps) };
        // (The game waits for them, `before_the_game`: all of the processor but what the window needs. Beside it, a third, and quietly.)
        let n = gpulayer::processors();
        let threads = if ahead {
            programs.calm(calm);
            (n / 3).max(1)
        } else {
            n.saturating_sub(2).max(2)
        };
        // (Noted only once all are made: a start that ends before goes on from where it was the next time.)
        let read = l.is_some();
        if l.is_some_and(|l| programs.more(l, threads, || LISTED.store(true, std::sync::atomic::Ordering::Relaxed)) == 0) {
            crate::info!("render: all of them are in the store already");
        }
        if rest && read {
            // (As the launcher's preparation, `prepare`.)
            let l = rest_of_the_game(&programs, &files.0, threads, clamps);
            drop(files);
            READING.store(false, std::sync::atomic::Ordering::Relaxed);
            while { let (made, of) = programs.warmed(); made < of } {
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            if make_rest(&programs, l, threads, &|| {}) {
                note_done(&whom, true);
            }
        }
        READING.store(false, std::sync::atomic::Ordering::Relaxed);
        RESTING.store(false, std::sync::atomic::Ordering::Relaxed);
    };
    if std::thread::Builder::new().name("render-list".into()).spawn(run).is_err() {
        READING.store(false, std::sync::atomic::Ordering::Relaxed);
        RESTING.store(false, std::sync::atomic::Ordering::Relaxed);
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
