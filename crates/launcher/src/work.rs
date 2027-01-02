//! What takes its time, on threads of its own; what comes of it goes to the window's thread, which is woken for it. (Taken over from another port of the owner's, with this
//! port's own jobs: docs/PROVENANCE.md.)

use crate::cachemove::Moved;
use crate::log::Failed;
use crate::shaders::Answer;
use crate::update::{self, Offer};
use dsconfig::paths::Paths;
use dsconfig::whole::{self, Missing};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

/// What a folder or file was picked for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum For {
    /// The game's folder, or its archive.
    Game,
    Archive,
    /// Where the archive of it is to be, and the folder its archive is made into again.
    Compress,
    Unpack,
    Import,
    /// Where shaders and logs are kept.
    Cache,
    /// Where the saves are.
    Saves,
}

/// The work of which only one is done at a time, as each of them needs the others to leave its files alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Doing {
    Compress,
    Unpack,
    Move,
    /// The shaders of the version before, from another folder.
    Carry,
    Dlss,
    Fetch,
    Install,
}

#[derive(Debug)]
pub enum Told {
    Picked(For, Option<PathBuf>),
    /// The game has ended, with this code.
    Ended(u32),
    /// What the game's program says of its shaders.
    Checked(Result<Answer, String>),
    /// Whether the game's own program is the one the port was made with.
    Tested(PathBuf, bool),
    /// How far the game's files are looked at (of which copy, 0 to 1), and which aren't there.
    Files(String, f32),
    Looked(String, Result<Missing, String>, Duration),
    /// How far the work is, 0 to 1.
    Far(f32),
    /// How far the shaders are, and that they aren't made any further: how it ended.
    Preparing(f32),
    Prepared(Result<i32, String>),
    Compressed(PathBuf, Result<(u64, u64), Failed>),
    Unpacked(PathBuf, Result<(u64, u64), Failed>),
    Moved(Result<Moved, Failed>),
    Carried(Result<(), String>),
    Dlss(Result<(), Failed>),
    /// The first settings are there, chosen for this PC: what they are.
    Chosen(std::io::Result<Option<String>>),
    Release(Result<Option<Offer>, String>),
    /// The owner's launcher for all of their ports is out.
    Reshelve,
    Fetched(Offer, Result<Vec<String>, Failed>),
    Installed(Result<(), Failed>),
}

#[derive(Clone)]
pub struct Tell {
    to: Sender<Told>,
    wake: Arc<dyn Fn() + Send + Sync>,
}
impl Tell {
    pub fn tell(&self, t: Told) {
        let _ = self.to.send(t);
        (self.wake)();
    }
}

pub struct Work {
    pub tell: Tell,
    from: Receiver<Told>,
}

impl Work {
    pub fn new(wake: Arc<dyn Fn() + Send + Sync>) -> Work {
        let (to, from) = channel();
        Work { tell: Tell { to, wake }, from }
    }
    pub fn next(&self) -> Option<Told> {
        self.from.try_recv().ok()
    }
    /// Waits for it.
    pub fn wait(&self, ms: u64) -> Option<Told> {
        self.from.recv_timeout(Duration::from_millis(ms)).ok()
    }
    fn on(&self, f: impl FnOnce(&Tell) + Send + 'static) {
        let tell = self.tell.clone();
        std::thread::spawn(move || f(&tell));
    }

    /// Starts the game; `Ended` comes when it has. `at_once`: also where its shaders aren't made yet.
    pub fn play(&self, p: &Paths, safe: bool, at_once: bool) -> Result<(), String> {
        let mut c = Command::new(dsconfig::paths::game_exe_in(&p.exe_dir));
        c.current_dir(&p.exe_dir).args(safe.then_some("--safe-mode")).args(at_once.then_some("--at-once")).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        // (Tests hand the game more.)
        c.args(std::env::var("DS_LAUNCHER_ARGS").unwrap_or_default().split_whitespace());
        let from = std::time::SystemTime::now();
        let mut child = c.spawn().map_err(|e| e.to_string())?;
        crate::sys::let_in_front(child.id());
        let p = p.clone();
        self.on(move |t| {
            let code = child.wait().ok().and_then(|s| s.code()).unwrap_or(1) as u32;
            t.tell(Told::Ended(code));
            crate::ended::note(&p, child.id(), code, from);
        });
        Ok(())
    }
    /// The game runs already: `Ended` comes when it has.
    pub fn watch(&self, pid: u32) {
        self.on(move |t| t.tell(Told::Ended(crate::sys::wait_for(pid))));
    }
    pub fn check(&self, p: &Paths) {
        let p = p.clone();
        self.on(move |t| t.tell(Told::Checked(crate::shaders::ask(&p))));
    }
    /// The settings a first start begins with, or one after a `reset`, by how fast the card is (a second at most).
    pub fn choose(&self, p: &Paths, reset: bool) {
        let p = p.clone();
        self.on(move |t| {
            let c = probe::card().unwrap_or_default();
            let h = dsconfig::auto::Hardware::of(&p, c.name, c.vendor, c.discrete, c.vram_mib, c.step_ms);
            t.tell(Told::Chosen(dsconfig::auto::begin(&p, &h, reset)));
        });
    }
    pub fn tested(&self, g: dsconfig::game::Game) {
        self.on(move |t| {
            if let Ok(same) = dsconfig::game::tested_executable(&g) {
                t.tell(Told::Tested(g.app, same));
            }
        });
    }
    /// Looks whether every file of the game is there; `mark` says of which copy.
    pub fn files(&self, g: &dsconfig::game::Game, mark: String, stop: Arc<AtomicBool>) {
        let g = g.clone();
        self.on(move |t| {
            // (Many threads look at once: each tells by itself.)
            let tell = std::sync::Mutex::new(t.clone());
            let began = std::time::Instant::now();
            let far = |k: f32| tell.lock().unwrap_or_else(|e| e.into_inner()).tell(Told::Files(mark.clone(), k));
            match whole::missing(&g, &far, &stop) {
                Ok(None) => {}
                Ok(Some(m)) => t.tell(Told::Looked(mark, Ok(m), began.elapsed())),
                Err(e) => t.tell(Told::Looked(mark, Err(e.to_string()), began.elapsed())),
            }
        });
    }
    /// Makes the shaders for this graphics card, until everything is there or it is asked to stop.
    pub fn prepare(&self, p: &Paths, stop: Arc<AtomicBool>) {
        let p = p.clone();
        self.on(move |t| t.tell(Told::Prepared(crate::shaders::make(&p, &|k| t.tell(Told::Preparing(k)), &stop))));
    }
    pub fn compress(&self, from: &dsconfig::game::Game, to: &Path, stop: Arc<AtomicBool>) {
        let (from, to) = (from.clone(), to.to_path_buf());
        self.on(move |t| {
            // (Many threads count at once: each tells by itself.)
            let tell = std::sync::Mutex::new(t.clone());
            let r = crate::game::compress(&from, &to, &|k| tell.lock().unwrap_or_else(|e| e.into_inner()).tell(Told::Far(k)), &stop);
            t.tell(Told::Compressed(to, r));
        });
    }
    pub fn unpack(&self, from: PathBuf, to: PathBuf, stop: Arc<AtomicBool>) {
        self.on(move |t| {
            let tell = std::sync::Mutex::new(t.clone());
            let r = crate::game::unpack(&from, &to, &|k| tell.lock().unwrap_or_else(|e| e.into_inner()).tell(Told::Far(k)), &stop);
            t.tell(Told::Unpacked(to, r));
        });
    }
    pub fn move_cache(&self, p: &Paths, picked: &Path, stop: Arc<AtomicBool>) {
        let (p, picked) = (p.clone(), picked.to_path_buf());
        self.on(move |t| {
            let tell = std::sync::Mutex::new(t.clone());
            let r = crate::cachemove::go(&p, &picked, &|k| tell.lock().unwrap_or_else(|e| e.into_inner()).tell(Told::Far(k)), &stop);
            t.tell(Told::Moved(r));
        });
    }
    pub fn carry(&self, from: PathBuf, to: PathBuf, stop: Arc<AtomicBool>) {
        self.on(move |t| {
            let shown = std::cell::Cell::new(-1.0f32);
            let far = |k: f32| {
                if k - shown.get() >= 0.01 {
                    shown.set(k);
                    t.tell(Told::Far(k));
                }
            };
            t.tell(Told::Carried(crate::carry::take_shaders(&from, &to, &far, &stop)));
        });
    }
    pub fn dlss(&self, p: &Paths) {
        let p = p.clone();
        self.on(move |t| t.tell(Told::Dlss(crate::dlss::fetch(&p, &|f| t.tell(Told::Far(f))))));
    }
    /// NVIDIA's files that lie beside this version's program, kept for the next ones too.
    pub fn keep_dlss(&self, p: &Paths) {
        let p = p.clone();
        self.on(move |_| {
            if let Err(e) = crate::dlss::keep(&p) {
                crate::log::log(&p, &format!("DLSS: its files aren't kept for later versions, {e}"));
            }
        });
    }
    pub fn release(&self, address: String) {
        self.on(move |t| t.tell(Told::Release(update::check(&address))));
    }
    /// Asks whether the owner's launcher for all of their ports is out. Nothing is told as long as it isn't.
    pub fn reshelve(&self, address: String) {
        self.on(move |t| {
            if update::reshelve(&address) {
                t.tell(Told::Reshelve);
            }
        });
    }
    pub fn fetch(&self, p: &Paths, o: &Offer) {
        let (p, o) = (p.clone(), o.clone());
        self.on(move |t| {
            let r = update::fetch(&p, &o, &|f| t.tell(Told::Far(f)));
            t.tell(Told::Fetched(o, r));
        });
    }
    pub fn install(&self, p: &Paths, names: Vec<String>, o: &Offer) {
        let (p, o) = (p.clone(), o.clone());
        self.on(move |t| {
            // (The launcher's own question to the game first: it runs the game's program for a moment.)
            crate::shaders::wait_check();
            t.tell(Told::Installed(update::install(&p, &o, &names)));
        });
    }
}
