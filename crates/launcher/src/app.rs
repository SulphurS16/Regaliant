//! What the launcher knows and does, and its pages, laid out as those of the owner's other ports are (docs/PROVENANCE.md): tabs, the page's controls, a
//! line that says what there is to say, and the buttons every page has. Everything it changes is in the files the game reads itself, in the game's own form (`dsconfig`); what the game changes
//! while it runs is read again.

use crate::carry::{self, Carried};
use crate::log::log;
use crate::saves::{self, Backup};
use crate::shaders::{self, Answer};
use crate::shortcuts::{self, Place};
use crate::ui::{BAD, DIM, TEXT, Ui, id};
use crate::update::{self, Offer};
use crate::work::{Doing, For, Told, Work};
use crate::{VERSION, cachemove, dlss, game, sys, uninstall};
use dsconfig::bindings::{self, ACTIONS, Layout, PAD_ACTIONS};
use dsconfig::display::{self, Choice, Monitor};
use dsconfig::paths::{Launch, Layout as Where, Paths};
use dsconfig::settings::Settings;
use dsconfig::table::{self, Kind, PAGES};
use dsconfig::words::{put, t};
use dsconfig::{exit, game::Game};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant, SystemTime};

/// Where the launcher leads.
const LINKS: [(&str, &str); 1] = [("Join the Discord", "https://discord.gg/rSr5JhxxtZ")];
/// Where players tell what went wrong.
const REPORTS: &str = "https://github.com/SulphurS16/Regaliant/issues";

const TABS: [&str; 9] = ["Game", "Display", "Graphics", "Image", "Effects", "Controls", "Keys and Buttons", "General", "Saves"];
/// The page of `dsconfig::table` a tab shows.
const PAGE_OF: [Option<usize>; 9] = [None, Some(0), Some(1), Some(2), Some(3), Some(4), None, Some(5), None];
const GAME: usize = 0;
const IMAGE: usize = 3;
const KEYS: usize = 6;
const GENERAL: usize = 7;
const SAVES: usize = 8;

/// The setting beside which a number of the player's own can be written.
const LIMIT: &str = "FrameLimit";

/// Where a page's controls begin, and how wide they can be.
const LEFT: f32 = 16.0;
const WIDE: f32 = 748.0;
/// The lists beside their names.
const LIST: (f32, f32) = (220.0, 340.0);
const FIRST: f32 = 62.0;

/// As long as it may stay open how much there is to prepare for the graphics card: the game's program is asked first, which opens a device for it. (With everything there it is known by then.)
const A_MOMENT: Duration = Duration::from_millis(4000);

/// What the window has to do for the launcher.
#[derive(Debug, PartialEq)]
pub enum Act {
    Close,
    /// Close, and start the launcher that is in place now.
    StartAgain,
    Hide,
    Show,
    Open(String),
    Pick(For, Option<PathBuf>),
}

/// A question over the page. Its words are the player's already.
struct Ask {
    text: String,
    buttons: Vec<&'static str>,
    tick: Option<(&'static str, bool)>,
    then: Then,
}
#[derive(Clone, PartialEq)]
enum Then {
    Nothing,
    Close,
    Reset,
    Remove,
    Dlss,
    /// The game ended by a fault.
    Fault,
    /// Make this archive of the game's folder; play from it.
    Compress(dsconfig::game::Game, PathBuf),
    PlayFrom(PathBuf),
    Restore(Backup),
    /// Stop what is being done and close.
    Stop,
    /// The releases' page.
    Page,
    /// The folder for shaders and logs isn't there.
    Lost,
    /// The copy before this one still runs, and has things to take over.
    Again,
    /// Play, though the shaders aren't made yet.
    PlayNow,
}

/// What is being done, of which there is only one at a time.
struct Job {
    what: Doing,
    far: f32,
    stop: Arc<AtomicBool>,
}
impl Job {
    fn stopping(&self) -> bool {
        self.stop.load(Relaxed)
    }
}

/// A setting's list: what the player reads, which one it is at, and what each stands for.
struct List {
    names: Vec<String>,
    now: usize,
    values: Vec<f32>,
}

pub struct App {
    paths: Paths,
    launch: Launch,
    /// The launcher's own program.
    own: PathBuf,
    settings: Settings,
    /// When the files the game may change were last written.
    stamps: Vec<Option<SystemTime>>,
    /// The settings are there and can't be read now: nothing is written over them.
    unread: bool,
    monitors: Vec<Monitor>,
    choice: Choice,
    /// The chosen screen's resolutions and rates.
    resolutions: Vec<(u32, u32)>,
    rates: Vec<u32>,
    sound: Vec<(String, String)>,
    device: String,
    /// The keys and buttons, and the file's text they came from.
    layout: Layout,
    layout_text: String,
    tab: usize,
    /// Another page is shown: nothing stays open of the last one.
    pub turned: bool,
    /// The game that was chosen (a folder or an archive), what it is, and what is wrong with it.
    chosen: Option<PathBuf>,
    game: Option<Game>,
    wrong: Option<String>,
    /// Its own program isn't the one the port was made with.
    other: bool,
    answer: Option<Result<Answer, String>>,
    /// How far the shaders are that the game needs for this graphics card (1: play needs nothing more), since when they are made, and the word to stop.
    preparing: Option<f32>,
    since: Instant,
    halt: Option<Arc<AtomicBool>>,
    /// The game starts once they are there.
    waits: bool,
    /// When Play was pressed before it was known how much there is to make.
    pressed: Option<Instant>,
    running: bool,
    job: Option<Job>,
    /// The launcher closes once what is being done has stopped.
    closes: bool,
    custom_rate: bool,
    status: (String, bool),
    ask: Option<Ask>,
    backups: Vec<Backup>,
    offer: Option<Offer>,
    /// A release that is unpacked already, but couldn't be put in place then.
    ready: Option<(Offer, Vec<String>)>,
    earlier: Option<String>,
    /// The action whose new key (or controller button: true) is waited for.
    catching: Option<(bool, &'static str)>,
    pub work: Work,
    pub acts: Vec<Act>,
}

/// The settings a reset puts back lie in these files.
fn setting_files(p: &Paths) -> [PathBuf; 4] {
    [p.settings_file(), p.display_file(), p.controls_file(), p.user.join("audio-device.txt")]
}

impl App {
    /// `carried`: what was taken over from the version before.
    pub fn new(paths: Paths, carried: Carried, own: PathBuf, work: Work) -> App {
        let mut a = App {
            launch: Launch::load(&paths), own, settings: Settings::default(), stamps: Vec::new(), unread: false, monitors: Vec::new(), choice: Choice::default(), resolutions: Vec::new(), rates: Vec::new(),
            sound: sys::audio_devices(), device: String::new(), layout: Layout::read(bindings::default_text()).expect("the default keys"), layout_text: String::new(), tab: GAME, turned: false, chosen: None, game: None,
            wrong: None, other: false, answer: None, preparing: None, since: Instant::now(), halt: None, waits: false, pressed: None, running: false, job: None, closes: false, custom_rate: false, status: Default::default(), ask: None, backups: Vec::new(), offer: None, ready: None,
            earlier: None, catching: None, work, acts: Vec::new(), paths,
        };
        let pc = game::this_pc().iter().map(|(n, v)| format!("{n} {v}")).collect::<Vec<_>>().join(", ");
        log(&a.paths, &format!("launcher {VERSION}, {pc}, {} threads", sys::threads()));
        // (A swap of files that was cut short is undone before anything is looked at.)
        let note = update::recover(&a.paths);
        a.earlier = update::earlier(&a.paths);
        match a.paths.cache_fault() {
            Some((said, why)) => {
                log(&a.paths, &format!("shaders and logs: {why}"));
                a.ask = Some(Ask { text: t(&said), buttons: vec!["Try Again", "Choose...", "Default"], tick: None, then: Then::Lost });
            }
            None => a.hand_over(),
        }
        a.screens();
        a.read_again();
        a.look_at_game();
        a.running_before();
        a.carried(carried);
        a.first();
        if let Some(n) = note {
            a.fail(n);
        }
        a.check();
        if a.launch.check_updates
            && let Some(address) = update::address(&a.paths)
        {
            a.work.release(address);
        }
        a
    }

    fn say(&mut self, text: &str) {
        self.status = (t(text), false);
    }
    fn fail(&mut self, text: &str) {
        self.status = (t(text), true);
    }
    /// What the player is told, and what the log says besides.
    fn failed(&mut self, what: &str, f: crate::log::Failed) {
        log(&self.paths, &format!("{what}: {}", f.1));
        self.fail(f.0);
    }
    fn tell(&mut self, text: String) {
        self.ask = Some(Ask { text, buttons: vec!["OK"], tick: None, then: Then::Nothing });
    }

    // ---- What is on the disk -----------------------------------------------------------------------------------------------------------------------------

    /// The programs the launcher starts use the folder it uses.
    fn hand_over(&self) {
        if self.paths.layout == Where::Installed {
            cachemove::hand_over(&self.paths.cache);
        }
    }

    /// What became of the things of the version before, in another folder.
    fn carried(&mut self, c: Carried) {
        match c {
            Carried::Nothing => {}
            Carried::Later => {
                log(&self.paths, "taking over: the copy before is running");
                self.ask = Some(Ask { text: t("Close the game first."), buttons: vec!["Try Again", "Cancel"], tick: None, then: Then::Again });
            }
            Carried::Done(e) => {
                log(&self.paths, &format!("taking over: settings and saves come from {}", e.paths.user.display()));
                self.say("The settings and saves of the earlier version are here.");
                if let Some((from, to)) = carry::shaders(&e, &self.paths) {
                    let said = std::mem::take(&mut self.status);
                    let stop = self.begin(Doing::Carry);
                    self.status = said;
                    self.work.carry(from, to, stop);
                }
            }
            Carried::Failed(why) => {
                log(&self.paths, &format!("taking over: not all of it, {why}"));
                self.fail("Not all of the earlier version could be taken over. It is still there.");
            }
        }
    }

    /// The game runs already, or one didn't end as it should.
    fn running_before(&mut self) {
        let marker = self.paths.running_marker();
        let Ok(m) = std::fs::read_to_string(&marker) else { return };
        match m.lines().find_map(|l| l.strip_prefix("pid ")?.trim().parse::<u32>().ok()).filter(|p| sys::game_runs(*p)) {
            Some(pid) => {
                self.running = true;
                self.say("The game is running.");
                self.work.watch(pid);
            }
            None => {
                let _ = std::fs::remove_file(&marker);
                self.say("The game didn't end properly last time. Safe Mode may help.");
            }
        }
    }

    /// The screens as they are now.
    pub fn screens(&mut self) {
        self.monitors = display::monitors();
        self.modes();
    }
    fn screen(&self) -> usize {
        let of = |f: &dyn Fn(&Monitor) -> bool| self.monitors.iter().position(f);
        of(&|m| !self.choice.monitor.is_empty() && m.device.eq_ignore_ascii_case(&self.choice.monitor)).or_else(|| of(&|m| m.primary)).unwrap_or(0)
    }
    fn modes(&mut self) {
        let modes = self.monitors.get(self.screen()).map(|m| display::modes(&m.device)).unwrap_or_default();
        self.resolutions = Vec::new();
        for m in &modes {
            if !self.resolutions.contains(&(m.w, m.h)) {
                self.resolutions.push((m.w, m.h));
            }
        }
        self.rates = modes.iter().map(|m| m.hz).collect();
        self.rates.sort_by(|a, b| b.cmp(a));
        self.rates.dedup();
    }

    /// The folder the saves are in now.
    fn save_folder(&self) -> PathBuf {
        saves::folder(&self.paths, self.settings.get("SaveFolder"))
    }
    fn written(&self) -> Vec<Option<SystemTime>> {
        setting_files(&self.paths).iter().map(|f| std::fs::metadata(f).and_then(|m| m.modified()).ok()).collect()
    }
    /// The settings and saves as their files have them.
    pub fn read_again(&mut self) {
        let stamps = self.written();
        if stamps != self.stamps {
            match Settings::read(&self.paths.settings_file()) {
                Ok(s) => (self.settings, self.unread) = (s, false),
                Err(e) => {
                    log(&self.paths, &format!("the settings can't be read now, {e}"));
                    self.unread = true;
                    self.fail("The settings can't be read now.");
                }
            }
            self.choice = display::read_choice(&self.paths.display_file());
            self.modes();
            self.device = files::read_text(&self.paths.user.join("audio-device.txt")).ok().flatten().unwrap_or_default().trim().to_string();
            self.layout_text = files::read_text(&self.paths.controls_file()).ok().flatten().unwrap_or_else(|| bindings::default_text().to_string());
            // (A file with a line the game doesn't know: the game plays with its own keys then, and so they are shown.)
            self.layout = Layout::read(&self.layout_text).or_else(|| Layout::read(bindings::default_text())).expect("the default keys");
            self.stamps = stamps;
        }
        self.backups = saves::backups(&self.save_folder());
    }
    fn write(&mut self) {
        if self.unread {
            return self.fail("The settings can't be read now.");
        }
        let r = self.settings.write(&self.paths.settings_file());
        self.wrote(r);
    }
    /// A file of the settings was written, or not.
    fn wrote(&mut self, r: std::io::Result<()>) {
        match r {
            Ok(()) => self.stamps = self.written(),
            Err(e) => {
                log(&self.paths, &format!("the settings can't be written, {e}"));
                self.fail("The settings can't be written. The disk may be full.");
            }
        }
    }

    fn look_at_game(&mut self) {
        self.chosen = self.paths.chosen_game();
        (self.game, self.wrong, self.other) = (None, None, false);
        let Some(dir) = self.chosen.clone() else { return };
        match dsconfig::game::check(&dir) {
            Ok(g) => {
                self.work.tested(g.clone());
                self.game = Some(g);
            }
            Err(e) => {
                log(&self.paths, &format!("the game: {}{}", e, e.why().map_or(String::new(), |w| format!(" ({w})"))));
                self.wrong = Some(t(&e.to_string()));
            }
        }
    }
    fn title(&self) -> String {
        self.game.as_ref().map_or_else(|| dsconfig::game::TITLE_ID.to_string(), |g| g.id.clone())
    }
    /// A build in its project: nothing of it is replaced or removed.
    fn package(&self) -> bool {
        self.paths.layout != Where::Dev
    }

    /// Asks the game's program for its shaders. What is missing is made then.
    fn check(&mut self) {
        (self.answer, self.preparing, self.since) = (None, None, Instant::now());
        if self.game.is_some() && !self.running && self.job.is_none() && dsconfig::paths::game_exe_in(&self.paths.exe_dir).is_file() {
            self.work.check(&self.paths);
        } else {
            self.answer = Some(Err(String::new()));
        }
    }
    /// The game's files are right, and nobody else needs the graphics card: its driver gets to work while the player looks round.
    fn prepare(&mut self) {
        let Some(Ok(a)) = &self.answer else {
            // (The game says itself what is wrong with the card.)
            self.preparing = Some(1.0);
            return;
        };
        // (All of them, not those alone that tests have met: an effect nobody has seen yet takes seconds, whenever it is.)
        self.preparing = Some(if a.all || a.version != VERSION { 1.0 } else { 0.0 });
        self.since = Instant::now();
        if !a.all && a.version == VERSION && self.halt.is_none() && !self.running && self.job.is_none() {
            let stop = Arc::new(AtomicBool::new(false));
            self.halt = Some(stop.clone());
            self.work.prepare(&self.paths, stop);
        }
    }
    /// Ends that, for whoever needs its files or the graphics card. (What is made by then is kept. `shaders::wait_check` waits for its end.)
    fn leave_it(&mut self) {
        if let Some(h) = self.halt.take() {
            h.store(true, Relaxed);
        }
    }
    /// How far it is, if it takes its time. (With everything there it is over at once.)
    fn prepared(&self) -> Option<f32> {
        self.preparing.filter(|p| *p < 1.0 && (self.waits || self.pressed.is_some() || self.since.elapsed() > Duration::from_millis(1500)))
    }

    // ---- What comes from outside -------------------------------------------------------------------------------------------------------------------------

    fn begin(&mut self, what: Doing) -> Arc<AtomicBool> {
        // (It reads the game's files or changes the port's own.)
        if what != Doing::Dlss {
            self.leave_it();
        }
        let stop = Arc::new(AtomicBool::new(false));
        self.job = Some(Job { what, far: 0.0, stop: stop.clone() });
        self.status = Default::default();
        stop
    }
    /// It is done, or has stopped. Whether the launcher closes now.
    fn end(&mut self) -> bool {
        let did = self.job.take().map(|j| j.what);
        if self.closes {
            self.acts.push(Act::Close);
        } else if did.is_some_and(|d| d != Doing::Dlss) && !self.running {
            // (What waited for it goes on.)
            self.check();
        }
        self.closes
    }
    fn doing(&self, what: Doing) -> Option<&Job> {
        self.job.as_ref().filter(|j| j.what == what)
    }

    pub fn told(&mut self, told: Told) {
        match told {
            Told::Picked(_, None) => {}
            Told::Picked(For::Game | For::Archive, Some(p)) => self.choose(&p),
            Told::Picked(For::Compress, Some(p)) => self.compress(p),
            Told::Picked(For::Import, Some(p)) => self.import(&p),
            Told::Picked(For::Cache, Some(p)) if self.job.is_none() && !self.running => {
                let stop = self.begin(Doing::Move);
                self.work.move_cache(&self.paths, &p, stop);
            }
            Told::Picked(For::Cache, _) => {}
            Told::Ended(code) => self.ended(code),
            Told::Checked(r) => {
                match &r {
                    Ok(a) => log(&self.paths, &format!("the game's program {}, {}, shaders {}", a.version, a.card, if a.all { "made" } else if a.ready { "made but for the rare ones" } else { "to be made" })),
                    Err(e) => log(&self.paths, &format!("the game's program doesn't answer, {e}")),
                }
                self.answer = Some(r);
                self.prepare();
                self.go_on();
            }
            Told::Preparing(k) if self.halt.is_some() => {
                self.preparing = Some(k.max(self.preparing.unwrap_or(0.0)));
                self.go_on();
            }
            Told::Preparing(_) => {}
            Told::Prepared(r) => {
                log(&self.paths, &format!("shaders: ended, {r:?}"));
                // (Asked to stop: somebody else goes on.)
                if self.halt.take().is_some() {
                    self.preparing = Some(1.0);
                    if let (Some(Ok(a)), Ok(crate::shaders::DONE)) = (&mut self.answer, &r) {
                        (a.ready, a.all) = (true, true);
                    }
                    self.go_on();
                }
            }
            Told::Tested(p, same) => {
                if self.game.as_ref().is_some_and(|g| g.app == p) {
                    self.other = !same;
                }
            }
            Told::Far(k) => {
                if let Some(j) = &mut self.job {
                    j.far = k;
                }
            }
            Told::Compressed(to, r) => {
                if self.end() {
                    return;
                }
                match r {
                    Ok((new, old)) => {
                        log(&self.paths, &format!("compress: {new} bytes of {old}"));
                        self.ask = Some(Ask { text: put("The archive is ready, {} instead of {}. Play from it from now on?", &[&sys::gb(new), &sys::gb(old)]), buttons: vec!["Yes", "No"], tick: None, then: Then::PlayFrom(to) });
                    }
                    Err(e) => self.failed("compress", e),
                }
            }
            Told::Moved(r) => {
                match r {
                    Ok(m) => {
                        log(&self.paths, &format!("shaders and logs are in {} now", m.to.display()));
                        self.moved(&m.to);
                        match m.left {
                            Some(old) => self.status = (put("They are in the new folder now. Delete the old one by hand, {}.", &[&old.display().to_string()]), false),
                            None => self.say("They are in the new folder now."),
                        }
                    }
                    Err(e) => self.failed("shaders and logs", e),
                }
                self.end();
            }
            Told::Carried(r) => {
                if let Err(e) = r {
                    log(&self.paths, &format!("taking over: the shaders stay behind, {e}"));
                }
                self.end();
            }
            Told::Dlss(r) => {
                match r {
                    Ok(()) => {
                        log(&self.paths, "DLSS: downloaded and checked");
                        self.say("DLSS is ready.");
                    }
                    Err(e) => self.failed("DLSS", e),
                }
                self.end();
            }
            Told::Chosen(r) => {
                match r {
                    Ok(l) => l.iter().for_each(|l| log(&self.paths, &format!("settings for this PC: {l}"))),
                    Err(e) => log(&self.paths, &format!("the first settings can't be written, {e}")),
                }
                self.read_again();
            }
            Told::Release(Ok(o)) => {
                log(&self.paths, &o.as_ref().map_or_else(|| format!("update: {VERSION} is the newest"), |o| format!("update: {} is out", o.version)));
                self.offer = o;
            }
            Told::Release(Err(e)) => log(&self.paths, &format!("update: no answer, {e}")),
            Told::Fetched(o, Ok(names)) => {
                if self.end() {
                    return;
                }
                self.ready = Some((o, names));
                self.install();
            }
            Told::Fetched(o, Err(e)) => {
                let refused = e.0 == update::REFUSED;
                self.failed(&format!("the update to {}", o.version), e);
                if !self.end() && refused {
                    self.ask = Some(Ask { text: std::mem::take(&mut self.status).0, buttons: vec!["Open", "Close"], tick: None, then: Then::Page });
                }
            }
            Told::Installed(Ok(())) => self.acts.push(Act::Close),
            Told::Installed(Err(e)) => {
                self.job = None;
                self.check();
                self.ready = None;
                self.earlier = update::earlier(&self.paths);
                self.failed("the update", e);
                self.tell(self.status.0.clone());
            }
        }
    }

    fn ended(&mut self, code: u32) {
        self.running = false;
        // (This end is spoken of here: its marker would tell the next start of one that wasn't as it should be.)
        let _ = std::fs::remove_file(self.paths.running_marker());
        self.acts.push(Act::Show);
        self.stamps = Vec::new();
        self.read_again();
        self.check();
        self.status = Default::default();
        log(&self.paths, &format!("the game ended, {code:#x}"));
        let Some(said) = exit::said(code) else {
            // (The version before this one is no longer needed.)
            update::played(&self.paths);
            self.earlier = update::earlier(&self.paths);
            return;
        };
        if code == exit::FILES {
            self.look_at_game();
            (self.tab, self.turned) = (GAME, true);
        }
        if exit::told(code) {
            self.fail(said);
        } else {
            self.ask = Some(Ask { text: t(said), buttons: vec!["Open Logs", "Report It", "Close"], tick: None, then: Then::Fault });
        }
    }

    /// Play was pressed.
    pub fn play(&mut self) {
        if !self.can_play() {
            return;
        }
        match self.preparing {
            Some(p) if p >= 1.0 => self.start(false),
            // (Close to its end it isn't worth a question: the game waits for the rest.)
            Some(p) if p >= 0.98 => self.wait_for_it(),
            // (Right after the launcher opened nobody knows yet how much there is to do. With everything there that is over in a moment, and the game starts; else the player is asked.)
            None if self.pressed.get_or_insert_with(Instant::now).elapsed() <= A_MOMENT => {}
            _ => {
                self.pressed = None;
                self.ask = Some(Ask { text: t("Play now? The game may stutter until your graphics card is prepared."), buttons: vec!["Wait", "Play Now", "Cancel"], tick: None, then: Then::PlayNow });
            }
        }
    }
    fn wait_for_it(&mut self) {
        (self.waits, self.pressed) = (true, None);
        self.status = Default::default();
    }
    /// The shaders have got further: whoever waited for them plays.
    fn go_on(&mut self) {
        if self.waits && self.preparing.is_some_and(|p| p >= 1.0) {
            self.start(false);
        }
    }
    /// `at_once`: also where the shaders aren't made yet.
    fn start(&mut self, at_once: bool) {
        (self.waits, self.pressed) = (false, None);
        if !self.can_play() {
            return;
        }
        self.leave_it();
        let safe = self.launch.safe_mode;
        match self.work.play(&self.paths, safe, at_once) {
            Ok(()) => {
                self.running = true;
                self.say("The game is running.");
                self.acts.push(Act::Hide);
                // (For one start only.)
                if safe {
                    self.launch.safe_mode = false;
                    self.save_launch();
                }
            }
            Err(e) => {
                log(&self.paths, &format!("the game can't be started, {e}"));
                self.fail("The game can't be started.");
            }
        }
    }
    fn can_play(&self) -> bool {
        // (Not while files are being replaced or moved.)
        !self.running && self.game.is_some() && dsconfig::paths::game_exe_in(&self.paths.exe_dir).is_file() && self.job.as_ref().is_none_or(|j| j.what == Doing::Dlss)
    }
    /// Something moves by itself: another picture is wanted soon.
    pub fn busy(&self) -> bool {
        self.pressed.is_some() || self.preparing.is_some_and(|p| p < 1.0) && self.since.elapsed() < Duration::from_secs(3)
    }
    fn save_launch(&mut self) {
        if let Err(e) = self.launch.save(&self.paths) {
            log(&self.paths, &format!("launch.txt, {e}"));
            self.fail("The settings can't be written. The disk may be full.");
        }
    }

    /// The player closes the window. Whether it may go now.
    pub fn closing(&mut self) -> bool {
        match self.job.as_ref().map(|j| j.what) {
            None | Some(Doing::Fetch | Doing::Dlss) => true,
            // (Not while files are being replaced.)
            Some(Doing::Install) => false,
            Some(_) => {
                if self.ask.is_none() {
                    self.ask = Some(Ask { text: t("The launcher isn't done yet. Stop and close?"), buttons: vec!["Stop", "Cancel"], tick: None, then: Then::Stop });
                }
                false
            }
        }
    }
    /// This launcher has just come up after an update.
    pub fn updated(&mut self) {
        if let Some(changes) = update::came_up(&self.paths) {
            self.tell(format!("{}\n\n{changes}", put("Version {} is installed.", &[VERSION])).trim().to_string());
        }
    }

    // ---- What the player has done --------------------------------------------------------------------------------------------------------------------------

    /// A folder or an archive with the game, or without.
    fn choose(&mut self, p: &Path) {
        self.leave_it();
        let g = match dsconfig::game::check(p) {
            Ok(g) => g,
            Err(e) => {
                log(&self.paths, &format!("the game chosen: {}{}", e, e.why().map_or(String::new(), |w| format!(" ({w})"))));
                // (The one there was stays where it is all right.)
                if self.game.is_some() {
                    return self.tell(t(&e.to_string()));
                }
                (self.chosen, self.wrong) = (Some(p.to_path_buf()), Some(t(&e.to_string())));
                return;
            }
        };
        if let Err(e) = self.paths.set_game(&g.app) {
            log(&self.paths, &format!("game.txt, {e}"));
            return self.fail("The settings can't be written. The disk may be full.");
        }
        self.look_at_game();
        self.check();
        self.status = Default::default();
    }
    fn compress(&mut self, to: PathBuf) {
        let Some(from) = self.game.clone().filter(|g| !g.source.is_archive()) else { return };
        let to = if to.extension().is_some_and(|e| e.eq_ignore_ascii_case("zar")) { to } else { PathBuf::from(format!("{}.zar", to.display())) };
        if !from.source.folders().iter().all(|f| game::outside(f, &to)) {
            return self.fail("Choose a place outside the game's folder.");
        }
        let need = game::sizes(&from.source.folders()).map_or(0, |s| s.1);
        self.ask = Some(Ask { text: put("Make an archive of the game? It needs about {}, and the folder stays as it is.", &[&sys::gb(need)]), buttons: vec!["Start", "Cancel"], tick: None, then: Then::Compress(from, to) });
    }
    /// The saves in a folder. What they replace is backed up.
    fn import(&mut self, from: &Path) {
        if self.running {
            return self.fail("Close the game first.");
        }
        let r = dsconfig::saves::import(from, &self.save_folder(), &self.title(), &dsconfig::utc_stamp());
        log(&self.paths, &format!("saves: {} imported, {} kept as backups, {} left out", r.imported.len(), r.kept.len(), r.notes.len()));
        self.backups = saves::backups(&self.save_folder());
        match (r.imported.len(), r.notes.is_empty()) {
            (0, _) => self.fail("There is no save in that folder."),
            (_, false) => self.fail("Not all saves could be imported."),
            _ if r.kept.is_empty() => self.say("The saves are imported."),
            _ => self.say("The saves are imported. The ones they replaced are backed up."),
        }
    }
    /// The folder for shaders and logs is another one now.
    fn moved(&mut self, to: &Path) {
        self.paths.cache = to.to_path_buf();
        self.hand_over();
    }
    /// Puts the release that is unpacked in place, unless something needs the files as they are.
    fn install(&mut self) {
        let Some((o, names)) = self.ready.clone() else { return };
        if self.running || sys::game_in(&self.paths.exe_dir) {
            return self.fail("Close the game first.");
        }
        self.begin(Doing::Install);
        self.work.install(&self.paths, names, &o);
    }
    fn update(&mut self) {
        let Some(o) = self.offer.clone() else { return };
        if self.running || sys::game_in(&self.paths.exe_dir) {
            return self.fail("Close the game first.");
        }
        if self.ready.as_ref().is_some_and(|r| r.0 == o) {
            return self.install();
        }
        self.begin(Doing::Fetch);
        self.work.fetch(&self.paths, &o);
    }

    // ---- A new key or button -----------------------------------------------------------------------------------------------------------------------------

    /// The kind of input waited for now: keys and the mouse (false), or a controller's (true).
    pub fn catching(&self) -> Option<bool> {
        self.catching.map(|c| c.0)
    }
    /// The key, mouse button or turn of the wheel the player gave (None: left as it was).
    pub fn caught(&mut self, input: Option<(bindings::Input, u8)>) {
        let Some((pad, action)) = self.catching.take() else { return };
        if input.is_some() && !pad {
            self.layout.set(action, input);
            self.write_keys();
        }
    }
    /// A controller's button, by its place in the game's list.
    pub fn caught_button(&mut self, button: usize) {
        if let Some((true, action)) = self.catching.take() {
            self.layout.set_pad(action, button);
            self.write_keys();
        }
    }
    fn write_keys(&mut self) {
        self.layout_text = self.layout.write(&self.layout_text);
        let _ = std::fs::create_dir_all(&self.paths.user);
        let r = files::replace(&self.paths.controls_file(), self.layout_text.as_bytes());
        self.wrote(r);
    }

    // ---- The settings' lists -----------------------------------------------------------------------------------------------------------------------------

    /// What a setting can be here and now. None: it isn't a list.
    fn list(&self, id: &str, kind: Kind) -> Option<List> {
        let now = self.settings.number(id);
        let plain = |names: Vec<String>, now: usize| Some(List { values: (0..names.len()).map(|i| i as f32).collect(), names, now });
        let of = |l: Vec<(u32, String)>| Some(List { names: l.iter().map(|o| t(&o.1)).collect(), now: l.iter().position(|o| o.0 == now as u32).unwrap_or(0), values: l.iter().map(|o| o.0 as f32).collect() });
        match kind {
            Kind::Toggle(_) | Kind::Number(..) => None,
            Kind::Choice(..) if id == "LowLatency" => {
                let maker = sys::gpu().map_or(0, |g| g.vendor);
                let l = table::low_latency(maker == sys::VENDOR_NVIDIA, maker == sys::VENDOR_AMD);
                of(table::offered(l, now as u32))
            }
            Kind::Choice(l, _) => {
                let mut l = table::offered(l, now as u32);
                if id == LIMIT {
                    // (With the screen's rate.)
                    let hz = self.monitors.get(self.screen()).and_then(|m| display::current_mode(&m.device)).map_or(0, |m| m.hz);
                    l.iter_mut().filter(|o| display::LIMITS.get(o.0 as usize) == Some(&0)).for_each(|o| o.1 = table::display_rate(hz));
                }
                of(l)
            }
            Kind::Share(l, _) => {
                let l = table::shares(l, now);
                Some(List { names: l.iter().map(|o| o.1.clone()).collect(), now: l.iter().position(|o| (o.0 - now).abs() < 0.005)?, values: l.iter().map(|o| o.0).collect() })
            }
            Kind::AntiAliasing => of(table::AA.iter().filter(|a| self.offers(a.0) || a.0 == now as u32).map(|a| (a.0, a.1.to_string())).collect()),
            Kind::Preset => {
                // (Custom is what it is when it is none of them, not something to choose.)
                let l: Vec<usize> = (0..table::PRESET_NAMES.len()).filter(|i| *i > 0 || now == 0.0).collect();
                Some(List { names: l.iter().map(|i| t(table::PRESET_NAMES[*i])).collect(), now: l.iter().position(|i| *i == now as usize).unwrap_or(0), values: l.iter().map(|i| *i as f32).collect() })
            }
            Kind::Monitor => {
                let mut names: Vec<String> = Vec::new();
                for m in &self.monitors {
                    let n = names.iter().filter(|n| **n == m.name || n.starts_with(&format!("{} (", m.name))).count();
                    names.push(if n == 0 { m.name.clone() } else { format!("{} ({})", m.name, n + 1) });
                }
                plain(names, self.screen())
            }
            Kind::Resolution => {
                let at = self.choice.res.and_then(|r| self.resolutions.iter().position(|x| *x == r)).map_or(0, |i| i + 1);
                let own = self.monitors.get(self.screen()).and_then(|m| display::current_mode(&m.device));
                let own = own.map_or_else(|| t("Automatic"), |m| put("Automatic ({})", &[&format!("{} x {}", m.w, m.h)]));
                plain(std::iter::once(own).chain(self.resolutions.iter().map(|(w, h)| format!("{w} x {h}"))).collect(), at)
            }
            Kind::RefreshRate => {
                let at = self.rates.iter().position(|x| *x == self.choice.hz).map_or(0, |i| i + 1);
                plain(std::iter::once(t("Automatic")).chain(self.rates.iter().map(|hz| format!("{hz} Hz"))).collect(), at)
            }
            Kind::AudioDevice => plain(std::iter::once(t("Automatic")).chain(self.sound.iter().map(|d| d.1.clone())).collect(), self.sound.iter().position(|d| d.0 == self.device).map_or(0, |i| i + 1)),
        }
    }
    /// The upscalers that can be had here: their makers' files are there, and for DLSS a card of NVIDIA's. (The game itself looks closer.)
    fn offers(&self, code: u32) -> bool {
        let there = |n: &[&str]| n.iter().all(|n| self.paths.upscalers().join(n).is_file());
        match code {
            2 => sys::gpu().is_ok_and(|g| g.vendor == sys::VENDOR_NVIDIA) && there(&[dlss::FILE]),
            3 => there(&["amd_fidelityfx_loader_vk.dll", "amd_fidelityfx_upscaler_vk.dll"]),
            4 => there(&["libxess.dll"]),
            _ => true,
        }
    }
    /// Whether a setting is of any use on this PC.
    fn shows(&self, id: &str) -> bool {
        match id {
            "DlssModel" => self.offers(2),
            "FrameGeneration" => ["nvngx_dlssg.dll", "amd_fidelityfx_framegeneration_vk.dll"].iter().any(|n| self.paths.upscalers().join(n).is_file()),
            _ => true,
        }
    }
    /// Sets one to an entry of its list.
    fn pick(&mut self, id: &str, kind: Kind, i: usize, value: f32) {
        match kind {
            Kind::Monitor => {
                // (Another screen: its own resolutions and rates.)
                self.choice = Choice { monitor: self.monitors.get(i).filter(|m| !m.primary).map(|m| m.device.clone()).unwrap_or_default(), ..Choice::default() };
                self.modes();
                self.write_choice();
            }
            Kind::Resolution => {
                self.choice.res = i.checked_sub(1).and_then(|i| self.resolutions.get(i).copied());
                self.write_choice();
            }
            Kind::RefreshRate => {
                self.choice.hz = i.checked_sub(1).and_then(|i| self.rates.get(i).copied()).unwrap_or(0);
                self.write_choice();
            }
            Kind::AudioDevice => {
                self.device = i.checked_sub(1).and_then(|i| self.sound.get(i)).map_or(String::new(), |d| d.0.clone());
                let _ = std::fs::create_dir_all(&self.paths.user);
                let r = files::replace(&self.paths.user.join("audio-device.txt"), format!("{}\n", self.device).as_bytes());
                self.wrote(r);
            }
            _ => {
                self.settings.set(id, value);
                self.write();
            }
        }
    }
    fn write_choice(&mut self) {
        let _ = std::fs::create_dir_all(&self.paths.user);
        let r = display::write_choice(&self.paths.display_file(), &self.choice);
        self.wrote(r);
    }

    // ---- The pages ---------------------------------------------------------------------------------------------------------------------------------------

    /// Draws the window's picture and does what the player did in it. Whether another picture has to follow at once.
    pub fn draw(&mut self, mut ui: Ui) -> bool {
        // (Pressed before it was known what there is to prepare.)
        if self.pressed.is_some() {
            if self.can_play() { self.play() } else { self.pressed = None }
        }
        ui.deaf = self.ask.is_some() || self.catching.is_some();
        let names: Vec<String> = TABS.iter().map(|n| t(n)).collect();
        if let Some(n) = ui.tabs((12.0, 10.0, 756.0, 30.0), &names, self.tab) {
            (self.tab, self.custom_rate, self.turned) = (n, false, true);
            if !self.running && !self.waits {
                self.status = Default::default();
            }
        }
        // (The game has the settings' files while it runs, and writes them.)
        ui.asleep = self.running && self.tab != GAME;
        match self.tab {
            GAME => self.game_page(&mut ui),
            KEYS => self.bindings_page(&mut ui),
            SAVES => self.saves_page(&mut ui),
            tab => self.settings_page(&mut ui, tab),
        }
        ui.asleep = false;
        self.bottom(&mut ui);
        if self.ask.is_some() {
            ui.deaf = false;
            self.question(&mut ui);
        }
        ui.end()
    }

    /// How far what is being done is, in words.
    fn far(&self) -> Option<String> {
        let j = self.job.as_ref()?;
        let k = ((j.far * 100.0) as u32).to_string();
        Some(match j.what {
            _ if j.stopping() => t("Stopping..."),
            Doing::Compress => put("Making the archive, {} %", &[&k]),
            Doing::Move => put("Moving shaders and logs, {} %", &[&k]),
            Doing::Carry => put("Taking over the shaders, {} %", &[&k]),
            Doing::Dlss => put("Downloading DLSS, {} %", &[&k]),
            Doing::Fetch => put("Downloading version {}, {} %", &[self.offer.as_ref().map_or("", |o| &o.version), &k]),
            Doing::Install => t("Installing..."),
        })
    }

    /// What there is to say, or what the control under the pointer is for; and the buttons every page has.
    fn bottom(&mut self, ui: &mut Ui) {
        let (said, colour) = if let Some((pad, action)) = self.catching {
            let name = t((if pad { PAD_ACTIONS } else { ACTIONS }).iter().find(|a| a.0 == action).map_or("", |a| a.1));
            let now = if pad { self.button(action) } else { bindings::label(self.layout.of(action), dsconfig::words::spoken()) };
            (put(if pad { "Press the new button for {}. Escape keeps {}." } else { "Press the new key for {}. Escape keeps {}." }, &[&name, &now]), TEXT)
        } else if let Some(h) = &ui.hint {
            (h.clone(), DIM)
        } else if let Some(far) = self.far() {
            (far, TEXT)
        } else if let Some(p) = self.prepared().filter(|_| self.waits || !self.status.1) {
            let k = ((p * 100.0) as u32).to_string();
            (put(if self.waits { "The game starts when your graphics card is prepared, {} %" } else { "Preparing for your graphics card, {} %" }, &[&k]), TEXT)
        } else if self.pressed.is_some() {
            (t("Checking..."), TEXT)
        } else if !self.status.0.is_empty() {
            (self.status.0.clone(), if self.status.1 { BAD } else { TEXT })
        } else if self.game.is_none() && self.tab != GAME {
            // (The first steps of a first start.)
            (t("Choose the game on the Game page first."), TEXT)
        } else if let Some(o) = &self.offer {
            (put("Version {} is out.", &[&o.version]), TEXT)
        } else {
            (String::new(), TEXT)
        };
        ui.label((LEFT, 518.0, WIDE, 20.0), &said, colour);
        let free = !self.running && self.job.is_none();
        let mut l: Vec<(&str, String, f32, bool)> = vec![("play", t("Play"), 120.0, self.can_play()), ("reset", t("Reset Settings") + "...", 130.0, !self.running), ("logs", t("Open Logs"), 110.0, true)];
        if self.package() {
            l.push(("remove", t("Uninstall") + "...", 110.0, free));
        }
        if self.offer.is_some() {
            l.push(("update", t("Update"), 88.0, free));
        } else if self.earlier.is_some() {
            l.push(("back", t("Undo Update"), 100.0, free));
        }
        // (At the row's right end.)
        l.extend(LINKS.iter().map(|(n, _)| (*n, t(n), 150.0, true)));
        // (Wider where a language's words are longer, narrower where they then don't fit in the row.)
        let mut wide: Vec<f32> = l.iter().map(|(_, n, w, _)| w.max(ui.width(n) + 24.0)).collect();
        let (room, all) = (WIDE - 8.0 * (l.len() - 1) as f32, wide.iter().sum::<f32>());
        if all > room {
            let words: Vec<f32> = l.iter().map(|(_, n, ..)| ui.width(n) + 12.0).collect();
            let least = words.iter().sum::<f32>();
            let part = ((room - least) / (all - least)).max(0.0);
            wide = words.iter().zip(&wide).map(|(least, w)| least + (w - least) * part).collect();
        }
        let mut x = LEFT;
        let links = l.len() - LINKS.len();
        for (i, ((k, n, _, works), w)) in l.iter().zip(&wide).enumerate() {
            if i == links {
                x = x.max(LEFT + WIDE - wide[links..].iter().sum::<f32>() - 8.0 * (LINKS.len() - 1) as f32);
            }
            if ui.button(id(k), (x, 548.0, *w, 36.0), n, i == 0, *works) {
                self.pressed(k);
            }
            x += w + 8.0;
        }
    }

    fn pressed(&mut self, k: &str) {
        match k {
            "play" => self.play(),
            "reset" => self.ask = Some(Ask { text: t("Put all settings back to default?"), buttons: vec!["Reset", "Cancel"], tick: None, then: Then::Reset }),
            "logs" => self.logs(),
            "dlss" => self.ask = Some(Ask { text: t("Download DLSS from NVIDIA? By doing so you accept NVIDIA's license."), buttons: vec!["Download", "License", "Cancel"], tick: None, then: Then::Dlss }),
            "remove" => {
                let saved = uninstall::saves_found(&uninstall::save_places(&self.paths, &uninstall::other_save_folders(&self.paths)));
                self.ask = Some(Ask { text: t("Remove the port from this PC? The game's files stay."), buttons: vec!["Uninstall", "Cancel"], tick: saved.then_some(("Delete saves too", false)), then: Then::Remove });
            }
            "update" => self.update(),
            "back" => {
                if sys::game_in(&self.paths.exe_dir) {
                    return self.fail("Close the game first.");
                }
                self.leave_it();
                shaders::wait_check();
                match update::go_back(&self.paths) {
                    Ok(()) => self.acts.push(Act::StartAgain),
                    Err(e) => self.failed("back to the version before", e),
                }
                self.earlier = update::earlier(&self.paths);
            }
            _ => {
                if let Some((_, to)) = LINKS.iter().find(|(n, _)| *n == k) {
                    self.acts.push(Act::Open(to.to_string()));
                }
            }
        }
    }
    /// The newest session's folder, else the one for all of them.
    fn logs(&mut self) {
        let dated = |p: &PathBuf| p.is_dir() && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(|c: char| c.is_ascii_digit()));
        let mut l: Vec<PathBuf> = std::fs::read_dir(self.paths.logs()).into_iter().flatten().flatten().map(|e| e.path()).filter(dated).collect();
        l.sort();
        match l.pop().or_else(|| Some(self.paths.logs()).filter(|p| p.is_dir())) {
            Some(p) => self.open(&p),
            None => self.say("There are no logs yet."),
        }
    }
    fn open(&mut self, p: &Path) {
        self.acts.push(Act::Open(p.to_string_lossy().into_owned()));
    }

    fn question(&mut self, ui: &mut Ui) {
        let (w, h) = ui.size();
        let a = self.ask.as_ref().unwrap();
        let names: Vec<String> = a.buttons.iter().map(|b| t(b)).collect();
        let row: f32 = names.iter().map(|n| (ui.width(n) + 28.0).max(88.0) + 6.0).sum::<f32>() + 24.0;
        let wide = (a.text.lines().map(|l| ui.width(l)).fold(0.0, f32::max) + 60.0).clamp(300.0, 480.0).max(row);
        // (Measured first, by writing it outside of the picture. A long list of changes ends where there is no more room.)
        let mut text = a.text.clone();
        let mut high;
        loop {
            high = ui.paragraph(0.0, -4000.0, wide - 40.0, &text, TEXT) + 4000.0 + if a.tick.is_some() { 30.0 } else { 0.0 } + 44.0 + 46.0;
            let Some(i) = text.trim_end_matches("\n...").rfind('\n').filter(|_| high > h - 16.0) else { break };
            text.truncate(i);
            text += "\n...";
        }
        let (x, y) = (((w - wide) / 2.0).round(), ((h - high) / 2.0).max(8.0).round());
        ui.sheet((x, y, wide, high), 46.0);
        let at = ui.paragraph(x + 20.0, y + 22.0, wide - 40.0, &text, TEXT) + 8.0;
        // (Enter does what was asked for, but for what can't be undone.)
        let first = if a.then == Then::Remove { a.buttons.len() - 1 } else { 0 };
        let mut ids: Vec<_> = (0..a.buttons.len()).map(|i| id(&format!("ask {i}"))).collect();
        ids.swap(0, first);
        ids.push(id("ask tick"));
        ui.keys_on(&ids);
        let turned = a.tick.and_then(|(n, on)| ui.check(id("ask tick"), (x + 20.0, at, wide - 40.0, 20.0), &t(n), on, ""));
        // (At the box's right end, and from the left for whoever goes through them by keys.)
        let each: Vec<f32> = names.iter().map(|n| (ui.width(n) + 28.0).max(88.0)).collect();
        let mut left = x + wide - 14.0 - each.iter().sum::<f32>() - 6.0 * (each.len() - 1) as f32;
        let mut chosen = None;
        for (i, (n, bw)) in names.iter().zip(&each).enumerate() {
            if ui.button(id(&format!("ask {i}")), (left, y + high - 36.0, *bw, 26.0), n, false, true) {
                chosen = Some(i);
            }
            left += bw + 6.0;
        }
        if ui.input.key == Some(crate::ui::Key::Back) {
            chosen = Some(names.len() - 1);
        }
        if let (Some(on), Some(a)) = (turned, self.ask.as_mut()) {
            a.tick.as_mut().unwrap().1 = on;
        }
        if let Some(i) = chosen {
            let a = self.ask.take().unwrap();
            self.answered(a, i);
        }
    }
    fn answered(&mut self, a: Ask, i: usize) {
        match (a.then, i) {
            (Then::Close, _) => self.acts.push(Act::Close),
            (Then::PlayNow, 0) => {
                self.wait_for_it();
                self.go_on();
            }
            (Then::PlayNow, 1) => self.start(true),
            (Then::Again, 0) => self.acts.push(Act::StartAgain),
            (Then::Fault, 0) => self.logs(),
            (Then::Fault, 1) => self.acts.push(Act::Open(REPORTS.to_string())),
            (Then::Page, 0) => self.acts.push(Act::Open(update::PAGE.to_string())),
            (Then::Dlss, 0) => {
                self.begin(Doing::Dlss);
                self.work.dlss(self.paths.upscalers());
            }
            (Then::Dlss, 1) => {
                self.acts.extend(dlss::licenses(&self.paths.upscalers()).iter().map(|l| Act::Open(l.to_string())));
                self.pressed("dlss");
            }
            (Then::Compress(from, to), 0) => {
                let stop = self.begin(Doing::Compress);
                self.work.compress(&from, &to, stop);
            }
            (Then::PlayFrom(p), 0) => self.choose(&p),
            (Then::Restore(b), 0) => {
                match saves::restore(&b) {
                    Ok(()) => {
                        log(&self.paths, &format!("saves: the backup {} of {} put back", b.stamp, b.save));
                        self.say("The backup is back. What it replaced was backed up.");
                    }
                    Err(e) => {
                        log(&self.paths, &format!("saves: the backup {} can't be put back, {e}", b.stamp));
                        self.fail("The backup can't be put back. Nothing was changed.");
                    }
                }
                self.backups = saves::backups(&self.save_folder());
            }
            (Then::Stop, 0) => {
                if let Some(j) = &self.job {
                    j.stop.store(true, Relaxed);
                }
                self.closes = true;
                if self.job.is_none() {
                    self.acts.push(Act::Close);
                }
            }
            (Then::Lost, 1) => self.acts.push(Act::Pick(For::Cache, None)),
            (Then::Lost, 2) => {
                let _ = dsconfig::paths::clear_cache_pointer(&self.paths.user);
                self.moved(&Paths::default_cache());
            }
            (Then::Lost, _) => match self.paths.cache_fault() {
                // (Its drive isn't there yet.)
                Some((said, _)) => self.ask = Some(Ask { text: t(&said), buttons: vec!["Try Again", "Choose...", "Default"], tick: None, then: Then::Lost }),
                None => {
                    self.paths = Paths::current();
                    self.hand_over();
                    self.check();
                }
            },
            (Then::Reset, 0) => self.reset(),
            (Then::Remove, 0) => {
                self.leave_it();
                shaders::wait_check();
                let left = uninstall::perform(&self.paths, &uninstall::other_save_folders(&self.paths), a.tick.is_some_and(|t| t.1));
                let text = if left.is_empty() { t("The port is removed.") } else { put("The port is removed. Delete what is left by hand. {}", &[&left.join(", ")]) };
                self.ask = Some(Ask { text, buttons: vec!["OK"], tick: None, then: Then::Close });
            }
            _ => {}
        }
    }
    /// No settings yet: those that suit this PC (`dsconfig::auto`).
    fn first(&self) {
        if !self.unread && !self.paths.settings_file().exists() {
            self.work.choose(&self.paths, false);
        }
    }

    /// The settings, display choices, keys and the audio device as at first. The files there were are kept as `.bak`; where the saves are stays as it is.
    fn reset(&mut self) {
        let folder = self.settings.number("SaveFolder");
        for f in setting_files(&self.paths).iter().filter(|f| f.exists()) {
            let mut b = f.clone().into_os_string();
            b.push(".bak");
            if let Err(e) = std::fs::rename(f, PathBuf::from(b)) {
                log(&self.paths, &format!("reset: {}, {e}", f.display()));
                self.stamps = Vec::new();
                self.read_again();
                return self.fail("The settings can't be written. The disk may be full.");
            }
        }
        self.stamps = Vec::new();
        self.read_again();
        if folder != 0.0 {
            self.settings.set("SaveFolder", folder);
            self.write();
        }
        self.work.choose(&self.paths, folder != 0.0);
        self.say("All settings are back to default.");
    }

    // ---- What the pages are made of -------------------------------------------------------------------------------------------------------------------------

    /// A setting: a tick, or its name and what it is set to. How much further down the next one is.
    fn row(&mut self, ui: &mut Ui, y: f32, key: &'static str) -> f32 {
        let Some(d) = table::def(key).filter(|_| !table::ELSEWHERE.contains(&key)) else { return 0.0 };
        let (help, name) = (d.help(t), t(d.label));
        let Some(l) = self.list(key, d.kind) else {
            if let Some(on) = ui.check(id(key), (LEFT, y + 1.0, 540.0, 22.0), &name, self.settings.get(key) == 1, &help) {
                self.settings.set(key, on as u32 as f32);
                self.write();
            }
            return 36.0;
        };
        ui.label((LEFT, y, LIST.0 - LEFT - 8.0, 23.0), &name, TEXT);
        if let Some(i) = ui.combo(id(key), (LIST.0, y, LIST.1, 26.0), &l.names, l.now, &help) {
            self.pick(key, d.kind, i, l.values[i]);
            if key == LIMIT {
                self.custom_rate = display::LIMITS[i] == display::CUSTOM;
            }
        }
        // (A rate of the player's own.)
        if key == LIMIT && display::LIMITS[self.settings.get(key) as usize] == display::CUSTOM {
            let (from, to, _) = display::NUMBERS;
            let help = put("Enter a number from {} to {}.", &[&from.to_string(), &to.to_string()]);
            let now = self.settings.get("FrameLimitNumber").to_string();
            if std::mem::take(&mut self.custom_rate) {
                ui.write_in(id("own rate"), &now);
            }
            if let Some(n) = ui.edit(id("own rate"), (LIST.0 + LIST.1 + 8.0, y, 60.0, 24.0), &now, 3, &help) {
                match n.trim().parse::<u32>().ok().filter(|n| (from..=to).contains(n)) {
                    Some(n) => {
                        self.settings.set("FrameLimitNumber", n as f32);
                        self.write();
                    }
                    None => self.status = (help, true),
                }
            }
        }
        40.0
    }
    /// A folder: its name, its place, and what can be done with it. Which button was pressed.
    fn folder(&mut self, ui: &mut Ui, y: f32, label: &str, shown: &str, buttons: &[(&'static str, bool)]) -> Option<&'static str> {
        let name = t(label);
        let from = LEFT + (ui.width(&name) + 12.0).max(100.0);
        ui.label((LEFT, y, from - LEFT, 24.0), &name, TEXT);
        let mut right = LEFT + WIDE;
        let mut pressed = None;
        for (b, works) in buttons.iter().rev() {
            let n = t(b);
            let w = (ui.width(&n) + 20.0).max(if b.starts_with('.') { 56.0 } else { 96.0 });
            if ui.button(id(&format!("{label} {b}")), (right - w, y - 1.0, w, 26.0), &n, false, *works) {
                pressed = Some(*b);
            }
            right -= w + 8.0;
        }
        ui.shown((from, y, right - from, 24.0), shown);
        pressed
    }
    /// Work that can be done here: its name, how it stands (or a bar while it is done), and the button for it. Whether it was asked for.
    #[allow(clippy::too_many_arguments)]
    fn work_row(&mut self, ui: &mut Ui, y: f32, what: Doing, label: &str, stands: &str, button: &'static str, works: bool) -> bool {
        let name = t(label);
        let from = LEFT + (ui.width(&name) + 12.0).max(100.0);
        ui.label((LEFT, y, from - LEFT, 24.0), &name, TEXT);
        let job = self.doing(what).map(|j| (j.far, j.stopping()));
        let n = t(if job.is_some() { "Stop" } else { button });
        let w = (ui.width(&n) + 20.0).max(96.0);
        let at = LEFT + WIDE - w;
        let pressed = ui.button(id(&format!("work {label}")), (at, y - 1.0, w, 26.0), &n, false, job.map_or(works, |j| !j.1));
        match job {
            Some((far, _)) => ui.bar((from, y + 5.0, at - from - 12.0, 14.0), far),
            None => ui.label((from, y, at - from - 8.0, 24.0), stands, TEXT),
        }
        match self.doing(what) {
            Some(j) if pressed => {
                j.stop.store(true, Relaxed);
                false
            }
            _ => pressed,
        }
    }
    fn switch(&mut self, ui: &mut Ui, y: f32, label: &str, on: bool, help: &str) -> Option<bool> {
        ui.check(id(label), (LEFT, y, WIDE, 22.0), &t(label), on, &t(help))
    }
    /// Buttons in a row under a table: name, and whether it does anything now. Which was pressed.
    fn buttons(&mut self, ui: &mut Ui, x: f32, y: f32, l: &[(&'static str, String, bool)]) -> Option<&'static str> {
        let (mut x, mut pressed) = (x, None);
        for (k, n, works) in l {
            let w = (ui.width(n) + 28.0).max(100.0);
            if ui.button(id(k), (x, y, w, 28.0), n, false, *works) {
                pressed = Some(*k);
            }
            x += w + 8.0;
        }
        pressed
    }

    fn settings_page(&mut self, ui: &mut Ui, tab: usize) {
        let mut y = FIRST;
        let rows: Vec<&'static str> = PAGE_OF[tab].map_or(&[][..], |p| PAGES[p].ids).iter().copied().filter(|k| self.shows(k)).collect();
        for k in rows {
            // (A card that can do DLSS, without NVIDIA's files for it.)
            if tab == IMAGE && k == "AntiAliasing" && sys::gpu().is_ok_and(|g| g.vendor == sys::VENDOR_NVIDIA) && dlss::wanted(&self.paths.upscalers()) {
                let free = self.job.is_none() && !self.running;
                if self.buttons(ui, LIST.0 + LIST.1 + 12.0, y - 3.0, &[("dlss", t("Download DLSS") + "...", free)]).is_some() {
                    self.pressed("dlss");
                }
            }
            y += self.row(ui, y, k);
        }
        if tab == GENERAL {
            // (A portable copy keeps them beside it.)
            let moves = self.paths.layout == Where::Installed;
            let free = !self.running && self.job.is_none();
            let cache = self.paths.cache.clone();
            let all = [("Move...", free), ("Open", true)];
            match self.folder(ui, y + 12.0, "Shaders and Logs", &cache.display().to_string(), if moves { &all } else { &all[1..] }) {
                Some("Open") => {
                    let _ = std::fs::create_dir_all(&cache);
                    self.open(&cache);
                }
                Some(_) => self.acts.push(Act::Pick(For::Cache, None)),
                None => {}
            }
        }
    }

    fn game_page(&mut self, ui: &mut Ui) {
        let shown = self.chosen.as_ref().map_or(String::new(), |g| g.display().to_string());
        let free = !self.running && self.job.is_none();
        let buttons: &[(&str, bool)] = if self.game.is_some() { &[("Choose...", free), (".zar...", free), ("Open", true)] } else { &[("Choose...", free), (".zar...", free)] };
        match self.folder(ui, 64.0, "Game Folder", &shown, buttons) {
            Some("Open") => {
                let at = self.game.as_ref().map(|g| if g.source.is_archive() { g.app.parent().unwrap_or(&g.app).to_path_buf() } else { g.app.clone() });
                if let Some(p) = at {
                    self.open(&p);
                }
            }
            Some("Choose...") => self.acts.push(Act::Pick(For::Game, self.chosen.clone().filter(|p| p.is_dir()))),
            Some(_) => self.acts.push(Act::Pick(For::Archive, self.chosen.as_ref().and_then(|p| p.parent()).map(Path::to_path_buf))),
            None => {}
        }
        let mut y = 100.0;
        if let Some(w) = self.wrong.clone() {
            y = ui.paragraph(LEFT, y, WIDE, &w, BAD);
        } else if self.game.is_none() {
            y = ui.paragraph(LEFT, y, WIDE, &put("Choose the folder or .zar file with your own copy of the game, version {}, decrypted.", &[dsconfig::game::VERSION]), TEXT);
        } else {
            let id = self.title();
            let text = if !dsconfig::game::release_tested(&id) {
                put("The port wasn't tested with this release, {}.", &[&id])
            } else if self.other {
                t("The game's program isn't the tested one. It may not work.")
            } else {
                t("The game's files are fine.")
            };
            y = ui.paragraph(LEFT, y, WIDE, &text, TEXT);
        }
        // (A virus scanner may have taken it.)
        let program = dsconfig::paths::game_exe_in(&self.paths.exe_dir);
        if !program.is_file() {
            y = ui.paragraph(LEFT, y + 2.0, WIDE, &put("{} is missing. Unzip the whole download again.", &[&program.file_name().unwrap_or_default().to_string_lossy()]), BAD);
        }
        y += 14.0;
        if self.game.is_some() {
            if let Some(Ok(a)) = self.answer.as_ref().filter(|a| a.as_ref().is_ok_and(|a| a.version != VERSION)) {
                y = ui.paragraph(LEFT, y - 12.0, WIDE, &put("The game's program is version {}, the launcher {}. Unzip the new version again.", &[&a.version, VERSION]), BAD) + 14.0;
            }
            if let Some(from) = self.game.as_ref().filter(|g| !g.source.is_archive()).map(|g| g.app.clone()) {
                if self.work_row(ui, y, Doing::Compress, "Archive", &t("A .zar file of the game takes a third less room."), "Compress...", free) {
                    self.acts.push(Act::Pick(For::Compress, Some(game::archive_of(&from))));
                }
                y += 34.0;
            }
        }
        y += 8.0;
        if let Some(on) = self.switch(ui, y, "Safe Mode", self.launch.safe_mode, "Starts once in a window with default settings.") {
            self.launch.safe_mode = on;
            self.save_launch();
        }
        y += 28.0;
        if self.package() {
            if let Some(on) = self.switch(ui, y, "Check for Updates", self.launch.check_updates, "Looks for a new version at every start.") {
                self.launch.check_updates = on;
                self.save_launch();
            }
            y += 28.0;
        }
        if self.package() && shortcuts::offered() {
            for (p, label) in [(Place::Desktop, "Desktop Shortcut"), (Place::Menu, if cfg!(windows) { "Start Menu Shortcut" } else { "Menu Entry" })] {
                if let Some(on) = self.switch(ui, y, label, shortcuts::has(p), "") {
                    let (own, list) = (self.own.clone(), uninstall::shortcuts(&self.paths));
                    let _ = std::fs::create_dir_all(&self.paths.user);
                    // (The system's own objects make them: on a thread of their own.)
                    if let Ok(Err(e)) = std::thread::spawn(move || shortcuts::set(p, on, &own, &list)).join() {
                        log(&self.paths, &format!("a shortcut can't be made, {e}"));
                        self.fail("The shortcut can't be made.");
                    }
                }
                y += 28.0;
            }
        }
        y += 14.0;
        let lines = game::this_pc();
        let from = LEFT + lines.iter().map(|(n, _)| ui.width(&t(n))).fold(88.0, f32::max) + 12.0;
        for (n, v) in lines {
            ui.label((LEFT, y, from - LEFT, 18.0), &t(n), DIM);
            ui.label((from, y, LEFT + WIDE - from, 18.0), &v, TEXT);
            y += 18.0;
        }
        y += 6.0;
        for d in game::doubts() {
            if y < 500.0 {
                y = ui.paragraph(LEFT, y, WIDE, &t(d), TEXT) + 2.0;
            }
        }
    }

    fn saves_page(&mut self, ui: &mut Ui) {
        let free = !self.running;
        // Where they are: one of the folders the game's own setting has, and its place.
        let d = table::def("SaveFolder").unwrap();
        let folder = self.save_folder();
        let (name, help) = (t(d.label), t("Where saves are kept."));
        let from = LEFT + (ui.width(&name) + 12.0).max(100.0);
        ui.label((LEFT, 64.0, from - LEFT, 24.0), &name, TEXT);
        if let Some(l) = self.list("SaveFolder", d.kind)
            && let Some(i) = ui.combo(id("SaveFolder"), (from, 64.0, 150.0, 26.0), &l.names, l.now, &help)
        {
            match saves::move_to(&self.paths, &folder, i as u32) {
                Ok(said) => {
                    self.settings.set("SaveFolder", i as f32);
                    self.write();
                    self.say(said);
                }
                Err(e) => {
                    log(&self.paths, &format!("saves: another folder, {e}"));
                    self.fail("The saves can't be copied there.");
                }
            }
            self.backups = saves::backups(&self.save_folder());
        }
        let open = t("Open");
        let w = (ui.width(&open) + 20.0).max(96.0);
        ui.shown((from + 158.0, 64.0, LEFT + WIDE - w - 8.0 - from - 158.0, 24.0), &folder.display().to_string());
        if ui.button(id("saves folder"), (LEFT + WIDE - w, 63.0, w, 26.0), &open, false, true) {
            let _ = std::fs::create_dir_all(&folder);
            self.open(&folder);
        }
        let rows: Vec<Vec<String>> = self.backups.iter().map(|b| vec![t(&b.save), sys::local(&b.stamp), t(b.why.said())]).collect();
        let heads = [(t("Backup"), 260.0), (t("Made"), 180.0), (t("Why"), 280.0)];
        let table = ui.table(id("backups"), (LEFT, 102.0, WIDE, 358.0), &heads, &rows, None);
        let works = free && !self.backups.is_empty();
        let mut back = table.opened.filter(|_| works).map(|(i, _)| i);
        let l = [("restore", t("Restore") + "...", works), ("back up", t("Back Up Now"), free), ("import", t("Import Saves") + "...", free), ("backups folder", t("Open Backups"), true), ("import folder", t("PS5 Saves"), true)];
        match self.buttons(ui, LEFT, 470.0, &l) {
            Some("restore") => back = Some(table.chosen),
            Some("back up") => {
                match saves::back_up(&folder) {
                    Ok(0) => self.say("There are no saves yet."),
                    Ok(_) => self.say("All saves are backed up."),
                    Err(e) => {
                        log(&self.paths, &format!("saves: no backup, {e}"));
                        self.fail("The saves can't be backed up. The disk may be full.");
                    }
                }
                self.backups = saves::backups(&folder);
            }
            Some("import") => self.acts.push(Act::Pick(For::Import, None)),
            // (What the game's own import takes at its next start: `pcsettings::saves::import_dir`.)
            Some("import folder") => {
                let p = self.paths.root.as_ref().unwrap_or(&self.paths.user).join("PS5 Saves");
                let _ = std::fs::create_dir_all(&p);
                self.open(&p);
            }
            Some(_) => {
                let p = saves::backups_root(&folder);
                let _ = std::fs::create_dir_all(&p);
                self.open(&p);
            }
            None => {}
        }
        if let Some(b) = back.and_then(|i| self.backups.get(i)).cloned() {
            self.ask = Some(Ask { text: put("Restore {} from {}? What it replaces is backed up first.", &[&t(&b.save), &sys::local(&b.stamp)]), buttons: vec!["Restore", "Cancel"], tick: None, then: Then::Restore(b) });
        }
    }

    /// The controller's button an action is on, by the names of the controller the prompts are for.
    fn button(&self, action: &str) -> String {
        let names = if self.settings.get("ButtonPrompts") == 1 { bindings::PS_LABELS } else { bindings::XBOX_LABELS };
        self.layout.pad_of(action).map_or("-".into(), |b| t(names[b]))
    }
    /// Every action with its key and its controller's button.
    fn bindings_page(&mut self, ui: &mut Ui) {
        let mut l: Vec<(&'static str, &'static str)> = ACTIONS.to_vec();
        l.extend(PAD_ACTIONS.iter().filter(|p| !ACTIONS.iter().any(|a| a.0 == p.0)));
        let on = |pad: bool, c: &str| (if pad { PAD_ACTIONS } else { ACTIONS }).iter().any(|a| a.0 == c);
        let key = |c: &str| if on(false, c) { bindings::label(self.layout.of(c), dsconfig::words::spoken()) } else { String::new() };
        let rows: Vec<Vec<String>> = l.iter().map(|(c, n)| vec![t(n), key(c), if on(true, c) { self.button(c) } else { String::new() }]).collect();
        let heads = [(t("Action"), 260.0), (t("Keyboard & Mouse"), 250.0), (t("Controller"), 200.0)];
        let table = ui.table(id("keys"), (LEFT, 58.0, WIDE, 402.0), &heads, &rows, None);
        let c = l[table.chosen].0;
        let free = !self.running;
        let mut catch = table.opened.filter(|_| free).map(|(i, column)| (column == 2, l[i].0)).filter(|(pad, c)| on(*pad, c));
        let buttons = [("change key", t("Keyboard & Mouse") + "...", free && on(false, c)), ("change button", t("Controller") + "...", free && on(true, c)), ("no key", t("No Key"), free && self.layout.of(c).is_some()), ("reset keys", t("Reset"), free)];
        match self.buttons(ui, LEFT, 470.0, &buttons) {
            Some("change key") => catch = Some((false, c)),
            Some("change button") => catch = Some((true, c)),
            Some("no key") => {
                self.layout.set(c, None);
                self.write_keys();
            }
            Some(_) => {
                self.layout = Layout::read(bindings::default_text()).expect("the default keys");
                self.write_keys();
                self.say("All keys and buttons are back to default.");
            }
            None => {}
        }
        if catch.is_some() {
            self.catching = catch;
            self.status = Default::default();
        }
    }

    /// For tests: a page by its name.
    pub fn turn_to(&mut self, tab: &str) {
        self.tab = TABS.iter().position(|t| t.starts_with(tab)).unwrap_or(0);
        self.turned = true;
    }
    /// For tests: a setting as it is.
    pub fn value(&self, key: &str) -> String {
        table::def(key).and_then(|d| self.list(key, d.kind)).map_or_else(|| self.settings.number(key).to_string(), |l| l.names.get(l.now).cloned().unwrap_or_default())
    }
    /// For tests: what is said at the bottom, and what is asked.
    pub fn said(&self) -> String {
        format!("{}{}", self.far().unwrap_or_else(|| self.status.0.clone()), self.ask.as_ref().map_or(String::new(), |a| format!(" [{}]", a.text.replace('\n', " / "))))
    }
    pub fn paths(&self) -> &Paths {
        &self.paths
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsconfig::words::say;

    /// In every language there is room for the names on the pages and for what is said in one line: measured as the system writes them here.
    #[test]
    fn every_language_fits() {
        let known: Vec<&str> = include_str!("../../dsconfig/src/words/en.txt").lines().filter(|l| !l.starts_with('#') && !l.is_empty()).collect();
        let mut bad = Vec::new();
        for l in dsconfig::words::languages() {
            let fonts = crate::font::best(l);
            let wide = |t: &str| fonts.width(t, 1.0, false);
            let of = |t: &str| wide(&say(l, t).replacen("{}", "Demon's Souls", 1).replace("{}", "00"));
            let mut fits = |what: &str, w: f32, room: f32| if w > room { bad.push(format!("{l}: {w:.0} of {room:.0}: {what}")) };
            // The names above and below every page.
            fits("the tabs", TABS.iter().map(|t| of(t) + 3.0).sum::<f32>(), 750.0);
            let row = |l: &[(&str, bool)], pad: f32, least: f32| l.iter().map(|(t, dots)| (of(t) + if *dots { wide("...") } else { 0.0 } + pad).max(least) + 8.0).sum::<f32>() - 8.0;
            for last in ["Update", "Undo Update"] {
                fits(&format!("the buttons with {last}"), row(&[("Play", false), ("Reset Settings", true), ("Open Logs", false), ("Uninstall", true), (last, false), ("Join the Discord", false)], 12.0, 0.0), WIDE);
            }
            fits("the saves' buttons", row(&[("Restore", true), ("Back Up Now", false), ("Import Saves", true), ("Open Backups", false), ("PS5 Saves", false)], 28.0, 100.0), WIDE);
            fits("the keys' buttons", row(&[("Keyboard & Mouse", true), ("Controller", true), ("No Key", false), ("Reset", false)], 28.0, 100.0), WIDE);
            // The settings: a name beside its list, a name beside its tick, what the lists have.
            for d in table::DEFS.iter().filter(|d| !table::ELSEWHERE.contains(&d.id)) {
                fits(d.label, of(d.label), if matches!(d.kind, Kind::Toggle(_)) { 520.0 } else { LIST.0 - LEFT - 8.0 });
                fits(d.help, wide(&d.help(|t| say(l, t))), WIDE);
                if let Kind::Choice(v, _) = d.kind {
                    v.iter().for_each(|v| fits(v.1, of(v.1), LIST.1 - 24.0));
                }
            }
            for (_, n) in ACTIONS.iter().chain(PAD_ACTIONS) {
                fits(n, of(n), 260.0 - 13.0);
            }
            bindings::XBOX_LABELS.iter().chain(&bindings::PS_LABELS).for_each(|n| fits(n, of(n), 200.0 - 13.0));
            for (head, room) in [("Backup", 260.0), ("Made", 180.0), ("Why", 280.0), ("Action", 260.0), ("Keyboard & Mouse", 250.0), ("Controller", 200.0)] {
                fits(head, of(head), room - 13.0);
            }
            // Work: how it stands lies between its name and its button.
            let room = LEFT + WIDE - (of("Compress...") + 20.0).max(96.0) - LEFT - (of("Archive") + 12.0).max(100.0) - 8.0;
            fits("the archive's line", of("A .zar file of the game takes a third less room."), room);
            // Every sentence but those that are only said where there is room for several lines.
            let several = [
                "Choose the folder or .zar file with", "The game isn't in this", "The archive can't be read", "This is another game", "The folder {}", "The game's files are incomplete", "The graphics card can't be used", "The game's program is version",
                "Make an archive", "Restore {}", "The archive is ready", "The launcher can't open", "The folder for shaders", "Download DLSS from", "Remove the port", "The port is removed", "{} is missing. Unzip", "Play now? The game may stutter",
            ];
            for t in known.iter().filter(|t| t.ends_with(['.', '?']) && !t.ends_with("...") && !several.iter().any(|s| t.starts_with(s))) {
                fits(t, of(t), WIDE);
            }
        }
        assert!(bad.is_empty(), "{} don't fit:\n{}", bad.len(), bad.join("\n"));
    }
}
