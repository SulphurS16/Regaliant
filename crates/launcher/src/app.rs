//! What the launcher knows and does, and its pages: tabs, the page's controls, a line that says what there is to say, and the buttons every page has. Pages, names, texts and what each of them does are those
//! the launchers of all the owner's ports have (2026-12-28, docs/PROVENANCE.md); what this port does besides, such as archives of the game, stands among them. Everything it changes is
//! in the files the game reads itself, in the game's own form (`dsconfig`); what the game changes while it runs is read again.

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
use dsconfig::savefolder::{self, There};
use dsconfig::settings::Settings;
use dsconfig::table::{self, Kind, PAGES};
use dsconfig::whole::{self, Missing};
use dsconfig::words::{put, t};
use dsconfig::{exit, game::Game};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant, SystemTime};

/// Where the launcher leads, and what the line above says while the pointer is on it.
const LINKS: [(&str, &str, &str); 2] = [
    ("Join the Discord", "https://discord.gg/rSr5JhxxtZ", ""),
    // (The owner's one launcher for all of their ports, 2026-12-30. Its button stays away until that one is out: `Launch::reshelve`.)
    (RESHELVE, "https://github.com/SulphurS16/Reshelve-Launcher", "One launcher for all of SulphurS16's ports."),
];
const RESHELVE: &str = "Reshelve Launcher";
/// How wide their buttons are, one alone and two.
const LINK: [f32; 2] = [150.0, 120.0];
/// Where players tell what went wrong.
const REPORTS: &str = "https://github.com/SulphurS16/Regaliant/issues";

const TABS: [&str; 9] = ["Game", "Display", "Graphics", "Effects", "Audio", "Interface", "Controls", "Key Bindings", "Saves"];
const GAME: usize = 0;

/// The setting beside which a number of the player's own can be written, and what stands for that in its list.
const LIMIT: &str = "FrameLimit";
const OWN_RATE: u32 = 1000;

/// Where a page's controls begin, and how wide they can be.
const LEFT: f32 = 16.0;
const WIDE: f32 = 748.0;
/// The lists beside their names.
const LIST: (f32, f32) = (220.0, 340.0);
const FIRST: f32 = 62.0;
/// Where a page of settings ends at the latest, and how far its rows lie apart where there is room for it.
const LAST: f32 = 478.0;
const STEP: f32 = 40.0;

/// As long as Play waits for the word whether the shaders are prepared: the game's program is asked, which opens a device for it. (It is there in a second or so. A driver that doesn't answer keeps nobody from
/// playing.)
const A_MOMENT: Duration = Duration::from_millis(6000);
/// And as long as Play and Prepare Shaders wait for the look at the game's files. (0.2 s on the owner's disk, and only once for each copy.)
const A_WHILE: Duration = Duration::from_secs(90);
/// So often the preparing is begun again where it ends before it is through. (What was made by then is kept, and a program the driver crashed over is left out the next time.)
const TRIES: u32 = 8;

/// The row of buttons at the bottom: what stands on each and how wide it would like to be becomes how wide it is; how far they are from each other. A language's longer words make theirs wider, and where
/// that is too much for the row all give the same part of what they have around their words. Not even then is there room for all of them: Discord goes by its name alone, and at the last they move together.
fn bottom_row(l: &mut [(String, f32)], discord: usize, width: impl Fn(&str, bool) -> f32) -> f32 {
    let mut ways = [(false, 8.0, 12.0), (true, 8.0, 12.0), (true, 4.0, 8.0)].into_iter().peekable();
    while let Some((short, gap, around)) = ways.next() {
        if short {
            l[discord].0 = "Discord".into();
        }
        let words: Vec<f32> = l.iter().enumerate().map(|(i, b)| width(&b.0, i == 0)).collect();
        let (room, least) = (WIDE - gap * (l.len() - 1) as f32, words.iter().sum::<f32>() + around * l.len() as f32);
        if least > room && ways.peek().is_some() {
            continue;
        }
        l.iter_mut().zip(&words).for_each(|(b, w)| b.1 = b.1.max(w + 24.0));
        let all = l.iter().map(|b| b.1).sum::<f32>();
        if all > room {
            let part = ((room - least) / (all - least)).max(0.0);
            l.iter_mut().zip(&words).for_each(|(b, w)| b.1 = w + around + (b.1 - w - around) * part);
        }
        return gap;
    }
    unreachable!()
}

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
    /// Make this folder of the game's archive.
    Unpack(PathBuf, PathBuf),
    PlayFrom(PathBuf),
    Restore(Backup),
    /// Stop what is being done and close.
    Stop,
    /// The releases' page.
    Page,
    /// The folder for shaders and logs isn't there.
    Lost,
    /// The folder of the saves isn't.
    SavesLost,
    /// This folder has other saves: those, or the player's?
    Saves(PathBuf),
    /// The copy before this one still runs, and has things to take over.
    Again,
    /// Play, though the shaders aren't made yet.
    PlayAnyway,
    /// Play, or prepare the shaders, though files of the game are missing.
    PlayWithout,
    PrepareWithout,
}

/// Whether every file of the game is there (`dsconfig::whole`), and of which copy that is said.
enum Files {
    /// There is no game, or it can't be told.
    Unknown,
    /// They are being looked at: how far that is, and the word to stop.
    Looking(String, f32, Arc<AtomicBool>),
    Whole(String),
    Gone(String, Missing),
}
/// All that are missing stand in this file beside the logs.
const FILES_LIST: &str = "game-files.txt";

/// What is known of the graphics card: whether all is made that the game needs of it.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Card {
    /// Nothing, or the game's program is asked now. (Nothing is made by that.)
    Unknown,
    Bare,
    Prepared,
    /// It can't be prepared any further: what is missing is made while the game runs.
    AsFarAsItGoes,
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
    /// DLSS couldn't start the last time (`dsconfig::trials`).
    no_dlss: bool,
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
    /// Whether all of its files are there, and whether the player goes on without those that aren't.
    files: Files,
    without: bool,
    answer: Option<Result<Answer, String>>,
    /// Whether the shaders are prepared for the graphics card.
    card: Card,
    /// How far they are while that goes on, since when, how far they were then, and the word to stop.
    preparing: Option<f32>,
    since: (Instant, f32),
    halt: Option<Arc<AtomicBool>>,
    /// How often that ended before it was through.
    tries: u32,
    /// When Play was pressed before it was known whether they are, or whether the game's files are; and when Prepare Shaders was.
    pressed: Option<Instant>,
    prepares: Option<Instant>,
    /// The languages of the player's copy (texts, voices), and what the game itself has kept of them.
    languages: (Vec<u32>, Vec<u32>),
    kept: [u32; 3],
    running: bool,
    job: Option<Job>,
    /// The launcher closes once what is being done has stopped.
    closes: bool,
    custom_rate: bool,
    status: (String, bool),
    ask: Option<Ask>,
    backups: Vec<Backup>,
    /// Where the last saves were imported from.
    imported: String,
    offer: Option<Offer>,
    /// A release that is unpacked already, but couldn't be put in place then.
    ready: Option<(Offer, Vec<String>)>,
    earlier: Option<String>,
    /// The action whose new key (or controller button: true) is waited for.
    catching: Option<(bool, &'static str)>,
    pub work: Work,
    pub acts: Vec<Act>,
}

/// What isn't a matter of taste: a reset leaves these as they are.
const STAYS: [&str; 5] = ["SaveFolder", "SaveBackups", "Language", "Subtitles", "Voices"];
/// The settings a reset puts back lie in these files.
fn setting_files(p: &Paths) -> [PathBuf; 4] {
    [p.settings_file(), p.display_file(), p.controls_file(), p.user.join("audio-device.txt")]
}

impl App {
    /// `carried`: what was taken over from the version before.
    pub fn new(paths: Paths, carried: Carried, own: PathBuf, work: Work) -> App {
        let mut a = App {
            launch: Launch::load(&paths), own, settings: Settings::default(), stamps: Vec::new(), unread: false, no_dlss: false, monitors: Vec::new(), choice: Choice::default(), resolutions: Vec::new(), rates: Vec::new(),
            sound: sys::audio_devices(), device: String::new(), layout: Layout::read(bindings::default_text()).expect("the default keys"), layout_text: String::new(), tab: GAME, turned: false, chosen: None, game: None,
            wrong: None, other: false, files: Files::Unknown, without: false, prepares: None, answer: None, card: Card::Unknown, preparing: None, since: (Instant::now(), 0.0), halt: None, tries: 0, pressed: None, languages: Default::default(), kept: [0; 3], running: false, job: None, closes: false, custom_rate: false, status: Default::default(), ask: None, backups: Vec::new(), imported: String::new(), offer: None, ready: None,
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
            if let Some(address) = update::reshelve_address(&a.paths).filter(|_| !a.launch.reshelve) {
                a.work.reshelve(address);
            }
        }
        a.work.keep_dlss(&a.paths);
        // (Chosen, but NVIDIA's file for it isn't here: as in a new version's folder that another program emptied.)
        if a.ask.is_none() && a.settings.get("Upscaling") == dlss::CODE && a.lacks_dlss() {
            a.pressed("dlss");
        }
        a
    }
    /// The game was started past the launcher, and isn't prepared yet: that is as good as Play.
    pub fn to_play(&mut self) {
        self.pressed = Some(Instant::now());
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
        self.status = (put(f.0, &[&f.1]), true);
    }
    /// The settings' files can't be written, and what the system says of it.
    fn cant_save(&mut self, e: &std::io::Error) {
        self.status = (put("The settings can't be saved. {}", &[&e.to_string()]), true);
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
                self.status = (put("Settings and saves were carried over from {}.", &[&e.paths.user.display().to_string()]), false);
                if let Some((from, to)) = carry::shaders(&e, &self.paths) {
                    let said = std::mem::take(&mut self.status);
                    let stop = self.begin(Doing::Carry);
                    self.status = said;
                    self.work.carry(from, to, stop);
                }
            }
            Carried::Failed(why) => {
                log(&self.paths, &format!("taking over: not all of it, {why}"));
                self.status = (put("Some settings or saves weren't carried over. {}", &[&why]), true);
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
                self.say("The game didn't close properly last time. Safe Mode may help.");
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
    /// The backups of the saves, wherever they were before.
    fn all_backups(&self) -> Vec<Backup> {
        let now = self.save_folder();
        let others = savefolder::all(&self.paths).into_iter().filter(|d| !savefolder::same(d, &now));
        saves::backups(&std::iter::once(now.clone()).chain(others).collect::<Vec<_>>())
    }
    /// The folder the saves are in isn't there: its drive is unplugged. The player is asked, and nothing is played without them.
    fn saves_gone(&mut self) -> bool {
        let at = self.save_folder();
        if at.is_dir() || savefolder::same(&at, &self.paths.saves()) || savefolder::used(&self.paths).is_none() {
            return false;
        }
        self.pressed = None;
        let text = put("The folder {} isn't there. Connect its drive, or choose another one in the launcher.", &[&at.display().to_string()]);
        self.ask = Some(Ask { text, buttons: vec!["Try Again", "Choose...", "Default"], tick: None, then: Then::SavesLost });
        true
    }
    /// Whether a place lies in a game's folder: the one chosen here, whether it is known to be right yet or not, or any other there is. (The place itself needn't be there: until it was asked this way, a folder that
    /// was to be made in the game's own passed for one outside, and a test of 2026-12-31 wrote into it.)
    fn in_a_game(&self, to: &Path) -> bool {
        let chosen = self.game.iter().flat_map(|g| g.source.folders()).chain(self.paths.chosen_game()).chain(self.chosen.clone());
        chosen.filter(|d| d.is_dir()).any(|d| savefolder::within(to, &d)) || to.ancestors().any(|d| d.join("eboot.bin").is_file() || d.join("sce_sys").join("param.json").is_file())
    }
    /// The player pointed at a folder for the saves.
    fn saves_picked(&mut self, picked: &Path) {
        if self.running {
            return self.fail("Close the game first.");
        }
        let (now, to) = (self.save_folder(), savefolder::place(picked));
        if savefolder::same(&now, &to) || savefolder::within(&to, &now) {
            return self.say("The saves are there already.");
        }
        // (Not among the game's files, nor where the port's own things come and go with an update, a move or its removal.)
        let port = [&self.paths.exe_dir, &self.paths.cache].into_iter().any(|d| savefolder::within(&to, d));
        if (port || self.in_a_game(&to)) && !savefolder::same(&to, &self.paths.saves()) {
            return self.fail("That folder can't be used. Choose one apart from the game and the port.");
        }
        let _ = self.saves_to(to, None);
    }
    /// The saves go to that folder. `along`: the player's word on whether theirs or those there are used; without one they are asked where it matters. Whether they are there.
    fn saves_to(&mut self, to: PathBuf, along: Option<bool>) -> bool {
        let now = self.save_folder();
        let along = match (along, savefolder::there(&self.paths, &now, &to)) {
            (Some(a), _) => a,
            (None, Ok(There::Nothing | There::Older)) => true,
            (None, Ok(There::Same)) => false,
            // (Without saves of their own there is nothing to choose between.)
            (None, Ok(There::Others)) if !savefolder::has(&now) => false,
            (None, Ok(There::Others)) => {
                let text = format!("{}\n\n{}", t("That folder has other saves already. Which ones do you want to use?"), t("The others aren't deleted."));
                self.ask = Some(Ask { text, buttons: vec!["Those in the Folder", "My Current Saves", "Cancel"], tick: None, then: Then::Saves(to) });
                return false;
            }
            (None, Err(e)) => {
                log(&self.paths, &format!("saves: another folder, {e}"));
                self.fail("The saves can't be copied there.");
                return false;
            }
        };
        let option = saves::option_of(&self.paths, &to);
        // (The folder is the one in use first, then the setting says so: a launcher that ends in between leaves the game to bring the saves back to where the setting says.)
        let went = if option == savefolder::OWN { savefolder::go_own(&self.paths, &now, &to, along) } else { savefolder::go(&self.paths, &now, &to, along) };
        let there = went.is_ok();
        match went {
            Ok(went) => {
                log(&self.paths, &format!("saves: in {} from now on, before in {}, {}", to.display(), now.display(), if went { "the saves went along" } else { "none went along" }));
                self.settings.set("SaveFolder", option as f32);
                self.write();
                self.say(if went { "The saves were copied there." } else { "The saves in that folder are used from now on." });
            }
            Err(e) => {
                log(&self.paths, &format!("saves: they can't go to {}, {e}", to.display()));
                self.fail("The saves can't be copied there.");
            }
        }
        self.backups = self.all_backups();
        there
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
                    self.fail("The settings can't be read.");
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
        self.backups = self.all_backups();
        self.no_dlss = self.paths.trials().lacked("Dlss");
        self.kept = dsconfig::saves::languages(&self.save_folder()).map(|l| l.and_then(|c| table::language_called(&c)).map_or(0, |l| l.number));
        self.speak();
    }
    /// The launcher speaks the player's language: the one chosen here, else the game's own, else the system's.
    fn speak(&mut self) {
        if dsconfig::words::reader(&self.paths) != dsconfig::words::spoken() {
            dsconfig::words::speak(dsconfig::words::reader(&self.paths));
            // (What stood at the bottom was said in the last one, and so was what is wrong with the game.)
            self.status = Default::default();
            self.look_at_game();
        }
    }
    fn write(&mut self) {
        if self.unread {
            return self.fail("The settings can't be read.");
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
                self.cant_save(&e);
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
                self.languages = dsconfig::game::languages(&g.source);
                self.game = Some(g);
            }
            Err(e) => {
                log(&self.paths, &format!("the game: {}{}", e, e.why().map_or(String::new(), |w| format!(" ({w})"))));
                self.wrong = Some(t(&e.to_string()));
            }
        }
        self.look_at_files();
    }
    /// Looks whether every one of the game's files is there, unless that is known of this copy.
    fn look_at_files(&mut self) {
        let mark = self.game.as_ref().map(whole::mark);
        if let Files::Looking(of, ..) | Files::Whole(of) | Files::Gone(of, _) = &self.files
            && mark.as_ref() == Some(of)
        {
            return;
        }
        self.leave_files();
        let (Some(g), Some(mark)) = (self.game.clone(), mark) else { return };
        if std::fs::read_to_string(self.paths.whole_file()).is_ok_and(|t| t == mark) {
            self.files = Files::Whole(mark);
            return;
        }
        let stop = Arc::new(AtomicBool::new(false));
        self.files = Files::Looking(mark.clone(), 0.0, stop.clone());
        self.work.files(&g, mark, stop);
    }
    /// What was known of them doesn't count any more.
    fn leave_files(&mut self) {
        if let Files::Looking(_, _, stop) = std::mem::replace(&mut self.files, Files::Unknown) {
            stop.store(true, Relaxed);
        }
        self.without = false;
    }
    /// The game's files were looked at.
    fn looked(&mut self, of: String, r: Result<Missing, String>, took: f32) {
        if !matches!(&self.files, Files::Looking(now, ..) if *now == of) {
            return;
        }
        let list = self.paths.logs().join(FILES_LIST);
        self.files = match r {
            Ok(m) if m.files.is_empty() => {
                log(&self.paths, &format!("the game's files: all there, looked at in {took:.1} s"));
                let _ = std::fs::remove_file(list);
                let _ = std::fs::create_dir_all(&self.paths.cache).and_then(|()| files::replace(&self.paths.whole_file(), of.as_bytes()));
                Files::Whole(of)
            }
            Ok(m) => {
                log(&self.paths, &format!("the game's files: {} missing, looked at in {took:.1} s{}, the first {}", m.files.len(), if m.too_long { ", the folder's path too long for them" } else { "" }, m.files[0]));
                let _ = std::fs::remove_file(self.paths.whole_file());
                let _ = std::fs::create_dir_all(self.paths.logs()).and_then(|()| files::replace(&list, (m.files.join("\r\n") + "\r\n").as_bytes()));
                Files::Gone(of, m)
            }
            // (Nobody is kept from playing by that.)
            Err(e) => {
                log(&self.paths, &format!("the game's files can't be looked at, {e}"));
                Files::Unknown
            }
        };
    }
    /// What there is to say of missing files: how many, and what to do about it.
    fn missing(&self) -> Option<Vec<String>> {
        let Files::Gone(_, m) = &self.files else { return None };
        let how_many = match &m.files[..] {
            [f] => put("{} is missing.", &[f]),
            l => put("{} files are missing.", &[&l.len().to_string()]),
        };
        // (On the drive the game is on: "C:\Games".)
        let drive = self.game.as_ref().and_then(|g| g.app.to_str()).filter(|p| p.as_bytes().get(1) == Some(&b':')).map_or("C", |p| &p[..1]).to_uppercase();
        let short = format!("{drive}:\\Games");
        Some(vec![how_many, if m.too_long { put("The folder's path is too long. Copy the game again to a short one, such as {}.", &[&short]) } else { t("Copy the game again.") }])
    }
    /// Files are missing, and the player wasn't asked yet whether to go on without them. Asks.
    fn lacks(&mut self, then: Then) -> bool {
        let Some(l) = self.missing().filter(|_| !self.without) else { return false };
        (self.pressed, self.prepares) = (None, None);
        self.ask = Some(Ask { text: l.join("\n\n"), buttons: vec![if then == Then::PlayWithout { "Play Anyway" } else { "Prepare Shaders" }, "Cancel"], tick: None, then });
        true
    }
    fn title(&self) -> String {
        self.game.as_ref().map_or_else(|| dsconfig::game::TITLE_ID.to_string(), |g| g.id.clone())
    }
    /// A build in its project: nothing of it is replaced or removed.
    fn package(&self) -> bool {
        self.paths.layout != Where::Dev
    }

    /// Asks the game's program whether its shaders are made. (Nothing is made by that: only the player has that begun, by a button, never the launcher by itself. The owner, 2026-12-28.)
    fn check(&mut self) {
        (self.answer, self.card) = (None, Card::Unknown);
        if self.game.is_some() && !self.running && self.job.is_none() && self.halt.is_none() && dsconfig::paths::game_exe_in(&self.paths.exe_dir).is_file() {
            self.work.check(&self.paths);
        } else {
            self.answer = Some(Err(String::new()));
        }
    }
    fn can_prepare(&self) -> bool {
        self.game.is_some() && !self.running && self.job.is_none() && matches!(&self.answer, Some(Ok(a)) if a.version == VERSION)
    }
    /// The graphics card's driver makes all the game needs.
    fn prepare(&mut self) {
        if self.halt.is_none() && self.can_prepare() {
            // (Whether the game's files are there comes first: it goes on by itself as soon as that is known.)
            if matches!(self.files, Files::Looking(..)) && self.prepares.get_or_insert_with(Instant::now).elapsed() <= A_WHILE {
                return;
            }
            self.prepares = None;
            if self.lacks(Then::PrepareWithout) {
                return;
            }
            self.status = Default::default();
            self.tries = 0;
            self.go_on_preparing();
        }
    }
    fn go_on_preparing(&mut self) {
        let stop = Arc::new(AtomicBool::new(false));
        self.halt = Some(stop.clone());
        (self.preparing, self.since) = (Some(self.preparing.unwrap_or(0.0)), (Instant::now(), self.preparing.unwrap_or(0.0)));
        self.work.prepare(&self.paths, stop);
    }
    /// Ends that, for whoever needs its files or the graphics card. (What is made by then is kept. `shaders::wait_check` waits for its end.)
    fn leave_it(&mut self) {
        (self.preparing, self.pressed, self.prepares) = (None, None, None);
        if let Some(h) = self.halt.take() {
            h.store(true, Relaxed);
            self.card = Card::Bare;
        }
    }
    /// All that play needs is there. That is only said, and answers the question whether to play without it: the game starts when the player presses Play, never by itself (the owner, 2026-12-28).
    fn is_prepared(&mut self, c: Card) {
        (self.card, self.preparing, self.halt) = (c, None, None);
        // (The preparation opens the card as the game does.)
        self.no_dlss = self.paths.trials().lacked("Dlss");
        if self.ask.as_ref().is_some_and(|a| a.then == Then::PlayAnyway) {
            self.ask = None;
        }
        // (The first page has a line of its own for it.)
        if c == Card::Prepared && self.tab != GAME {
            self.say("The shaders are ready.");
        }
    }
    /// It is known now whether they are: whoever pressed Play before that has their answer.
    fn card_is(&mut self, c: Card) {
        self.card = c;
        if self.pressed.is_some() {
            self.play();
        }
    }
    /// How many minutes what is left of it takes, as it went until now. (Not from the first moments: the longest programs come first.)
    fn minutes_left(&self) -> Option<u32> {
        let (far, (since, from)) = (self.preparing?, self.since);
        let took = since.elapsed().as_secs_f32();
        (took > 15.0 && far - from > 0.01).then(|| ((1.0 - far) / (far - from) * took / 60.0).ceil() as u32)
    }
    fn how_far(&self) -> Option<String> {
        let k = ((self.preparing? * 100.0) as u32).min(99).to_string();
        Some(match self.minutes_left() {
            Some(m) if m > 1 => put("Preparing shaders, {} %, {} minutes left", &[&k, &m.to_string()]),
            _ => put("Preparing shaders, {} %", &[&k]),
        })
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
            Told::Picked(For::Unpack, Some(p)) => self.unpack(&p),
            Told::Picked(For::Import, Some(p)) => self.import(&p),
            Told::Picked(For::Saves, Some(p)) => self.saves_picked(&p),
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
                // (All of them, not those alone that tests have met: an effect nobody has seen yet takes seconds, whenever it is. A card that can't be used the game speaks of itself.)
                let card = match &r {
                    Ok(a) if a.all => Card::Prepared,
                    Ok(_) => Card::Bare,
                    Err(_) => Card::AsFarAsItGoes,
                };
                self.answer = Some(r);
                if self.halt.is_none() {
                    self.card_is(card);
                }
            }
            // (Whole it is only once that is said.)
            Told::Preparing(k) if self.halt.is_some() => self.preparing = Some(k.max(self.preparing.unwrap_or(0.0)).min(0.99)),
            Told::Preparing(_) => {}
            Told::Prepared(r) => {
                log(&self.paths, &format!("shaders: ended, {r:?}"));
                // (Asked to stop: somebody else goes on.)
                if self.halt.take().is_some() {
                    match r {
                        Ok(crate::shaders::DONE) => self.is_prepared(Card::Prepared),
                        // (It crashed, or the driver did under it: on from where it was.)
                        Ok(c) if ![crate::shaders::STOPPED, crate::shaders::GAME_RUNS].contains(&c) && self.tries < TRIES => {
                            self.tries += 1;
                            self.go_on_preparing();
                        }
                        // (However it went, nothing keeps the player from playing: what is missing is made then.)
                        _ => self.is_prepared(Card::AsFarAsItGoes),
                    }
                }
            }
            Told::Tested(p, same) => {
                if self.game.as_ref().is_some_and(|g| g.app == p) {
                    self.other = !same;
                }
            }
            Told::Files(of, k) => {
                if let Files::Looking(now, far, _) = &mut self.files
                    && *now == of
                {
                    *far = far.max(k);
                }
            }
            Told::Looked(of, r, took) => self.looked(of, r, took.as_secs_f32()),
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
            Told::Unpacked(to, r) => {
                if self.end() {
                    return;
                }
                match r {
                    Ok((files, bytes)) => {
                        log(&self.paths, &format!("unpack: {files} files, {bytes} bytes"));
                        self.ask = Some(Ask { text: t("The folder is ready. Play from it from now on?"), buttons: vec!["Yes", "No"], tick: None, then: Then::PlayFrom(to) });
                    }
                    Err(e) => self.failed("unpack", e),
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
                    // (Whoever fetched it had chosen it.)
                    Ok(()) => {
                        log(&self.paths, "DLSS: downloaded and checked");
                        self.paths.trials().again("Dlss");
                        self.no_dlss = false;
                        self.settings.set("Upscaling", dlss::CODE as f32);
                        self.write();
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
            Told::Reshelve => {
                self.launch.reshelve = true;
                if let Err(e) = self.launch.save(&self.paths) {
                    log(&self.paths, &format!("launch.txt, {e}"));
                }
            }
            Told::Fetched(o, Ok(names)) => {
                // (Not by `end`: it asks the game's program about the shaders, the one that is replaced now.)
                self.job = None;
                if self.closes {
                    return self.acts.push(Act::Close);
                }
                self.ready = Some((o, names));
                self.install();
                if self.job.is_none() {
                    self.check();
                }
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
        // (Whatever it was at when somebody ended it isn't what ended it.)
        if exit::outside(code) {
            self.paths.trials().stopped();
        }
        let Some(said) = exit::said(code) else {
            // (The version before this one is no longer needed.)
            update::played(&self.paths);
            self.earlier = update::earlier(&self.paths);
            return;
        };
        // (It may have ended over a file that has gone since they were looked at.)
        let _ = std::fs::remove_file(self.paths.whole_file());
        if matches!(self.files, Files::Whole(_)) {
            self.leave_files();
            self.look_at_files();
        }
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
        // (What is missing is said before the game starts.)
        if matches!(self.files, Files::Looking(..)) && self.pressed.get_or_insert_with(Instant::now).elapsed() <= A_WHILE {
            return;
        }
        if self.lacks(Then::PlayWithout) || self.saves_gone() {
            return;
        }
        match self.card {
            Card::Prepared => self.start(false),
            // (What is missing is made beside the game: it doesn't ask for it again.)
            Card::AsFarAsItGoes => self.start(true),
            Card::Bare => {
                self.pressed = None;
                self.ask = Some(Ask { text: t("The shaders aren't prepared yet. The game may stutter without them."), buttons: vec!["Prepare Shaders", "Play Anyway", "Cancel"], tick: None, then: Then::PlayAnyway });
            }
            // (Right after the launcher opened. As soon as it is known the game starts, or the player is asked.)
            Card::Unknown if self.pressed.get_or_insert_with(Instant::now).elapsed() <= A_MOMENT => {}
            Card::Unknown => self.card_is(Card::Bare),
        }
    }
    /// `at_once`: also where the shaders aren't made yet.
    fn start(&mut self, at_once: bool) {
        self.pressed = None;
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
                self.status = (put("The game can't be started. {}", &[&e]), true);
            }
        }
    }
    fn can_play(&self) -> bool {
        // (Not while files are being replaced or moved.)
        !self.running && self.game.is_some() && dsconfig::paths::game_exe_in(&self.paths.exe_dir).is_file() && self.job.as_ref().is_none_or(|j| j.what == Doing::Dlss)
    }
    /// Something moves by itself: another picture is wanted soon.
    pub fn busy(&self) -> bool {
        self.pressed.is_some() || self.prepares.is_some()
    }
    fn save_launch(&mut self) {
        if let Err(e) = self.launch.save(&self.paths) {
            log(&self.paths, &format!("launch.txt, {e}"));
            self.cant_save(&e);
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
            return self.cant_save(&e);
        }
        // (Chosen again: what was missing may be there now.)
        if !matches!(self.files, Files::Whole(_)) {
            self.leave_files();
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
    /// A folder of the game's archive again, in the one that was chosen.
    fn unpack(&mut self, chosen: &Path) {
        let Some(from) = self.game.clone().filter(|g| g.source.is_archive()).map(|g| g.source.path().to_path_buf()) else { return };
        let to = game::folder_of(&from, chosen);
        if to.exists() {
            return self.fail("There is a folder with that name already. Choose another place.");
        }
        let need = game::unpacked(&from).unwrap_or(0);
        self.ask = Some(Ask { text: put("Unpack the game? It needs about {}, and the .zar file stays as it is.", &[&sys::gb(need)]), buttons: vec!["Start", "Cancel"], tick: None, then: Then::Unpack(from, to) });
    }
    /// The saves in a folder. What they replace is backed up.
    fn import(&mut self, from: &Path) {
        if self.running {
            return self.fail("Close the game first.");
        }
        let r = dsconfig::saves::import(from, &self.save_folder(), &self.title(), &dsconfig::utc_stamp());
        log(&self.paths, &format!("saves: {} imported, {} kept as backups, {} left out", r.imported.len(), r.kept.len(), r.notes.len()));
        self.backups = self.all_backups();
        match (r.imported.len(), r.notes.first()) {
            (0, _) => self.fail("There is no PS5 save in that folder."),
            (_, Some(why)) => self.status = (put("The save can't be imported. {}", &[why]), true),
            (n, _) => {
                self.imported = from.display().to_string();
                self.status = (put("{} saves are imported.", &[&n.to_string()]), false);
            }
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
            Kind::Choice(l, _) if id == "FrameGeneration" => of(table::generated(l, &sys::gpu().map_or(String::new(), |g| g.name.clone()))),
            Kind::Choice(l, _) if id == LIMIT => {
                // With the screen's rate. A number of the player's own stands among the others at its place, and last the way to another one.
                let hz = self.monitors.get(self.screen()).and_then(|m| display::current_mode(&m.device)).map_or(0, |m| m.hz);
                let own = self.settings.get("FrameLimitNumber");
                let limit = |o: u32| display::LIMITS.get(o as usize).copied().unwrap_or(0);
                let mut l: Vec<(u32, String)> = l.iter().filter(|o| limit(o.0) != display::CUSTOM).map(|o| (o.0, if limit(o.0) == 0 { t(&table::display_rate(hz)) } else { t(o.1) })).collect();
                if limit(now as u32) == display::CUSTOM {
                    let at = l.iter().position(|o| !(1..=own).contains(&limit(o.0))).unwrap_or(l.len());
                    l.insert(at, (now as u32, put("{} (Custom)", &[&own.to_string()])));
                }
                l.push((OWN_RATE, t("Custom...")));
                Some(List { now: l.iter().position(|o| o.0 == now as u32).unwrap_or(0), values: l.iter().map(|o| o.0 as f32).collect(), names: l.into_iter().map(|o| o.1).collect() })
            }
            Kind::Choice(l, _) => of(table::offered(l, now as u32)),
            Kind::Share(l, _) => {
                let l = table::shares(l, now);
                Some(List { names: l.iter().map(|o| o.1.clone()).collect(), now: l.iter().position(|o| (o.0 - now).abs() < 0.005)?, values: l.iter().map(|o| o.0).collect() })
            }
            // (DLSS on every card that can do it, with NVIDIA's file or without: whoever chooses it is asked whether to fetch that.)
            Kind::Upscaling => of(table::UPSCALERS.iter().filter(|a| self.offers(a.0) || a.0 == now as u32).map(|a| (a.0, a.1.to_string())).collect()),
            Kind::Language(voices) => {
                let there = if voices { &self.languages.1 } else { &self.languages.0 };
                let mut l: Vec<(u32, String)> = vec![(0, self.no_language(id))];
                l.extend(table::LANGUAGES.iter().filter(|l| there.contains(&l.number)).map(|l| (l.number, l.name.to_string())));
                let now = self.language(id);
                Some(List { now: l.iter().position(|o| o.0 == now).unwrap_or(0), values: l.iter().map(|o| o.0 as f32).collect(), names: l.into_iter().map(|o| o.1).collect() })
            }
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
    /// What a list of languages begins with: the system's for the texts, and the texts' for the others.
    fn no_language(&self, id: &str) -> String {
        if id != "Language" {
            return t("Same as Above");
        }
        let system = dsconfig::words::for_player(None, &dsconfig::words::wanted());
        table::language_called(system).map_or_else(|| t("Automatic"), |l| put("Automatic ({})", &[l.name]))
    }
    /// The language set here, or as long as none is the one the game itself has kept.
    fn language(&self, id: &str) -> u32 {
        let i = table::FIRST.iter().position(|f| *f == id).unwrap_or(0);
        if self.settings.has("Language") {
            return self.settings.get(id);
        }
        // (The same as the texts': no choice of its own. One voice for both kinds of English.)
        let one = |n: u32| table::language(n).map_or("", |l| l.code.trim_end_matches("-gb"));
        if i > 0 && one(self.kept[i]) == one(self.kept[0]) { 0 } else { self.kept[i] }
    }
    /// The upscalers that can be had here: their makers' files are there, or for DLSS an RTX card. (The game itself looks closer.)
    fn offers(&self, code: u32) -> bool {
        let there = |n: &[&str]| n.iter().all(|n| self.paths.library(n).is_some());
        match code {
            dlss::CODE => dlss::rtx(),
            3 => there(&["amd_fidelityfx_loader_vk.dll", "amd_fidelityfx_upscaler_vk.dll"]),
            4 => there(&["libxess.dll"]),
            _ => true,
        }
    }
    /// A card that can do DLSS, without NVIDIA's file for it.
    fn lacks_dlss(&self) -> bool {
        dlss::rtx() && self.paths.library(dlss::FILE).is_none()
    }
    /// Whether a setting is of any use on this PC.
    fn shows(&self, id: &str) -> bool {
        match id {
            "DlssModel" => self.offers(dlss::CODE),
            "FrameGeneration" => ["nvngx_dlssg.dll", "amd_fidelityfx_framegeneration_vk.dll"].iter().any(|n| self.paths.library(n).is_some()),
            _ => true,
        }
    }
    /// Why a setting does nothing as things are. (The game has the settings' files while it runs, and writes them.)
    fn idle(&self, id: &str) -> Option<String> {
        if self.running {
            return Some(t("Close the game first."));
        }
        let size = self.choice.res.or_else(|| self.monitors.get(self.screen()).and_then(|m| display::current_mode(&m.device)).map(|m| (m.w, m.h)));
        table::idle(id, |id| self.settings.get(id), self.monitors.len(), size.is_none_or(|(w, h)| w as f32 / h.max(1) as f32 > 1.8)).map(t)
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
            // (NVIDIA's file for it isn't here: it is offered right away, and DLSS is chosen once it is.)
            Kind::Upscaling if value as u32 == dlss::CODE && self.lacks_dlss() => self.pressed("dlss"),
            Kind::Upscaling if value as u32 == dlss::CODE && self.no_dlss => {
                // (The next start tries it as if nothing had been.)
                log(&self.paths, "DLSS: it is tried again at the next start");
                self.paths.trials().again("Dlss");
                self.no_dlss = false;
                self.settings.set(id, value);
                self.write();
            }
            Kind::Language(_) => {
                // (What the game had kept goes along: from here on these three say it.)
                let now = table::FIRST.map(|f| self.language(f));
                table::FIRST.iter().zip(now).for_each(|(f, n)| self.settings.set(f, n as f32));
                self.settings.set(id, value);
                self.write();
                self.speak();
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
            if self.can_play() { self.play() } else if self.answer.is_some() || self.game.is_none() { self.pressed = None }
        }
        if self.prepares.is_some() {
            if self.can_prepare() { self.prepare() } else { self.prepares = None }
        }
        ui.deaf = self.ask.is_some() || self.catching.is_some();
        let names: Vec<String> = TABS.iter().map(|n| t(n)).collect();
        if let Some(n) = ui.tabs((12.0, 10.0, 756.0, 30.0), &names, self.tab) {
            (self.tab, self.custom_rate, self.turned) = (n, false, true);
            if !self.running {
                self.status = Default::default();
            }
        }
        match TABS[self.tab] {
            "Game" => self.game_page(&mut ui),
            "Key Bindings" => self.bindings_page(&mut ui),
            "Saves" => self.saves_page(&mut ui),
            tab => self.settings_page(&mut ui, tab),
        }
        self.bottom(&mut ui);
        if self.ask.is_some() {
            ui.deaf = false;
            self.question(&mut ui);
        }
        ui.end()
    }

    /// How far the look at the game's files is, in words.
    fn looking(&self) -> Option<String> {
        if let Files::Looking(_, far, _) = &self.files { Some(put("Checking the game's files, {} %", &[&((far * 100.0) as u32).min(99).to_string()])) } else { None }
    }
    /// How far what is being done is, in words.
    fn far(&self) -> Option<String> {
        let j = self.job.as_ref()?;
        let k = ((j.far * 100.0) as u32).to_string();
        Some(match j.what {
            _ if j.stopping() => t("Please wait."),
            Doing::Compress => put("Making the archive, {} %", &[&k]),
            Doing::Unpack => put("Unpacking the game, {} %", &[&k]),
            Doing::Move => put("Moving shaders and logs, {} %", &[&k]),
            Doing::Carry => put("Taking over the shaders, {} %", &[&k]),
            Doing::Dlss => put("Downloading DLSS, {} %", &[&k]),
            Doing::Fetch => put("Downloading version {}, {} %", &[self.offer.as_ref().map_or("", |o| &o.version), &k]),
            Doing::Install => t("Installing..."),
        })
    }

    /// What there is to say, or what the control under the pointer is for.
    fn line(&self, hint: &Option<String>) -> (String, letters::paper::Colour) {
        if let Some((pad, action)) = self.catching {
            let name = t((if pad { PAD_ACTIONS } else { ACTIONS }).iter().find(|a| a.0 == action).map_or("", |a| a.1));
            let now = if pad { self.button(action) } else { bindings::label(self.layout.of(action), dsconfig::words::spoken()) };
            (put(if pad { "Press the new button for {}. Esc keeps {}." } else { "Press the new key for {}. Esc keeps {}." }, &[&name, &now]), TEXT)
        } else if let Some(h) = hint {
            (h.clone(), DIM)
        } else if let Some(far) = self.far() {
            (far, TEXT)
        // (The first page has a row for that.)
        } else if let Some(far) = self.how_far().filter(|_| !self.status.1 && self.tab != GAME) {
            (far, TEXT)
        } else if self.busy() {
            (self.looking().unwrap_or_else(|| t("Please wait.")), TEXT)
        } else if !self.status.0.is_empty() {
            (self.status.0.clone(), if self.status.1 { BAD } else { TEXT })
        } else if self.game.is_none() && self.tab != GAME {
            // (The first steps of a first start.)
            (t("Choose the folder that holds the game and its update."), TEXT)
        } else if let Some(o) = &self.offer {
            (put("Version {} is out.", &[&o.version]), TEXT)
        } else {
            (String::new(), TEXT)
        }
    }
    /// The links there are now.
    fn links(&self) -> Vec<&'static (&'static str, &'static str, &'static str)> {
        LINKS.iter().filter(|l| l.0 != RESHELVE || self.launch.reshelve).collect()
    }
    /// The buttons every page has, and the line above them.
    fn bottom(&mut self, ui: &mut Ui) {
        let free = !self.running && self.job.is_none();
        let mut l: Vec<(&str, String, f32, bool)> = vec![("play", t("Play"), 120.0, self.can_play()), ("reset", t("Reset Settings..."), 130.0, !self.running), ("logs", t("Open Logs"), 100.0, true)];
        if self.package() {
            l.push(("remove", t("Uninstall..."), 110.0, free));
        }
        if self.offer.is_some() {
            l.push(("update", t("Update"), 88.0, free));
        } else if self.earlier.is_some() {
            l.push(("back", t("Undo Update"), 100.0, free));
        }
        // (At the row's right end.)
        let links = self.links();
        let first = l.len();
        l.extend(links.iter().map(|(n, ..)| (*n, t(n), LINK[links.len() - 1], true)));
        let mut places: Vec<(String, f32)> = l.iter().map(|b| (b.1.clone(), b.2)).collect();
        let gap = bottom_row(&mut places, first, |t, large| if large { ui.width_large(t) } else { ui.width(t) });
        let mut x = LEFT;
        for (i, ((k, _, _, works), (n, w))) in l.iter().zip(&places).enumerate() {
            if i == first {
                x = x.max(LEFT + WIDE - places[first..].iter().map(|b| b.1).sum::<f32>() - gap * (links.len() - 1) as f32);
            }
            let what = if i >= first && !links[i - first].2.is_empty() { t(links[i - first].2) } else { String::new() };
            if ui.button_for(id(k), (x, 548.0, *w, 36.0), n, i == 0, *works, &what) {
                self.pressed(k);
            }
            x += w + gap;
        }
        // (After them: it may be one of them that the pointer is on.)
        let (said, colour) = self.line(&ui.hint);
        ui.label((LEFT, 518.0, WIDE, 20.0), &said, colour);
    }

    fn pressed(&mut self, k: &str) {
        match k {
            "play" => self.play(),
            "reset" => self.ask = Some(Ask { text: t("Put all settings back to default?"), buttons: vec!["Reset", "Cancel"], tick: None, then: Then::Reset }),
            "logs" => self.logs(),
            "prepare" if self.halt.is_some() => self.leave_it(),
            "prepare" => self.prepare(),
            "dlss" if self.job.is_some() => {}
            "dlss" => self.ask = Some(Ask { text: t("DLSS needs a file from NVIDIA. Download it now? By doing so you accept NVIDIA's license."), buttons: vec!["Download", "License", "Cancel"], tick: None, then: Then::Dlss }),
            "remove" => {
                let saved = uninstall::saves_found(&uninstall::save_places(&self.paths, &uninstall::other_save_folders(&self.paths)));
                self.ask = Some(Ask { text: t("Remove the port from this PC? The game's files stay."), buttons: vec!["Uninstall", "Cancel"], tick: saved.then_some(("Delete saves too", false)), then: Then::Remove });
            }
            "update" => self.update(),
            "back" => {
                if sys::game_in(&self.paths.exe_dir) {
                    return self.fail("Close the game first.");
                }
                // (The versions before 0.3.3 only know the folders of the setting's own: the player's saves come home first, or that one would go on with what they had left there.)
                let knows = self.earlier.as_deref().and_then(update::parse_version).is_some_and(|v| v >= (0, 3, 3));
                if !knows && self.settings.get("SaveFolder") == savefolder::OWN && (self.saves_gone() || !self.saves_to(self.paths.saves(), Some(true))) {
                    return;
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
                if let Some((_, to, _)) = LINKS.iter().find(|(n, ..)| *n == k) {
                    self.acts.push(Act::Open(to.to_string()));
                }
            }
        }
    }
    /// The newest session's folder, else the one for all of them.
    fn logs(&mut self) {
        // (The list of what is missing lies beside the sessions' folders.)
        if matches!(self.files, Files::Gone(..)) {
            let all = self.paths.logs();
            return self.open(&all);
        }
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
        let first = if matches!(a.then, Then::Remove | Then::PlayWithout | Then::PrepareWithout) { a.buttons.len() - 1 } else { 0 };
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
            // (Or they go on being prepared.)
            (Then::PlayAnyway, 0) => self.prepare(),
            (Then::PlayAnyway, 1) => self.start(true),
            (Then::PlayWithout, 0) => {
                self.without = true;
                self.play();
            }
            (Then::PrepareWithout, 0) => {
                self.without = true;
                self.prepare();
            }
            (Then::Again, 0) => self.acts.push(Act::StartAgain),
            (Then::Fault, 0) => self.logs(),
            (Then::Fault, 1) => self.acts.push(Act::Open(REPORTS.to_string())),
            (Then::Page, 0) => self.acts.push(Act::Open(update::PAGE.to_string())),
            (Then::Dlss, 0) => {
                self.begin(Doing::Dlss);
                self.work.dlss(&self.paths);
            }
            (Then::Dlss, 1) => {
                self.acts.push(Act::Open(dlss::LICENSE.to_string()));
                self.pressed("dlss");
            }
            (Then::Compress(from, to), 0) => {
                let stop = self.begin(Doing::Compress);
                self.work.compress(&from, &to, stop);
            }
            (Then::Unpack(from, to), 0) => {
                let stop = self.begin(Doing::Unpack);
                self.work.unpack(from, to, stop);
            }
            (Then::PlayFrom(p), 0) => self.choose(&p),
            (Then::Restore(b), 0) => {
                match saves::restore(&b) {
                    Ok(()) => {
                        log(&self.paths, &format!("saves: the backup {} of {} put back", b.stamp, b.save));
                        self.status = (put("Restored the backup of {}.", &[&sys::local(&b.stamp)]), false);
                    }
                    Err(e) => {
                        log(&self.paths, &format!("saves: the backup {} can't be put back, {e}", b.stamp));
                        self.status = (put("The backup can't be restored. Nothing was changed. {}", &[&e.to_string()]), true);
                    }
                }
                self.backups = self.all_backups();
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
            (Then::SavesLost, 0) => drop(self.saves_gone()),
            (Then::SavesLost, 1) => self.acts.push(Act::Pick(For::Saves, None)),
            // (Those that were there last: what lies on the drive stays there, and is chosen again once it is back.)
            (Then::SavesLost, _) => drop(self.saves_to(self.paths.saves(), Some(false))),
            (Then::Saves(to), i @ (0 | 1)) => drop(self.saves_to(to, Some(i == 1))),
            (Then::Reset, 0) => self.reset(),
            (Then::Remove, 0) => {
                self.leave_it();
                shaders::wait_check();
                let left = uninstall::perform(&self.paths, &uninstall::other_save_folders(&self.paths), a.tick.is_some_and(|t| t.1));
                let text = if left.is_empty() { t("The port is removed.") } else { put("The port is removed. Delete the rest by hand. {}", &[&left.join(", ")]) };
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

    /// The settings, display choices, keys and the audio device as at first. The files there were are kept as `.bak`; where the saves are and the languages stay as they are.
    fn reset(&mut self) {
        let stays: Vec<(&str, f32)> = STAYS.iter().filter(|id| self.settings.has(id)).map(|id| (*id, self.settings.number(id))).collect();
        for f in setting_files(&self.paths).iter().filter(|f| f.exists()) {
            let mut b = f.clone().into_os_string();
            b.push(".bak");
            if let Err(e) = std::fs::rename(f, PathBuf::from(b)) {
                log(&self.paths, &format!("reset: {}, {e}", f.display()));
                self.stamps = Vec::new();
                self.read_again();
                return self.cant_save(&e);
            }
        }
        self.stamps = Vec::new();
        self.read_again();
        if !stays.is_empty() {
            stays.iter().for_each(|(id, v)| self.settings.set(id, *v));
            self.write();
        }
        self.work.choose(&self.paths, !stays.is_empty());
        self.say("All settings are back to default.");
    }

    // ---- What the pages are made of -------------------------------------------------------------------------------------------------------------------------

    /// A setting: a tick, or its name and what it is set to. What does nothing as things are is grey, and says why.
    fn row(&mut self, ui: &mut Ui, y: f32, key: &'static str) {
        let Some(d) = table::def(key) else { return };
        let (mut help, name) = (d.help(t), t(d.label));
        // (DLSS couldn't start lately: said here, and choosing it again is another try.)
        ui.again = key == "Upscaling" && self.no_dlss && dlss::rtx();
        if ui.again {
            help = t("DLSS couldn't start. Choose it again to try it once more.");
        }
        ui.off = self.idle(key);
        let Some(l) = self.list(key, d.kind) else {
            if let Some(on) = ui.check(id(key), (LEFT, y + 1.0, 540.0, 22.0), &name, self.settings.get(key) == 1, &help) {
                self.settings.set(key, on as u32 as f32);
                self.write();
            }
            ui.off = None;
            return;
        };
        ui.label((LEFT, y, LIST.0 - LEFT - 8.0, 23.0), &name, TEXT);
        let picked = ui.combo(id(key), (LIST.0, y, LIST.1, 26.0), &l.names, l.now, &help);
        // (Another one chosen again is nothing new.)
        let again = std::mem::take(&mut ui.again) && picked.is_some_and(|i| l.values[i] as u32 == dlss::CODE);
        if let Some(i) = picked.filter(|i| *i != l.now || again) {
            self.custom_rate = key == LIMIT && l.values[i] as u32 == OWN_RATE;
            if !self.custom_rate {
                self.pick(key, d.kind, i, l.values[i]);
            }
        }
        ui.off = None;
        // (A rate of the player's own.)
        if key == LIMIT && self.custom_rate {
            let (from, to, _) = display::NUMBERS;
            let help = put("Enter a number from {} to {}.", &[&from.to_string(), &to.to_string()]);
            let now = self.settings.get("FrameLimitNumber").to_string();
            if let Some(n) = ui.edit(id("own rate"), (LIST.0 + LIST.1 + 8.0, y, 60.0, 24.0), &now, 3, &help) {
                self.custom_rate = false;
                match n.trim().parse::<u32>().ok().filter(|n| (from..=to).contains(n)) {
                    Some(n) => {
                        self.settings.set("FrameLimitNumber", n as f32);
                        self.settings.set(LIMIT, display::LIMITS.iter().position(|l| *l == display::CUSTOM).unwrap_or(0) as f32);
                        self.write();
                    }
                    None => self.status = (help, true),
                }
            }
        }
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

    fn settings_page(&mut self, ui: &mut Ui, name: &str) {
        let rows: Vec<&'static str> = PAGES.iter().find(|p| p.name == name).map_or(&[][..], |p| p.ids).iter().copied().filter(|k| self.shows(k) && !table::ELSEWHERE.contains(k)).collect();
        // (Closer together where a page has many.)
        let step = STEP.min((LAST - FIRST) / (rows.len().max(2) - 1) as f32).floor();
        for (i, k) in rows.into_iter().enumerate() {
            self.row(ui, FIRST + i as f32 * step, k);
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
            y = ui.paragraph(LEFT, y, WIDE, &t("Choose the folder that holds the game and its update."), TEXT);
        } else if let Some(l) = self.missing() {
            for l in l {
                y = ui.paragraph(LEFT, y, WIDE, &l, BAD);
            }
            if matches!(&self.files, Files::Gone(_, m) if m.files.len() > 1) {
                y = ui.paragraph(LEFT, y, WIDE, &t("The logs list all of them."), TEXT);
            }
        } else {
            let id = self.title();
            y = ui.paragraph(LEFT, y, WIDE, &self.looking().unwrap_or_else(|| put("Game found, version {}", &[dsconfig::game::CALLED])), TEXT);
            if !dsconfig::game::release_tested(&id) || self.other {
                y = ui.paragraph(LEFT, y, WIDE, &put("{} is untested but should work.", &[&id]), TEXT);
            }
        }
        // (A virus scanner may have taken it.)
        let program = dsconfig::paths::game_exe_in(&self.paths.exe_dir);
        if !program.is_file() {
            y = ui.paragraph(LEFT, y + 2.0, WIDE, &put("{} is missing. Unzip the whole download again.", &[&program.file_name().unwrap_or_default().to_string_lossy()]), BAD);
        }
        if self.game.is_some()
            && let Some(Ok(a)) = self.answer.as_ref().filter(|a| a.as_ref().is_ok_and(|a| a.version != VERSION))
        {
            y = ui.paragraph(LEFT, y + 2.0, WIDE, &put("The game's program is version {}, the launcher {}. Unzip the new version again.", &[&a.version, VERSION]), BAD);
        }
        y = (y + 8.0).max(126.0);
        for k in table::FIRST {
            self.row(ui, y, k);
            y += 34.0;
        }
        if self.game.is_some() {
            self.about_shaders(ui, y);
            y += 34.0;
            if let Some(from) = self.game.as_ref().filter(|g| !g.source.is_archive()).map(|g| g.app.clone()) {
                if self.work_row(ui, y, Doing::Compress, "Archive", &t("A .zar file of the game takes a third less room."), "Compress...", free) {
                    self.acts.push(Act::Pick(For::Compress, Some(game::archive_of(&from))));
                }
                y += 34.0;
            } else if let Some(from) = self.game.as_ref().filter(|g| g.source.is_archive()).map(|g| g.source.path().to_path_buf()) {
                if self.work_row(ui, y, Doing::Unpack, "Archive", &t("The game's files in a folder again, for mods for example."), "Unpack...", free) {
                    self.acts.push(Act::Pick(For::Unpack, from.parent().map(|p| p.to_path_buf())));
                }
                y += 34.0;
            }
        }
        // (A portable copy keeps them beside it.)
        let cache = self.paths.cache.clone();
        let all = [("Move...", free), ("Open", true)];
        match self.folder(ui, y, "Shaders and Logs", &cache.display().to_string(), if self.paths.layout == Where::Installed { &all } else { &all[1..] }) {
            Some("Open") => {
                let _ = std::fs::create_dir_all(&cache);
                self.open(&cache);
            }
            Some(_) => self.acts.push(Act::Pick(For::Cache, None)),
            None => {}
        }
        y += 36.0;
        if let Some(on) = self.switch(ui, y, "Safe Mode", self.launch.safe_mode, "Starts once in a window with default settings.") {
            self.launch.safe_mode = on;
            self.save_launch();
        }
        y += 28.0;
        if self.package() {
            if let Some(on) = self.switch(ui, y, "Check for Updates", self.launch.check_updates, "Looks for a new version when the launcher starts.") {
                self.launch.check_updates = on;
                self.save_launch();
            }
            y += 28.0;
        }
        if self.package() && shortcuts::offered() {
            for (p, label) in [(Place::Desktop, "Desktop Shortcut"), (Place::Menu, if cfg!(windows) { "Start Menu Shortcut" } else { "App Menu Shortcut" })] {
                if let Some(on) = self.switch(ui, y, label, shortcuts::has(p), "") {
                    let (own, list) = (self.own.clone(), uninstall::shortcuts(&self.paths));
                    let _ = std::fs::create_dir_all(&self.paths.user);
                    // (The system's own objects make them: on a thread of their own.)
                    if let Ok(Err(e)) = std::thread::spawn(move || shortcuts::set(p, on, &own, &list)).join() {
                        log(&self.paths, &format!("a shortcut can't be made, {e}"));
                        self.status = (put("The shortcut can't be changed. {}", &[&e]), true);
                    }
                }
                y += 28.0;
            }
        }
        // What may go wrong on this PC, as far as there is room.
        for d in game::doubts() {
            if y < 496.0 {
                y = ui.paragraph(LEFT, y + 4.0, WIDE, &t(d), TEXT);
            }
        }
    }
    /// Whether the shaders are prepared, and the button that has it done, or stopped.
    fn about_shaders(&mut self, ui: &mut Ui, y: f32) {
        ui.label((LEFT, y, LIST.0 - LEFT - 8.0, 23.0), &t("Shaders"), TEXT);
        let minutes = self.answer.as_ref().and_then(|a| a.as_ref().ok()).and_then(|a| a.minutes);
        let text = match (self.how_far(), self.card, minutes) {
            (Some(far), ..) => far,
            (_, Card::Bare, Some(m)) if m > 1 => put("Not prepared yet, takes about {} minutes", &[&m.to_string()]),
            (_, Card::Bare, _) => t("Not prepared yet, takes a few minutes"),
            (_, Card::Prepared, _) => t("Ready"),
            (_, Card::AsFarAsItGoes, _) if matches!(self.answer, Some(Ok(_))) => t("Ready, except for some shaders"),
            _ => String::new(),
        };
        let button = match (self.halt.is_some(), self.card) {
            (true, _) => Some("Stop"),
            (_, Card::Bare) => Some("Prepare Shaders"),
            _ => None,
        };
        let mut wide = 0.0;
        if let Some(b) = button {
            let n = t(b);
            wide = (ui.width(&n) + 20.0).max(96.0);
            if ui.button(id("prepare"), (LEFT + WIDE - wide, y - 1.0, wide, 26.0), &n, false, self.halt.is_some() || self.can_prepare()) {
                self.pressed("prepare");
            }
        }
        ui.label((LIST.0, y, WIDE + LEFT - LIST.0 - wide - 12.0, 23.0), &text, TEXT);
    }

    fn saves_page(&mut self, ui: &mut Ui) {
        let free = !self.running;
        // Where they are, as in the owner's other ports: any folder the player picks, or the port's own again.
        let folder = self.save_folder();
        let own = savefolder::same(&folder, &self.paths.saves());
        let buttons: &[(&'static str, bool)] = if own { &[("Choose...", free), ("Open", true)] } else { &[("Default", free), ("Choose...", free), ("Open", true)] };
        match self.folder(ui, 64.0, "Save Folder", &folder.display().to_string(), buttons) {
            // (One that isn't there any more is asked about. Made anew it would pass for the saves' folder, with nothing in it.)
            Some("Open") if self.saves_gone() => {}
            Some("Open") => {
                let _ = std::fs::create_dir_all(&folder);
                self.open(&folder);
            }
            Some("Default") => drop(self.saves_to(self.paths.saves(), None)),
            Some(_) => self.acts.push(Act::Pick(For::Saves, Some(folder.clone()).filter(|f| f.is_dir()))),
            None => {}
        }
        let imported = self.imported.clone();
        if self.folder(ui, 100.0, "Import PS5 Save", &imported, &[("Choose...", free)]).is_some() {
            self.acts.push(Act::Pick(For::Import, None));
        }
        self.row(ui, 138.0, "SaveBackups");
        let rows: Vec<Vec<String>> = self.backups.iter().map(|b| vec![t(&b.save), sys::local(&b.stamp), t(b.why.said())]).collect();
        let heads = [(t(if rows.is_empty() { "No Backup" } else { "Backups" }), 260.0), (t("Made"), 180.0), (t("Why"), 280.0)];
        let table = ui.table(id("backups"), (LEFT, 176.0, WIDE, 284.0), &heads, &rows, None);
        let works = free && !self.backups.is_empty();
        let mut back = table.opened.filter(|_| works).map(|(i, _)| i);
        match self.buttons(ui, LEFT, 470.0, &[("restore", t("Restore"), works), ("back up", t("Back Up Now"), free), ("backups folder", t("Open"), true)]) {
            Some("restore") => back = Some(table.chosen),
            Some("back up") => {
                match saves::back_up(&folder) {
                    Ok(0) => self.say("There are no saves."),
                    Ok(_) => self.say("All saves are backed up."),
                    Err(e) => {
                        log(&self.paths, &format!("saves: no backup, {e}"));
                        self.fail("The saves can't be backed up. The disk may be full.");
                    }
                }
                self.backups = self.all_backups();
            }
            Some(_) => {
                let p = saves::backups_root(&folder);
                let _ = std::fs::create_dir_all(&p);
                self.open(&p);
            }
            None => {}
        }
        if let Some(b) = back.and_then(|i| self.backups.get(i)).cloned() {
            let text = format!("{}\n{}, {}\n\n{}", t("Restore this backup?"), t(&b.save), sys::local(&b.stamp), t("Your current saves are backed up first."));
            self.ask = Some(Ask { text, buttons: vec!["Restore", "Cancel"], tick: None, then: Then::Restore(b) });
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
        let heads = [(String::new(), 260.0), (t("Keyboard & Mouse"), 250.0), (t("Controller"), 200.0)];
        let table = ui.table(id("keys"), (LEFT, 58.0, WIDE, 402.0), &heads, &rows, None);
        let c = l[table.chosen].0;
        let free = !self.running;
        let mut catch = table.opened.filter(|_| free).map(|(i, column)| (column == 2, l[i].0)).filter(|(pad, c)| on(*pad, c));
        let buttons = [("change key", t("Change Key..."), free && on(false, c)), ("change button", t("Change Button..."), free && on(true, c)), ("no key", t("No Key"), free && self.layout.of(c).is_some()), ("reset keys", t("Reset Bindings"), free)];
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
            let row = |l: &[&str], pad: f32, least: f32| l.iter().map(|t| (of(t) + pad).max(least) + 8.0).sum::<f32>() - 8.0;
            // (The fullest rows there are, with both links. Words that have less than that beside them end in dots.)
            for (last, like) in [("Update", 88.0), ("Undo Update", 100.0)] {
                let mut b = [("Play", 120.0), ("Reset Settings...", 130.0), ("Open Logs", 100.0), ("Uninstall...", 110.0), (last, like), (LINKS[0].0, LINK[1]), (LINKS[1].0, LINK[1])].map(|b| (say(l, b.0), b.1));
                let gap = bottom_row(&mut b, 5, |t, large| fonts.width(t, 1.0, large));
                fits(&format!("the buttons with {last}"), b.iter().map(|b| b.1).sum::<f32>() + 6.0 * gap, WIDE + 0.1);
                b.iter().enumerate().for_each(|(i, b)| fits(&format!("{} beside {last}", b.0), fonts.width(&b.0, 1.0, i == 0) + 7.9, b.1));
            }
            fits("what the second link is", of(LINKS[1].2), WIDE);
            fits("the saves' buttons", row(&["Restore", "Back Up Now", "Open"], 28.0, 100.0), WIDE);
            fits("the keys' buttons", row(&["Change Key...", "Change Button...", "No Key", "Reset Bindings"], 28.0, 100.0), WIDE);
            // The shaders' row: how they stand beside the button.
            for (text, button) in [("Not prepared yet, takes about {} minutes", "Prepare Shaders"), ("Preparing shaders, {} %, {} minutes left", "Stop"), ("Ready, except for some shaders", "")] {
                fits(text, of(text), WIDE + LEFT - LIST.0 - (of(button) + 20.0).max(96.0) - 12.0);
            }
            // The settings: a name beside its list, a name beside its tick, what the lists have.
            for d in table::DEFS.iter().filter(|d| d.id != "FrameLimitNumber" && d.id != "ImportSaves") {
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
            for (head, room) in [("Backups", 260.0), ("No Backup", 260.0), ("Made", 180.0), ("Why", 280.0), ("Keyboard & Mouse", 250.0), ("Controller", 200.0)] {
                fits(head, of(head), room - 13.0);
            }
            // Work: how it stands lies between its name and its button.
            let room = LEFT + WIDE - (of("Compress...") + 20.0).max(96.0) - LEFT - (of("Archive") + 12.0).max(100.0) - 8.0;
            fits("the archive's line", of("A .zar file of the game takes a third less room."), room);
            let room = LEFT + WIDE - (of("Unpack...") + 20.0).max(96.0) - LEFT - (of("Archive") + 12.0).max(100.0) - 8.0;
            fits("the unpacking's line", of("The game's files in a folder again, for mods for example."), room);
            // Every sentence but those that are only said where there is room for several lines.
            let several = [
                "The game isn't in this", "The archive can't be read", "This is {}", "The folder {}", "The game's program is version", "Update {} is missing", "{} is still encrypted", "{} can't be read", "{} is untested",
                "Make an archive", "The archive is ready", "The launcher can't open", "The folder for shaders", "DLSS needs a file", "Remove the port", "The port is removed", "{} is missing. Unzip", "The shaders aren't prepared", "Extra real frames", "Raises the FPS",
            ];
            for t in known.iter().filter(|t| t.ends_with(['.', '?']) && !t.ends_with("...") && !several.iter().any(|s| t.starts_with(s))) {
                fits(t, of(t), WIDE);
            }
        }
        assert!(bad.is_empty(), "{} don't fit:\n{}", bad.len(), bad.join("\n"));
    }
}
