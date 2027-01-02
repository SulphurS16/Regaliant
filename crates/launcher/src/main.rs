//! regaliant-launcher: sets up and starts Regaliant, the Demon's Souls PC port, for players. The player's own copy of the game and what may be wrong with it, every PC setting, keys and buttons,
//! saves and their backups, updates, links, and help when the game ended other than it should. A plain window drawn by the processor, so that it opens where the game itself can't; mouse,
//! keyboard or controller each do for all of it. (Laid out, and in large parts made, as the launcher of the owner's other ports: docs/PROVENANCE.md.)
//!
//!   regaliant-launcher                     the window
//!   regaliant-launcher --play              the same, as if Play had been pressed (the game's program opens it so when it was started by itself and isn't prepared yet)
//!   regaliant-launcher --fetch-dlss        without a window: fetches NVIDIA's files for DLSS, for the game's own page (`dlss::for_the_game`)
//!   regaliant-launcher --after-update PID  the same, started by an update: the launcher of that process waits until the window is there
//!   regaliant-launcher --script FILE       for tests, without a window: see `script`
//!
//! `DS_WINDOW_BEHIND=1` (tests on a PC somebody is using, as the game's): the window stays behind all others, and nobody's controllers are read. `DS_LAUNCHER_ENDS=<seconds>`: it closes by
//! itself. `DS_LANGUAGE=<name of the game's text file>`: its language.

#![cfg_attr(windows, windows_subsystem = "windows")]

mod app;
mod cachemove;
mod carry;
mod dlss;
mod ended;
mod font;
mod game;
mod http;
mod icon;
mod log;
mod saves;
mod shaders;
mod shortcuts;
mod sys;
mod ui;
mod uninstall;
mod update;
mod work;
mod zip;

use app::{Act, App};
use dsconfig::bindings::{self, Input as Given};
use dsconfig::paths::Paths;
use dsconfig::words::t;
use font::Words;
use letters::paper::Paper;
use sdl::pads::{Pads, State, button};
use sdl::window::{Event, Options, Pick, Window, keys};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use ui::{Input, Key, Stay, Ui};
use work::{For, Told, Work};

pub const TITLE: &str = "Regaliant";
/// The release version (the workspace's, this package's own; `build.rs`).
pub const VERSION: &str = env!("LAUNCHER_VERSION");
/// The window's size, in ninety-sixths of an inch.
const SIZE: (f32, f32) = (780.0, 600.0);
/// What Windows calls the class of the launcher's window: every version's, so that they find each other.
const CLASS: &str = "regaliant_launcher";

fn main() {
    let own = std::env::current_exe().unwrap_or_default();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let after = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
    if let Some(file) = after("--script") {
        return script(own, Path::new(file));
    }
    if args.iter().any(|a| a == "--fetch-dlss") {
        return dlss::for_the_game(&Paths::current());
    }
    let quiet = std::env::var("DS_WINDOW_BEHIND").is_ok_and(|v| v.trim() == "1");
    let update = after("--after-update").and_then(|p| p.parse().ok());
    // (One launcher at a time: a second start brings the first one to the front. One that an update started comes up beside the one that started it.)
    if update.is_none() && !quiet && sys::show_other(CLASS) {
        return;
    }
    // (What a version unzipped into a new folder takes over from the one before it, before anything of its own is written.)
    let (paths, carried) = carry::here(Paths::current(), update.is_some());
    dsconfig::words::speak(dsconfig::words::reader(&paths));
    match window(&own, &paths, carried, quiet, update, args.iter().any(|a| a == "--play")) {
        Ok(true) => update::start_again(&paths),
        Ok(false) => {}
        Err(e) => {
            log::log(&paths, &format!("no window: {e}"));
            if !quiet {
                tell_without_window(&t("The launcher can't open its window. Unzip the whole download again."));
            }
            std::process::exit(1);
        }
    }
}

/// A box of the system's own, for when the launcher has no window.
fn tell_without_window(text: &str) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::UI::WindowsAndMessaging::{MB_ICONERROR, MB_OK, MessageBoxW};
        // SAFETY: two texts ending in 0, no window.
        unsafe { MessageBoxW(std::ptr::null_mut(), sys::wide(text).as_ptr(), sys::wide(TITLE).as_ptr(), MB_ICONERROR | MB_OK) };
    }
    #[cfg(not(windows))]
    if !sdl::get().is_some_and(|s| s.say(TITLE, text, true)) {
        eprintln!("{text}");
    }
}

/// The window's frame is as light as what is in it, whatever the system's own colours are.
fn light_frame(w: &Window) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Graphics::Dwm::{DWMWA_USE_IMMERSIVE_DARK_MODE, DwmSetWindowAttribute};
        let dark = 0i32;
        // SAFETY: the program's own window; a number as large as it is said to be.
        unsafe { DwmSetWindowAttribute(w.raw() as _, DWMWA_USE_IMMERSIVE_DARK_MODE as u32, &dark as *const i32 as *const _, 4) };
    }
    #[cfg(not(windows))]
    let _ = w;
}

/// Shows the window behind all others, for tests on a PC somebody is using.
fn show_behind(w: &Window) {
    w.show();
    #[cfg(windows)]
    {
        use windows_sys::Win32::UI::WindowsAndMessaging::{HWND_BOTTOM, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SetWindowPos};
        // SAFETY: the program's own window, on its thread.
        unsafe { SetWindowPos(w.raw() as _, HWND_BOTTOM, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE) };
    }
}

/// What a key is to the game: a letter or digit by what it types on this keyboard, any other by where it sits (USB's numbers, which SDL gives). None: one the game has no name for.
fn game_key(key: u16, letter: Option<char>) -> Option<u8> {
    if let (4..=39, Some(c)) = (key, letter) {
        return Some(c.to_ascii_uppercase() as u8);
    }
    Some(match key {
        keys::ENTER | keys::ENTER2 => 0x0D,
        keys::ESCAPE => 0x1B,
        keys::BACKSPACE => 0x08,
        keys::TAB => 0x09,
        keys::SPACE => 0x20,
        57 => 0x14,
        58..=69 => 0x70 + (key - 58) as u8,
        73 => 0x2D,
        keys::HOME => 0x24,
        75 => 0x21,
        keys::DELETE => 0x2E,
        keys::END => 0x23,
        78 => 0x22,
        keys::RIGHT => 0x27,
        keys::LEFT => 0x25,
        keys::DOWN => 0x28,
        keys::UP => 0x26,
        // (The number block, then the keys that carry other signs on other keyboards: by where they sit.)
        84..=87 => [0x6F, 0x6A, 0x6D, 0x6B][key as usize - 84],
        89..=97 => 0x61 + (key - 89) as u8,
        98 => 0x60,
        99 => 0x6E,
        45..=54 => return bindings::at_place([0x0C, 0x0D, 0x1A, 0x1B, 0x2B, 0x2B, 0x27, 0x28, 0x29, 0x33][key as usize - 45]),
        55 => return bindings::at_place(0x34),
        56 => return bindings::at_place(0x35),
        100 => return bindings::at_place(0x56),
        _ => return None,
    })
}

/// Waits for the input an action is to have, as the game's own page does.
#[derive(Default)]
struct Catch {
    /// Shift, Ctrl and Alt held, and one of them (its own side) pressed and nothing after it.
    mods: [bool; 3],
    alone: Option<u8>,
    /// What the controller held when it began.
    held: Option<(u32, [bool; 2])>,
}
impl Catch {
    fn with(&self, i: Given) -> (Given, u8) {
        (i, [bindings::SHIFT, bindings::CTRL, bindings::ALT].iter().zip(self.mods).filter(|m| m.1).fold(0, |a, m| a | m.0))
    }
    /// A key's way down or up. Some: that is it (None in it: left as it was).
    fn key(&mut self, key: u16, letter: Option<char>, down: bool, again: bool) -> Option<Option<(Given, u8)>> {
        const MODS: [[(u16, u8); 2]; 3] = [[(225, 0xA0), (229, 0xA1)], [(224, 0xA2), (228, 0xA3)], [(226, 0xA4), (230, 0xA5)]];
        if let Some((i, vk)) = MODS.iter().enumerate().find_map(|(i, m)| m.iter().find(|s| s.0 == key).map(|s| (i, s.1))) {
            self.mods[i] = down;
            if down {
                self.alone = Some(vk);
                return None;
            }
            return self.alone.take().map(|vk| Some((Given::Key(vk), 0)));
        }
        if !down || again {
            return None;
        }
        self.alone = None;
        if key == keys::ESCAPE {
            return Some(None);
        }
        game_key(key, letter).map(|k| Some(self.with(Given::Key(k))))
    }
    /// The controller's button that is new, by its place in the game's list.
    fn pad(&mut self, s: &State) -> Option<usize> {
        let now = (s.buttons, s.triggers.map(|t| t > 16000));
        let Some(held) = self.held else {
            self.held = Some(now);
            return None;
        };
        // (In the order of `bindings::PAD_BUTTONS`, the triggers in their places.)
        const BITS: [u32; 16] = [button::A, button::B, button::X, button::Y, button::LB, button::RB, 0, 0, button::LS, button::RS, button::BACK | button::TOUCHPAD, button::START, button::UP, button::DOWN, button::LEFT, button::RIGHT];
        let new = now.0 & !held.0;
        let hit = BITS.iter().position(|b| new & b != 0).or_else(|| (0..2).find(|&i| now.1[i] && !held.1[i]).map(|i| 6 + i));
        self.held = Some((held.0 & now.0, [held.1[0] && now.1[0], held.1[1] && now.1[1]]));
        hit
    }
}

/// The launcher's window, until it is closed. Whether the launcher that is in place now is to be started again.
fn window(own: &Path, paths: &Paths, carried: carry::Carried, quiet: bool, update: Option<u32>, play: bool) -> Result<bool, String> {
    let beside = own.parent().map(Path::to_path_buf).unwrap_or_default();
    let mut folders = vec![beside.clone()];
    folders.extend(paths.root.iter().map(|d| d.join("local-data").join("sdl3").join("out")));
    let s = sdl::load(&folders)?;
    s.class(CLASS);
    s.hint("SDL_VIDEO_ALLOW_SCREENSAVER", "1");
    let w = Window::open(s, &Options { title: &format!("{TITLE} {VERSION}"), size: (SIZE.0 as u32, SIZE.1 as u32), quiet, on_top: false, plain: true }, |_, _| {})?;
    // (Never larger than the screen.)
    let fitting = |k: f32| {
        let most = s.displays().iter().find(|d| d.id == w.display()).map_or((1920, 1080), |d| d.size);
        k.min(most.0 as f32 * 0.95 / SIZE.0).min(most.1 as f32 * 0.88 / SIZE.1).max(0.7)
    };
    let mut k = fitting(w.scale());
    let sized = |k: f32, first: bool| {
        w.at_least((SIZE.0 * k) as u32, (SIZE.1 * k) as u32);
        w.resize((SIZE.0 * k) as u32, (SIZE.1 * k) as u32, first);
    };
    sized(k, true);
    #[cfg(not(windows))]
    if let Some((px, n)) = icon::picture() {
        w.icon(&px, n, n);
    }
    light_frame(&w);
    let waker = w.waker();
    bindings::know_keyboard();
    let mut app = App::new(paths.clone(), carried, own.to_path_buf(), Work::new(Arc::new(move || waker.wake())));
    if play {
        app.to_play();
    }
    let mut pads = if quiet { None } else { Pads::start(s, true, None).ok() };
    let mut spoken = dsconfig::words::spoken();
    let mut fonts = font::best(spoken);
    let mut paper = Paper::new(1, 1);
    let mut stay = Stay::default();
    let (mut pointer, mut held, mut shown, mut hidden, mut writing) = (None, false, false, false, false);
    // Since when the window is to go: once the game's is in front. (Gone before that, another program's would be, and the game's comes up behind it.)
    let mut leaves = None::<Instant>;
    let (mut catch, mut shift, mut ctrl) = (None::<Catch>, false, false);
    let mut before = State::default();
    // When a direction held on a controller goes on.
    let mut goes = Instant::now();
    let mut dirty = true;
    // (A test's window closes by itself.)
    let ends = std::env::var("DS_LAUNCHER_ENDS").ok().and_then(|v| v.parse().ok()).map(|s| Instant::now() + Duration::from_secs_f32(s));
    loop {
        if ends.is_some_and(|e| Instant::now() > e) {
            return Ok(false);
        }
        let mut inputs = Vec::new();
        let mut next = w.next(if dirty { 0 } else if hidden { 500 } else if pads.as_ref().is_some_and(|p| p.each().next().is_some()) { 16 } else { 250 });
        while let Some(e) = next {
            dirty = true;
            let mut i = Input::default();
            match e {
                Event::Close => {
                    if app.closing() {
                        return Ok(false);
                    }
                }
                Event::Key { key, down, again } if catch.is_some() => {
                    if let Some(c) = catch.as_mut().and_then(|c| c.key(key, s.letter(key), down, again)) {
                        app.caught(c);
                        catch = None;
                    }
                }
                Event::Key { key, down, .. } if matches!(key, 224 | 225 | 228 | 229) => *(if matches!(key, 225 | 229) { &mut shift } else { &mut ctrl }) = down,
                Event::Key { key, down: true, .. } => {
                    i.key = match key {
                        keys::ENTER | keys::ENTER2 => Some(Key::Ok),
                        keys::SPACE if !stay.writing() => Some(Key::Ok),
                        keys::ESCAPE => Some(Key::Back),
                        keys::BACKSPACE => Some(Key::Erase),
                        keys::UP => Some(Key::Up),
                        keys::DOWN => Some(Key::Down),
                        keys::LEFT => Some(Key::Left),
                        keys::RIGHT => Some(Key::Right),
                        keys::TAB if ctrl => Some(if shift { Key::PreviousTab } else { Key::NextTab }),
                        keys::TAB => Some(if shift { Key::Previous } else { Key::Next }),
                        75 => Some(Key::PreviousTab),
                        78 => Some(Key::NextTab),
                        // (Ctrl and V.)
                        25 if ctrl && stay.writing() => {
                            i.text = s.clipboard();
                            None
                        }
                        _ => None,
                    }
                }
                Event::Text(t) => i.text = t,
                Event::Pointer { x, y } => (pointer, i.moved) = (Some((x / k, y / k)), true),
                Event::Button { button, down: true, .. } if catch.is_some() => {
                    // (A controller's button is waited for: a click leaves everything as it was, as Escape does.)
                    let c = catch.take().unwrap();
                    app.caught((app.catching() == Some(false)).then(|| c.with(Given::Mouse(match button { 2 => 2, 3 => 1, b => b.clamp(1, 5) - 1 }))));
                }
                Event::Button { button: 1, down, x, y } => {
                    (pointer, held, i.click) = (Some((x / k, y / k)), down, down);
                }
                Event::Wheel { y, .. } if catch.is_some() => {
                    if y != 0 && app.catching() == Some(false) {
                        let c = catch.take().unwrap();
                        app.caught(Some(c.with(if y > 0 { Given::WheelUp } else { Given::WheelDown })));
                    }
                }
                Event::Wheel { y, .. } => i.wheel = y as f32,
                Event::Displays => {
                    app.screens();
                    let now = fitting(w.scale());
                    if now != k {
                        k = now;
                        sized(k, false);
                    }
                }
                // (The game may have changed its settings meanwhile.)
                Event::Focus(true) => {
                    app.read_again();
                    light_frame(&w);
                }
                Event::Focus(false) => {
                    (shift, ctrl) = (false, false);
                    if leaves.take().is_some() {
                        hidden = true;
                        w.hide();
                    }
                }
                // (Another start of the launcher has shown it.)
                Event::Shown => hidden = false,
                _ => {}
            }
            inputs.push(i);
            next = w.next(0);
        }
        if let Some(p) = pads.as_mut().filter(|_| !hidden) {
            p.poll();
            let mut now = State::default();
            for (_, st) in p.each() {
                now.buttons |= st.buttons;
                for (a, b) in now.sticks.iter_mut().zip(st.sticks) {
                    if b.unsigned_abs() > a.unsigned_abs() { *a = b }
                }
                for (a, b) in now.triggers.iter_mut().zip(st.triggers) {
                    *a = (*a).max(b);
                }
            }
            if let Some(c) = catch.as_mut() {
                if app.catching() == Some(true) && let Some(b) = c.pad(&now) {
                    app.caught_button(b);
                    catch = None;
                    dirty = true;
                }
            } else {
                let far = 18000;
                for (n, b) in [(1, button::DOWN), (0, button::RIGHT)] {
                    if now.sticks[n] > far { now.buttons |= b }
                }
                for (n, b) in [(1, button::UP), (0, button::LEFT)] {
                    if now.sticks[n] < -far { now.buttons |= b }
                }
                let new = now.buttons & !before.buttons;
                let ways = [(button::UP, Key::Up), (button::DOWN, Key::Down), (button::LEFT, Key::Left), (button::RIGHT, Key::Right)];
                let goes_on = now.buttons & ways.iter().fold(0, |m, w| m | w.0) != 0 && Instant::now() >= goes;
                if new != 0 {
                    goes = Instant::now() + Duration::from_millis(400);
                } else if goes_on {
                    goes = Instant::now() + Duration::from_millis(90);
                }
                for (b, key) in ways.into_iter().chain([(button::A, Key::Ok), (button::START, Key::Ok), (button::B, Key::Back), (button::LB, Key::PreviousTab), (button::RB, Key::NextTab)]) {
                    if new & b != 0 || goes_on && ways.iter().any(|w| w.0 == b) && now.buttons & b != 0 {
                        inputs.push(Input { key: Some(key), ..Input::default() });
                        dirty = true;
                    }
                }
            }
            before = now;
        }
        while let Some(t) = app.work.next() {
            app.told(t);
            dirty = true;
        }
        dirty |= app.busy();
        // (Another language may need other letters.)
        if dsconfig::words::spoken() != spoken {
            spoken = dsconfig::words::spoken();
            fonts = font::best(spoken);
        }
        if leaves.is_some_and(|l| l.elapsed() > Duration::from_secs(10)) {
            (leaves, hidden) = (None, true);
            w.hide();
        }
        if !dirty && !hidden {
            continue;
        }
        // (Each input has a picture of its own: what one of them opens, the next one is for.)
        if inputs.is_empty() {
            inputs.push(Input::default());
        }
        if !hidden {
            let (pw, ph) = w.pixels();
            for mut i in inputs {
                (i.pointer, i.held) = (pointer, held);
                dirty = picture(&mut app, &mut paper, &*fonts, (pw, ph), k, i, &mut stay);
            }
            if pw > 0 && ph > 0 {
                w.picture(&paper.pixels, pw, ph);
            }
            if app.catching().is_some() && catch.is_none() {
                catch = Some(Catch::default());
            }
            if stay.writing() != writing {
                writing = !writing;
                w.text(writing.then_some((0, 0, 10, 10)));
            }
        }
        if !std::mem::replace(&mut shown, true) {
            if quiet { show_behind(&w) } else { w.show() }
            light_frame(&w);
            // (Shown it wants its picture once more.)
            dirty = true;
            if let Some(pid) = update {
                update::say_up(app.paths(), pid);
                app.updated();
            }
        }
        for a in std::mem::take(&mut app.acts) {
            match a {
                Act::Close => return Ok(false),
                Act::StartAgain => {
                    // (Its window is gone first: the one that is started looks for one that is open.)
                    w.close();
                    return Ok(true);
                }
                // (A test's window is never in front.)
                Act::Hide if quiet => {
                    hidden = true;
                    w.hide();
                }
                Act::Hide => leaves = Some(Instant::now()),
                Act::Show if leaves.take().is_some() && !hidden => {}
                Act::Show if hidden => {
                    (hidden, dirty) = (false, true);
                    if quiet { show_behind(&w) } else { w.raise() }
                }
                Act::Show => {}
                Act::Open(to) => {
                    s.open(&to);
                }
                Act::Pick(what, from) => {
                    let tell = app.work.tell.clone();
                    let how = match what { For::Archive => Pick::File("zar"), For::Compress => Pick::Save("zar"), _ => Pick::Folder };
                    w.pick(how, from.as_deref(), move |p| tell.tell(Told::Picked(what, p)));
                }
            }
        }
    }
}

/// One picture of the window, after one input. Whether another has to follow.
fn picture(app: &mut App, paper: &mut Paper, fonts: &dyn Words, (w, h): (u32, u32), k: f32, i: Input, stay: &mut Stay) -> bool {
    if (paper.width, paper.height) != (w.max(1), h.max(1)) {
        *paper = Paper::new(w.max(1), h.max(1));
    }
    let again = app.draw(Ui::new(paper, fonts, k, i, stay));
    let turned = std::mem::take(&mut app.turned);
    if turned {
        stay.turn();
    }
    again || turned
}

/// The same without a window, by a file's lines, for tests: `size W H SCALE`, `at X Y`, `click X Y`, `wheel N`, `key NAME`, `text ...`, `page NAME`, `catch KEY` (an input given to the action that
/// waits: `Shift+Mouse1`, `PadY`, `none`), `picked game|archive|compress|unpack|import|cache|saves PATH`, `wait MS [NAME...]` (what comes until then, or until one of these came), `ended CODE`, `value SETTING`,
/// `said`, `updated` (as after an update), `close` (the window's own cross), `shot FILE`. What it finds goes to `FILE.out`; a launcher that is to start again does so at the end. (`DS_LANGUAGE`: the language; the folder is the launcher's own, as ever.)
fn script(own: PathBuf, file: &Path) {
    let text = files::read_text(file).ok().flatten().unwrap_or_default();
    let (paths, carried) = carry::here(Paths::current(), false);
    dsconfig::words::speak(dsconfig::words::reader(&paths));
    let mut app = App::new(paths, carried, own, Work::new(Arc::new(|| {})));
    let fonts = font::best(dsconfig::words::spoken());
    let (mut paper, mut stay) = (Paper::new(1, 1), Stay::default());
    let (mut size, mut k, mut pointer) = ((SIZE.0 as u32, SIZE.1 as u32), 1.0f32, None);
    let (mut out, mut starts_again) = (String::new(), false);
    for l in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let (what, rest) = l.split_once(' ').unwrap_or((l, ""));
        let n: Vec<f32> = rest.split_whitespace().filter_map(|v| v.parse().ok()).collect();
        let mut i = Input::default();
        match what {
            "size" if n.len() == 3 => (size, k) = (((n[0] * n[2]) as u32, (n[1] * n[2]) as u32), n[2]),
            "at" | "click" if n.len() == 2 => (pointer, i.moved, i.click) = (Some((n[0], n[1])), true, what == "click"),
            "wheel" => i.wheel = n.first().copied().unwrap_or(1.0),
            "key" => {
                i.key = Some(match rest { "up" => Key::Up, "down" => Key::Down, "left" => Key::Left, "right" => Key::Right, "ok" => Key::Ok, "back" => Key::Back, "next" => Key::Next, "previous" => Key::Previous, "tab" => Key::NextTab, _ => Key::Erase });
            }
            "text" => i.text = rest.to_string(),
            "page" => app.turn_to(rest),
            "catch" => match bindings::PAD_BUTTONS.iter().position(|b| b.0 == rest) {
                Some(b) => app.caught_button(b),
                None => app.caught(bindings::input(rest)),
            },
            "picked" => {
                let (w, p) = rest.split_once(' ').unwrap_or((rest, ""));
                app.told(Told::Picked(match w { "archive" => For::Archive, "compress" => For::Compress, "unpack" => For::Unpack, "import" => For::Import, "cache" => For::Cache, "saves" => For::Saves, _ => For::Game }, Some(p.into())));
            }
            "ended" => app.told(Told::Ended(rest.strip_prefix("0x").map_or_else(|| rest.parse().ok(), |h| u32::from_str_radix(h, 16).ok()).unwrap_or(1))),
            "updated" => app.updated(),
            "close" => out += &format!("closes: {}\n", app.closing()),
            "wait" => {
                let (ms, names) = rest.split_once(' ').unwrap_or((rest, "-"));
                let end = Instant::now() + Duration::from_millis(ms.parse().unwrap_or(1000));
                while let Some(t) = app.work.wait(end.saturating_duration_since(Instant::now()).as_millis() as u64) {
                    let said = format!("{t:?}");
                    if !matches!(t, Told::Far(..) | Told::Preparing(..) | Told::Files(..)) {
                        out += &format!("told: {}\n", said.chars().take(200).collect::<String>());
                    }
                    app.told(t);
                    if names.split(' ').any(|n| said.starts_with(n)) {
                        break;
                    }
                }
            }
            "value" => out += &format!("{rest} = {}\n", app.value(rest)),
            "said" => out += &format!("said: {}\n", app.said()),
            "shot" => {
                // (What came of the line before is seen.)
                while picture(&mut app, &mut paper, &*fonts, size, k, Input { pointer, ..Input::default() }, &mut stay) {}
                let _ = std::fs::write(rest, icon::png(paper.width as usize, &paper.pixels));
                continue;
            }
            o => out += &format!("?? {o}\n"),
        }
        i.pointer = pointer;
        let mut again = picture(&mut app, &mut paper, &*fonts, size, k, i, &mut stay);
        for _ in 0..3 {
            if again {
                again = picture(&mut app, &mut paper, &*fonts, size, k, Input { pointer, ..Input::default() }, &mut stay);
            }
        }
        for a in app.acts.drain(..) {
            starts_again |= a == Act::StartAgain;
            out += &format!("-> {a:?}\n");
        }
    }
    let mut to = file.as_os_str().to_os_string();
    to.push(".out");
    let _ = std::fs::write(to, out);
    if starts_again {
        update::start_again(app.paths());
    }
    sys::end_quiet();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_input_an_action_gets_is_the_games() {
        let mut c = Catch::default();
        let key = |k: u8, m: u8| Some(Some((Given::Key(k), m)));
        assert_eq!(c.key(26, Some('w'), true, false), key(b'W', 0));
        assert_eq!(c.key(225, None, true, false), None);
        assert_eq!(c.key(26, Some('w'), true, false), key(b'W', bindings::SHIFT));
        assert_eq!(c.with(Given::Mouse(0)), (Given::Mouse(0), bindings::SHIFT));
        assert_eq!(c.key(225, None, false, false), None);
        // A key like Shift alone, once it is let go: its own side, as the game takes it.
        assert_eq!((c.key(228, None, true, false), c.key(228, None, false, false)), (None, key(0xA3, 0)));
        assert_eq!(c.key(keys::ESCAPE, None, true, false), Some(None));
        // What a French keyboard types where a US one has Q; keys the game has no name for are waited past.
        assert_eq!((game_key(20, Some('a')), game_key(30, Some('1')), game_key(58, None), game_key(83, None)), (Some(b'A'), Some(b'1'), Some(0x70), None));
        assert_eq!(c.key(83, None, true, false), None);
        // Every key the game's file can hold is one that can be given here, but for Shift, Ctrl and Alt of either side.
        let all: Vec<u8> = (4..=100).filter_map(|k| game_key(k, match k { 4..=29 => Some((b'a' + k as u8 - 4) as char), 30..=38 => Some((b'1' + k as u8 - 30) as char), 39 => Some('0'), _ => None })).chain(0xA0..=0xA5).collect();
        assert!(bindings::keys().filter(|k| !matches!(k, 0x10..=0x12 | 0xDF)).all(|k| all.contains(&k)));
    }

    #[test]
    fn a_controllers_button_has_its_place() {
        // What was held already doesn't count.
        let mut c = Catch::default();
        let s = |b: u32, r: i16| State { buttons: b, triggers: [0, r], ..State::default() };
        assert_eq!((c.pad(&s(button::A, 0)), c.pad(&s(button::A, 0)), c.pad(&s(0, 0))), (None, None, None));
        let name = |c: &mut Catch, s: &State| c.pad(s).map(|i| bindings::PAD_BUTTONS[i].0);
        assert_eq!(name(&mut c, &s(button::A, 0)), Some("PadA"));
        for (b, n) in [(button::START, "PadMenu"), (button::TOUCHPAD, "PadView"), (button::RIGHT, "PadRight"), (button::RS, "PadRS")] {
            let mut c = Catch::default();
            assert_eq!((name(&mut c, &s(0, 0)), name(&mut c, &s(b, 0))), (None, Some(n)));
        }
        let mut c = Catch::default();
        assert_eq!((name(&mut c, &s(0, 0)), name(&mut c, &s(0, 30000))), (None, Some("PadRT")));
    }
}
