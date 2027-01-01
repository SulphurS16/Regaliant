//! The settings a first start begins with where the launcher hasn't been: those that suit this PC (`dsconfig::auto`), picked by this program started once more, with `--first-settings`.
//!
//! Never in the game's own process. How fast the card is gets measured on a Vulkan device of its own (`probe`), and what other programs put into the game's for their overlay takes the last device made
//! there for the one the pictures come from. Until 0.3.2 the measuring came after the renderer's device was made, and its own was gone by the first picture: RivaTuner's overlay (MSI Afterburner brings it)
//! then asked Vulkan about a card of an instance that was no more. For that Vulkan's loader ends the whole program, here 20 seconds after the start, with 0xC0000409 and no word in the log. So there is one
//! device in the game's process, the renderer's, whoever starts it.

use dsconfig::paths::Paths;
use dsconfig::{auto, exit};
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// So long at most is waited for them. (It takes about a second. A driver that doesn't answer keeps nobody from playing: the game begins with the defaults then.)
const MOST: Duration = Duration::from_secs(20);

/// `--first-settings`: picks them, says which, and is done; what the program ends with. (Settings that are there already stay as they are.)
pub fn pick(paths: &Paths) -> u32 {
    let c = probe::card().unwrap_or_default();
    let h = auto::Hardware::of(paths, c.name, c.vendor, c.discrete, c.vram_mib, c.step_ms);
    let (said, code) = match auto::begin(paths, &h, false) {
        Ok(l) => (l.unwrap_or_default(), exit::FINE),
        Err(e) => (e.to_string(), exit::OUTSIDE),
    };
    // (Whoever started it may not listen.)
    let _ = writeln!(std::io::stdout(), "{said}");
    code
}

/// Has them picked, before there is a renderer.
pub fn ask(paths: &Paths) {
    let begun = Instant::now();
    match picked(paths) {
        Ok(l) => l.lines().filter(|l| !l.is_empty()).for_each(|l| crate::info!("pc settings: chosen for this PC: {l}")),
        Err(e) => crate::warn!("pc settings: the first ones couldn't be chosen, {e}"),
    }
    crate::info!("pc settings: the first ones took {:.0} ms", begun.elapsed().as_secs_f64() * 1e3);
}

fn picked(paths: &Paths) -> Result<String, String> {
    once_more(paths, "--first-settings", MOST)
}

/// This program started once more with one argument, for something that doesn't belong into the game's own process: what it says, once it is done. Err: why not, its words with it.
pub fn once_more(paths: &Paths, argument: &str, most: Duration) -> Result<String, String> {
    let told = |e: std::io::Error| e.to_string();
    let mut c = Command::new(std::env::current_exe().map_err(told)?);
    c.arg(argument).current_dir(&paths.exe_dir);
    if let Some(r) = &paths.root {
        c.arg("--root").arg(r);
    }
    // (Vulkan's own words, where somebody asked for them, are for nobody here.)
    let mut child = c.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().map_err(told)?;
    let begun = Instant::now();
    let end = loop {
        match child.try_wait().map_err(told)? {
            Some(s) => break s,
            None if begun.elapsed() < most => std::thread::sleep(Duration::from_millis(5)),
            None => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("no answer in {} s", most.as_secs()));
            }
        }
    };
    let mut said = String::new();
    if let Some(mut o) = child.stdout.take() {
        let _ = o.read_to_string(&mut said);
    }
    if end.success() { Ok(said) } else { Err(format!("{end}: {}", said.trim())) }
}
