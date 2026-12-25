//! The settings a first start begins with, by the PC: how fast the graphics card is (a short measurement, `crates/probe`) and what a frame of the game costs tell how large the picture can be drawn and how
//! fine. Estimates: one card is known (an RTX 4090), the others are told from it by one kind of work. What isn't set here is at its own default, and the player changes any of it in the game or the
//! launcher. (After another port of the owner's, `config/src/auto.rs`.)

use crate::paths::Paths;
use std::path::Path;

/// What is known of the PC.
#[derive(Clone, Debug, Default)]
pub struct Hardware {
    pub card: String,
    /// PCI vendor id (0x10de NVIDIA, 0x1002 AMD, 0x8086 Intel).
    pub vendor: u32,
    pub discrete: bool,
    pub vram_mib: u64,
    /// `probe::Card::step_ms`.
    pub step_ms: Option<f32>,
    /// Logical processors.
    pub threads: usize,
    /// The screen's mode: width, height, refresh rate.
    pub screen: Option<(u32, u32, u32)>,
    /// Whether DLSS, FSR and XeSS are there.
    pub upscalers: [bool; 3],
}

impl Hardware {
    /// With what is known of the card (`probe::card`): the main screen's mode, the processor, the upscalers there are.
    pub fn of(paths: &Paths, card: String, vendor: u32, discrete: bool, vram_mib: u64, step_ms: Option<f32>) -> Hardware {
        let main = crate::display::monitors().into_iter().find(|m| m.primary).and_then(|m| crate::display::current_mode(&m.device));
        Hardware {
            card,
            vendor,
            discrete,
            vram_mib,
            step_ms,
            threads: std::thread::available_parallelism().map_or(0, |n| n.get()),
            screen: main.map(|m| (m.w, m.h, m.hz)),
            upscalers: upscalers(&paths.upscalers(), vendor),
        }
    }
}

/// Whether what DLSS, FSR and XeSS need is in this folder (and the card one DLSS works with).
pub fn upscalers(folder: &Path, vendor: u32) -> [bool; 3] {
    let there = |l: &[&str]| l.iter().all(|n| folder.join(n).is_file());
    [vendor == 0x10de && there(&["nvngx_dlss.dll"]), there(&["amd_fidelityfx_loader_vk.dll", "amd_fidelityfx_upscaler_vk.dll"]), there(&["libxess.dll"])]
}

/// The first settings file, with what suits the PC. What was chosen, for the log; None: there is a file by now, which stays as it is. `reset`: there is one with what a reset leaves as it was, and this goes
/// into it.
pub fn begin(paths: &Paths, h: &Hardware, reset: bool) -> std::io::Result<Option<String>> {
    use std::io::Write;
    let (l, line) = choose(h);
    let f = paths.settings_file();
    let mut s = if reset { crate::settings::Settings::read(&f)? } else { Default::default() };
    l.iter().for_each(|(id, o)| s.set(id, *o as f32));
    if reset {
        return s.write(&f).map(|_| Some(line));
    }
    if let Some(d) = f.parent() {
        std::fs::create_dir_all(d)?;
    }
    match std::fs::OpenOptions::new().write(true).create_new(true).open(&f) {
        Ok(mut o) => o.write_all(s.text().as_bytes()).map(|_| Some(line)),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(None),
        Err(e) => Err(e),
    }
}

/// The step on the card the frames below were measured with.
const STEP: f32 = 0.17;
/// A frame of the game in 1-1's courtyard on that card, drawn at so many million points: milliseconds. (6.3 at 1440 lines on a free PC; the others by how much more or less they took beside other
/// programs, the least of many, run 20261225-051708.)
const FRAMES: [(f32, f32); 4] = [(0.92, 3.9), (2.07, 4.9), (3.69, 6.3), (8.29, 10.7)];
/// What a frame there may take, for 60 a second also where more goes on; and with room for finer textures.
const GOAL: f32 = 13.5;
const FAST: f32 = 9.0;

/// Milliseconds a frame of so many million points takes on a card `slower` times as slow as that one.
fn frame_ms(points: f32, slower: f32) -> f32 {
    let i = FRAMES.iter().position(|f| points <= f.0).unwrap_or(FRAMES.len() - 1).max(1);
    let ((x0, y0), (x1, y1)) = (FRAMES[i - 1], FRAMES[i]);
    (y0 + (points - x0) * (y1 - y0) / (x1 - x0)).max(1.5) * slower
}

/// How many times as slow as that card. (Not measured: by its memory and kind.)
fn slower(h: &Hardware) -> f32 {
    match h.step_ms {
        Some(ms) if ms > 0.0 => (ms / STEP).max(0.3),
        _ if !h.discrete => 20.0,
        _ if h.vram_mib < 3500 => 10.0,
        _ if h.vram_mib < 7500 => 6.0,
        _ => 3.0,
    }
}

/// The settings that aren't at their defaults (the ids of `table`, the option), and a line for the log.
pub fn choose(h: &Hardware) -> (Vec<(&'static str, u32)>, String) {
    let slow = slower(h);
    let (w, lines, hz) = h.screen.unwrap_or((1920, 1080, 60));
    let points = (w * lines) as f32 / 1e6;
    let whole = frame_ms(points, slow);
    // (The whole screen, without taking it for the game alone.)
    let mut v: Vec<(&'static str, u32)> = vec![("WindowMode", 1)];
    // As large as the screen where the card can: else smaller, and brought up to it (which costs, too: by the screen's points).
    let by = [(2u32, h.upscalers[0]), (4, h.upscalers[2] && h.vendor == 0x8086), (3, h.upscalers[1]), (4, h.upscalers[2])].into_iter().find(|x| x.1).map(|x| x.0);
    let up = |k: f32| frame_ms(points / (k * k), slow) + 0.12 * points * slow;
    const MODES: [f32; 5] = [1.0, 1.5, 1.72, 2.0, 3.0];
    let mut takes = whole;
    if whole > GOAL {
        match by {
            Some(aa) => {
                let mode = (1..4).find(|&m| up(MODES[m]) <= GOAL).unwrap_or(if up(MODES[3]) > 25.0 { 4 } else { 3 });
                takes = up(MODES[mode]);
                v.extend([("AntiAliasing", aa), ("UpscaleMode", mode as u32)]);
            }
            None => {
                // (By the game's own means: percent of the screen, by the options of Render Scale.)
                let k = (1..=6).rev().find(|&k| frame_ms(points * (crate::table::RENDER_SCALES[k - 1] as f32 / 100.0).powi(2), slow) <= GOAL).unwrap_or(1);
                takes = frame_ms(points * (crate::table::RENDER_SCALES[k - 1] as f32 / 100.0).powi(2), slow);
                v.push(("RenderScale", k as u32));
            }
        }
    } else if lines != 1440 || w * 9 != lines * 16 {
        // (The game's own size is 1440 lines on every screen. As large as this one: sharper on a larger one, and no more work than it can show on a smaller one.)
        v.push(("RenderScale", 6));
    }
    // Finer than on the PS5 where there is room for it, coarser where the picture is brought up from half its size or less.
    if takes <= 6.5 {
        v.extend([("GeometryDetail", 5), ("TextureFiltering", 2)]);
    } else if takes <= FAST {
        v.push(("TextureFiltering", 2));
    } else if takes <= GOAL {
        v.push(("TextureFiltering", 1));
    } else {
        v.extend([("GeometryDetail", 1), ("ShadowDistance", 3)]);
    }
    // (Shadows are the processor's work as well.)
    if h.threads > 0 && h.threads < 8 && !v.iter().any(|x| x.0 == "ShadowDistance") {
        v.push(("ShadowDistance", 2));
    }
    // As many as the screen shows. (Where the game makes fewer, the pictures between them fill it evenly; a limit of 60 would hold those back, too.)
    if hz > 65 {
        v.push(("FrameLimit", 7));
    }
    let speed = h.step_ms.map_or("its speed not measured".to_string(), |s| format!("a step of work in {s:.2} ms, {slow:.1} times an RTX 4090's"));
    let said = v.iter().map(|(k, o)| format!("{k} {o}")).collect::<Vec<_>>().join(", ");
    let line = format!(
        "{} ({}, {} MiB, {speed}), {} logical processors, a screen of {w}x{lines} at {hz} Hz: about {takes:.0} ms a frame on the card in a heavy place, {}",
        h.card,
        if h.discrete { "a card of its own" } else { "in the processor" },
        h.vram_mib,
        h.threads,
        said
    );
    (v, line)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pc(slow: f32, vendor: u32, screen: (u32, u32, u32), upscalers: [bool; 3]) -> Hardware {
        Hardware { card: "a card".into(), vendor, discrete: slow < 15.0, vram_mib: 8192, step_ms: Some(STEP * slow), threads: 12, screen: Some(screen), upscalers }
    }
    fn of(v: &[(&'static str, u32)], id: &str) -> Option<u32> {
        v.iter().find(|x| x.0 == id).map(|x| x.1)
    }

    #[test]
    fn as_large_as_the_card_can() {
        // The fastest: as large as the screen, finer than the PS5, as often as the screen shows.
        let (v, _) = choose(&pc(1.0, 0x10de, (2560, 1440, 165), [true; 3]));
        assert_eq!((of(&v, "AntiAliasing"), of(&v, "RenderScale"), of(&v, "GeometryDetail"), of(&v, "FrameLimit")), (None, None, Some(5), Some(7)));
        // Well slower at 1080p: the screen's own size.
        let (v, _) = choose(&pc(2.7, 0x10de, (1920, 1080, 144), [false, true, true]));
        assert_eq!((of(&v, "AntiAliasing"), of(&v, "RenderScale"), of(&v, "FrameLimit")), (None, Some(6), Some(7)));
        // Slower ones draw smaller, each with what it has to bring the picture up.
        let (v, _) = choose(&pc(3.5, 0x10de, (2560, 1440, 60), [true; 3]));
        assert!(of(&v, "AntiAliasing") == Some(2) && of(&v, "UpscaleMode").is_some_and(|m| m >= 1));
        assert_eq!(of(&choose(&pc(3.5, 0x1002, (2560, 1440, 60), [false, true, true])).0, "AntiAliasing"), Some(3));
        assert_eq!(of(&choose(&pc(8.0, 0x8086, (1920, 1080, 60), [false, true, true])).0, "AntiAliasing"), Some(4));
        // Without any, the game's own way; the slowest from as few lines as there are.
        let (v, _) = choose(&pc(4.0, 0x1002, (1920, 1080, 60), [false; 3]));
        assert!(of(&v, "AntiAliasing").is_none() && of(&v, "RenderScale").is_some_and(|k| (1..6).contains(&k)));
        let (v, s) = choose(&pc(20.0, 0x1002, (1920, 1080, 60), [false, true, true]));
        assert!(of(&v, "UpscaleMode") == Some(4) && of(&v, "GeometryDetail") == Some(1) && s.contains("in the processor"));
    }

    /// Whatever the PC, only what the settings know: each option is one of the setting's own.
    #[test]
    fn only_options_there_are() {
        for slow in [0.3, 1.0, 2.0, 3.0, 5.0, 9.0, 30.0] {
            for screen in [(1280, 800, 60), (1920, 1080, 144), (3440, 1440, 100), (3840, 2160, 120), (5120, 1440, 240)] {
                for up in [[false; 3], [true; 3], [false, true, false]] {
                    for (id, o) in choose(&pc(slow, 0x1002, screen, up)).0 {
                        let d = crate::table::def(id).unwrap_or_else(|| panic!("{id}"));
                        let n = match d.kind {
                            crate::table::Kind::Choice(l, _) => l.len() as u32,
                            crate::table::Kind::AntiAliasing => crate::table::AA.len() as u32,
                            _ => 0,
                        };
                        assert!(o < n, "{id} {o}");
                    }
                }
            }
        }
        assert!(choose(&Hardware::default()).1.contains("not measured"));
        assert_eq!(of(&choose(&pc(1.0, 0x10de, (2560, 1440, 60), [true; 3])).0, "FrameLimit"), None);
    }
}
