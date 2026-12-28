//! The settings a first start begins with, by the PC: how fast the graphics card is (a short measurement, `crates/probe`) and what a frame of the game costs tell how large the picture can be drawn and how
//! fine. Estimates: one card is known (an RTX 4090), the others are told from it by one kind of work. What isn't set here is at its own default, and the player changes any of it in the game or the
//! launcher. (After another port of the owner's, `config/src/auto.rs`.)

use crate::paths::Paths;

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
            upscalers: upscalers(paths, vendor),
        }
    }
}

/// Whether what DLSS, FSR and XeSS need is there (and the card one DLSS works with).
pub fn upscalers(paths: &Paths, vendor: u32) -> [bool; 3] {
    let there = |l: &[&str]| l.iter().all(|n| paths.library(n).is_some());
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
/// What a frame there may take, for 60 a second also where more goes on; and with room for finer shadows and stone.
const GOAL: f32 = 13.5;
const FAST: f32 = 8.0;

/// What of such a frame is work that takes a slower card longer: a part of its own, and one by the points. The rest of a frame on that fast card is the engine's and what lies between one piece of work and
/// the next, and no slower card takes more of it. (Told by the console, which draws the same with the same programs: by its arithmetic a PS5 is an eighth of that card, and has 1440 lines in 16.7 ms.
/// This says 25, half as much again, for whatever a PC does worse. Until 2026-12-26 the whole frame counted as work: 50 ms, and an RTX 2070 would have been given 360 lines. After another port's `auto.rs`.)
const WORK: (f32, f32) = (0.5, 0.59);

/// Milliseconds a frame of so many million points takes on a card `slower` times as slow as that one.
fn frame_ms(points: f32, slower: f32) -> f32 {
    let i = FRAMES.iter().position(|f| points <= f.0).unwrap_or(FRAMES.len() - 1).max(1);
    let ((x0, y0), (x1, y1)) = (FRAMES[i - 1], FRAMES[i]);
    (y0 + (points - x0) * (y1 - y0) / (x1 - x0)).max(1.5) + (slower - 1.0) * (WORK.0 + WORK.1 * points)
}
/// Milliseconds it takes to bring a picture up to so many million points (on that card some 0.4 to 0.7 for 2560x1440, by the maker).
fn upscaled_ms(points: f32, slower: f32) -> f32 {
    0.3 + 0.035 * points * slower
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
    let takes = |percent: u32| {
        let k = 100.0 / crate::table::factor(percent) as f32;
        frame_ms(points * k * k, slow) + if percent < 100 { upscaled_ms(points, slow) } else { 0.0 }
    };
    // As large as the screen where the card can: else smaller, and brought up to it.
    let upscaler = [(2u32, h.upscalers[0]), (4, h.upscalers[2] && h.vendor == 0x8086), (3, h.upscalers[1]), (4, h.upscalers[2])].into_iter().find(|x| x.1).map(|x| x.0);
    let scales: &[u32] = if upscaler.is_some() { &[100, 67, 58, 50] } else { &[100, 90, 80, 70, 60, 50] };
    let scale = scales.iter().copied().find(|&s| takes(s) <= GOAL).unwrap_or(if takes(50) > 25.0 { 33 } else { 50 });
    let frame = takes(scale);
    let mut v: Vec<(&'static str, u32)> = match upscaler.filter(|_| scale < 100) {
        Some(maker) => vec![("Upscaling", maker), ("UpscalingQuality", crate::table::QUALITIES.iter().position(|q| *q == scale).unwrap_or(1) as u32)],
        None => vec![("Upscaling", 0), ("Scale", scale)],
    };
    // Finer than on the PS5 where there is room for it, coarser where the picture is brought up from half its size or less.
    let preset = if frame <= FAST && scale >= 100 { 3 } else if frame <= GOAL { crate::table::PRESET_DEFAULT } else { 1 };
    v.extend(crate::table::PRESETS[preset as usize - 1].iter().filter(|x| x.1 as f32 != crate::settings::first(x.0)));
    if preset == crate::table::PRESET_DEFAULT && frame <= FAST + 3.0 {
        v.push(("TextureFiltering", 2));
    }
    // (Shadows are the processor's work as well.)
    if h.threads > 0 && h.threads < 8 && !v.iter().any(|x| x.0 == "ShadowDistance") {
        v.push(("ShadowDistance", 1));
    }
    let speed = h.step_ms.map_or("its speed not measured".to_string(), |s| format!("a step of work in {s:.2} ms, {slow:.1} times an RTX 4090's"));
    let said = v.iter().map(|(k, o)| format!("{k} {o}")).collect::<Vec<_>>().join(", ");
    let line = format!(
        "{} ({}, {} MiB, {speed}), {} logical processors, a screen of {w}x{lines} at {hz} Hz: about {frame:.0} ms a frame in a heavy place, {}",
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
        // The fastest: as large as the screen, finer than the PS5.
        let (v, _) = choose(&pc(1.0, 0x10de, (2560, 1440, 165), [true; 3]));
        assert_eq!((of(&v, "Upscaling"), of(&v, "Scale"), of(&v, "GeometryDetail"), of(&v, "ShadowQuality")), (Some(0), Some(100), Some(4), Some(2)));
        // An RTX 3070 or a PS5's own card at 1440 and 1080 lines: whole, or little less.
        let (v, _) = choose(&pc(4.0, 0x10de, (2560, 1440, 144), [true; 3]));
        assert!(of(&v, "Upscaling") == Some(0) || of(&v, "Upscaling") == Some(2) && of(&v, "UpscalingQuality") == Some(1), "{v:?}");
        let (v, _) = choose(&pc(4.0, 0x10de, (1920, 1080, 144), [false, true, true]));
        assert_eq!((of(&v, "Upscaling"), of(&v, "Scale"), of(&v, "ShadowDistance")), (Some(0), Some(100), None));
        // Slower ones draw smaller, each with what it has to bring the picture up.
        let (v, _) = choose(&pc(8.0, 0x10de, (2560, 1440, 60), [true; 3]));
        assert!(of(&v, "Upscaling") == Some(2) && of(&v, "UpscalingQuality").is_some_and(|q| (1..=3).contains(&q)) && of(&v, "Scale").is_none(), "{v:?}");
        assert_eq!(of(&choose(&pc(8.0, 0x1002, (2560, 1440, 60), [false, true, true])).0, "Upscaling"), Some(3));
        assert_eq!(of(&choose(&pc(9.0, 0x8086, (1920, 1080, 60), [false, true, true])).0, "Upscaling"), Some(4));
        // Without any, the game's own way; the slowest from as few lines as there are.
        let (v, _) = choose(&pc(8.0, 0x1002, (1920, 1080, 60), [false; 3]));
        assert!(of(&v, "Upscaling") == Some(0) && of(&v, "Scale").is_some_and(|s| s < 100));
        let (v, s) = choose(&pc(40.0, 0x1002, (1920, 1080, 60), [false, true, true]));
        assert!(of(&v, "UpscalingQuality") == Some(4) && of(&v, "GeometryDetail") == Some(1) && s.contains("in the processor"), "{v:?}");
    }

    /// Whatever the PC, only what the settings know: each option is one of the setting's own.
    #[test]
    fn only_options_there_are() {
        for slow in [0.3, 1.0, 2.0, 3.0, 5.0, 9.0, 30.0] {
            for screen in [(1280, 800, 60), (1920, 1080, 144), (3440, 1440, 100), (3840, 2160, 120), (5120, 1440, 240)] {
                for up in [[false; 3], [true; 3], [false, true, false]] {
                    for (id, o) in choose(&pc(slow, 0x1002, screen, up)).0 {
                        let d = crate::table::def(id).unwrap_or_else(|| panic!("{id}"));
                        let l = match d.kind {
                            crate::table::Kind::Choice(l, _) => l,
                            crate::table::Kind::Upscaling => &crate::table::UPSCALERS[..],
                            _ => &[],
                        };
                        assert!(l.iter().any(|x| x.0 == o), "{id} {o}");
                    }
                }
            }
        }
        assert!(choose(&Hardware::default()).1.contains("not measured"));
    }
}
