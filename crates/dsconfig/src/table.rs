//! Every PC setting once, for the pages in the game's menus (the runtime's `pcsettings`) and for the launcher: its name in pcsettings.txt (`Setting_PC_<id>`), what the
//! player reads of it, what it can be set to and what it is at first; and the pages they stand on, the same in both.
//!
//! All texts here are short, without colons and semicolons, in every language (the owner, 2026-12-24; a test holds them to it). Settings, their words and their order are
//! those of the owner's other ports wherever they do the same (2026-12-26), so that all of them read alike.

/// One of the things a setting can be: the number it is kept as, and what the player reads.
pub type One = (u32, &'static str);

/// What a setting can be.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// Off and On.
    Toggle(bool),
    /// One of these, in the order they are offered, kept as its number; and the one it is at first.
    Choice(&'static [One], u32),
    /// A share in percent, kept as a number around 1 (`0.75`); what is offered, and what it is at first.
    Share(&'static [u32], u32),
    /// A whole number, kept as it is: from, to, at first.
    Number(u32, u32, u32),
    /// The game's own, none, or a maker's upscaler that can run here (kept as its code, `AA`).
    AntiAliasing,
    /// The settings of `PRESETS` together: not kept itself.
    Preset,
    /// The monitors there are, and the one chosen's resolutions and rates (kept in display.txt).
    Monitor,
    Resolution,
    RefreshRate,
    /// The devices that play sound (kept in audio-device.txt).
    AudioDevice,
}

#[derive(Debug)]
pub struct Def {
    pub id: &'static str,
    pub label: &'static str,
    pub help: &'static str,
    pub kind: Kind,
    /// It is read once, at the start.
    pub later: bool,
}
impl Def {
    /// Its name in pcsettings.txt and in the game.
    pub fn key(&self) -> String {
        format!("Setting_PC_{}", self.id)
    }
    /// What it does, in the language that `say` speaks; with that it needs a restart.
    pub fn help(&self, say: impl Fn(&str) -> String) -> String {
        if self.later { format!("{} {}", say(self.help), say(RESTART)) } else { say(self.help) }
    }
}
pub const RESTART: &str = "Needs a restart.";

const fn now(id: &'static str, label: &'static str, help: &'static str, kind: Kind) -> Def {
    Def { id, label, help, kind, later: false }
}
const fn later(id: &'static str, label: &'static str, help: &'static str, kind: Kind) -> Def {
    Def { id, label, help, kind, later: true }
}
use Kind::{Choice, Number, Share, Toggle};

/// Sensitivities, in percent.
const SPEEDS: &[u32] = &[10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 175, 200, 250, 300, 400, 500];

/// Render Scale by the game's own Visual Mode, on whatever screen.
pub const OWN_SIZE: u32 = 0;
/// How many times as large per side a picture of so many percent becomes, x100. (The upscalers' own ratios for 77, 67, 58 and 33.)
pub fn factor(percent: u32) -> u32 {
    match percent {
        77 => 130,
        67 => 150,
        58 => 172,
        33 => 300,
        n => 10000 / n.clamp(25, 200),
    }
}

// (The numbers are what earlier versions kept, wherever a setting was there then; what came later has the next free ones. So none of them stand in their order.)
#[rustfmt::skip]
pub const DEFS: &[Def] = &[
    now("FrameLimit", "Frame Rate Limit", "The most frames per second.",
        Choice(&[(0, "30"), (1, "60"), (2, "90"), (3, "120"), (4, "144"), (5, "165"), (6, "240"), (7, "Display"), (8, "Unlimited"), (9, "Custom")], 7)),
    now("FrameLimitNumber", "Custom Frame Rate", "The limit when Frame Rate Limit is set to Custom.", Number(crate::display::NUMBERS.0, crate::display::NUMBERS.1, crate::display::NUMBERS.2)),
    now("VSync", "V-Sync", "Stops tearing. Off has the least delay.", Choice(&[(0, "On"), (1, "Fast"), (2, "Off")], 0)),
    // (The choices by the card: `low_latency`.)
    now("LowLatency", "Low Latency", "Starts each frame as late as possible for faster response.", Choice(&[(0, "Off"), (1, "On"), (2, "NVIDIA Reflex"), (3, "Reflex + Boost")], 1)),
    // (Off and Automatic alone until 2026-12-26.)
    now("InBetweenFrames", "Frames In Between", "Draws more frames for smoother motion when the card has time.", Choice(&[(0, "Off"), (1, "Automatic"), (2, "1"), (3, "2"), (4, "3")], 1)),
    now("FrameGeneration", "Frame Generation", "Shows generated frames between the game's. 3x and 4x need an RTX 50 card.", Choice(&[(0, "Off"), (1, "2x"), (2, "3x"), (3, "4x")], 0)),
    now("Resolution", "Resolution", "The screen's resolution in fullscreen.", Kind::Resolution),
    now("WindowMode", "Window Mode", "Alt+Enter switches between a window and the whole screen.", Choice(&[(0, "Windowed"), (1, "Borderless"), (2, "Fullscreen")], 1)),
    now("Monitor", "Monitor", "The screen the game is on.", Kind::Monitor),
    now("RefreshRate", "Refresh Rate", "The screen's rate in fullscreen.", Kind::RefreshRate),
    now("PerfOverlay", "Performance Overlay", "Shows the frame rate and more in the corner.", Choice(&[(0, "Off"), (1, "Small"), (2, "Full")], 0)),

    now("QualityPreset", "Quality Preset", "Sets filtering, shadows and detail together.", Kind::Preset),
    now("TextureFiltering", "Texture Filtering", "Keeps textures sharp at an angle.", Choice(&[(0, "PS5"), (3, "4x"), (1, "8x"), (2, "16x")], 0)),
    now("TextureDetail", "Texture Quality", "Low needs less graphics memory.", Choice(&[(0, "Automatic"), (2, "Low"), (1, "PS5")], 0)),
    now("ShadowQuality", "Shadow Quality", "How sharp shadows are.", Choice(&[(1, "Low"), (0, "PS5"), (2, "High"), (3, "Max")], 0)),
    now("ShadowDistance", "Shadow Distance", "How far shadows reach.", Choice(&[(3, "25 %"), (2, "50 %"), (1, "75 %"), (0, "100 % (PS5)"), (4, "150 %"), (5, "200 %"), (6, "250 %"), (7, "300 %")], 0)),
    now("DetailDistance", "Detail Distance", "How far away models keep their detail.", Choice(&[(50, "50 %"), (75, "75 %"), (100, "100 % (PS5)"), (150, "150 %"), (200, "200 %"), (250, "250 %"), (300, "300 %")], 100)),
    now("GeometryDetail", "Geometry Detail", "How finely stone and walls are shaped.", Choice(&[(1, "Low"), (0, "PS5"), (4, "High"), (5, "Max")], 0)),
    now("FieldOfView", "Field of View", "How much you see at once.",
        Choice(&[(9, "60\u{b0}"), (10, "65\u{b0}"), (0, "70\u{b0}"), (1, "75\u{b0}"), (2, "80\u{b0}"), (3, "85\u{b0}"), (4, "90\u{b0}"), (5, "95\u{b0}"), (6, "100\u{b0}"), (7, "105\u{b0}"), (8, "110\u{b0}")], 0)),
    now("CameraDistance", "Camera Distance", "How far the camera stays behind you.",
        Choice(&[(8, "50 %"), (9, "60 %"), (1, "75 %"), (2, "90 %"), (0, "100 %"), (3, "110 %"), (4, "125 %"), (5, "150 %"), (6, "175 %"), (7, "200 %")], 0)),

    now("AntiAliasing", "Anti-Aliasing", "Smooths edges. DLSS, FSR and XeSS also upscale at a lower Render Scale.", Kind::AntiAliasing),
    // (One setting since 2026-12-26: until then Render Scale's options, and Upscaling's while a maker's upscaler ran. `settings::renewed` carries them over.)
    now("Scale", "Render Scale", "Lower is faster. Higher is smoother.",
        Choice(&[(200, "200 % (Supersampling)"), (150, "150 %"), (125, "125 %"), (100, "100 % (Native)"), (77, "77 % (Ultra Quality)"), (67, "67 % (Quality)"), (58, "58 % (Balanced)"), (50, "50 % (Performance)"), (33, "33 % (Ultra Performance)"), (OWN_SIZE, "Visual Mode")], 100)),
    now("DlssModel", "DLSS Model", "The model DLSS works with. Default leaves the choice to NVIDIA.", Choice(&[(0, "Default"), (1, "J"), (2, "K"), (3, "L"), (4, "M")], 0)),
    now("Sharpness", "Sharpening", "Makes the picture crisper.", Choice(&[(0, "Off"), (1, "25 %"), (2, "50 %"), (3, "75 %"), (4, "100 %")], 0)),
    now("HdrOutput", "HDR", "Needs HDR turned on in the system.", Choice(&[(0, "Automatic"), (1, "Off")], 0)),
    later("AspectRatio", "Aspect Ratio", "The shape of the picture.", Choice(&[(0, "Automatic"), (1, "16:9"), (2, "16:10"), (3, "21:9"), (4, "32:9")], 0)),
    now("UiSize", "Menu & HUD Size", "The size of the menus and the HUD.", Choice(&[(3, "70 %"), (2, "80 %"), (1, "90 %"), (0, "100 %")], 0)),
    now("HudMargin", "HUD Edge Distance", "How far the HUD stays from the screen's edges.", Choice(&[(0, "0 %"), (1, "5 %"), (2, "10 %"), (3, "15 %"), (4, "20 %")], 0)),
    later("HudArea", "HUD Width", "Where the HUD sits on wide screens.", Choice(&[(0, "Full Width"), (1, "16:9"), (2, "21:9")], 0)),

    // (Off keeps everything sharp while the camera moves: a player who read "Off" as no blur had the game's full blur until 2026-11-25, issue #6. The game's own Motion Blur is what 100 % of it is.)
    now("MouseMotionBlur", "Motion Blur", "Blurs fast movement.", Choice(&[(2, "Off"), (1, "25 %"), (3, "50 %"), (4, "75 %"), (0, "100 %")], 2)),
    now("DepthOfField", "Depth of Field", "Blurs what is out of focus.", Toggle(true)),
    now("Bloom", "Bloom", "A glow around bright lights.", Toggle(true)),
    now("Vignette", "Vignette", "Darker corners of the picture.", Toggle(true)),

    now("MouseSensitivity", "Mouse Sensitivity", "How fast the mouse turns the camera.", Share(SPEEDS, 100)),
    // (In percent like the other. Until 2026-12-26 a share of that one, `MouseSensitivityY`.)
    now("MouseSensitivityUpDown", "Vertical Sensitivity", "How fast the mouse turns the camera up and down.",
        Choice(&[(0, "Same"), (10, "10 %"), (20, "20 %"), (30, "30 %"), (40, "40 %"), (50, "50 %"), (60, "60 %"), (70, "70 %"), (80, "80 %"), (90, "90 %"), (100, "100 %"), (110, "110 %"), (120, "120 %"), (130, "130 %"), (140, "140 %"), (150, "150 %"),
            (175, "175 %"), (200, "200 %"), (250, "250 %"), (300, "300 %"), (400, "400 %"), (500, "500 %")], 0)),
    now("InvertMouseX", "Invert Mouse X", "Moving the mouse right looks left.", Toggle(false)),
    now("InvertMouseY", "Invert Mouse Y", "Moving the mouse forward looks down.", Toggle(false)),
    now("ButtonPrompts", "Button Prompts", "The buttons the game shows. Automatic follows the last device used.", Choice(&[(0, "Automatic"), (3, "Keyboard & Mouse"), (2, "Xbox"), (1, "PlayStation")], 0)),

    now("AudioOutput", "Speaker Setup", "Automatic follows the audio device.", Choice(&[(0, "Automatic"), (1, "Headphones"), (2, "Stereo"), (3, "5.1 Surround"), (4, "7.1 Surround"), (5, "Sonic / Atmos")], 0)),
    now("AudioDevice", "Audio Device", "The device that plays the sound.", Kind::AudioDevice),
    now("PadSpeaker", "Controller Sounds", "Plays the sounds of the PS5 controller's speaker.", Toggle(false)),
    now("MuteBackground", "Mute in Background", "Mutes the game while another window is in front.", Toggle(false)),
    now("PauseBackground", "Pause in Background", "Pauses the game while another window is in front.", Toggle(false)),
    now("SkipIntro", "Skip Intro Logos", "Starts at the title screen.", Toggle(false)),
    // (Issue #29: every release holds the text of 25 languages and offers its region's list: the runtime's `pcsettings::region_param`.)
    later("LanguageRegion", "Language Region", "The languages the game offers. Asia has Thai, Korean and Chinese.", Choice(&[(0, "Game's Own"), (1, "Americas"), (2, "Europe"), (3, "Japan"), (4, "Asia")], 0)),

    later("SaveFolder", "Save Folder", "Where saves are kept.", Choice(&[(0, "Default"), (1, "Documents"), (2, "Saved Games")], 0)),
    later("ImportSaves", "Import PS5 Saves", "Takes the saves in the PS5 Saves folder.", Toggle(false)),
];

pub fn def(id: &str) -> Option<&'static Def> {
    DEFS.iter().find(|d| d.id == id)
}

// ---- What each number stands for ------------------------------------------------------------------------------------------------------------------------------

/// The first number of what a choice is called ("150 % (PS5)", "75°").
fn leading(name: &str) -> Option<u32> {
    name.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
}
/// The number a choice's option stands for by its name; None: it is the one the game has itself, or isn't there.
pub fn stands_for(id: &str, option: u32) -> Option<u32> {
    let Kind::Choice(l, at) = def(id)?.kind else { return None };
    if option == at { None } else { l.iter().find(|o| o.0 == option).and_then(|o| leading(o.1)) }
}

// ---- The pages ------------------------------------------------------------------------------------------------------------------------------------------------

/// A page of settings, in the game's menus and in the launcher: its name, what is on it, and its rows in order.
pub struct Page {
    pub name: &'static str,
    pub help: &'static str,
    pub ids: &'static [&'static str],
}
#[rustfmt::skip]
pub const PAGES: [Page; 7] = [
    Page { name: "Display", help: "Frame rate, resolution, screen and window.", ids: &[
        "FrameLimit", "FrameLimitNumber", "VSync", "LowLatency", "InBetweenFrames", "FrameGeneration", "Resolution", "WindowMode", "Monitor", "RefreshRate", "PerfOverlay"] },
    Page { name: "Graphics", help: "Quality, detail, shadows and the camera.", ids: &[
        "QualityPreset", "TextureFiltering", "TextureDetail", "ShadowQuality", "ShadowDistance", "DetailDistance", "GeometryDetail", "FieldOfView", "CameraDistance"] },
    Page { name: "Image", help: "Anti-aliasing, upscaling, HUD and menus.", ids: &[
        "AntiAliasing", "Scale", "DlssModel", "Sharpness", "HdrOutput", "AspectRatio", "UiSize", "HudMargin", "HudArea"] },
    Page { name: "Effects", help: "Blur, glow and other effects.", ids: &["MouseMotionBlur", "DepthOfField", "Bloom", "Vignette"] },
    Page { name: "Controls", help: "Mouse and button prompts.", ids: &["MouseSensitivity", "MouseSensitivityUpDown", "InvertMouseX", "InvertMouseY", "ButtonPrompts"] },
    Page { name: "General", help: "Sound, language and more.", ids: &["AudioOutput", "AudioDevice", "PadSpeaker", "MuteBackground", "PauseBackground", "SkipIntro", "LanguageRegion"] },
    Page { name: "Saves", help: "Save folder and PS5 saves.", ids: &["SaveFolder", "ImportSaves"] },
];
/// Settings the launcher shows otherwise than as a row of a page: beside the limit, on the page of saves, or as what it does itself at once.
pub const ELSEWHERE: &[&str] = &["FrameLimitNumber", "SaveFolder", "ImportSaves"];

/// What else the game's pages say in its own letters: the lists' names, the trophies, what a row says while it waits.
pub const GAME_TEXTS: &[&str] = &[
    "Settings of the PC version.", "Rebind Keys", "Choose an action, then press its new key or mouse button.", "Rebind Controller", "Choose an action, then press its new controller button.", "Save and Quit to Desktop",
    "Saves the game and returns to the desktop.", "Press Enter, then the new key or mouse button. Esc cancels.", "Press A or Cross, then the new button. Esc cancels.", "Press a key...", "Press a button...", "Trophies",
    "The trophies you have and those to come.", "All Trophies", "Every trophy and what it asks for.", "How many of these you have.", "Platinum Trophies", "Gold Trophies", "Silver Trophies", "Bronze Trophies", "Platinum", "Gold", "Silver", "Bronze",
    "Locked", "Unlocked", "Hidden Trophy", "Its name shows once you earn it.", "Trophy Earned", "{} can't be used here.", "Frame Generation can't be used here.", "The game's own filter takes its place.", "It stays off for now.", RESTART,
];

/// Low Latency's choices: the port's own way works with every card, the third is its maker's where the driver has it (NVIDIA's Reflex, AMD's Anti-Lag 2).
pub fn low_latency(reflex: bool, anti_lag: bool) -> &'static [One] {
    match (reflex, anti_lag) {
        (true, _) => &[(0, "Off"), (1, "On"), (2, "NVIDIA Reflex"), (3, "Reflex + Boost")],
        (_, true) => &[(0, "Off"), (1, "On"), (2, "AMD Anti-Lag 2")],
        _ => &[(0, "Off"), (1, "On")],
    }
}

/// What the player reads for the display's own rate as the limit: with the rate, where it is known.
pub fn display_rate(hz: u32) -> String {
    if hz > 0 { format!("Display ({hz})") } else { "Display".into() }
}

// ---- Anti-aliasing and the presets ------------------------------------------------------------------------------------------------------------------------------

/// Anti-Aliasing: its codes, as pcsettings.txt keeps them, and their names.
pub const AA: [One; 5] = [(0, "Game's Filter"), (2, "NVIDIA DLSS"), (3, "AMD FSR"), (4, "Intel XeSS"), (1, "Off")];

/// The Quality Preset choice's options: 0 Custom, then the presets in order.
pub const PRESET_NAMES: [&str; 5] = ["Custom", "Low", "PS5", "High", "Max"];
/// The row's default, which Reset gives: as on the PS5, the settings' own defaults.
pub const PRESET_DEFAULT: u32 = 2;
/// Each preset's settings: (id, option). The first is for modest PCs: the PS4 Pro's tessellation in the engine's own files, fewer draws into the sun's shadows, which are the processor's work as well. The
/// second is the PS5's own quality, the others go beyond it. (The picture's size isn't among them since 2026-12-26: that is Render Scale's.)
#[rustfmt::skip]
pub const PRESETS: [&[(&str, u32)]; 4] = [
    &[("TextureFiltering", 0), ("ShadowQuality", 1), ("ShadowDistance", 2), ("DetailDistance", 75), ("GeometryDetail", 1)],
    &[("TextureFiltering", 0), ("ShadowQuality", 0), ("ShadowDistance", 0), ("DetailDistance", 100), ("GeometryDetail", 0)],
    &[("TextureFiltering", 2), ("ShadowQuality", 2), ("ShadowDistance", 0), ("DetailDistance", 100), ("GeometryDetail", 4)],
    &[("TextureFiltering", 2), ("ShadowQuality", 3), ("ShadowDistance", 5), ("DetailDistance", 200), ("GeometryDetail", 5)],
];
/// The preset these settings make (its option), 0 (Custom) when none does.
pub fn preset(value: impl Fn(&str) -> u32) -> u32 {
    PRESETS.iter().position(|p| p.iter().all(|(id, v)| value(id) == *v)).map_or(0, |i| i as u32 + 1)
}

/// Whether a choice can be at that number: one of its own, or among numbers any that isn't beyond them (a player's own, written into the file).
pub fn known(l: &[One], n: u32) -> bool {
    let of_themselves = || l.iter().filter(|o| o.0 >= 10 && leading(o.1) == Some(o.0)).map(|o| o.0);
    l.iter().any(|o| o.0 == n) || of_themselves().min().is_some_and(|least| n >= least) && of_themselves().max().is_some_and(|most| n <= most)
}
/// What a setting offers, with the player's own value at its place among numbers where it isn't one of them.
pub fn offered(l: &'static [One], now: u32) -> Vec<(u32, String)> {
    let mut v: Vec<(u32, String)> = l.iter().map(|o| (o.0, o.1.to_string())).collect();
    if !v.iter().any(|o| o.0 == now) && known(l, now) {
        let falls = l.iter().filter_map(|o| leading(o.1).filter(|n| *n == o.0)).collect::<Vec<_>>();
        let falling = falls.windows(2).all(|w| w[0] > w[1]);
        let at = v.iter().position(|o| leading(&o.1) == Some(o.0) && if falling { o.0 < now } else { o.0 > now }).unwrap_or(v.len());
        v.insert(at, (now, format!("{now} %")));
    }
    v
}
/// The same for a share.
pub fn shares(l: &[u32], now: f32) -> Vec<(f32, String)> {
    let mut v: Vec<f32> = l.iter().map(|n| *n as f32 / 100.0).collect();
    if !v.iter().any(|x| (x - now).abs() < 0.005) {
        v.push(now);
        v.sort_by(f32::total_cmp);
    }
    v.into_iter().map(|x| (x, format!("{} %", (x * 100.0).round()))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_setting_stands_on_one_page() {
        for d in DEFS {
            assert_eq!(PAGES.iter().flat_map(|p| p.ids).filter(|i| **i == d.id).count(), 1, "{}", d.id);
        }
        assert!(PAGES.iter().flat_map(|p| p.ids).chain(ELSEWHERE).all(|i| def(i).is_some()));
    }

    #[test]
    fn choices_are_what_they_say() {
        for d in DEFS {
            if let Choice(l, at) = d.kind {
                assert!(l.iter().any(|o| o.0 == at), "{}", d.id);
                assert!((0..l.len()).all(|i| !l[..i].iter().any(|o| o.0 == l[i].0 || o.1 == l[i].1)), "{}", d.id);
            }
        }
        // (The limits in the order of their numbers, as `display::LIMITS` has them.)
        let Choice(l, _) = def("FrameLimit").unwrap().kind else { panic!() };
        assert!(l.iter().enumerate().all(|(i, o)| o.0 == i as u32 && leading(o.1).is_none_or(|n| n == crate::display::LIMITS[i])));
        assert_eq!((stands_for("FieldOfView", 5), stands_for("FieldOfView", 9), stands_for("FieldOfView", 0), stands_for("CameraDistance", 8), stands_for("ShadowDistance", 99)), (Some(95), Some(60), None, Some(50), None));
        // The default preset is what the settings are at first, and no two are the same.
        let first = |id: &str| match def(id).unwrap().kind { Choice(_, at) => at, _ => panic!("{id}") };
        assert_eq!((preset(first), PRESET_NAMES[PRESET_DEFAULT as usize]), (PRESET_DEFAULT, "PS5"));
        for (i, p) in PRESETS.iter().enumerate() {
            assert!(p.iter().all(|(id, v)| matches!(def(id).unwrap().kind, Choice(l, _) if l.iter().any(|o| o.0 == *v))));
            assert_eq!(preset(|id| p.iter().find(|x| x.0 == id).unwrap().1), i as u32 + 1);
        }
    }

    #[test]
    fn a_value_of_the_players_own_stands_among_the_others() {
        let Choice(l, _) = def("Scale").unwrap().kind else { panic!() };
        let names = |v: Vec<(u32, String)>| v.into_iter().map(|o| o.0).collect::<Vec<_>>();
        assert_eq!(names(offered(l, 85)), [200, 150, 125, 100, 85, 77, 67, 58, 50, 33, 0]);
        assert_eq!(names(offered(l, 100)).len(), l.len());
        assert_eq!([0, 33, 85, 32, 201].map(|n| known(l, n)), [true, true, true, false, false]);
        let Choice(l, _) = def("MouseSensitivityUpDown").unwrap().kind else { panic!() };
        assert_eq!(offered(l, 75)[8], (75, "75 %".into()));
        let s = shares(&[50, 100, 150], 1.25);
        assert_eq!(s.iter().map(|x| x.1.as_str()).collect::<Vec<_>>(), ["50 %", "100 %", "125 %", "150 %"]);
        assert_eq!(shares(&[50, 100], 1.001).len(), 2);
    }

    /// The owner's wish: short, and no colon or semicolon; and every one of them has its translations.
    #[test]
    fn texts_are_short_plain_and_listed() {
        let known: std::collections::HashSet<&str> = include_str!("words/en.txt").lines().collect();
        let mut texts: Vec<&str> = PAGES.iter().flat_map(|p| [p.name, p.help]).chain(GAME_TEXTS.iter().copied()).chain(PRESET_NAMES).chain(AA.map(|a| a.1)).collect();
        for d in DEFS {
            assert!(d.label.chars().count() <= 22, "{}", d.label);
            texts.extend([d.label, d.help]);
            if let Choice(o, _) = d.kind {
                texts.extend(o.iter().map(|o| o.1));
            }
        }
        for t in texts {
            // (Shapes like 16:9 keep their colon; numbers and names need no translation. A number before a word is `{}` in the list.)
            let plain = leading(t).map_or(t.to_string(), |n| t.replacen(&n.to_string(), "{}", 1));
            let words = plain.chars().filter(|c| c.is_ascii_lowercase()).count() > 1 && !["PlayStation", "Xbox", "Intel XeSS", "Sonic / Atmos", "NVIDIA Reflex", "Reflex + Boost"].contains(&t);
            assert!(t.chars().count() <= 90 && (!words || !t.contains([':', ';'])), "{t}");
            assert!(!words || known.contains(t) || known.contains(plain.as_str()) || t.ends_with(" Surround"), "not in words/en.txt: {t}");
        }
    }
}
