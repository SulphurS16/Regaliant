//! Every PC setting once, for the pages in the game's menus (the runtime's `pcsettings`) and for the launcher: its name in pcsettings.txt (`Setting_PC_<id>`), what the
//! player reads of it, what it can be set to and what it is at first; and the pages they stand on, the same in both.
//!
//! Pages, their order, names, help and what the settings can be are those all of the owner's ports have (2026-12-28); what this port alone has stands among them. All of it is
//! short, without colons and semicolons, in every language, and reads like any PC game's settings (a test holds them to what can be counted). What the game has a setting for on a page of its own (HDR, Motion Blur,
//! Film Grain, the volumes, the controller's sounds, the languages) has none here.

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
    /// None, or a maker's upscaler that can run here (kept as its code, `UPSCALERS`).
    Upscaling,
    /// The settings of `PRESETS` together: not kept itself.
    Preset,
    /// The monitors there are, and the one chosen's resolutions and rates (kept in display.txt).
    Monitor,
    Resolution,
    RefreshRate,
    /// The devices that play sound (kept in audio-device.txt).
    AudioDevice,
    /// One of the game's languages that this copy has (`LANGUAGES`, kept as the game's number for it), or none chosen; whether of its voices.
    Language(bool),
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
pub const RESTART: &str = "Needs a game restart.";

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
/// How many times as large per side a picture of so many percent becomes, x100. (The upscalers' own ratios for 67, 58 and 33.)
pub fn factor(percent: u32) -> u32 {
    match percent {
        67 => 150,
        58 => 172,
        33 => 300,
        n => 10000 / n.clamp(25, 200),
    }
}
/// What each of Upscaling Quality's steps draws of the picture, in percent a side.
pub const QUALITIES: [u32; 5] = [100, 67, 58, 50, 33];

// (The numbers are what earlier versions kept, wherever a setting was there then; what came later has the next free ones. So none of them stand in their order.)
#[rustfmt::skip]
pub const DEFS: &[Def] = &[
    now("WindowMode", "Window Mode", "Alt+Enter switches between a window and the whole screen.", Choice(&[(0, "Windowed"), (1, "Borderless"), (2, "Fullscreen")], 1)),
    now("Monitor", "Monitor", "The screen the game is on.", Kind::Monitor),
    now("Resolution", "Resolution", "Automatic matches your screen.", Kind::Resolution),
    now("RefreshRate", "Refresh Rate", "How often your screen shows a new picture.", Kind::RefreshRate),
    later("AspectRatio", "Aspect Ratio", "The shape of the picture.", Choice(&[(0, "Automatic"), (1, "16:9"), (2, "16:10"), (3, "21:9"), (4, "32:9")], 0)),
    now("FrameLimit", "Frame Rate Limit", "The highest FPS the game may reach, frames in between included.",
        Choice(&[(0, "30"), (1, "60"), (2, "90"), (3, "120"), (4, "144"), (5, "165"), (6, "240"), (7, "Match Screen"), (8, "Unlimited"), (9, "Custom")], 7)),
    now("FrameLimitNumber", "Custom Frame Rate", "The limit when Frame Rate Limit is set to Custom.", Number(crate::display::NUMBERS.0, crate::display::NUMBERS.1, crate::display::NUMBERS.2)),
    // (On at first until 2026-12-28.)
    now("VSync", "V-Sync", "Stops screen tearing. Off reacts fastest.", Choice(&[(0, "On"), (1, "Fast"), (2, "Off")], 2)),
    now("InBetweenFrames", "Frames In Between", "Extra real frames drawn by the graphics card. Automatic adds them when it has power to spare.", Choice(&[(0, "Off"), (1, "Automatic"), (2, "2x"), (3, "3x"), (4, "4x")], 1)),
    now("FrameGeneration", "Frame Generation", "Adds generated frames for a higher FPS. 3x and 4x need an RTX 50 card.", Choice(&[(0, "Off"), (1, "2x"), (2, "3x"), (3, "4x")], 0)),
    // (The choices by the card: `low_latency`.)
    now("LowLatency", "Low Latency", "Makes the game react faster to what you press.", Choice(&[(0, "Off"), (1, "On"), (2, "NVIDIA Reflex"), (3, "Reflex + Boost")], 1)),

    now("Upscaling", "Upscaling", "Raises the FPS by rendering fewer pixels and filling in the rest. Also smooths edges.", Kind::Upscaling),
    now("UpscalingQuality", "Upscaling Quality", "Native AA renders at full resolution and looks best. Ultra Performance is fastest.",
        Choice(&[(0, "Native AA"), (1, "Quality"), (2, "Balanced"), (3, "Performance"), (4, "Ultra Performance")], 1)),
    now("Scale", "Render Scale", "Higher is sharper, lower is faster.",
        Choice(&[(200, "200 % (Supersampling)"), (150, "150 %"), (125, "125 %"), (100, "100 % (Native)"), (90, "90 %"), (80, "80 %"), (70, "70 %"), (60, "60 %"), (50, "50 %"), (33, "33 %"), (OWN_SIZE, "Visual Mode")], 100)),
    now("DlssModel", "DLSS Model", "The AI model DLSS uses. Default leaves the choice to NVIDIA.", Choice(&[(0, "Default"), (1, "J"), (2, "K"), (3, "L"), (4, "M")], 0)),
    // (Until 2026-12-28 a list with the upscalers in it, kept under `AntiAliasing`: `settings::renewed`.)
    now("Smoothing", "Anti-Aliasing", "Smooths jagged edges.", Toggle(true)),
    now("QualityPreset", "Quality Preset", "Sets textures, shadows and detail together.", Kind::Preset),
    now("TextureDetail", "Texture Quality", "Low uses less VRAM.", Choice(&[(0, "Automatic"), (2, "Low"), (1, "Original (PS5)")], 0)),
    now("TextureFiltering", "Texture Filtering", "Keeps textures sharp at an angle.", Choice(&[(0, "Original (PS5)"), (3, "4x"), (1, "8x"), (2, "16x")], 0)),
    now("ShadowQuality", "Shadow Quality", "How sharp shadows are.", Choice(&[(1, "Low"), (0, "Original (PS5)"), (2, "High"), (3, "Max")], 0)),
    now("ShadowDistance", "Shadow Distance", "How far away shadows are drawn.",
        Choice(&[(3, "25 %"), (2, "50 %"), (1, "75 %"), (0, "100 % (Original)"), (4, "150 %"), (5, "200 %"), (6, "250 %"), (7, "300 %")], 0)),
    now("DetailDistance", "Detail Distance", "How far away objects keep their detail.",
        Choice(&[(50, "50 %"), (75, "75 %"), (100, "100 % (Original)"), (150, "150 %"), (200, "200 %"), (250, "250 %"), (300, "300 %")], 100)),
    now("GeometryDetail", "Geometry Detail", "How finely stone and walls are shaped.", Choice(&[(1, "Low"), (0, "Original (PS5)"), (4, "High"), (5, "Max")], 0)),
    now("FieldOfView", "Field of View", "How much you see at once.",
        Choice(&[(9, "60"), (10, "65"), (0, "70 (Original)"), (1, "75"), (2, "80"), (3, "85"), (4, "90"), (5, "95"), (6, "100"), (7, "105"), (8, "110")], 0)),
    now("CameraDistance", "Camera Distance", "How far the camera stays behind you.",
        Choice(&[(8, "50 %"), (9, "60 %"), (1, "75 %"), (2, "90 %"), (0, "100 % (Original)"), (3, "110 %"), (4, "125 %"), (5, "150 %"), (6, "175 %"), (7, "200 %")], 0)),

    now("Sharpness", "Sharpening", "Makes the picture crisper.", Choice(&[(0, "Off"), (1, "25 %"), (2, "50 %"), (3, "75 %"), (4, "100 %")], 0)),
    now("DepthOfField", "Depth of Field", "Blurs what is out of focus.", Toggle(true)),
    now("Bloom", "Bloom", "A glow around bright lights.", Toggle(true)),
    now("Vignette", "Vignette", "Darker corners of the picture.", Toggle(true)),

    now("AudioDevice", "Audio Device", "Where the sound comes out.", Kind::AudioDevice),
    now("AudioOutput", "Speaker Setup", "Automatic matches your audio device.", Choice(&[(0, "Automatic"), (1, "Headphones"), (2, "Stereo"), (3, "5.1 Surround"), (4, "7.1 Surround"), (5, "Sonic / Atmos")], 0)),
    now("MuteBackground", "Mute in Background", "Mutes the game while another window is in front.", Toggle(false)),

    // (One setting for both until 2026-12-28, which the menus' has kept.)
    now("HudSize", "HUD Size", "The size of the HUD.", Choice(&[(5, "50 %"), (4, "60 %"), (3, "70 %"), (2, "80 %"), (1, "90 %"), (0, "100 %")], 0)),
    later("HudArea", "HUD Width", "How far the HUD spreads out on an ultrawide screen.", Choice(&[(1, "16:9"), (2, "21:9"), (0, "Full Width")], 0)),
    now("HudMargin", "HUD Edge Distance", "How far the HUD stays from the edges of the screen.", Choice(&[(0, "0 %"), (1, "5 %"), (2, "10 %"), (3, "15 %"), (4, "20 %")], 0)),
    now("UiSize", "Menu Size", "The size of the menus.", Choice(&[(3, "70 %"), (2, "80 %"), (1, "90 %"), (0, "100 %")], 0)),
    now("PerfOverlay", "Performance Overlay", "Shows the FPS and more in the corner.", Choice(&[(0, "Off"), (1, "FPS Only"), (2, "Detailed")], 0)),
    now("SkipIntro", "Skip Intro Logos", "Starts at the title screen.", Toggle(false)),
    now("PauseBackground", "Pause in Background", "Pauses the game while another window is in front.", Toggle(false)),

    now("MouseSensitivity", "Mouse Sensitivity", "How fast the mouse turns the camera.", Share(SPEEDS, 100)),
    // (In percent like the other. Until 2026-12-26 a share of that one, `MouseSensitivityY`.)
    now("MouseSensitivityUpDown", "Vertical Sensitivity", "How fast the mouse looks up and down.",
        Choice(&[(0, "Same as Above"), (10, "10 %"), (20, "20 %"), (30, "30 %"), (40, "40 %"), (50, "50 %"), (60, "60 %"), (70, "70 %"), (80, "80 %"), (90, "90 %"), (100, "100 %"), (110, "110 %"), (120, "120 %"), (130, "130 %"), (140, "140 %"), (150, "150 %"),
            (175, "175 %"), (200, "200 %"), (250, "250 %"), (300, "300 %"), (400, "400 %"), (500, "500 %")], 0)),
    now("InvertMouseX", "Invert Mouse X", "Moving the mouse right looks left.", Toggle(false)),
    now("InvertMouseY", "Invert Mouse Y", "Moving the mouse forward looks down.", Toggle(false)),
    now("ButtonPrompts", "Button Prompts", "The buttons the game shows. Automatic follows what you play with.", Choice(&[(0, "Automatic"), (3, "Keyboard & Mouse"), (2, "Xbox"), (1, "PlayStation")], 0)),

    // (The last is a folder of the player's own, picked in the launcher: the game's page has it by its path, once there is one. `savefolder`.)
    later("SaveFolder", "Save Folder", "Where your saves are kept.", Choice(&[(0, "Default"), (1, "Documents"), (2, "Saved Games Folder"), (crate::savefolder::OWN, "Choose...")], 0)),
    now("SaveBackups", "Backups to Keep", "How many backups to keep.", Choice(&[(5, "5"), (10, "10"), (20, "20"), (50, "50"), (100, "100")], 20)),
    later("ImportSaves", "Import PS5 Saves", "Takes the saves in the PS5 Saves folder.", Toggle(false)),

    // (On the launcher's first page, and on the game's own LANGUAGE page: the runtime's `languages`. Their choices are `LANGUAGES`.)
    later("Language", "Language", "The language of the menus and texts.", Kind::Language(false)),
    later("Subtitles", "Subtitles", "The language of the subtitles.", Kind::Language(false)),
    later("Voices", "Voices", "The language the characters speak.", Kind::Language(true)),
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

// ---- The game's languages --------------------------------------------------------------------------------------------------------------------------------------

/// A language the game can be in: its number in the game (and in pcsettings.txt), the name of its text files, the folder of its voices where it has any, and what a player reads as its name (in its own words).
#[derive(Debug)]
pub struct Language {
    pub number: u32,
    pub code: &'static str,
    pub voices: Option<&'static str>,
    pub name: &'static str,
}
const fn speaks(number: u32, code: &'static str, voices: Option<&'static str>, name: &'static str) -> Language {
    Language { number, code, voices, name }
}
/// All of them, in the order they are offered: every release holds them, and offers its region's (the runtime's `languages`).
pub static LANGUAGES: [Language; 23] = [
    speaks(9, "en", Some("en"), "English"),
    speaks(10, "en-gb", None, "English (UK)"),
    speaks(14, "de", Some("de"), "Deutsch"),
    speaks(12, "fr", Some("fr"), "Fran\u{e7}ais"),
    speaks(18, "it", Some("it"), "Italiano"),
    speaks(27, "es", Some("es"), "Espa\u{f1}ol (Espa\u{f1}a)"),
    speaks(28, "es-419", Some("la"), "Espa\u{f1}ol (Latinoam\u{e9}rica)"),
    speaks(23, "pt", None, "Portugu\u{ea}s (Portugal)"),
    speaks(25, "pt-br", Some("br"), "Portugu\u{ea}s (Brasil)"),
    speaks(8, "nl", None, "Nederlands"),
    speaks(7, "da", None, "Dansk"),
    speaks(11, "fi", None, "Suomi"),
    speaks(21, "no", None, "Norsk"),
    speaks(29, "sv", None, "Svenska"),
    speaks(22, "pl", None, "Polski"),
    speaks(30, "tr", None, "T\u{fc}rk\u{e7}e"),
    speaks(26, "ru", None, "\u{420}\u{443}\u{441}\u{441}\u{43a}\u{438}\u{439}"),
    speaks(1, "ar", None, "\u{627}\u{644}\u{639}\u{631}\u{628}\u{64a}\u{629}"),
    speaks(31, "th", None, "\u{e44}\u{e17}\u{e22}"),
    speaks(19, "ja", Some("jp"), "\u{65e5}\u{672c}\u{8a9e}"),
    speaks(20, "ko", None, "\u{d55c}\u{ad6d}\u{c5b4}"),
    speaks(2, "zh", None, "\u{7e41}\u{9ad4}\u{4e2d}\u{6587}"),
    speaks(3, "zh-mo", None, "\u{7b80}\u{4f53}\u{4e2d}\u{6587}"),
];
pub fn language(number: u32) -> Option<&'static Language> {
    LANGUAGES.iter().find(|l| l.number == number)
}
/// By the name of its text file.
pub fn language_called(code: &str) -> Option<&'static Language> {
    LANGUAGES.iter().find(|l| l.code.eq_ignore_ascii_case(code))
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
    Page { name: "Display", help: "Window, resolution and frame rate.", ids: &[
        "WindowMode", "Monitor", "Resolution", "RefreshRate", "AspectRatio", "FrameLimit", "FrameLimitNumber", "VSync", "InBetweenFrames", "FrameGeneration", "LowLatency"] },
    Page { name: "Graphics", help: "Upscaling, quality and the camera.", ids: &[
        "Upscaling", "UpscalingQuality", "Scale", "DlssModel", "Smoothing", "QualityPreset", "TextureDetail", "TextureFiltering", "ShadowQuality", "ShadowDistance", "DetailDistance", "GeometryDetail", "FieldOfView", "CameraDistance"] },
    Page { name: "Effects", help: "Sharpening, blur, glow and other effects.", ids: &["Sharpness", "DepthOfField", "Bloom", "Vignette"] },
    Page { name: "Audio", help: "Audio device and speakers.", ids: &["AudioDevice", "AudioOutput", "MuteBackground"] },
    Page { name: "Interface", help: "HUD, menus and overlay.", ids: &["HudSize", "HudArea", "HudMargin", "UiSize", "PerfOverlay", "SkipIntro", "PauseBackground"] },
    Page { name: "Controls", help: "Mouse and button prompts.", ids: &["MouseSensitivity", "MouseSensitivityUpDown", "InvertMouseX", "InvertMouseY", "ButtonPrompts"] },
    Page { name: "Saves", help: "Save folder, backups and PS5 saves.", ids: &["SaveFolder", "SaveBackups", "ImportSaves"] },
];
/// Settings that stand on the launcher's first page, and in the game on its own: the three languages.
pub const FIRST: [&str; 3] = ["Language", "Subtitles", "Voices"];
/// Settings the launcher shows otherwise than as a row of a page: beside the limit, on the page of saves, or as what it does itself at once.
pub const ELSEWHERE: &[&str] = &["FrameLimitNumber", "SaveFolder", "ImportSaves"];
/// What a page is called in the game's menu, where the game has one of that name itself. (Its own have no room left for ours: a page there shows twelve rows and doesn't move.)
pub fn in_game(page: &'static str) -> &'static str {
    match page {
        "Display" => "Video",
        "Audio" => "Speakers",
        p => p,
    }
}
/// Settings that can do nothing, as the others are (`idle`).
pub const IDLE: [&str; 8] = ["Monitor", "RefreshRate", "UpscalingQuality", "Scale", "Smoothing", "DlssModel", "HudArea", "MuteBackground"];

/// Why a setting does nothing as things are: it is greyed out then, and says so. None: it counts. `at`: what the settings are at; `wide`: whether the picture is wider than most.
pub fn idle(id: &str, at: impl Fn(&str) -> u32, screens: usize, wide: bool) -> Option<&'static str> {
    let upscales = at("Upscaling") >= 2;
    match id {
        "Monitor" if screens == 1 => Some("You have only one screen."),
        "RefreshRate" if at("WindowMode") != 2 => Some("Only used in Fullscreen."),
        "UpscalingQuality" if !upscales => Some("Only used with Upscaling."),
        "Scale" | "Smoothing" if upscales => Some("Only used without Upscaling."),
        "DlssModel" if at("Upscaling") != 2 => Some("Only used with DLSS."),
        "HudArea" if !wide => Some("Only used on an ultrawide screen."),
        "MuteBackground" if at("PauseBackground") == 1 => Some("The game already pauses in the background."),
        _ => None,
    }
}

/// What else the game's pages say in its own letters: the lists' names, the trophies, what a row says while it waits.
pub const GAME_TEXTS: &[&str] = &[
    "Settings of the PC version.", "Video", "Speakers", "Key Bindings", "Choose an action, then press its new key or mouse button.", "Controller Buttons", "Choose an action, then press its new controller button.", "Quit to Desktop",
    "Saves the game and returns to the desktop.", "Press Enter, then the new key or mouse button. Esc cancels.", "Press A or Cross, then the new button. Esc cancels.", "Press a key", "Press a button", "Trophies",
    "The trophies you have and those to come.", "All Trophies", "Every trophy and what it asks for.", "How many of these you have.", "Platinum Trophies", "Gold Trophies", "Silver Trophies", "Bronze Trophies", "Platinum", "Gold", "Silver", "Bronze",
    "Locked", "Unlocked", "Hidden Trophy", "Its name shows once you earn it.", "Trophy Earned", "{} can't be used here.", "Frame Generation can't be used here.", "It stays off for now.", RESTART,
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
    if hz > 0 { format!("Match Screen ({hz})") } else { "Match Screen".into() }
}

// ---- The upscalers and the presets ------------------------------------------------------------------------------------------------------------------------------

/// Upscaling: its codes, as pcsettings.txt keeps them, and their names.
pub const UPSCALERS: [One; 4] = [(0, "Off"), (2, "NVIDIA DLSS"), (3, "AMD FSR"), (4, "Intel XeSS")];

/// The Quality Preset choice's options: 0 Custom, then the presets in order.
pub const PRESET_NAMES: [&str; 5] = ["Custom", "Low", "Original (PS5)", "High", "Max"];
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
/// The most generated frames between two that a card can have, by its name: 3 (4x) for NVIDIA's RTX 50, 1 (2x) for all others, whose makers' libraries make no more. (Asked for more, AMD's driver ended the game on an RX 6600,
/// as the window got more images for what never came: 0.3.3. An RTX 5000 of NVIDIA's for workstations is none of them.)
pub fn generated_most(card: &str) -> u32 {
    let fifty = card.split("RTX ").nth(1).is_some_and(|n| n.len() >= 4 && n.starts_with("50") && matches!(n.as_bytes()[2], b'5'..=b'9') && n.as_bytes()[3] == b'0');
    if fifty { 3 } else { 1 }
}
/// Frame Generation's entries on that card.
pub fn generated(l: &'static [One], card: &str) -> Vec<(u32, String)> {
    offered(l, 0).into_iter().filter(|(c, _)| *c <= generated_most(card)).collect()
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
    fn what_a_card_can_generate() {
        let of = generated_most;
        assert_eq!([of("NVIDIA GeForce RTX 5090"), of("NVIDIA GeForce RTX 5060 Ti"), of("NVIDIA GeForce RTX 5070 Laptop GPU")], [3; 3]);
        assert_eq!([of("NVIDIA GeForce RTX 4090"), of("AMD Radeon RX 6600"), of("NVIDIA RTX 5000 Ada Generation"), of("NVIDIA GeForce GTX 1060 6GB"), of("")], [1; 5]);
    }

    #[test]
    fn every_setting_stands_on_one_page() {
        for d in DEFS {
            assert_eq!(PAGES.iter().flat_map(|p| p.ids).chain(&FIRST).filter(|i| **i == d.id).count(), 1, "{}", d.id);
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
        assert_eq!((preset(first), PRESET_NAMES[PRESET_DEFAULT as usize]), (PRESET_DEFAULT, "Original (PS5)"));
        for (i, p) in PRESETS.iter().enumerate() {
            assert!(p.iter().all(|(id, v)| matches!(def(id).unwrap().kind, Choice(l, _) if l.iter().any(|o| o.0 == *v))));
            assert_eq!(preset(|id| p.iter().find(|x| x.0 == id).unwrap().1), i as u32 + 1);
        }
    }

    #[test]
    fn a_value_of_the_players_own_stands_among_the_others() {
        let Choice(l, _) = def("Scale").unwrap().kind else { panic!() };
        let names = |v: Vec<(u32, String)>| v.into_iter().map(|o| o.0).collect::<Vec<_>>();
        assert_eq!(names(offered(l, 85)), [200, 150, 125, 100, 90, 85, 80, 70, 60, 50, 33, 0]);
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
        let mut texts: Vec<&str> = PAGES.iter().flat_map(|p| [p.name, p.help]).chain(GAME_TEXTS.iter().copied()).chain(PRESET_NAMES).chain(UPSCALERS.map(|a| a.1)).collect();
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
            assert!(t.chars().count() <= 100 && (!words || !t.contains([':', ';'])), "{t}");
            assert!(!words || known.contains(t) || known.contains(plain.as_str()) || t.ends_with(" Surround"), "not in words/en.txt: {t}");
        }
    }
}
