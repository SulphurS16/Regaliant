//! Every PC setting once, for the pages in the game's menus (the runtime's `pcsettings`) and for the launcher: its name in pcsettings.txt (`Setting_PC_<id>`), what the
//! player reads of it, what it can be set to and what it is at first; and the pages they stand on.
//!
//! All texts here are short, without colons and semicolons, in every language (the owner, 2026-12-24; a test holds them to it). Where a setting does what one of the
//! owner's other ports has too it has that one's words, so that all of them read alike.

/// What a setting can be.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// Off and On.
    Toggle(bool),
    /// One of these, kept as its number; and the one it is at first.
    Choice(&'static [&'static str], u32),
    /// From, to, and what it is at first.
    Slider(f32, f32, f32),
    /// A whole number, kept as it is: from, to, at first, and what follows it.
    Number(u32, u32, u32, &'static str),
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
}
impl Def {
    /// Its name in pcsettings.txt and in the game.
    pub fn key(&self) -> String {
        format!("Setting_PC_{}", self.id)
    }
}

const fn d(id: &'static str, label: &'static str, help: &'static str, kind: Kind) -> Def {
    Def { id, label, help, kind }
}
use Kind::{Choice, Number, Slider, Toggle};

/// The Render Scale choice's percentages (of the window's or screen's resolution), its options 1 to 9; option 0, the default, is the title's own render size (the Visual
/// Mode's).
pub const RENDER_SCALES: [u32; 9] = [50, 60, 67, 75, 85, 100, 125, 150, 200];
/// Field of View's angles, in degrees from side to side on a 16:9 picture (its options from 1 on; option 0 is the game's own, 70).
pub const FIELDS_OF_VIEW: [u32; 8] = [75, 80, 85, 90, 95, 100, 105, 110];
/// Camera Distance's percentages of the game's own, some four metres (its options from 1 on).
pub const CAMERA_DISTANCES: [u32; 7] = [75, 90, 110, 125, 150, 175, 200];
/// Menu & HUD Size's percentages (option 0 the original's).
pub const UI_SIZES: [u32; 4] = [100, 90, 80, 70];

#[rustfmt::skip]
pub const DEFS: &[Def] = &[
    d("WindowMode", "Window Mode", "Alt+Enter switches between a window and the whole screen.", Choice(&["Windowed", "Borderless", "Fullscreen"], 0)),
    d("RenderScale", "Render Scale", "Lower is faster, higher is sharper. With DLSS, FSR or XeSS, Upscaling sets it instead.", Choice(&["Visual Mode", "50%", "60%", "67%", "75%", "85%", "100%", "125%", "150%", "200%"], 0)),
    d("AntiAliasing", "Anti-Aliasing", "Smooths edges. DLSS, FSR and XeSS also upscale.", Kind::AntiAliasing),
    d("UpscaleMode", "Upscaling", "How large DLSS, FSR and XeSS draw. Performance is faster, Quality is sharper.", Choice(&["Native AA", "Quality", "Balanced", "Performance", "Ultra Performance"], 1)),
    d("FrameLimit", "Frame Rate Limit", "The most frames per second.", Choice(&["30 FPS", "60 FPS", "90 FPS", "120 FPS", "144 FPS", "165 FPS", "240 FPS", "Display Rate", "Unlimited", "Custom"], 1)),
    d("FrameLimitNumber", "Custom Frame Rate", "The limit when Frame Rate Limit is set to Custom.", Number(crate::display::NUMBERS.0, crate::display::NUMBERS.1, crate::display::NUMBERS.2, " FPS")),
    d("MouseSensitivity", "Mouse Sensitivity", "How fast the mouse turns the camera.", Slider(0.1, 3.0, 1.0)),

    d("QualityPreset", "Quality Preset", "Sets detail, shadows, filtering and scale together. High is as on the PS5.", Kind::Preset),
    d("FieldOfView", "Field of View", "How wide the camera sees. The game's own is 70.", Choice(&["Default", "75", "80", "85", "90", "95", "100", "105", "110"], 0)),
    d("CameraDistance", "Camera Distance", "How far the camera stays behind you.", Choice(&["Default", "75%", "90%", "110%", "125%", "150%", "175%", "200%"], 0)),
    d("GeometryDetail", "Geometry Detail", "How finely stone and walls are shaped.", Choice(&["Visual Mode", "Low", "Standard", "High", "Very High", "Ultra"], 0)),
    d("ShadowDistance", "Shadow Distance", "How far away the sun's shadows reach.", Choice(&["Full", "60 m", "40 m", "25 m"], 0)),
    d("TextureFiltering", "Texture Filtering", "Keeps textures sharp at an angle.", Choice(&["PS5", "8x", "16x"], 0)),
    d("TextureDetail", "Texture Detail", "How much video memory textures may use.", Choice(&["Automatic", "Full", "Reduced"], 0)),
    d("Sharpness", "Sharpening", "Makes the picture crisper.", Choice(&["Off", "25%", "50%", "75%", "100%"], 0)),
    d("DlssModel", "DLSS Model", "The model DLSS works with. Default leaves the choice to NVIDIA.", Choice(&["Default", "J", "K", "L", "M"], 0)),
    d("FrameGeneration", "Frame Generation", "Shows generated frames between the game's. 3x and 4x need an RTX 50 card.", Choice(&["Off", "2x", "3x", "4x"], 0)),
    d("InBetweenFrames", "Frames In Between", "Draws more frames for smoother motion when the card has time.", Toggle(true)),
    // (The choices by the card: `low_latency`.)
    d("LowLatency", "Low Latency", "Starts each frame as late as possible for faster response.", Choice(&["Off", "On", "NVIDIA Reflex", "Reflex + Boost"], 1)),
    // (Named by what each gives: "Off" read as no blur and gave the game's full blur to a player who saw every camera move smear, issue #6, 2026-11-25. The values stay.)
    d("MouseMotionBlur", "Motion Blur Fix", "No Blur keeps everything sharp while the camera moves.", Choice(&["Game's Blur", "Reduced Blur", "No Blur"], 2)),
    d("Bloom", "Bloom", "A glow around bright lights.", Toggle(true)),
    d("DepthOfField", "Depth of Field", "Blurs what is out of focus in scenes.", Toggle(true)),
    d("Vignette", "Vignette", "Darker corners of the picture.", Toggle(true)),
    d("HdrOutput", "HDR", "Needs HDR turned on in the system.", Choice(&["Automatic", "Off"], 0)),
    d("AspectRatio", "Aspect Ratio", "The shape of the picture, from the next start.", Choice(&["Automatic", "16:9", "16:10", "21:9", "32:9"], 1)),
    d("Monitor", "Monitor", "The screen the game is on.", Kind::Monitor),
    d("Resolution", "Resolution", "The screen's resolution in fullscreen.", Kind::Resolution),
    d("RefreshRate", "Refresh Rate", "The screen's rate in fullscreen.", Kind::RefreshRate),
    // (Players' suggestion of 2026-11-26 evening: `crate::perfhud`.)
    d("PerfOverlay", "Performance Overlay", "Shows the frame rate and more in the corner.", Choice(&["Off", "Small", "Full"], 0)),

    d("MouseSensitivityY", "Vertical Sensitivity", "How fast the mouse looks up and down, compared to left and right.", Slider(0.1, 3.0, 1.0)),
    d("InvertMouseX", "Invert Mouse X", "Moving the mouse left looks right.", Toggle(false)),
    d("InvertMouseY", "Invert Mouse Y", "Moving the mouse forward looks down.", Toggle(false)),
    d("UiSize", "Menu & HUD Size", "The size of the menus and the HUD.", Choice(&["100%", "90%", "80%", "70%"], 0)),
    d("HudMargin", "HUD Edge Distance", "How far the HUD stays from the screen's edges.", Choice(&["0%", "5%", "10%", "15%", "20%"], 0)),
    d("HudArea", "HUD Width", "Where the HUD sits on wide screens, from the next start.", Choice(&["Full Width", "16:9", "21:9"], 0)),
    d("ButtonPrompts", "Button Prompts", "The buttons the menus show. Automatic follows the last device used.", Choice(&["Automatic", "PlayStation", "Xbox", "Keyboard & Mouse"], 0)),
    d("AudioOutput", "Audio Output", "Automatic follows the audio device.", Choice(&["Automatic", "Headphones", "Stereo", "5.1 Surround", "7.1 Surround", "Sonic / Atmos"], 0)),
    d("AudioDevice", "Audio Device", "The device that plays the sound.", Kind::AudioDevice),
    d("PadSpeaker", "Controller Speaker", "Plays what the controller's speaker would say with the other sound.", Toggle(false)),
    d("MuteBackground", "Mute in Background", "Mutes the game while another window is in front.", Toggle(false)),
    d("PauseBackground", "Pause in Background", "Pauses the game while another window is in front.", Toggle(false)),
    d("SkipIntro", "Skip Intro Logos", "Starts at the title screen.", Toggle(false)),
    // (Issue #29: every release holds the text of 25 languages and offers its region's list: the runtime's `pcsettings::region_param`.)
    d("LanguageRegion", "Language Region", "The languages the game offers, from the next start. Asia has Thai, Korean and Chinese.", Choice(&["Game's Own", "Americas", "Europe", "Japan", "Asia"], 0)),
    d("SaveFolder", "Save Folder", "Where your saves are kept, from the next start.", Choice(&["Default", "Documents", "Saved Games"], 0)),
    d("ImportSaves", "Import PS5 Saves", "Takes the saves in the PS5 Saves folder at the next start.", Toggle(false)),
];

pub fn def(id: &str) -> Option<&'static Def> {
    DEFS.iter().find(|d| d.id == id)
}

// ---- The pages in the game ------------------------------------------------------------------------------------------------------------------------------------

/// The PC tab's own rows; behind them the openers of the lists, and Save and Quit to Desktop.
pub const TAB: &[&str] = &["WindowMode", "RenderScale", "AntiAliasing", "UpscaleMode", "FrameLimit", "FrameLimitNumber", "MouseSensitivity"];
/// The Graphics & Display list.
pub const GRAPHICS: &[&str] = &[
    "QualityPreset", "FieldOfView", "CameraDistance", "GeometryDetail", "ShadowDistance", "TextureFiltering", "TextureDetail", "Sharpness", "DlssModel", "FrameGeneration", "InBetweenFrames", "LowLatency", "MouseMotionBlur", "Bloom", "DepthOfField", "Vignette", "HdrOutput",
    "AspectRatio", "Monitor", "Resolution", "RefreshRate", "PerfOverlay",
];
/// The Controls, Sound & Saves list.
pub const GAME: &[&str] = &["MouseSensitivityY", "InvertMouseX", "InvertMouseY", "UiSize", "HudMargin", "HudArea", "ButtonPrompts", "AudioOutput", "AudioDevice", "PadSpeaker", "MuteBackground", "PauseBackground", "SkipIntro", "LanguageRegion", "SaveFolder", "ImportSaves"];

/// What else the game's pages say in its own letters: the lists' names, the trophies, what a row says while it waits.
pub const GAME_TEXTS: &[&str] = &[
    "Settings of the PC version.", "Graphics & Display", "Quality, effects, HDR, aspect ratio and monitor.", "Controls, Sound & Saves", "Mouse, HUD, prompts, sound and saves.", "Save and Quit to Desktop",
    "Saves the game and returns to the desktop.", "Key Bindings", "The keys and mouse buttons for each action.", "Controller Bindings", "The controller buttons for each action.",
    "Press Enter, then the new key or mouse button. Esc cancels.", "Press A or Cross, then the new button. Esc cancels.", "Press a key...", "Press a button...", "Trophies", "The trophies you have and those to come.",
    "All Trophies", "Every trophy and what it asks for.", "How many of these you have.", "Platinum Trophies", "Gold Trophies", "Silver Trophies", "Bronze Trophies", "Platinum", "Gold", "Silver", "Bronze", "Locked", "Unlocked",
    "Hidden Trophy", "Its name shows once you earn it.", "Trophy Earned", "{} can't be used here.", "Frame Generation can't be used here.", "The game's own filter takes its place.", "It stays off for now.",
];

// ---- The launcher's pages -------------------------------------------------------------------------------------------------------------------------------------

/// A page of settings in the launcher: its name, and its rows in order.
pub struct Page {
    pub name: &'static str,
    pub ids: &'static [&'static str],
}
#[rustfmt::skip]
pub const PAGES: [Page; 6] = [
    Page { name: "Display", ids: &["FrameLimit", "InBetweenFrames", "FrameGeneration", "LowLatency", "WindowMode", "Monitor", "Resolution", "RefreshRate", "AspectRatio", "HdrOutput"] },
    Page { name: "Graphics", ids: &["QualityPreset", "GeometryDetail", "ShadowDistance", "TextureFiltering", "TextureDetail"] },
    Page { name: "Image", ids: &["FieldOfView", "CameraDistance", "AntiAliasing", "UpscaleMode", "DlssModel", "RenderScale", "Sharpness", "UiSize", "HudMargin", "HudArea"] },
    Page { name: "Effects", ids: &["MouseMotionBlur", "Bloom", "DepthOfField", "Vignette"] },
    Page { name: "Controls", ids: &["MouseSensitivity", "MouseSensitivityY", "InvertMouseX", "InvertMouseY", "ButtonPrompts"] },
    Page { name: "General", ids: &["AudioOutput", "AudioDevice", "PadSpeaker", "MuteBackground", "PauseBackground", "PerfOverlay", "SkipIntro", "LanguageRegion"] },
];
/// Settings the launcher shows otherwise than as a row of a page: beside the limit, on the page of saves, or as what it does itself at once.
pub const ELSEWHERE: &[&str] = &["FrameLimitNumber", "SaveFolder", "ImportSaves"];

/// Low Latency's choices: the port's own way works with every card, the third is its maker's where the driver has it (NVIDIA's Reflex, AMD's Anti-Lag 2).
pub fn low_latency(reflex: bool, anti_lag: bool) -> &'static [&'static str] {
    match (reflex, anti_lag) {
        (true, _) => &["Off", "On", "NVIDIA Reflex", "Reflex + Boost"],
        (_, true) => &["Off", "On", "AMD Anti-Lag 2"],
        _ => &["Off", "On"],
    }
}

// ---- Anti-aliasing and the presets ------------------------------------------------------------------------------------------------------------------------------

/// Anti-Aliasing: its codes, as pcsettings.txt keeps them, and their names.
pub const AA: [(u32, &str); 5] = [(0, "TAA"), (1, "Off"), (2, "DLSS"), (3, "FSR"), (4, "XeSS")];

/// The Quality Preset choice's options: 0 Custom, then the presets in order.
pub const PRESET_NAMES: [&str; 5] = ["Custom", "Low", "Medium", "High", "Ultra"];
/// The row's default, which Reset gives: High, whose settings are the settings' own defaults. (Custom until 2026-12-16: Reset showed it though nothing had changed.)
pub const PRESET_DEFAULT: u32 = 3;
/// Each preset's settings: (id, option). High is the PS5's own quality (the settings' defaults: the Visual Mode's render size, tessellation and texture filtering); Ultra
/// goes beyond it (the screen's own resolution, the finest tessellation, 16x filtering), Medium and Low trade detail for speed on modest GPUs (a lower render scale first:
/// the largest saving on the GPU) and on the CPU side (a shorter reach of the sun's shadows: fewer draws into its cascades). Shadows stay on: the title's own switches turn
/// them off altogether (the torches then light through walls).
pub const PRESETS: [&[(&str, u32)]; 4] = [
    // Low: 67% render scale, the title's PS4 Pro tessellation, the sun's shadows to 25 m.
    &[("RenderScale", 3), ("GeometryDetail", 1), ("ShadowDistance", 3), ("TextureFiltering", 0)],
    // Medium: 85%, the Performance mode's tessellation, the sun's shadows to 40 m.
    &[("RenderScale", 5), ("GeometryDetail", 2), ("ShadowDistance", 2), ("TextureFiltering", 0)],
    // High: as the PS5.
    &[("RenderScale", 0), ("GeometryDetail", 0), ("ShadowDistance", 0), ("TextureFiltering", 0)],
    // Ultra: 100% (the screen's resolution), the finest tessellation, 16x anisotropic filtering.
    &[("RenderScale", 6), ("GeometryDetail", 5), ("ShadowDistance", 0), ("TextureFiltering", 2)],
];
/// The preset these settings make (its option), 0 (Custom) when none does.
pub fn preset(value: impl Fn(&str) -> u32) -> u32 {
    PRESETS.iter().position(|p| p.iter().all(|(id, v)| value(id) == *v)).map_or(0, |i| i as u32 + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_setting_of_the_games_pages_is_in_the_launcher() {
        let ours: Vec<&str> = PAGES.iter().flat_map(|p| p.ids).chain(ELSEWHERE).copied().collect();
        let games: Vec<&str> = TAB.iter().chain(GRAPHICS).chain(GAME).copied().collect();
        for (i, id) in ours.iter().enumerate() {
            assert!(def(id).is_some() && !ours[..i].contains(id), "{id}");
        }
        for (i, id) in games.iter().enumerate() {
            assert!(def(id).is_some() && !games[..i].contains(id) && ours.contains(id), "{id}");
        }
        for d in DEFS {
            assert!(games.contains(&d.id) && ours.contains(&d.id), "{}", d.id);
        }
    }

    #[test]
    fn choices_are_what_they_say() {
        let options = |id: &str| match def(id).unwrap().kind { Choice(o, at) => { assert!((at as usize) < o.len(), "{id}"); o } _ => panic!("{id}") };
        assert_eq!(options("RenderScale")[1..], RENDER_SCALES.map(|p| format!("{p}%")));
        assert_eq!(options("UiSize"), UI_SIZES.map(|p| format!("{p}%")));
        assert_eq!(options("FrameLimit"), crate::display::LIMITS.map(|l| l.0));
        // The default preset is what the settings are at first, and no two are the same.
        let first = |id: &str| match def(id).unwrap().kind { Choice(_, at) => at, _ => panic!("{id}") };
        assert_eq!((preset(first), PRESET_NAMES[PRESET_DEFAULT as usize]), (PRESET_DEFAULT, "High"));
        for (i, p) in PRESETS.iter().enumerate() {
            assert!(p.iter().all(|(id, v)| (*v as usize) < options(id).len()));
            assert_eq!(preset(|id| p.iter().find(|x| x.0 == id).unwrap().1), i as u32 + 1);
        }
    }

    /// The owner's wish: short, and no colon or semicolon; and every one of them has its translations.
    #[test]
    fn texts_are_short_plain_and_listed() {
        let known: std::collections::HashSet<&str> = include_str!("words/en.txt").lines().collect();
        let mut texts: Vec<&str> = PAGES.iter().map(|p| p.name).chain(GAME_TEXTS.iter().copied()).chain(PRESET_NAMES).collect();
        for d in DEFS {
            assert!(d.label.chars().count() <= 22, "{}", d.label);
            texts.extend([d.label, d.help]);
            if let Choice(o, _) = d.kind {
                texts.extend(o);
            }
        }
        for t in texts {
            // (Shapes like 16:9 keep their colon; numbers and names need no translation.)
            let words = t.chars().filter(|c| c.is_ascii_lowercase()).count() > 1 && !["PlayStation", "Xbox", "XeSS", "Sonic / Atmos", "Native AA", "NVIDIA Reflex", "Reflex + Boost"].contains(&t);
            assert!(t.chars().count() <= 90 && (!words || !t.contains([':', ';'])), "{t}");
            assert!(!words || known.contains(t) || t.ends_with(" Surround"), "not in words/en.txt: {t}");
        }
    }
}
