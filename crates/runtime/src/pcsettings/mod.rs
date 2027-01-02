//! The PC settings, in the title's own SETTINGS screen: the port extends the title's menu data
//! (`ui/scripts/_cmn/uistartmenu.cgpr`) and its text (`text/common/_cmn/ui.<lang>.ctxt`) in
//! memory as the title loads them, with a PC tab and page built from the title's own (the
//! DISPLAY tab and page copied with their links, items copied from the title's own toggle,
//! choice and slider), so the title's UI draws, navigates and resets them like its own; the
//! values live in the port (`store`), answered at the title's own lookups. Nothing is drawn
//! over the game, and no game file is written: the title's files are read from the game tree
//! and the extended copies live in memory only. `DS_PC_MENU=0` serves the title's files as
//! they are.

pub mod bindings;
pub mod cgpr;
pub mod convar;
pub mod direct;
pub mod glyphs;
mod hud;
pub mod pointer;
pub mod popup;
pub mod presets;
pub mod saves;
pub mod wide;
pub mod prompts;
pub mod store;
pub mod value;

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use dsconfig::table::{self, Def, Kind};
use dsconfig::words::{capitals, say};
use value::{Body, Node, Payload, h};

/// The title's hash of a setting name: FNV-1a over the name in upper case (eboot+0xdd45d0).
pub fn setting_hash(name: &str) -> u32 {
    cgpr::fnv1a(name.to_ascii_uppercase().as_bytes())
}

/// A PC setting in the menu.
pub struct Item {
    /// `Setting_PC_<id>` is its key; `PC_<ID>`, `PC_<ID>_TIP`, `PC_<ID>_<n>` its text keys.
    pub id: String,
    pub label: String,
    pub tooltip: String,
    pub kind: ItemKind,
}

pub enum ItemKind {
    /// Off and On (the title's own `BOOL_OFF` and `BOOL_ON` text, in every language), an int
    /// setting of 0 or 1: the title's choice item, whose value shows from the first frame.
    Toggle(bool),
    /// One of what a setting of the port's table offers here (`offered`).
    Offered(&'static Def),
    /// A whole number from one to another, each an option. Kept as the number.
    Number { min: u32, max: u32, default: u32 },
    /// A trophy's state (Locked, Unlocked: the port answers it live, changes are ignored).
    Status(u32),
    /// The trophies of a grade unlocked: "k / all" (live, read-only).
    Count(char, u32),
    /// An action's key binding (`bindings`): every input as an option (live; a change rebinds).
    Binding(u16),
    /// An action's controller button (`bindings`): the pad buttons as options (live).
    PadBinding(u16),
    /// The audio output device: the system's default, then Windows' active devices (live).
    AudioDevice,
    /// The monitor (0), fullscreen resolution (1) or refresh rate (2): lists made at the start
    /// (`crate::display`; live, kept in display.txt).
    Display(u8),
    /// The Quality Preset (`presets`): Custom and the presets as options (live: the preset the
    /// settings match; a change sets its settings).
    Preset(Vec<String>),
    /// Kept in the file and no row of the port's pages: the languages, which the game has a page for (`languages`).
    Kept,
}

/// What a setting offers in this session: the numbers it is kept as (a share as a float's bits), and what the player reads of each. Made when the game's menu asks for it
/// first: what the graphics card can do is known by then, and a value of the player's own stands among the others.
pub fn offered(d: &'static Def) -> &'static [(u32, String)] {
    type List = &'static [(u32, String)];
    static ALL: Mutex<std::collections::BTreeMap<&'static str, List>> = Mutex::new(std::collections::BTreeMap::new());
    if let Some(l) = ALL.lock().get(d.id) {
        return l;
    }
    let now = store::value(&d.key());
    let mut l = match d.kind {
        Kind::Choice(_, at) if d.id == "LowLatency" => {
            let (reflex, anti_lag) = crate::latency::offers();
            table::offered(table::low_latency(reflex, anti_lag), at)
        }
        Kind::Choice(l, _) if d.id == "SaveFolder" => saves::offered(l),
        Kind::Choice(l, _) if d.id == "FrameGeneration" && crate::render::gpu().is_some() => table::generated(l, &crate::render::gpu().unwrap().caps.name),
        Kind::Choice(l, at) => table::offered(l, now.unwrap_or(at)),
        Kind::Share(l, at) => table::shares(l, now.map_or(at as f32 / 100.0, f32::from_bits)).into_iter().map(|(v, n)| (v.to_bits(), n)).collect(),
        Kind::Upscaling => upscalers().iter().map(|(c, n)| (*c, n.to_string())).collect(),
        _ => Vec::new(),
    };
    if d.id == "FrameLimit"
        && let Some(o) = l.iter_mut().find(|o| dsconfig::display::LIMITS.get(o.0 as usize) == Some(&0))
    {
        o.1 = table::display_rate(crate::display::rate());
    }
    let l: List = l.leak();
    // (While the menus are only looked at by the port itself, before there is a graphics card, nothing is kept.)
    if d.id == "LowLatency" || d.id == "FrameGeneration" || d.kind == Kind::Upscaling {
        if crate::render::gpu().is_none() {
            return l;
        }
    }
    ALL.lock().insert(d.id, l);
    l
}

impl Item {
    pub fn key(&self) -> String {
        format!("Setting_PC_{}", self.id)
    }
    fn text_key(&self, suffix: &str) -> String {
        format!("PC_{}{suffix}", self.id.to_ascii_uppercase())
    }
    /// The options' text keys, with their text in a language when the port adds it.
    fn options(&self, language: &str) -> Vec<(String, Option<String>)> {
        let t = |s: &str| Some(say(language, s));
        match &self.kind {
            ItemKind::Toggle(_) => vec![("BOOL_OFF".into(), None), ("BOOL_ON".into(), None)],
            ItemKind::Offered(d) => offered(d).iter().enumerate().map(|(i, o)| (self.text_key(&format!("_{i}")), t(&o.1))).collect(),
            ItemKind::Preset(opts) => opts.iter().enumerate().map(|(i, o)| (self.text_key(&format!("_{i}")), t(o))).collect(),
            ItemKind::Number { min, max, .. } => (*min..=*max).map(|n| (self.text_key(&format!("_{n}")), Some(n.to_string()))).collect(),
            ItemKind::Status(_) => vec![("PC_TROPHY_LOCKED".into(), t("Locked")), ("PC_TROPHY_UNLOCKED".into(), t("Unlocked"))],
            ItemKind::Count(g, all) => (0..=*all).map(|k| (format!("PC_TROPHY_COUNT_{g}_{k}"), Some(format!("{k} / {all}")))).collect(),
            ItemKind::Binding(_) => bindings::inputs().iter().enumerate().map(|(n, i)| (format!("PC_INPUT_{n}"), Some(bindings::label(*i, language)))).chain(std::iter::once(("PC_INPUT_PRESS".to_string(), t("Press a key")))).collect(),
            ItemKind::PadBinding(_) => bindings::pad_options(language).into_iter().enumerate().map(|(n, label)| (format!("PC_PAD_{n}"), Some(label))).collect(),
            ItemKind::AudioDevice => std::iter::once(("PC_AUDIODEVICE_0".to_string(), t("Automatic")))
                .chain(crate::audio::output_devices().iter().enumerate().map(|(k, (_, name))| {
                    // Long device names shortened for the value column.
                    let short: String = if name.chars().count() > 26 { name.chars().take(23).collect::<String>() + "..." } else { name.clone() };
                    (format!("PC_AUDIODEVICE_{}", k + 1), Some(short))
                }))
                .collect(),
            ItemKind::Display(k) => {
                let opts = match k {
                    // (A number and the screen's name.)
                    0 => crate::display::monitor_options().iter().map(|o| o.replacen(": ", " ", 1)).collect(),
                    1 => crate::display::resolution_options(),
                    _ => crate::display::refresh_options(),
                };
                opts.iter().enumerate().map(|(n, o)| (self.text_key(&format!("_{n}")), t(o))).collect()
            }
            ItemKind::Kept => Vec::new(),
        }
    }
    fn def(&self) -> store::Def {
        let (kind, default, live) = match &self.kind {
            ItemKind::Toggle(on) => (store::Kind::Int, *on as u32, None),
            ItemKind::Offered(d) => {
                let (kind, at) = match d.kind {
                    Kind::Share(_, at) => (store::Kind::Float, (at as f32 / 100.0).to_bits()),
                    Kind::Choice(_, at) => (store::Kind::Int, at),
                    _ => (store::Kind::Int, 0),
                };
                (kind, at, Some(store::Live::Offered(d)))
            }
            ItemKind::Number { min, max, default } => (store::Kind::Int, *default, Some(store::Live::Number(*min, *max))),
            ItemKind::Status(id) => (store::Kind::Int, 0, Some(store::Live::Trophy(*id))),
            ItemKind::Count(g, _) => (store::Kind::Int, 0, Some(store::Live::Count(*g))),
            ItemKind::Binding(a) => (store::Kind::Int, 0, Some(store::Live::Binding(*a))),
            ItemKind::PadBinding(a) => (store::Kind::Int, 0, Some(store::Live::PadBinding(*a))),
            ItemKind::AudioDevice => (store::Kind::Int, 0, Some(store::Live::AudioDevice)),
            ItemKind::Display(k) => (store::Kind::Int, 0, Some(store::Live::Display(*k))),
            ItemKind::Preset(_) => (store::Kind::Int, presets::DEFAULT, Some(store::Live::Preset)),
            ItemKind::Kept => (store::Kind::Int, 0, None),
        };
        store::Def { name: self.key(), kind, default, live }
    }
    /// How many options its row has, and which of them is the one it is at first. (None: neither is asked for.)
    fn choices(&self) -> (u32, u32) {
        match &self.kind {
            ItemKind::Toggle(on) => (2, *on as u32),
            ItemKind::Offered(d) => {
                let (l, at) = (offered(d), self.def().default);
                (l.len() as u32, l.iter().position(|o| o.0 == at).unwrap_or(0) as u32)
            }
            ItemKind::Number { min, max, default } => (max - min + 1, default - min),
            ItemKind::Status(_) => (2, 0),
            ItemKind::Count(_, all) => (all + 1, 0),
            ItemKind::Binding(_) => (bindings::capture_option() + 1, 0),
            ItemKind::PadBinding(_) => (bindings::pad_capture_option() + 1, 0),
            ItemKind::AudioDevice => (crate::audio::output_devices().len() as u32 + 1, 0),
            ItemKind::Display(k) => (match k {
                0 => crate::display::monitor_options().len(),
                1 => crate::display::resolution_options().len(),
                _ => crate::display::refresh_options().len(),
            } as u32, 0),
            ItemKind::Preset(opts) => (opts.len() as u32, presets::DEFAULT),
            ItemKind::Kept => (0, 0),
        }
    }
}

pub use dsconfig::settings::SHARPNESS;
/// Menu Size's and HUD Size's percentages, by their numbers.
pub const UI_SIZES: [u32; 6] = [100, 90, 80, 70, 60, 50];

/// The rows the PC tab's page shows. More are reached but never drawn: the four list openers were on 2026-11-13, Save and Quit to
/// Desktop on 2026-12-24.
#[cfg(test)]
const PAGE_ROWS: usize = 12;

/// A setting as an item of the menu. (Its names and texts, and what it can be, are in the table the launcher shows them from too, `dsconfig::table`.)
fn item(id: &str) -> Item {
    let d = table::def(id).unwrap_or_else(|| panic!("no PC setting {id}"));
    let kind = match d.kind {
        Kind::Toggle(on) => ItemKind::Toggle(on),
        Kind::Choice(..) | Kind::Share(..) | Kind::Upscaling => ItemKind::Offered(d),
        Kind::Language(_) => ItemKind::Kept,
        Kind::Number(min, max, default) => ItemKind::Number { min, max, default },
        Kind::Preset => ItemKind::Preset(table::PRESET_NAMES.map(String::from).to_vec()),
        Kind::Monitor => ItemKind::Display(0),
        Kind::Resolution => ItemKind::Display(1),
        Kind::RefreshRate => ItemKind::Display(2),
        Kind::AudioDevice => ItemKind::AudioDevice,
    };
    Item { id: d.id.into(), label: d.label.into(), tooltip: d.help.into(), kind }
}

/// The items of one of the table's pages.
fn page_items(page: &table::Page) -> Vec<Item> {
    // (Frame Generation where a maker's library for it is there and the device can run it, DLSS Model where DLSS is.)
    page.ids
        .iter()
        .filter(|id| **id != "FrameGeneration" || crate::render::generate::offers())
        .filter(|id| **id != "DlssModel" || crate::render::upscale::offers(crate::render::chosen::Kind::Dlss))
        .map(|id| item(id))
        .collect()
}

/// Every setting of the pages, offered here or not (what the file keeps of them).
fn all_items() -> Vec<Item> {
    table::DEFS.iter().map(|d| item(d.id)).collect()
}

/// Geometry Detail's tessellation by its numbers (density, fade-out start, smallest edge): None for the title's own, which goes by its Visual Mode; 1 Low as the title's PS4 Pro config
/// (misc/renderconfig_ps4_neo.txt), 2 and 3 as its PS5 modes', 4 High and 5 Max beyond them.
pub const GEOMETRY_DETAIL: [Option<(f32, f32, f32)>; 6] =
    [None, Some((5.0, 9.0, 0.05)), Some((8.0, 12.0, 0.04)), Some((13.0, 13.0, 0.04)), Some((18.0, 15.0, 0.02)), Some((24.0, 18.0, 0.015))];
/// Shadow Quality's points a side of each of the sun's shadow maps, by its numbers (the title's own 1024).
pub const SHADOW_SIZES: [u32; 4] = [1024, 512, 2048, 4096];

/// So many frames a second at most: 60 the title's own way, 0 as the display shows them, `u32::MAX` none. `aside`: the engine's frames needn't keep to it now, only what the window gets of them.
fn set_limit(fps: u32, aside: bool) {
    let now = if aside { u32::MAX } else { fps };
    crate::host::tune::set_default("frame_cap", if now == 60 || now == u32::MAX { 0 } else { now as u64 });
    crate::host::tune::set_default("uncapped", (now == 0 || now > 60) as u64);
    crate::render::present::beyond(fps == u32::MAX);
    crate::render::present::hurry(aside, fps);
}
/// The player's limit in frames a second (0: the display's rate, `u32::MAX`: none).
fn limit_set() -> u32 {
    dsconfig::display::limit_fps(store::value("Setting_PC_FrameLimit").unwrap_or(1), store::value("Setting_PC_FrameLimitNumber").unwrap_or(dsconfig::display::NUMBERS.2))
}
/// While a place loads (`loading`) no frame waits for the limit; the player's holds again after.
pub fn limit(aside: bool) {
    set_limit(limit_set(), aside);
}

/// Applies the PC settings to the title (its console variables, while the game runs) and to
/// the port; at start and after every change. Settings at their defaults leave the title's own.
pub fn apply() {
    let get = |id: &str| store::value(&format!("Setting_PC_{id}"));
    let aniso = match get("TextureFiltering") {
        Some(1) => 8,
        Some(2) => 16,
        Some(3) => 4,
        _ => 0,
    };
    crate::render::ANISO.store(aniso, std::sync::atomic::Ordering::Relaxed);
    crate::render::settings();
    crate::render::pool::choose(get("TextureDetail").unwrap_or(0).min(2));
    // Sharpening: the presenter's pass (amount x2: 1.00 moves a pixel twice its difference
    // from its neighbours' mean, within their range).
    let sharpen = SHARPNESS.get(get("Sharpness").unwrap_or(0) as usize).copied().unwrap_or(0.0);
    crate::render::present::SHARPEN.store((sharpen * 2.0).to_bits(), std::sync::atomic::Ordering::Relaxed);
    let sens = get("MouseSensitivity").map(f32::from_bits).filter(|v| v.is_finite() && *v > 0.0).unwrap_or(1.0);
    crate::input::PC_SENSITIVITY.store(sens.to_bits(), std::sync::atomic::Ordering::Relaxed);
    crate::input::PC_INVERT_Y.store(get("InvertMouseY") == Some(1), std::sync::atomic::Ordering::Relaxed);
    crate::input::PC_INVERT_X.store(get("InvertMouseX") == Some(1), std::sync::atomic::Ordering::Relaxed);
    // (Up and down as fast as from side to side, or so many percent of its own: a share of the other one there.)
    let vertical = get("MouseSensitivityUpDown").filter(|v| *v > 0).map_or(1.0, |v| v as f32 / 100.0 / sens);
    crate::input::PC_SENSITIVITY_Y.store(vertical.to_bits(), std::sync::atomic::Ordering::Relaxed);
    let chosen = |id: &str| get(id).and_then(|v| table::stands_for(id, v));
    crate::camhook::choose(chosen("FieldOfView"), chosen("CameraDistance"));
    prompts::MODE.store(get("ButtonPrompts").unwrap_or(0).min(3) as u8, std::sync::atomic::Ordering::Relaxed);
    crate::perfhud::set_mode(get("PerfOverlay").unwrap_or(0).min(2) as u8);
    let geo = GEOMETRY_DETAIL.get(get("GeometryDetail").unwrap_or(0) as usize).copied().flatten();
    convar::want("r_tessellationDensity", geo.map(|g| convar::float(g.0)));
    convar::want("r_tessellationFadeOutStart", geo.map(|g| convar::float(g.1)));
    convar::want("r_tessellationSmallestEdgeLength", geo.map(|g| convar::float(g.2)));
    // Shadow Distance: how far the sun's shadows reach, each level's own distances times this. Nearer than the title's: all of its maps smaller, so sharper as well, and fewer draws into them (the
    // largest block of commands at the heavy places, FINDINGS.md 2026-11-17). Further: only the last map larger, those before it as sharp as they were. (After another port's `quality.rs`.)
    let reach = table::stands_for("ShadowDistance", get("ShadowDistance").unwrap_or(0)).map(|p| p as f32 / 100.0);
    for (k, name) in ["sunShadowCascadeDistance0", "sunShadowCascadeDistance1", "sunShadowCascadeDistance2", "sunShadowCascadeDistance3", "sunShadowMaxDistance"].into_iter().enumerate() {
        convar::want_scaled(name, reach.filter(|r| *r < 1.0 || k >= 3));
    }
    crate::dispmode::SUN_REACH.store(reach.unwrap_or(1.0).max(1.0).to_bits(), std::sync::atomic::Ordering::Relaxed);
    crate::dispmode::SHADOWS.store(SHADOW_SIZES.get(get("ShadowQuality").unwrap_or(0) as usize).copied().unwrap_or(1024), std::sync::atomic::Ordering::Relaxed);
    // Detail Distance: the picture's height by which the title picks how detailed a model is and how small a thing may be to be drawn at all: 1080 lines on the PS5, however large it draws.
    convar::want("r_forceViewportHeightForPixelSizeCalc", get("DetailDistance").filter(|p| *p != 100).map(|p| 1080 * p / 100));
    // Upscaling by its code: an upscaler in the title's TAA's place (the TAA stays on: its dispatch is what they replace, its jitter what they need). It stays chosen while it is not ready yet: these settings
    // are first applied at the start, before the device that readies XeSS and FSR, and DLSS on a thread of its own a second or so after it; the title's TAA runs until then, and for good if it never is
    // (`upscale::active`). Until 0.1.6 a code whose upscaler was not ready fell back to the TAA here, which at the start it always was: a saved DLSS, FSR or XeSS never took effect after a restart, while the
    // menu still showed it (players' "DLSS not working", 2026-11-25).
    // (One that isn't here, as DLSS without NVIDIA's file: AMD's, which every card can do, stands in for it.)
    let maker = match get("Upscaling").unwrap_or(0) {
        m if m >= DLSS && !runs(m) => if runs(FSR) { FSR } else { 0 },
        m => m,
    };
    // Without one Anti-Aliasing says whether there is any (r_aaMethod: EAAMethods::Off 0, TAA 1).
    convar::want("r_aaMethod", (maker < DLSS && get("Smoothing") == Some(0)).then_some(0));
    // (`DS_UPSCALER` decides in development runs.)
    if std::env::var_os("DS_UPSCALER").is_none() { crate::render::chosen::choose(match maker {
        DLSS => "dlss",
        FSR => "fsr",
        XESS => "xess",
        _ => "off",
    }); }
    // (Not waited for: an emptied draw draws nothing, and the title's jobs stopped for the counts
    // in every frame: +9% at the slowest spot, 16 of 16 pairs (NATIVE-FINDINGS.md 2026-12-16).
    // `DS_COUNT_STOP=1`: the title's own.)
    convar::want("cullZeroIndexIndirectCalls", (std::env::var("DS_COUNT_STOP").ok().as_deref() != Some("1")).then_some(0));
    // (The engine compacts the index buffer of everything in view first, one dispatch an object, some 2,600 in a frame of the courtyard: work
    // a PC's card does better itself, and the renderer's cost is by the command. `DS_RENDER_INDEX_CULL=1` leaves it on, to compare.)
    let culled = std::env::var("DS_RENDER_INDEX_CULL").is_ok_and(|v| v.trim() == "1");
    convar::want("doIndexBufferCulling", (!culled).then_some(0));
    convar::want("doSunShadowIndexBufferCulling", (!culled).then_some(0));
    convar::want("r_bloomEnable", (get("Bloom") == Some(0)).then_some(0));
    convar::want("r_dofEnable", (get("DepthOfField") == Some(0)).then_some(0));
    let vignette_off = get("Vignette") == Some(0);
    convar::want("r_vignetteOverrideEnable", vignette_off.then_some(1));
    convar::want("r_vignetteScale", vignette_off.then(|| convar::float(0.0)));
    crate::hle::libs::audio2::OUTPUT_CHOICE.store(get("AudioOutput").unwrap_or(0).min(5), std::sync::atomic::Ordering::Relaxed);
    crate::background::MUTE.store(get("MuteBackground") == Some(1), std::sync::atomic::Ordering::Relaxed);
    crate::background::PAUSE.store(get("PauseBackground") == Some(1), std::sync::atomic::Ordering::Relaxed);
    // Frame Rate Limit: 30 FPS (`tune frame_cap` 30), 60 FPS (the original's: the title flips at
    // every 59.94 Hz vblank); above, none of the title's own (`tune uncapped`) and the number as
    // the cap, or none (the display's rate, or not even that: `render::present::beyond`). Set when
    // it changes (at start only away from the default), and as defaults: DS_FRAME_CAP and
    // DS_UNCAPPED, and scripts' `tune` lines, still decide where they are given.
    // (Kept as what it stands for: the frames a second, 0 the display's rate, `u32::MAX` none.)
    static FRAME_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(NOT_YET);
    const NOT_YET: u32 = u32::MAX - 7;
    let fps = limit_set();
    // (More than the title's own 60 a second.)
    let above = |fps: u32| fps == 0 || fps > 60;
    let was = FRAME_LIMIT.swap(fps, std::sync::atomic::Ordering::Relaxed);
    if was != fps && !(was == NOT_YET && fps == 60) {
        set_limit(fps, crate::loading::on());
        crate::info!("pc settings: Frame Rate Limit {}", match fps {
            0 => "the display's rate".to_string(),
            u32::MAX => "none".to_string(),
            n => format!("{n} a second"),
        });
        // (In exclusive fullscreen at the Automatic refresh rate the mode follows the limit:
        // a whole multiple of 60 Hz up to 60 frames a second, else the highest rate: `display`.)
        let uncapped_changed = above(fps) != (was != NOT_YET && above(was));
        if uncapped_changed && crate::host::window::window_mode() == 2 {
            crate::host::window::reapply_mode();
        }
    }
    for (at, id) in UI_SIZE.iter().zip(["HudSize", "UiSize"]) {
        at.store(UI_SIZES.get(get(id).unwrap_or(0) as usize).copied().unwrap_or(100), std::sync::atomic::Ordering::Relaxed);
    }
    // The picture's size in percent of the screen's: of an upscaler its quality's, which it brings up to the screen's, else Render Scale (`table::OWN_SIZE`: the title's own for its Visual Mode;
    // `dispmode::tick`).
    let percent = if maker >= DLSS { table::QUALITIES[(get("UpscalingQuality").unwrap_or(1) as usize).min(4)] } else { get("Scale").unwrap_or(100) };
    crate::dispmode::SCALE_PCT.store(percent, std::sync::atomic::Ordering::Relaxed);
    crate::render::present::V_SYNC.store(get("VSync").unwrap_or(2), std::sync::atomic::Ordering::Relaxed);
    crate::render::upscale::set_model(get("DlssModel").unwrap_or(0));
    crate::render::between::choose(get("InBetweenFrames").unwrap_or(1));
    // (More than the card can have, from another one or an older version: what it has.)
    crate::render::generate::setting(get("FrameGeneration").unwrap_or(0).min(crate::render::generate::most()));
    crate::latency::MODE.store(get("LowLatency").unwrap_or(1).min(3) as u8, std::sync::atomic::Ordering::Relaxed);
    // The window: applied when it changes (the window opens with it, `window_mode`).
    // `DS_FULLSCREEN` (0, 1 or 2; test runs) holds over the setting for the whole run, not only
    // at the window's opening: until 2026-12-01 the first application here turned a test's
    // window (`DS_FULLSCREEN=0`) into the dev settings' exclusive fullscreen on the user's screen.
    static WINDOW_MODE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
    let forced = std::env::var("DS_FULLSCREEN").ok().and_then(|v| v.trim().parse::<u32>().ok());
    if let Some(m) = forced.or_else(|| get("WindowMode")) {
        if WINDOW_MODE.swap(m, std::sync::atomic::Ordering::Relaxed) != m {
            crate::host::window::set_window_mode(m.min(2));
        }
    }
}

/// Each flip (the vblank thread, before `convar::tick`): at 0 the game's own Motion Blur is none at all. (Its own amount at 0 is no picture without blur: its exposure is a hundredth of a second at the least, and a
/// quick turn of the mouse smeared the picture by 150 pixels. Until 2026-12-28 the port had a setting of its own for that beside the game's.)
pub fn motion_blur_tick() {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static LAST: AtomicU8 = AtomicU8::new(u8::MAX);
    let Some(amount) = convar::now("r_motionBlurAmount").map(f32::from_bits) else { return };
    let none = amount < 0.005;
    if LAST.swap(none as u8, Relaxed) != none as u8 {
        convar::want("r_motionBlurEnable", none.then_some(0));
        crate::info!("pc settings: the game's Motion Blur at {amount:.2}{}", if none { ", none at all" } else { "" });
    }
}

/// What earlier versions of the port had settings for beside the game's own (`dsconfig::settings::Before`), until those have taken it over.
static BEFORE: Mutex<Option<dsconfig::settings::Before>> = Mutex::new(None);
/// What of the game's own was set from it, as it is now.
static HANDED: Mutex<Option<f32>> = Mutex::new(None);

/// At the entry of the title's function that hands its options to its menus (0xb4ec0): they have been read from what it kept, or are as they come. What the port had settings for until 2026-12-28 goes into them once,
/// so that nobody's game looks or sounds otherwise after an update; a new player starts without motion blur, as before.
pub extern "sysv64" fn published_hook(_regs: *const u64, _arg: u32) {
    let Some(b) = *BEFORE.lock() else { return };
    let mut handed = HANDED.lock();
    if let Some(now) = convar::now("r_motionBlurAmount").map(f32::from_bits).filter(|v| *handed != Some(*v)) {
        convar::put("r_motionBlurAmount", convar::float(now * b.blur));
        *handed = Some(now * b.blur);
    }
    if !crate::languages::options_read() {
        return;
    }
    if b.sounds {
        // (To the main speakers: the game's own Controller Audio Output.)
        convar::put("sound_screamPadSpeakerDest", 0);
    }
    if b.no_hdr
        && let Some(base) = crate::loader::main_module().map(|m| m.base)
    {
        // SAFETY: the title's own functions, on its own thread: its options, and the setter of its HDR switch.
        unsafe {
            let options: extern "sysv64" fn() -> u64 = std::mem::transmute(base + 0x445c70);
            let hdr: extern "sysv64" fn(u64, u32) = std::mem::transmute(base + 0x450d40);
            hdr(options(), 0);
        }
    }
    crate::info!("pc settings: the game's own settings have what the port's were: motion blur times {}, HDR {}, the controller's sounds {}", b.blur, if b.no_hdr { "off" } else { "as it is" }, if b.sounds { "from the speakers" } else { "as they are" });
    drop(handed);
    handed_over();
}
fn handed_over() {
    if BEFORE.lock().take().is_some() {
        store::set_value(dsconfig::settings::TAKEN, 1);
    }
}

/// Upscaling's codes (what pcsettings.txt keeps).
pub const DLSS: u32 = 2;
pub const FSR: u32 = 3;
pub const XESS: u32 = 4;

/// Whether an upscaler can run here, by its code (0: none is asked for).
fn runs(code: u32) -> bool {
    code < DLSS || crate::render::upscale::offers(upscaler(code))
}
/// The upscaler of a code.
pub fn upscaler(code: u32) -> crate::render::chosen::Kind {
    crate::render::chosen::Kind::parse(match code {
        DLSS => "dlss",
        FSR => "fsr",
        XESS => "xess",
        _ => "",
    })
}
/// The one the player's settings have.
pub fn upscaler_set() -> Option<crate::render::chosen::Kind> {
    store::value("Setting_PC_Upscaling").filter(|c| *c >= DLSS).map(upscaler)
}
/// Why the upscaler of a code can't be had, where somebody can do something about it.
pub fn upscaler_lack(code: u32) -> Option<crate::render::upscale::Lack> {
    crate::render::upscale::lack(upscaler(code))
}
/// Upscaling's list: none, and each maker's that can run here (codes and names). DLSS stands there on every card that can do it, with NVIDIA's file for it or without, and so does one that didn't start: whoever
/// chooses it then is told, and asked what to do about it (`crate::fetch`).
pub fn upscalers() -> Vec<(u32, &'static str)> {
    let l: Vec<(u32, &'static str)> = table::UPSCALERS.into_iter().filter(|(c, _)| runs(*c) || upscaler_lack(*c).is_some()).collect();
    if crate::render::gpu().is_some() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::info!("pc settings: Upscaling offers {}", l.iter().map(|(_, l)| *l).collect::<Vec<_>>().join(", ")));
    }
    l
}

/// Whether the title is told that the screen shows HDR while Windows' HDR is on there: always but in safe mode (an HDR swapchain is the display path most likely to differ between drivers). Whether it uses that is
/// its own switch's, on its Display Adjustment page.
pub fn hdr_allowed() -> bool {
    !SAFE.load(std::sync::atomic::Ordering::Relaxed)
}
static SAFE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// This start is the launcher's safe mode: every setting as it comes, but for the window's.
pub fn safe() -> bool {
    SAFE.load(std::sync::atomic::Ordering::Relaxed)
}

/// How large the interface is drawn (1.0: the original's): Menu Size while a menu is open or on its way, else HUD Size.
pub fn ui_size() -> f32 {
    let [hud, menu] = [0, 1].map(|k: usize| UI_SIZE[k].load(std::sync::atomic::Ordering::Relaxed));
    (if hud == menu || !crate::uistate::menus() { hud } else { menu }) as f32 / 100.0
}

/// The sizes now, in percent, the HUD's and the menus' (`apply`; read for each picture of the interface, `render::upscale`).
static UI_SIZE: [std::sync::atomic::AtomicU32; 2] = [const { std::sync::atomic::AtomicU32::new(100) }; 2];

/// The display safe area for the PC tab's HUD Margin (None: the whole screen).
pub fn safe_area() -> Option<f32> {
    let v = store::value("Setting_PC_HudMargin")?;
    HUD_MARGINS.get(v as usize).copied().filter(|r| *r < 1.0)
}

/// HUD Margin's safe-area ratios (the title draws its HUD inside that part of the screen).
pub const HUD_MARGINS: [f32; 5] = [1.0, 0.95, 0.9, 0.85, 0.8];

/// HUD Area's shapes (issue #33): the whole width, 16:9, 21:9 (the Aspect Ratio option's 21:9).
pub const HUD_AREAS: [f32; 3] = [0.0, 16.0 / 9.0, 64.0 / 27.0];

/// The share of the output's width the HUD keeps to (HUD Area, read when the HUD file loads);
/// None when it has the whole width (Full Width, or an output no wider than the area).
fn hud_area_fraction() -> Option<f32> {
    let a = *HUD_AREAS.get(store::value("Setting_PC_HudArea").unwrap_or(0) as usize)?;
    let (w, h) = crate::dispmode::output_size();
    let k = a / (w as f32 / h as f32);
    (a > 0.0 && k < 0.99).then_some(k)
}

/// The region value the game reads as `userDefinedParam1` once at boot (its release's own from param.json, `own`: 2 in the European release), which picks what it offers and where it goes online. (The languages
/// of all of them are offered whatever it is, `languages`; until 2026-12-28 a setting of the port's answered another region's.) `DS_APP_PARAM1=<n>` (a test) answers n.
pub fn region_param(own: i32) -> i32 {
    std::env::var("DS_APP_PARAM1").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(own)
}

/// The PC tab's Window Mode (0 windowed, 1 borderless, 2 exclusive fullscreen).
pub fn window_mode() -> Option<u32> {
    store::value("Setting_PC_WindowMode")
}

/// Tests (`pcstate`): each PC setting's stored value and what is in effect, then the title's
/// console variables.
pub fn state_report() {
    use std::sync::atomic::Ordering::Relaxed;
    let v = |id: &str| store::value(&format!("Setting_PC_{id}")).map_or("-".to_string(), |x| x.to_string());
    let f = |id: &str| store::value(&format!("Setting_PC_{id}")).map_or("-".to_string(), |x| format!("{:.2}", f32::from_bits(x)));
    let up = crate::render::chosen::choice();
    let lines = [
        format!("WindowMode {} (window in mode {})", v("WindowMode"), crate::host::window::window_mode()),
        format!("HDR allowed {}, output range {}", hdr_allowed(), crate::hle::libs::videoout::dynamic_range()),
        format!("AspectRatio {} (output {:?})", v("AspectRatio"), crate::dispmode::output_size()),
        format!("Scale {} (upscaler in use {}, output {:?}, render {:?})", v("Scale"), crate::render::upscale::active(), crate::dispmode::upscale_output(), crate::dispmode::render_size()),
        format!("VSync {}, InBetweenFrames {}, FrameGeneration {}", v("VSync"), v("InBetweenFrames"), v("FrameGeneration")),
        format!("Sharpness {} (amount {:.2})", v("Sharpness"), f32::from_bits(crate::render::present::SHARPEN.load(Relaxed))),
        format!("MouseSensitivity {} (in effect {:.2})", f("MouseSensitivity"), f32::from_bits(crate::input::PC_SENSITIVITY.load(Relaxed))),
        format!("InvertMouseY {} (in effect {})", v("InvertMouseY"), crate::input::PC_INVERT_Y.load(Relaxed)),
        format!("AudioOutput {} (in effect {})", v("AudioOutput"), crate::hle::libs::audio2::OUTPUT_CHOICE.load(Relaxed)),
        format!("QualityPreset (shown {})", presets::current()),
        format!("GeometryDetail {}", v("GeometryDetail")),
        format!("ShadowQuality {} ({} points), ShadowDistance {}, DetailDistance {}", v("ShadowQuality"), crate::dispmode::SHADOWS.load(Relaxed), v("ShadowDistance"), v("DetailDistance")),
        format!("TextureFiltering {} (anisotropy {})", v("TextureFiltering"), crate::render::ANISO.load(Relaxed)),
        format!("TextureDetail {}", v("TextureDetail")),
        format!("Upscaling {}, UpscalingQuality {}, Smoothing {} (upscaler {up:?})", v("Upscaling"), v("UpscalingQuality"), v("Smoothing")),
        format!("Bloom {} / Vignette {}", v("Bloom"), v("Vignette")),
        format!("FrameLimit {} (frame cap {}, uncapped {})", v("FrameLimit"), crate::host::tune::frame_cap(), crate::host::tune::uncapped()),
        format!("PerfOverlay {} ({})", v("PerfOverlay"), crate::perfhud::status()),
        format!("UiSize {}, HudSize {} (scale {:.2})", v("UiSize"), v("HudSize"), ui_size()),
        format!("HudMargin {} (safe area {:?}), HudArea {} (fraction {:?})", v("HudMargin"), safe_area(), v("HudArea"), hud_area_fraction()),
        format!("ButtonPrompts {} (in effect {})", v("ButtonPrompts"), prompts::MODE.load(Relaxed)),
        format!("SkipIntro {} / SaveFolder {} / ImportSaves {} / Language {}, Subtitles {}, Voices {}", v("SkipIntro"), v("SaveFolder"), v("ImportSaves"), v("Language"), v("Subtitles"), v("Voices")),
    ];
    crate::info!("pc settings: state: {}", lines.join("; "));
    convar::report();
}

/// A tab the port adds to the SETTINGS screen (a copy of DISPLAY's tab and page).
pub struct Tab {
    /// Its copies' salt and the tab entity's name.
    pub id: &'static str,
    /// The page's scene name (DISPLAY's `DisplaySettings` replaced: unique).
    pub scene: &'static str,
    pub label: (&'static str, &'static str),
    pub tooltip: (&'static str, &'static str),
    pub items: Vec<Item>,
}

/// The tabs, in order before EXIT GAME: PC, then the trophies.
pub fn tabs() -> Vec<Tab> {
    let mut v = vec![Tab {
        id: "PCTab",
        scene: "PCSettings",
        label: ("PC_SETTINGS_HEADING", "PC"),
        tooltip: ("PC_SETTINGS_TOOLTIP_TAB", "Settings of the PC version."),
        // (Its rows open the table's pages: `lists`.)
        items: Vec::new(),
    }];
    let trophies = trophy_items();
    if !trophies.is_empty() {
        v.push(Tab {
            id: "PCTrophies",
            scene: "PCTrophies",
            label: ("PC_TROPHIES_HEADING", "Trophies"),
            tooltip: ("PC_TROPHIES_TOOLTIP_TAB", "The trophies you have and those to come."),
            items: trophies,
        });
    }
    v
}

fn grade_name(g: char) -> &'static str {
    match g {
        'P' => "Platinum",
        'G' => "Gold",
        'S' => "Silver",
        _ => "Bronze",
    }
}

/// The TROPHIES tab: how many of each grade are unlocked (live); the opener of the full list
/// (`trophy_browser`) is placed above them.
fn trophy_items() -> Vec<Item> {
    ['P', 'G', 'S', 'B']
        .into_iter()
        .filter_map(|g| {
            let (_, all) = crate::achievements::count(g);
            (all > 0).then(|| Item {
                id: format!("TrophyCount{g}"),
                label: format!("{} Trophies", grade_name(g)),
                tooltip: "How many of these you have.".into(),
                kind: ItemKind::Count(g, all),
            })
        })
        .collect()
}

/// The full list's rows: (text key prefix, name, heading, detail) per trophy, hidden ones masked
/// until unlocked (as at this start).
fn trophy_rows(language: &str) -> Vec<(String, String, String, String)> {
    crate::achievements::list()
        .into_iter()
        .map(|(t, at)| {
            let shown = !t.hidden || at.is_some();
            let name = if shown { t.name.clone() } else { say(language, "Hidden Trophy") };
            let heading = format!("{} - {}", say(language, grade_name(t.grade)), say(language, if at.is_some() { "Unlocked" } else { "Locked" }));
            let detail = if shown { t.detail.replace(['\n', '\r'], " ") } else { say(language, "Its name shows once you earn it.") };
            (format!("PC_TROPHY_{:02}", t.id), name, heading, detail)
        })
        .collect()
}

/// The PC settings' values (local-data/pcsettings.txt); the trophies' rows read their state.
pub fn init(path: std::path::PathBuf, safe: bool) {
    // The audio device chosen before (its endpoint id), when Windows still lists it.
    if let Some(Ok(id)) = (!safe).then(|| std::fs::read_to_string(path.with_file_name("audio-device.txt"))) {
        let id = id.trim().to_string();
        if !id.is_empty() && crate::audio::output_devices().iter().any(|d| d.0 == id) {
            crate::audio::set_output_device(Some(id));
        }
    }
    let mut defs: Vec<store::Def> = tabs().iter().flat_map(|t| t.items.iter().map(Item::def)).collect();
    defs.extend(all_items().iter().map(Item::def));
    defs.extend(binding_items().iter().map(Item::def));
    defs.extend(pad_binding_items().iter().map(Item::def));
    // Whether a setting does anything as the others are: greyed out otherwise (`table::idle`).
    defs.extend(table::IDLE.map(|id| store::Def { name: works(id), kind: store::Kind::Int, default: 0, live: Some(store::Live::Works(id)) }));
    defs.push(store::Def { name: dsconfig::settings::TAKEN.into(), kind: store::Kind::Int, default: 0, live: None });
    // The achievement pop-up's (`popup`, `hud`).
    defs.push(store::Def { name: popup::SETTING.into(), kind: store::Kind::Int, default: 0, live: Some(store::Live::Popup) });
    defs.push(store::Def { name: popup::NAME_SETTING.into(), kind: store::Kind::Int, default: 0, live: Some(store::Live::PopupName) });
    defs.push(store::Def { name: popup::TITLE_SETTING.into(), kind: store::Kind::Int, default: 0, live: Some(store::Live::PopupTitle) });
    for (w, name) in [prompts::SHOWN_PS, prompts::SHOWN_NOT_KB, prompts::SHOWN_NOT_XB, prompts::SHOWN_KB, prompts::SHOWN_XB].into_iter().enumerate() {
        defs.push(store::Def { name: name.into(), kind: store::Kind::Int, default: 0, live: Some(store::Live::Prompts(w as u8)) });
    }
    SAFE.store(safe, Ordering::Relaxed);
    if safe {
        store::init_session(defs, &[("Setting_PC_WindowMode", 0)]);
    } else {
        *BEFORE.lock() = dsconfig::settings::before(&files::read_text(&path).ok().flatten().unwrap_or_default());
        store::init(path, defs);
    }
    apply();
}

/// The name of the menu's question whether a setting does anything now.
fn works(id: &str) -> String {
    format!("Setting_PC_Works_{id}")
}
/// The answer (`store::Live::Works`).
pub fn does(id: &str) -> bool {
    let (w, h) = crate::dispmode::output_size();
    table::idle(id, |id| store::value(&format!("Setting_PC_{id}")).unwrap_or(0), crate::display::monitor_options().len().saturating_sub(1), w as f32 / h.max(1) as f32 > 1.8).is_none()
}

/// The settings the title reported changed (hash -> the value's 32 bits), latest first seen.
static CHANGED: Mutex<Option<HashMap<u32, u32>>> = Mutex::new(None);
static CHANGES: AtomicU64 = AtomicU64::new(0);

/// Names for the log: the title's settings and the PC menu's.
fn setting_name(hash: u32) -> Option<String> {
    const TITLE: &[&str] = &[
        "Setting_Accessibility_AdaptiveTriggers", "Setting_Accessibility_ColorBlindness", "Setting_Accessibility_DialogueBoost",
        "Setting_Accessibility_HUDBacking", "Setting_Accessibility_HapticMode", "Setting_Accessibility_HapticVibration",
        "Setting_Accessibility_MonoSound", "Setting_Accessibility_SoundBalance", "Setting_Accessibility_SubtitlesBacking",
        "Setting_AutoEquip_Items", "Setting_Bow_Aim_Toggle", "Setting_Brightness", "Setting_CameraEnableReset", "Setting_CameraHorizAxes",
        "Setting_CameraMode", "Setting_CameraShake", "Setting_CameraSpeed", "Setting_CameraVerticalAxes", "Setting_Camera_VerticalAxes",
        "Setting_Contrast", "Setting_ControllerAudio", "Setting_ControllerAudioMode", "Setting_EnableHDR", "Setting_GameplayFilmGrain",
        "Setting_HelmetArmor_Visibility", "Setting_MidnightMode", "Setting_MotionBlur", "Setting_MusicVolume", "Setting_NetworkPassword",
        "Setting_NetworkPasswordEnabled", "Setting_PlayOnline", "Setting_PlayerOffset", "Setting_SFXVolume", "Setting_Saturation",
        "Setting_ShowBlood", "Setting_ShowHUD", "Setting_ShowHUD_EnemyStatus", "Setting_ShowHUD_Equipment",
        "Setting_ShowHUD_ItemNotifications", "Setting_ShowHUD_SoulCounter", "Setting_ShowHUD_StatusBars", "Setting_ShowSubtitles",
        "Setting_SpeakerMode", "Setting_TotalPlayTime", "Setting_TouchPadLeft", "Setting_TouchPadRight", "Setting_VibrationStrength",
        "Setting_VisualMode", "Setting_VoiceVolume",
    ];
    if let Some(n) = TITLE.iter().find(|n| setting_hash(n) == hash) {
        return Some(n.to_string());
    }
    tabs().iter().flat_map(|t| t.items.iter()).chain(&all_items()).map(Item::key).find(|k| setting_hash(k) == hash)
}

/// Hook at the entry of the title's handler of a changed setting (eboot+0xb4700, an observer
/// its settings registry calls: rsi the setting, its name hash at +8, its value at +0x10):
/// logged (read-only).
pub extern "sysv64" fn changed_hook(regs: *const u64, _arg: u32) {
    let rec = unsafe { *regs.add(6) };
    if rec < 0x10000 {
        return;
    }
    let hash = unsafe { ((rec + 8) as *const u32).read_volatile() };
    let value = unsafe { ((rec + 0x10) as *const u32).read_volatile() };
    if hash == setting_hash("Setting_MotionBlur") {
        // (The player's own hand: nothing goes over that any more.)
        handed_over();
    }
    let n = CHANGES.fetch_add(1, Ordering::Relaxed);
    let prev = CHANGED.lock().get_or_insert_with(Default::default).insert(hash, value);
    if n < 400 && prev != Some(value) {
        let name = setting_name(hash).unwrap_or_else(|| format!("#{hash:08x}"));
        crate::info!("setting changed: {name} = {value:#x} ({}) [record {rec:#x}]", f32::from_bits(value));
    }
}

const START_MENU: &str = "/app0/ui/scripts/_cmn/uistartmenu.cgpr";
/// The title menu (Continue, Load Game, New Game, Settings, Gallery): Exit Game added (`quit`).
const FRONT_END: &str = "/app0/ui/scripts/_cmn/uifrontend.cgpr";
const HUD: &str = "/app0/ui/scripts/_cmn/uihud.cgpr";
const GLOBAL: &str = "/app0/ui/scripts/_cmn/uiglobal.cgpr";
/// UI files whose directly drawn button icons get keyboard and Xbox copies (`prompts::variants`).
const ICON_FILES: &[&str] = &[
    "/app0/ui/scripts/_cmn/uimovies.cgpr",
    "/app0/ui/scripts/_cmn/uicharactercreator.cgpr",
    "/app0/ui/scripts/_cmn/uishops.cgpr",
    "/app0/ui/scripts/_cmn/uistorage.cgpr",
];
const TEXT_DIR: &str = "/app0/text/common/_cmn/ui.";

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_PC_MENU").ok().as_deref() != Some("0"))
}

/// The interface's canvas, when it is not 16:9 (the UI files then adapted: wider, or higher as at 16:10).
fn other_canvas() -> Option<(f32, f32)> {
    let c = crate::dispmode::canvas();
    (!(0.99..=1.01).contains(&(c.0 / c.1 / (16.0 / 9.0)))).then_some(c)
}

/// The black screen between two screens (`wide::fade`).
const FADE: &str = "/app0/cp11demonssouls/dvdroot/menu/fade.drb";

fn ui_file(guest: &str) -> bool {
    guest.starts_with("/app0/ui/scripts/") && guest.ends_with(".cgpr")
}

/// Whether the port extends this guest path (a cheap test: every file lookup asks).
fn extends(guest: &str) -> bool {
    guest == START_MENU || guest == FRONT_END || guest == HUD || guest == GLOBAL || ICON_FILES.contains(&guest) || (guest.starts_with(TEXT_DIR) && guest.ends_with(".ctxt")) || prompts::serves(guest) || ((ui_file(guest) || guest == FADE) && other_canvas().is_some())
}

static GENERATED: Mutex<Option<HashMap<String, Option<Arc<Vec<u8>>>>>> = Mutex::new(None);

/// The content the port serves for a game file it extends, built from the game's own file the
/// first time the title asks for it; `None`: the game's file as it is (not extended, or the
/// build failed, which is logged).
pub fn generated(guest: &str) -> Option<Arc<Vec<u8>>> {
    if !extends(guest) || !enabled() {
        return None;
    }
    if let Some(v) = GENERATED.lock().as_ref().and_then(|m| m.get(guest).cloned()) {
        return v;
    }
    let built = (|| {
        // Files the port adds (its button prompts' glyph textures): no original.
        if prompts::serves(guest) {
            return prompts::texture(guest);
        }
        let orig = crate::hle::kernel::fs::read_file(guest).map_err(|e| if e.kind() == std::io::ErrorKind::NotFound { "not in the game tree" } else { "unreadable" })?;
        if guest == START_MENU {
            start_menu(&orig)
        } else if guest == FRONT_END {
            // (The title menu as it is when Exit Game cannot be added: still adapted to a wide
            // output below, the review of 2026-11-26 night.)
            match front_end(&orig) {
                Ok(d) => Ok(d),
                Err(e) => {
                    crate::warn!("pc settings: the title menu without Exit Game ({e})");
                    Ok(orig)
                }
            }
        } else if guest == HUD {
            hud::build(&orig)
        } else if guest == GLOBAL {
            prompts::extend_global(&orig)
        } else if ICON_FILES.contains(&guest) {
            prompts::extend_icons(&orig)
        } else if ui_file(guest) || guest == FADE {
            Ok(orig)
        } else {
            Ok(text(&orig, language_of(guest)))
        }
    })();
    // An output of another shape: the UI's 16:9 elements centred, its full-screen fills as large as it.
    let built = match (built, other_canvas()) {
        (Ok(d), Some(k)) if ui_file(guest) => match wide::adapt(&d, k) {
            Ok((out, centred, widened)) => {
                crate::info!("wide screen: {guest}: {centred} 16:9 frames centred, {widened} fills widened");
                Ok(out)
            }
            Err(e) => {
                crate::warn!("wide screen: {guest} not adapted: {e}");
                Ok(d)
            }
        },
        (Ok(d), Some(k)) if guest == FADE => match wide::fade(&d, k) {
            Ok(out) => {
                crate::info!("wide screen: {guest}: the black screen between two screens is as large as the picture");
                Ok(out)
            }
            Err(e) => {
                crate::warn!("wide screen: {guest} not fitted: {e}");
                Ok(d)
            }
        },
        (b, _) => b,
    };
    // HUD Area: the HUD's edge-anchored scenes in the middle of a wide output.
    let built = match (built, hud_area_fraction()) {
        (Ok(d), Some(k)) if guest == HUD => match wide::hud_area(&d, k) {
            Ok((out, scenes)) => {
                crate::info!("hud area: {} of the output's width for {}", k, scenes.join(", "));
                Ok(out)
            }
            Err(e) => {
                crate::warn!("hud area: the HUD keeps the whole width ({e})");
                Ok(d)
            }
        },
        (b, _) => b,
    };
    let v = match built {
        Ok(d) => {
            crate::info!("pc settings: {guest} extended in memory ({} bytes)", d.len());
            Some(Arc::new(d))
        }
        Err(e) => {
            crate::warn!("pc settings: {guest} served as it is: {e}");
            None
        }
    };
    GENERATED.lock().get_or_insert_with(Default::default).insert(guest.to_string(), v.clone());
    v
}

/// The template item of each kind in the DISPLAY page, with its setting key and text keys.
struct Template {
    entity: &'static str,
    setting: &'static str,
    label: &'static str,
    tooltip: &'static str,
}

const CHOICE: Template = Template { entity: "VisualMode", setting: "Setting_VisualMode", label: "SETTINGS_ENTRY_VISUAL_MODE", tooltip: "SETTINGS_TOOLTIP_DISPLAY_VISUAL_MODE" };

/// Data source fields (FNV-1a of their names where known).
const DS_ENTRIES: [u32; 2] = [0x3b8e_9522, 0xc5ad_cd62]; // int, float (`Floats`)
const F_DEFAULT: u32 = 0x8d03_b720;
const F_BINDING: u32 = 0xc127_7787;
const F_BINDING_DEFAULT: u32 = 0xcd09_3f9f;
const F_OPTIONS: u32 = 0xbe5e_3fad;

fn raw_u32(v: u32) -> Node {
    Node::Raw(v.to_le_bytes().to_vec())
}

/// Sets `Value` inside an object field (`{Value: ...}`), or the field itself when it is raw.
fn set_value(n: &mut Node, v: Node) {
    match n {
        Node::Obj { fields, .. } => {
            if let Some((_, x)) = fields.iter_mut().find(|(k, _)| *k == h("Value")) {
                *x = v;
            }
        }
        other => *other = v,
    }
}

/// The item's data source entry: defaults, range and options for the item's kind.
fn edit_data_source(p: &mut Payload, item: &Item) -> Result<(), String> {
    let Body::Fields(fields) = &mut p.value.body else { return Err("data source without fields".into()) };
    let (_, entries) = fields.iter_mut().find(|(k, _)| DS_ENTRIES.contains(k)).ok_or("no data source entries")?;
    let Node::Structs(entries) = entries else { return Err("data source entries not an array".into()) };
    let e = entries.first_mut().ok_or("empty data source")?;
    fn fld(e: &mut [(u32, Node)], k: u32) -> Result<&mut Node, String> {
        e.iter_mut().find(|(x, _)| *x == k).map(|(_, v)| v).ok_or_else(|| format!("no field {k:#x}"))
    }
    let (n, at) = item.choices();
    let (default, min, max) = (raw_u32(at), Some(raw_u32(0)), Some(raw_u32(n.max(1) - 1)));
    *fld(e, F_DEFAULT)? = default.clone();
    if let Some(b) = fld(e, F_BINDING)?.field_mut(F_BINDING_DEFAULT) {
        set_value(b, default);
    }
    if let Some(m) = min {
        set_value(fld(e, h("MinValue"))?, m);
    }
    if let Some(m) = max {
        set_value(fld(e, h("MaxValue"))?, m);
    }
    let opts = item.options("en");
    if !opts.is_empty() {
        let (_, o) = e.iter_mut().find(|(k, _)| *k == F_OPTIONS).ok_or("no options")?;
        let Node::Structs(list) = o else { return Err("options not an array".into()) };
        let first = list.first().cloned().ok_or("no option to copy")?;
        let mut out = Vec::new();
        for (i, (key, _)) in opts.iter().enumerate() {
            let mut s = first.clone();
            for (k, v) in s.iter_mut() {
                if *k == h("Value") {
                    set_value(v, raw_u32(i as u32));
                } else if *k == h("Description") {
                    if let Some(kn) = v.field_mut(h("Key")) {
                        *kn = Node::Str(key.clone().into_bytes());
                    }
                }
            }
            out.push(s);
        }
        *list = out;
    }
    Ok(())
}

/// An item copied from its kind's template, with its own key, text, defaults and options.
fn build_item(f: &mut cgpr::File, template: &cgpr::Entity, t: &Template, item: &Item) -> Result<cgpr::Entity, String> {
    build_item_with(f, template, t, item, &[])
}

/// `build_item` with more whole-string replacements.
fn build_item_with(f: &mut cgpr::File, template: &cgpr::Entity, t: &Template, item: &Item, extra: &[(Vec<u8>, Vec<u8>)]) -> Result<cgpr::Entity, String> {
    let mut repl = vec![
        (t.setting.as_bytes().to_vec(), item.key().into_bytes()),
        (t.label.as_bytes().to_vec(), item.text_key("").into_bytes()),
        (t.tooltip.as_bytes().to_vec(), item.text_key("_TIP").into_bytes()),
    ];
    repl.extend_from_slice(extra);
    let first_new = f.comps.len();
    let mut e = cgpr::clone_entity(&mut f.comps, template, &repl, &cgpr::salt(&format!("PCItem_{}", item.id)));
    e.name = format!("PC_{}", item.id).into_bytes();
    // The copy's own data source (copied: it holds the key).
    let mut used = Vec::new();
    cgpr::comp_indices(&e, &mut used);
    let mut edited = false;
    for &i in &used {
        let i = i as usize;
        if i < first_new {
            continue;
        }
        let Some(mut p) = Payload::parse(&f.comps[i].payload) else { continue };
        let is_ds = matches!(&p.value.body, Body::Fields(fl) if fl.iter().any(|(k, _)| DS_ENTRIES.contains(k)));
        if is_ds {
            edit_data_source(&mut p, item)?;
            f.comps[i].payload = p.ser();
            edited = true;
        }
    }
    if !edited {
        return Err(format!("{}: no data source in the copy", item.id));
    }
    // One that can do nothing is grey then, as the title's own are.
    if table::IDLE.contains(&item.id.as_str()) {
        let made = greying(f).and_then(|(cat, mut p)| match p.value.replace_str(b"Setting_ShowSubtitles", works(&item.id).as_bytes()) {
            1 => Ok(cgpr::Component { cat, payload: p.ser() }),
            n => Err(format!("a condition with {n} settings")),
        });
        match made {
            Ok(c) => {
                f.comps.push(c);
                e.comps.push((cgpr::salted(&e.guid, &cgpr::salt("PCWorks")), (f.comps.len() - 1) as u32));
            }
            Err(e) => crate::warn!("pc settings: {} is never grey ({e})", item.id),
        }
    }
    // Nothing of the template's own key or text may remain in the copy.
    for &i in &used {
        let pl = &f.comps[i as usize].payload;
        for s in [t.setting, t.label, t.tooltip] {
            if cgpr::contains(pl, &cgpr::lstr(s)) {
                return Err(format!("{}: the copy still names {s}", item.id));
            }
        }
    }
    Ok(e)
}

/// What greys out a row while a setting is off: the condition the LANGUAGE page has on the subtitles' backing, by the switch for the subtitles.
fn greying(f: &cgpr::File) -> Result<(u32, Payload), String> {
    let page = f.roots.iter().find_map(|r| r.find("SubtitlesBacking")).ok_or("no subtitles' backing")?;
    let i = page.comps.iter().map(|(_, i)| *i as usize).find(|i| Payload::parse(&f.comps[*i].payload).is_some_and(|p| p.value.hash == h("EnabledCondition"))).ok_or("no condition on it")?;
    let p = Payload::parse(&f.comps[i].payload).ok_or("condition unreadable")?;
    if p.links.iter().any(|l| !l.is_empty()) {
        return Err("the condition has links".into());
    }
    Ok((f.comps[i].cat, p))
}

/// The full trophy list: the title's HELP screen (`HelpMenu`, a scrolling list with a heading
/// and a description beside it) copied with the GAME page's item that opens it (their one link
/// remapped), a row per trophy copied from a plain topic row (name, grade and state as the
/// heading, the detail as the description, no movie). Returns the opener; the screen is added
/// as a root.
fn trophy_browser(f: &mut cgpr::File, rows: &[(String, String, String, String)]) -> Result<cgpr::Entity, String> {
    let help_i = f.roots.iter().position(|r| r.name == b"HelpMenu").ok_or("no HELP screen")?;
    let pages_ri = f.roots.iter().position(|r| r.path_to("SettingsPages").is_some()).ok_or("no SettingsPages")?;
    let pages_path = f.roots[pages_ri].path_to("SettingsPages").unwrap();
    let game_scene = cgpr::lstr("GameSettings");
    let game_pi = {
        let pages = f.roots[pages_ri].at(&pages_path);
        pages
            .kids
            .iter()
            .position(|p| p.comps.iter().any(|(_, idx)| f.comps.get(*idx as usize).is_some_and(|c| cgpr::contains(&c.payload, &game_scene))))
            .ok_or("no GAME page")?
    };
    let mut game_path = pages_path.clone();
    game_path.push(game_pi);
    let opener_rel = f.roots[pages_ri].at(&game_path).path_to("HelpMenu").ok_or("no HELP item")?;
    let mut opener_path = game_path.clone();
    opener_path.extend(opener_rel);
    let repl = vec![
        (b"SETTINGS_ENTRY_HELP_MENU".to_vec(), b"PC_TROPHIES_OPEN".to_vec()),
        (b"SETTINGS_TOOLTIP_ACCESSIBILITY_HELP_MENU".to_vec(), b"PC_TROPHIES_OPEN_TIP".to_vec()),
        (b"HelpMenu".to_vec(), b"PCTrophyList".to_vec()),
        (b"HelpMenuRoot".to_vec(), b"PCTrophyListRoot".to_vec()),
        (b"HELP_MENU_HEADING_MAIN".to_vec(), b"PC_TROPHIES_HEADING".to_vec()),
    ];
    let salt = cgpr::salt("PCTrophyList");
    let mut copies = cgpr::clone_group(&mut f.comps, &[f.roots[pages_ri].at(&opener_path), &f.roots[help_i]], &repl, &salt);
    let mut screen = copies.pop().unwrap();
    let mut opener = copies.pop().unwrap();
    opener.name = b"PC_TrophiesOpen".to_vec();
    screen.name = b"PCTrophyList".to_vec();
    // The rows: copies of a plain topic (a Frame without a section heading in its SettingsValue).
    let mc_rel = screen.path_to("MenuContents").ok_or("no list")?;
    let (frame, value) = {
        let mc = screen.at(&mc_rel);
        let k = (0..mc.kids.len().saturating_sub(1))
            .step_by(2)
            .find(|&k| mc.kids[k].name == b"Frame" && mc.kids[k + 1].name == b"SettingsValue" && mc.kids[k + 1].kids.is_empty())
            .ok_or("no plain topic row")?;
        (mc.kids[k].clone(), mc.kids[k + 1].clone())
    };
    // The template row's own keys and movie.
    let mut strings = Vec::new();
    let mut idx = Vec::new();
    cgpr::comp_indices(&frame, &mut idx);
    for i in idx {
        if let Some(p) = Payload::parse(&f.comps[i as usize].payload) {
            fn walk(n: &Node, out: &mut Vec<String>) {
                match n {
                    Node::Str(b) => out.push(String::from_utf8_lossy(b).into_owned()),
                    Node::Obj { fields, .. } => fields.iter().for_each(|(_, v)| walk(v, out)),
                    Node::List(l) => l.iter().for_each(|t| {
                        if let Body::Fields(fl) = &t.body {
                            fl.iter().for_each(|(_, v)| walk(v, out))
                        }
                    }),
                    Node::Structs(st) => st.iter().flatten().for_each(|(_, v)| walk(v, out)),
                    Node::Raw(_) => {}
                }
            }
            if let Body::Fields(fl) = &p.value.body {
                fl.iter().for_each(|(_, v)| walk(v, &mut strings));
            }
        }
    }
    let find = |pre: &str| strings.iter().find(|s| s.starts_with(pre)).cloned();
    let entry = find("HELP_ENTRY_").ok_or("row without its entry key")?;
    let desc = find("HELP_DESCRIPTION_").ok_or("row without its description key")?;
    let sub = find("HELP_SUBHEADING_").filter(|s| s.len() > "HELP_SUBHEADING_".len()).ok_or("row without its heading key")?;
    let movie = strings.iter().find(|s| s.contains("Movies")).cloned();
    let mut kids = Vec::new();
    for (key, ..) in rows {
        let mut r = vec![
            (entry.as_bytes().to_vec(), key.as_bytes().to_vec()),
            (desc.as_bytes().to_vec(), format!("{key}_TIP").into_bytes()),
            (sub.as_bytes().to_vec(), format!("{key}_SUB").into_bytes()),
        ];
        if let Some(m) = &movie {
            r.push((m.as_bytes().to_vec(), Vec::new()));
        }
        let mut pair = cgpr::clone_group(&mut f.comps, &[&frame, &value], &r, &cgpr::salt(key));
        let v = pair.pop().unwrap();
        let fr = pair.pop().unwrap();
        kids.push(fr);
        kids.push(v);
    }
    screen.at_mut(&mc_rel).kids = kids;
    // No movies: the movie's frame goes.
    if let Some(path) = screen.path_to("HelpItemMovie") {
        let (last, parent) = path.split_last().unwrap();
        screen.at_mut(parent).kids.remove(*last);
    }
    crate::info!("pc settings: trophy list with {} rows (the HELP screen's layout)", rows.len());
    f.roots.push(screen);
    Ok(opener)
}

/// Edits the component of class `class` of the descendant of `e` named `name` (a new component:
/// the original's other users keep theirs).
fn edit_descendant(f: &mut cgpr::File, e: &mut cgpr::Entity, name: &str, class: u32, change: impl FnOnce(&mut Payload) -> Result<(), String>) -> Result<(), String> {
    let d = e.find_mut(name).ok_or_else(|| format!("no {name}"))?;
    let slot = d.comps.iter().position(|(_, i)| Payload::parse(&f.comps[*i as usize].payload).is_some_and(|p| p.value.hash == class)).ok_or_else(|| format!("{name} without component {class:#x}"))?;
    let idx = d.comps[slot].1 as usize;
    let mut p = Payload::parse(&f.comps[idx].payload).ok_or("component unreadable")?;
    change(&mut p)?;
    let cat = f.comps[idx].cat;
    f.comps.push(cgpr::Component { cat, payload: p.ser() });
    d.comps[slot].1 = (f.comps.len() - 1) as u32;
    Ok(())
}

/// Sets a raw float field (`Width`) or an object's `Value` (`X {Value}`) of a payload.
fn set_float(p: &mut Payload, field: u32, v: f32) -> Result<(), String> {
    let Body::Fields(fields) = &mut p.value.body else { return Err("no fields".into()) };
    let (_, n) = fields.iter_mut().find(|(k, _)| *k == field).ok_or_else(|| format!("no field {field:#x}"))?;
    set_value(n, raw_u32(v.to_bits()));
    Ok(())
}

/// The controller binding rows (`bindings::PAD_ACTIONS`).
fn pad_binding_items() -> Vec<Item> {
    bindings::PAD_ACTIONS
        .iter()
        .enumerate()
        .map(|(n, (_, name))| Item {
            id: format!("PadBind{n}"),
            label: name.to_string(),
            tooltip: "Press A or Cross, then the new button. Esc cancels.".into(),
            kind: ItemKind::PadBinding(n as u16),
        })
        .collect()
}

/// A list's names: its screen, the PC tab's item that opens it and their text keys.
struct ListNames {
    screen: String,
    opener: String,
    open_key: String,
    tip_key: String,
    heading_key: String,
    /// Its rows' design width (`bindings::focused_row` knows the bindings lists by theirs).
    width: f32,
}

/// One of the lists behind the PC tab: what it is called there and over its own page, what is on it, its rows.
struct List {
    names: ListNames,
    name: &'static str,
    help: &'static str,
    items: Vec<Item>,
}

/// The PC tab's rows, in order: a list for each of the table's pages, and behind the controls' the keys and the controller's buttons.
fn lists() -> Vec<List> {
    let list = |id: &str, width: f32, name, help, items| List {
        names: ListNames { screen: format!("PC{id}"), opener: format!("PC_{id}Open"), open_key: format!("PC_{}_OPEN", id.to_ascii_uppercase()), tip_key: format!("PC_{}_OPEN_TIP", id.to_ascii_uppercase()), heading_key: format!("PC_{}_HEADING", id.to_ascii_uppercase()), width },
        name,
        help,
        items,
    };
    let mut l: Vec<List> = Vec::new();
    for p in &table::PAGES {
        l.push(list(p.name, bindings::ROW_WIDTH, table::in_game(p.name), p.help, page_items(p)));
        if p.name == "Controls" {
            l.push(list("KeyBindings", bindings::KEYS_WIDTH, "Key Bindings", "Choose an action, then press its new key or mouse button.", binding_items()));
            l.push(list("PadBindings", bindings::PAD_WIDTH, "Controller Buttons", "Choose an action, then press its new controller button.", pad_binding_items()));
        }
    }
    l
}

/// How much wider the lists' own side is than the HELP screen's (540 units beside a description of 1160, which gives them up): names and values are longer in other
/// languages than English, and "Menu & HUD Size" touched its arrow in English already.
const WIDER: f32 = 300.0;
/// The rows' value column in them: its frame's start and width as shares of the row, and the text's width between the arrows. (Names have about 335 units, values 325: `tools/words.py`.)
const VALUE: (f32, f32, f32) = (0.591, 0.397, 330.0);

/// The key binding rows (`bindings::ACTIONS`).
fn binding_items() -> Vec<Item> {
    bindings::ACTIONS
        .iter()
        .enumerate()
        .map(|(n, (_, name))| Item {
            id: format!("Bind{n}"),
            label: name.to_string(),
            tooltip: "Press Enter, then the new key or mouse button. Esc cancels.".into(),
            kind: ItemKind::Binding(n as u16),
        })
        .collect()
}

/// A bindings list: the title's HELP screen copied with the GAME page's item that opens it (as
/// the trophy list), its rows the binding items built from the PC page's choice template.
fn bindings_browser(f: &mut cgpr::File, choice: &cgpr::Entity, names: &ListNames, items: &[Item]) -> Result<cgpr::Entity, String> {
    let help_i = f.roots.iter().position(|r| r.name == b"HelpMenu").ok_or("no HELP screen")?;
    let pages_ri = f.roots.iter().position(|r| r.path_to("SettingsPages").is_some()).ok_or("no SettingsPages")?;
    let pages_path = f.roots[pages_ri].path_to("SettingsPages").unwrap();
    let game_scene = cgpr::lstr("GameSettings");
    let game_pi = {
        let pages = f.roots[pages_ri].at(&pages_path);
        pages
            .kids
            .iter()
            .position(|p| p.comps.iter().any(|(_, idx)| f.comps.get(*idx as usize).is_some_and(|c| cgpr::contains(&c.payload, &game_scene))))
            .ok_or("no GAME page")?
    };
    let mut game_path = pages_path.clone();
    game_path.push(game_pi);
    let opener_rel = f.roots[pages_ri].at(&game_path).path_to("HelpMenu").ok_or("no HELP item")?;
    let mut opener_path = game_path.clone();
    opener_path.extend(opener_rel);
    let repl = vec![
        (b"SETTINGS_ENTRY_HELP_MENU".to_vec(), names.open_key.as_bytes().to_vec()),
        (b"SETTINGS_TOOLTIP_ACCESSIBILITY_HELP_MENU".to_vec(), names.tip_key.as_bytes().to_vec()),
        (b"HelpMenu".to_vec(), names.screen.as_bytes().to_vec()),
        (b"HelpMenuRoot".to_vec(), format!("{}Root", names.screen).into_bytes()),
        (b"HELP_MENU_HEADING_MAIN".to_vec(), names.heading_key.as_bytes().to_vec()),
    ];
    let salt = cgpr::salt(&names.screen);
    let mut copies = cgpr::clone_group(&mut f.comps, &[f.roots[pages_ri].at(&opener_path), &f.roots[help_i]], &repl, &salt);
    let mut screen = copies.pop().unwrap();
    let mut opener = copies.pop().unwrap();
    opener.name = names.opener.as_bytes().to_vec();
    screen.name = names.screen.as_bytes().to_vec();
    let mc_rel = screen.path_to("MenuContents").ok_or("no list")?;
    // A settings item fits its content, its width given by a settings page (100 alone, its value
    // column then left of the list): the binding rows get the list's width in their Element.
    let element = value::h("Element");
    let mut kids = Vec::new();
    for item in items {
        let extra = vec![(b"HELP_SUBHEADING_".to_vec(), item.text_key("").into_bytes())];
        let mut e = build_item_with(f, choice, &CHOICE, item, &extra)?;
        let slot = e.comps.iter().position(|(_, i)| Payload::parse(&f.comps[*i as usize].payload).is_some_and(|p| p.value.hash == element)).ok_or("item without its Element")?;
        let idx = e.comps[slot].1 as usize;
        let mut p = Payload::parse(&f.comps[idx].payload).ok_or("Element unreadable")?;
        let Body::Fields(fields) = &mut p.value.body else { return Err("Element without fields".into()) };
        match fields.iter_mut().find(|(k, _)| *k == h("Width")) {
            Some((_, v)) => *v = raw_u32(names.width.to_bits()),
            None => fields.push((h("Width"), raw_u32(names.width.to_bits()))),
        }
        let cat = f.comps[idx].cat;
        f.comps.push(cgpr::Component { cat, payload: p.ser() });
        e.comps[slot].1 = (f.comps.len() - 1) as u32;
        // The value column further right and narrower (a settings page's sits at half the row,
        // its left arrow under the longer names here).
        let (vx, vw, tw) = VALUE;
        edit_descendant(f, &mut e, "ValueFrame", h("FitRelativeToParent"), |p| {
            set_float(p, h("X"), vx)?;
            set_float(p, h("Width"), vw)
        })?;
        edit_descendant(f, &mut e, "SizingElement", h("Element"), |p| set_float(p, h("Width"), tw))?;
        edit_descendant(f, &mut e, "Int_Value", h("Element"), |p| set_float(p, h("Width"), tw))?;
        kids.push(e);
    }
    screen.at_mut(&mc_rel).kids = kids;
    if let Some(path) = screen.path_to("HelpItemMovie") {
        let (last, parent) = path.split_last().unwrap();
        screen.at_mut(parent).kids.remove(*last);
    }
    widen(f, &mut screen)?;
    crate::info!("pc settings: {} list with {} rows (the HELP screen's layout)", names.screen, items.len());
    f.roots.push(screen);
    Ok(opener)
}

/// The two sides of a copy of the HELP screen, the list's and the description's, with the line between them further right (`WIDER`).
fn widen(f: &mut cgpr::File, screen: &mut cgpr::Entity) -> Result<(), String> {
    // (The component that places an entity in its parent, and its distance from the left there.)
    const PLACE: u32 = 0x1317_80e3;
    const FROM_LEFT: u32 = 0xd2fc_8f16;
    let sides: Vec<usize> = (0..screen.kids.len()).filter(|k| screen.kids[*k].name == b"SettingsPageBG").collect();
    let &[list, about] = &sides[..] else { return Err(format!("{} sides instead of two", sides.len())) };
    for (k, side, inner) in [(list, 540.0 + WIDER, 540.0 + WIDER), (about, 1160.0 - WIDER, 1100.0 - WIDER)] {
        let e = &mut screen.kids[k];
        edit_descendant(f, e, "SettingsPageBG", h("Element"), |p| set_float(p, h("Width"), side))?;
        edit_descendant(f, e, "MenuContents", h("Element"), |p| set_float(p, h("Width"), inner))?;
    }
    edit_descendant(f, &mut screen.kids[about], "SettingsPageBG", PLACE, |p| set_float(p, FROM_LEFT, 660.0 + WIDER))
}

/// Save and Quit to Desktop for the PC page's end (`quit`): a copy of the EXIT GAME page's Save
/// and Exit Game button (the game's own save and exit to the title: its ExitGameToFrontEnd and
/// decide handler, its look), its text and tooltip the port's, its Element `quit::BUTTON_HEIGHT`
/// high (the original 50: how the port tells it from other items), hidden on the title screen as
/// the game hides its EXIT GAME tab there (the game's own HideCondition on 'Dialog_IsInFrontEnd';
/// the title menu has EXIT GAME). (On the EXIT GAME page beside the game's button it could not be
/// reached: that page's lists take no cursor input, 2026-11-26's boots.)
fn quit_button(f: &mut cgpr::File) -> Result<cgpr::Entity, String> {
    let line = cgpr::lstr("SETTINGS_ENTRY_EXIT_GAME_LINE");
    let mut button = None;
    for r in &f.roots {
        let Some(path) = r.path_to("ExitButton") else { continue };
        if let Some(b) = r.at(&path).kids.iter().find(|k| k.name == b"ExitGameButton" && k.comps.iter().any(|(_, i)| cgpr::contains(&f.comps[*i as usize].payload, &line))) {
            button = Some(b.clone());
            break;
        }
    }
    let button = button.ok_or("no EXIT GAME page button")?;
    let front_end = cgpr::lstr("Dialog_IsInFrontEnd");
    let hide = f
        .comps
        .iter()
        .position(|c| cgpr::contains(&c.payload, &front_end) && Payload::parse(&c.payload).is_some_and(|p| p.value.hash == h("HideCondition")))
        .ok_or("no HideCondition on Dialog_IsInFrontEnd")?;
    let repl = vec![
        (b"SETTINGS_ENTRY_EXIT_GAME_LINE".to_vec(), b"PC_QUIT_GAME_LINE".to_vec()),
        (b"SETTINGS_TOOLTIP_EXIT_GAME_TAB".to_vec(), b"PC_QUIT_GAME_TIP".to_vec()),
    ];
    let salt = cgpr::salt("QuitGameButton");
    let mut copy = cgpr::clone_entity(&mut f.comps, &button, &repl, &salt);
    copy.name = b"QuitGameButton".to_vec();
    edit_descendant(f, &mut copy, "QuitGameButton", h("Element"), |p| set_float(p, h("Height"), crate::quit::BUTTON_HEIGHT))?;
    // (On its own page it is always the one that is chosen. Otherwise its text is black, on a plate that is nearly black itself here: the chosen one's colour, darker.)
    edit_descendant(f, &mut copy, "QuitGameButton", h("Text"), |p| {
        const CHOSEN: u32 = 0xb672_875b;
        const USUAL: u32 = 0xc81d_7941;
        let Body::Fields(fields) = &mut p.value.body else { return Err("no fields".into()) };
        let Some((_, Node::Obj { fields, .. })) = fields.iter_mut().find(|x| x.0 == h("Color")) else { return Err("a text without a colour".into()) };
        let mut dim = fields.iter().find(|x| x.0 == CHOSEN).map(|x| x.1.clone()).ok_or("no colour for the chosen one")?;
        let Some(Node::Raw(rgba)) = dim.field_mut(h("Value")) else { return Err("a colour of another kind".into()) };
        for c in rgba.chunks_exact_mut(4).take(3) {
            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * 0.6;
            c.copy_from_slice(&v.to_le_bytes());
        }
        fields.iter_mut().find(|x| x.0 == USUAL).ok_or("no colour for the others")?.1 = dim;
        Ok(())
    })?;
    copy.comps.push((cgpr::salted(&copy.guid, &cgpr::salt("QuitGameHide")), hide as u32));
    let mut idx = Vec::new();
    cgpr::comp_indices(&copy, &mut idx);
    let has = |s: &str| idx.iter().any(|&i| cgpr::contains(&f.comps[i as usize].payload, s.as_bytes()));
    if !has("PC_QUIT_GAME_LINE") || has("SETTINGS_ENTRY_EXIT_GAME_LINE") {
        return Err("the button's copy kept the game's text".into());
    }
    Ok(copy)
}

/// The PC page's list box as a share of its page's height (the DISPLAY page's own: 0.9, eleven
/// rows): room for a twelfth, Save and Quit to Desktop.
const PC_LIST_HEIGHT: f32 = 0.98;

/// The title menu with Exit Game after Gallery (`quit`): a copy of its Settings item showing
/// the game's own `SETTINGS_HEADING_EXITGAME` ("EXIT GAME", upper case as the title menu's own
/// items, in every language: the in-game SETTINGS tab's heading), its choice `QuitGame`
/// (`SetUIToGameValue 'FrontEnd_MainMenu_Selection'`), hidden where Settings is.
fn front_end(orig: &[u8]) -> Result<Vec<u8>, String> {
    // (Without the hook that answers it, the item would do nothing.)
    if !crate::titlefix::applied("title menu Exit Game") {
        return Err("its hook is not applied (`titlefix`)".into());
    }
    let mut f = cgpr::parse(orig).ok_or("unexpected layout")?;
    if cgpr::serialize(&f) != orig {
        return Err("does not serialize back to the same bytes".into());
    }
    let ri = f.roots.iter().position(|r| r.name == b"FE_MainMenu_StartMenuChoose").ok_or("no FE_MainMenu_StartMenuChoose")?;
    let mut path = f.roots[ri].path_to("MainMenu").ok_or("no MainMenu")?;
    let li = f.roots[ri].at(&path).kids.iter().position(|k| k.name == b"ListProvider").ok_or("no ListProvider")?;
    path.push(li);
    let list = f.roots[ri].at(&path);
    if list.kids.iter().any(|k| k.name == b"QuitGame") {
        return Err("the title menu has a QuitGame item already".into());
    }
    let item = list.kids.iter().find(|k| k.name == b"Settings").ok_or("no Settings item")?.clone();
    let repl = vec![(b"UI_FRONTEND_SETTINGS".to_vec(), b"SETTINGS_HEADING_EXITGAME".to_vec()), (b"Settings".to_vec(), b"QuitGame".to_vec())];
    let mut copy = cgpr::clone_entity(&mut f.comps, &item, &repl, &cgpr::salt("QuitGame"));
    copy.name = b"QuitGame".to_vec();
    // (Both strings replaced, or no item: a copy still choosing Settings would open Settings.)
    let mut idx = Vec::new();
    cgpr::comp_indices(&copy, &mut idx);
    let has = |s: &str| idx.iter().any(|&i| cgpr::contains(&f.comps[i as usize].payload, s.as_bytes()));
    if !has("SETTINGS_HEADING_EXITGAME") || !has("QuitGame") || has("UI_FRONTEND_SETTINGS") {
        return Err("the Settings item's copy kept its text or choice".into());
    }
    f.roots[ri].at_mut(&path).kids.push(copy);
    crate::info!("pc settings: the title menu has Exit Game after Gallery (`quit`)");
    Ok(cgpr::serialize(&f))
}

fn start_menu(orig: &[u8]) -> Result<Vec<u8>, String> {
    let mut f = cgpr::parse(orig).ok_or("unexpected layout")?;
    if cgpr::serialize(&f) != orig {
        return Err("does not serialize back to the same bytes".into());
    }
    let readable = f.comps.iter().filter(|c| Payload::parse(&c.payload).is_some()).count();
    crate::info!("pc settings: {readable} of {} menu components read as values and link lists (writing back the same bytes)", f.comps.len());
    // The tabs (the DISPLAY button's parent) and the pages (DISPLAY's: the SettingsPages child
    // whose Scene is DisplaySettings).
    let ri = f.roots.iter().position(|r| r.path_to("SettingsPages").is_some()).ok_or("no SettingsPages")?;
    let pages_path = f.roots[ri].path_to("SettingsPages").unwrap();
    let button_path = f.roots.iter().position(|r| r.path_to("DisplayButton").is_some()).map(|bi| (bi, f.roots[bi].path_to("DisplayButton").unwrap())).ok_or("no DisplayButton")?;
    let scene = cgpr::lstr("DisplaySettings");
    let pages = f.roots[ri].at(&pages_path);
    let pi = pages
        .kids
        .iter()
        .position(|p| p.comps.iter().any(|(_, idx)| f.comps.get(*idx as usize).is_some_and(|c| cgpr::contains(&c.payload, &scene))))
        .ok_or("no DisplaySettings page")?;
    let exit_pi = pages
        .kids
        .iter()
        .position(|p| p.comps.iter().any(|(_, idx)| f.comps.get(*idx as usize).is_some_and(|c| cgpr::contains(&c.payload, &cgpr::lstr("ExitGame")))))
        .unwrap_or(pages.kids.len());
    let mut page_path = pages_path.clone();
    page_path.push(pi);
    let (bi, bp) = button_path.clone();
    let contents_rel = f.roots[ri].at(&page_path).path_to("MenuContents").ok_or("no MenuContents")?;
    let ti_choice = f.roots[ri].at(&page_path).at(&contents_rel).kids.iter().position(|k| k.name == CHOICE.entity.as_bytes()).ok_or(format!("no {} item", CHOICE.entity))?;
    // Links from outside into the DISPLAY page (the Settings scene hides every page on close)
    // get copies for each new page; the DISPLAY tab's own are copied with it.
    let mut page_guids = std::collections::HashSet::new();
    cgpr::collect_guids(f.roots[ri].at(&page_path), &mut page_guids);
    let mut skip = Vec::new();
    cgpr::comp_indices(f.roots[bi].at(&bp), &mut skip);
    cgpr::comp_indices(f.roots[ri].at(&page_path), &mut skip);
    let skip: std::collections::HashSet<u32> = skip.into_iter().collect();
    let tabs = tabs();
    let salts: Vec<[u8; 16]> = tabs.iter().map(|t| cgpr::salt(t.id)).collect();
    let mut made = Vec::new();
    for (tab, salt) in tabs.iter().zip(&salts) {
        // The tab and page, copied together (the tab's links show and hide its page).
        let repl = vec![
            (b"SETTINGS_HEADING_DISPLAY".to_vec(), tab.label.0.as_bytes().to_vec()),
            (b"SETTINGS_TOOLTIP_DISPLAY_TAB".to_vec(), tab.tooltip.0.as_bytes().to_vec()),
            (b"DisplaySettings".to_vec(), tab.scene.as_bytes().to_vec()),
        ];
        let mut copies = cgpr::clone_group(&mut f.comps, &[f.roots[bi].at(&bp), f.roots[ri].at(&page_path)], &repl, salt);
        let mut page = copies.pop().unwrap();
        let mut button = copies.pop().unwrap();
        button.name = format!("{}Button", tab.id).into_bytes();
        // The page's items, copied from the DISPLAY page's own.
        let mut kids = Vec::new();
        for item in &tab.items {
            let tpl = f.roots[ri].at(&page_path).at(&contents_rel).kids[ti_choice].clone();
            kids.push(build_item(&mut f, &tpl, &CHOICE, item)?);
        }
        page.at_mut(&contents_rel).kids = kids;
        if tab.id == "PCTab" {
            let tpl = f.roots[ri].at(&page_path).at(&contents_rel).kids[ti_choice].clone();
            for l in lists() {
                match bindings_browser(&mut f, &tpl, &l.names, &l.items) {
                    Ok(opener) => page.at_mut(&contents_rel).kids.push(opener),
                    Err(e) => crate::warn!("pc settings: no {} list ({e})", l.names.screen),
                }
            }
            // Save and Quit to Desktop at the page's end (`quit`).
            // (The DISPLAY page's list box, 0.9 of the page, holds eleven rows from y 68, 48
            // apart; a twelfth is placed but clipped: the PC page's list gets 0.98.)
            match quit_button(&mut f).and_then(|b| {
                edit_descendant(&mut f, &mut page, "MenuContents", h("FitRelativeToParent"), |p| set_float(p, h("Height"), PC_LIST_HEIGHT))?;
                Ok(b)
            }) {
                Ok(b) => {
                    page.at_mut(&contents_rel).kids.push(b);
                    crate::info!("pc settings: the PC page ends with Save and Quit to Desktop (`quit`)");
                }
                Err(e) => crate::warn!("pc settings: no Save and Quit to Desktop ({e})"),
            }
        }
        if tab.id == "PCTrophies" {
            match trophy_browser(&mut f, &trophy_rows("en")) {
                Ok(opener) => page.at_mut(&contents_rel).kids.insert(0, opener),
                Err(e) => crate::warn!("pc settings: no trophy list ({e})"),
            }
        }
        made.push((button, page));
    }
    let mut added = 0;
    for (i, c) in f.comps.iter_mut().enumerate() {
        if skip.contains(&(i as u32)) {
            continue;
        }
        let Some(mut p) = Payload::parse(&c.payload) else { continue };
        let mut n = 0;
        for list in p.links.iter_mut() {
            let mut extra = Vec::new();
            for salt in &salts {
                extra.extend(list.iter().filter(|l| page_guids.contains(&l.target)).map(|l| value::Link { target: cgpr::salted(&l.target, salt), ..l.clone() }));
            }
            n += extra.len();
            list.extend(extra);
        }
        if n > 0 {
            added += n;
            c.payload = p.ser();
        }
    }
    crate::info!(
        "pc settings: tabs {}; {added} links into the DISPLAY page copied for them",
        tabs.iter().map(|t| format!("{} ({} items)", t.label.1, t.items.len())).collect::<Vec<_>>().join(", ")
    );
    // The tabs before EXIT GAME, the pages beside the others, in order.
    let mut exit_pi = exit_pi;
    for (button, page) in made {
        let tabs_e = f.roots[bi].at_mut(&bp[..bp.len() - 1]);
        let at = tabs_e.kids.iter().position(|k| k.name == b"ExitGameButton").unwrap_or(tabs_e.kids.len());
        tabs_e.kids.insert(at, button);
        f.roots[ri].at_mut(&pages_path).kids.insert(exit_pi, page);
        exit_pi += 1;
    }
    // Button icons the menu draws itself: keyboard and Xbox copies (`prompts`).
    match prompts::variants(&mut f) {
        Ok(n) => crate::info!("prompts: {n} directly drawn icons of the start menu with keyboard and Xbox copies"),
        Err(e) => crate::warn!("prompts: the start menu's icons keep the PlayStation buttons ({e})"),
    }
    let out = cgpr::serialize(&f);
    cgpr::parse(&out).ok_or("the extended file does not parse")?;
    Ok(out)
}

/// The language of one of the title's text files (`ui.pt-br.ctxt`), as `dsconfig::words` names them. (The file all languages share, and a language there are no words in: English.)
fn language_of(path: &str) -> &str {
    path.rsplit('/').next().and_then(|n| n.strip_prefix("ui.")?.strip_suffix(".ctxt")).unwrap_or("en")
}

/// The title's text file with the PC settings' lines (`KEY:HASH=value`, the hash FNV-1a of
/// the key in upper-case hex), in the file's own language.
fn text(orig: &[u8], language: &str) -> Vec<u8> {
    let mut out = orig.to_vec();
    if !out.is_empty() && !out.ends_with(b"\n") {
        out.push(b'\n');
    }
    // (A PC's HDR is Windows' own switch first: without it the game's entry is grey, as on a console with a display that has none. GitHub issue 97.)
    replace(&mut out, "SETTINGS_TOOLTIP_DISPLAY_BRIGHTNESS_ADJ", &say(language, HDR_TIP));
    for (k, v) in lines(language) {
        out.extend_from_slice(format!("{k}:{:X}={v}\n", cgpr::fnv1a(k.as_bytes())).as_bytes());
    }
    out
}

const HDR_TIP: &str = "Brightness and HDR. HDR has to be on in Windows too.";

/// Another text for one of the title's own keys, where the file has it: a line `<key>:<number>=<text>`.
fn replace(file: &mut Vec<u8>, key: &str, text: &str) {
    let begins = format!("{key}:");
    let mut at = 0;
    while at < file.len() {
        let end = file[at..].iter().position(|&b| b == b'\n').map_or(file.len(), |n| at + n);
        if file[at..end].starts_with(begins.as_bytes()) {
            let Some(from) = file[at..end].iter().position(|&b| b == b'=').map(|n| at + n + 1) else { return };
            let end = if file[from..end].ends_with(b"\r") { end - 1 } else { end };
            file.splice(from..end, text.bytes());
            return;
        }
        at = end + 1;
    }
}

/// Those lines: each text's key and what the player reads. (Headings in capitals, as the title writes its own.)
fn lines(language: &str) -> Vec<(String, String)> {
    let t = |s: &str| say(language, s);
    let heading = |s: &str| capitals(language, s);
    let mut lines: Vec<(String, String)> = Vec::new();
    let row = |lines: &mut Vec<(String, String)>, item: &Item| {
        lines.push((item.text_key(""), t(&item.label)));
        lines.push((item.text_key("_TIP"), table::def(&item.id).map_or_else(|| t(&item.tooltip), |d| d.help(t))));
        lines.extend(item.options(language).into_iter().filter_map(|(k, t)| t.map(|t| (k, t))));
    };
    for tab in tabs() {
        lines.push((tab.label.0.into(), heading(tab.label.1)));
        lines.push((tab.tooltip.0.into(), t(tab.tooltip.1)));
        tab.items.iter().for_each(|i| row(&mut lines, i));
    }
    for l in lists() {
        lines.push((l.names.open_key, t(l.name)));
        lines.push((l.names.tip_key, t(l.help)));
        lines.push((l.names.heading_key, heading(l.name)));
        l.items.iter().for_each(|i| row(&mut lines, i));
    }
    lines.push(("PC_QUIT_GAME_LINE".into(), t("Quit to Desktop")));
    lines.push(("PC_QUIT_GAME_TIP".into(), t("Saves the game and returns to the desktop.")));
    lines.push(("PC_TROPHIES_OPEN".into(), t("All Trophies")));
    lines.push(("PC_TROPHIES_OPEN_TIP".into(), t("Every trophy and what it asks for.")));
    lines.push(("PC_TROPHIES_HEADING".into(), heading("Trophies")));
    lines.push((popup::TITLE_KEY.into(), heading("Trophy Earned")));
    lines.extend(popup::note_texts(language).into_iter().map(|(k, t)| (k.to_string(), t)));
    for (t, _) in crate::achievements::list() {
        lines.push((popup::name_key(t.id), t.name.clone()));
    }
    for (key, name, heading, detail) in trophy_rows(language) {
        lines.push((key.clone(), name));
        lines.push((format!("{key}_SUB"), heading));
        lines.push((format!("{key}_TIP"), detail));
    }
    let mut seen = std::collections::HashSet::new();
    lines.retain(|(k, _)| seen.insert(k.clone()));
    lines
}

#[cfg(test)]
mod tests {
    /// One of the title's own texts is another one, the lines around it stay.
    #[test]
    fn a_text_of_the_title_s_own_is_replaced() {
        let mut f = b"A:1=one\nB:2=two\r\nBC:3=three".to_vec();
        super::replace(&mut f, "B", "other");
        super::replace(&mut f, "BC", "last");
        super::replace(&mut f, "D", "none");
        assert_eq!(f, b"A:1=one\nB:2=other\r\nBC:3=last");
    }

    /// Nothing of the PC tab's page is pushed off its end: the lists' openers, Save and Quit to Desktop.
    #[test]
    fn the_page_shows_all_its_rows() {
        assert!(super::lists().len() + 1 <= super::PAGE_ROWS, "{} lists", super::lists().len());
    }

    #[test]
    fn a_text_file_gets_its_own_language() {
        use super::*;
        assert_eq!((language_of("/app0/text/common/_cmn/ui.pt-br.ctxt"), language_of("/app0/text/common/_cmn/ui.global.ctxt")), ("pt-br", "global"));
        let line = |l: &str, k: &str| lines(l).into_iter().find(|x| x.0 == k).unwrap().1;
        assert_eq!((line("en-gb", "PC_WINDOWMODE"), line("de", "PC_WINDOWMODE"), line("global", "PC_BLOOM")), ("Window Mode".to_string(), say("de", "Window Mode"), "Bloom".to_string()));
        assert_eq!(line("de", "PC_KEYBINDINGS_HEADING"), say("de", "Key Bindings").to_uppercase());
        // The same keys in each, a line each, and no colon or semicolon in what the port says itself.
        let keys: Vec<String> = lines("en").into_iter().map(|l| l.0).collect();
        for l in dsconfig::words::languages() {
            let all = lines(l);
            assert!(all.iter().map(|x| &x.0).eq(&keys), "{l}");
            // (A key's own sign is what it is.)
            for (k, v) in all.iter().filter(|x| !x.0.starts_with("PC_INPUT_") || x.1.chars().count() > 1).filter(|x| !x.0.starts_with("PC_TROPHY_") && !x.0.starts_with("PC_AUDIODEVICE_") && !x.0.starts_with("PC_MONITOR_")) {
                assert!(!v.contains(['\n', '\r', ';', '\u{FF1A}', '\u{FF1B}', '\u{61B}']) && (!v.contains(':') || k.starts_with("PC_ASPECTRATIO_") || k.starts_with("PC_HUDAREA_")), "{l} {k} {v}");
            }
        }
    }

    /// pcsettings.txt as the launcher writes it is the game's own, line for line (`dsconfig::settings`).
    #[test]
    fn the_launcher_writes_the_same_settings() {
        use super::*;
        let dir = std::env::temp_dir().join(format!("regaliant-pcsettings-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (game, launcher) = (dir.join("game.txt"), dir.join("launcher.txt"));
        let all = all_items();
        store::init(game.clone(), all.iter().map(Item::def).collect());
        let mut s = dsconfig::settings::Settings::default();
        for i in &all {
            // What the menu gives for something other than the default, and what the launcher does.
            let (n, at) = i.choices();
            let (menu, own) = match &i.kind {
                ItemKind::Toggle(on) => (!*on as u32, !*on as u32 as f32),
                ItemKind::Offered(d) => {
                    let (menu, l) = ((at + 1) % n, offered(d));
                    let v = l[menu as usize].0;
                    (menu, if matches!(d.kind, Kind::Share(..)) { f32::from_bits(v) } else { v as f32 })
                }
                ItemKind::Number { min, .. } => (111 - min, 111.0),
                _ => continue,
            };
            assert!(store::set_by_menu(&i.key(), menu) && (store::value(&i.key()), store::shown(&i.key())) != (None, None), "{}", i.id);
            assert_eq!(store::shown(&i.key()), Some(menu), "{}", i.id);
            s.set(&i.id, own);
        }
        s.write(&launcher).unwrap();
        let read = |p: &std::path::Path| std::fs::read_to_string(p).unwrap();
        assert!(read(&game).lines().count() > 25);
        assert_eq!(read(&game), read(&launcher));
        assert_eq!(dsconfig::settings::Settings::read(&game).unwrap(), s);
        store::init_session(Vec::new(), &[]);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The pages made from the player's own menu file: `DS_GAME=<the game's folder> cargo test -p dsport -- --ignored the_games_own_menu`.
    #[test]
    #[ignore]
    fn the_games_own_menu_takes_the_pages() {
        use super::*;
        let file = std::path::PathBuf::from(std::env::var("DS_GAME").expect("DS_GAME")).join("ui/scripts/_cmn/uistartmenu.cgpr");
        let out = start_menu(&std::fs::read(file).unwrap()).unwrap();
        let f = cgpr::parse(&out).unwrap();
        // A field of a component as a number (`{Value: x}` or x).
        let number = |e: &cgpr::Entity, class: u32, field: u32| {
            e.comps.iter().filter_map(|(_, i)| Payload::parse(&f.comps[*i as usize].payload)).filter(|p| p.value.hash == class).find_map(|p| {
                let Body::Fields(l) = p.value.body else { return None };
                match l.into_iter().find(|(k, _)| *k == field)?.1 {
                    Node::Raw(b) => Some(f32::from_le_bytes(b.try_into().ok()?)),
                    Node::Obj { fields, .. } => match fields.into_iter().find(|(k, _)| *k == h("Value"))?.1 { Node::Raw(b) => Some(f32::from_le_bytes(b.try_into().ok()?)), _ => None },
                    _ => None,
                }
            })
        };
        for l in lists().iter().map(|l| &l.names) {
            let s = f.roots.iter().find(|r| r.name == l.screen.as_bytes()).unwrap_or_else(|| panic!("no {}", l.screen));
            let sides: Vec<_> = s.kids.iter().filter(|k| k.name == b"SettingsPageBG").collect();
            let wide = |e: &cgpr::Entity| number(e, h("Element"), h("Width")).unwrap();
            assert_eq!((wide(sides[0]), wide(sides[1]), number(sides[1], 0x1317_80e3, 0xd2fc_8f16)), (540.0 + WIDER, 1160.0 - WIDER, Some(660.0 + WIDER)), "{}", l.screen);
            let list = sides[0].kids.iter().find(|k| k.name == b"MenuContents").unwrap();
            assert_eq!(wide(list), 540.0 + WIDER);
            assert!(!list.kids.is_empty() && list.kids.iter().all(|k| number(k, h("Element"), h("Width")) == Some(l.width)), "{}", l.screen);
        }
    }
}
