//! pcsettings.txt as the game reads and writes it (the runtime's `pcsettings::store`), for whoever sets something while the game isn't running: the launcher. The runtime's tests hold the two
//! together. What isn't in the file is at its default; what this version doesn't know stays in it.

use crate::table::{self, Kind, PRESET_DEFAULT, PRESETS};
use std::collections::BTreeMap;
use std::path::Path;

const HEAD: &str = "# PC settings (the game's SETTINGS screen, PC tab); written by the port\n";
/// Sharpening's amounts, its options in order.
pub const SHARPNESS: [f32; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];

/// The file's lines as this version has them: names and values. What earlier versions kept under other names or in other numbers comes over, unless the new name is there too.
///
/// A file without `Scale` is one of an earlier version, and one without `Upscaling` from before 2026-12-28: what the player never touched in it is what it was then, where that is something else today.
pub fn renewed(text: &str) -> BTreeMap<String, String> {
    let mut l: BTreeMap<String, String> = text.lines().map(str::trim).filter(|l| !l.starts_with('#')).filter_map(|l| l.split_once('=')).map(|(k, v)| (k.trim().to_string(), v.trim().to_string())).collect();
    let earlier = !l.is_empty() && !l.contains_key("Setting_PC_Scale");
    let mut old = |id: &str| l.remove(&format!("Setting_PC_{id}"));
    let number = |v: &Option<String>| v.as_deref().and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite());
    let mut new: Vec<(&str, String)> = Vec::new();
    // (An amount until 0.1.0.)
    if let Some(x) = number(&old("Sharpening")) {
        let near = (0..SHARPNESS.len()).min_by(|a, b| (SHARPNESS[*a] - x).abs().total_cmp(&(SHARPNESS[*b] - x).abs()));
        new.extend(near.map(|i| ("Sharpness", i.to_string())));
    }
    // (One of three until 0.2.3.)
    let limit = number(&old("FrameRateLimit")).map(|x| crate::display::limit_of_old(x as u32));
    let (scale, upscaling, up_down) = (number(&old("RenderScale")), number(&old("UpscaleMode")), number(&old("MouseSensitivityY")));
    if earlier {
        let upscaler = number(&l.get("Setting_PC_AntiAliasing").cloned()).is_some_and(|a| a >= 2.0);
        // (A maker's upscaler had its own sizes, Quality at first; else the game's own size until another was chosen.)
        let percent = if upscaler { [100, 67, 58, 50, 33].get(upscaling.unwrap_or(1.0) as usize).copied() } else { [table::OWN_SIZE, 50, 60, 67, 75, 85, 100, 125, 150, 200].get(scale.unwrap_or(0.0) as usize).copied() };
        new.push(("Scale", percent.unwrap_or(table::OWN_SIZE).to_string()));
        new.push(("FrameLimit", limit.unwrap_or(1).to_string()));
        new.push(("VSync", "0".into()));
        new.push(("WindowMode", "0".into()));
        new.push(("AspectRatio", "1".into()));
        // (Two shapes of stone and walls less: the nearest.)
        if let Some(to) = l.get("Setting_PC_GeometryDetail").and_then(|v| match v.as_str() { "2" => Some("0"), "3" => Some("4"), _ => None }) {
            l.insert("Setting_PC_GeometryDetail".into(), to.into());
        }
    }
    if let Some(k) = up_down.filter(|k| (k - 1.0).abs() > 0.005) {
        let own = number(&l.get("Setting_PC_MouseSensitivity").cloned()).unwrap_or(1.0);
        new.push(("MouseSensitivityUpDown", ((k * own * 100.0).round() as u32).clamp(1, 900).to_string()));
    }
    for (id, v) in new {
        l.entry(format!("Setting_PC_{id}")).or_insert(v);
    }
    if !l.is_empty() && !l.contains_key("Setting_PC_Upscaling") {
        apart(&mut l);
    }
    l
}

/// What was one setting until 2026-12-28 and is two or three since: the makers' upscalers stood in Anti-Aliasing's list, their quality was Render Scale, and Menu & HUD Size was both sizes.
fn apart(l: &mut BTreeMap<String, String>) {
    let number = |l: &BTreeMap<String, String>, id: &str| l.get(&format!("Setting_PC_{id}")).and_then(|v| v.parse::<f32>().ok()).map(|v| v as u32);
    let (smoothing, scale, size) = (number(l, "AntiAliasing"), number(l, "Scale"), number(l, "UiSize"));
    l.remove("Setting_PC_AntiAliasing");
    let mut put = |id: &str, v: u32| drop(l.insert(format!("Setting_PC_{id}"), v.to_string()));
    match smoothing.filter(|a| *a >= 2) {
        Some(maker) => {
            put("Upscaling", maker);
            put("UpscalingQuality", match scale.unwrap_or(100) {
                1..=41 => 4,
                42..=53 => 3,
                54..=62 => 2,
                63..=85 => 1,
                _ => 0,
            });
            put("Scale", 100);
        }
        None => {
            put("Upscaling", 0);
            // (1 was none at all.)
            if smoothing == Some(1) {
                put("Smoothing", 0);
            }
        }
    }
    size.into_iter().for_each(|v| put("HudSize", v));
}

/// What earlier versions had settings for that stand on the game's own pages alone since 2026-12-28, as they were at last: how much of the game's Motion Blur was left, whether HDR was off, whether the controller's
/// sounds played. The game's own settings take them over once, and `TAKEN` is written then.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Before {
    pub blur: f32,
    pub no_hdr: bool,
    pub sounds: bool,
}
pub const TAKEN: &str = "Setting_PC_OwnPages";
/// None: that is done. (Without a file, and where they were never touched: no blur, as it was at first.)
pub fn before(text: &str) -> Option<Before> {
    let l: BTreeMap<&str, &str> = text.lines().filter_map(|l| l.split_once('=')).map(|(k, v)| (k.trim(), v.trim())).collect();
    let at = |id: &str| l.get(id).and_then(|v| v.parse::<u32>().ok());
    if at(TAKEN) == Some(1) {
        return None;
    }
    let blur = [1.0, 0.25, 0.0, 0.5, 0.75].get(at("Setting_PC_MouseMotionBlur").unwrap_or(2) as usize).copied().unwrap_or(0.0);
    Some(Before { blur, no_hdr: at("Setting_PC_HdrOutput") == Some(1), sounds: at("Setting_PC_PadSpeaker") == Some(1) })
}

/// A value as the file has it.
fn written(kind: Kind, v: f32) -> String {
    if matches!(kind, Kind::Share(..)) {
        let t = format!("{v:.4}");
        t.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        (v as i64).to_string()
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Settings(BTreeMap<String, String>);

impl Settings {
    /// What the file says. `Err`: it is there and can't be read now (nothing may be written over it then).
    pub fn read(path: &Path) -> std::io::Result<Settings> {
        Ok(Settings::of(&files::read_text(path)?.unwrap_or_default()))
    }
    fn of(text: &str) -> Settings {
        Settings(renewed(text))
    }
    /// The file's text: every setting there is something set for, by name.
    pub fn text(&self) -> String {
        // (Safe to say so of one file: the game reads the names it knows.)
        std::iter::once(HEAD.to_string()).chain(self.0.iter().map(|(k, v)| format!("{k} = {v}\n"))).collect()
    }
    pub fn write(&self, path: &Path) -> std::io::Result<()> {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        files::replace(path, self.text().as_bytes())
    }

    /// What a setting is at: of a choice its number, of a share the value.
    pub fn number(&self, id: &str) -> f32 {
        let Some(d) = table::def(id) else { return 0.0 };
        let kept = self.0.get(&d.key()).and_then(|v| match v.as_str() {
            "true" | "on" => Some(1.0),
            "false" | "off" => Some(0.0),
            v => v.parse::<f32>().ok().filter(|v| v.is_finite()),
        });
        match d.kind {
            Kind::Toggle(on) => kept.unwrap_or(on as u32 as f32),
            Kind::Choice(l, at) => kept.filter(|v| table::known(l, *v as u32)).map_or(at as f32, f32::trunc),
            Kind::Share(_, at) => kept.filter(|v| *v > 0.0).unwrap_or(at as f32 / 100.0).clamp(0.01, 9.0),
            Kind::Number(from, to, at) => kept.unwrap_or(at as f32).clamp(from as f32, to as f32).trunc(),
            Kind::Upscaling => kept.filter(|v| table::UPSCALERS.iter().any(|u| u.0 == *v as u32)).unwrap_or(0.0).trunc(),
            Kind::Language(_) => kept.filter(|v| table::language(*v as u32).is_some()).unwrap_or(0.0).trunc(),
            Kind::Preset => table::preset(|id| self.get(id)) as f32,
            Kind::Monitor | Kind::Resolution | Kind::RefreshRate | Kind::AudioDevice => 0.0,
        }
    }
    pub fn get(&self, id: &str) -> u32 {
        self.number(id) as u32
    }
    /// Whether the file says anything of it.
    pub fn has(&self, id: &str) -> bool {
        table::def(id).is_some_and(|d| self.0.contains_key(&d.key()))
    }
    /// Sets one (a preset: all that it stands for).
    pub fn set(&mut self, id: &str, v: f32) {
        let Some(d) = table::def(id) else { return };
        match d.kind {
            Kind::Preset => {
                for (id, v) in (v as usize).checked_sub(1).and_then(|i| PRESETS.get(i)).into_iter().flat_map(|p| p.iter()) {
                    self.set(id, *v as f32);
                }
            }
            Kind::Monitor | Kind::Resolution | Kind::RefreshRate | Kind::AudioDevice => {}
            k => drop(self.0.insert(d.key(), written(k, v))),
        }
    }
    /// Whether anything the table knows is other than at first.
    pub fn changed(&self) -> bool {
        table::DEFS.iter().any(|d| self.number(d.id) != Settings::default().number(d.id))
    }
}

/// The setting is at what it is at first.
pub fn first(id: &str) -> f32 {
    if id == "QualityPreset" { PRESET_DEFAULT as f32 } else { Settings::default().number(id) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_file_keeps_what_it_has() {
        let mut s = Settings::of("# head\nSetting_PC_Bloom = 0\nSetting_PC_Later = 7\nSetting_PC_MouseSensitivity = 1.25\nSetting_PC_Scale = 67\n");
        assert_eq!((s.get("Bloom"), s.number("MouseSensitivity"), s.get("Vignette"), s.get("QualityPreset"), s.get("Scale")), (0, 1.25, 1, PRESET_DEFAULT, 67));
        s.set("MouseSensitivity", 0.7);
        s.set("Vignette", 0.0);
        assert_eq!(s.text(), format!("{HEAD}Setting_PC_Bloom = 0\nSetting_PC_Later = 7\nSetting_PC_MouseSensitivity = 0.7\nSetting_PC_Scale = 67\nSetting_PC_Upscaling = 0\nSetting_PC_Vignette = 0\n"));
        assert_eq!(Settings::of(&s.text()), s);
        assert!(s.changed() && !Settings::default().changed());
        // A preset sets what it stands for, and is what they make. The picture's size isn't its.
        s.set("QualityPreset", 1.0);
        assert_eq!((s.get("Scale"), s.get("ShadowDistance"), s.get("DetailDistance"), s.get("QualityPreset")), (67, 2, 75, 1));
        s.set("ShadowDistance", 0.0);
        assert_eq!(s.get("QualityPreset"), 0);
        // Out of its bounds, or nonsense.
        let s = Settings::of("Setting_PC_Scale = 100\nSetting_PC_WindowMode = 99\nSetting_PC_FrameLimitNumber = 5\nSetting_PC_Bloom = maybe\nSetting_PC_MouseSensitivity = -4\n");
        assert_eq!((s.get("WindowMode"), s.get("FrameLimitNumber"), s.get("Bloom"), s.number("MouseSensitivity")), (1, 30, 1, 1.0));
    }

    #[test]
    fn a_file_of_an_earlier_version_means_what_it_meant() {
        let of = |t: &str| Settings::of(t);
        let s = of("Setting_PC_Sharpening = 0.4\nSetting_PC_FrameRateLimit = 2\n");
        assert_eq!((s.get("Sharpness"), s.get("FrameLimit"), s.get("WindowMode"), s.get("Scale"), s.get("AspectRatio")), (2, 7, 0, table::OWN_SIZE, 1));
        assert!(!s.text().contains("Sharpening") && !s.text().contains("FrameRateLimit"));
        assert_eq!(of("Setting_PC_FrameLimit = 3\nSetting_PC_FrameRateLimit = 0\n").get("FrameLimit"), 3);
        assert_eq!(of("Setting_PC_Bloom = 0\n").get("FrameLimit"), 1);
        // The picture's size: by Render Scale, or by Upscaling where a maker's upscaler ran.
        assert_eq!(of("Setting_PC_RenderScale = 5\nSetting_PC_UpscaleMode = 3\n").get("Scale"), 85);
        let up = |t: &str| ["Upscaling", "UpscalingQuality", "Scale", "Smoothing"].map(|id| of(t).get(id));
        assert_eq!(up("Setting_PC_RenderScale = 5\nSetting_PC_AntiAliasing = 2\n"), [2, 1, 100, 1]);
        assert_eq!(up("Setting_PC_UpscaleMode = 4\nSetting_PC_AntiAliasing = 3\n"), [3, 4, 100, 1]);
        // (One of 2026-12-26 to 28.)
        assert_eq!(up("Setting_PC_Scale = 58\nSetting_PC_AntiAliasing = 4\n"), [4, 2, 100, 1]);
        assert_eq!(up("Setting_PC_Scale = 125\nSetting_PC_AntiAliasing = 1\n"), [0, 1, 125, 0]);
        assert_eq!(up("Setting_PC_Scale = 80\nSetting_PC_Upscaling = 3\nSetting_PC_UpscalingQuality = 0\n"), [3, 0, 80, 1]);
        assert_eq!(["HudSize", "UiSize", "VSync"].map(|id| of("Setting_PC_Scale = 100\nSetting_PC_UiSize = 2\n").get(id)), [2, 2, 2]);
        assert_eq!(of("Setting_PC_Bloom = 0\n").get("VSync"), 0);
        // What the game has a page for itself.
        assert_eq!(before(""), Some(Before { blur: 0.0, no_hdr: false, sounds: false }));
        assert_eq!(before("Setting_PC_MouseMotionBlur = 3\nSetting_PC_HdrOutput = 1\nSetting_PC_PadSpeaker = 1\n"), Some(Before { blur: 0.5, no_hdr: true, sounds: true }));
        assert_eq!(before("Setting_PC_OwnPages = 1\nSetting_PC_HdrOutput = 1\n"), None);
        assert_eq!(of("Setting_PC_UpscaleMode = 3\nSetting_PC_AntiAliasing = 1\n").get("Scale"), table::OWN_SIZE);
        assert_eq!(of("Setting_PC_MouseSensitivity = 1.5\nSetting_PC_MouseSensitivityY = 0.8\n").get("MouseSensitivityUpDown"), 120);
        assert_eq!(of("Setting_PC_MouseSensitivityY = 1\n").get("MouseSensitivityUpDown"), 0);
        assert_eq!(of("Setting_PC_GeometryDetail = 3\n").get("GeometryDetail"), 4);
        // Read twice it is the same, and a new player's empty file is the defaults.
        let s = of("Setting_PC_RenderScale = 2\nSetting_PC_MouseMotionBlur = 1\n");
        assert_eq!(of(&s.text()), s);
        assert_eq!((of("").get("Scale"), of("").get("WindowMode"), of("").get("FrameLimit")), (100, 1, 7));
    }
}
