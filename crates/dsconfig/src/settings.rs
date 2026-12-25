//! pcsettings.txt as the game reads and writes it (the runtime's `pcsettings::store`), for whoever sets something while the game isn't running: the launcher. The runtime's tests hold the two
//! together. What isn't in the file is at its default; what this version doesn't know stays in it.

use crate::table::{self, Kind, PRESET_DEFAULT, PRESETS};
use std::collections::BTreeMap;
use std::path::Path;

const HEAD: &str = "# PC settings (the game's SETTINGS screen, PC tab); written by the port\n";
/// Sharpening's amounts, its options in order.
pub const SHARPNESS: [f32; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];

/// A value as the file has it.
fn written(kind: Kind, v: f32) -> String {
    if matches!(kind, Kind::Slider(..)) {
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
        let (mut l, mut old) = (BTreeMap::new(), Vec::new());
        for (k, v) in text.lines().map(str::trim).filter(|l| !l.starts_with('#')).filter_map(|l| l.split_once('=')).map(|(k, v)| (k.trim(), v.trim())) {
            // (Settings of earlier versions under the names they have now, unless those are there too.)
            match k {
                "Setting_PC_Sharpening" => {
                    let near = v.parse::<f32>().ok().filter(|x| x.is_finite()).and_then(|x| (0..SHARPNESS.len()).min_by(|a, b| (SHARPNESS[*a] - x).abs().total_cmp(&(SHARPNESS[*b] - x).abs())));
                    old.extend(near.map(|i| ("Setting_PC_Sharpness", i as u32)));
                }
                "Setting_PC_FrameRateLimit" => old.extend(v.parse().ok().map(|x| ("Setting_PC_FrameLimit", crate::display::limit_of_old(x)))),
                _ => drop(l.insert(k.to_string(), v.to_string())),
            }
        }
        for (k, v) in old {
            l.entry(k.to_string()).or_insert(v.to_string());
        }
        Settings(l)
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

    /// What a setting is at: of a choice its number, of a slider the value.
    pub fn number(&self, id: &str) -> f32 {
        let Some(d) = table::def(id) else { return 0.0 };
        let kept = self.0.get(&d.key()).and_then(|v| match v.as_str() {
            "true" | "on" => Some(1.0),
            "false" | "off" => Some(0.0),
            v => v.parse::<f32>().ok().filter(|v| v.is_finite()),
        });
        match d.kind {
            Kind::Toggle(on) => kept.unwrap_or(on as u32 as f32),
            Kind::Choice(l, at) => kept.map_or(at as f32, |v| v.clamp(0.0, l.len() as f32 - 1.0).trunc()),
            Kind::Slider(from, to, at) => kept.unwrap_or(at).clamp(from, to),
            Kind::Number(from, to, at, _) => kept.unwrap_or(at as f32).clamp(from as f32, to as f32).trunc(),
            Kind::AntiAliasing => kept.unwrap_or(0.0),
            Kind::Preset => table::preset(|id| self.get(id)) as f32,
            Kind::Monitor | Kind::Resolution | Kind::RefreshRate | Kind::AudioDevice => 0.0,
        }
    }
    pub fn get(&self, id: &str) -> u32 {
        self.number(id) as u32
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
        let mut s = Settings::of("# head\nSetting_PC_Bloom = 0\nSetting_PC_Later = 7\nSetting_PC_MouseSensitivity = 1.25\n");
        assert_eq!((s.get("Bloom"), s.number("MouseSensitivity"), s.get("Vignette"), s.get("QualityPreset")), (0, 1.25, 1, PRESET_DEFAULT));
        s.set("MouseSensitivity", 0.7);
        s.set("Vignette", 0.0);
        assert_eq!(s.text(), format!("{HEAD}Setting_PC_Bloom = 0\nSetting_PC_Later = 7\nSetting_PC_MouseSensitivity = 0.7\nSetting_PC_Vignette = 0\n"));
        assert_eq!(Settings::of(&s.text()), s);
        assert!(s.changed() && !Settings::default().changed());
        // A preset sets what it stands for, and is what they make.
        s.set("QualityPreset", 1.0);
        assert_eq!((s.get("RenderScale"), s.get("ShadowDistance"), s.get("QualityPreset")), (3, 3, 1));
        s.set("ShadowDistance", 0.0);
        assert_eq!(s.get("QualityPreset"), 0);
        // Out of its bounds, or nonsense.
        let s = Settings::of("Setting_PC_WindowMode = 99\nSetting_PC_FrameLimitNumber = 5\nSetting_PC_Bloom = maybe\n");
        assert_eq!((s.get("WindowMode"), s.get("FrameLimitNumber"), s.get("Bloom")), (2, 30, 1));
    }

    #[test]
    fn earlier_names_are_carried_over() {
        let s = Settings::of("Setting_PC_Sharpening = 0.4\nSetting_PC_FrameRateLimit = 2\n");
        assert_eq!((s.get("Sharpness"), s.get("FrameLimit")), (2, 7));
        assert!(!s.text().contains("Sharpening") && !s.text().contains("FrameRateLimit"));
        assert_eq!(Settings::of("Setting_PC_FrameLimit = 3\nSetting_PC_FrameRateLimit = 0\n").get("FrameLimit"), 3);
    }
}
