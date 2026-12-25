//! Quality presets: the Graphics list's Quality Preset sets the render scale and the graphics
//! settings together and shows Custom once one of them differs from every preset. The defaults
//! are the original's (High); no preset is chosen for the player (the user, 2026-11-06 night: a
//! launcher may offer one later).

use dsconfig::table::PRESETS;
/// Its options, and the one Reset gives (the settings' own defaults), in the table the launcher has too: 0 Custom, then the presets in order.
pub use dsconfig::table::{PRESET_DEFAULT as DEFAULT, PRESET_NAMES as NAMES};

fn key(id: &str) -> String {
    format!("Setting_PC_{id}")
}

/// The preset the settings match (its option), 0 (Custom) when none.
pub fn current() -> u32 {
    dsconfig::table::preset(|id| super::store::value(&key(id)).unwrap_or(u32::MAX))
}

/// Sets a preset's settings (an option of the Quality Preset choice; Custom changes nothing).
pub fn apply(choice: u32) {
    let Some(p) = choice.checked_sub(1).and_then(|i| PRESETS.get(i as usize)) else { return };
    for (id, v) in p.iter() {
        super::store::set_value(&key(id), *v);
    }
    crate::info!("pc settings: Quality Preset {}", NAMES[choice as usize]);
    super::apply();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_the_original() {
        assert_eq!(NAMES[DEFAULT as usize], "High");
        assert!(PRESETS[DEFAULT as usize - 1].iter().all(|&(_, v)| v == 0));
    }

    #[test]
    fn presets_differ() {
        for (i, a) in PRESETS.iter().enumerate() {
            for b in &PRESETS[i + 1..] {
                assert_ne!(a, b);
            }
            // Every preset sets the same settings (a change of one shows Custom).
            assert_eq!(a.iter().map(|x| x.0).collect::<Vec<_>>(), PRESETS[0].iter().map(|x| x.0).collect::<Vec<_>>());
        }
    }
}
