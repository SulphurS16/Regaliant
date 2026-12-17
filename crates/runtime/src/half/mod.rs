//! The new half of the renderer (docs/rebuild/PLAN.md section 2): the game's own parts. The
//! engine's makers of textures, targets, buffers and memory and its one routine that writes
//! commands of its own are taken over through the table of replacements (`own!`); the commands
//! themselves come from the port's own libSceAgc (`hle::libs::agc_cmd`), where the engine records
//! them. The general parts (the graphics layer, the PS5 library's work done natively) stay apart
//! from these, for the next port to start from.
//!
//! `DS_HALF=0` leaves every replacement of the new half out (the port as it was before it).

pub mod textures;

/// The new half's replacements are put in (`DS_HALF=0`: none).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_HALF").ok().as_deref() != Some("0"))
}

/// The new half's rows of the table of replacements (`own::all`).
pub fn tables() -> Vec<crate::own::Replace> {
    if !on() {
        crate::info!("half: the new half's replacements left out (DS_HALF=0)");
        return Vec::new();
    }
    textures::table()
}

/// For the status report.
pub fn status() -> String {
    if !on() {
        return String::new();
    }
    textures::status()
}
