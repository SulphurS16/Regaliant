//! The new half of the renderer (docs/rebuild/PLAN.md section 2): the game's own parts. The
//! engine's makers of textures, targets, buffers and memory and its one routine that writes
//! commands of its own are taken over through the table of replacements (`own!`); the commands
//! themselves come from the port's own libSceAgc (`hle::libs::agc_cmd`), where the engine records
//! them. The general parts (the graphics layer, the PS5 library's work done natively) stay apart
//! from these, for the next port to start from.
//!
//! `DS_HALF=0` leaves every replacement of the new half out (the port as it was before it).
//!
//! The direct path of commands (`agc::tape`), `DS_TAPE`: by default the renderer takes the
//! engine's commands as it recorded them, and nothing reads the command buffers back (since
//! 2026-12-17: 280 million commands compared with the reader's decode, all the same, and the tour
//! drawn from them); `check` takes them from the buffers and compares the kept ones packet by
//! packet; `0` takes them from the buffers as before.

pub mod drain;
pub mod streaming;
pub mod textures;

/// How the renderer gets the engine's commands (`DS_TAPE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tape {
    /// From the command buffers, as the reader decodes them.
    Off,
    /// From the buffers, and the kept commands compared with them.
    Check,
    /// From the kept commands.
    Drive,
}

pub fn tape() -> Tape {
    static T: std::sync::OnceLock<Tape> = std::sync::OnceLock::new();
    *T.get_or_init(|| tape_of(std::env::var("DS_TAPE").ok().as_deref()))
}

fn tape_of(v: Option<&str>) -> Tape {
    match v.map(str::trim) {
        Some("check") => Tape::Check,
        Some("0") => Tape::Off,
        _ => Tape::Drive,
    }
}

/// At start, before the game's code runs: the engine's commands kept from its first one when the
/// direct path is wanted.
pub fn init() {
    let t = tape();
    if t != Tape::Off {
        agc::tape::set_on(true);
        crate::info!("half: the engine's commands kept as it records them (DS_TAPE={}): {}", if t == Tape::Check { "check" } else { "1, the default" }, if t == Tape::Check { "compared with the command reader's decode" } else { "the renderer takes them, the command buffers are not read back" });
    } else {
        crate::info!("half: the engine's commands taken from the command buffers (DS_TAPE=0)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_direct_path_is_the_default() {
        assert_eq!(tape_of(None), Tape::Drive);
        assert_eq!(tape_of(Some("1")), Tape::Drive);
        assert_eq!(tape_of(Some(" check ")), Tape::Check);
        assert_eq!(tape_of(Some("0")), Tape::Off);
    }
}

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
    let mut t = textures::table();
    t.extend(drain::table());
    t.extend(streaming::table());
    t
}

/// For the status report.
pub fn status() -> String {
    if !on() {
        return String::new();
    }
    let mut s = textures::status();
    s += &drain::status();
    s += &streaming::status();
    s += &crate::native_rt::watch::maker_line();
    if agc::tape::on() {
        s += &format!("    half: tape: {}\n", agc::tape::status());
        s += &crate::native_rt::tape::status();
    }
    s
}
