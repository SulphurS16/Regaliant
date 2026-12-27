//! How the game ends, for whoever started it: what its program gives back (the runtime's `EXIT_*`, held together by its tests), and what the player is told about it. A number never changes its
//! meaning: a launcher of another version may have started it.

pub const FINE: u32 = 0;
/// It was ended from outside (the Task Manager gives this one), or its log couldn't be written.
pub const OUTSIDE: u32 = 1;
/// An argument it doesn't know.
pub const ARGUMENT: u32 = 2;
/// The game's files aren't there, or aren't right.
pub const FILES: u32 = 3;
/// The graphics card stopped answering.
pub const CARD: u32 = 5;
pub const MEMORY: u32 = 7;
/// The processor lacks what the game's code needs.
pub const PROCESSOR: u32 = 8;
/// It runs already, with the same settings and saves.
pub const RUNNING: u32 = 9;
/// Before its log: the addresses the game's code needs are taken, or the folder for shaders and logs isn't there.
pub const EARLY: u32 = 10;
/// No graphics card it can use.
pub const NO_CARD: u32 = 11;
/// The game's own programs couldn't be loaded.
pub const START: u32 = 0xD502;
/// What is said of every end that has no words of its own.
pub const FAULT: &str = "The game stopped because of a fault. The logs show what happened.";

/// What a player is told about an end. None: a good one.
pub fn said(code: u32) -> Option<&'static str> {
    Some(match code {
        FINE => return None,
        // (Closed with the console, and at the end of the session.)
        OUTSIDE | 0xC000_013A | 0x4001_0004 => "The game was ended from outside.",
        ARGUMENT => "The game was started in a way it doesn't know.",
        FILES => "The game's files aren't right.",
        CARD => "The graphics card stopped answering. A current driver may help.",
        MEMORY => "The PC ran out of memory. Close other programs and try again.",
        PROCESSOR => "This PC's processor is too old for the game.",
        RUNNING => "The game is already running.",
        EARLY => "Another program is in the way of the game. Close overlays and try again.",
        NO_CARD => "The graphics card can't be used. Restart the PC or update its driver.",
        START => "The game couldn't start. The logs show what happened.",
        _ => FAULT,
    })
}

/// The game told the player itself before it ended (or somebody ended it on purpose): nobody has to be told again.
pub fn told(code: u32) -> bool {
    matches!(code, FINE | OUTSIDE | FILES | CARD | MEMORY | PROCESSOR | RUNNING | EARLY | NO_CARD | 0xD500..=0xD5FF | 0xC000_013A | 0x4001_0004)
}
