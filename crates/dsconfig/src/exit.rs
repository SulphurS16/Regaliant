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
pub const FAULT: &str = "The game crashed. The logs show what happened.";

/// It was ended from outside: with the Task Manager, with its console, or at the end of the session.
pub fn outside(code: u32) -> bool {
    matches!(code, OUTSIDE | 0xC000_013A | 0x4001_0004)
}

/// What a player is told about an end. None: a good one.
pub fn said(code: u32) -> Option<&'static str> {
    Some(match code {
        FINE => return None,
        c if outside(c) => "The game was closed by another program.",
        ARGUMENT => "The game was started the wrong way. Use the launcher.",
        FILES => "The game's files are incomplete or damaged.",
        CARD => "The graphics driver stopped responding. Updating it may help.",
        MEMORY => "Your PC ran out of memory. Close other programs and try again.",
        PROCESSOR => "Your processor is too old for the game.",
        RUNNING => "The game is already running.",
        EARLY => "Another program is blocking the game. Close overlays and try again.",
        NO_CARD => "The game needs Vulkan 1.3. Updating your graphics driver may help.",
        START => "The game couldn't start. The logs show what happened.",
        _ => FAULT,
    })
}

/// The game told the player itself before it ended (or somebody ended it on purpose): nobody has to be told again.
pub fn told(code: u32) -> bool {
    outside(code) || matches!(code, FINE | FILES | CARD | MEMORY | PROCESSOR | RUNNING | EARLY | NO_CARD | 0xD500..=0xD5FF)
}
