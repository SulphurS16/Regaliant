//! The game's languages. Each of its releases offers those of its region alone, while every copy holds the texts of 25 languages and the voices of 8: all that the player's copy has are offered (GitHub 29 and 82;
//! until 2026-12-28 a setting of the port's chose another region's list). What the launcher's first page says holds from the start, whatever the game kept in its own options, and what the player chooses on the
//! game's own LANGUAGE page stands in the launcher from then on: there is one choice, in two places.
//!
//! In the game's code (01.007.000): `PlatformServices::SetTitles(const TitleInfo *, size_t)` (0x883f00) has a record of 0xB8 bytes for each release, with the languages it offers as bits at +0x30 (texts), +0x38
//! (subtitles), +0x40 (voices) and +0x48 (what else comes in several languages). Its language manager ([0x2eed5a8]) keeps for each of the four, 0x5D8 bytes apart, the one it is at (+0xC) and the ones offered (+0x10),
//! and for each of its 35 languages, 0x78 bytes apart, the one that stands in for it (+0x176C) and its code (+0x1778, how long at +0x1780). One is set by 0x865210 (the manager, which of the four, the language): at the
//! start all four to the system's (0x865910), then those kept with the game's options (0x22410).

use crate::pcsettings::store;
use dsconfig::table::LANGUAGES;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

const MANAGER: u64 = 0x2eed5a8;
const TEXTS: u64 = 0;
const SUBTITLES: u64 = 1;
const VOICES: u64 = 2;
const EACH: u64 = 0x5D8;
const COUNT: u64 = 35;
const SETTINGS: [(u64, &str); 3] = [(TEXTS, "Setting_PC_Language"), (SUBTITLES, "Setting_PC_Subtitles"), (VOICES, "Setting_PC_Voices")];
/// The function that reads the options the game kept, and the one that sets all four.
const KEPT: std::ops::Range<u64> = 0x22410..0x24700;
const ALL_FOUR: std::ops::Range<u64> = 0x865910..0x865960;
const START: std::ops::Range<u64> = 0x3c2b0..0x3d800;

const NAMES: [&str; 4] = ["texts", "subtitles", "voices", "other parts"];

/// The system's language as the game took it at its start (`u32::MAX`: not yet).
static SYSTEM: AtomicU32 = AtomicU32::new(u32::MAX);
/// The start's own calls are over.
static STARTED: AtomicBool = AtomicBool::new(false);
/// The game's options are read.
static READ: AtomicBool = AtomicBool::new(false);

fn base() -> Option<u64> {
    crate::loader::main_module().map(|m| m.base)
}
fn at(a: u64) -> Option<u64> {
    (a >= 0x10000 && crate::mem::readable(a, 8)).then(|| unsafe { (a as *const u64).read_volatile() })
}
fn manager() -> Option<u64> {
    at(base()? + MANAGER).filter(|m| *m >= 0x10000 && crate::mem::readable(*m, 0x2800))
}

/// English and Britain's: two texts, one voice. (Each release names it as its own list does.)
const ENGLISH: [u32; 2] = [9, 10];

/// The languages this copy has the files of, as bits: texts, voices.
fn there() -> (u64, u64) {
    let has = |guest: String| crate::hle::kernel::fs::exists(&guest);
    let bits = |f: &dyn Fn(&dsconfig::table::Language) -> bool| LANGUAGES.iter().filter(|l| f(l)).fold(0u64, |a, l| a | 1 << l.number);
    let voices = bits(&|l| l.voices.is_some_and(|v| has(format!("/app0/sound/streams/02_dialogue/{v}"))));
    (bits(&|l| has(format!("/app0/text/common/_cmn/ui.{}.ctxt", l.code))), if voices >> ENGLISH[0] & 1 != 0 { voices | 1 << ENGLISH[1] } else { voices })
}

/// At the entry of `SetTitles`: every release's list becomes the one of all of them, as far as the copy has the files.
pub extern "sysv64" fn titles_hook(regs: *const u64, _arg: u32) {
    // SAFETY: the call's registers (`patch::Patcher::hook`): rsi the records, rdx how many. They are the game's own, made at its start and read once after this.
    unsafe {
        let (titles, n) = (*regs.add(6), *regs.add(2));
        if titles < 0x10000 || n == 0 || n > 32 || !crate::mem::readable(titles, n * 0xB8) {
            return;
        }
        let bits = |i: u64, k: u64| (titles + i * 0xB8 + 0x30 + k * 8) as *mut u64;
        let (texts, voices) = there();
        for k in 0..4 {
            let all = (0..n).fold(0, |a, i| a | *bits(i, k));
            // (A copy that lies otherwise than this one keeps its own list.)
            let has = all & if k == VOICES { voices } else { texts };
            crate::info!("languages: {} {all:#x} of all releases, {has:#x} with files here", NAMES[k as usize]);
            for i in (0..n).filter(|_| has != 0) {
                let twice = ENGLISH[(*bits(i, k) >> ENGLISH[1] & 1 == 0) as usize];
                *bits(i, k) = if k == VOICES { has & !(1 << twice) } else { has };
            }
        }
    }
}

/// What the player set for one of the four (the last goes with the texts). None: whatever the game has.
fn chosen(which: u64) -> Option<u32> {
    let system = || Some(SYSTEM.load(Relaxed)).filter(|l| *l != u32::MAX);
    let texts = store::kept(SETTINGS[0].1).and_then(|l| if l == 0 { system() } else { Some(l) });
    match SETTINGS[1..].iter().find(|s| s.0 == which) {
        // (0: the same as the texts.)
        Some(s) => store::kept(s.1).filter(|l| *l != 0).or(texts),
        None => texts,
    }
}

/// At the entry of the function that sets one: what the game sets at its start is what the player chose, where they did.
pub extern "sysv64" fn set_hook(regs: *const u64, _arg: u32) {
    let Some(base) = base() else { return };
    // SAFETY: as above: rsi which of the four, rdx the language. The game's own stack holds where the call came from (as at `dispmode`'s size getter).
    unsafe {
        let regs = regs as *mut u64;
        let (which, language) = (*regs.add(6) as u32 as u64, *regs.add(2) as u32);
        let from = ((*regs.add(4)).wrapping_add(0xd8) as *const u64).read_unaligned().wrapping_sub(base);
        let start = !STARTED.load(Relaxed) && (ALL_FOUR.contains(&from) || START.contains(&from));
        if !start && !KEPT.contains(&from) {
            return;
        }
        if start && which == TEXTS {
            SYSTEM.store(language, Relaxed);
        }
        let named = |l: u32| if which == VOICES && ENGLISH.contains(&l) { ENGLISH.into_iter().find(|e| at(*regs.add(7) + which * EACH + 0x10).is_some_and(|o| o >> *e & 1 != 0)).unwrap_or(l) } else { l };
        if let Some(l) = chosen(which).map(named).filter(|l| *l != language) {
            crate::info!("languages: the {} are {l} as set, not {language}", NAMES[which.min(3) as usize]);
            *regs.add(2) = l as u64;
        }
        if start && which == 3 {
            STARTED.store(true, Relaxed);
        }
    }
}

/// At the entry of the function that reads the options the game kept.
pub extern "sysv64" fn read_hook(_regs: *const u64, _arg: u32) {
    READ.store(true, Relaxed);
}
/// The game has read the options it kept (none: a first start).
pub fn options_read() -> bool {
    READ.load(Relaxed)
}

/// The one that is taken for a language that isn't offered, as the game finds it: the one that stands in for it, and in the end the release's own.
fn stand_in(m: u64, which: u64, mut l: u32) -> Option<u32> {
    let offered = at(m + which * EACH + 0x10)?;
    for _ in 0..8 {
        if l as u64 >= COUNT {
            return None;
        }
        if offered >> l & 1 != 0 {
            return Some(l);
        }
        match at(m + 0x1768 + l as u64 * 0x78).map(|w| (w >> 32) as u32)? {
            0 => return at(m).map(|w| w as u32),
            p => l = p,
        }
    }
    None
}

/// Now and then (`pcsettings::tick`): what the player chose on the game's own page is kept as the launcher's.
pub fn tick() {
    static LAST: Mutex<Option<[u32; 3]>> = Mutex::new(None);
    if !READ.load(Relaxed) && !crate::pcsettings::pointer::menu_open() {
        return;
    }
    let Some(m) = manager() else { return };
    let now = [TEXTS, SUBTITLES, VOICES].map(|k| at(m + k * EACH + 8).map_or(0, |w| (w >> 32) as u32));
    if now.iter().any(|l| *l == 0 || *l as u64 >= COUNT) {
        return;
    }
    let mut last = LAST.lock();
    let before = last.replace(now);
    let system = SYSTEM.load(Relaxed);
    let new = match before {
        Some(b) => b != now,
        // (A game that had its own before this version: what it is at is what the launcher shows.)
        None => {
            crate::info!("languages: texts {}, subtitles {}, voices {}, the system's {system}", now[0], now[1], now[2]);
            store::kept(SETTINGS[0].1).is_none() && now[0] != system && system != u32::MAX
        }
    };
    if !new {
        return;
    }
    // (0: as the texts. One voice for both kinds of English.)
    let other = |which: u64| {
        let l = now[which as usize];
        let one = |l: u32| if which == VOICES && l == ENGLISH[1] { ENGLISH[0] } else { l };
        if stand_in(m, which, now[0]).is_some_and(|s| one(s) == one(l)) { 0 } else { one(l) }
    };
    for (which, name) in SETTINGS {
        store::set_value(name, if which == TEXTS { now[0] } else { other(which) });
    }
}
