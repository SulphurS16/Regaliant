//! The port's own texts in the languages of the game, for the game's pages and messages and for the launcher: `words/<language>.txt`, a line for each: the English
//! text, a tab, the other language's. `{}` stands for what changes in it (a number, a name). What has no line stays English. `words/en.txt` lists them all. The
//! languages go by the names of the game's text files (`ui.<language>.ctxt`); in them `zh` is traditional Chinese and `zh-mo` simplified.
//!
//! (After the owner's other ports, whose translations stand here wherever they say the same: docs/PROVENANCE.md.)

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

/// The languages besides English.
static FILES: [(&str, &str); 21] = [
    ("ar", include_str!("words/ar.txt")),
    ("da", include_str!("words/da.txt")),
    ("de", include_str!("words/de.txt")),
    ("es", include_str!("words/es.txt")),
    ("es-419", include_str!("words/es-419.txt")),
    ("fi", include_str!("words/fi.txt")),
    ("fr", include_str!("words/fr.txt")),
    ("it", include_str!("words/it.txt")),
    ("ja", include_str!("words/ja.txt")),
    ("ko", include_str!("words/ko.txt")),
    ("nl", include_str!("words/nl.txt")),
    ("no", include_str!("words/no.txt")),
    ("pl", include_str!("words/pl.txt")),
    ("pt", include_str!("words/pt.txt")),
    ("pt-br", include_str!("words/pt-br.txt")),
    ("ru", include_str!("words/ru.txt")),
    ("sv", include_str!("words/sv.txt")),
    ("th", include_str!("words/th.txt")),
    ("tr", include_str!("words/tr.txt")),
    ("zh", include_str!("words/zh.txt")),
    ("zh-mo", include_str!("words/zh-mo.txt")),
];

/// The languages there are words in, English too.
pub fn languages() -> impl Iterator<Item = &'static str> {
    std::iter::once("en").chain(FILES.iter().map(|f| f.0))
}

#[derive(Default)]
struct Words {
    whole: HashMap<&'static str, &'static str>,
    /// Texts with something in them that changes: what stands around it, and the other language's.
    parts: Vec<(Vec<&'static str>, &'static str)>,
}

fn words(language: &str) -> Option<&'static Words> {
    static ALL: [OnceLock<Words>; FILES.len()] = [const { OnceLock::new() }; FILES.len()];
    let i = FILES.iter().position(|f| f.0 == known(language))?;
    Some(ALL[i].get_or_init(|| {
        let mut w = Words::default();
        for (from, to) in FILES[i].1.lines().filter(|l| !l.starts_with('#')).filter_map(|l| l.split_once('\t')).filter(|l| !l.1.is_empty()) {
            if from.contains("{}") { w.parts.push((from.split("{}").collect(), to)) } else { w.whole.insert(from, to); }
        }
        // (The longest first: "Version {} is out." before one that is only a part of it.)
        w.parts.sort_by_key(|p| std::cmp::Reverse(p.0.iter().map(|x| x.len()).sum::<usize>()));
        w
    }))
}

/// Canada's French is France's here (the game has a file for it with nothing in it).
fn known(language: &str) -> &str {
    if language == "fr-ca" { "fr" } else { language }
}

/// What stands for each `{}` of a text, put into the other language's in the same order.
fn fill(pieces: &[&str], to: &str, text: &str) -> Option<String> {
    let mut rest = text.strip_prefix(pieces[0])?;
    let mut given = Vec::new();
    for (k, piece) in pieces[1..].iter().enumerate() {
        // (The last piece ends the text.)
        let i = if k + 2 == pieces.len() { rest.strip_suffix(piece)?.len() } else { rest.find(piece)? };
        given.push(&rest[..i]);
        rest = &rest[i + piece.len()..];
    }
    let mut given = given.into_iter();
    let mut out = String::new();
    for (k, piece) in to.split("{}").enumerate() {
        if k > 0 {
            out += given.next()?;
        }
        out += piece;
    }
    Some(out)
}

/// A text in a language, English where it has none. Paragraphs (an empty line between them) are texts of their own.
pub fn say(language: &str, text: &str) -> String {
    let Some(w) = words(language) else { return text.to_string() };
    let one = |t: &str| {
        // (Numbers and names such as DLSS are the same everywhere.)
        if !t.bytes().any(|b| b.is_ascii_lowercase()) {
            return t.to_string();
        }
        w.whole.get(t).map(|t| t.to_string()).or_else(|| w.parts.iter().find_map(|(pieces, to)| fill(pieces, to, t))).unwrap_or_else(|| t.to_string())
    };
    text.split("\n\n").map(one).collect::<Vec<_>>().join("\n\n")
}

/// A text in the language the player reads, with what changes in it: each `{}` in its place.
pub fn put(text: &str, parts: &[&str]) -> String {
    let t = t(text);
    let mut parts = parts.iter();
    let mut out = String::new();
    for (k, piece) in t.split("{}").enumerate() {
        if k > 0 {
            out += parts.next().copied().unwrap_or("");
        }
        out += piece;
    }
    out
}

/// The same in capitals, as the game writes its headings (scripts without them stay as they are).
pub fn capitals(language: &str, text: &str) -> String {
    let t = say(language, text);
    // (Turkish keeps the dot of its i.)
    if language == "tr" { t.replace('i', "\u{130}").to_uppercase() } else { t.to_uppercase() }
}

/// Every letter of a language's texts that isn't on an English keyboard, for whoever has to see that its font has them.
pub fn letters(language: &str) -> std::collections::BTreeSet<char> {
    FILES.iter().filter(|f| f.0 == language).flat_map(|f| f.1.lines()).filter_map(|l| l.split_once('\t')).flat_map(|l| l.1.chars()).filter(|c| !c.is_ascii()).collect()
}

/// Which language the player reads now: 0 English, else its place in `FILES` and one.
static SPOKEN: AtomicU8 = AtomicU8::new(0);
/// The language from now on, by the name of the game's text file.
pub fn speak(language: &str) {
    SPOKEN.store(FILES.iter().position(|f| f.0 == known(language)).map_or(0, |i| i as u8 + 1), Relaxed);
}
pub fn spoken() -> &'static str {
    match SPOKEN.load(Relaxed) {
        0 => "en",
        n => FILES[n as usize - 1].0,
    }
}
/// A text in the language the player reads.
pub fn t(text: &str) -> String {
    say(spoken(), text)
}

/// The language of a system, by its own two or three letters and the country's. None: one there are no words in. (Chinese: traditional where it is written so.)
pub fn of_system(language: &str, country: &str) -> Option<&'static str> {
    let c = country.to_ascii_uppercase();
    Some(match language.to_ascii_lowercase().as_str() {
        "en" => "en",
        "ar" => "ar",
        "da" => "da",
        "de" => "de",
        "es" if matches!(c.as_str(), "" | "ES") => "es",
        "es" => "es-419",
        "fi" => "fi",
        "fr" => "fr",
        "it" => "it",
        "ja" => "ja",
        "ko" => "ko",
        "nl" => "nl",
        "no" | "nb" | "nn" => "no",
        "pl" => "pl",
        "pt" if c == "BR" => "pt-br",
        "pt" => "pt",
        "ru" => "ru",
        "sv" => "sv",
        "th" => "th",
        "tr" => "tr",
        "zh" if matches!(c.as_str(), "TW" | "HK" | "MO" | "HANT") => "zh",
        "zh" => "zh-mo",
        _ => return None,
    })
}

/// The languages the player set in the system, the wanted first (`("pt", "BR")`).
pub fn wanted() -> Vec<(String, String)> {
    // (`de-DE`, `zh-Hant-TW`, `pt_BR.UTF-8`: the language, and the country or the script where there is one.)
    let one = |s: &str| {
        let s = s.split(['.', '@']).next().unwrap_or("");
        let mut l = s.split(['-', '_']);
        let language = l.next().unwrap_or("").to_string();
        (language, l.last().unwrap_or("").to_string())
    };
    #[cfg(windows)]
    let names: Vec<String> = {
        use windows_sys::Win32::Globalization::{GetUserPreferredUILanguages, MUI_LANGUAGE_NAME};
        let (mut n, mut long) = (0u32, 0u32);
        // SAFETY: asked how long the list is, then for it in room that long.
        let buf = unsafe {
            GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &mut n, std::ptr::null_mut(), &mut long);
            let mut b = vec![0u16; long as usize];
            if GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &mut n, b.as_mut_ptr(), &mut long) == 0 { Vec::new() } else { b }
        };
        buf.split(|c| *c == 0).filter(|s| !s.is_empty()).map(String::from_utf16_lossy).collect()
    };
    #[cfg(not(windows))]
    let names: Vec<String> = ["LANGUAGE", "LC_ALL", "LC_MESSAGES", "LANG"].iter().filter_map(|k| std::env::var(k).ok()).flat_map(|v| v.split(':').map(str::to_string).collect::<Vec<_>>()).filter(|v| !v.is_empty() && v != "C" && v != "POSIX").collect();
    names.iter().map(|n| one(n)).filter(|l| !l.0.is_empty()).collect()
}

/// The language for the port's messages and the launcher: the one the game's texts are in (`game`, from its options: `saves::language`) where the player could
/// choose theirs in it (`region`: the game's list of languages, `offered`), else the system's.
pub fn for_player(game: Option<&str>, region: u32, wanted: &[(String, String)]) -> &'static str {
    let system = wanted.iter().find_map(|(l, c)| of_system(l, c));
    let game = game.map(known).and_then(|g| languages().find(|l| *l == g.trim_end_matches("-gb")));
    match (game, system) {
        // (English for want of the player's own: a Korean's European copy.)
        (Some("en"), Some(s)) if !offered(region).contains(&s) => s,
        (Some(g), _) => g,
        (None, s) => s.unwrap_or("en"),
    }
}

/// The language for whoever uses this copy of the port, from what is on the disk: the game's options, its region, the system. `DS_LANGUAGE=<name of the game's text file>`, a test.
pub fn reader(p: &crate::paths::Paths) -> &'static str {
    if let Some(l) = std::env::var("DS_LANGUAGE").ok().and_then(|v| languages().find(|l| *l == v)) {
        return l;
    }
    let region = match crate::settings::Settings::read(&p.settings_file()).unwrap_or_default().get("LanguageRegion") {
        0 => {
            let game = p.chosen_game().filter(|g| g.exists());
            game.and_then(|g| if crate::zar::is_archive_path(&g) { crate::zar::Source::open(&g).ok() } else { Some(crate::zar::Source::Dir(g)) }).map_or(0, |s| crate::game::region(&s))
        }
        n => n,
    };
    // (The folder of saves the game used last. Without one there are no options either.)
    let saves = files::read_text(&p.save_folder_record()).ok().flatten().map(|s| std::path::PathBuf::from(s.trim())).filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| p.saves());
    for_player(crate::saves::language(&saves).as_deref(), region, &wanted())
}

/// The languages the game lists for a region (its `userDefinedParam1`; 0 or another number: Europe's).
pub fn offered(region: u32) -> &'static [&'static str] {
    match region {
        1 => &["en", "fr", "pt-br", "es-419"],
        3 => &["en", "ja"],
        4 => &["en", "th", "ko", "zh-mo", "zh"],
        _ => &["en", "fr", "it", "pl", "ru", "sv", "ar", "nl", "fi", "de", "no", "pt", "es", "tr", "da"],
    }
}

/// The text is one that is read from the right.
pub fn from_the_right(text: &str) -> bool {
    text.chars().any(|c| ('\u{600}'..='\u{6FF}').contains(&c))
}

/// An Arabic text as it is drawn: its letters in the shapes they take beside each other, the last one first. (For whoever draws letters one by one from the left; the
/// game does it for its own menus, Windows for its.) Everything else as it is.
pub fn drawn(text: &str) -> String {
    /// Where a letter's shapes begin in Unicode's list of them, and whether it joins the one after it.
    const SHAPES: [(char, u32, bool); 36] = [
        ('\u{621}', 0xFE80, false), ('\u{622}', 0xFE81, false), ('\u{623}', 0xFE83, false), ('\u{624}', 0xFE85, false), ('\u{625}', 0xFE87, false), ('\u{626}', 0xFE89, true),
        ('\u{627}', 0xFE8D, false), ('\u{628}', 0xFE8F, true), ('\u{629}', 0xFE93, false), ('\u{62A}', 0xFE95, true), ('\u{62B}', 0xFE99, true), ('\u{62C}', 0xFE9D, true),
        ('\u{62D}', 0xFEA1, true), ('\u{62E}', 0xFEA5, true), ('\u{62F}', 0xFEA9, false), ('\u{630}', 0xFEAB, false), ('\u{631}', 0xFEAD, false), ('\u{632}', 0xFEAF, false),
        ('\u{633}', 0xFEB1, true), ('\u{634}', 0xFEB5, true), ('\u{635}', 0xFEB9, true), ('\u{636}', 0xFEBD, true), ('\u{637}', 0xFEC1, true), ('\u{638}', 0xFEC5, true),
        ('\u{639}', 0xFEC9, true), ('\u{63A}', 0xFECD, true), ('\u{641}', 0xFED1, true), ('\u{642}', 0xFED5, true), ('\u{643}', 0xFED9, true), ('\u{644}', 0xFEDD, true),
        ('\u{645}', 0xFEE1, true), ('\u{646}', 0xFEE5, true), ('\u{647}', 0xFEE9, true), ('\u{648}', 0xFEED, false), ('\u{649}', 0xFEEF, false), ('\u{64A}', 0xFEF1, true),
    ];
    const HAMZA: char = '\u{621}';
    const LAM: char = '\u{644}';
    if !from_the_right(text) {
        return text.to_string();
    }
    let shape = |c: char| SHAPES.iter().find(|s| s.0 == c);
    // (Marks above and below letters don't come between them.)
    let l: Vec<char> = text.chars().filter(|c| !('\u{64B}'..='\u{652}').contains(c)).collect();
    let mut out: Vec<char> = Vec::new();
    let (mut i, mut joined) = (0, false);
    while i < l.len() {
        let Some(&(c, first, joins)) = shape(l[i]) else {
            out.push(l[i]);
            (joined, i) = (false, i + 1);
            continue;
        };
        // (Lam and an alef after it are one letter.)
        let alef = match l.get(i + 1).filter(|_| c == LAM) { Some('\u{622}') => 0xFEF5, Some('\u{623}') => 0xFEF7, Some('\u{625}') => 0xFEF9, Some('\u{627}') => 0xFEFB, _ => 0 };
        if alef != 0 {
            out.extend(char::from_u32(alef + joined as u32));
            (joined, i) = (false, i + 2);
            continue;
        }
        let next = joins && l.get(i + 1).is_some_and(|n| *n != HAMZA && shape(*n).is_some());
        // (Their order there: alone, last, first, in the middle.)
        out.extend(char::from_u32(first + if c == HAMZA { 0 } else { joined as u32 + 2 * next as u32 }));
        (joined, i) = (next, i + 1);
    }
    // The last first, but for numbers and other scripts' words, which keep their order; brackets turn round.
    let turned = |c: char| match c { '(' => ')', ')' => '(', '[' => ']', ']' => '[', c => c };
    let mut line: Vec<char> = Vec::with_capacity(out.len());
    for (keeps, part) in runs(&out).into_iter().rev() {
        if keeps { line.extend(part) } else { line.extend(part.iter().rev().map(|c| turned(*c))) }
    }
    line.into_iter().collect()
}
/// An Arabic text's parts, in the order it is read: numbers and other scripts' words, which are read from the left (true), and what is between them.
fn runs(l: &[char]) -> Vec<(bool, &[char])> {
    let left = |c: char| c.is_alphanumeric() && !matches!(c, '\u{600}'..='\u{6FF}' | '\u{FE70}'..='\u{FEFF}');
    // (A word may begin with a point: ".zar".)
    let begins = |i: usize| left(l[i]) || l[i] == '.' && l.get(i + 1).is_some_and(|c| left(*c)) && (i == 0 || l[i - 1] == ' ');
    let (mut out, mut from) = (Vec::new(), 0);
    while from < l.len() {
        let keeps = begins(from);
        let mut to = from + 1;
        // (A word or number goes on over what stands within it: 1.07, 16:9, a folder, a name of two words.)
        while to < l.len() && if keeps { left(l[to]) || matches!(l[to], '.' | '/' | '\\' | ':' | '-' | '+' | ' ' | '&' | '\'' | '_') && l.get(to + 1).is_some_and(|c| left(*c) || *c == '\\') } else { !begins(to) } {
            to += 1;
        }
        out.push((keeps, &l[from..to]));
        from = to;
    }
    out
}
/// The same text for whoever puts letters in order by itself, as Windows does: a number of two parts ("2560 x 1440") stays together, with a mark on both sides that says
/// it is read from the left.
pub fn marked(text: &str) -> String {
    if !from_the_right(text) {
        return text.to_string();
    }
    let l: Vec<char> = text.chars().collect();
    runs(&l).into_iter().map(|(keeps, p)| { let p: String = p.iter().collect(); if keeps { format!("\u{200E}{p}\u{200E}") } else { p } }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_changes_in_a_text_stays_in_place() {
        assert_eq!(fill(&["", " of ", " earned"], "{} von {} erhalten", "3 of 24 earned").as_deref(), Some("3 von 24 erhalten"));
        assert_eq!(fill(&["Display (", ")"], "Bildschirm ({})", "Display (165)").as_deref(), Some("Bildschirm (165)"));
        assert_eq!(fill(&["Display (", ")"], "x", "Unlimited"), None);
        assert_eq!((say("en", "Display (165)").as_str(), say("de", "DLSS").as_str(), say("fr-ca", "Off")), ("Display (165)", "DLSS", say("fr", "Off")));
        // Each paragraph by itself, what has no words as it is.
        assert_eq!(say("de", "On\n\nC:\\Games\n\nOff"), format!("{}\n\nC:\\Games\n\n{}", say("de", "On"), say("de", "Off")));
        assert_eq!(capitals("tr", "x i"), "X \u{130}");
    }

    #[test]
    fn the_player_reads_their_own_language() {
        let w = |l: &str, c: &str| vec![(l.to_string(), c.to_string())];
        // The game's where it was chosen or could have been, else the system's.
        assert_eq!(for_player(Some("en-gb"), 2, &w("de", "DE")), "en");
        assert_eq!(for_player(Some("en-gb"), 2, &w("ko", "KR")), "ko");
        assert_eq!(for_player(Some("fr-ca"), 1, &w("en", "CA")), "fr");
        assert_eq!(for_player(None, 0, &w("pt", "BR")), "pt-br");
        assert_eq!(for_player(None, 0, &[("cs".into(), "CZ".into()), ("de".into(), "DE".into())]), "de");
        assert_eq!(for_player(Some("xx-00"), 0, &w("cs", "CZ")), "en");
        assert_eq!((of_system("zh", "Hant"), of_system("zh", "CN"), of_system("nb", "NO"), of_system("es", "MX")), (Some("zh"), Some("zh-mo"), Some("no"), Some("es-419")));
        for r in 0..=4 {
            assert!(offered(r).iter().all(|l| languages().any(|x| x == *l)));
        }
    }

    #[test]
    fn arabic_letters_join() {
        // Seen, lam with alef, meem: the last one first.
        assert_eq!(drawn("\u{633}\u{644}\u{627}\u{645}"), "\u{FEE1}\u{FEFC}\u{FEB3}");
        assert_eq!(drawn("\u{628}\u{628} 16:9 (\u{627})"), "(\u{FE8D}) 16:9 \u{FE90}\u{FE91}");
        assert_eq!(drawn("16:9 (x)"), "16:9 (x)");
        assert_eq!(marked("\u{627} (2560 x 1440)"), "\u{627} (\u{200E}2560 x 1440\u{200E})");
        assert_eq!((marked("\u{627} .zar."), drawn("\u{627} .zar.")), ("\u{627} \u{200E}.zar\u{200E}.".to_string(), "..zar \u{FE8D}".to_string()));
    }

    /// Every list: known lines only and all of them, as many `{}` on both sides, no colon or semicolon in any script, and no longer than there is room for.
    #[test]
    fn every_word_list_is_whole_and_fits() {
        let known: std::collections::HashSet<&str> = include_str!("words/en.txt").lines().filter(|l| !l.starts_with('#') && !l.is_empty()).collect();
        let mut bad = Vec::new();
        for (language, file) in FILES {
            let mut seen = std::collections::HashSet::new();
            for l in file.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
                let Some((from, to)) = l.split_once('\t') else { bad.push(format!("{language}: no tab: {l}")); continue };
                if !known.contains(from) { bad.push(format!("{language}: not a text of the port's: {from}")); }
                if !seen.insert(from) { bad.push(format!("{language}: twice: {from}")); }
                if to.trim() != to || to.is_empty() { bad.push(format!("{language}: blanks around it, or nothing: {from}")); }
                if to.contains([':', ';', '\u{FF1A}', '\u{FF1B}', '\u{61B}']) || from.contains([':', ';']) { bad.push(format!("{language}: a colon or a semicolon: {to}")); }
                if from.matches("{}").count() != to.matches("{}").count() { bad.push(format!("{language}: other {{}}: {to}")); }
                // (A sentence stays one, in the language's own signs; Thai has none.)
                let ends = |t: &str, l: [char; 3]| t.ends_with(l) && !t.ends_with("...");
                let (stop, asks) = (['.', '\u{3002}', '.'], ['?', '\u{FF1F}', '\u{61F}']);
                if language != "th" && (ends(from, stop) && !ends(to, stop) || ends(from, asks) != ends(to, asks)) { bad.push(format!("{language}: ends otherwise: {to}")); }
                // (Letters of Chinese, Japanese and Korean are as wide as two; Thai's marks take no room.)
                let wide = |s: &str| s.chars().map(|c| match c as u32 { 0xE31 | 0xE34..=0xE3A | 0xE47..=0xE4E => 0, 0xE00..=0xE7F | 0x2010..=0x205F | 0xFE70..=0xFEFF => 1, 0x1100.. => 2, _ => 1 }).sum::<usize>();
                // (What says how far something is has a row to itself, or a box's first line.)
                let most = if from.ends_with(['.', '?']) || from.contains(". ") || from.contains("    ") { 126 } else if from.starts_with("The game starts when ") { 100 } else if from.contains("{} %") || from.starts_with("Preparing ") { 52 } else { 34 };
                if wide(to) > most { bad.push(format!("{language}: {} wide, {most} fit: {to}", wide(to))); }
            }
            bad.extend(known.iter().filter(|k| !seen.contains(**k)).map(|k| format!("{language}: missing: {k}")));
        }
        assert!(bad.is_empty(), "{} faults:\n{}", bad.len(), bad.iter().take(80).cloned().collect::<Vec<_>>().join("\n"));
    }
}
