//! The launcher's own log (`<logs>/launcher.log`): what it did and decided, for a player's report. Kept under a megabyte (the older half goes). No names of folders or people.

use dsconfig::paths::Paths;
use std::io::Write;

/// Why something didn't come to be: what the player is told, and what the log says besides.
#[derive(Clone, Debug, PartialEq)]
pub struct Failed(pub &'static str, pub String);

pub fn log(paths: &Paths, line: &str) {
    let p = paths.logs().join("launcher.log");
    let _ = std::fs::create_dir_all(paths.logs());
    if std::fs::metadata(&p).is_ok_and(|m| m.len() > 1 << 20)
        && let Ok(b) = std::fs::read(&p)
    {
        let _ = std::fs::write(&p, &b[b.len() / 2..]);
    }
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
        let _ = writeln!(f, "{} {}", dsconfig::utc_stamp(), clean(line));
    }
}

/// The player's own folder isn't named (its name is often theirs).
fn clean(line: &str) -> String {
    let home = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")).unwrap_or_default();
    if home.len() < 4 {
        return line.to_string();
    }
    // (Whatever way its letters are written, as Windows takes them.)
    let (low, find) = (line.to_ascii_lowercase(), home.to_ascii_lowercase());
    let (mut out, mut from) = (String::new(), 0);
    while let Some(i) = low[from..].find(&find) {
        out += &line[from..from + i];
        out += "<home>";
        from += i + find.len();
    }
    out + &line[from..]
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_players_folder_is_left_out() {
        let home = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")).unwrap();
        assert_eq!(super::clean(&format!("moved {}/Games to {home}", home.to_ascii_uppercase())), "moved <home>/Games to <home>");
        assert_eq!(super::clean("nothing in it"), "nothing in it");
    }
}
