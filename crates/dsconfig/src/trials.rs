//! Steps into other makers' libraries that may end the game: an upscaler's start, or the graphics device made with what one asks for. A note lies in the folder of the prepared shaders while such a step runs, so
//! the next start knows what the last one ended in. The game writes them (`render::upscale`, `render::generate`), and the launcher, which sees how the game ended, takes back those that aren't the library's
//! fault, says why one isn't there and lets the player try it again.

use std::path::PathBuf;
use std::time::Duration;

/// A step that takes longer hangs: whoever ends the program then has a reason to.
const HANGS: Duration = Duration::from_secs(20);
/// So does a shader (the largest take a driver a minute, and a slow processor a few).
const SHADER_HANGS: Duration = Duration::from_secs(600);
/// What the driver compiles just now, beside the prepared shaders (`gpu`'s `guard`): what a program that crashed left there is not asked for again, after a second time.
const COMPILED_NOW: &str = "pipelines.now";

pub struct Trials(PathBuf);

impl Trials {
    pub fn at(folder: PathBuf) -> Trials {
        Trials(folder)
    }

    fn note(&self, what: &str, who: &str) -> PathBuf {
        self.0.join(format!("upscaler-{what}-{who}.txt").to_lowercase())
    }

    /// `step` of `who` begins.
    pub fn begin(&self, who: &str, step: &str) {
        let _ = std::fs::write(self.note("trial", who), format!("{} {step}\n", std::process::id()));
    }
    /// It is over, one way or the other.
    pub fn over(&self, who: &str) {
        let _ = std::fs::remove_file(self.note("trial", who));
    }

    /// How often in a row a start ended inside `who`, as it is `now`, and in which step last; one more where a start left its note.
    pub fn ended(&self, who: &str, now: &str) -> (u32, String) {
        let (mark, p) = (self.note("trial", who), self.note("ended", who));
        let before = std::fs::read_to_string(&p).unwrap_or_default();
        let mut l = before.lines();
        let mut r = if l.next() == Some(now) { (l.next().and_then(|n| n.trim().parse().ok()).unwrap_or(0), l.next().unwrap_or("").trim().to_string()) } else { (0, String::new()) };
        if let Ok(step) = std::fs::read_to_string(&mark) {
            r = (r.0 + 1, step.trim().to_string());
            let _ = std::fs::write(&p, format!("{now}\n{}\n{}\n", r.0, r.1));
            let _ = std::fs::remove_file(&mark);
        }
        r
    }
    /// Whether anything speaks against `who` by now: a start that ended inside it, whichever version of it that was, or one that had to go without it.
    pub fn doubted(&self, who: &str) -> bool {
        ["trial", "ended", "lacks"].iter().any(|w| self.note(w, who).is_file())
    }

    /// It works: what was counted against it is forgotten.
    pub fn works(&self, who: &str) {
        let _ = std::fs::remove_file(self.note("ended", who));
        self.lacks(who, None);
    }

    /// Why it can't be had since the last start (None: nothing speaks against it), for whoever asks later.
    pub fn lacks(&self, who: &str, why: Option<&str>) {
        let p = self.note("lacks", who);
        let _ = match why {
            Some(w) => std::fs::write(p, format!("{w}\n")),
            None => std::fs::remove_file(p),
        };
    }
    /// Whether it couldn't be had at the last start.
    pub fn lacked(&self, who: &str) -> bool {
        self.note("lacks", who).is_file()
    }

    /// The player chose it again: the next start tries it as if nothing had been.
    pub fn again(&self, who: &str) {
        for what in ["trial", "ended", "lacks"] {
            let _ = std::fs::remove_file(self.note(what, who));
        }
    }

    /// The program was ended from outside: by the player, the launcher or the system's end. A step under way wasn't what ended it, unless it hung, and neither was a shader. (Until 0.3.0 the launcher's own stop
    /// of the preparation counted: twice in the same large shader, and that one was missing in the picture for good.)
    pub fn stopped(&self) {
        for e in std::fs::read_dir(&self.0).into_iter().flatten().flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let most = if name == COMPILED_NOW { SHADER_HANGS } else { HANGS };
            let hung = || e.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|t| t > most);
            if (name == COMPILED_NOW || name.starts_with("upscaler-trial-")) && !hung() {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(name: &str) -> Trials {
        let d = std::env::temp_dir().join(format!("trials-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Trials::at(d)
    }

    #[test]
    fn starts_that_ended_in_it_are_counted_until_it_works_or_is_chosen_again() {
        let t = at("counted");
        assert_eq!(t.ended("Dlss", "a").0, 0);
        for n in 1..3 {
            t.begin("Dlss", "its start");
            let (times, step) = t.ended("Dlss", "a");
            assert!(times == n && step.ends_with("its start"));
        }
        // (A look alone counts nothing, and other files or another version begin anew.)
        assert_eq!((t.ended("Dlss", "a").0, t.ended("Fsr", "a").0), (2, 0));
        t.lacks("Dlss", Some("2 starts in a row ended inside it"));
        assert!(t.lacked("Dlss") && !t.lacked("Fsr"));
        t.again("Dlss");
        assert!(t.ended("Dlss", "a").0 == 0 && !t.lacked("Dlss"));
        t.begin("Dlss", "its start");
        assert_eq!((t.ended("Dlss", "a").0, t.ended("Dlss", "b").0), (1, 0));
        t.works("Dlss");
        assert_eq!(t.ended("Dlss", "a").0, 0);
        std::fs::remove_dir_all(&t.0).unwrap();
    }

    #[test]
    fn a_program_ended_from_outside_is_no_crash_unless_it_hung() {
        let t = at("stopped");
        t.begin("Dlss", "its start");
        t.begin("generate-Fsr", "its start");
        std::fs::write(t.0.join(COMPILED_NOW), [1; 8]).unwrap();
        std::fs::write(t.0.join("pipelines.kept"), "x").unwrap();
        t.stopped();
        assert_eq!((t.ended("Dlss", "a").0, t.ended("generate-Fsr", "a").0), (0, 0));
        assert!(!t.0.join(COMPILED_NOW).exists() && t.0.join("pipelines.kept").exists());
        t.begin("Dlss", "its start");
        let old = std::time::SystemTime::now() - 2 * HANGS;
        std::fs::File::options().write(true).open(t.note("trial", "Dlss")).unwrap().set_modified(old).unwrap();
        t.stopped();
        assert_eq!(t.ended("Dlss", "a").0, 1);
        std::fs::remove_dir_all(&t.0).unwrap();
    }
}
