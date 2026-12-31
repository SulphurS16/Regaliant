//! How the game ended, written into that session's log by the launcher, which outlives it. A game that is ended from outside, by its own graphics driver, or that has used up a stack, writes no last word itself: a player's
//! log of 0.3.2 simply stopped. The number it gave back is always there, and Windows writes down which part of it failed (the event log, `Application Error`), and when it had to set the graphics driver back.
//!
//! Only the names of parts and places in them are taken over, never the folders they lie in.

use dsconfig::paths::Paths;
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Windows writes it down some seconds after the end.
const PATIENCE: Duration = Duration::from_secs(15);

/// The folder of the session that began at `from`, or a little before.
fn session(p: &Paths, from: SystemTime) -> Option<PathBuf> {
    let first = dsconfig::stamp_of(from.duration_since(UNIX_EPOCH).ok()?.as_secs().saturating_sub(5) as i64);
    let l = std::fs::read_dir(p.logs()).ok()?.flatten().map(|e| e.path());
    l.filter(|d| d.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.len() >= 15 && n.as_bytes()[8] == b'-' && n >= first.as_str()) && d.join("dsport.log").is_file()).max()
}

/// Notes the end of the game with number `pid`, begun at `from`, that gave back `code`. (Takes its time: on a thread of its own.)
pub fn note(p: &Paths, pid: u32, code: u32, from: SystemTime) {
    if code == dsconfig::exit::FINE {
        return;
    }
    let Some(d) = session(p, from) else { return };
    let until = Instant::now() + if dsconfig::exit::told(code) { Duration::ZERO } else { PATIENCE };
    let said = loop {
        let said = windows_said(pid);
        if !said.is_empty() || Instant::now() >= until {
            break said;
        }
        std::thread::sleep(Duration::from_millis(500));
    };
    let mut t = format!("[after its end][launcher] I: the game gave back {code:#x}\n");
    said.iter().for_each(|s| t += &format!("[after its end][launcher] I: Windows: {s}\n"));
    if said.is_empty() && !dsconfig::exit::told(code) {
        t += "[after its end][launcher] I: Windows has written nothing down about it\n";
    }
    if let Ok(mut f) = std::fs::OpenOptions::new().append(true).open(d.join("dsport.log")) {
        let _ = std::io::Write::write_all(&mut f, t.as_bytes());
    }
}

/// The values of an event, in their order. (Windows 10 gives them without their names.)
fn values(event: &str) -> Vec<String> {
    event.split("<Data").skip(1).filter_map(|x| { let x = &x[x.find('>')? + 1..]; Some(x[..x.find('<')?].to_string()) }).collect()
}
/// A failed program's event in words, if it is `pid`'s.
fn failed(event: &str, pid: u32) -> Option<String> {
    let v = values(event);
    let number = |t: &str| u64::from_str_radix(t.trim().trim_start_matches("0x"), 16).ok();
    if number(v.get(8)?)? != pid as u64 {
        return None;
    }
    // (A name alone: whatever stood before the last stroke isn't ours to tell.)
    let name = v[3].rsplit(['\\', '/']).next().unwrap_or_default();
    Some(format!("it failed in {name} {} at {:#x}, with {:#x}", v[4], number(&v[7])?, number(&v[6])?))
}

#[cfg(not(windows))]
fn windows_said(_: u32) -> Vec<String> {
    Vec::new()
}
/// What Windows has written down about it in the last minutes.
#[cfg(windows)]
fn windows_said(pid: u32) -> Vec<String> {
    let mut l: Vec<String> = events("Application", "*[System[Provider[@Name='Application Error'] and EventID=1000 and TimeCreated[timediff(@SystemTime) <= 180000]]]", 8).iter().filter_map(|e| failed(e, pid)).take(1).collect();
    let set_back = events("System", "*[System[Provider[@Name='Display'] and EventID=4101 and TimeCreated[timediff(@SystemTime) <= 180000]]]", 1);
    l.extend(set_back.iter().map(|e| format!("it set the graphics driver {} back", values(e).first().map_or("", |x| x.as_str()))));
    l
}
/// The newest events of a log that a question fits, as they are written (XML).
#[cfg(windows)]
fn events(log: &str, which: &str, most: usize) -> Vec<String> {
    use windows_sys::Win32::System::EventLog::{EvtClose, EvtNext, EvtQuery, EvtQueryChannelPath, EvtQueryReverseDirection, EvtRender, EvtRenderEventXml};
    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let (log, which, mut out) = (wide(log), wide(which), Vec::new());
    // SAFETY: the system's own calls with buffers of the sizes told; every handle is closed.
    unsafe {
        let q = EvtQuery(0, log.as_ptr(), which.as_ptr(), EvtQueryChannelPath | EvtQueryReverseDirection);
        if q == 0 {
            return out;
        }
        let (mut e, mut n) = (0, 0);
        while out.len() < most && EvtNext(q, 1, &mut e, 1000, 0, &mut n) != 0 {
            let (mut used, mut parts) = (0, 0);
            EvtRender(0, e, EvtRenderEventXml, 0, std::ptr::null_mut(), &mut used, &mut parts);
            let mut b = vec![0u16; used as usize / 2 + 1];
            if used > 0 && EvtRender(0, e, EvtRenderEventXml, 2 * b.len() as u32, b.as_mut_ptr() as *mut _, &mut used, &mut parts) != 0 {
                out.push(String::from_utf16_lossy(&b).trim_end_matches('\0').to_string());
            }
            EvtClose(e);
        }
        EvtClose(q);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_program_is_told_without_its_folders() {
        let named = r#"<Event><EventData><Data Name="AppName">regaliant.exe</Data><Data Name="AppVersion">0.3.3.0</Data><Data Name="AppTimeStamp">6b27</Data><Data Name="ModuleName">amdvlk64.dll</Data><Data Name="ModuleVersion">26.20.31.5</Data><Data Name="ModuleTimeStamp">69</Data><Data Name="ExceptionCode">c0000409</Data><Data Name="FaultingOffset">00000000007e4613</Data><Data Name="ProcessId">0x426c</Data><Data Name="ProcessCreationTime">0x1</Data><Data Name="AppPath">D:\Games\regaliant.exe</Data><Data Name="ModulePath">C:\WINDOWS\amdvlk64.dll</Data></EventData></Event>"#;
        // (As Windows 10 has it: the number of the program without its sign.)
        let bare = named.replace("<Data Name=\"AppName\">", "<Data>").replace("Name=\"ProcessId\">0x", ">");
        for e in [named, &bare] {
            assert_eq!(failed(e, 0x426c).as_deref(), Some("it failed in amdvlk64.dll 26.20.31.5 at 0x7e4613, with 0xc0000409"));
            assert_eq!(failed(e, 0x426d), None);
        }
        assert_eq!(failed("<Event/>", 1), None);
    }

    /// What Windows really writes down, by a program that ends as a driver or a used-up stack ends the game: this one, once more. (Some seconds, and it takes a Windows that keeps such a list: `cargo test ... -- --ignored`.)
    #[test]
    #[ignore]
    #[cfg(windows)]
    fn windows_tells_of_a_program_that_failed() {
        if std::env::var_os("LAUNCHER_ENDS_ITSELF").is_some() {
            // (Nothing is written down of one that has switched off Windows' boxes, as only the game's runs without a window do.)
            std::process::abort();
        }
        let mut c = std::process::Command::new(std::env::current_exe().unwrap()).args(["--ignored", "windows_tells"]).env("LAUNCHER_ENDS_ITSELF", "1").spawn().unwrap();
        let (pid, code) = (c.id(), c.wait().unwrap().code().unwrap() as u32);
        let until = Instant::now() + PATIENCE;
        let said = loop {
            let s = windows_said(pid);
            if !s.is_empty() || Instant::now() >= until {
                break s;
            }
            std::thread::sleep(Duration::from_millis(500));
        };
        println!("{code:#x}: {said:?}");
        assert_eq!(code, 0xc000_0409);
        assert!(said.iter().any(|s| s.contains("with 0xc0000409")), "{said:?}");
    }

    #[test]
    fn the_end_goes_into_the_sessions_own_log() {
        let d = std::env::temp_dir().join(format!("launcher-ended-{}", std::process::id()));
        let p = Paths { layout: dsconfig::paths::Layout::Portable, exe_dir: d.clone(), user: d.clone(), cache: d.clone(), root: None };
        let now = SystemTime::now();
        let stamp = |s: i64| dsconfig::stamp_of(now.duration_since(UNIX_EPOCH).unwrap().as_secs() as i64 + s);
        let (old, this) = (p.logs().join(stamp(-600)), p.logs().join(stamp(1)));
        for f in [&old, &this] {
            std::fs::create_dir_all(f).unwrap();
            std::fs::write(f.join("dsport.log"), "the last line\n").unwrap();
        }
        note(&p, 0, dsconfig::exit::CARD, now);
        note(&p, 0, dsconfig::exit::FINE, now);
        assert_eq!(std::fs::read_to_string(old.join("dsport.log")).unwrap(), "the last line\n");
        assert_eq!(std::fs::read_to_string(this.join("dsport.log")).unwrap().lines().take(2).collect::<Vec<_>>(), ["the last line", "[after its end][launcher] I: the game gave back 0x5"]);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
