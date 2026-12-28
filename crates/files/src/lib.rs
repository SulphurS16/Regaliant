//! Files of the port's own that are there and can't be read right now: the system has no memory left, a virus scanner or another
//! program holds them. Such a file is not a missing one. Whoever took it for one began it anew, and what it held was gone: the
//! programs made ahead (minutes of work), a player's settings, keys, achievements. (Found in another port of the owner's on
//! 2026-12-24, on a PC whose memory was full, and in every such place here.)
//!
//! So: tried again for a moment (`again`), and then said to be unreadable, which is for the caller never a reason to write over it.

use std::io;
use std::path::Path;
use std::time::Duration;

/// How often something is tried, and how long is waited in between: a third of a second in all.
const TRIES: u32 = 10;
const WAIT: Duration = Duration::from_millis(35);

/// Whether an error says what the file is, and not what the system is up to just now: trying again changes nothing.
fn settled(e: &io::Error) -> bool {
    use io::ErrorKind::*;
    matches!(e.kind(), NotFound | UnexpectedEof | InvalidData | InvalidInput | AlreadyExists | Unsupported)
}

/// `f`, and again a few times while the system refuses.
pub fn again<T>(mut f: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    for _ in 1..TRIES {
        match f() {
            Err(e) if !settled(&e) => std::thread::sleep(WAIT),
            r => return r,
        }
    }
    f()
}

/// All of a file; None: there is none. `Err`: it is there and can't be read now, so nothing may be written over it.
pub fn read(path: &Path) -> io::Result<Option<Vec<u8>>> {
    match again(|| std::fs::read(path)) {
        Ok(b) => Ok(Some(b)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// The same as text. What isn't text in it becomes a sign for that, and the rest stays readable.
pub fn read_text(path: &Path) -> io::Result<Option<String>> {
    Ok(read(path)?.map(|b| match String::from_utf8(b) {
        Ok(s) => s,
        Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
    }))
}

/// `new` in the place of a file, whole or not at all: written beside it and put there when it is complete. A game that ends
/// half way leaves what was there before.
pub fn replace(path: &Path, new: &[u8]) -> io::Result<()> {
    put(path, new, false)
}

/// The same for what must be there even if the PC goes down the moment after: it is on the disk before it takes the old one's place.
pub fn replace_for_good(path: &Path, new: &[u8]) -> io::Result<()> {
    put(path, new, true)
}

fn put(path: &Path, new: &[u8], for_good: bool) -> io::Result<()> {
    use std::io::Write;
    let mut beside = path.as_os_str().to_owned();
    beside.push(".new");
    let beside = std::path::PathBuf::from(beside);
    let write = || {
        let mut f = std::fs::File::create(&beside)?;
        f.write_all(new)?;
        if for_good { f.sync_all() } else { Ok(()) }
    };
    let r = again(write).and_then(|_| again(|| std::fs::rename(&beside, path)));
    if r.is_err() {
        let _ = std::fs::remove_file(&beside);
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("files-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn a_missing_file_and_one_that_cant_be_read() {
        let d = folder("read");
        let p = d.join("a.txt");
        assert_eq!(read(&p).unwrap(), None);
        // (A folder in its place: there, and not to be read as a file on any system.)
        std::fs::create_dir(&p).unwrap();
        assert!(read(&p).is_err());
        std::fs::remove_dir(&p).unwrap();
        std::fs::write(&p, b"one\xfftwo").unwrap();
        assert_eq!(read_text(&p).unwrap().unwrap(), "one\u{fffd}two");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn what_is_refused_for_a_moment_comes() {
        let mut n = 0;
        let r = again(|| {
            n += 1;
            if n < 4 { Err(io::Error::from_raw_os_error(1450)) } else { Ok(n) }
        });
        assert_eq!(r.unwrap(), 4);
        // What is settled isn't waited for.
        let mut n = 0;
        assert!(again(|| -> io::Result<()> { n += 1; Err(io::ErrorKind::NotFound.into()) }).is_err());
        assert_eq!(n, 1);
    }

    #[test]
    fn a_file_is_replaced_whole() {
        let d = folder("replace");
        let p = d.join("settings.txt");
        replace(&p, b"first").unwrap();
        replace(&p, b"second").unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), b"second");
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 1);
        let _ = std::fs::remove_dir_all(&d);
    }
}
