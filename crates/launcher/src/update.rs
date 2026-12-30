//! Updates (docs/UPDATES.md): at every start the launcher asks GitHub for the newest release, and a newer one shows the Update button beside Play. Nothing downloads or changes until the player
//! presses it. Update downloads the release's signature, then its zip, checks the signature against the key built in here (`update-public-key.pem`, Ed25519; its private half stays with the owner),
//! unpacks the zip's files beside the install and checks that they are the offered version (the README's first line, inside the signed zip: a genuine zip of another version offered under this
//! release's name is refused). It then moves the installed package files into a backup folder and the new ones in, journalled so that an interrupted swap is undone at the next start, and starts
//! the new launcher, which says when it is up; if it does not come up, the earlier version is put back. Saves, settings, logs, prepared shaders, add-ons and the player's own DLSS files are not
//! package files and are never touched. The backup goes after the new version's first game session that ends normally; until then Undo Update puts the earlier version back.
//!
//! All of it has to go on working with every launcher players have (0.1.9 and later): the feed, the files' names, the key and the signature's form, the way a launcher starts the new one
//! (`--after-update <pid>`, the event it waits for) and the notes left for it.
//!
//! The check is one HTTPS request (GitHub sees the address it comes from, as with any download); the Game page's switch turns it off (`check_updates = 0` in launch.txt). A checkout's build
//! checks nothing. `DS_UPDATE_URL` (tests) names another release document on this PC's own address (plain HTTP allowed there only).
//! With it goes a second one, whether the owner's launcher for all of their ports has a release, until it has one (`reshelve = 1` in launch.txt); `DS_RESHELVE_URL` is a test's.

use crate::log::{Failed, log};
use crate::{VERSION, http, sys, zip};
use dsconfig::paths::{GAME_EXE, LAUNCHER_EXE, Layout, PORTABLE_MARKER, Paths};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The newest release's document on GitHub.
const LATEST: &str = "https://api.github.com/repos/SulphurS16/Regaliant/releases/latest";
/// The same of the owner's launcher for all of their ports: GitHub says 404 as long as it has none.
const RESHELVE: &str = "https://api.github.com/repos/SulphurS16/Reshelve-Launcher/releases/latest";
/// The releases' page, where a version can be downloaded by hand.
pub const PAGE: &str = "https://github.com/SulphurS16/Regaliant/releases/latest";
/// The public half of the key the release zips are signed with (`build.rs`: a test's own in a launcher built for a test).
const PUBLIC_KEY_PEM: &str = include_str!(concat!(env!("OUT_DIR"), "/update-key.pem"));
/// The largest zip taken (a package is ~100 MB).
const MAX_ZIP: u64 = 1 << 30;
/// The update's folders in the install; each holds `MARKER`, and only such folders are removed.
const STAGE_PREFIX: &str = ".regaliant-update-";
const BACKUP_PREFIX: &str = ".regaliant-backup-";
const ROLLED_PREFIX: &str = ".regaliant-rolled-back-";
const MARKER: &str = ".regaliant-folder";
/// The swap's journal in the install: written before its first move, gone after its last.
const JOURNAL: &str = ".regaliant-update-journal.txt";
/// How long the old launcher waits for the new one to come up before putting itself back.
const START_WAIT: Duration = Duration::from_secs(60);

/// A newer release on offer.
#[derive(Clone, Debug, PartialEq)]
pub struct Offer {
    pub version: String,
    zip_url: String,
    zip_size: u64,
    sig_url: String,
    /// The release notes' "## Changes" section, shown once after the update.
    changes: String,
}

/// What a player is told where the download is not what it should be, and where the disk doesn't take it.
const NOT_RIGHT: &str = "The download is damaged. Nothing was changed.";
const NO_ROOM: &str = "The update can't be installed. {}";
const STOPPED: &str = "The download stopped. {}";
/// The folder the port is in can't be changed (Program Files, or a folder Windows guards).
pub const REFUSED: &str = "The port's folder can't be changed. Get the new version from its page.";

/// A release version as numbers (`0.1.9`, `v0.1.9`); None for anything else (a pre-release's).
pub fn parse_version(s: &str) -> Option<(u32, u32, u32)> {
    let s = s.trim();
    let s = s.strip_prefix('v').unwrap_or(s);
    let mut it = s.split('.');
    let v = (it.next()?.parse().ok()?, it.next()?.parse().ok()?, it.next()?.parse().ok()?);
    it.next().is_none().then_some(v)
}

fn backup_dir(install: &Path, version: &str) -> PathBuf {
    install.join(format!("{BACKUP_PREFIX}{version}"))
}

fn staging_dir(install: &Path, version: &str) -> PathBuf {
    install.join(format!("{STAGE_PREFIX}{version}"))
}

fn rolled_dir(install: &Path, version: &str) -> PathBuf {
    install.join(format!("{ROLLED_PREFIX}{version}"))
}

fn download_dir(paths: &Paths) -> PathBuf {
    paths.cache.join("update")
}

/// A folder of the update's own (made here, `MARKER` inside it).
fn ours(p: &Path) -> bool {
    let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    [STAGE_PREFIX, BACKUP_PREFIX, ROLLED_PREFIX].iter().any(|pre| name.starts_with(pre)) && p.join(MARKER).is_file()
}

/// Makes `dir` (empty) as a folder of the update's own.
fn make_ours(dir: &Path) -> Result<(), String> {
    if dir.exists() {
        if !ours(dir) {
            return Err(format!("{} is in the way", dir.display()));
        }
        std::fs::remove_dir_all(dir).map_err(|e| format!("{}, {e}", dir.display()))?;
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("{}, {e}", dir.display()))?;
    std::fs::write(dir.join(MARKER), "Made by the Regaliant launcher's update. It removes this folder itself.\r\n").map_err(|e| format!("{}, {e}", dir.display()))
}

/// The update's folders in `install` (Uninstall removes them) and its journal, when there.
pub fn own_files(install: &Path) -> Vec<PathBuf> {
    // (With the folder probes an antivirus kept from being removed, `writable`.)
    let probe = |p: &Path| p.is_dir() && p.file_name().is_some_and(|n| n.to_string_lossy().starts_with(PROBE));
    let mut v: Vec<PathBuf> = std::fs::read_dir(install).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| ours(p) || probe(p)).collect();
    let j = install.join(JOURNAL);
    if j.is_file() {
        v.push(j);
    }
    v
}

/// The package files this version knows (`scripts\package.ps1`'s allowlist: the launcher, the game
/// and what Uninstall removes by name; the portable marker is the player's).
fn package_names() -> Vec<String> {
    let mut v = vec![LAUNCHER_EXE.to_string()];
    v.extend(crate::uninstall::PACKAGE_FILES.iter().filter(|n| **n != PORTABLE_MARKER).map(|n| n.to_string()));
    v
}

/// A file name as an install's relative path (backslashes), or None when it is not one a package
/// may hold: absolute, with a drive or a stream (`:`), `..`, deeper than three folders, a part
/// Windows would change or read as something else (a trailing dot or space, `~` of a short name,
/// a device name), a place of the player's (the portable layout's marker and data, their own DLSS
/// file) or of the update's own.
fn valid_name(n: &str) -> Option<String> {
    let n = n.replace('/', "\\");
    let parts: Vec<&str> = n.split('\\').collect();
    if n.is_empty() || n.len() > 200 || parts.len() > 4 {
        return None;
    }
    for p in &parts {
        if p.is_empty() || p.ends_with('.') || p.ends_with(' ') || p.starts_with(' ') {
            return None;
        }
        if p.chars().any(|c| matches!(c, ':' | '~' | '<' | '>' | '"' | '|' | '?' | '*') || (c as u32) < 32) {
            return None;
        }
        let stem = p.split('.').next().unwrap_or("").to_ascii_uppercase();
        let numbered = (stem.starts_with("COM") || stem.starts_with("LPT")) && stem.len() == 4 && stem.as_bytes()[3].is_ascii_digit();
        if numbered || matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$") {
            return None;
        }
    }
    let lower = n.to_ascii_lowercase();
    // (NVIDIA's files are the player's own: an update never writes them.)
    if lower == PORTABLE_MARKER || lower.starts_with("user\\") || lower == "upscalers\\nvngx_dlss.dll" || lower == "upscalers\\nvngx_dlssg.dll" || lower == "upscalers\\nvlowlatencyvk.dll" || lower.starts_with(".regaliant-") {
        return None;
    }
    Some(n)
}

/// The earlier version whose backup this install keeps (what Undo Update puts back): the newest whole one of this version or older (the update's other folders are removed: older or incomplete
/// backups, backups of later versions left by an undone update, those updates' and unfinished ones' folders). Nothing is removed while a journal waits to be undone.
pub fn earlier(paths: &Paths) -> Option<String> {
    let cur = parse_version(VERSION)?;
    let install = &paths.exe_dir;
    if install.join(JOURNAL).exists() {
        return None;
    }
    let whole = |p: &Path| p.join(GAME_EXE).is_file() && p.join(LAUNCHER_EXE).is_file();
    let mut older: Vec<((u32, u32, u32), String, PathBuf)> = Vec::new();
    for p in own_files(install) {
        let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let keep = name.strip_prefix(BACKUP_PREFIX).and_then(|v| parse_version(v).map(|n| (n, v.to_string()))).filter(|(n, _)| *n <= cur && whole(&p));
        match keep {
            Some((n, v)) => older.push((n, v, p)),
            None => {
                let _ = std::fs::remove_dir_all(&p);
            }
        }
    }
    older.sort();
    let best = older.pop();
    for (_, _, p) in older {
        let _ = std::fs::remove_dir_all(p);
    }
    best.map(|(_, v, _)| v)
}

/// The release document to ask for at a start. None: nothing is looked for (a checkout).
pub fn address(paths: &Paths) -> Option<String> {
    match std::env::var("DS_UPDATE_URL").ok().filter(|u| !u.is_empty()) {
        Some(u) if http::local(&u) => Some(u),
        Some(_) => {
            log(paths, "update: DS_UPDATE_URL is not on this PC, no check");
            None
        }
        None => (paths.layout != Layout::Dev).then(|| LATEST.to_string()),
    }
}

/// The one that says whether the owner's launcher for all of their ports is out. None: nobody is asked (a checkout, and a test without one of its own).
pub fn reshelve_address(paths: &Paths) -> Option<String> {
    let own = |k: &str| std::env::var(k).ok().filter(|u| !u.is_empty());
    match own("DS_RESHELVE_URL") {
        Some(u) => http::local(&u).then_some(u),
        None => (own("DS_UPDATE_URL").is_none() && paths.layout != Layout::Dev).then(|| RESHELVE.to_string()),
    }
}
/// Whether it is. (No answer is no.)
pub fn reshelve(url: &str) -> bool {
    document(url).is_ok_and(|v| out(&v))
}
/// (Whatever else answers in GitHub's place, such as a hotel's sign-in page, names no release.)
fn out(v: &serde_json::Value) -> bool {
    v["tag_name"].as_str().is_some_and(|t| !t.is_empty())
}

/// Asks for it. (Without an answer nothing is said: a PC may be without the internet.)
pub fn check(url: &str) -> Result<Option<Offer>, String> {
    offer_from(&document(url)?, VERSION)
}
fn document(url: &str) -> Result<serde_json::Value, String> {
    let mut body = Vec::new();
    let status = http::get(url, 0, "application/vnd.github+json", &mut |_, b| {
        if body.len() + b.len() > 4 << 20 {
            return Err("the release document is too large".into());
        }
        body.extend_from_slice(b);
        Ok(())
    })?;
    if status != 200 {
        return Err(format!("GitHub answered {status}"));
    }
    serde_json::from_slice(&body).map_err(|e| format!("the release document, {e}"))
}

/// The release GitHub's document `v` describes, when it is newer than `current` and carries its
/// zip and the zip's signature (a release without one is not offered).
fn offer_from(v: &serde_json::Value, current: &str) -> Result<Option<Offer>, String> {
    if v["draft"].as_bool() == Some(true) || v["prerelease"].as_bool() == Some(true) {
        return Ok(None);
    }
    let tag = v["tag_name"].as_str().ok_or("the release has no tag")?;
    let (Some(new), Some(cur)) = (parse_version(tag), parse_version(current)) else { return Ok(None) };
    if new <= cur {
        return Ok(None);
    }
    let version = format!("{}.{}.{}", new.0, new.1, new.2);
    let assets = v["assets"].as_array().ok_or("the release has no files")?;
    let find = |name: &str| assets.iter().find(|a| a["name"].as_str() == Some(name));
    let zip_name = format!("Regaliant-{version}.zip");
    let (Some(zip), Some(sig)) = (find(&zip_name), find(&format!("{zip_name}.sig"))) else {
        return Err(format!("{version} is out without a signed {zip_name}"));
    };
    let url = |a: &serde_json::Value| a["browser_download_url"].as_str().map(str::to_string).ok_or_else(|| "a file without its address".to_string());
    let zip_size = zip["size"].as_u64().filter(|&s| s > 0 && s <= MAX_ZIP).ok_or("the zip's size")?;
    Ok(Some(Offer { version, zip_url: url(zip)?, zip_size, sig_url: url(sig)?, changes: changes_of(v["body"].as_str().unwrap_or("")) }))
}

/// The "## Changes" section of release notes, up to the next heading of its level or above.
fn changes_of(body: &str) -> String {
    let mut out = Vec::new();
    let mut inside = false;
    for line in body.lines() {
        let t = line.trim_end();
        if t.starts_with("## ") || t.starts_with("# ") {
            if inside {
                break;
            }
            inside = t.trim_start_matches('#').trim().eq_ignore_ascii_case("changes");
            continue;
        }
        if inside {
            out.push(t);
        }
    }
    out.join("\n").trim().to_string()
}

/// Whether Windows lets the launcher change `dir`: a folder made there and removed again. Not
/// under Program Files' permissions or Controlled folder access (`update`, and the DLSS download
/// into the upscalers folder, `dlss::start`).
pub fn writable(dir: &Path) -> std::io::Result<()> {
    // (A probe folder an earlier launcher could not remove, an antivirus holding it, is removed
    // first and its name not taken again: one left in the way read as a refusal, the review of
    // 2026-12-12. Uninstall removes any left, `own_files`.)
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        if e.file_name().to_string_lossy().starts_with(PROBE) {
            let _ = std::fs::remove_dir(e.path());
        }
    }
    let mut taken = None;
    for k in 0..4 {
        let probe = dir.join(format!("{PROBE}{}-{k}", std::process::id()));
        match std::fs::create_dir(&probe) {
            Ok(()) => {
                let _ = std::fs::remove_dir(&probe);
                return Ok(());
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => taken = Some(e),
            Err(e) => return Err(e),
        }
    }
    Err(taken.unwrap_or_else(|| std::io::Error::other("no probe name free")))
}

/// The names of `writable`'s probe folders.
const PROBE: &str = ".regaliant-write-check-";

/// Downloads a release and unpacks it beside the install: the signature, then the zip (resumed where an earlier try stopped), the signature checked, the files unpacked and checked to be the
/// offered version. What they are called. (One unpacked before, but not installed then, is unpacked anew from a new download: rare, and always whole.)
pub fn fetch(paths: &Paths, o: &Offer, far: &dyn Fn(f32)) -> Result<Vec<String>, Failed> {
    let (dir, staging) = (download_dir(paths), staging_dir(&paths.exe_dir, &o.version));
    // (The folder first, before the download: a player's 0.1.9 downloaded the whole zip, then
    // Windows refused its update folder in the install ("os error 5"), and every try downloaded
    // it again, 2026-12-02. Program Files' permissions or Controlled folder access refuse it.)
    writable(&paths.exe_dir).map_err(|e| Failed(REFUSED, format!("{}, {e}", paths.exe_dir.display())))?;
    std::fs::create_dir_all(&dir).map_err(|e| Failed(NO_ROOM, format!("the download folder, {e}")))?;
    let zip = dir.join(format!("Regaliant-{}.zip", o.version));
    let part = zip.with_extension("zip.part");
    // (Earlier versions' leftovers go.)
    for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
        if e.path() != part && e.file_type().is_ok_and(|t| t.is_file()) {
            let _ = std::fs::remove_file(e.path());
        }
    }
    let mut sig = Vec::new();
    let status = http::get(&o.sig_url, 0, "application/octet-stream", &mut |_, b| {
        if sig.len() + b.len() > 4096 {
            return Err("the signature is too large".into());
        }
        sig.extend_from_slice(b);
        Ok(())
    })
    .map_err(|e| Failed(STOPPED, e))?;
    if status != 200 || sig.len() != 64 {
        return Err(Failed(STOPPED, format!("the signature's download answered {status} with {} bytes", sig.len())));
    }
    download(&o.zip_url, &part, o.zip_size, far)?;
    // (Read whole, then the file goes: a checked, refused or broken download is never kept.)
    let bytes = std::fs::read(&part).map_err(|e| Failed(NO_ROOM, format!("the download, {e}")))?;
    let _ = std::fs::remove_file(&part);
    verify(&bytes, &sig).map_err(|e| Failed(NOT_RIGHT, e))?;
    unpack(&bytes, &staging)
        .and_then(|names| match readme_version(&staging) {
            Some(v) if Some(v) == parse_version(&o.version) && v > parse_version(VERSION).unwrap_or((0, 0, 0)) => Ok(names),
            Some(v) => Err(Failed(NOT_RIGHT, format!("the download holds Regaliant {}.{}.{}, not {}", v.0, v.1, v.2, o.version))),
            None => Err(Failed(NOT_RIGHT, "the download does not name its version".into())),
        })
        .inspect_err(|_| {
            let _ = std::fs::remove_dir_all(&staging);
        })
}

/// The version a package's README names on its first line ("Regaliant X.Y.Z - ...").
fn readme_version(dir: &Path) -> Option<(u32, u32, u32)> {
    let t = std::fs::read_to_string(dir.join("README.txt")).ok()?;
    let first = t.trim_start_matches('\u{feff}').lines().next()?;
    parse_version(first.strip_prefix("Regaliant ")?.split_whitespace().next()?)
}

/// Downloads `url` (`size` bytes) into `part`, going on from what an earlier try left there when
/// the server sends that range (and starting again when it sends the whole).
pub(crate) fn download(url: &str, part: &Path, size: u64, far: &dyn Fn(f32)) -> Result<(), Failed> {
    download_as(url, "application/octet-stream", part, size, far)
}
/// Whether a download failed on its way here, so that another try may go on.
pub(crate) fn stopped(f: &Failed) -> bool {
    f.0 == STOPPED
}
/// `accept`: what the server is asked to send it as.
pub(crate) fn download_as(url: &str, accept: &str, part: &Path, size: u64, far: &dyn Fn(f32)) -> Result<(), Failed> {
    let io = |e: std::io::Error| format!("the download, {e}");
    // (Written nowhere: the disk's fault, not the line's.)
    let full = std::cell::Cell::new(false);
    let wrote = |e: std::io::Error| {
        full.set(true);
        io(e)
    };
    let failed = |e: String| Failed(if full.get() { NO_ROOM } else { STOPPED }, e);
    for _ in 0..2 {
        let mut f = std::fs::OpenOptions::new().create(true).write(true).truncate(false).open(part).map_err(wrote).map_err(failed)?;
        let mut have = f.seek(SeekFrom::End(0)).map_err(wrote).map_err(failed)?;
        if have >= size {
            f.set_len(0).map_err(wrote).map_err(failed)?;
            have = f.seek(SeekFrom::Start(0)).map_err(wrote).map_err(failed)?;
        }
        let from = have;
        let mut first = true;
        let mut shown = -1.0f32;
        let status = http::get(url, from, accept, &mut |a, b| {
            if first {
                first = false;
                if a.status == 200 && have > 0 {
                    f.set_len(0).map_err(wrote)?;
                    have = f.seek(SeekFrom::Start(0)).map_err(wrote)?;
                }
                if a.status == 206 && a.range_start != Some(from) {
                    return Err(format!("the server sent another part of the file ({:?} for {from})", a.range_start));
                }
            }
            if a.status != 200 && a.status != 206 {
                return Ok(());
            }
            have += b.len() as u64;
            if have > size {
                return Err("the download is larger than announced".into());
            }
            f.write_all(b).map_err(wrote)?;
            let now = have as f32 / size as f32;
            if now - shown >= 0.01 {
                shown = now;
                far(now);
            }
            Ok(())
        })
        .map_err(failed)?;
        f.sync_all().map_err(wrote).map_err(failed)?;
        drop(f);
        match status {
            200 | 206 if have == size => return Ok(()),
            200 | 206 => return Err(failed(format!("the download stopped at {} of {} MB", have >> 20, size >> 20))),
            // (What is there no longer fits the file on the server: once more from the start.)
            416 => {
                let _ = std::fs::remove_file(part);
            }
            s => return Err(failed(format!("the download answered {s}"))),
        }
    }
    Err(failed("the download could not be resumed".into()))
}

/// The public key's 32 bytes (the PEM's SubjectPublicKeyInfo: a fixed 12-byte prefix, then the
/// key).
fn public_key() -> Result<[u8; 32], String> {
    let b64: String = PUBLIC_KEY_PEM.lines().filter(|l| !l.starts_with("-----")).collect();
    let der = base64(&b64).ok_or("the built-in key")?;
    const PREFIX: [u8; 12] = [0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00];
    if der.len() != 44 || der[..12] != PREFIX {
        return Err("the built-in key".into());
    }
    Ok(der[12..].try_into().unwrap())
}

fn base64(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let (mut acc, mut bits) = (0u32, 0);
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b'\r' | b'\n' | b' ' => continue,
            _ => return None,
        } as u32;
        acc = acc << 6 | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Some(out)
}

/// Whether `sig` is the release key's Ed25519 signature of `data`.
fn verify(data: &[u8], sig: &[u8]) -> Result<(), String> {
    verify_with(&public_key()?, data, sig)
}

fn verify_with(key: &[u8; 32], data: &[u8], sig: &[u8]) -> Result<(), String> {
    let pk = ed25519_compact::PublicKey::from_slice(key).map_err(|_| "the built-in key".to_string())?;
    let sig = ed25519_compact::Signature::from_slice(sig).map_err(|_| "the signature is not one".to_string())?;
    pk.verify(data, &sig).map_err(|_| "the download is not a genuine Regaliant release, its signature does not match".to_string())
}

/// The zip's files into `staging` (made anew as a folder of the update's own), each written to
/// the disk before it counts: their names, checked by `valid_name`; the launcher and the game
/// must be among them.
fn unpack(z: &[u8], staging: &Path) -> Result<Vec<String>, Failed> {
    let bad = |e: String| Failed(NOT_RIGHT, e);
    let full = |e: String| Failed(NO_ROOM, e);
    let entries = zip::entries(z).map_err(bad)?;
    make_ours(staging).map_err(full)?;
    let mut names: Vec<String> = Vec::new();
    for e in entries.iter().filter(|e| !e.name.ends_with('/')) {
        let name = valid_name(&e.name).ok_or_else(|| bad(format!("the download holds a file it may not ({})", e.name)))?;
        if names.iter().any(|n| n.eq_ignore_ascii_case(&name)) {
            return Err(bad(format!("the download holds {} twice", e.name)));
        }
        let data = zip::read(z, e).map_err(bad)?;
        let out = staging.join(&name);
        if let Some(p) = out.parent() {
            std::fs::create_dir_all(p).map_err(|e| full(format!("the update's folder, {e}")))?;
        }
        let mut f = std::fs::File::create(&out).map_err(|e| full(format!("{name}, {e}")))?;
        f.write_all(&data).and_then(|_| f.sync_all()).map_err(|e| full(format!("{name}, {e}")))?;
        names.push(name);
    }
    for need in [GAME_EXE, LAUNCHER_EXE] {
        if !names.iter().any(|n| n.eq_ignore_ascii_case(need)) {
            return Err(bad(format!("the download lacks {need}")));
        }
    }
    Ok(names)
}

/// A rename, tried again for a few seconds while another program holds the file (a virus
/// scanner reading a new program file).
fn rename_retry(from: &Path, to: &Path) -> std::io::Result<()> {
    let mut tries = 0;
    loop {
        match std::fs::rename(from, to) {
            Ok(()) => return Ok(()),
            // (ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION, ERROR_LOCK_VIOLATION.)
            Err(e) if matches!(e.raw_os_error(), Some(5 | 32 | 33)) && tries < 20 => {
                tries += 1;
                std::thread::sleep(std::time::Duration::from_millis(250));
            }
            Err(e) => return Err(e),
        }
    }
}

fn mv(from: &Path, to: &Path) -> Result<(), String> {
    if let Some(p) = to.parent() {
        std::fs::create_dir_all(p).map_err(|e| format!("{}, {e}", p.display()))?;
    }
    rename_retry(from, to).map_err(|e| format!("{}, {e}", from.display()))
}

fn write_synced(p: &Path, text: &str) -> Result<(), String> {
    let mut f = std::fs::File::create(p).map_err(|e| format!("{}, {e}", p.display()))?;
    f.write_all(text.as_bytes()).and_then(|_| f.sync_all()).map_err(|e| format!("{}, {e}", p.display()))
}

/// Moves each installed file named in `out_names` into `backup` (made anew), then each of
/// `in_names` from `incoming` into the install: the launcher last out and first in, so the install
/// is without one for two renames only. A journal in the install names the moves before the first
/// (`recover` undoes them at the next start after a crash) and goes after the last. On a failure
/// everything moved goes back; what could not go back is in the error, the journal kept for the
/// next start.
fn swap(install: &Path, incoming: &Path, in_names: &[String], out_names: &[String], backup: &Path) -> Result<(), String> {
    let is_l = |n: &&String| n.eq_ignore_ascii_case(LAUNCHER_EXE);
    let outs: Vec<&String> = out_names.iter().filter(|n| !is_l(n)).chain(out_names.iter().filter(is_l)).collect();
    let ins: Vec<&String> = in_names.iter().filter(is_l).chain(in_names.iter().filter(|n| !is_l(n))).collect();
    make_ours(backup)?;
    let file = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut j = format!("regaliant update journal\nincoming = {}\nbackup = {}\n", file(incoming), file(backup));
    for n in &ins {
        j += &format!("in = {n}\n");
    }
    for n in &outs {
        j += &format!("out = {n}\n");
    }
    let journal = install.join(JOURNAL);
    write_synced(&journal, &j)?;
    let mut moved_out: Vec<&String> = Vec::new();
    let mut moved_in: Vec<&String> = Vec::new();
    let mut r = Ok(());
    for n in &outs {
        if install.join(n).is_file() {
            if let Err(e) = mv(&install.join(n), &backup.join(n)) {
                r = Err(e);
                break;
            }
            moved_out.push(n);
        }
    }
    if r.is_ok() {
        for n in &ins {
            if let Err(e) = mv(&incoming.join(n), &install.join(n)) {
                r = Err(e);
                break;
            }
            moved_in.push(n);
        }
    }
    let Err(e) = r else {
        let _ = std::fs::remove_file(&journal);
        return Ok(());
    };
    let mut left = Vec::new();
    for n in moved_in.iter().rev() {
        if let Err(e) = mv(&install.join(n), &incoming.join(n)) {
            left.push(e);
        }
    }
    for n in moved_out.iter().rev() {
        if let Err(e) = mv(&backup.join(n), &install.join(n)) {
            left.push(e);
        }
    }
    if !left.is_empty() {
        return Err(format!("{e}, and some files could not be put back ({}), which the launcher tries again at its next start", left.join(", ")));
    }
    let _ = std::fs::remove_file(&journal);
    let _ = std::fs::remove_dir_all(backup);
    Err(e)
}

/// The files an interrupted swap moved in go back to where they came from, the ones it moved out
/// come back; the journal goes once all are back (at a start, before anything else). What the player is told when there was one.
pub fn recover(paths: &Paths) -> Option<&'static str> {
    let install = &paths.exe_dir;
    let journal = install.join(JOURNAL);
    let t = std::fs::read_to_string(&journal).ok()?;
    let mut kv = t.lines().filter_map(|l| l.split_once(" = ")).map(|(k, v)| (k.trim(), v.trim()));
    let mut incoming = None;
    let mut backup = None;
    let (mut ins, mut outs) = (Vec::new(), Vec::new());
    for (k, v) in kv.by_ref() {
        match k {
            "incoming" => incoming = Some(v.to_string()),
            "backup" => backup = Some(v.to_string()),
            "in" => ins.extend(valid_name(v)),
            "out" => outs.extend(valid_name(v)),
            _ => {}
        }
    }
    let dir = |v: Option<String>| v.filter(|n| n.starts_with(".regaliant-") && !n.contains(['\\', '/', ':'])).map(|n| install.join(n));
    let (Some(incoming), Some(backup)) = (dir(incoming), dir(backup)) else {
        let _ = std::fs::remove_file(&journal);
        return None;
    };
    let mut left = Vec::new();
    for n in ins.iter().rev() {
        if install.join(n).is_file() && !incoming.join(n).exists() {
            if let Err(e) = mv(&install.join(n), &incoming.join(n)) {
                left.push(e);
            }
        }
    }
    for n in outs.iter().rev() {
        if backup.join(n).is_file() && !install.join(n).exists() {
            if let Err(e) = mv(&backup.join(n), &install.join(n)) {
                left.push(e);
            }
        }
    }
    if !left.is_empty() {
        log(paths, &format!("update: an interrupted swap found, not undone yet, {}", left.join(", ")));
        return Some("The update was interrupted. Close other programs and start the launcher again.");
    }
    let _ = std::fs::remove_file(&journal);
    if files_under(&backup).is_empty() {
        let _ = std::fs::remove_dir_all(&backup);
    }
    log(paths, "update: an interrupted swap found and undone");
    Some("The update was interrupted. The old version is back.")
}

/// The files under `dir` by their relative names (a backup's), links and junctions left out.
fn files_under(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let Ok(t) = e.file_type() else { continue };
            if t.is_symlink() {
                continue;
            }
            if t.is_dir() {
                stack.push(e.path());
            } else if let Ok(rel) = e.path().strip_prefix(dir) {
                let rel = rel.to_string_lossy().into_owned();
                if rel != MARKER {
                    out.push(rel);
                }
            }
        }
    }
    out
}

/// `names`, and what this version's own package has besides: all that goes out when another one comes in.
fn all_of(names: &[String]) -> Vec<String> {
    let mut out = package_names();
    for n in names {
        if !out.iter().any(|o| o.eq_ignore_ascii_case(n)) {
            out.push(n.clone());
        }
    }
    out
}

/// The unpacked version goes in: the installed package files into `.regaliant-backup-<this version>`, the new ones in their place, the new launcher started. Once that says it is up this one may
/// close; if it doesn't, the earlier version is put back.
pub fn install(paths: &Paths, o: &Offer, names: &[String]) -> Result<(), Failed> {
    let (install, staging) = (&paths.exe_dir, staging_dir(&paths.exe_dir, &o.version));
    let backup = backup_dir(install, VERSION);
    swap(install, &staging, names, &all_of(names), &backup).map_err(|e| Failed("The update can't be installed. {}", e))?;
    let _ = std::fs::remove_dir_all(&staging);
    log(paths, &format!("update: {} installed, {VERSION} kept in {}", o.version, backup.file_name().unwrap_or_default().to_string_lossy()));
    let dir = download_dir(paths);
    let _ = std::fs::create_dir_all(&dir);
    let notes = dir.join("changes.txt");
    let _ = std::fs::write(&notes, format!("{}\n{}\n", o.version, o.changes));
    let Err(why) = hand_over(paths) else {
        log(paths, &format!("update: {} is up", o.version));
        return Ok(());
    };
    // (The note of what the new version changed is not for this one.)
    let _ = std::fs::remove_file(notes);
    let old = files_under(&backup);
    let out = all_of(&[names, &old].concat());
    match swap(install, &backup, &old, &out, &rolled_dir(install, &o.version)) {
        Ok(()) => {
            let _ = std::fs::remove_dir_all(&backup);
            Err(Failed("The new version didn't start. The old one is back.", format!("{} did not come up ({why}), {VERSION} put back", o.version)))
        }
        Err(e) => Err(Failed("The new version didn't start. Get it from its page and unzip it here.", format!("{} did not come up ({why}), and {VERSION} could not be put back, {e}", o.version))),
    }
}

/// Starts the installed launcher and waits for it to say it is up (a named event it sets once its window shows; elsewhere than on Windows a file it writes).
fn hand_over(paths: &Paths) -> Result<(), String> {
    let up = sys::Signal::new(std::process::id(), &download_dir(paths))?;
    let mut child = spawn_quiet(std::process::Command::new(paths.exe_dir.join(LAUNCHER_EXE)).arg("--after-update").arg(std::process::id().to_string()).current_dir(&paths.exe_dir)).map_err(|e| e.to_string())?;
    let since = std::time::Instant::now();
    loop {
        if up.given(Duration::from_millis(100)) {
            return Ok(());
        }
        let ended = match child.try_wait() {
            Ok(None) if since.elapsed() < START_WAIT => continue,
            Ok(None) => "it said nothing in time".to_string(),
            Ok(Some(s)) => format!("it ended, {s}"),
            Err(e) => e.to_string(),
        };
        // (Not up in time: ended before the earlier version's files go back under it, which it
        // could be reading or moving meanwhile; the review of 2026-11-27.)
        let _ = child.kill();
        let _ = child.wait();
        return Err(ended);
    }
}

/// This launcher was started by an update, and its window is there: the one that started it is told.
pub fn say_up(paths: &Paths, pid: u32) {
    sys::Signal::give(pid, &download_dir(paths));
}

/// Starts `cmd` with Windows' own error boxes off for this call (a program file that is not one then fails here, where a system box would have held the window), the program itself given Windows'
/// default error mode.
fn spawn_quiet(cmd: &mut std::process::Command) -> std::io::Result<std::process::Child> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        use windows_sys::Win32::System::Diagnostics::Debug::{SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX, SEM_NOOPENFILEERRORBOX, SetThreadErrorMode};
        const CREATE_DEFAULT_ERROR_MODE: u32 = 0x0400_0000;
        let mut old = 0;
        // SAFETY: this thread's own mode, put back after the call.
        unsafe { SetThreadErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX, &mut old) };
        let r = cmd.creation_flags(CREATE_DEFAULT_ERROR_MODE).spawn();
        // SAFETY: as above.
        unsafe { SetThreadErrorMode(old, std::ptr::null_mut()) };
        r
    }
    #[cfg(not(windows))]
    cmd.spawn()
}

/// Undo Update: the backup's version goes back in, the current one into `.regaliant-rolled-back-<version>` (removed at the next start), and its launcher is started. This one has to close then
/// (the earlier one looks for a launcher that is open already, and the first versions have no word for one that waits).
pub fn go_back(paths: &Paths) -> Result<(), Failed> {
    let install = &paths.exe_dir;
    let Some(old) = earlier(paths) else { return Err(Failed("The old version isn't there any more.", "no backup".into())) };
    let from = backup_dir(install, &old);
    let names = files_under(&from);
    let valid = names.iter().all(|n| valid_name(n).as_deref() == Some(n.as_str()));
    if !valid || !names.iter().any(|n| n.eq_ignore_ascii_case(LAUNCHER_EXE)) || !names.iter().any(|n| n.eq_ignore_ascii_case(GAME_EXE)) {
        return Err(Failed("The old version isn't there any more.", format!("the backup of {old} is not complete")));
    }
    swap(install, &from, &names, &all_of(&names), &rolled_dir(install, VERSION)).map_err(|e| Failed("The old version can't be put back. Close other programs and try again.", e))?;
    let _ = std::fs::remove_dir_all(&from);
    log(paths, &format!("update: back to {old}"));
    Ok(())
}
/// Starts the launcher that is in place now (`go_back`), once this one's window is gone.
pub fn start_again(paths: &Paths) {
    if let Err(e) = spawn_quiet(std::process::Command::new(paths.exe_dir.join(LAUNCHER_EXE)).current_dir(&paths.exe_dir)) {
        log(paths, &format!("update: the earlier launcher did not start, {e}"));
    }
}

/// At a start after an update: what changed, once. None: this version hasn't just come.
pub fn came_up(paths: &Paths) -> Option<String> {
    let notes = download_dir(paths).join("changes.txt");
    let t = std::fs::read_to_string(&notes).ok()?;
    let _ = std::fs::remove_file(&notes);
    let (version, changes) = t.split_once('\n').unwrap_or((t.as_str(), ""));
    if version.trim() != VERSION {
        return None;
    }
    log(paths, &format!("update: now {VERSION}"));
    Some(changes_text(changes))
}

/// The Changes section for a message box: each "- " item one paragraph with a bullet (the
/// changelog's wrapped lines joined), blank lines between items left out.
fn changes_text(changes: &str) -> String {
    let mut items: Vec<String> = Vec::new();
    for line in changes.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        match t.strip_prefix("- ") {
            Some(rest) => items.push(format!("\u{2022} {rest}")),
            None => match items.last_mut() {
                Some(last) => {
                    last.push(' ');
                    last.push_str(t);
                }
                None => items.push(t.to_string()),
            },
        }
    }
    items.join("\n")
}

/// A game session ended normally: the earlier version's backup goes.
pub fn played(paths: &Paths) {
    if let Some(old) = earlier(paths) {
        let _ = std::fs::remove_dir_all(backup_dir(&paths.exe_dir, &old));
        log(paths, &format!("update: the backup of {old} removed after a normal session"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions() {
        assert_eq!(parse_version("v0.1.9"), Some((0, 1, 9)));
        assert_eq!(parse_version("0.10.0"), Some((0, 10, 0)));
        assert_eq!(parse_version("v0.2.0-beta"), None);
        assert_eq!(parse_version("0.2"), None);
        assert_eq!(parse_version("0.2.0.1"), None);
        assert!(parse_version("0.1.10") > parse_version("0.1.9"));
    }

    fn release(tag: &str, with_sig: bool) -> serde_json::Value {
        let v = tag.trim_start_matches('v');
        let mut assets = vec![serde_json::json!({"name": format!("Regaliant-{v}.zip"), "size": 104_000_000u64, "browser_download_url": format!("https://github.com/x/releases/download/{tag}/Regaliant-{v}.zip")})];
        if with_sig {
            assets.push(serde_json::json!({"name": format!("Regaliant-{v}.zip.sig"), "size": 64, "browser_download_url": format!("https://github.com/x/releases/download/{tag}/Regaliant-{v}.zip.sig")}));
        }
        serde_json::json!({"tag_name": tag, "draft": false, "prerelease": false, "assets": assets,
            "body": "Intro line.\n\n## Changes\n\n- Fixed one thing.\n- Added another.\n\n## Known issues\n\n- Something."})
    }

    #[test]
    fn offers() {
        let o = offer_from(&release("v0.1.9", true), "0.1.8").unwrap().unwrap();
        assert_eq!(o.version, "0.1.9");
        assert_eq!(o.zip_size, 104_000_000);
        assert!(o.sig_url.ends_with(".zip.sig"));
        assert_eq!(o.changes, "- Fixed one thing.\n- Added another.");
        assert_eq!(offer_from(&release("v0.1.8", true), "0.1.8").unwrap(), None);
        assert_eq!(offer_from(&release("v0.1.7", true), "0.1.8").unwrap(), None);
        assert!(offer_from(&release("v0.1.9", false), "0.1.8").is_err());
        let mut pre = release("v0.1.9", true);
        pre["prerelease"] = serde_json::json!(true);
        assert_eq!(offer_from(&pre, "0.1.8").unwrap(), None);
    }

    #[test]
    fn names() {
        assert_eq!(valid_name("upscalers/libxess.dll").as_deref(), Some("upscalers\\libxess.dll"));
        assert_eq!(valid_name("regaliant.exe").as_deref(), Some("regaliant.exe"));
        assert_eq!(valid_name("README.txt").as_deref(), Some("README.txt"));
        for bad in [
            "../x.exe",
            "a/../../x",
            "/x.exe",
            "C:/x.exe",
            "c:x",
            "x.exe:stream",
            "user/saves/x",
            "user./saves/x",
            "portable.txt",
            "portable.txt.",
            "portable.txt ",
            "upscalers/nvngx_dlss.dll",
            "upscalers/nvngx_dlss.dll.",
            "UPSCAL~1/nvngx_dlss.dll",
            "upscalers/nvngx_dlssg.dll",
            "upscalers/NVNGX_DLSSG.DLL",
            "upscalers/NVNGX_~1.DLL",
            "upscalers/NvLowLatencyVk.dll",
            "upscalers/NVLOWLATENCYVK.DLL",
            "NUL",
            "con.txt",
            "upscalers/COM1.dll",
            "CONIN$",
            ".regaliant-backup-0.1.8/x",
            "a//b",
            "a/b/c/d/e",
            "",
        ] {
            assert_eq!(valid_name(bad), None, "{bad}");
        }
    }

    #[test]
    fn built_in_key() {
        let k = public_key().unwrap();
        assert_eq!(k.len(), 32);
        assert_eq!(base64("TWFu").unwrap(), b"Man");
        assert_eq!(base64("TWE=").unwrap(), b"Ma");
    }

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    }

    /// A throwaway key's signature made by OpenSSL 3.5 (`openssl pkeyutl -sign -rawin`), as the
    /// release step signs: it verifies here, and a changed message or signature does not.
    #[test]
    fn openssl_signature() {
        let key: [u8; 32] = hex("6d2327e6470c99054f21e2ef537aaa78f48a0b6a0e5e42f99c158bc401f6c740").try_into().unwrap();
        let sig = hex("9a657027e67bb616351ea4ca7e8b511c537c8552cb1ad7f236598a3dcd4203e76e876e75c302e125bc8cd98984ddb080e6a79ec77833ae70fea31f0e61216d00");
        let msg = b"Regaliant update test vector";
        assert!(verify_with(&key, msg, &sig).is_ok());
        assert!(verify_with(&key, b"Regaliant update test vectoR", &sig).is_err());
        let mut bad = sig.clone();
        bad[10] ^= 1;
        assert!(verify_with(&key, msg, &bad).is_err());
        assert!(verify_with(&key, msg, &sig[..63]).is_err());
        // (Not the release key.)
        assert!(verify(msg, &sig).is_err());
    }

    /// A zip made here (stored and deflated entries) as the package script makes them.
    fn make_zip(files: &[(&str, &[u8], bool)]) -> Vec<u8> {
        let mut z = Vec::new();
        let mut cd = Vec::new();
        for &(name, data, deflate) in files {
            let packed = if deflate { miniz_oxide::deflate::compress_to_vec(data, 6) } else { data.to_vec() };
            let off = z.len() as u32;
            let crc = zip::crc32(data);
            let head = |sig: u32, central: bool| {
                let mut h = Vec::new();
                h.extend_from_slice(&sig.to_le_bytes());
                if central {
                    h.extend_from_slice(&20u16.to_le_bytes());
                }
                h.extend_from_slice(&20u16.to_le_bytes());
                h.extend_from_slice(&0u16.to_le_bytes());
                h.extend_from_slice(&(if deflate { 8u16 } else { 0 }).to_le_bytes());
                h.extend_from_slice(&[0; 4]);
                h.extend_from_slice(&crc.to_le_bytes());
                h.extend_from_slice(&(packed.len() as u32).to_le_bytes());
                h.extend_from_slice(&(data.len() as u32).to_le_bytes());
                h.extend_from_slice(&(name.len() as u16).to_le_bytes());
                h.extend_from_slice(&0u16.to_le_bytes());
                if central {
                    // (Comment length, disk, internal attributes; external attributes; offset.)
                    h.extend_from_slice(&[0; 6]);
                    h.extend_from_slice(&0u32.to_le_bytes());
                    h.extend_from_slice(&off.to_le_bytes());
                }
                h.extend_from_slice(name.as_bytes());
                h
            };
            z.extend(head(0x0403_4b50, false));
            z.extend_from_slice(&packed);
            cd.extend(head(0x0201_4b50, true));
        }
        let cd_off = z.len() as u32;
        z.extend_from_slice(&cd);
        z.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        z.extend_from_slice(&[0; 4]);
        z.extend_from_slice(&(files.len() as u16).to_le_bytes());
        z.extend_from_slice(&(files.len() as u16).to_le_bytes());
        z.extend_from_slice(&(cd.len() as u32).to_le_bytes());
        z.extend_from_slice(&cd_off.to_le_bytes());
        z.extend_from_slice(&0u16.to_le_bytes());
        z
    }

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("regaliant-update-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn unpacks_and_refuses() {
        let big: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
        let z = make_zip(&[("regaliant.exe", &big, true), ("regaliant-launcher.exe", b"STORED BYTES", false), ("upscalers/libxess.dll", b"xess", true), ("README.txt", "\u{feff}Regaliant 0.2.0 - a test\r\n".as_bytes(), false)]);
        let d = temp("unpack");
        let stage = d.join(format!("{STAGE_PREFIX}0.2.0"));
        let names = unpack(&z, &stage).unwrap();
        assert_eq!(names, vec!["regaliant.exe", "regaliant-launcher.exe", "upscalers\\libxess.dll", "README.txt"]);
        assert_eq!(std::fs::read(stage.join("regaliant.exe")).unwrap(), big);
        assert!(ours(&stage));
        assert_eq!(readme_version(&stage), Some((0, 2, 0)));
        // A changed byte in a stored file: its CRC-32 no longer matches.
        let mut bad = z.clone();
        let at = bad.windows(12).position(|w| w == b"STORED BYTES").unwrap();
        bad[at] ^= 1;
        assert!(unpack(&bad, &d.join(format!("{STAGE_PREFIX}bad"))).is_err());
        // A name outside the package's places, and a package without the game.
        assert!(unpack(&make_zip(&[("../evil.exe", b"x", false), ("regaliant.exe", b"g", false), ("regaliant-launcher.exe", b"l", false)]), &d.join(format!("{STAGE_PREFIX}evil"))).is_err());
        assert!(unpack(&make_zip(&[("regaliant-launcher.exe", b"l", false)]), &d.join(format!("{STAGE_PREFIX}nogame"))).is_err());
        assert!(unpack(b"not a zip", &d.join(format!("{STAGE_PREFIX}junk"))).is_err());
        // A folder of the same name that is not the update's own is not replaced.
        let theirs = d.join(format!("{STAGE_PREFIX}theirs"));
        std::fs::create_dir_all(&theirs).unwrap();
        std::fs::write(theirs.join("keep.txt"), "mine").unwrap();
        assert!(unpack(&z, &theirs).is_err());
        assert!(theirs.join("keep.txt").is_file());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A real package as `scripts\package.ps1` made it (in a checkout's `dist`; skipped elsewhere):
    /// every entry read and checked, every name a valid one.
    #[test]
    fn reads_a_release_zip() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("dist");
        let Some(zip) = std::fs::read_dir(&root).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("Regaliant-") && n.to_string_lossy().ends_with(".zip"))).max() else {
            return;
        };
        let z = std::fs::read(&zip).unwrap();
        let entries = zip::entries(&z).unwrap();
        assert!(entries.len() >= 3);
        for e in entries.iter().filter(|e| !e.name.ends_with('/')) {
            assert!(valid_name(&e.name).is_some(), "{}", e.name);
            zip::read(&z, e).unwrap();
        }
    }

    fn put(dir: &Path, files: &[(&str, &str)]) {
        for (n, t) in files {
            let p = dir.join(n);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, t).unwrap();
        }
    }

    fn read(dir: &Path, n: &str) -> String {
        std::fs::read_to_string(dir.join(n)).unwrap_or_default()
    }

    #[test]
    fn swaps_and_puts_back() {
        let d = temp("swap");
        let (inst, inc) = (d.join("inst"), d.join(format!("{STAGE_PREFIX}1")));
        put(&inst, &[("regaliant.exe", "old"), ("regaliant-launcher.exe", "old"), ("upscalers\\libxess.dll", "old"), ("upscalers\\nvngx_dlss.dll", "mine")]);
        make_ours(&inc).unwrap();
        put(&inc, &[("regaliant.exe", "new"), ("regaliant-launcher.exe", "new"), ("upscalers\\libxess.dll", "new")]);
        let names: Vec<String> = vec!["regaliant.exe".into(), "upscalers\\libxess.dll".into(), "regaliant-launcher.exe".into()];
        let mut out = names.clone();
        out.push("README.txt".into());
        let bak = backup_dir(&inst, "1");
        swap(&inst, &inc, &names, &out, &bak).unwrap();
        assert_eq!(read(&inst, "regaliant.exe"), "new");
        assert_eq!(read(&inst, "regaliant-launcher.exe"), "new");
        assert_eq!(read(&bak, "upscalers\\libxess.dll"), "old");
        assert!(ours(&bak));
        // The player's own file beside the package's stays where it is; no journal is left.
        assert_eq!(read(&inst, "upscalers\\nvngx_dlss.dll"), "mine");
        assert!(!inst.join(JOURNAL).exists());
        // A failure halfway (an incoming file missing): everything back as it was, the failed
        // swap's backup folder gone, no journal.
        let inc2 = d.join(format!("{STAGE_PREFIX}2"));
        make_ours(&inc2).unwrap();
        put(&inc2, &[("regaliant-launcher.exe", "newer")]);
        let bak2 = backup_dir(&inst, "2");
        assert!(swap(&inst, &inc2, &names, &out, &bak2).is_err());
        assert_eq!(read(&inst, "regaliant.exe"), "new");
        assert_eq!(read(&inst, "regaliant-launcher.exe"), "new");
        assert_eq!(read(&inst, "upscalers\\libxess.dll"), "new");
        assert_eq!(read(&inc2, "regaliant-launcher.exe"), "newer");
        assert!(!bak2.exists());
        assert!(!inst.join(JOURNAL).exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A swap a crash stopped halfway (the journal left, some files moved): `recover` puts every
    /// file back where it was.
    #[test]
    fn interrupted_swap_undone() {
        let d = temp("recover");
        let inst = d.join("inst");
        put(&inst, &[("regaliant.exe", "old"), ("regaliant-launcher.exe", "old"), ("README.txt", "old")]);
        // (In the install, as a real swap keeps it: the journal names folders there.)
        let inc = inst.join(format!("{STAGE_PREFIX}9.9.9"));
        make_ours(&inc).unwrap();
        put(&inc, &[("regaliant.exe", "new"), ("regaliant-launcher.exe", "new"), ("README.txt", "new")]);
        let bak = backup_dir(&inst, "0.0.1");
        make_ours(&bak).unwrap();
        // As a swap leaves it after moving all out and the launcher in: the journal first.
        let j = format!(
            "regaliant update journal\nincoming = {}\nbackup = {}\nin = regaliant-launcher.exe\nin = regaliant.exe\nin = README.txt\nout = regaliant.exe\nout = README.txt\nout = regaliant-launcher.exe\n",
            inc.file_name().unwrap().to_string_lossy(),
            bak.file_name().unwrap().to_string_lossy()
        );
        std::fs::write(inst.join(JOURNAL), j).unwrap();
        for n in ["regaliant.exe", "README.txt", "regaliant-launcher.exe"] {
            std::fs::rename(inst.join(n), bak.join(n)).unwrap();
        }
        std::fs::rename(inc.join("regaliant-launcher.exe"), inst.join("regaliant-launcher.exe")).unwrap();
        let paths = Paths { layout: Layout::Portable, exe_dir: inst.clone(), user: d.join("user"), cache: d.join("user"), root: None };
        assert!(recover(&paths).unwrap().contains("The old version is back"));
        assert_eq!(recover(&paths), None);
        for n in ["regaliant.exe", "regaliant-launcher.exe", "README.txt"] {
            assert_eq!(read(&inst, n), "old", "{n}");
            assert_eq!(read(&inc, n), "new", "{n}");
        }
        assert!(!inst.join(JOURNAL).exists());
        assert!(!bak.exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn changes_for_the_box() {
        let c = "- Fixed one thing\n  on two lines.\n\n- Added another.\nA stray line.";
        assert_eq!(changes_text(c), "\u{2022} Fixed one thing on two lines.\n\u{2022} Added another. A stray line.");
        assert_eq!(changes_text("Plain text."), "Plain text.");
        assert_eq!(changes_text(""), "");
    }

    #[test]
    fn changes_section() {
        assert_eq!(changes_of("## Changes\n- A\n- B\n## Next\n- C"), "- A\n- B");
        assert_eq!(changes_of("# Regaliant 0.1.9\n\n## Changes\n\n- A\n\n# Other"), "- A");
        assert_eq!(changes_of("No section"), "");
    }
}
