//! Shortcuts to the launcher, made at the player's word: on the desktop, and in the system's menu of programs. Each one made is listed in `shortcuts.txt` in the settings folder, so that all
//! the port put there goes again with it, and nothing else. `DS_SHORTCUTS=<folder>`: the desktop and the menu are that folder's `Desktop` and `Programs` (tests).
//! (Taken over from another port of the owner's: docs/PROVENANCE.md.)

use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Desktop,
    Menu,
}

const TITLE: &str = crate::TITLE;

/// Shortcuts can be made on this system.
pub fn offered() -> bool {
    cfg!(any(windows, target_os = "linux"))
}

fn listed(list: &Path) -> Vec<PathBuf> {
    files::read_text(list).ok().flatten().map(|t| t.lines().filter(|l| !l.trim().is_empty()).map(PathBuf::from).collect()).unwrap_or_default()
}
fn set_list(list: &Path, files: &[PathBuf]) {
    let text: String = files.iter().map(|p| format!("{}\n", p.display())).collect();
    let _ = if text.is_empty() { std::fs::remove_file(list) } else { files::replace(list, text.as_bytes()) };
}

/// The folder of a place (the test folder's under `DS_SHORTCUTS`).
fn folder(place: Place) -> Option<PathBuf> {
    match std::env::var_os("DS_SHORTCUTS") {
        Some(t) => Some(PathBuf::from(t).join(if place == Place::Desktop { "Desktop" } else { "Programs" })),
        None => system_folder(place),
    }
}
fn file(place: Place) -> Option<PathBuf> {
    folder(place).map(|d| d.join(file_name(TITLE)))
}
pub fn has(place: Place) -> bool {
    file(place).is_some_and(|f| f.is_file())
}

fn system_folder(place: Place) -> Option<PathBuf> {
    crate::sys::known(if place == Place::Desktop { crate::sys::Known::Desktop } else { crate::sys::Known::Programs })
}

/// Makes a place's shortcut to a program, or takes it away. `list`: where the port notes what it made.
pub fn set(place: Place, on: bool, program: &Path, list: &Path) -> Result<(), String> {
    let f = file(place).ok_or("There is no place for it here.")?;
    let mut l = listed(list);
    l.retain(|x| *x != f);
    if on {
        std::fs::create_dir_all(f.parent().unwrap()).map_err(|e| e.to_string())?;
        write_link(&f, program, "", TITLE)?;
        l.push(f);
    } else if let Err(e) = std::fs::remove_file(&f)
        && e.kind() != std::io::ErrorKind::NotFound
    {
        return Err(e.to_string());
    }
    set_list(list, &l);
    Ok(())
}

/// Takes away every shortcut the port made.
pub fn remove_all(list: &Path) {
    for f in listed(list) {
        let _ = std::fs::remove_file(&f);
        // (A folder of the port's own in the Start menu, as versions before made one: only when nothing else is in it.)
        if let Some(d) = f.parent().filter(|d| d.file_name().is_some_and(|n| n == TITLE)) {
            let _ = std::fs::remove_dir(d);
        }
    }
    let _ = std::fs::remove_file(list);
}

fn file_name(title: &str) -> String {
    if cfg!(windows) { format!("{title}.lnk") } else { format!("{}.desktop", title.to_lowercase().replace(['(', ')'], "").replace(' ', "-")) }
}

/// A Windows shortcut (the system's own shell link, saved by it).
#[cfg(windows)]
fn write_link(file: &Path, exe: &Path, args: &str, title: &str) -> Result<(), String> {
    use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx, CoUninitialize, IPersistFile};
    use windows::Win32::UI::Shell::{IShellLinkW, ShellLink};
    use windows::core::{HSTRING, Interface};
    let h = |p: &Path| HSTRING::from(p.as_os_str());
    // SAFETY: COM on this thread for the time of the call; the objects are the system's, released when dropped.
    unsafe {
        let init = CoInitializeEx(None, COINIT_APARTMENTTHREADED).is_ok();
        let r = (|| -> windows::core::Result<()> {
            let link: IShellLinkW = CoCreateInstance(&ShellLink, None, CLSCTX_INPROC_SERVER)?;
            link.SetPath(&h(exe))?;
            link.SetArguments(&HSTRING::from(args))?;
            link.SetWorkingDirectory(&h(exe.parent().unwrap_or(exe)))?;
            link.SetDescription(&HSTRING::from(title))?;
            link.SetIconLocation(&h(exe), 0)?;
            link.cast::<IPersistFile>()?.Save(&h(file), true)
        })();
        if init {
            CoUninitialize();
        }
        r.map_err(|e| e.message().to_string())
    }
}

/// A desktop entry (freedesktop.org), as Linux's desktops and menus read them.
#[cfg(not(windows))]
fn write_link(file: &Path, exe: &Path, args: &str, title: &str) -> Result<(), String> {
    let quoted = format!("\"{}\"", exe.display().to_string().replace('\\', "\\\\").replace('"', "\\\""));
    let text = format!(
        "[Desktop Entry]\nType=Application\nName={title}\nExec={quoted}{}\nPath={}\nTerminal=false\nCategories=Game;\n",
        if args.is_empty() { String::new() } else { format!(" {args}") },
        exe.parent().unwrap_or(exe).display()
    );
    std::fs::write(file, text).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(file, std::fs::Permissions::from_mode(0o755));
    }
    Ok(())
}
