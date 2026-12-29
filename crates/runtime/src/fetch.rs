//! NVIDIA's files for DLSS, fetched while the game runs: DLSS stands in the menu's list on every card that can do it, and whoever chooses it without them is asked first. The game itself reaches no network: the
//! launcher's program does it (`--fetch-dlss`: how far it is in percent, a line each, then `ready`, or what is wrong) and puts them among the player's things, where every later version finds them. (After
//! another port of the owner's: docs/PROVENANCE.md.)

use dsconfig::words::t;
use std::io::BufRead;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

static GOES: AtomicBool = AtomicBool::new(false);

/// DLSS was chosen without NVIDIA's file for it: the question whether to fetch that, over the menu.
pub fn offer() {
    if GOES.load(Relaxed) {
        return;
    }
    let text = t("DLSS needs a file from NVIDIA. Download it now? By doing so you accept NVIDIA's license.");
    crate::hle::libs::savedata::ask("NVIDIA DLSS", text, vec![t("Download"), t("Not Now")], |answer| {
        if answer == Some(0) && !GOES.swap(true, Relaxed) {
            let _ = std::thread::Builder::new().name("fetches DLSS".into()).spawn(begin);
        }
    });
}

/// The upscaler of this code didn't start, and the player chose it again. Whether it is tried at once: else the device has to be made anew for it, and the player is told so and asked, over the menu.
pub fn again(code: u32) -> bool {
    static WHICH: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let kind = crate::pcsettings::upscaler(code);
    if crate::render::upscale::ready_for(kind) {
        return crate::render::upscale::again(kind);
    }
    let (title, name) = match code {
        crate::pcsettings::DLSS => ("NVIDIA DLSS", "DLSS"),
        crate::pcsettings::FSR => ("AMD FSR", "FSR"),
        _ => ("Intel XeSS", "XeSS"),
    };
    WHICH.store(code, Relaxed);
    let text = t(&format!("{name} couldn't start. Try it again at the next start?"));
    crate::hle::libs::savedata::ask(title, text, vec![t("Try Again"), t("Not Now")], |answer| {
        if answer == Some(0) {
            let code = WHICH.load(Relaxed);
            crate::render::upscale::again(crate::pcsettings::upscaler(code));
            crate::pcsettings::store::set_value("Setting_PC_Upscaling", code);
            crate::pcsettings::apply();
        }
    });
    false
}

fn begin() {
    let r = fetch().and_then(|()| crate::render::upscale::came());
    GOES.store(false, Relaxed);
    match r {
        Ok(now) => {
            crate::info!("DLSS: NVIDIA's files are there");
            crate::pcsettings::store::set_value("Setting_PC_Upscaling", crate::pcsettings::DLSS);
            crate::pcsettings::apply();
            crate::pcsettings::popup::note("PC_NOTE_DLSS_READY", if now { "PC_NOTE_DLSS_NAME" } else { "PC_NOTE_RESTART" });
        }
        Err(e) => {
            crate::warn!("DLSS: {e}");
            crate::pcsettings::popup::note("PC_NOTE_DLSS", "PC_NOTE_DLSS_NAME");
        }
    }
}

fn fetch() -> Result<(), String> {
    let beside = crate::paths().exe_dir.clone();
    let mut c = Command::new(beside.join(dsconfig::paths::LAUNCHER_EXE));
    c.current_dir(&beside).arg("--fetch-dlss").stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // (No console window of its own.)
        c.creation_flags(0x0800_0000);
    }
    let mut c = c.spawn().map_err(|e| format!("the launcher can't be started, {e}"))?;
    let mut said = String::new();
    for l in c.stdout.take().into_iter().flat_map(|o| std::io::BufReader::new(o).lines()).map_while(Result::ok) {
        if l.trim().parse::<u32>().is_err() {
            said = l.trim().to_string();
        }
    }
    let _ = c.wait();
    if said == "ready" { Ok(()) } else { Err(said) }
}
