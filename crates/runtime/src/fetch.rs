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

fn begin() {
    let r = fetch().and_then(|()| crate::render::upscale::came());
    GOES.store(false, Relaxed);
    match r {
        Ok(()) => {
            crate::info!("DLSS: NVIDIA's files are there");
            crate::pcsettings::store::set_value("Setting_PC_Upscaling", crate::pcsettings::DLSS);
            crate::pcsettings::apply();
            crate::pcsettings::popup::note("PC_NOTE_DLSS_READY", "PC_NOTE_DLSS_NAME");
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
