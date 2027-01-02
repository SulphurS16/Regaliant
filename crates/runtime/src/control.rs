//! The development control channel (`--control <file>`): lines a test script appends to a file, done as they come.

use crate::{audio, camhook, dispmode, exception, gamestep, guestprof, hle, host, input, jitter, latency, log, mem, pcsettings, render, speeds, thread, uistate, RUN_DIR};
use crate::{host_thread_stacks, shutdown, thread_summary, thread_summary_ex};
use std::path::Path;
use std::time::{Duration, Instant};

/// Development control channel (`--control <file>`): executes complete lines
/// appended to the file since the last poll.
///   press <buttons> [hold]   e.g. `press down`, `press cross 10`, `press ls_up+r1 30`; the hold
///                            is in flips (default 6), or wall-clock with a suffix: `4s`, `300ms`
///   key <input> [ms]         hold a key or mouse button of the keyboard and mouse layout
///                            (controls.txt names: `key W 1000`, `key Mouse1`; default 200 ms)
///   mouse <dx> <dy>          mouse motion in counts; `wheel <n>` wheel notches (up positive)
///   capture on|off           mouse input as if the window had captured the cursor (headless)
///   stick l|r <x> <y> [ms]   hold a stick at a tilt (-128..127 from the centre; default 1000 ms)
///   find32 <hex u32>|<lo>-<hi>  guest addresses (4-byte aligned) holding a 32-bit value (first 64)
///   fscan start|changed|same|floats [+|-|=|*]  search the title's flexible memory for a value by
///                            how it changes (pages, then f32 values; see `fscan`)
///   fmat                     yaw-only rotation matrices in the title's flexible memory (see `fmat`)
///   cam                      the gameplay camera's controllers (raw mouse look), with
///                            DS_CAMDEBUG=1 also its rigs
///   pcset <setting> <value>  a PC setting (`Setting_PC_...`) as if changed in the SETTINGS screen
///   convars                  the PC settings' title console variables and their values
///   convar <name> <value>    one of them set (`title`: the title's own again; tests)
///   shot <name>              screenshot of the next presented flip -> <name>.png (the run directory)
///   burst <name> <n> [width]  pictures of the next n frames the window shows -> <name>_NNN.png
///   loglevel trace|debug|info  change logging at run time (trace = every HLE call)
///   textreset                log text-hook strings again (`DS_TEXT_HOOK`)
///   mem <addr> <len>         write guest memory (hex) to mem-<addr>.bin in the run directory
///   find <hex u64>|<lo>-<hi> guest addresses (8-byte aligned) holding that value (or a value
///                            in [lo, hi), listed) (first 64)
///   watch <slot> <addr>|off [w|rw] [len] [all|guest]  hardware watchpoint (DR0-3) at run time
///   findstr <text>           guest addresses holding that ASCII text (first 64)
///   poke <addr> <u64> [<mask>]  write guest memory (experiments; logged)
///   note <text>              log the text (a marker for scripted runs)
///   quit                     orderly shutdown
pub fn poll(path: &Path, offset: &mut u64) {
    use std::io::{Read, Seek, SeekFrom};
    // Lines the title's automation asked for first (`INJECTED`).
    let mut buf: String = std::mem::take(&mut *INJECTED.lock()).into_iter().map(|l| l + "\n").collect();
    if let Ok(mut f) = std::fs::File::open(path) {
        let len = f.metadata().map(|m| m.len()).unwrap_or(0);
        if len < *offset {
            *offset = 0; // truncated: start over
        }
        let mut file = String::new();
        if len > *offset && f.seek(SeekFrom::Start(*offset)).is_ok() && f.read_to_string(&mut file).is_ok() {
            if let Some(end) = file.rfind('\n') {
                *offset += end as u64 + 1;
                buf.push_str(&file[..=end]);
            }
        }
    }
    if buf.is_empty() {
        return;
    }
    for line in buf.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let mut parts = line.split_whitespace();
        let cmd = parts.next().unwrap_or("");
        let flip = host::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        let result = match cmd {
            "press" => {
                let names = parts.next().unwrap_or("");
                match parts.next() {
                    Some(h) if h.ends_with("ms") => match h.trim_end_matches("ms").parse::<u64>() {
                        Ok(ms) => input::press_for(names, Duration::from_millis(ms)),
                        Err(_) => Err(format!("bad hold '{h}'")),
                    },
                    Some(h) if h.ends_with('s') => match h.trim_end_matches('s').parse::<f64>() {
                        Ok(s) if s > 0.0 && s < 3600.0 => input::press_for(names, Duration::from_secs_f64(s)),
                        _ => Err(format!("bad hold '{h}'")),
                    },
                    h => input::press_now(names, h.and_then(|h| h.parse().ok()).unwrap_or(6)),
                }
            }
            // `pretend <n>`: the game is told its frames last 1/n s (0: as measured); `pretend steps [low] [high]`: what goes by the frame (`speeds`).
            "pretend" => {
                match parts.next() {
                    Some("steps") => {
                        let mut n = |d: u32| parts.next().and_then(|v| v.parse().ok()).unwrap_or(d);
                        let (low, high) = (n(30), n(240));
                        speeds::search(low, high);
                    }
                    // `pretend 90/300`, `pretend rough`: frames of several lengths.
                    Some(v) if v == "rough" || v.contains('/') => {
                        speeds::lengths(speeds::Lengths::parse(v));
                        info!("speeds: the game is told of frames as long as {v}");
                    }
                    v => {
                        speeds::lengths(None);
                        speeds::pretend(v.and_then(|v| v.parse().ok()).unwrap_or(0));
                    }
                }
                Ok(())
            }
            // `rates on|off`: what the game means for a frame of the console's goes by the frame's length, or stays as it is (`rates`).
            "rates" => crate::rates::command(&parts.collect::<Vec<_>>()),
            // `attacks console|plain`: blows check what they touch at the console's moments, or once a frame (`attacks`).
            "attacks" => crate::attacks::command(&parts.collect::<Vec<_>>()),
            // `stall <of a thousand> <ms>`: so many of the engine's jobs begin up to so much later (`jobidle::STALL`; 0: none).
            "stall" => {
                let mut n = || parts.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
                let v = n() << 32 | n();
                crate::jobidle::STALL.store(v, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            // `scene <file> [quit]`, `scene who`: scenes of a few seconds staged and played by the game's own clock (`scene`).
            "scene" => crate::scene::command(&parts.collect::<Vec<_>>()),
            "gamestep" => {
                // `gamestep`: the title's frame steps since the last report (game time against
                // real time); `gamestep log <n>`: the last n, one a line.
                match (parts.next(), parts.next().and_then(|v| v.parse::<usize>().ok())) {
                    (Some("log"), n) => info!("gamestep log:\n{}", gamestep::log(n.unwrap_or(120))),
                    (Some("dump"), n) => info!("{}", gamestep::dump(n.unwrap_or(2000))),
                    _ => info!("{}", gamestep::report()),
                }
                Ok(())
            }
            "walktest" => {
                // `walktest <x> <y> <ms> [name]`: the left stick held at a tilt, the player's
                // speed over the hold's steady part logged (`gamestep::walktest`).
                let x = parts.next().and_then(|v| v.parse::<i32>().ok());
                let y = parts.next().and_then(|v| v.parse::<i32>().ok());
                let ms = parts.next().and_then(|v| v.parse::<u64>().ok());
                match (x, y, ms) {
                    (Some(x), Some(y), Some(ms)) if (1000..=60_000).contains(&ms) => {
                        gamestep::walktest(x, y, ms, parts.next().unwrap_or("-").to_string());
                        Ok(())
                    }
                    _ => Err("usage: walktest <x> <y> <ms 1000..60000> [name]".into()),
                }
            }
            "turntest" => {
                // `turntest <x> <ms> [name]`: the right stick held sideways, the camera's turn
                // over the hold's steady part logged (`gamestep::turntest`).
                let x = parts.next().and_then(|v| v.parse::<i32>().ok());
                let ms = parts.next().and_then(|v| v.parse::<u64>().ok());
                match (x, ms) {
                    (Some(x), Some(ms)) if (2000..=60_000).contains(&ms) => {
                        gamestep::turntest(x, ms, parts.next().unwrap_or("-").to_string());
                        Ok(())
                    }
                    _ => Err("usage: turntest <x> <ms 2000..60000> [name]".into()),
                }
            }
            // Tests: `shadowedges <0|1>`: the shadows' soft edges by the size of the sun's maps, or as wide as on the PS5 (`dispmode::hook_shadow_edges`).
            "shadowedges" => {
                dispmode::OWN_EDGES.store(parts.next() != Some("0"), std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            // Tests: `lamps <0|1>`: the lamps picked by Detail Distance's height, or by the PS5's (`dispmode::hook_lamps`).
            // (`lamps`: how many of the 16 maps for their shadows views used since the last time.)
            "lamps" => {
                info!("lamps: views by the shadow maps they used: {}", dispmode::lamps_used());
                if let Some(v) = parts.next() {
                    dispmode::OWN_LAMPS.store(v != "0", std::sync::atomic::Ordering::Relaxed);
                }
                Ok(())
            }
            // Tests: `sunreach <times>`: how far things throw shadows into the sun's maps (`dispmode::SUN_REACH`; 1: as until 0.3.2).
            "sunreach" => {
                dispmode::SUN_REACH.store(parts.next().and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0).to_bits(), std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            // Tests: `crisp <amount>`: how much an upscaler's picture is sharpened (`render::upscale::CRISP`).
            "crisp" => {
                render::upscale::test_crisp(parts.next().and_then(|v| v.parse().ok()).unwrap_or(0.0));
                Ok(())
            }
            // Tests: `ownshift <0|1>`: the pictures between two frames shifted as their frame is, or each by a point of its own (`render::between`).
            "ownshift" => {
                render::between::OWN_SHIFT.store(parts.next() != Some("0"), std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "upjit" => {
                // Tests: `upjit <x> <y> <frames>` (1 1 0: as it is), `render::upscale::test_jitter`.
                let v: Vec<f32> = parts.by_ref().filter_map(|x| x.parse().ok()).collect();
                match v[..] {
                    [x, y, n] => {
                        render::upscale::test_jitter(x, y, n as i64);
                        Ok(())
                    }
                    _ => Err("usage: upjit <x> <y> <frames before>".into()),
                }
            }
            "pcset" => {
                // `pcset <Setting_PC_...> <value>`: a PC setting as if changed in the menu.
                let name = parts.next().unwrap_or("");
                let value = parts.next().unwrap_or("");
                pcsettings::store::set_by_name(name, value)
            }
            // `titleset <Setting_...> <0|1>`: one of the title's own switches, as if its menu had set it.
            "titleset" => {
                let name = parts.next().unwrap_or("").to_string();
                pcsettings::store::title_set(&name, parts.next() == Some("1")).map(|n| info!("titleset: {name} in {n} places"))
            }
            "rsize" => {
                // Diagnosis: `rsize <w>x<h>` (0x0: the title's own) in a run without a window.
                let v = parts.next().unwrap_or("");
                match v.split_once(['x', 'X']).and_then(|(w, h)| Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?))) {
                    Some((w, h)) => dispmode::set_headless_size(w, h),
                    None => Err(format!("rsize: '{v}' is not <w>x<h>")),
                }
            }
            "uielems" => {
                // Diagnosis: `uielems <tag>` writes every UIElement component's first bytes.
                let tag = parts.next().unwrap_or("x");
                match RUN_DIR.get() {
                    Some(dir) => uistate::dump_elements(dir, tag).map(|m| info!("{m}")),
                    None => Err("no run directory".into()),
                }
            }
            "bindinput" => {
                // Tests: `bindinput <input>` (as in controls.txt) for a key binding waiting for its key.
                pcsettings::bindings::test_input(parts.next().unwrap_or(""))
            }
            "pointer" => {
                // Tests: `pointer <x> <y>` moves the menu pointer to canvas coordinates (1920x1080);
                // `pointer screen <x> <y>` to a point of the picture as shown, through the window;
                // `pointer click|right|wheel <n>`; `pointer hold` presses the left button and keeps it down until `pointer release`.
                use pcsettings::pointer::{Event, event, test_move, test_screen};
                match (parts.next(), parts.next()) {
                    (Some("screen"), Some(x)) => match (x.parse::<f32>(), parts.next().and_then(|y| y.parse::<f32>().ok())) {
                        (Ok(x), Some(y)) => test_screen(x, y),
                        _ => Err("usage: pointer screen <x> <y>".into()),
                    },
                    (Some("click"), _) => {
                        event(Event::Left(None));
                        Ok(())
                    }
                    (Some(k @ ("hold" | "release")), _) => {
                        pcsettings::pointer::HELD.store(k == "hold", std::sync::atomic::Ordering::Relaxed);
                        if k == "hold" {
                            event(Event::Left(None));
                        }
                        Ok(())
                    }
                    (Some("right"), _) => {
                        event(Event::Right);
                        Ok(())
                    }
                    (Some("wheel"), Some(n)) => n.parse::<i32>().map(|n| event(Event::Wheel(n))).map_err(|e| e.to_string()),
                    (Some(x), Some(y)) => match (x.parse::<f32>(), y.parse::<f32>()) {
                        (Ok(x), Ok(y)) => {
                            test_move(x, y);
                            Ok(())
                        }
                        _ => Err("usage: pointer <x> <y> | click | right | wheel <n>".into()),
                    },
                    _ => Err("usage: pointer <x> <y> | click | right | wheel <n>".into()),
                }
            }
            "uinodes" => {
                // Diagnosis: `uinodes <tag>` writes every runtime UI node's first bytes.
                let tag = parts.next().unwrap_or("x");
                match RUN_DIR.get() {
                    Some(dir) => uistate::dump_nodes(dir, tag).map(|m| info!("{m}")),
                    None => Err("no run directory".into()),
                }
            }
            "uistack" => {
                // Diagnosis: the title's UI manager: the active menu stack and HUD scenes.
                info!("{}", uistate::report());
                Ok(())
            }
            "convars" => {
                crate::pcsettings::convar::report();
                Ok(())
            }
            "convar" => {
                // `convar <name> <value|title>`: one of the PC settings' title console variables.
                let name = parts.next().unwrap_or("");
                let value = parts.next().unwrap_or("");
                crate::pcsettings::convar::set_for_test(name, value)
            }
            "shot" => {
                let name: String = parts.next().unwrap_or("x").chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').collect();
                *hle::libs::videoout::SHOT_REQUEST.lock() = Some(name);
                Ok(())
            }
            // wholeblocks <0|1>: what the processor wrote is asked for in the whole of the frames' memory (`render::memory::in_use`).
            "wholeblocks" => {
                render::memory::WHOLE.store(parts.next() == Some("1"), std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            // rendernull <0|1>: the renderer records no draw and no dispatch while it is on (labels and flips go on): how
            // fast the engine itself would go.
            "rendernull" => {
                agc::build::NULL.store(parts.next() == Some("1"), std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            // `between <n>`: so many pictures between two of the engine's frames, 9 as many as there is room for (`render::between`).
            // `crew <n>`: only so many threads record (0: all). `urgent <0|1|2>`: how far the renderer's threads go before the others (`thread::on_a_frame`).
            "crew" => {
                agc::HANDS.store(parts.next().and_then(|v| v.parse().ok()).unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "urgent" => {
                thread::FRAME_PRIORITY.store(parts.next().and_then(|v| v.parse().ok()).unwrap_or(1), std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "between" => {
                render::between::set(parts.next().and_then(|v| v.parse().ok()).unwrap_or(0));
                Ok(())
            }
            // `limiter <n>`: the pictures are held to so many a second from outside, as RivaTuner does it; 0: no more (`render::outside`).
            "limiter" => {
                render::outside::test(parts.next().and_then(|v| v.parse().ok()).unwrap_or(0.0));
                Ok(())
            }
            // `generate <n> [dlss|fsr]`: so many generated pictures between every two shown (`render::generate`).
            "generate" => {
                render::generate::test(parts.next().and_then(|v| v.parse().ok()).unwrap_or(0), parts.next().unwrap_or(""));
                Ok(())
            }
            // `interface <n>`: so many frames' interfaces are written down, draw by draw, with their camera (`render::between::apart`).
            "interface" => {
                render::between::WRITTEN.store(parts.next().and_then(|v| v.parse().ok()).unwrap_or(120), std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            // `tables [<draws>]`: where the next draws' tables lie, and whose memory that is (`render::memory::tables`).
            "tables" => {
                render::memory::tables(parts.next().and_then(|v| v.parse().ok()).unwrap_or(30_000));
                Ok(())
            }
            // `latency [<name>]`: how long each part of the last frames' way to the screen took; `latency test [<times>] [<name>]` (`latency`).
            "latency" => {
                match parts.next() {
                    // `latency frames <name>`: the last 700 frames step by step, to frames-<name>.txt in the run's folder.
                    Some("frames") => {
                        if let Some(d) = RUN_DIR.get() {
                            let _ = std::fs::write(d.join(format!("frames-{}.txt", parts.next().unwrap_or("x"))), latency::table());
                        }
                    }
                    Some("test") => latency::test(parts.next().and_then(|v| v.parse().ok()).unwrap_or(20), parts.next().unwrap_or("-").to_string()),
                    w => latency::command(w),
                }
                Ok(())
            }
            // `camera [<name>]`: where the camera stands and which way it looks (degrees), by the last view the engine worked out.
            "camera" => {
                let name = parts.next().unwrap_or("-").to_string();
                match jitter::mark().checked_sub(2).and_then(jitter::view) {
                    Some((c, _)) => {
                        let (yaw, pitch) = (c.fwd[0].atan2(c.fwd[2]).to_degrees(), c.fwd[1].clamp(-1.0, 1.0).asin().to_degrees());
                        info!("camera {name}: yaw {yaw:.2} pitch {pitch:.2} at {:.3} {:.3} {:.3}, {:.1} degrees high", c.pos[0], c.pos[1], c.pos[2], c.fov_y.to_degrees());
                        Ok(())
                    }
                    None => Err("no camera yet".into()),
                }
            }
            // `where <seconds>`: where the player and the play camera are meanwhile, a line whenever he is moved (`camhook::say`).
            "where" => {
                crate::camhook::say(parts.next().and_then(|v| v.parse().ok()).unwrap_or(5.0));
                Ok(())
            }
            // `camfilm <name> <seconds>`: every update of the play camera meanwhile, to cam-<name>.txt in the run's folder (`camhook::film`).
            "camfilm" => {
                let name = parts.next().unwrap_or("x").to_string();
                crate::camhook::film(&name, parts.next().and_then(|v| v.parse().ok()).unwrap_or(5.0));
                Ok(())
            }
            // `buffers held|mark|marked [<MiB>]`: how much of the engine's largest buffers is ever used (`render::buffers::held`).
            "buffers" => {
                let what = parts.next().unwrap_or("held").to_string();
                let least = parts.next().and_then(|v| v.parse().ok()).unwrap_or(8);
                let _ = std::thread::Builder::new().name("buffers-held".into()).spawn(move || render::buffers::held(&what, least));
                Ok(())
            }
            // `memory [<name>]`: where the card's memory goes now, in one line.
            "memory" => {
                let used = render::gpu().map(|g| (g.memory_share().map_or(0, |m| m.0 >> 20), g.memory_told())).unwrap_or_default();
                let pieces = render::space().map_or((0, 0), |s| s.pieces());
                info!("memory {}: {} MiB of the card's: {}; of the frames' blocks {} MiB in use, {} at the most; the PC has {} MiB of its own memory left, {} as the game began", parts.next().unwrap_or("now"), used.0, used.1, pieces.0 >> 20, pieces.1 >> 20, render::pc_left().0, render::pc_left().1);
                Ok(())
            }
            // `keep <name> [<frames>] [<x> <y> <z>]`: the renderer's next frames (two) kept in local-data/frames/<name>,
            // to be drawn again without the game (`render::keep_frames`); with a place, once the camera is put there from elsewhere (the shots of a cutscene).
            "keep" => {
                let name: String = parts.next().unwrap_or("frame").chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').collect();
                let flips = parts.next().and_then(|v| v.parse().ok()).unwrap_or(2);
                let at: Vec<f32> = parts.filter_map(|v| v.parse().ok()).collect();
                render::keep_frames(&name, flips, <[f32; 3]>::try_from(at).ok());
                Ok(())
            }
            // `rest <name> <seconds>`: how many bodies of the physics are awake meanwhile; `rest on|off`: ours, or as the game does it (`rest`).
            "rest" => {
                match (parts.next(), parts.next().and_then(|v| v.parse().ok())) {
                    (Some(name), Some(s)) => crate::rest::tell(name, s),
                    (v, _) => crate::rest::OFF.store(v == Some("off"), std::sync::atomic::Ordering::Relaxed),
                }
                Ok(())
            }
            // `background <0|1|2>`: the window counts as in the background (1), in front (2), or as it is; `background mute|pause <0|1>`: the player's settings.
            "background" => {
                use std::sync::atomic::Ordering::Relaxed;
                let (what, on) = (parts.next().unwrap_or(""), parts.next() == Some("1"));
                match what {
                    "mute" => crate::background::MUTE.store(on, Relaxed),
                    "pause" => crate::background::PAUSE.store(on, Relaxed),
                    n => crate::background::SAID.store(n.parse().unwrap_or(0), Relaxed),
                }
                Ok(())
            }
            // `loadinglimit <0|1>`: 1 the frame limit holds while a place loads, to compare (`loading`).
            "loadinglimit" => {
                crate::loading::KEEP.store(parts.next() == Some("1"), std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            // `cloth <name> <seconds>`: how every cloth moves, `cloth on|off` the console's steps or one a frame, `cloth film <name> <seconds>` every point (`cloth::command`).
            "cloth" => crate::cloth::command(&parts.collect::<Vec<_>>()),
            // `betweenwithout <what>+<what>` (nothing: all of it): what the pictures between leave as the frame has it, to find where a fault comes from.
            "betweenwithout" => {
                render::between::leave_out(parts.next().unwrap_or(""));
                Ok(())
            }
            // `formats 1|0`: the vertex programs made for the formats of a draw's buffers, or the general ones.
            "formats" => {
                render::formats(parts.next() != Some("0"));
                Ok(())
            }
            "picturewatch" => {
                // `picturewatch 1|0`: the renderer's watch over its own pictures (`render::watching`).
                render::watching::set(parts.next() != Some("0"));
                Ok(())
            }
            // `burst <name> <count> [<width>]`: the next frames the window shows, each a picture (its own size, or so wide).
            "burst" => {
                let name: String = parts.next().unwrap_or("burst").chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').collect();
                let count = parts.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(30);
                render::present::burst(name, count.clamp(1, 3600), parts.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0));
                Ok(())
            }
            "breaklog" => {
                let n = parts.next().and_then(|v| v.parse().ok()).unwrap_or(1000);
                exception::BREAK_VERBOSE.store(n, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "loglevel" => {
                let (lvl, hle) = match parts.next().unwrap_or("") {
                    "trace" => (log::Level::Debug, true),
                    "debug" => (log::Level::Debug, false),
                    "info" => (log::Level::Info, false),
                    other => {
                        warn!("control: unknown log level '{other}'");
                        (log::Level::Info, false)
                    }
                };
                log::LEVEL.store(lvl as u8, std::sync::atomic::Ordering::Relaxed);
                log::TRACE_HLE.store(hle, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "ime" => {
                // Text for a pending system IME dialog (e.g. the character name).
                let text = line.trim_start().strip_prefix("ime").unwrap_or("").trim().to_string();
                *hle::libs::ime_dialog::CONTROL_TEXT.lock() = Some(text);
                Ok(())
            }
            "find" => {
                // Debug: `find <hex u64>` or `find <hex lo>-<hex hi>`: readable
                // guest memory holding the value (or a value in [lo, hi)) at an
                // 8-byte aligned address (first 64 hits; ranges list the values).
                let hex = |s: &str| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
                let arg = parts.next().unwrap_or("");
                let range = match arg.split_once('-') {
                    Some((lo, hi)) => hex(lo).zip(hex(hi)),
                    None => hex(arg).map(|v| (v, v + 1)),
                };
                match range {
                    Some((vlo, vhi)) => {
                        let spans: Vec<(u64, u64, String)> = mem::MEM.lock().vmas.values().filter(|m| m.searched()).map(|m| (m.start, m.end(), m.name.clone())).collect();
                        let mut hits = Vec::new();
                        let t0 = Instant::now();
                        for (lo, hi, name) in &spans {
                            let mut a = (*lo + 7) & !7;
                            while a + 8 <= *hi && hits.len() < 64 {
                                let v = unsafe { *(a as *const u64) };
                                if (vlo..vhi).contains(&v) {
                                    hits.push(if vhi - vlo > 1 { format!("{a:#x} ({name}) = {v:#x}") } else { format!("{a:#x} ({name})") });
                                }
                                a += 8;
                            }
                        }
                        info!("find {arg}: {} hit(s) in {} mappings ({} ms): {}", hits.len(), spans.len(), t0.elapsed().as_millis(), hits.join(", "));
                        Ok(())
                    }
                    None => Err("usage: find <hex u64> | <hex lo>-<hex hi>".into()),
                }
            }
            "fmat" => fmat(),
            "note" => {
                // A marker in the log for scripted runs.
                info!("control: note {}", parts.by_ref().collect::<Vec<_>>().join(" "));
                Ok(())
            }
            "camdump" => {
                // Debug (`DS_CAMDEBUG=1`): the camera rigs' controllers' fields.
                info!("camdump:
{}", camhook::dump());
                Ok(())
            }
            "cam" => {
                // Debug: the gameplay camera's controllers (`camhook`) and,
                // with DS_CAMDEBUG=1, its rigs.
                info!("cam: {}", camhook::describe());
                Ok(())
            }
            "wshot" => {
                // The next presented frame as the window shows it
                // (`window-<n>.png` in the run directory).
                static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                render::present::burst(format!("window-{}", N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)), 1, 0);
                Ok(())
            }
            // `deaf`: as if the graphics driver never answered again (once no frame comes, `DS_SIM_HANG_AT`).
            "deaf" => {
                render::DEAF.store(true, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "window" => {
                // `window fullscreen|windowed|toggle`: what Alt+Enter does;
                // `window size <w>x<h>`: the windowed window's client size.
                let size = |v: &str| v.split_once('x').and_then(|(w, h)| Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?))).filter(|&(w, h)| (160..=16384).contains(&w) && (90..=16384).contains(&h));
                match (parts.next(), parts.next()) {
                    (Some("fullscreen"), _) => Ok(host::window::set_fullscreen(Some(true))),
                    (Some("windowed"), _) => Ok(host::window::set_fullscreen(Some(false))),
                    (Some("toggle"), _) => Ok(host::window::set_fullscreen(None)),
                    (Some("exclusive"), _) => Ok(host::window::set_window_mode(2)),
                    // `window background` / `window foreground`: what Alt+Tab away and back does
                    // (the window's own activation messages).
                    (Some("background"), _) => Ok(host::window::simulate_activation(false)),
                    (Some("foreground"), _) => Ok(host::window::simulate_activation(true)),
                    // `window hand`: what the mouse is for now.
                    (Some("hand"), _) => {
                        info!("the mouse: {}", host::window::whose_hand());
                        Ok(())
                    }
                    // `window displaychange`: what a monitor's mode change sends the window.
                    (Some("displaychange"), _) => Ok(host::window::simulate_display_change()),
                    (Some("size"), Some(v)) if size(v).is_some() => {
                        let (w, h) = size(v).unwrap();
                        host::window::set_client_size(w, h);
                        Ok(())
                    }
                    _ => Err("usage: window fullscreen|exclusive|windowed|toggle|background|foreground | window size <w>x<h>".into()),
                }
            }
            "fscan" => {
                // Debug (finding a value the title keeps, e.g. the camera's
                // angles): `fscan start` hashes the pages of the title's
                // flexible memory; `fscan changed` keeps the pages that changed
                // since (intersected with earlier ones), `fscan same` drops the
                // pages that changed and copies the rest once few remain;
                // `fscan floats [+|-|=|*]` lists the copied pages' f32 values
                // that rose, fell, stayed or changed since the copy (keeping
                // those as the candidates, first 48 listed) and copies again.
                fscan(parts.next().unwrap_or(""), parts.next().unwrap_or("*"))
            }
            "find32" => {
                // Debug: `find32 <hex u32>` or `find32 <hex lo>-<hex hi>`: readable
                // guest memory holding the 32-bit value (or one in [lo, hi)) at a
                // 4-byte aligned address (first 64 hits, with the value as f32).
                let hex = |s: &str| u32::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
                let arg = parts.next().unwrap_or("");
                let range = match arg.split_once('-') {
                    Some((lo, hi)) => hex(lo).zip(hex(hi)),
                    None => hex(arg).map(|v| (v, v.saturating_add(1))),
                };
                match range {
                    Some((vlo, vhi)) => {
                        let spans: Vec<(u64, u64, String)> = mem::MEM.lock().vmas.values().filter(|m| m.searched()).map(|m| (m.start, m.end(), m.name.clone())).collect();
                        let mut hits = Vec::new();
                        let t0 = Instant::now();
                        for (lo, hi, name) in &spans {
                            let mut a = (*lo + 3) & !3;
                            while a + 4 <= *hi && hits.len() < 64 {
                                let v = unsafe { *(a as *const u32) };
                                if (vlo..vhi).contains(&v) {
                                    hits.push(format!("{a:#x} ({name}) = {v:#x} ({})", f32::from_bits(v)));
                                }
                                a += 4;
                            }
                        }
                        info!("find32 {arg}: {} hit(s) in {} mappings ({} ms): {}", hits.len(), spans.len(), t0.elapsed().as_millis(), hits.join(", "));
                        Ok(())
                    }
                    None => Err("usage: find32 <hex u32> | <hex lo>-<hex hi>".into()),
                }
            }
            "stick" => {
                // Diagnosis: `stick l|r <x> <y> [ms]`: holds a stick at a tilt
                // (-128..127 from the centre, y down; default 1000 ms).
                let side = parts.next();
                let x = parts.next().and_then(|v| v.parse::<i32>().ok());
                let y = parts.next().and_then(|v| v.parse::<i32>().ok());
                let ms = parts.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(1000);
                match (side, x, y) {
                    (Some(sd @ ("l" | "r")), Some(x), Some(y)) => {
                        input::hold_stick(sd == "r", x, y, Duration::from_millis(ms));
                        Ok(())
                    }
                    _ => Err("usage: stick l|r <x> <y> [ms]".into()),
                }
            }
            "poke" => {
                // Experiment: `poke <hex address> <hex u64> [<hex mask>]`: writes
                // (old & !mask) | (value & mask) to the 8-byte aligned guest
                // address (mask: all bits by default); logs old and new values.
                let hex = |s: Option<&str>| s.and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok());
                match (hex(parts.next()), hex(parts.next())) {
                    (Some(a), Some(v)) if a % 8 == 0 && mem::readable(a, 8) => {
                        let mask = hex(parts.next()).unwrap_or(u64::MAX);
                        let p = a as *mut u64;
                        let old = unsafe { p.read_volatile() };
                        let new = (old & !mask) | (v & mask);
                        unsafe { p.write_volatile(new) };
                        info!("control: poke {a:#x}: {old:#018x} -> {new:#018x}");
                        Ok(())
                    }
                    _ => Err("usage: poke <hex 8-byte aligned address> <hex u64> [<hex mask>]".into()),
                }
            }
            "findstr" => {
                // Debug: `findstr <text>`: readable guest memory holding the
                // ASCII text (first 64 hits; the rest of the line is the text).
                let text = line.trim_start().strip_prefix("findstr").unwrap_or("").trim();
                if text.is_empty() {
                    Err("usage: findstr <text>".into())
                } else {
                    let needle = text.as_bytes();
                    let spans: Vec<(u64, u64, String)> = mem::MEM.lock().vmas.values().filter(|m| m.searched()).map(|m| (m.start, m.end(), m.name.clone())).collect();
                    let mut hits = Vec::new();
                    let t0 = Instant::now();
                    for (lo, hi, name) in &spans {
                        if hits.len() >= 64 || hi - lo < needle.len() as u64 {
                            continue;
                        }
                        let hay = unsafe { std::slice::from_raw_parts(*lo as *const u8, (hi - lo) as usize) };
                        let mut i = 0;
                        while let Some(k) = hay[i..].windows(needle.len()).position(|w| w == needle) {
                            hits.push(format!("{:#x} ({name})", lo + (i + k) as u64));
                            i += k + 1;
                            if hits.len() >= 64 {
                                break;
                            }
                        }
                    }
                    info!("findstr {text}: {} hit(s) in {} mappings ({} ms): {}", hits.len(), spans.len(), t0.elapsed().as_millis(), hits.join(", "));
                    Ok(())
                }
            }
            "key" => {
                // Diagnosis: `key <input> [ms]` holds a key or mouse button of
                // the keyboard and mouse layout (default 200 ms).
                let name = parts.next().unwrap_or("");
                let ms = parts.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(200);
                input::inject_hold(name, Duration::from_millis(ms))
            }
            "mousemove" => {
                // Diagnosis: `mousemove <dx/s> <dy/s> <ms>` steady mouse motion (counts a second)
                // fed at every vblank, as a polled mouse delivers it.
                let dx = parts.next().and_then(|v| v.parse::<f64>().ok());
                let dy = parts.next().and_then(|v| v.parse::<f64>().ok());
                let ms = parts.next().and_then(|v| v.parse::<u64>().ok());
                match (dx, dy, ms) {
                    (Some(dx), Some(dy), Some(ms)) => {
                        input::inject_motion_for(dx, dy, std::time::Duration::from_millis(ms));
                        Ok(())
                    }
                    _ => Err("usage: mousemove <dx/s> <dy/s> <ms>".into()),
                }
            }
            // `turn on|off`, `turn ahead <ms>`: whether the view has the newest movement of the mouse, and for how long the hand is taken to go on (`turn`).
            "turn" => crate::turn::command(parts.next(), parts.next()),
            // `eyes on`, `eyes off <name>`: where each picture shown looks, and where the mouse was (`render::eyes`; tools/hand.py).
            "eyes" => render::eyes::command(parts.next(), parts.next()),
            // `hand <seconds>`: the mouse as a hand moves it, quickly and unevenly (`capture on` first).
            "hand" => {
                input::inject_hand(std::time::Duration::from_secs_f64(parts.next().and_then(|v| v.parse().ok()).unwrap_or(3.0)));
                Ok(())
            }
            "mouse" => {
                // Diagnosis: `mouse <dx> <dy>` mouse motion in counts.
                let dx = parts.next().and_then(|v| v.parse::<i64>().ok());
                let dy = parts.next().and_then(|v| v.parse::<i64>().ok());
                match (dx, dy) {
                    (Some(dx), Some(dy)) => {
                        input::inject_motion(dx, dy, 0);
                        Ok(())
                    }
                    _ => Err("usage: mouse <dx> <dy>".into()),
                }
            }
            "wheel" => {
                // Diagnosis: `wheel <notches>` (up positive).
                match parts.next().and_then(|v| v.parse::<i32>().ok()) {
                    Some(n) => {
                        input::inject_motion(0, 0, n);
                        Ok(())
                    }
                    None => Err("usage: wheel <notches>".into()),
                }
            }
            "capture" if matches!(parts.clone().next(), Some("on" | "off")) => {
                // Diagnosis: `capture on|off`: mouse input counts as if the
                // window had captured the cursor (headless runs). Any other
                // `capture` is a frame capture (below).
                let on = parts.next() == Some("on");
                host::window::CAPTURE_TEST.store(on, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "watch" => {
                // Debug: `watch <slot 0-3> <hex address> [w|rw] [1|2|4|8] [all|guest]`
                // or `watch <slot> off`: hardware watchpoint on every
                // registered thread (writes: all threads by default; rw:
                // guest threads by default). Hits are logged (`watch N ...`).
                // (The address as `debug_addr` reads it: a pointer chain from the executable too.)
                let slot = parts.next().and_then(|v| v.parse::<usize>().ok()).filter(|&s| s < 4);
                let arg = parts.next().unwrap_or("");
                let addr = if arg == "off" { Some(0) } else { debug_addr(arg).ok() };
                let (mut rw, mut len, mut guest) = (1u32, 8u32, None::<bool>);
                for o in parts.by_ref() {
                    match o {
                        "w" => rw = 1,
                        "rw" => rw = 3,
                        "1" | "2" | "4" | "8" => len = o.parse().unwrap(),
                        "all" => guest = Some(false),
                        "guest" => guest = Some(true),
                        _ => {}
                    }
                }
                match (slot, addr) {
                    (Some(s), Some(a)) => {
                        let guest_only = guest.unwrap_or(rw == 3);
                        let n = exception::set_watch(s, a, rw, len, guest_only);
                        info!("control: watch {s} {a:#x} {} len {len}{}: {n} thread(s) armed", if rw == 3 { "rw" } else { "w" }, if guest_only { " (guest threads)" } else { "" });
                        Ok(())
                    }
                    _ => Err("usage: watch <slot 0-3> <hex address>|off [w|rw] [1|2|4|8] [all|guest]".into()),
                }
            }
            "textreset" => {
                exception::text_reset();
                Ok(())
            }
            // `profile reset|report`: where the game's threads spend their time (`DS_PROFILE_GUEST=1`, `guestprof`).
            "profile" => match parts.next() {
                Some("reset") => {
                    guestprof::reset();
                    Ok(())
                }
                Some("report") => {
                    info!("profile at flip {flip}:\n{}", guestprof::report());
                    Ok(())
                }
                _ => Err("usage: profile reset|report".into()),
            },
            "stacks" => {
                // (Ours first: the native renderer's threads among them, which no guest wait
                // record names.)
                info!("our threads:\n{}guest thread stacks:\n{}", host_thread_stacks(), thread_summary_ex(true));
                Ok(())
            }
            "status" => {
                info!("status at flip {flip}:\n{}", thread_summary());
                Ok(())
            }
            "waits" => {
                // `DS_WAIT_CENSUS=1`: the title's waits since the last report.
                info!("waits at flip {flip}:\n{}", hle::waitcensus::report());
                Ok(())
            }
            "iostat" => {
                info!("file traffic at flip {flip}:\n{}", hle::iostat::status());
                Ok(())
            }
            "audio" => {
                // `audio capture <seconds>`: the mix as played, to
                // `<run dir>/audio-<n>.wav`.
                match (parts.next(), parts.next().and_then(|s| s.parse::<f64>().ok())) {
                    (Some("capture"), Some(s)) if s > 0.0 && s <= 600.0 => audio::start_capture(s),
                    // `audio split <seconds>`: each AudioOut2 port group's mix to its own file.
                    (Some("split"), Some(s)) if s > 0.0 && s <= 120.0 => hle::libs::audio2::start_split(s),
                    // `audio ports <seconds>`: each AudioOut port's buffers as the title wrote them.
                    (Some("ports"), Some(s)) if s > 0.0 && s <= 300.0 => hle::libs::devices::start_raw_capture(s),
                    _ => Err("usage: audio capture <seconds 0-600> | audio split <seconds 0-120> | audio ports <seconds 0-300>".into()),
                }
            }
            "frametimes" => {
                // Intervals between presented flips since the last
                // `frametimes` (`host::pacing`).
                info!("frame times at flip {flip}: {}", host::pacing::report_and_reset());
                Ok(())
            }
            "peek" => {
                // Debug: `peek <address> [<hex length up to 0x100>]`: logs the bytes at the
                // address (`debug_addr`: hex, `eboot+<hex>`, `,<hex>` pointer steps).
                let spec = parts.next().unwrap_or("");
                let n = parts.next().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(8).clamp(1, 0x100);
                match debug_addr(spec) {
                    Ok(a) if mem::readable(a, n) || mem::os_readable(a, n) => {
                        let bytes = unsafe { std::slice::from_raw_parts(a as *const u8, n as usize) };
                        let hex: Vec<String> = bytes.iter().map(|b| format!("{b:02x}")).collect();
                        info!("control: peek {spec} = {a:#x}: {}", hex.join(" "));
                        Ok(())
                    }
                    Ok(a) => Err(format!("{a:#x}+{n:#x} is not readable memory")),
                    Err(e) => Err(format!("usage: peek <hex address | eboot+<hex>>[,<hex step>...] [<hex length>]: {e}")),
                }
            }
            "mem" => {
                // Debug: `mem <hex address> <hex length>` writes guest memory
                // to mem-<address>.bin in the run directory.
                let hex = |s: Option<&str>| s.and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok());
                match (hex(parts.next()), hex(parts.next())) {
                    (Some(a), Some(n)) if n > 0 && n <= 256 << 20 => {
                        // Guest memory GPU work may read, or any readable process
                        // memory (the title's heap objects live outside those ranges).
                        if !mem::readable(a, n) && !mem::os_readable(a, n) {
                            Err(format!("{a:#x}+{n:#x} is not readable memory"))
                        } else if let Some(dir) = RUN_DIR.get() {
                            let bytes = unsafe { std::slice::from_raw_parts(a as *const u8, n as usize) };
                            std::fs::write(dir.join(format!("mem-{a:x}.bin")), bytes).map_err(|e| e.to_string())
                        } else {
                            Err("no run directory".into())
                        }
                    }
                    _ => Err("usage: mem <hex address> <hex length up to 0x10000000>".into()),
                }
            }
            "viewdump" => {
                // `viewdump <n>`: the main camera's view object for the next n title frames,
                // written to the run folder (diagnosis).
                let n = parts.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(4);
                jitter::camdump(n);
                Ok(())
            }
            "wsinfo" | "wstrim" => {
                // Diagnosis: `wsinfo` logs the process's working set, private bytes and page
                // faults; `wstrim` empties the working set first (what play touches again in a
                // while is its hot set: the RAM it needs to run without paging).
                use windows_sys::Win32::System::ProcessStatus::{EmptyWorkingSet, GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX};
                use windows_sys::Win32::System::Threading::GetCurrentProcess;
                let info = || {
                    let mut c: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
                    c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
                    unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut c as *mut PROCESS_MEMORY_COUNTERS_EX as *mut PROCESS_MEMORY_COUNTERS, c.cb) };
                    format!("working set {} MiB (peak {}), private {} MiB, page faults {}", c.WorkingSetSize >> 20, c.PeakWorkingSetSize >> 20, c.PrivateUsage >> 20, c.PageFaultCount)
                };
                if cmd == "wstrim" {
                    info!("wstrim: before: {}", info());
                    let t = Instant::now();
                    unsafe { EmptyWorkingSet(GetCurrentProcess()) };
                    info!("wstrim: emptied in {:.0} ms: {}", t.elapsed().as_secs_f64() * 1000.0, info());
                } else {
                    info!("wsinfo: {}", info());
                }
                Ok(())
            }
            "pcstate" => {
                // Tests: every PC setting's stored value beside what is in effect, and the
                // title's console variables (settings tests: an effect, and the same after a
                // restart).
                pcsettings::state_report();
                Ok(())
            }
            // `jobtrace <ms> <name>`: every job of the engine's workers for so long (`jobtrace`; its ends only with DS_JOB_TRACE=1).
            "jobtrace" => {
                let ms = parts.next().and_then(|v| v.parse().ok()).unwrap_or(120u64).min(2000);
                crate::jobtrace::begin(ms, parts.next().unwrap_or("x"));
                Ok(())
            }
            // `jobsample <seconds> <name> [<threads>]`: where the engine's jobs spend their time, or our own threads whose names begin so (`jobsample`).
            "jobsample" => {
                let s = parts.next().and_then(|v| v.parse().ok()).unwrap_or(5u64).min(60);
                let name = parts.next().unwrap_or("x").to_string();
                crate::jobsample::begin(s, &name, parts.next().unwrap_or(""));
                Ok(())
            }
            // `soundlate <ms>`: every piece of sound that comes so long after the last one is said in the log.
            "soundlate" => {
                crate::hle::libs::audio2::LATE_MS.store(parts.next().and_then(|v| v.parse().ok()).unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            // `uiscan <0|1>`: the menus' nodes are looked for in the game's memory or not (`uistate`), to compare.
            "uiscan" => {
                crate::uistate::SCANS.store(parts.next() != Some("0"), std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            // `windowtry <n>`: the window's images made anew in another way (`gpu::WINDOW_TRY`), to compare.
            "windowtry" => {
                gpulayer::WINDOW_TRY.store(parts.next().and_then(|v| v.parse().ok()).unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
                host::window::RESIZED.store(true, std::sync::atomic::Ordering::SeqCst);
                Ok(())
            }
            // `masks <0|1>`: the static world's masks worked out by the card or here (`render::statics`), to compare.
            "masks" => {
                render::statics::choose(parts.next() != Some("0"));
                Ok(())
            }
            // `registers <0|1|check>`: the library's lists of registers as they were, or straight into the renderer's list of commands (`render::registers`), to compare.
            "registers" => {
                render::registers::choose(parts.next().unwrap_or("1"));
                Ok(())
            }
            // `spans <pieces> <name>`: when the card worked on what, piece by piece, to spans-<name>.txt in the run's folder (`agc::build::TRACE`; scripts/newr/spans.py).
            "spans" => {
                let n = parts.next().and_then(|v| v.parse().ok()).unwrap_or(400u32).max(1);
                let name = parts.next().unwrap_or("x").to_string();
                if let Some(d) = RUN_DIR.get() {
                    gpulayer::TELL_WAITS.store(true, std::sync::atomic::Ordering::Relaxed);
                    *agc::build::TRACE.lock() = Some((n, d.join(format!("spans-{name}.txt")), String::new()));
                    agc::build::STEPS.store(parts.next() == Some("steps"), std::sync::atomic::Ordering::Relaxed);
                }
                Ok(())
            }
            // `diary`: whose every address of the card's is just now, by the driver's word (lost.txt; `DS_RENDER_MARKS=1`), and our own buffers (buffers.txt).
            "diary" => {
                if let (Some(d), Some(g)) = (RUN_DIR.get(), render::gpu()) {
                    g.write_diary(&d.join("buffers.txt"));
                }
                Ok(())
            }
            // `slices`: which slices of the large arrays hold anything (`render::present::slices`).
            "slices" => {
                let _ = std::thread::Builder::new().name("slices".into()).spawn(|| render::present::slices().inspect_err(|e| crate::warn!("render: slices: {e}")));
                Ok(())
            }
            // `shows <0|1|2>`: frames go to the window by the card's first queue (1), by the window's own (0), or by how busy the card is (2, as usual), to compare within one run.
            "shows" => {
                render::SHOWN.store(parts.next().and_then(|v| v.parse().ok()).unwrap_or(2), std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            // `pushes [<name>]`: what the graphics driver wrote for the card, as it stands now (`render::lost::pushes`).
            "pushes" => {
                let name = parts.next().unwrap_or("x").to_string();
                #[cfg(windows)]
                let _ = std::thread::Builder::new().name("pushes".into()).spawn(move || RUN_DIR.get().map(|d| render::lost::pushes(d, &name)));
                Ok(())
            }
            // `work [<name>]`: what the renderer did beside the drawing since the last time it was asked (`gpu::Gpu::told_work`).
            "work" => {
                info!("work {}: {}; {}; {}", parts.next().unwrap_or("now"), render::gpu().map_or(String::new(), |g| g.told_work()), render::present::lacked(), render::space().map_or(String::new(), |s| s.told_looks()));
                Ok(())
            }
            // `cores <game> <port>`: which places of the processor the game's threads and the port's go to (`host::cpus`), nothing: as usual.
            "cores" => host::cpus::settle(&parts.collect::<Vec<_>>().join(" ")),
            "tune" => {
                // Measurements: `tune <switch> <value>` (`host::tune`)
                // changes a value for the rest of the run.
                match (parts.next(), parts.next().and_then(|v| v.parse::<u64>().ok())) {
                    (Some(name), Some(v)) if host::tune::set(name, v) => {
                        info!("control: tune {name} = {v} at flip {}", host::FRAMES.load(std::sync::atomic::Ordering::Relaxed));
                        if name == "power_optout" {
                            thread::apply_power_optout(v != 0);
                        }
                        Ok(())
                    }
                    _ => Err("usage: tune <switch> <value> (see host::tune)".into()),
                }
            }
            // `aprs <n>`: how many of the game's files' parts are read at once in each priority (1: one after the other, as until 2026-12-26).
            "aprs" => {
                hle::libs::ampr::AT_ONCE.store(parts.next().and_then(|v| v.parse().ok()).unwrap_or(8), std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            // `areas [<seconds>]`: the game's memory by the areas' names, mapped and in the PC's memory; with a time, what of it is touched meanwhile.
            "areas" => {
                let after = parts.next().and_then(|v| v.parse().ok());
                let _ = std::thread::Builder::new().name("areas".into()).spawn(move || info!("{}; {}", mem::areas(after), mem::commit_census()));
                Ok(())
            }
            // `needs <name>`: which of the game's memory the card came to since the last time (`render::needs`, with DS_RENDER_NEEDS=1).
            "needs" => {
                let name = parts.next().unwrap_or("x").to_string();
                let _ = std::thread::Builder::new().name("needs".into()).spawn(move || render::needs::tell(&name));
                Ok(())
            }
            // `hostheap`: what holds the memory of our own heap, with DS_HOST_HEAP (`heapcount`).
            "hostheap" => {
                crate::heapcount::report();
                Ok(())
            }
            // `heapwho [<seconds>]`: who in the game holds its memory, with DS_GAME_HEAP (`heapwho`).
            "heapwho" => {
                let after = parts.next().and_then(|v| v.parse().ok());
                let _ = std::thread::Builder::new().name("heapwho".into()).spawn(move || crate::heapwho::report(after));
                Ok(())
            }
            "vmas" => {
                // Debug: guest address space layout.
                let m = crate::mem::MEM.lock();
                let mut s = format!("{} guest mappings:", m.vmas.len());
                for v in m.vmas.values() {
                    s.push_str(&format!("\n  {:#014x}-{:#014x} {:>10} KiB {:?} prot {:#x} phys {:#x} '{}'", v.start, v.end(), v.size >> 10, v.kind, v.prot, v.phys, v.name));
                }
                drop(m);
                info!("{s}");
                Ok(())
            }
            // `devicelost`: the card taken as lost, the game ends as on a real loss.
            "devicelost" => {
                warn!("devicelost: the graphics device taken as lost (test)");
                if let Some(f) = gpulayer::ON_LOST.get() {
                    f();
                }
                Ok(())
            }
            "quit" => {
                info!("control: quit at flip {flip}");
                shutdown(0);
            }
            _ => Err(format!("unknown command '{cmd}'")),
        };
        match result {
            Ok(()) => info!("control: '{line}' at flip {flip}"),
            Err(e) => warn!("control: '{line}': {e}"),
        }
    }
}

/// Control lines asked for by the title's developer automation (a guest
/// print of `dsport-control: <line>`, `hle::kernel::fs`), run before the
/// control file's next lines (tools/devscript.sh scripts pressing buttons at
/// their own points, e.g. at a boss's fog door).
pub static INJECTED: parking_lot::Mutex<Vec<String>> = parking_lot::Mutex::new(Vec::new());
/// Such a line from elsewhere in the port.
pub fn later(line: String) {
    INJECTED.lock().push(line);
}

/// `fscan` state: page hashes, candidate pages, their copies, candidate
/// float addresses.
#[derive(Default)]
struct FScan {
    pages: Vec<(u64, u64)>,
    cand: Option<Vec<u64>>,
    copy: std::collections::BTreeMap<u64, Vec<u8>>,
    floats: Option<Vec<u64>>,
}

static FSCAN: parking_lot::Mutex<Option<FScan>> = parking_lot::Mutex::new(None);
/// Candidate pages copied for `fscan floats` (64 MiB) at most.
const FSCAN_COPY_PAGES: usize = 16384;

/// An address for the debug commands (`peek`, `watch`): hex, or `eboot+<hex>` (the main
/// executable's load address plus an offset), then `,<hex>` steps that each read the 8 bytes at
/// the address so far and add the offset: `eboot+330ccb0,720,e8` is a field of an object a field
/// of the object a global points to points to.
fn debug_addr(spec: &str) -> Result<u64, String> {
    let hex = |s: &str| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).map_err(|_| format!("{s}: not hex"));
    let mut steps = spec.split(',');
    let first = steps.next().unwrap_or("");
    let mut a = match first.strip_prefix("eboot+") {
        Some(o) => pcsettings::convar::base().checked_add(hex(o)?).filter(|_| pcsettings::convar::base() != 0).ok_or("the executable's address is not known yet")?,
        None => hex(first)?,
    };
    for s in steps {
        if !(mem::readable(a, 8) || mem::os_readable(a, 8)) {
            return Err(format!("{a:#x} is not readable"));
        }
        a = unsafe { (a as *const u64).read_unaligned() }.wrapping_add(hex(s)?);
    }
    Ok(a)
}

fn page_hash(a: u64) -> u64 {
    let p = a as *const u64;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for i in 0..512 {
        h = (h ^ unsafe { p.add(i).read_volatile() }).wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// Debug (finding the gameplay camera's frame): 4x4 f32 matrices in the
/// title's flexible memory whose upper 3x3 is a rotation about the vertical
/// axis only (rows [c 0 s] [0 1 0] [-s 0 c], 16 bytes apart, c*c + s*s = 1,
/// not the identity); logs each with c, s and its fourth row (translation),
/// at most 64.
fn fmat() -> Result<(), String> {
    let t0 = Instant::now();
    let spans: Vec<(u64, u64)> = mem::MEM.lock().vmas.values().filter(|m| m.kind == mem::VmaKind::Flexible && m.prot & 3 == 3).map(|m| (m.start, m.end())).collect();
    let rd = |a: u64| f32::from_bits(unsafe { (a as *const u32).read_volatile() });
    let near = |a: f32, b: f32| (a - b).abs() < 1e-4;
    let mut found: Vec<String> = Vec::new();
    let mut n = 0usize;
    for (lo, hi) in spans {
        let mut a = lo.next_multiple_of(16);
        while a + 64 <= hi {
            let (c, s) = (rd(a), rd(a + 8));
            if c.is_finite() && s.is_finite() && c.abs() <= 1.0 && s.abs() > 1e-3 && near(c * c + s * s, 1.0) && near(rd(a + 0x28), c) && near(rd(a + 0x20), -s) && near(rd(a + 0x14), 1.0) && near(rd(a + 4), 0.0) && near(rd(a + 0x10), 0.0) && near(rd(a + 0x18), 0.0) && near(rd(a + 0x24), 0.0) {
                n += 1;
                if found.len() < 64 {
                    found.push(format!("{a:#x} c {c:.5} s {s:.5} t ({:.3}, {:.3}, {:.3})", rd(a + 0x30), rd(a + 0x34), rd(a + 0x38)));
                }
            }
            a += 16;
        }
    }
    info!("fmat: {n} yaw matrices ({} ms): {}", t0.elapsed().as_millis(), found.join("; "));
    Ok(())
}

fn fscan(cmd: &str, arg: &str) -> Result<(), String> {
    let t0 = Instant::now();
    let mut g = FSCAN.lock();
    if cmd == "start" {
        let spans: Vec<(u64, u64)> = mem::MEM.lock().vmas.values().filter(|m| m.kind == mem::VmaKind::Flexible && m.prot & 3 == 3).map(|m| (m.start, m.end())).collect();
        let mut st = FScan::default();
        for (lo, hi) in spans {
            let mut a = lo;
            while a + 4096 <= hi {
                st.pages.push((a, page_hash(a)));
                a += 4096;
            }
        }
        info!("fscan start: {} pages ({} ms)", st.pages.len(), t0.elapsed().as_millis());
        *g = Some(st);
        return Ok(());
    }
    let st = g.as_mut().ok_or("fscan start first")?;
    match cmd {
        "changed" | "same" => {
            let mut changed = std::collections::HashSet::new();
            for (a, h) in st.pages.iter_mut() {
                let n = page_hash(*a);
                if n != *h {
                    changed.insert(*a);
                    *h = n;
                }
            }
            let prev = st.cand.take().unwrap_or_else(|| st.pages.iter().map(|p| p.0).collect());
            let next: Vec<u64> = prev.into_iter().filter(|a| changed.contains(a) == (cmd == "changed")).collect();
            if next.len() <= FSCAN_COPY_PAGES {
                st.copy = next.iter().map(|&a| (a, unsafe { std::slice::from_raw_parts(a as *const u8, 4096) }.to_vec())).collect();
            }
            let listed = if next.len() <= 16 { format!(": {}", next.iter().map(|a| format!("{a:#x}")).collect::<Vec<_>>().join(" ")) } else { String::new() };
            info!("fscan {cmd}: {} pages changed, {} candidate pages{} ({} ms){listed}", changed.len(), next.len(), if next.len() <= FSCAN_COPY_PAGES { " (copied)" } else { "" }, t0.elapsed().as_millis());
            st.cand = Some(next);
            Ok(())
        }
        "floats" => {
            if st.copy.is_empty() {
                return Err("no copied pages (fscan same first)".into());
            }
            let mut found: Vec<(u64, f32, f32)> = Vec::new();
            for (&a, old) in st.copy.iter_mut() {
                let now = unsafe { std::slice::from_raw_parts(a as *const u8, 4096) };
                for i in (0..4096).step_by(4) {
                    let (o, n) = (f32::from_le_bytes(old[i..i + 4].try_into().unwrap()), f32::from_le_bytes(now[i..i + 4].try_into().unwrap()));
                    let addr = a + i as u64;
                    if let Some(f) = &st.floats {
                        if f.binary_search(&addr).is_err() {
                            continue;
                        }
                    }
                    // Not plausible values: non-finite, huge, or tiny (integers
                    // and pointers read as floats).
                    let odd = |v: f32| !v.is_finite() || v.abs() > 1e5 || (v != 0.0 && v.abs() < 1e-6);
                    if odd(o) || odd(n) {
                        continue;
                    }
                    let keep = match arg {
                        "+" => n > o,
                        "-" => n < o,
                        "=" => n == o,
                        _ => n != o,
                    };
                    if keep {
                        found.push((addr, o, n));
                    }
                }
                old.copy_from_slice(now);
            }
            let list: Vec<String> = found.iter().take(48).map(|(a, o, n)| format!("{a:#x} {o} -> {n}")).collect();
            info!("fscan floats {arg}: {} candidates ({} ms): {}", found.len(), t0.elapsed().as_millis(), list.join(", "));
            st.floats = Some(found.iter().map(|f| f.0).collect());
            Ok(())
        }
        "reset" => {
            st.floats = None;
            info!("fscan reset: float candidates cleared");
            Ok(())
        }
        _ => Err("usage: fscan start|changed|same|floats [+|-|=|*]|reset".into()),
    }
}
