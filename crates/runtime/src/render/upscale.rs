//! DLSS, FSR and XeSS under the full-native renderer: which one the player chose and whether it runs here, what each frame's
//! evaluation is told (`resolve` does the step itself), and what the rest of the port asks about it.
//!
//! **A library that ends the game.** The makers' libraries are the player's own files, loaded into the game: one that isn't signed by its
//! maker is left alone, and a step into one that a start did not come out of is noted (`dsconfig::trials`: a note, there only while the step
//! runs). One such start may have been ended by something else (the power): the next tries again. After two in a row the port goes on without
//! that upscaler, until its files, the driver or the port are others, or the player chooses it again: it stays in the menu's list, which says
//! that it didn't start, and so does the launcher.
//!
//! **A device that can't be made with what they ask for** is made with less, on the same card (`WISHES`): without DLSS first, then without
//! XeSS. FSR asks for nothing and always stays. (Until 0.3.0 all three were gone then, and with another card in the PC that one was taken.)

use crate::render::chosen::Kind;
use parking_lot::Mutex;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::Instant;
use upscale::Method;

const ALL: [(Kind, Method, &str, &[&str]); 3] = [
    (Kind::Dlss, Method::Dlss, "NVIDIA Corporation", &["nvngx_dlss.dll"]),
    (Kind::Fsr, Method::Fsr, "Advanced Micro Devices", &["amd_fidelityfx_loader_vk.dll", "amd_fidelityfx_upscaler_vk.dll"]),
    (Kind::Xess, Method::Xess, "Intel Corporation", &["libxess.dll"]),
];

fn method(k: Kind) -> Method {
    ALL.iter().find(|x| x.0 == k).map_or(Method::Off, |x| x.1)
}

/// Those that can't run here, or stopped (said once each), and why, as far as somebody can do something about it.
static OFF: [AtomicBool; 4] = [const { AtomicBool::new(false) }; 4];
static LACK: Mutex<[Option<Lack>; 4]> = Mutex::new([None; 4]);
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lack {
    /// NVIDIA's own file for DLSS isn't there, on a card that can do it.
    File,
    /// It didn't start, now or in the starts before: chosen again it is tried again.
    Start,
}
/// The device was made with what each of them asks for.
static MADE_FOR: [AtomicBool; 4] = [const { AtomicBool::new(false) }; 4];
/// The device is open: what it takes is known.
static KNOWN: AtomicBool = AtomicBool::new(false);

// --- Trials -------------------------------------------------------------------------------------------------------------------

fn trials() -> dsconfig::trials::Trials {
    dsconfig::trials::Trials::at(crate::render::cache())
}
fn who(m: Method) -> String {
    format!("{m:?}")
}

/// This program is the one started for it alone (`try_alone`): nothing it does counts for the game's own starts.
static ALONE: AtomicBool = AtomicBool::new(false);

/// A step into a maker's library under way.
struct Trial(Method);
impl Drop for Trial {
    fn drop(&mut self) {
        if !ALONE.load(Relaxed) {
            trials().over(&who(self.0));
        }
    }
}
fn trial(m: Method, step: &str) -> Trial {
    if !ALONE.load(Relaxed) {
        trials().begin(&who(m), step);
    }
    Trial(m)
}

/// `--try-dlss`: makes the device with what DLSS asks for as the game would, in a process of its own, and is done. 0: that works here. Else what the addresses were like then is said.
///
/// **Why in a process of its own**: where NVIDIA's driver ends the program in that very call, it ends this one, and not the game's start. Until 2027-01-02 DLSS was left out for good after two such starts, and choosing it again cost the
/// player the next one (GitHub issue 90, an RTX 5080 with driver 617.42).
pub fn try_alone() -> u32 {
    ALONE.store(true, Relaxed);
    let made = crate::render::device(false);
    let ok = made.is_ok() && upscale::refused(Method::Dlss).is_none();
    if !ok {
        println!("{} ({})", upscale::refused(Method::Dlss).or(made.err()).unwrap_or_default(), crate::mem::low_map());
    }
    if ok { dsconfig::exit::FINE } else { dsconfig::exit::OUTSIDE }
}

/// Something spoke against DLSS at an earlier start: it is tried in a process of its own first, twice if need be. Err: why it is left out of this start. What was counted is forgotten once it works there.
fn tried_alone() -> Result<(), String> {
    const MOST: std::time::Duration = std::time::Duration::from_secs(20);
    let begun = std::time::Instant::now();
    let mut why = String::new();
    for k in 0..2 {
        match crate::first_settings::once_more(crate::paths(), "--try-dlss", MOST) {
            Ok(_) => {
                crate::info!("render: NVIDIA DLSS starts here, tried in a process of its own in {:.0} ms ({} of 2)", begun.elapsed().as_secs_f64() * 1e3, k + 1);
                trials().again(&who(Method::Dlss));
                return Ok(());
            }
            Err(e) => {
                crate::warn!("render: NVIDIA DLSS doesn't start in a process of its own: {e}");
                why = e;
            }
        }
    }
    Err(format!("the graphics driver doesn't start it ({})", why.split(" (").next().unwrap_or("").trim()))
}

/// An orderly end: a step under way was not what ended the game.
pub fn leaving() {
    super::generate::leaving();
    for (_, m, ..) in ALL {
        trials().over(&who(m));
    }
}

/// `m` is kept out of the device that is made next, and stands in the lists as one that didn't start.
fn leave_out(k: Kind, m: Method, why: &str) {
    crate::warn!("render: {} is left out: {why}", m.vendor_name());
    upscale::refuse(m, why);
    LACK.lock()[k as usize] = Some(Lack::Start);
    if !ALONE.load(Relaxed) {
        trials().lacks(&who(m), Some(why));
    }
}

/// What decides whether a library behaves: its files, the driver, and how the port uses it.
fn identity(files: &[&str]) -> String {
    let mut l: Vec<String> = files.iter().filter_map(|f| std::fs::metadata(crate::render::chosen::library(f)?).ok().map(|m| format!("{f} {}", m.len()))).collect();
    if let Some(s) = std::env::var_os("SystemRoot") {
        l.extend(crate::render::chosen::file_version(&PathBuf::from(s).join("System32").join("nvapi64.dll")));
    }
    l.push(format!("Regaliant {}", env!("REGALIANT_VERSION")));
    l.join(", ")
}

/// Looks at the libraries before the device is made: what those that are there ask of it. None: none is there.
pub fn wishes() -> Option<&'static dyn gpulayer::Extras> {
    static WISHES: upscale::Wishes = upscale::Wishes { making, less };
    let mut any = false;
    for (k, m, maker, files) in ALL {
        let there = files.iter().map(|f| crate::render::chosen::library(f)).collect::<Option<Vec<_>>>();
        // (NVIDIA's driver says what DLSS needs without NVIDIA's own file too, and whoever fetches that while the game runs has DLSS at once: so such starts are watched as well. Until 0.3.0 they weren't, and
        // a PC whose driver ended there would have ended at every start.)
        if there.is_none() && m != Method::Dlss {
            continue;
        }
        if std::env::var(format!("DS_NATIVE_{}", format!("{m:?}").to_uppercase())).is_ok_and(|v| v.trim() == "0") {
            upscale::refuse(m, "turned off for this run");
            continue;
        }
        // (What the driver does with DLSS is found out where it does no harm.)
        if m == Method::Dlss && !ALONE.load(Relaxed) && trials().doubted(&who(m)) {
            match tried_alone() {
                Ok(()) => {}
                Err(why) => {
                    trials().over(&who(m));
                    leave_out(k, m, &why);
                    continue;
                }
            }
        }
        let (times, step) = if ALONE.load(Relaxed) { (0, String::new()) } else { trials().ended(&who(m), &identity(files)) };
        if times >= 2 {
            leave_out(k, m, &format!("{times} starts in a row ended inside it ({step})"));
            continue;
        }
        if times == 1 {
            crate::warn!("render: the last start ended inside {} ({step}): it is tried once more", m.vendor_name());
        }
        match there.iter().flatten().find_map(|p| crate::render::chosen::check_signature(p, maker).err()) {
            Some(w) => {
                crate::warn!("render: {} is left out: {w}", m.vendor_name());
                upscale::refuse(m, &w);
            }
            None => any |= there.is_some(),
        }
    }
    upscale::set_folders(crate::render::chosen::folders(), crate::render::cache().join("ngx"));
    any.then_some(&WISHES)
}

/// Around the call that makes the device. NVIDIA's driver starts CUDA in it for DLSS and needs room for that below the game's memory (`mem::with_cuda_window`). **Around this one call and nothing else**: what
/// comes before it, Vulkan's own start and the layers other programs put there (RivaTuner's), took that room in 0.3.0, and players with an RTX 50 had no DLSS (three logs, 2026-12-29).
fn making(with: &[&std::ffi::CStr], make: &mut dyn FnMut()) {
    if !with.contains(&c"VK_NVX_binary_import") {
        return make();
    }
    let _t = trial(Method::Dlss, "the device made with what DLSS asks for");
    // (`DS_SIM_DLSS_DEVICE`, tests: `refuse`, as if the driver said no; `refuse2`, twice and then yes; `crash`, as if it ended the program; `hold`, time to end it from outside.)
    match std::env::var("DS_SIM_DLSS_DEVICE").unwrap_or_default().as_str() {
        "refuse" => return,
        "refuse2" if NOES.load(Relaxed) < 2 => return,
        "crash" => std::process::abort(),
        "hold" => std::thread::sleep(std::time::Duration::from_secs(30)),
        _ => {}
    }
    crate::mem::with_cuda_window("the device made with what DLSS asks for", make);
}
/// How often NVIDIA's driver has said no to the device with what DLSS asks for, and the pauses before it is asked again.
static NOES: AtomicU32 = AtomicU32::new(0);
const AGAIN_AFTER: [u64; 2] = [250, 1000];
/// The device couldn't be made: the one that asks for the most is left out next, NVIDIA's, then Intel's.
///
/// NVIDIA's is asked for again first. Its driver says no now and then ("Initialization of an object has failed") where it said yes at the start before, with the same room for CUDA: issue 90, an RTX 5080 with driver
/// 617.42, whose 0.3.0 had ended in that very call. Why isn't known, and none of the logs with later drivers has it. Until 0.3.2 one no was enough, and the player had FSR in place of DLSS for that session.
fn less(why: &str) -> bool {
    let Some((k, m)) = [(Kind::Dlss, Method::Dlss), (Kind::Xess, Method::Xess)].into_iter().find(|x| upscale::asks(x.1)) else { return false };
    crate::info!("render: the addresses then: {}", crate::mem::low_map());
    if m == Method::Dlss
        && let Some(&ms) = AGAIN_AFTER.get(NOES.fetch_add(1, Relaxed) as usize)
    {
        crate::warn!("render: the graphics driver said no to the device with what DLSS asks for ({why}): it is asked again in {ms} ms");
        std::thread::sleep(std::time::Duration::from_millis(ms));
        return true;
    }
    leave_out(k, m, why);
    true
}

/// The device is made. `asked`: with what those that weren't left out ask for.
pub fn made(asked: bool) {
    for (k, m, ..) in ALL {
        let with = m == Method::Fsr || asked && upscale::refused(m).is_none();
        MADE_FOR[k as usize].store(with, Relaxed);
        if with && !ALONE.load(Relaxed) {
            trials().lacks(&who(m), None);
        }
    }
}
/// The game's device is open: which of them it runs.
pub fn opened(g: &'static gpulayer::Gpu) {
    upscale::attach(g);
    let mut l = Vec::new();
    for (k, m, ..) in ALL {
        match upscale::available(m) {
            Ok(()) => l.push(m.vendor_name().to_string()),
            Err(e) => {
                OFF[k as usize].store(true, Relaxed);
                let mut lack = LACK.lock();
                if m == Method::Dlss && lack[k as usize].is_none() && upscale::lacks_only_the_file() {
                    lack[k as usize] = Some(Lack::File);
                }
                l.push(format!("not {} ({e})", m.vendor_name()));
            }
        }
    }
    KNOWN.store(true, Relaxed);
    crate::info!("render: upscalers here: {}", l.join("; "));
    super::generate::opened(g);
    // (What the player chose may be one that isn't here: another takes its place.)
    crate::pcsettings::apply();
}

/// The player is told that `k` can't be used, and what is in its place.
fn told(k: Kind) {
    let small = match k {
        Kind::Dlss => "PC_NOTE_DLSS",
        Kind::Fsr => "PC_NOTE_FSR",
        _ => "PC_NOTE_XESS",
    };
    crate::pcsettings::popup::note(small, if k != Kind::Fsr && offers(Kind::Fsr) { "PC_NOTE_FSR_NAME" } else { "PC_NOTE_FG_OFF" });
}

// --- What the rest of the port asks -------------------------------------------------------------------------------------------

/// Whether the menu offers it here. (The menu is made before the device: by its files until then.)
pub fn offers(k: Kind) -> bool {
    let files = || ALL.iter().find(|x| x.0 == k).is_some_and(|x| x.3.iter().all(|f| crate::render::chosen::library(f).is_some()));
    k != Kind::Off && !OFF[k as usize].load(Relaxed) && (KNOWN.load(Relaxed) || files())
}

/// Why one isn't to be had, where somebody can do something about it: it stands in the list all the same.
pub fn lack(k: Kind) -> Option<Lack> {
    let off = KNOWN.load(Relaxed) && OFF[k as usize].load(Relaxed);
    LACK.lock()[k as usize].filter(|_| off)
}
/// Whether the device was made with what it asks for.
pub fn ready_for(k: Kind) -> bool {
    MADE_FOR[k as usize].load(Relaxed)
}
/// The player chose one that didn't start: what was counted against it is forgotten. Whether it can be tried at once: else the device has to be made with what it asks for, at the next start.
pub fn again(k: Kind) -> bool {
    let m = method(k);
    trials().again(&who(m));
    if !ready_for(k) {
        crate::info!("render: {} is tried again at the next start", m.vendor_name());
        return false;
    }
    upscale::allow(m);
    let r = upscale::available(m);
    crate::info!("render: {} is tried again{}", m.vendor_name(), r.as_ref().err().map_or(String::new(), |e| format!(", but {e}")));
    LACK.lock()[k as usize] = r.is_err().then_some(Lack::Start);
    OFF[k as usize].store(r.is_err(), Relaxed);
    r.is_ok()
}
/// NVIDIA's files have come while the game runs. Whether DLSS can be had from now on: the device was made with what it asks for already, unless that didn't go. Then it is from the next start on.
pub fn came() -> Result<bool, String> {
    let (k, _, maker, files) = ALL[0];
    for f in files {
        crate::render::chosen::check_signature(&crate::render::chosen::library(f).ok_or_else(|| format!("no {f}"))?, maker)?;
    }
    super::gpu().into_iter().for_each(super::generate::opened);
    Ok(again(k))
}

/// Whether one makes the picture now.
pub fn active() -> bool {
    let k = crate::render::chosen::choice();
    k != Kind::Off && offers(k)
}

static MODEL: AtomicU32 = AtomicU32::new(0);
/// DLSS's model: the setting's option (default, J, K, L, M).
pub fn set_model(option: u32) {
    MODEL.store([0, 10, 11, 12, 13][option.min(4) as usize], Relaxed);
}

/// What the upscaler that runs wants added to the level a surface's texture is read at, in sixteenths: the makers' guides' (as the
/// released renderer's `native_rt::upscale::mip_bias16`): how much smaller the picture is than its result, one level more for DLSS and FSR.
pub fn bias16() -> i32 {
    if !active() {
        return 0;
    }
    let (r, o) = sizes();
    let more = if crate::render::chosen::choice() == Kind::Xess { 0.0 } else { 1.0 };
    (((r.1.max(1) as f32 / o.1.max(1) as f32).log2() - more) * 16.0).round() as i32
}

/// The render size nearest to `render` that the chosen upscaler takes for a result of `output` (`dispmode::upscaling_sizes`): asked of
/// its library on a thread of its own, `render` as it is until that is known.
pub fn fit(render: (u32, u32), output: (u32, u32)) -> (u32, u32) {
    type Range = Option<((u32, u32), (u32, u32))>;
    static KNOWN: Mutex<Vec<(Method, (u32, u32), (u32, u32), Range)>> = Mutex::new(Vec::new());
    static ASKED: Mutex<Vec<(Method, (u32, u32), (u32, u32))>> = Mutex::new(Vec::new());
    let m = method(crate::render::chosen::choice());
    if !active() || !self::KNOWN.load(Relaxed) || !matches!(m, Method::Dlss | Method::Xess) {
        return render;
    }
    if let Some(k) = KNOWN.lock().iter().find(|k| (k.0, k.1, k.2) == (m, render, output)) {
        return k.3.map_or(render, |(lo, hi)| (render.0.clamp(lo.0, hi.0.max(lo.0)), render.1.clamp(lo.1, hi.1.max(lo.1))));
    }
    let mut a = ASKED.lock();
    if !a.contains(&(m, render, output)) {
        a.push((m, render, output));
        let _ = std::thread::Builder::new().name("upscaler-sizes".into()).spawn(move || {
            let _t = trial(m, "its render sizes");
            let r = upscale::range(m, render, output).unwrap_or_else(|e| {
                crate::warn!("render: {}: {e}", m.vendor_name());
                None
            });
            KNOWN.lock().push((m, render, output, r));
        });
    }
    render
}

/// The render size and the upscaler's result's.
fn sizes() -> ((u32, u32), (u32, u32)) {
    let r = crate::dispmode::render_size();
    (r, crate::dispmode::upscale_output().filter(|&(w, h)| w >= r.0 && h >= r.1).unwrap_or(r))
}

/// At each flip: the camera's jitter for the upscaler that runs (the points of a pixel it asks for, over the whole of it; the game's own
/// otherwise), and its textures' levels.
pub fn follow() {
    if STOPPED.swap(false, Relaxed) {
        crate::pcsettings::apply();
    }
    // (The one the player has set didn't start: told once, now that the settings are read.)
    static LOOKED: AtomicBool = AtomicBool::new(false);
    if !LOOKED.swap(true, Relaxed)
        && let Some(k) = crate::pcsettings::upscaler_set().filter(|k| lack(*k) == Some(Lack::Start))
    {
        told(k);
    }
    // (Turned off: what the last one held goes.)
    if !active()
        && LARGER.swap(false, Relaxed) | HELD.swap(false, Relaxed)
        && let (Some(s), Some(images)) = (STATE.lock().as_mut(), super::images())
    {
        s.with.rest(images);
        (s.method, s.size) = (Method::Off, (0, 0));
    }
    static BIAS: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
    let b = bias16();
    if BIAS.swap(b, Relaxed) != b {
        super::settings();
    }
    crate::jitter::set_upscaler_jitter(active().then(|| {
        let (r, o) = sizes();
        let ratio = o.0 as f32 / r.0.max(1) as f32;
        (((8.0 * ratio * ratio) as u32).max(8), 2.0)
    }));
}

// --- The frames ---------------------------------------------------------------------------------------------------------------

/// So many pictures at most are recorded and not made yet: more than there ever are.
const UNDER_WAY: u32 = 24;

struct State {
    with: resolve::Resolve,
    last: Option<Instant>,
    flip: u64,
    cam: Option<crate::jitter::Cam>,
    exposure: f32,
    method: Method,
    size: (u32, u32),
    made: u64,
    resets: u64,
    /// The state of the engine's targets (`Images::version`); what had no number so far (`Resolve::wrong`).
    targets: u64,
    wrong: [u32; 2],
    /// Pictures that got lost on their way to the card, as last said.
    lost: u32,
    /// Held from the making of an upscaler to its third picture.
    trial: Option<Trial>,
    pictures: u32,
    /// What it was told of the last frame, by the frame's mark; the pictures it made since, between that frame and the next.
    now: Option<(u64, resolve::Named, resolve::Ask)>,
    between: usize,
    /// Generated pictures are wanted (`Resolve::for_generated`); what the last frame without an upscaler named for them, with its mark.
    generated: bool,
    seen: Option<(u64, resolve::Named)>,
}

impl State {
    fn new(gpu: &'static gpulayer::Gpu) -> Result<State, String> {
        Ok(State { with: resolve::Resolve::new(gpu)?, last: None, flip: 0, cam: None, exposure: 0.0, method: Method::Off, size: (0, 0), made: 0, resets: 0, targets: 0, wrong: [0; 2], lost: 0, trial: None, pictures: 0, now: None, between: 0, generated: false, seen: None })
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static FINDER: std::sync::OnceLock<resolve::Finder> = std::sync::OnceLock::new();
/// Pictures made; steps left to the game's own, with an upscaler chosen; last passes drawn at a larger picture's size, and those not.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn read(a: u64, out: &mut [u32]) -> bool {
    agc::build::Host::read(&super::GameHost, a, out)
}

pub(super) fn step(program: u64) -> Option<resolve::Step> {
    FINDER.get_or_init(Default::default).step(program, &read)
}

/// Whether work of ours follows the dispatches of `program` (`agc::build::Host::follows`).
pub fn follows(program: u64) -> bool {
    (active() || super::generate::on()) && step(program) == Some(resolve::Step::Resolve)
}

/// Whether draws with this pixel program get commands of ours around them (`agc::build::Host::wraps`): the last passes, while the
/// picture is larger than the scene is drawn.
pub fn wraps(pixel: u64) -> bool {
    (LARGER.load(Relaxed) || crate::pcsettings::ui_size() < 1.0 || super::generate::on()) && step(pixel).is_some()
}

/// One stopped: the settings are looked at again.
static STOPPED: AtomicBool = AtomicBool::new(false);

/// The last picture was made larger than its scene was drawn; an upscaler holds something.
static LARGER: AtomicBool = AtomicBool::new(false);
static HELD: AtomicBool = AtomicBool::new(false);

/// Those commands (`agc::build::Host::around`).
pub fn around(regs: &agc::regs::Regs, op: agc::tape::Op, words: &[u32]) -> Option<agc::build::Around> {
    let (gpu, images, space) = (super::gpu()?, super::images()?, super::space()?);
    let which = step(agc::draws::Stage::both(regs).1.address)?;
    let mut g = STATE.lock();
    if g.is_none() {
        // (No upscaler ran yet: for the interface's size alone.)
        *g = Some(State::new(gpu).inspect_err(|e| crate::error!("render: the interface stays at its size: {e}")).ok()?);
    }
    let with = &mut g.as_mut()?.with;
    let r = match which {
        resolve::Step::Composite => with.composite(images, &read, regs, op, words),
        resolve::Step::Output => with.output(images, space, &read, regs, op, words, crate::pcsettings::ui_size()),
        resolve::Step::Resolve => None,
    };
    COUNTS[if r.is_some() { 2 } else { 3 }].fetch_add(1, Relaxed);
    r
}

/// The jitter in pixels of a picture of `size`, x to the right, y down.
fn pixels(j: &crate::jitter::Jitter, size: (u32, u32)) -> (f32, f32) {
    let s = JITTER.lock();
    (s.0 * j.x * j.scale.0 * size.0 as f32, s.1 * -j.y * j.scale.1 * size.1 as f32)
}

/// Test (`upjit <x> <y> <frames>`): what every upscaler is told of the jitter, times these, and the one of so many frames before (or
/// after, below 0): the right one gives the most detail on a camera that stands.
static JITTER: Mutex<(f32, f32, i64)> = Mutex::new((1.0, 1.0, 0));
/// (`upjit 0 0 9`: no upscaler, each frame as it was drawn, with what would be told said in the log: whether the one follows the other.)
static RAW: AtomicBool = AtomicBool::new(false);
pub fn test_jitter(x: f32, y: f32, frames: i64) {
    RAW.store(frames == 9, Relaxed);
    if frames == 9 {
        *JITTER.lock() = (1.0, 1.0, 0);
        crate::info!("render: each frame as it was drawn, its jitter in the log");
        return;
    }
    *JITTER.lock() = (x, y, frames);
    crate::info!("render: the upscalers are told the jitter times {x}, {y}, of {frames} frames before");
}

/// How much DLSS's and XeSS's pictures are sharpened: about as much as the game's own step sharpens what it makes (docs/native/AGC.md 58). Against a picture drawn at twice the size the game's has 1.10 of the fine contrast
/// and DLSS 0.95: it looked blurred to players who turned it on. With this it has 1.04, and comes nearer to that picture too. FSR has 1.11 by itself. (The setting Sharpening comes on top, over the whole picture.)
static CRISP: AtomicU32 = AtomicU32::new(0.8f32.to_bits());
/// Test (`crisp <amount>`).
pub fn test_crisp(v: f32) {
    CRISP.store(v.clamp(0.0, 4.0).to_bits(), Relaxed);
}

/// Whether the camera jumped between two frames: the past says nothing then.
fn cut(c: &crate::jitter::Cam, l: &crate::jitter::Cam) -> Option<String> {
    let far = (0..3).map(|i| (c.pos[i] - l.pos[i]).powi(2)).sum::<f32>().sqrt();
    let dot: f32 = (0..3).map(|i| c.fwd[i] * l.fwd[i]).sum();
    if far > 2.0 {
        Some(format!("the camera moved {far:.1} m"))
    } else if dot < 0.64 {
        Some(format!("the camera turned {:.0} degrees", dot.clamp(-1.0, 1.0).acos().to_degrees()))
    } else if (c.fov_y / l.fov_y - 1.0).abs() > 0.2 {
        Some("another field of view".into())
    } else {
        None
    }
}

/// Work behind the game's anti-aliasing step (`agc::build::Host::behind`): the upscaler's, and what generated pictures are made from.
pub fn behind(regs: &agc::regs::Regs, tag: u64, drawn: &[(u64, u64)]) -> Option<agc::build::Behind> {
    let mut g = STATE.lock();
    let on = super::generate::on();
    if let (true, None, Some(gpu)) = (on, g.as_ref(), super::gpu()) {
        *g = State::new(gpu).inspect_err(|e| crate::error!("render: no generated pictures: {e}")).ok();
    }
    if let (Some(s), Some(images)) = (g.as_mut(), super::images())
        && s.generated != on
    {
        s.generated = on;
        s.with.for_generated(images, on);
    }
    let made = if active() { upscaled(&mut g, regs, tag, drawn) } else { None };
    if !on {
        return made;
    }
    let s = g.as_mut()?;
    let flip = super::present::frames();
    // (The upscaler's own commands have them already; without it the step's motion and depth by themselves.)
    let (made, size) = match made {
        Some(b) => (Some(b), s.size),
        None => {
            s.seen = None;
            let images = super::images()?;
            let user = regs.compute().user;
            let n = resolve::Named::read(images, &read, [user[0], user[1]], drawn).ok().filter(|n| crate::render::chosen::main_view(n.size.0, n.size.1, flip))?;
            let size = n.size;
            s.seen = Some((tag, n.clone()));
            (s.with.moves(n).inspect_err(|e| crate::warn!("render: no generated pictures for a frame: {e}")).ok(), size)
        }
    };
    if let (true, Some(j)) = (made.is_some(), crate::jitter::marked(tag))
        && let Some(cam) = j.cam
    {
        super::generate::frame(cam, pixels(&j, size));
    }
    made
}

/// What generated pictures are made from, as the frame's last steps left it. None: no frame's steps were seen yet, as where they were switched on in the middle of the first. (Until 0.3.0 that was held for a failure, and
/// none came until the choice changed: 2 of 5 times in a test at 30 frames a second, 2026-12-29.)
pub(super) fn for_generated<R>(f: impl FnOnce(&resolve::Resolve) -> Result<R, String>) -> Result<Option<R>, String> {
    STATE.lock().as_ref().map(|s| f(&s.with)).transpose()
}

fn upscaled(g: &mut Option<State>, regs: &agc::regs::Regs, tag: u64, drawn: &[(u64, u64)]) -> Option<agc::build::Behind> {
    let k = crate::render::chosen::choice();
    match picture(g, k, regs, tag, drawn) {
        Ok(Some(b)) => {
            COUNTS[0].fetch_add(1, Relaxed);
            Some(b)
        }
        Ok(None) => {
            COUNTS[1].fetch_add(1, Relaxed);
            None
        }
        Err(e) => {
            // (The menu still shows it chosen, so the player is told.)
            COUNTS[1].fetch_add(1, Relaxed);
            if !OFF[k as usize].swap(true, Relaxed) {
                crate::error!("render: {} stops until it is chosen again: {e}", method(k).vendor_name());
                LACK.lock()[k as usize] = Some(Lack::Start);
                trials().lacks(&who(method(k)), Some(&e));
                told(k);
                // (Another takes its place: `follow`.)
                STOPPED.store(true, Relaxed);
            }
            if let (Some(s), Some(images)) = (g.as_mut(), super::images()) {
                s.with.rest(images);
            }
            None
        }
    }
}

/// The upscaler's work for picture `k` of `n` between the frame with this mark and the next one (`between`): the same step once more, over what is
/// drawn anew for it, `shift`ed by another point of a pixel than the frame (None: by the same). None: it had no part in that frame.
pub fn between(k: usize, n: usize, tag: u64, shift: Option<crate::jitter::Jitter>) -> Option<agc::build::Behind> {
    let (images, space) = (super::images()?, super::space()?);
    let mut g = STATE.lock();
    let s = g.as_mut()?;
    if let Some((_, n)) = s.seen.clone().filter(|x| x.0 == tag && super::generate::on()) {
        return s.with.moves(n).ok();
    }
    if !active() {
        return None;
    }
    let (_, named, mut ask) = s.now.clone().filter(|x| x.0 == tag)?;
    // (All that moves is said to have gone from the frame's place to this picture's: the last picture between was on that way.)
    (ask.went, ask.reset, ask.again) = (1.0 / k as f32, false, true);
    if let Some(j) = &shift {
        ask.jitter = pixels(j, named.size);
    }
    ask.dt_ms /= (n + 1) as f32;
    match s.with.behind(images, space, named, &ask) {
        Ok(b) => {
            s.between = k;
            b
        }
        Err(e) => {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Relaxed).is_power_of_two() {
                crate::warn!("render: {}: nothing for a picture between two frames: {e}", ask.method.vendor_name());
            }
            None
        }
    }
}

fn picture(g: &mut Option<State>, k: Kind, regs: &agc::regs::Regs, tag: u64, drawn: &[(u64, u64)]) -> Result<Option<agc::build::Behind>, String> {
    let (Some(gpu), Some(images), Some(space)) = (super::gpu(), super::images(), super::space()) else { return Ok(None) };
    let user = regs.compute().user;
    let n = match resolve::Named::read(images, &read, [user[0], user[1]], drawn) {
        Ok(n) => n,
        Err(e) => {
            // (A view of another shape, a target just made anew: the game's own step does it.)
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Relaxed).is_power_of_two() {
                crate::info!("render: the game's own anti-aliasing for a frame: {e}");
            }
            return Ok(None);
        }
    };
    let flip = super::present::frames();
    if !crate::render::chosen::main_view(n.size.0, n.size.1, flip) {
        return Ok(None);
    }
    let view = crate::jitter::marked((tag as i64 - JITTER.lock().2).max(0) as u64);
    let jitter = view.as_ref().map_or((0.0, 0.0), |j| pixels(j, n.size));
    if jitter.0.abs() > 0.5 || jitter.1.abs() > 0.5 {
        // (Its view was made for another render size: the frame a change of size comes to first.)
        return Ok(None);
    }
    let m = method(k);
    if g.is_none() {
        *g = Some(State::new(gpu)?);
    }
    let s = g.as_mut().unwrap();
    let now = Instant::now();
    let cam = view.and_then(|j| j.cam).or(s.cam);
    // Why the past says nothing about this frame.
    let mut why: Vec<String> = Vec::new();
    if let (Some(c), Some(l)) = (&cam, &s.cam) {
        why.extend(cut(c, l));
    }
    if s.made > 0 && flip > s.flip + 2 {
        why.push(format!("none for {} frames", flip - s.flip));
    }
    // (Another size, another upscaler: the engine makes its targets anew, twice in a row at that, and its first frames then hold anything.)
    let targets = images.version();
    if std::mem::replace(&mut s.targets, targets) != targets && s.made > 0 {
        why.push("the frame's targets were made anew".into());
    }
    let wrong = s.with.wrong();
    if wrong != s.wrong {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed).is_power_of_two() {
            crate::info!("render: upscaler: {} points of its pictures had no number so far and got their neighbours', {} frames no exposure and got the last one's", wrong[0], wrong[1]);
        }
        s.wrong = wrong;
    }
    // (What was recorded has to come to the card: an upscaler whose first commands got lost never works again.)
    let (given, made) = s.with.given();
    let lost = given.wrapping_sub(made).saturating_sub(UNDER_WAY);
    if lost > s.lost {
        crate::warn!("render: upscaler: {lost} of its {given} pictures never came to the card");
        s.lost = lost * 2;
    }
    // (A scene's own exposure against another's; the eye's adaptation moves it by a few percent a frame.)
    let mut e = [0u32];
    let e = if read(n.exposure, &mut e) { f32::from_bits(e[0]) } else { 0.0 };
    if e.is_finite() && e > 0.0 {
        if s.exposure > 0.0 && (e / s.exposure > 4.0 || s.exposure / e > 4.0) {
            why.push(format!("the exposure went from {} to {e}", s.exposure));
        }
        s.exposure = e;
    }
    if !why.is_empty() {
        s.resets += 1;
        if s.resets <= 32 || s.resets.is_power_of_two() {
            crate::info!("render: the upscaler begins anew at frame {flip}: {}", why.join(", "));
        }
    }
    let c = cam.as_ref();
    let output = sizes().1;
    let ask = resolve::Ask {
        method: m,
        // (For a view of the render size: whatever else runs the step keeps its own size.)
        output: if n.size == crate::dispmode::render_size() { output } else { n.size },
        preset: if m == Method::Dlss { MODEL.load(Relaxed) } else { 0 },
        jitter,
        // (It made pictures since the frame before: the last of them was nearer.)
        went: 1.0 / (std::mem::take(&mut s.between) + 1) as f32,
        reset: !why.is_empty(),
        again: false,
        raw: RAW.load(Relaxed),
        crisp: if m == Method::Fsr { 0.0 } else { f32::from_bits(CRISP.load(Relaxed)) },
        dt_ms: s.last.map_or(16.7, |l| (now - l).as_secs_f32() * 1e3).clamp(0.1, 200.0),
        near: c.map_or(0.05, |c| c.near),
        far: c.map_or(3000.0, |c| c.far),
        fov_y: c.map_or(0.75, |c| c.fov_y),
    };
    if (s.method, s.size) != (m, n.size) {
        (s.method, s.size, s.pictures) = (m, n.size, 0);
        s.trial = Some(trial(m, "its start"));
    }
    if ask.raw {
        crate::info!("render: frame {} is moved by {:.4} {:.4} points (mark {tag})", flip + 1, jitter.0, jitter.1);
    }
    let size = n.size;
    s.seen = None;
    HELD.store(true, Relaxed);
    // (For the pictures between this frame and the next, once it has one of the upscaler's itself.)
    s.now = None;
    let now_ = (tag, n.clone(), ask);
    let made = s.with.behind(images, space, n, &ask);
    LARGER.store(matches!(made, Ok(Some(_))) && ask.output != size, Relaxed);
    if made.is_err() {
        s.trial = None;
    }
    (s.flip, s.cam) = (flip, cam);
    // (Being made, on a thread of its own.)
    let Some(work) = made? else { return Ok(None) };
    s.now = Some(now_);
    if s.pictures == 0 {
        crate::info!("render: {} makes the picture, {}x{} from {}x{}", m.vendor_name(), ask.output.0, ask.output.1, size.0, size.1);
    }
    s.pictures = s.pictures.saturating_add(1);
    if s.pictures == 8 {
        s.trial = None;
        trials().works(&who(m));
    }
    s.last = Some(now);
    s.made += 1;
    Ok(Some(work))
}

/// The upscaler that made the last frame's picture, from which size to which. None: the game's own step made it, whatever is chosen.
pub fn running() -> Option<(&'static str, (u32, u32), (u32, u32))> {
    let g = STATE.lock();
    let s = g.as_ref().filter(|s| s.method != Method::Off && s.pictures > 0 && active() && super::present::frames() <= s.flip + 8)?;
    Some((s.method.vendor_name(), s.size, s.now.as_ref().map_or(s.size, |n| n.2.output)))
}

pub fn status() -> String {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    if c(0) + c(1) == 0 { String::new() } else { format!("    render: upscaler: {} pictures made, {} left to the game's own step; {} last passes at the picture's size, {} left as they were\n", c(0), c(1), c(2), c(3)) }
}
