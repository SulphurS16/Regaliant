//! DLSS, FSR and XeSS under the full-native renderer: which one the player chose and whether it runs here, what each frame's
//! evaluation is told (`resolve` does the step itself), and what the rest of the port asks about it.
//!
//! **A library that ends the game.** The makers' libraries are the player's own files, loaded into the game: one that isn't signed by its
//! maker is left alone, and a step into one that a start did not come out of is noted (`upscaler-trial-*.txt`, there only while the step
//! runs). One such start may have been ended by something else (the player, the power): the next tries again. After two in a row
//! (`upscaler-ended-*.txt` counts them) the port goes on without that upscaler until its files or the driver change.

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

/// Those that can't run here, or stopped (said once each).
static OFF: [AtomicBool; 4] = [const { AtomicBool::new(false) }; 4];
/// The device is open: what it takes is known.
static KNOWN: AtomicBool = AtomicBool::new(false);

// --- Trials -------------------------------------------------------------------------------------------------------------------

fn notes() -> PathBuf {
    crate::render::cache()
}

/// A step into a maker's library under way.
struct Trial(PathBuf);
impl Drop for Trial {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
fn trial(m: Method, step: &str) -> Trial {
    let p = note(m, "trial");
    let _ = std::fs::write(&p, format!("{} {step}\n", std::process::id()));
    Trial(p)
}
fn note(m: Method, what: &str) -> PathBuf {
    notes().join(format!("upscaler-{what}-{m:?}.txt").to_lowercase())
}

/// An orderly end: a step under way was not what ended the game.
pub fn leaving() {
    super::generate::leaving();
    for (_, m, ..) in ALL {
        let _ = std::fs::remove_file(note(m, "trial"));
    }
}

/// How often in a row a start ended inside `m`, as it is `now`, and in which step last; one more where a start left its note.
fn ended(m: Method, now: &str) -> (u32, String) {
    let (mark, p) = (note(m, "trial"), note(m, "ended"));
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

/// What decides whether a library behaves: its files and the driver.
fn identity(files: &[&str]) -> String {
    let mut l: Vec<String> = files.iter().filter_map(|f| std::fs::metadata(crate::render::chosen::library(f)?).ok().map(|m| format!("{f} {}", m.len()))).collect();
    if let Some(s) = std::env::var_os("SystemRoot") {
        l.extend(crate::render::chosen::file_version(&PathBuf::from(s).join("System32").join("nvapi64.dll")));
    }
    l.join(", ")
}

/// Looks at the libraries before the device is made: those that may be asked what they need of it. None: none is there.
pub fn wishes() -> Option<&'static upscale::Wishes> {
    static WISHES: upscale::Wishes = upscale::Wishes;
    let mut any = false;
    for (_, m, maker, files) in ALL {
        let Some(paths) = files.iter().map(|f| crate::render::chosen::library(f)).collect::<Option<Vec<_>>>() else { continue };
        if std::env::var(format!("DS_NATIVE_{}", format!("{m:?}").to_uppercase())).is_ok_and(|v| v.trim() == "0") {
            upscale::refuse(m, "turned off for this run");
            continue;
        }
        let (times, step) = ended(m, &identity(files));
        let why = match times {
            0 | 1 => paths.iter().find_map(|p| crate::render::chosen::check_signature(p, maker).err()),
            _ => Some(format!("{times} starts in a row ended inside it ({step})")),
        };
        if times == 1 {
            crate::warn!("render: the last start ended inside {} ({step}): it is tried once more", m.vendor_name());
        }
        match why {
            Some(w) => {
                crate::warn!("render: {} is left out: {w}", m.vendor_name());
                upscale::refuse(m, &w);
            }
            None => any = true,
        }
    }
    upscale::set_folders(crate::render::chosen::folders(), notes().join("ngx"));
    any.then_some(&WISHES)
}

/// `f` makes the device, which starts libraries of the makers' where they asked for something (NVIDIA's driver starts CUDA for DLSS and
/// needs room for it below the game's memory, `mem::with_cuda_window`).
pub fn opening<R>(f: impl FnOnce() -> R) -> R {
    let _t = trial(Method::Dlss, "the device made with what DLSS asks for");
    let (mut f, mut r) = (Some(f), None);
    crate::mem::with_cuda_window("the new renderer's device with DLSS's extensions", || {
        if let Some(f) = f.take() {
            r = Some(f());
        }
    });
    r.or_else(|| f.take().map(|f| f())).expect("made once")
}

/// The device is open: which of them it runs.
pub fn opened(g: &'static gpulayer::Gpu) {
    upscale::attach(g);
    let mut l = Vec::new();
    for (k, m, ..) in ALL {
        match upscale::available(m) {
            Ok(()) => l.push(m.vendor_name().to_string()),
            Err(e) => {
                OFF[k as usize].store(true, Relaxed);
                l.push(format!("not {} ({e})", m.vendor_name()));
            }
        }
    }
    KNOWN.store(true, Relaxed);
    crate::info!("render: upscalers here: {}", l.join("; "));
    super::generate::opened();
    // (What the player chose may be one that isn't here: another takes its place.)
    crate::pcsettings::apply();
}

/// No device could be made with what they ask for.
pub fn none_here(why: &str) {
    for (_, m, ..) in ALL {
        upscale::refuse(m, why);
    }
}

// --- What the rest of the port asks -------------------------------------------------------------------------------------------

/// Whether the menu offers it here. (The menu is made before the device: by its files until then.)
pub fn offers(k: Kind) -> bool {
    let files = || ALL.iter().find(|x| x.0 == k).is_some_and(|x| x.3.iter().all(|f| crate::render::chosen::library(f).is_some()));
    k != Kind::Off && !OFF[k as usize].load(Relaxed) && (KNOWN.load(Relaxed) || files())
}

/// A card that can do DLSS, without NVIDIA's own file for it.
pub fn lacks_the_file() -> bool {
    KNOWN.load(Relaxed) && upscale::lacks_only_the_file()
}
/// NVIDIA's files have come while the game runs: DLSS can be had from now on. (The device was made with what it asks for already.)
pub fn came() -> Result<(), String> {
    let (_, m, maker, files) = ALL[0];
    for f in files {
        crate::render::chosen::check_signature(&crate::render::chosen::library(f).ok_or_else(|| format!("no {f}"))?, maker)?;
    }
    upscale::available(m)?;
    OFF[Kind::Dlss as usize].store(false, Relaxed);
    super::generate::opened();
    Ok(())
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
            // (For the rest of the session: the menu still shows it chosen, so the player is told.)
            COUNTS[1].fetch_add(1, Relaxed);
            if !OFF[k as usize].swap(true, Relaxed) {
                crate::error!("render: {} stops for this session, the game's own anti-aliasing goes on: {e}", method(k).vendor_name());
                let small = match k {
                    Kind::Dlss => "PC_NOTE_DLSS",
                    Kind::Fsr => "PC_NOTE_FSR",
                    _ => "PC_NOTE_XESS",
                };
                crate::pcsettings::popup::note(small, "PC_NOTE_TAA");
            }
            if let (Some(s), Some(images)) = (g.as_mut(), super::images()) {
                s.with.rest(images);
            }
            None
        }
    }
}

/// The upscaler's work for picture `k` of `n` between the frame with this mark and the next one (`between`): the same step once more, over what is
/// drawn anew for it. None: it had no part in that frame.
pub fn between(k: usize, n: usize, tag: u64) -> Option<agc::build::Behind> {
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
        let _ = std::fs::remove_file(note(m, "ended"));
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
