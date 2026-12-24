//! A run's watch over its own pictures (the owner's advice, 2026-12-23): every picture that reaches the window, the engine's and those between, is put against those
//! around it on the card (`watch`), and what flashes, flickers, changes its shade, stays behind or pops is kept with the place and the settings. Of all other
//! pictures nothing is left.
//!
//! `DS_PICTURE_WATCH=1`, or `picturewatch 1|0` on the control channel; off otherwise, a player's game has none of it. It takes about 1 ms of an RTX 4090 a
//! picture at 2560x1440: not for measuring speed.
//!
//! Into the run's folder under `watch`: `found.txt`, a line an event, and for each of the `MOST` strongest of every kind a picture: before, itself and after, whole
//! with the place framed, and close up.

use gpulayer::{Commands, Image};
use parking_lot::Mutex;
use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc;
use watch::judge::{Event, Found, Judge, Kind, Seen};

static ON: AtomicBool = AtomicBool::new(false);

pub fn on() -> bool {
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        if std::env::var("DS_PICTURE_WATCH").is_ok_and(|v| v.trim() == "1") {
            ON.store(true, Relaxed);
        }
    });
    ON.load(Relaxed)
}

pub fn set(yes: bool) {
    on();
    ON.store(yes, Relaxed);
    crate::info!("render: watch: {}", if yes { "on" } else { "off" });
}

/// How much stronger something has to be to count while the camera goes so far between the picture before and the one after: things right before it pass within a
/// picture. (From another port of the owner's.)
fn ease(metres: f32, degrees: f32) -> f32 {
    1.0 + ((metres - 0.03).max(0.0) / 0.03).powi(2) + ((degrees - 1.5).max(0.0) / 1.5).powi(2)
}

impl Eye {
    /// The same for picture `number` and those `span` away.
    fn ease(&self, number: u64, span: u64) -> f32 {
        let of = |n: u64| self.cams.iter().find(|c| c.0 == n).map(|c| c.1);
        let (Some(a), Some(b)) = (of(number.saturating_sub(span)), of(number + span)) else { return 1.0 };
        let way = (0..3).map(|k| (b.pos[k] - a.pos[k]).powi(2)).sum::<f32>().sqrt();
        let turn = (0..3).map(|k| a.fwd[k] * b.fwd[k]).sum::<f32>().clamp(-1.0, 1.0).acos().to_degrees();
        // (Four pictures further off everything has gone further: by what it goes in two.)
        let by = 1.0 / span as f32;
        ease(way * by, turn * by)
    }
}

/// Events of each kind whose pictures are kept, the strongest. (By kinds: a flame that dances, a `Flicker`, is in many places and would leave no room for the rest.)
const MOST: usize = 8;

/// Pictures of an event that are wanted: the one it was found in, and those it was put between.
struct Want {
    found: Found,
    file: PathBuf,
}

/// What stays with the window.
struct Eye {
    watch: watch::Watch,
    /// The card's words on their way, with the picture they come with; which of the last pictures were drawn between two frames.
    looks: VecDeque<(u64, watch::Look)>,
    between: VecDeque<(u64, bool)>,
    /// Where the engine's camera was as each of the last pictures was handed over: how quick it is (`ease`).
    cams: VecDeque<(u64, crate::jitter::Cam)>,
    wants: Vec<Want>,
    copies: VecDeque<(u64, Want, Vec<watch::Copy>)>,
}

static EYE: Mutex<Option<Eye>> = Mutex::new(None);

enum Job {
    /// Pictures of another size from now on.
    Anew((u32, u32), (u32, u32)),
    Look(watch::Look, bool, f32),
    End(mpsc::Sender<()>),
}

static TO: Mutex<Option<mpsc::Sender<Job>>> = Mutex::new(None);
/// Pictures taken, looked at, not to be watched; events, pictures of them written.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Files being written.
static WRITING: AtomicU64 = AtomicU64::new(0);

fn send(j: Job) {
    let mut g = TO.lock();
    let to = g.get_or_insert_with(|| {
        let (to, from) = mpsc::channel();
        let _ = std::thread::Builder::new().name("picture-watch".into()).spawn(move || judging(from));
        to
    });
    let _ = to.send(j);
}

/// The picture `image` of the window (readable for copies now), frame `number`, `between` two of the engine's or not: into the watch's work, behind the drawing.
pub fn take(c: &mut Commands, image: &Image, linear: bool, number: u64, between: bool) {
    let mut g = EYE.lock();
    let (size, format) = ((image.desc.width, image.desc.height), image.desc.format);
    if g.as_ref().is_none_or(|e| !e.watch.fits(size, format, linear)) {
        *g = None;
        match watch::Watch::new(c.gpu(), size, format, linear) {
            Ok(w) => {
                crate::info!("render: watch: pictures of {}x{} from frame {number} on, {} MiB of the card's memory", size.0, size.1, w.bytes() >> 20);
                send(Job::Anew(size, w.grid()));
                *g = Some(Eye { watch: w, looks: VecDeque::new(), between: VecDeque::new(), cams: VecDeque::new(), wants: Vec::new(), copies: VecDeque::new() });
            }
            Err(e) => {
                COUNTS[2].fetch_add(1, Relaxed);
                static SAID: AtomicU64 = AtomicU64::new(0);
                if SAID.fetch_add(1, Relaxed).is_power_of_two() {
                    crate::warn!("render: watch: pictures of {}x{} go unwatched: {e}", size.0, size.1);
                }
                return;
            }
        }
    }
    let e = g.as_mut().unwrap();
    // (Those wanted first: this picture takes the place of the oldest.)
    for w in std::mem::take(&mut e.wants) {
        let (m, s) = (w.found.number, w.found.span);
        let l: Vec<_> = [m.saturating_sub(s), m, m + s].iter().filter_map(|&n| e.watch.keep(c, n).ok().flatten()).collect();
        if l.len() == 3 {
            e.copies.push_back((number, w, l));
        }
    }
    e.between.push_back((number, between));
    if e.between.len() > 64 {
        e.between.pop_front();
    }
    if let Some(c) = crate::jitter::marked(crate::jitter::mark()).and_then(|j| j.cam) {
        e.cams.push_back((number, c));
        if e.cams.len() > 64 {
            e.cams.pop_front();
        }
    }
    match e.watch.take(c, image, number, between) {
        Ok(l) => {
            COUNTS[0].fetch_add(1, Relaxed);
            e.looks.extend(l.into_iter().map(|l| (number, l)));
        }
        Err(e) => {
            COUNTS[2].fetch_add(1, Relaxed);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Relaxed).is_power_of_two() {
                crate::warn!("render: watch: frame {number} goes unwatched: {e}");
            }
        }
    }
}

/// The work of the pictures up to `number` is done.
pub fn shown(number: u64) {
    let mut g = EYE.lock();
    let Some(e) = g.as_mut() else { return };
    while e.looks.front().is_some_and(|l| l.0 <= number) {
        let (_, l) = e.looks.pop_front().unwrap();
        let between = e.between.iter().any(|b| *b == (l.number, true));
        let ease = e.ease(l.number, l.span);
        send(Job::Look(l, between, ease));
    }
    while e.copies.front().is_some_and(|l| l.0 <= number) {
        let (_, w, l) = e.copies.pop_front().unwrap();
        WRITING.fetch_add(1, Relaxed);
        let write = move || {
            match sheet(&w.found, &l) {
                Some((px, pw, ph)) => {
                    if let Err(e) = std::fs::write(&w.file, crate::host::png::encode_level(pw, ph, &px, 1)) {
                        crate::warn!("render: watch: {}: {e}", w.file.display());
                    }
                    COUNTS[4].fetch_add(1, Relaxed);
                }
                None => crate::warn!("render: watch: no picture of what was found in frame {}", w.found.number),
            }
            WRITING.fetch_sub(1, Relaxed);
        };
        if std::thread::Builder::new().name("watch-write".into()).spawn(write).is_err() {
            WRITING.fetch_sub(1, Relaxed);
        }
    }
}

/// Before, itself, after: whole, 640 wide, with what was found framed; below, the place close up.
fn sheet(f: &Found, l: &[watch::Copy]) -> Option<(Vec<u8>, u32, u32)> {
    const W: u32 = 640;
    let (w, h) = l.first()?.size;
    let low = (h * W / w).max(1);
    // The part close up: as the picture is, or all that was found and some around it, in 16:9.
    let (cx, cy) = ((f.at[0] + f.at[2]) / 2, (f.at[1] + f.at[3]) / 2);
    let wide = W.max((f.at[2] - f.at[0]) * 5 / 4).max((f.at[3] - f.at[1]) * 5 / 4 * 16 / 9).min(w).min(h * 16 / 9);
    let high = (wide * 9 / 16).min(h);
    let (x, y) = (cx.saturating_sub(wide / 2).min(w - wide), cy.saturating_sub(high / 2).min(h - high));
    let near = W * 9 / 16;
    let (tw, th) = (3 * W, low + near);
    let mut out = vec![255u8; (tw * th * 4) as usize];
    for (k, c) in l.iter().enumerate() {
        let wide_format = if c.format == gpulayer::Format::RGBA16F { 8 } else { 4 };
        // SAFETY: mapped, as large, the card done with it.
        let raw = unsafe { std::slice::from_raw_parts(c.buffer.ptr(), (w * h) as usize * wide_format) };
        let px = super::pixelform::to_rgba8(vk_format(c.format)?, raw)?;
        let (whole, ww, wh) = super::present::narrower(&px, w, h, W);
        let (cut, _, _) = crate::hle::libs::videoout::crop_rgba(&px, w, h, (x, y, wide, high));
        let (close, nw, nh) = if wide > W { super::present::narrower(&cut, wide, high, W) } else { (cut, wide, high) };
        let mut lay = |from: &[u8], fw: u32, fh: u32, top: u32, room: u32| {
            for r in 0..fh.min(room) {
                let to = (((top + r) * tw + k as u32 * W) * 4) as usize;
                out[to..to + (fw.min(W) * 4) as usize].copy_from_slice(&from[(r * fw * 4) as usize..((r * fw + fw.min(W)) * 4) as usize]);
            }
        };
        lay(&whole, ww, wh, 0, low);
        lay(&close, nw, nh, low, near);
        // The frame.
        let s = |v: u32, of: u32, to: u32| (v * to / of).min(to - 1);
        let (x0, y0, x1, y1) = (s(f.at[0], w, W), s(f.at[1], h, low), s(f.at[2], w, W), s(f.at[3], h, low));
        let mut dot = |x: u32, y: u32| {
            let i = ((y * tw + k as u32 * W + x) * 4) as usize;
            out[i..i + 4].copy_from_slice(&[255, 40, 40, 255]);
        };
        (x0..=x1).for_each(|x| (dot(x, y0), dot(x, y1)).1);
        (y0..=y1).for_each(|y| (dot(x0, y), dot(x1, y)).1);
    }
    out.chunks_exact_mut(4).for_each(|p| p[3] = 255);
    Some((out, tw, th))
}

fn vk_format(f: gpulayer::Format) -> Option<ash::vk::Format> {
    use ash::vk::Format as F;
    Some(match f {
        gpulayer::Format::RGBA8 => F::R8G8B8A8_UNORM,
        gpulayer::Format::BGRA8 => F::B8G8R8A8_UNORM,
        gpulayer::Format::RGBA16F => F::R16G16B16A16_SFLOAT,
        gpulayer::Format(24) => F::A2B10G10R10_UNORM_PACK32,
        _ => return None,
    })
}

/// What makes the pictures now: what is drawn, what really makes the picture of it, what is shown, the PC settings a player has changed.
fn settings() -> String {
    let (r, w) = (crate::dispmode::render_size(), EYE.lock().as_ref().map_or((0, 0), |e| e.watch.size()));
    let by = match super::upscale::running() {
        Some((name, from, to)) => format!("{name} from {}x{} to {}x{}", from.0, from.1, to.0, to.1),
        None => format!("the game's own step at {}x{}", r.0, r.1),
    };
    let hdr = if super::present::hdr() { ", HDR" } else { "" };
    format!("{by}, window {}x{}{hdr}, {} between; {}", w.0, w.1, super::between::images().saturating_sub(1), crate::pcsettings::store::changed())
}

/// Where the player is: the world the game loaded last, and the camera.
fn place() -> String {
    let world = world().unwrap_or_else(|| "no world".into());
    match crate::jitter::marked(crate::jitter::mark()).and_then(|j| j.cam) {
        Some(c) => format!("{world}, camera at {:.1} {:.1} {:.1} looking {:.2} {:.2} {:.2}", c.pos[0], c.pos[1], c.pos[2], c.fwd[0], c.fwd[1], c.fwd[2]),
        None => world,
    }
}

/// How much more than its least an event's strength is.
fn worth(f: &Found) -> f32 {
    f.by / match f.kind {
        Kind::Flash => 30.0,
        Kind::Shade => 60.0,
        Kind::Behind => 6.0,
        Kind::Uneven => 20.0,
        Kind::Back | Kind::Twice => 2.0,
        Kind::Pop => 45.0,
        // (Ghosting is a fault however little of the picture it takes: the owner, 2026-12-23.)
        Kind::Double => 10.0,
        Kind::Flicker => 2.0,
        Kind::Unlike => 3.0,
    }
}

fn line(e: &Event, told: &str) -> String {
    let f = &e.worst;
    let how = if f.kind == Kind::Flicker {
        format!(", restless in {:.0} % of them", 100.0 * f.often)
    } else if f.kind == Kind::Unlike {
        format!(", in the pictures between always {} by {:.1} of 255", if f.often > 0.0 { "brighter" } else { "darker" }, f.often.abs())
    } else if f.span > 1 {
        ", against those four before and after".into()
    } else {
        String::new()
    };
    format!(
        "#{} {} of {:.0} ({:.1} times what counts) in {} of the pictures {} to {}, the worst {}, at {} {} to {} {}{how}; {told}",
        e.id, f.kind.name(), f.by, worth(f), e.times, e.first, e.last, f.number, e.at[0], e.at[1], e.at[2], e.at[3]
    )
}

/// How the picture came to be, and those next to it.
fn made(number: u64) -> String {
    let of = |n: u64| super::between::told(n).unwrap_or_else(|| "the engine's".into());
    format!("{number}: {}; before it {}; after it {}", of(number), of(number - 1), of(number + 1))
}

/// What a stretch of pictures under the same settings was like.
fn stretch(s: &Seen, set: &str) -> String {
    let (still, moving) = (s.still.max(1) as f64, s.moving.max(1) as f64);
    let between = if s.between > 0 { format!("; {} between while moving, on average {:.3} of the way", s.between, s.on_the_way / s.between as f64) } else { String::new() };
    // (How many of the parts that move show the picture before as well: of the pictures between, of the engine's.)
    let part = |k: usize| 100.0 * s.double[k] as f64 / s.parts[k].max(1) as f64;
    let double = if s.parts[0] + s.parts[1] > 0 { format!("; double {:.2} % of the {} parts that move in the engine's pictures, {:.2} % of {} in those between", part(1), s.parts[1], part(0), s.parts[0]) } else { String::new() };
    format!("{} pictures: {} standing (detail {:.2}, {:.3} from one to the next), {} moving (detail {:.2}){between}{double}; {set}", s.pictures, s.still, s.detail[0] / still, s.restless / still, s.moving, s.detail[1] / moving)
}

/// The thread that reads the card's words.
fn judging(from: mpsc::Receiver<Job>) {
    // SAFETY: this thread's own priority.
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
    let dir = crate::run_dir().map(|d| d.join("watch"));
    let mut file: Option<std::fs::File> = None;
    let mut say = |text: &str| {
        if let (None, Some(d)) = (&file, &dir) {
            let _ = std::fs::create_dir_all(d);
            file = std::fs::OpenOptions::new().create(true).append(true).open(d.join("found.txt")).ok();
        }
        if let Some(f) = &mut file {
            let _ = writeln!(f, "{text}");
        }
    };
    let mut judge: Option<Judge> = None;
    let mut each: Option<std::io::BufWriter<std::fs::File>> = None;
    let mut told: HashMap<u32, String> = HashMap::new();
    // The files kept, by their events: how much each is worth, of what kind it is.
    let mut kept: Vec<(u32, f32, PathBuf, Kind)> = Vec::new();
    // (Events are counted through the whole run, a window's change included.)
    let mut before = 0;
    let (mut set, mut looked) = (String::new(), 0u64);
    let end = |j: &mut Judge, number: u64, told: &mut HashMap<u32, String>, before: u32, say: &mut dyn FnMut(&str)| {
        for mut e in j.over(number) {
            let t = told.remove(&e.id).unwrap_or_default();
            e.id += before;
            say(&line(&e, &t));
        }
    };
    while let Ok(job) = from.recv() {
        match job {
            Job::Anew(size, grid) => {
                if let Some(j) = &mut judge {
                    end(j, u64::MAX, &mut told, before, &mut say);
                    if j.seen.pictures > 0 {
                        say(&stretch(&j.seen, &set));
                    }
                    before += j.ids();
                }
                judge = Some(Judge::new(size, grid));
                set = settings();
            }
            Job::Look(l, between, ease) => {
                let Some(j) = &mut judge else { continue };
                let (number, span) = (l.number, l.span);
                let was = j.seen;
                let found = j.look(number, span, &l.cells(), between, ease);
                // (Of every picture in between while things move, a line: how far on its way it was, how many of its parts showed the picture before as well.)
                let (parts, double) = (j.seen.parts[0] - was.parts[0], j.seen.double[0] - was.double[0]);
                if span == 1 && between && (parts >= 20 || j.seen.between > was.between) && let Some(d) = &dir {
                    if each.is_none() {
                        let _ = std::fs::create_dir_all(d);
                        each = std::fs::File::create(d.join("between.txt")).ok().map(std::io::BufWriter::new);
                    }
                    if let Some(f) = &mut each {
                        let way = if j.seen.between > was.between { format!("{:.2}", j.seen.on_the_way - was.on_the_way) } else { "-".into() };
                        let _ = writeln!(f, "{number} way {way} parts {parts} double {double} | {}", super::between::told(number).unwrap_or_default());
                    }
                }
                if let Some(e) = EYE.lock().as_mut() {
                    e.watch.read(l);
                }
                COUNTS[1].fetch_add(1, Relaxed);
                looked += 1;
                if looked % 64 == 0 {
                    let now = settings();
                    if now != set {
                        if j.seen.pictures > 0 {
                            say(&stretch(&j.seen, &set));
                        }
                        j.seen = Seen::default();
                        set = now;
                    }
                }
                for f in found {
                    let (e, keep) = j.put(f);
                    if e.times == 1 && !told.contains_key(&e.id) {
                        COUNTS[3].fetch_add(1, Relaxed);
                        told.insert(e.id, format!("{:.1} s, {}; ease {ease:.1}; {}; picture {}", crate::log::elapsed_ms() / 1e3, place(), settings(), made(f.number)));
                        if COUNTS[3].load(Relaxed) <= 200 {
                            crate::info!("render: watch: #{} {} of {:.0} in frame {} at {:?}", before + e.id, f.kind.name(), f.by, f.number, f.at);
                        }
                    }
                    if !keep {
                        continue;
                    }
                    if e.times > 1 && let Some(t) = told.get_mut(&e.id) {
                        *t += &format!("; worse in {}", made(f.number));
                    }
                    let (id, w) = (before + e.id, worth(&f) / ease.max(1.0));
                    let Some(d) = &dir else { continue };
                    // (The first of an event, and in another file its worst: what it looks like as a rule may be another thing.)
                    let file = d.join(format!("{id:03}-{}{}.png", f.kind.name(), if e.times > 1 { "-worst" } else { "" }));
                    if let Some(k) = kept.iter_mut().find(|k| k.0 == id && k.2 == file) {
                        k.1 = w;
                    } else if kept.iter().filter(|k| k.3 == f.kind).count() < MOST {
                        kept.push((id, w, file.clone(), f.kind));
                    } else {
                        let i = (0..kept.len()).filter(|&k| kept[k].3 == f.kind).min_by(|&a, &b| kept[a].1.total_cmp(&kept[b].1)).unwrap();
                        if kept[i].1 >= w {
                            continue;
                        }
                        let _ = std::fs::remove_file(&kept[i].2);
                        kept[i] = (id, w, file.clone(), f.kind);
                    }
                    let _ = std::fs::create_dir_all(d);
                    if let Some(e) = EYE.lock().as_mut() {
                        e.wants.push(Want { found: f, file });
                    }
                }
                end(j, number, &mut told, before, &mut say);
            }
            Job::End(done) => {
                if let Some(j) = &mut judge {
                    end(j, u64::MAX, &mut told, before, &mut say);
                    if j.seen.pictures > 0 {
                        say(&stretch(&j.seen, &set));
                    }
                    j.seen = Seen::default();
                }
                if let Some(f) = &mut each {
                    let _ = f.flush();
                }
                // (Weaker than what came later, and written after it was let go.)
                if let Some(d) = &dir {
                    for f in std::fs::read_dir(d).into_iter().flatten().flatten().map(|f| f.path()) {
                        if f.extension().is_some_and(|e| e == "png") && !kept.iter().any(|k| k.2 == f) {
                            let _ = std::fs::remove_file(f);
                        }
                    }
                }
                let _ = done.send(());
            }
        }
    }
}

/// The run ends: what is still open is written.
pub fn finish() {
    let t = std::time::Instant::now();
    let long = std::time::Duration::from_secs(5);
    while WRITING.load(Relaxed) > 0 && t.elapsed() < long {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    if TO.lock().is_some() {
        let (done, wait) = mpsc::channel();
        send(Job::End(done));
        let _ = wait.recv_timeout(long);
        crate::info!("{}", status().trim_end().trim_start());
    }
}

pub fn status() -> String {
    let n = |k: usize| COUNTS[k].load(Relaxed);
    if n(0) + n(2) == 0 { String::new() } else { format!("    render: watch: {} pictures watched, {} unwatched, {} looks read; {} found, {} times pictures of them kept\n", n(0), n(2), n(1), n(3), n(4)) }
}

/// The level the game loaded last, as its own line names it ("1-1").
static WORLD: Mutex<Option<String>> = Mutex::new(None);

pub fn note_world(name: &str) {
    let n: String = name.chars().filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_')).take(24).collect();
    if !n.is_empty() {
        *WORLD.lock() = Some(n);
    }
}

pub fn world() -> Option<String> {
    WORLD.lock().clone()
}
