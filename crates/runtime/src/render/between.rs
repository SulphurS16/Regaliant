//! Pictures between the engine's own frames (docs/native/PLAN.md section 3, "In-between frames"; how they are put together: AGC.md section 26).
//!
//! The card is done with a frame long before the engine has made the next one. In that time what depends on where the camera stands is drawn
//! again (`agc::build::Host::repeats`: the same recordings, over constants made anew, `between`), for moments on the way to the next frame.
//! Where the camera goes on to is known by then: the engine works that out first thing of a frame (`jitter`), so a picture lies exactly between
//! two real ones, nothing is guessed, and no frame of the engine's comes later for it.
//!
//! What is renewed: the view's block (one on the card for the graphics queue, brought there anew by every list; one in the frame's own
//! memory for the compute queues), the lights it names, the volumes of fog and the reflections' places. What the next frame reads of this
//! one's results (the last picture, its occlusion, its focus and so on) is put aside before the first picture and back after the last.
//!
//! What moves by itself goes on as it went from the frame before to this one, that part of the way further: a thing by the record each frame
//! brings to the card with both of its places (`between::onward`), a skinned mesh's corners by both sets the engine keeps of them (a
//! program of ours, `between::ONWARD`). Where things were before stays, and so does the picture they are smoothed with.
//!
//! Each picture is shown at its moment by a thread of its own (`show`), so many parts of a frame's time after the engine's.
//!
//! (After another port's native/between.rs, which draws ahead of the last frame instead: PROVENANCE.md.)

use agc::build::Picture;
use agc::images::Tex;
use agc::regs::Regs;
use agc::tape::Op;
use between::Rows;
use gpulayer::{Access, Buffer, Commands, Image, Pipeline, Region, Submission};
use parking_lot::{Condvar, Mutex};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// How many pictures between two frames: 0 none, up to `MOST` that many, `AUTO` as many as there is room for (`Room`).
static MODE: AtomicU32 = AtomicU32::new(0);
pub const MOST: u32 = 3;
pub const AUTO: u32 = 9;
/// This long after a frame its pictures go out without the next frame's camera, on the way the last one went.
const PATIENCE: Duration = Duration::from_millis(4);
/// Further than this from one frame to the next, the camera was put somewhere else: nothing lies between.
const FAR: (f32, f32) = (1.5, 20.0);

/// Asked for; made for the next camera, and without it; given up, by why; the microseconds to make them; shown at their moment, and late.
/// (From 10 on: flips asked about while they are on; skinning steps whose tables weren't understood; things and skinned corners moved on.)
static COUNTS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

pub fn set(n: u32) {
    let n = if n == AUTO { n } else { n.min(MOST) };
    if MODE.swap(n, Relaxed) != n {
        crate::info!("render: between: {} pictures between two frames from now on", if n == AUTO { "as many as there is room for".into() } else { n.to_string() });
        // (The window needs more images, or fewer.)
        crate::gpu::vk::window::RESIZED.store(true, SeqCst);
    }
}

/// Images the window needs beyond the usual.
pub fn images() -> u32 {
    match MODE.load(Relaxed) {
        0 => 0,
        n => n.min(MOST) + 1,
    }
}

/// Whether the next frame's work is to be recorded for it.
pub fn on() -> bool {
    MODE.load(Relaxed) > 0 && !super::upscale::active() && programs().is_some()
}

// --- How many ----------------------------------------------------------------------------------------------------------------

/// How long the last frames took, and how many pictures there is room for. (The rule is another port's, native/between.rs.)
#[derive(Default)]
struct Room {
    /// For each of the last frames: when it was over, what the card had worked on frames and on pictures between them by then (nanoseconds), how many of
    /// these there were.
    past: VecDeque<(Instant, u64, u64, u64)>,
    /// So many now, and since when another number would have been right.
    number: usize,
    other: Option<Instant>,
    /// Milliseconds the engine takes for a frame where the card doesn't hold it up.
    own: f64,
}

/// Frames looked back over.
const PAST: usize = 24;

impl Room {
    /// A frame is over: how many pictures after it.
    fn frame(&mut self) -> usize {
        let Some(b) = super::BUILDER.get() else { return 0 };
        let c = &b.counts;
        let now = (Instant::now(), c.card.load(Relaxed), c.between.load(Relaxed), c.pictures.load(Relaxed));
        // (Something was loaded, or it stood still: counted anew.)
        if self.past.back().is_some_and(|p| now.0 - p.0 > Duration::from_millis(100)) {
            self.past.clear();
        }
        self.past.push_back(now);
        if self.past.len() <= PAST {
            return self.number;
        }
        let old = self.past.pop_front().unwrap();
        let ms = |n: u64| n as f64 / 1e6;
        let each = (now.0 - old.0).as_secs_f64() * 1e3 / PAST as f64;
        let card = ms(now.1 - old.1) / PAST as f64;
        // (Where none was made lately: two thirds of what the frame takes.)
        let made = now.3 - old.3;
        let more = if made > 4 { ms(now.2 - old.2) / made as f64 } else { card * 0.66 };
        let busy = card + ms(now.2 - old.2) / PAST as f64;
        self.own = if self.own == 0.0 || busy < 0.85 * each { self.own * 0.9 + each * if self.own == 0.0 { 1.0 } else { 0.1 } } else { self.own.min(each) };
        let right = room(self.number, self.own, each, (card, more), limit());
        // (Soon fewer, more only after a while: the number is to stay the same while the player looks about.)
        if right == self.number {
            self.other = None;
        } else if self.other.get_or_insert(now.0).elapsed().as_millis() >= if right > self.number { 500 } else { 150 } {
            (self.number, self.other) = (right, None);
        }
        self.number
    }
}

/// The most pictures a second: the limit that is set, and the display's own rate where frames wait for it.
fn limit() -> f64 {
    use crate::gpu::tune;
    let set = if tune::uncapped() { f64::MAX } else { Some(tune::frame_cap()).filter(|&f| f > 0).map_or(59.94, |f| f as f64) };
    let display = crate::displayclock::lock().map_or(f64::MAX, |s| 1.0 / s.period.as_secs_f64());
    set.min(display)
}

/// How many pictures to put in between. The engine takes `own` milliseconds for a frame by itself, the card `work` for it and for each one between; a
/// frame comes every `each` milliseconds. One more is right
/// - where the card has so much time left over that nearly a third more pictures are shown with it,
/// - where the engine's own frames hardly suffer (an eighth longer at most) or still come more than 240 times a second,
/// - and no more than the limit lets through.
///
/// What there is `now` stays where it wouldn't come: the number is not to change all the time.
fn room(now: usize, own: f64, each: f64, work: (f64, f64), limit: f64) -> usize {
    let own = own.max(work.0);
    // The engine's own frame with so many between, and what is shown then.
    let with = |n: usize| own.max(work.0 + n as f64 * work.1);
    let shown = |n: usize| (n + 1) as f64 / with(n);
    let right = |n: usize| {
        let (more, longer, quick, over) = if n > now { (1.3, 1.12, 3.7, 1.0) } else { (1.12, 1.3, 4.25, 1.04) };
        with(n) <= (own * longer).max(quick) && shown(n) >= shown(n - 1) * more && (n + 1) as f64 * 1e3 <= each * limit * over
    };
    (1..=MOST as usize).take_while(|n| right(*n)).last().unwrap_or(0)
}

// --- Which work comes again ---------------------------------------------------------------------------------------------------

/// What a compute program of the engine's is here.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum What {
    Once,
    Again(Step),
    /// The engine's copy, the step that skins a mesh.
    Copies,
    Skins,
}

/// The steps among those that come again whose tables matter: what the next frame reads of theirs, by where it is named in the step's own
/// table; what of the frame's memory they name that follows the camera.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
enum Step {
    Other,
    Resolve,
    Occlusion,
    Depths,
    Focus,
    Rays,
    Reflections,
    Fog,
    Probes,
}

/// (The step's name, what it is, where its table names a result the next frame reads: kept frames, 2026-12-23.)
const STEPS: [(&str, Step, Option<u64>); 8] = [
    ("temporalaa/cs_main", Step::Resolve, Some(0x100)),
    ("hbao/cs_main", Step::Occlusion, Some(0xc0)),
    ("depthsharedprep/cs_main", Step::Depths, Some(0x40)),
    ("depthoffield/cs_dofamount_", Step::Focus, Some(0x470)),
    ("ssrcreaterays/", Step::Rays, Some(0x60)),
    ("ssrraymarch/", Step::Reflections, Some(0x180)),
    (between::FOG.0, Step::Fog, None),
    (between::PROBES.0, Step::Probes, None),
];

/// So many words of a program tell it from all others here (`Programs`: checked when they are read).
const FIRST: usize = 64;

struct Programs {
    by_words: HashMap<[u32; FIRST], What>,
    /// Those that are shorter, whole.
    short: Vec<(Vec<u32>, What)>,
    /// By address, once met.
    seen: Mutex<HashMap<u64, What>>,
}

static PROGRAMS: OnceLock<Option<Programs>> = OnceLock::new();

fn programs() -> Option<&'static Programs> {
    static ASKED: std::sync::Once = std::sync::Once::new();
    ASKED.call_once(|| {
        // (A few dozen files: read beside the game's frames.)
        let _ = std::thread::Builder::new().name("between-read".into()).stack_size(8 << 20).spawn(|| {
            let _ = PROGRAMS.set(Programs::read());
        });
    });
    PROGRAMS.get()?.as_ref()
}

impl Programs {
    fn read() -> Option<Programs> {
        const ROOT: &str = "coredata/enginesupport/shaders/_ps5";
        const COPIES: &str = "cs_memset32";
        let t = Instant::now();
        let src = crate::game::source();
        let wanted = |folder: &str| folder.starts_with(COPIES) || between::SKINS.starts_with(folder) || between::REPEATS.iter().any(|r| r.split('/').next() == Some(folder));
        let list = |d: &str| -> Vec<(String, bool)> {
            // (Only those folders, of all the game's programs.)
            if !(ROOT.starts_with(d) || d.starts_with(ROOT)) {
                return Vec::new();
            }
            src.list(d).map(|v| v.into_iter().map(|e| (e.name, e.dir)).filter(|e| d != ROOT || wanted(&e.0)).collect()).unwrap_or_default()
        };
        let read = |p: &str| src.read(p).map_err(|e| e.to_string());
        let (bundles, bad) = ::native::shaderlib::read_game_with(&list, &read);
        let mut by_words: HashMap<[u32; FIRST], What> = HashMap::new();
        let mut short: Vec<(Vec<u32>, What)> = Vec::new();
        let (mut n, mut twice) = (0, 0);
        for b in &bundles {
            let Some((_, name)) = b.path.split_once("_ps5/") else { continue };
            let what = if name.starts_with(COPIES) {
                What::Copies
            } else if name.starts_with(between::SKINS) {
                What::Skins
            } else if between::repeats(name) {
                What::Again(STEPS.iter().find(|s| name.starts_with(s.0)).map_or(Step::Other, |s| s.1))
            } else {
                What::Once
            };
            for p in &b.programs {
                let from = ::native::shaderlib::Object::parse(&p.object).and_then(|x| x.program_offset()).unwrap_or(0) as usize / 4;
                let code = p.code.get(from..).unwrap_or(&[]);
                // (As far as it goes: what lies behind it in the game's memory is something else.)
                let end = rdna::decode_program(code).ok().and_then(|v| v.last().map(|l| (l.pc / 4) as usize + l.len as usize)).unwrap_or(code.len()).min(code.len());
                n += 1;
                let was = match code[..end].first_chunk::<FIRST>() {
                    Some(w) => by_words.insert(*w, what),
                    None if end == 0 => None,
                    None => {
                        let was = short.iter().find(|s| s.0 == code[..end]).map(|s| s.1);
                        short.push((code[..end].to_vec(), what));
                        was
                    }
                };
                if was.is_some_and(|x| x != what) {
                    twice += 1;
                }
            }
        }
        crate::info!("render: between: {n} programs of {} files read in {:.0} ms ({} not read, {twice} not told apart)", bundles.len(), t.elapsed().as_secs_f64() * 1e3, bad.len());
        if n == 0 || twice > 0 {
            crate::warn!("render: between: no pictures between frames: the game's programs for them can't be told");
            return None;
        }
        short.sort_by_key(|s| std::cmp::Reverse(s.0.len()));
        Some(Programs { by_words, short, seen: Mutex::default() })
    }

    fn what(&self, a: u64) -> What {
        *self.seen.lock().entry(a).or_insert_with(|| {
            let mut w = [0u32; FIRST];
            if !read(a, &mut w) {
                return What::Once;
            }
            self.by_words.get(&w).copied().or_else(|| self.short.iter().find(|s| w.starts_with(&s.0)).map(|s| s.1)).unwrap_or(What::Once)
        })
    }
}

fn read(a: u64, out: &mut [u32]) -> bool {
    agc::build::Host::read(&super::GameHost, a, out)
}

fn floats(a: u64, n: usize) -> Option<Vec<f32>> {
    let mut w = vec![0u32; n];
    read(a, &mut w).then(|| w.into_iter().map(f32::from_bits).collect())
}

fn pointer(w: &[u32], k: usize) -> u64 {
    w[k] as u64 | ((w[k + 1] & 0xFFFF) as u64) << 32
}

// --- What a frame says of itself as it is gone through -----------------------------------------------------------------------

#[derive(Clone, Default)]
struct Seen {
    /// The view's block on the card, the one of the processor's brought there last, the picture's size as that says.
    to: u64,
    from: u64,
    size: (u32, u32),
    /// Those brought there that work that comes again read; the compute queues' own.
    marks: Vec<u64>,
    others: Vec<u64>,
    /// The tables of the steps that matter.
    tables: Vec<(Step, u64)>,
    /// Records of moving things, by where on the card: where the processor's lies.
    things: HashMap<u64, u64>,
    /// Skinned meshes: where their corners are, where they were, how many.
    skins: Vec<(u64, u64, u32)>,
}

/// A frame whose pictures are to be made.
struct Plan {
    seen: Seen,
    /// The view's number and camera, how many pictures, the display buffer, the engine's frame's number in the window.
    view: u64,
    cam: crate::jitter::Cam,
    n: usize,
    index: i32,
    of: u64,
}

#[derive(Default)]
struct State {
    seen: Seen,
    plan: Option<Plan>,
    index: i32,
    number: u64,
    /// The camera a frame before, by number.
    last: Option<(u64, Rows)>,
    /// Images for what is put aside, by what they are for; the corners of skinned meshes; the program for those.
    aside: Vec<(Step, Image)>,
    corners: Option<Buffer>,
    onward: Option<Pipeline>,
    room: Room,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// The interface's layer, which isn't drawn again (`upscale` tells it when the output pass reads it).
pub static LAYER: AtomicU64 = AtomicU64::new(0);

/// `agc::build::Host::repeats`.
pub fn repeats(queue: u32, regs: &Regs, op: Op, w: &[u32], next: &dyn Fn() -> Option<u64>) -> bool {
    use agc::draws::cx;
    let Some(p) = programs() else { return false };
    let mut g = STATE.lock();
    let s = &mut g.get_or_insert_default().seen;
    let target = |s: &Seen, base: u64, size: (u32, u32)| s.size.0 != 0 && between::of_the_picture(size, s.size) && (base == 0 || base != LAYER.load(Relaxed));
    match op {
        Op::Dispatch { .. } | Op::DispatchIndirect { .. } => {
            let r = regs.compute();
            match p.what(r.address) {
                What::Once => false,
                What::Copies => {
                    let (from, to) = (pointer(&r.user, 0), pointer(&r.user, 4));
                    let mut n = [0u32; 2];
                    let count = pointer(&r.user, 8);
                    let any = read(count, &mut n);
                    if any && n[0] as usize == between::THING && n[1] >= n[0] && to >= super::buffers::FROM {
                        s.things.insert(to, from);
                    }
                    if queue == agc::tape::GRAPHICS && any && n[0] as usize == between::DWORDS {
                        (s.to, s.from) = (to, from);
                        if let Some(z) = floats(from + 0x2a0, 2).filter(|z| z.iter().all(|x| (1.0..=16384.0).contains(x))) {
                            s.size = (z[0] as u32, z[1] as u32);
                        }
                    }
                    // (A small one for a step that comes again: its counters as they were. Never into what the processor reads.)
                    to >= super::buffers::FROM && next().is_some_and(|a| matches!(p.what(a), What::Again(_)))
                }
                What::Skins => {
                    // (Its user data points to its tables; one of them names what it writes.)
                    let mut u = [0u32; 8];
                    let mut t = [0u32; 0x180 / 4];
                    if read(pointer(&r.user, 0), &mut u) {
                        let found = (0..4).map(|k| pointer(&u, 2 * k)).filter(|&a| a & 3 == 0 && a >= rdna::translate::PT_BASE).find_map(|a| read(a, &mut t).then(|| between::skinned(&t)).flatten());
                        match found {
                            Some(x) => s.skins.push(x),
                            None => drop(COUNTS[11].fetch_add(1, Relaxed)),
                        }
                    }
                    false
                }
                // (The first compute queue's levels are the water's.)
                What::Again(_) if queue == WATER => false,
                What::Again(step) => {
                    let mut u = [0u32; 4];
                    if read(pointer(&r.user, 0), &mut u) {
                        let (view, table) = (pointer(&u, 0), pointer(&u, 2));
                        if view != s.to && view != 0 && !s.others.contains(&view) {
                            s.others.push(view);
                        }
                        if step != Step::Other {
                            s.tables.retain(|t| t.0 != step);
                            s.tables.push((step, table));
                        }
                    }
                    true
                }
            }
        }
        Op::Draw { .. } | Op::DrawIndirect { .. } => {
            let c = |r: u32| regs.ctx[r as usize];
            let color = (c(cx::CB_COLOR0_BASE) as u64) << 8 | (c(cx::CB_COLOR0_BASE_EXT) as u64 & 0xFF) << 40;
            let (a, z) = (c(cx::CB_COLOR0_ATTRIB2), c(cx::DB_DEPTH_SIZE_XY));
            // (The pass that puts the picture and the interface's layer together says where that is.)
            if super::upscale::step(agc::draws::Stage::both(regs).1.address) == Some(resolve::Step::Output)
                && let Some(a) = resolve::layer(&read, regs)
            {
                LAYER.store(a, Relaxed);
            }
            if color != 0 { target(s, color, ((a >> 14 & 0x3FFF) + 1, (a & 0x3FFF) + 1)) } else { target(s, 0, ((z & 0x3FFF) + 1, (z >> 16 & 0x3FFF) + 1)) }
        }
        Op::Private { op: agc::tape::CLEAR_COLOR | agc::tape::CLEAR_DEPTH, .. } => target(s, w[0] as u64 | (w[1] as u64) << 32, (w[2], w[3])),
        _ => false,
    }
}
/// The compute queue the water's simulation is in.
const WATER: u32 = 0x20;

/// `agc::build::Host::mark`.
pub fn mark(queue: u32) -> u64 {
    if queue != agc::tape::GRAPHICS {
        return 0;
    }
    let mut g = STATE.lock();
    let s = &mut g.get_or_insert_default().seen;
    if s.from != 0 && s.marks.last() != Some(&s.from) && !s.marks.contains(&s.from) {
        s.marks.push(s.from);
    }
    s.from
}

/// The engine's frame that was just flipped is number `number` in the window, from display buffer `index`.
pub fn flipped(index: i32, number: u64) {
    let mut g = STATE.lock();
    let s = g.get_or_insert_default();
    (s.index, s.number) = (index, number);
}

/// `agc::build::Host::pictures`.
pub fn pictures(tag: u64) -> usize {
    let mut g = STATE.lock();
    let s = g.get_or_insert_default();
    let seen = std::mem::take(&mut s.seen);
    (s.seen.to, s.seen.from, s.seen.size) = (seen.to, seen.from, seen.size);
    let n = match MODE.load(Relaxed) {
        AUTO => s.room.frame(),
        n => n as usize,
    };
    COUNTS[10].fetch_add(1, Relaxed);
    let give_up = |k: usize| {
        COUNTS[k].fetch_add(1, Relaxed);
        0
    };
    if n == 0 || super::upscale::active() || s.number == 0 {
        return 0;
    }
    let (Some(view), Some(cam)) = (tag.checked_sub(1), crate::jitter::marked(tag).and_then(|j| j.cam)) else { return give_up(3) };
    if seen.to == 0 || seen.marks.is_empty() {
        return give_up(4);
    }
    COUNTS[0].fetch_add(n as u64, Relaxed);
    s.plan = Some(Plan { seen, view, cam, n, index: s.index, of: s.number });
    n
}

fn rows(c: &crate::jitter::Cam) -> Rows {
    std::array::from_fn(|r| [c.right[r], c.up[r], c.fwd[r], c.pos[r]])
}

/// `agc::build::Host::made`.
pub fn made(waited: Duration) -> Option<Vec<Picture>> {
    let mut g = STATE.lock();
    let s = g.get_or_insert_default();
    let Some(p) = &s.plan else { return Some(Vec::new()) };
    let next = crate::jitter::view(p.view + 1);
    if next.is_none() && waited < PATIENCE {
        return None;
    }
    let p = s.plan.take().unwrap();
    let a = rows(&p.cam);
    let before = s.last.replace((p.view, a)).filter(|l| l.0 + 1 == p.view).map(|l| l.1);
    // (Without the next one: as far again as it went since the last.)
    let b = match (&next, before) {
        (Some(c), _) => rows(c),
        (None, Some(l)) => std::array::from_fn(|r| std::array::from_fn(|c| 2.0 * a[r][c] - l[r][c])),
        _ => a,
    };
    let (far, turned) = between::apart(&a, &b);
    if far > FAR.0 || turned > FAR.1 {
        COUNTS[5].fetch_add(1, Relaxed);
        return Some(Vec::new());
    }
    COUNTS[if next.is_some() { 1 } else { 2 }].fetch_add(1, Relaxed);
    let t = Instant::now();
    let l = s.make(&p, &a, &b).unwrap_or_else(|e| {
        static SAID: AtomicU32 = AtomicU32::new(0);
        if SAID.fetch_add(1, Relaxed) < 8 {
            crate::warn!("render: between: no pictures: {e}");
        }
        COUNTS[6].fetch_add(1, Relaxed);
        Vec::new()
    });
    COUNTS[7].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
    Some(l)
}

// --- Making them -------------------------------------------------------------------------------------------------------------

/// A skinned mesh: where its corners are and were, where they are kept meanwhile (the card's addresses), how many numbers.
struct Skin {
    guest: u64,
    now: u64,
    before: u64,
    aside: u64,
    count: u32,
}

/// A stretch of the game's memory the card has its own copy of, with what is in it now.
struct Stretch {
    at: agc::space::Place,
    offset: u64,
    old: Vec<f32>,
}

/// Memory of the card's own at [a, a + n): its place there.
fn card(a: u64, n: u64) -> Option<(agc::space::Place, u64)> {
    let p = super::space()?.find(a)?;
    (p.import.host == 0 && a + n <= p.guest + p.size).then(|| {
        let o = p.offset + (a - p.guest);
        (p, o)
    })
}

fn stretch(a: u64, n: usize) -> Option<Stretch> {
    let (at, offset) = card(a, 4 * n as u64)?;
    Some(Stretch { at, offset, old: floats(a, n)? })
}

/// What stands in a table, renewed for another camera.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    View,
    Lights,
    Fog,
    Probes,
}

fn renewed(kind: Kind, old: &[f32], from: &Rows, to: &Rows) -> Vec<f32> {
    let mut v = old.to_vec();
    match kind {
        Kind::View => {
            // (One of another camera's stays.)
            if let Some(c) = between::camera(&v) {
                let (far, turned) = between::apart(&c.back, from);
                if far < 0.01 && turned < 0.05 {
                    between::turn(&mut v, to, &c.before);
                }
            }
        }
        Kind::Lights => v.chunks_exact_mut(between::LIGHT).for_each(|b| {
            if let Some(p) = between::light(b, from) {
                between::relight(b, p, from, to);
            }
        }),
        Kind::Fog => v.chunks_exact_mut(between::FOG_RECORD).filter(|b| between::fog(b, from)).for_each(|b| between::refog(b, from, to)),
        Kind::Probes => v.chunks_exact_mut(between::PROBE).filter(|b| between::probe(b, from)).for_each(|b| between::reprobe(b, to)),
    }
    v
}

impl State {
    fn make(&mut self, p: &Plan, a: &Rows, b: &Rows) -> Result<Vec<Picture>, String> {
        let gpu = super::gpu().ok_or("no device")?;
        let to = card(p.seen.to, 4 * between::DWORDS as u64).ok_or("the view's block isn't on the card")?;
        // The view's blocks, by the pieces they are for; what is renewed where it lies.
        let marks: Vec<(u64, Vec<f32>)> = p.seen.marks.iter().filter_map(|&m| Some((m, floats(m, between::DWORDS)?))).collect();
        let main = marks.iter().find(|m| between::camera(&m.1).is_some_and(|c| { let d = between::apart(&c.back, a); d.0 < 0.01 && d.1 < 0.05 })).ok_or("no block of the frame's camera")?;
        // (The block's own numbers: what its lights and the rest were worked out from.)
        let from = between::camera(&main.1).unwrap().back;
        let mut there: Vec<(Kind, Stretch)> = Vec::new();
        for &o in &p.seen.others {
            // (Some steps have something else in that place.)
            if let Some(s) = stretch(o, between::DWORDS).filter(|s| between::camera(&s.old).is_some()) {
                there.push((Kind::View, s));
            }
        }
        let mut table = |kind: Kind, at: u64, each: usize, most: u32| {
            let mut w = [0u32; 4];
            if !read(at, &mut w) {
                return;
            }
            if let Some((a, _, n)) = between::buffer(&w).filter(|b| b.1 as usize == 4 * each && b.2 > 0 && b.2 <= most)
                && let Some(s) = stretch(a, each * n as usize)
            {
                there.push((kind, s));
            }
        };
        table(Kind::Lights, main.0 + between::LIGHTS_AT as u64, between::LIGHT, 1024);
        for &(s, t) in &p.seen.tables {
            match s {
                Step::Fog => table(Kind::Fog, t + between::FOG.1 as u64, between::FOG_RECORD, 1024),
                Step::Probes => table(Kind::Probes, t + between::PROBES.1 as u64, between::PROBE, 1024),
                _ => {}
            }
        }
        // Things that moved, by their records; skinned meshes.
        let mut things: Vec<(agc::space::Place, u64, Vec<f32>)> = Vec::new();
        for (&to, &from) in &p.seen.things {
            let (Some((at, offset)), Some(v)) = (card(to, 48), floats(from, 24)) else { continue };
            if v[..12] != v[12..] {
                things.push((at, offset, v));
            }
        }
        let place = |v: &[f32]| -> Rows { std::array::from_fn(|r| std::array::from_fn(|c| v[4 * r + c])) };
        let skins = self.skins(gpu, &p.seen.skins)?;
        COUNTS[12].fetch_add(things.len() as u64, Relaxed);
        COUNTS[13].fetch_add(skins.iter().map(|s| s.count as u64 / 3).sum::<u64>(), Relaxed);
        let carried = self.carried(p)?;
        let bytes = 4 * (marks.iter().map(|m| m.1.len()).sum::<usize>() + there.iter().map(|t| t.1.old.len()).sum::<usize>() + 12 * things.len()) as u64;
        let mut out = Vec::new();
        for k in 1..=p.n {
            let f = k as f32 / (p.n + 1) as f32;
            let now = between::between(&from, b, f);
            let Some((shown, number)) = super::present::more(p.index) else { break };
            let new = gpu.staging_buffer(bytes)?;
            let mut at = 0u64;
            let mut put = |v: &[f32]| {
                // SAFETY: a new mapped buffer of ours, as large as all of it together.
                unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, new.ptr().add(at as usize), 4 * v.len()) };
                at += 4 * v.len() as u64;
                at - 4 * v.len() as u64
            };
            let mut c = gpu.commands()?;
            c.label("a picture in between");
            c.buffers(Access::All, Access::CopyTo);
            c.buffers(Access::All, Access::Work);
            if k == 1 {
                self.aside(&mut c, &carried, false);
            }
            c.barriers();
            for (kind, s) in &there {
                let o = put(&renewed(*kind, &s.old, &from, &now));
                c.copy_buffer(&new, o, s.at.import.buffer(), s.offset, 4 * s.old.len() as u64);
            }
            for (at, offset, v) in &things {
                if let Some(m) = between::onward(&place(v), &place(&v[12..]), f) {
                    let o = put(m.as_flattened());
                    c.copy_buffer(&new, o, at.import.buffer(), *offset, 48);
                }
            }
            self.onward(&mut c, &skins, f, if k == 1 { 1 } else { 0 });
            c.buffers(Access::Work, Access::All);
            c.buffers(Access::CopyTo, Access::All);
            c.barriers();
            c.label_end();
            let views = marks
                .iter()
                .map(|(m, old)| Ok((*m, block(gpu, &new, put(&renewed(Kind::View, old, &from, &now)), &to)?)))
                .collect::<Result<Vec<(u64, Submission)>, String>>()?;
            schedule(number, p.of, f);
            out.push(Picture { first: c.finish(), views, shown: Some(shown), last: None, ticket: TICKET | number });
        }
        // After the last one everything is as the frame left it.
        if let Some(l) = out.last_mut() {
            let left = floats(p.seen.from, between::DWORDS).ok_or("the view's last block is gone")?;
            let old = gpu.staging_buffer(4 * (left.len() + there.iter().map(|t| t.1.old.len()).sum::<usize>() + 12 * things.len()) as u64)?;
            let mut c = gpu.commands()?;
            c.label("after the pictures in between");
            c.buffers(Access::All, Access::CopyTo);
            c.buffers(Access::All, Access::Work);
            self.aside(&mut c, &carried, true);
            c.barriers();
            let mut at = 0u64;
            let back = there.iter().map(|(_, s)| (&s.old[..], s.at.import.buffer(), s.offset)).chain([(&left[..], to.0.import.buffer(), to.1)]).chain(things.iter().map(|(at, o, v)| (&v[..12], at.import.buffer(), *o)));
            for (v, buffer, offset) in back {
                // SAFETY: as above.
                unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, old.ptr().add(at as usize), 4 * v.len()) };
                c.copy_buffer(&old, at, buffer, offset, 4 * v.len() as u64);
                at += 4 * v.len() as u64;
            }
            self.onward(&mut c, &skins, 0.0, 2);
            c.buffers(Access::Work, Access::All);
            c.buffers(Access::CopyTo, Access::All);
            c.barriers();
            c.label_end();
            l.last = Some(c.finish());
        }
        Ok(out)
    }

    /// The skinned meshes as the program takes them, with room for their corners aside.
    fn skins(&mut self, gpu: &'static gpulayer::Gpu, l: &[(u64, u64, u32)]) -> Result<Vec<Skin>, String> {
        let mut out: Vec<Skin> = Vec::new();
        let mut at = 0u64;
        for &(now, before, n) in l {
            let bytes = 12 * n as u64;
            let (Some(a), Some(b)) = (card(now, bytes), card(before, bytes)) else { continue };
            // (One skinned twice in a frame is there once.)
            if out.iter().any(|s| s.guest == now) {
                continue;
            }
            out.push(Skin { guest: now, now: a.0.device(now), before: b.0.device(before), aside: at, count: 3 * n });
            at += bytes.next_multiple_of(16);
        }
        if out.is_empty() {
            return Ok(out);
        }
        if self.corners.as_ref().is_none_or(|b| b.size < at) {
            self.corners = Some(gpu.buffer((at * 5 / 4).next_multiple_of(1 << 20))?);
        }
        if self.onward.is_none() {
            let words: Vec<u32> = between::ONWARD.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            self.onward = Some(gpu.compute(&gpu.module(&words)?, 0)?);
        }
        let base = self.corners.as_ref().unwrap().address;
        out.iter_mut().for_each(|s| s.aside += base);
        Ok(out)
    }

    /// Their corners a part `f` of their last step further; `what`: 1 the first time, 2 back to where they were. (Behind a barrier; the caller
    /// asks for the one after.)
    fn onward(&self, c: &mut Commands, l: &[Skin], f: f32, what: u32) {
        let Some(p) = &self.onward else { return };
        for s in l {
            let a = |x: u64| [x as u32, (x >> 32) as u32];
            let [n, b, k] = [a(s.now), a(s.before), a(s.aside)];
            c.compute(p, &[n[0], n[1], b[0], b[1], k[0], k[1], s.count, f.to_bits(), what], s.count.div_ceil(256), 1, 1);
        }
    }

    /// The images the next frame reads of what comes again, each with one of ours to put it aside in.
    fn carried(&mut self, p: &Plan) -> Result<Vec<(Arc<Tex>, usize)>, String> {
        let (gpu, images) = (super::gpu().ok_or("no device")?, super::images().ok_or("no images")?);
        let mut out = Vec::new();
        for &(step, table) in &p.seen.tables {
            let Some(at) = STEPS.iter().find(|s| s.1 == step).and_then(|s| s.2) else { continue };
            let mut w = [0u32; 8];
            let Some(tex) = read(table + at, &mut w).then(|| images.named(&w)).flatten() else { continue };
            let d = &tex.image.desc;
            let k = match self.aside.iter().position(|a| a.0 == step) {
                Some(k) if self.aside[k].1.desc == *d => k,
                k => {
                    let i = gpu.image(d)?;
                    let k = k.unwrap_or(self.aside.len());
                    if k < self.aside.len() { self.aside[k].1 = i } else { self.aside.push((step, i)) }
                    k
                }
            };
            out.push((tex, k));
        }
        Ok(out)
    }

    /// They go aside, or `back`. (Behind the barrier the caller asks for; the copies' own end stands with its next one.)
    fn aside(&self, c: &mut Commands, l: &[(Arc<Tex>, usize)], back: bool) {
        for (t, k) in l {
            let (tex, ours) = (&t.image, &self.aside[*k].1);
            c.image(tex, Access::Work, if back { Access::CopyTo } else { Access::CopyFrom });
            c.image(ours, if back { Access::CopyTo } else { Access::Nothing }, if back { Access::CopyFrom } else { Access::CopyTo });
        }
        c.barriers();
        for (t, k) in l {
            let (tex, ours) = (&t.image, &self.aside[*k].1);
            let d = &tex.desc;
            let r = Region { mip: 0, layer: 0, layers: d.layers.max(1), offset: [0; 3], size: [d.width, d.height, 1] };
            if back { c.copy_image(ours, &r, tex, &r) } else { c.copy_image(tex, &r, ours, &r) }
        }
        for (t, _) in l {
            c.image(&t.image, if back { Access::CopyTo } else { Access::CopyFrom }, Access::Work);
        }
    }
}

/// The view's block brought to the card, from `o` on in `new`.
fn block(gpu: &'static gpulayer::Gpu, new: &Buffer, o: u64, to: &(agc::space::Place, u64)) -> Result<Submission, String> {
    let mut c = gpu.commands()?;
    c.buffers(Access::All, Access::CopyTo);
    c.barriers();
    c.copy_buffer(new, o, to.0.import.buffer(), to.1, 4 * between::DWORDS as u64);
    c.buffers(Access::CopyTo, Access::All);
    c.barriers();
    Ok(c.finish())
}

// --- Showing them ------------------------------------------------------------------------------------------------------------

/// Tickets of pictures in between, for `flip_done`: this and the picture's number in the window.
pub const TICKET: u64 = 1 << 63;

struct Coming {
    number: u64,
    /// The engine's frame it follows, how far on the way to the next one.
    of: u64,
    part: f32,
    done: bool,
}

#[derive(Default)]
struct Times {
    coming: VecDeque<Coming>,
    /// The engine's frame shown last, when, and the time from one to the next.
    shown: Option<(u64, Instant)>,
    each: Duration,
}

static TIMES: Mutex<Option<Times>> = Mutex::new(None);
static WAKE: Condvar = Condvar::new();

fn schedule(number: u64, of: u64, part: f32) {
    static THREAD: std::sync::Once = std::sync::Once::new();
    THREAD.call_once(|| {
        let _ = std::thread::Builder::new().name("between-show".into()).spawn(show);
    });
    TIMES.lock().get_or_insert_default().coming.push_back(Coming { number, of, part, done: false });
}

/// The card is done with a picture.
pub fn done(ticket: u64) {
    let mut g = TIMES.lock();
    if let Some(c) = g.get_or_insert_default().coming.iter_mut().find(|c| c.number == ticket & !TICKET) {
        c.done = true;
    }
    drop(g);
    WAKE.notify_all();
}

/// The engine's frame `number` was handed over: its pictures follow at their moments. (What was still to come before it went with it.)
pub fn shown(number: u64) {
    if MODE.load(Relaxed) == 0 {
        return;
    }
    let now = Instant::now();
    let mut g = TIMES.lock();
    let t = g.get_or_insert_default();
    let late = t.coming.iter().filter(|c| c.number < number).count();
    COUNTS[9].fetch_add(late as u64, Relaxed);
    t.coming.retain(|c| c.number > number);
    if let Some((_, at)) = t.shown.replace((number, now)) {
        let gap = now - at;
        // (Something was loaded, or it stood still: counted anew.)
        t.each = if gap > Duration::from_millis(100) || t.each.is_zero() { gap.min(Duration::from_millis(50)) } else { (t.each * 7 + gap) / 8 };
    }
    drop(g);
    WAKE.notify_all();
}

/// Hands each picture over at its moment.
fn show() {
    crate::log::set_thread_name("between-show");
    let mut g = TIMES.lock();
    loop {
        let t = g.get_or_insert_default();
        let next = match (t.coming.front(), t.shown) {
            (Some(c), Some((of, at))) if c.done && c.of == of => Some((c.number, at + t.each.mul_f32(c.part))),
            _ => None,
        };
        let Some((number, when)) = next else {
            WAKE.wait_for(&mut g, Duration::from_millis(20));
            continue;
        };
        let now = Instant::now();
        if when > now + Duration::from_micros(100) {
            // (A frame of the engine's may come before: looked at again after.)
            drop(g);
            crate::thread::short_sleep((when - now).min(Duration::from_millis(2)));
            g = TIMES.lock();
            continue;
        }
        t.coming.pop_front();
        COUNTS[8].fetch_add(1, Relaxed);
        drop(g);
        super::present::show(number);
        g = TIMES.lock();
    }
}

pub fn status() -> String {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    if c(10) == 0 {
        return String::new();
    }
    let made = (c(1) + c(2)).max(1) as f64;
    let each = TIMES.lock().as_ref().map_or(0.0, |t| t.each.as_secs_f64() * 1e3);
    let (number, own) = STATE.lock().as_ref().map_or((0, 0.0), |s| (s.room.number, s.room.own));
    format!(
        "    render: between: of {} frames {} pictures asked for, those with the next camera known {}, without {}; none for: no camera {}, no block of the view {}, a cut {}, trouble {}; {:.0} us to make a frame's, {:.0} things and {:.0} skinned corners moved on in each ({} skinning steps not understood); shown {} at their moment, {} with the frame after them; {each:.2} ms from one frame to the next; by itself the engine takes {own:.1}, room for {number}\n",
        c(10), c(0), c(1), c(2), c(3), c(4), c(5), c(6), c(7) as f64 / made, c(12) as f64 / made, c(13) as f64 / made, c(11), c(8), c(9)
    )
}

#[cfg(test)]
mod tests {
    use super::room;

    #[test]
    fn only_what_there_is_room_for() {
        let none = f64::MAX;
        // The courtyard on a 4090 (2026-12-23): 11 ms of the engine, 6.7 of the card, some 4 more for a picture.
        assert_eq!(room(0, 11.0, 11.0, (6.7, 4.0), none), 1);
        // The card is what holds the engine up: none.
        assert_eq!(room(1, 11.0, 14.0, (13.0, 8.0), none), 0);
        // A quick card: never more than three. Under a limit only as many as it lets through.
        assert_eq!(room(0, 16.0, 16.0, (1.0, 1.0), none), 3);
        assert_eq!(room(0, 11.0, 16.7, (4.0, 3.0), 60.0), 0);
        assert_eq!(room(0, 11.0, 16.7, (4.0, 3.0), 120.0), 1);
        // What is there stays where it wouldn't come.
        assert_eq!([0, 1].map(|now| room(now, 11.0, 11.0, (6.7, 6.0), none)), [0, 1]);
    }
}
