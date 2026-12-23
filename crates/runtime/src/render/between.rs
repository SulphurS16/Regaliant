//! Pictures between the engine's own frames (docs/native/PLAN.md section 3, "In-between frames"; how they are put together: AGC.md section 26).
//!
//! The card is done with a frame long before the engine has made the next one. In that time what depends on where the camera stands is drawn
//! again (`agc::build::Host::repeats`: the same recordings, over constants made anew, `between`), for moments on the way to the next frame.
//! Where the camera goes on to is known by then: the engine works that out first thing of a frame (`jitter`), so a picture lies exactly between
//! two real ones, nothing is guessed, and no frame of the engine's comes later for it.
//!
//! What is renewed: the view's block (one on the card for the graphics queue, brought there anew by every list; one in the frame's own
//! memory for the compute queues), the lights it names, and what a few steps have of the camera in tables of their own (`KNOWN`; the redraw
//! tool's `--follows` finds them all).
//!
//! What moves by itself goes on as it went from the frame before to this one, that part of the way further: a thing by the record each frame
//! brings to the card with both of its places (`between::onward`), a skinned mesh's corners by both sets the engine keeps of them (a
//! program of ours, `between::ONWARD`).
//!
//! **A picture follows this frame, not the one before it.** What a frame says of where things, corners and the camera were before is where they
//! are in this one, for a picture in between, and the images that carry the past from frame to frame (the smoothed picture, the occlusion, the
//! focus, the reflections, the fog) hold this frame's results: of each there are two that take turns, so this one's is copied over the
//! other, which the next frame writes over anyway, and back after the last picture. (Until 2026-12-23 noon the frame before was the past
//! of these pictures too: everything had moved one and a half times as far, so they were blurred more and had nothing to go by along the
//! edge a turning camera uncovers.)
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
/// (From 10 on: flips asked about while they are on; skinning steps whose tables weren't understood; things and skinned corners moved on; meshes that stay where they are; tables with a camera of their own that wasn't the frame's; pictures the window had no image to spare for.)
static COUNTS: [AtomicU64; 18] = [const { AtomicU64::new(0) }; 18];

pub fn set(n: u32) {
    let n = if n == AUTO { n } else { n.min(MOST) };
    if MODE.swap(n, Relaxed) != n {
        crate::info!("render: between: {} pictures between two frames from now on", if n == AUTO { "as many as there is room for".into() } else { n.to_string() });
        // (The window needs more images, or fewer.)
        crate::gpu::vk::window::RESIZED.store(true, SeqCst);
    }
}

/// The player's setting. (`DS_RENDER_BETWEEN` holds over it for the whole run.)
pub fn choose(on: bool) {
    static LAST: AtomicU32 = AtomicU32::new(u32::MAX);
    if super::on() && std::env::var_os("DS_RENDER_BETWEEN").is_none() && LAST.swap(on as u32, Relaxed) != on as u32 {
        set(if on { AUTO } else { 0 });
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
    MODE.load(Relaxed) > 0 && programs().is_some()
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
    /// What the card takes for a frame, and for a picture between.
    work: (f64, f64),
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
        self.work = (card, more);
        self.own = own_time(self.own, busy, each);
        let right = room(self.number, self.own, (card, more), limit());
        // (Soon fewer, more only after a while: the number is to stay the same while the player looks about.)
        if right == self.number {
            self.other = None;
        } else if self.other.get_or_insert(now.0).elapsed().as_millis() >= if right > self.number { 500 } else { 150 } {
            (self.number, self.other) = (right, None);
        }
        self.number
    }
}

/// What the engine takes for a frame by itself, from what was held for it so far: a frame came every `each` milliseconds with the card at work for
/// `busy` of them. Told only while the card has room to spare: near its limit it is what holds the frames up, and the pictures between with it.
/// (Until 2026-12-23 told up to 85 % of the card: every picture more made the engine look slower and so gave room for another, three of
/// them halved its 29 frames a second beside other ports, run 20261223-101615.)
fn own_time(own: f64, busy: f64, each: f64) -> f64 {
    if own == 0.0 {
        each
    } else if busy < 0.7 * each {
        own * 0.9 + each * 0.1
    } else {
        own.min(each)
    }
}

/// The most pictures a second: the limit that is set, and the display's own rate (every picture is on it for a refresh at least: `present::how`).
fn limit() -> f64 {
    use crate::gpu::tune;
    let set = if tune::uncapped() { f64::MAX } else { Some(tune::frame_cap()).filter(|&f| f > 0).map_or(59.94, |f| f as f64) };
    set.min(display().unwrap_or(f64::MAX))
}

fn display() -> Option<f64> {
    crate::displayclock::snapshot().map(|s| if s.mode_hz > 0 { s.mode_hz as f64 } else { 1.0 / s.period.as_secs_f64() })
}

/// Pictures shown from one of the engine's frames to the next, that one among them, while their number goes by the room there is: the pace of
/// the engine's frames is theirs, so that the pictures between have moments of their own (`hle::libs::videoout`). 1: none.
static SHARE: AtomicU32 = AtomicU32::new(1);
pub fn share() -> u32 {
    SHARE.load(Relaxed)
}
/// The least time from one of the engine's frames to the next where no limit is set: so long that the display can show what comes between.
pub fn least_apart() -> Duration {
    match (share(), display()) {
        (n @ 2.., Some(hz)) => Duration::from_secs_f64(n as f64 / hz),
        _ => Duration::ZERO,
    }
}

/// How many pictures to put in between. The engine takes `own` milliseconds for a frame by itself, the card `work` for it and for each one between, and
/// no more than `limit` a second are shown. One more is right
/// - where nearly a third more pictures are shown with it,
/// - and where neither the card's work for it nor the limit's share hold the engine's own frames up much (an eighth longer at most), or they
///   still come sixty times a second, as on the console: 66 of them with 66 between, 132 pictures, are better than 82 alone (the courtyard beside
///   another port, 2026-12-23), and 82 with one between fill a 165 Hz display evenly, where 90 alone come after one refresh and after two by turns.
///
/// What there is `now` stays where it wouldn't come: the number is not to change all the time.
fn room(now: usize, own: f64, work: (f64, f64), limit: f64) -> usize {
    let own = own.max(work.0);
    // The engine's own frame with so many between: by the card's work, and held for the limit; what is shown then.
    let with = |n: usize| own.max(work.0 + n as f64 * work.1).max((n + 1) as f64 * 1e3 / limit);
    let shown = |n: usize| (n + 1) as f64 / with(n);
    let right = |n: usize| {
        let (more, longer, least) = if n > now { (1.3, 1.12, 16.9) } else { (1.12, 1.3, 17.6) };
        with(n) <= (own * longer).max(least) && shown(n) >= shown(n - 1) * more
    };
    (1..=MOST as usize).take_while(|n| right(*n)).last().unwrap_or(0)
}

// --- The view's edges ---------------------------------------------------------------------------------------------------------

/// The main view's constants of the frame the engine is making (`jitter`), and how much wider its view is to be for what comes between that
/// frame and the next: radians to every side.
static VIEW: AtomicU64 = AtomicU64::new(0);
static WIDER: AtomicU32 = AtomicU32::new(0);

/// A frame's camera is known, and the one before it. The engine leaves out what this frame doesn't see before the next camera is known, so it is
/// taken to go on as it went, somewhat faster; with that much more to every side nothing is missing along the edge it turns to.
pub fn turned(constants: u64, now: &crate::jitter::Cam, last: Option<&crate::jitter::Cam>) {
    let (far, turned) = last.map_or((0.0, 0.0), |l| between::apart(&rows(l), &rows(now)));
    VIEW.store(constants, Relaxed);
    WIDER.store(wider(far, turned).to_bits(), Relaxed);
}

/// (Something two metres away goes by at the side as fast as the way says.)
fn wider(far: f32, turned: f32) -> f32 {
    if far > FAR.0 || turned > FAR.1 { 0.0 } else { (0.3 + 1.25 * turned).to_radians() + (far / 2.0).atan() }
}

/// eboot+0x99b170 entry (`titlefix`): rsi a view's matrix (three rows), rdx its projection (four columns). Of the main view's the planes are
/// made from a wider projection.
pub extern "sysv64" fn widen(regs: *const u64, _arg: u32) {
    let vc = VIEW.load(Relaxed);
    if vc == 0 || MODE.load(Relaxed) == 0 || !super::on() {
        return;
    }
    // SAFETY: the engine's own objects at the entry of its function; `regs` is the trampoline's save area, which it restores rdx from.
    unsafe {
        let (rsi, rdx) = (*regs.add(6), *regs.add(2));
        let same = |a: u64, b: u64, n: usize| a == b || (0..n).all(|k| *((a + 4 * k as u64) as *const u32) == *((b + 4 * k as u64) as *const u32));
        // (Its matrix at +0xc4 and its projection at +0xc of its constants, or a copy of them.)
        if !same(rsi, vc + 0xc4, 12) || !same(rdx, vc + 0xc, 16) {
            return;
        }
        thread_local!(static P: std::cell::UnsafeCell<[f32; 16]> = const { std::cell::UnsafeCell::new([0.0; 16]) });
        P.with(|p| {
            let p = &mut *p.get();
            *p = *(rdx as *const [f32; 16]);
            opened(p, f32::from_bits(WIDER.load(Relaxed)));
            *(regs as *mut u64).add(2) = p.as_ptr() as u64;
        });
    }
}

/// A projection (its columns one after another) that sees `more` radians further to every side.
fn opened(p: &mut [f32; 16], more: f32) {
    for r in 0..2 {
        let half = (1.0 / p[5 * r].max(1e-3)).atan();
        let k = 1.0 / ((half + more).min(1.5).tan() * p[5 * r]);
        (0..4).for_each(|c| p[4 * c + r] *= k);
    }
}

// --- Which work comes again ---------------------------------------------------------------------------------------------------

/// What a compute program of the engine's is here.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum What {
    Once,
    /// (One of `KNOWN`, or any other.)
    Again(Option<Step>),
    /// Makes an image smaller: the picture's again, others' not.
    Smaller,
    /// The engine's copy, the step that skins a mesh.
    Copies,
    Skins,
    /// Draws particles.
    Particles,
}

/// A step among those that come again whose own table matters. (Which: read off two kept frames in a row, 2026-12-23; `--follows` of the redraw
/// tool, local-data/scripts/newr/carried2.py.)
struct Known {
    /// How its name begins.
    name: &'static str,
    /// Where it names a result the next frame reads, and where the frame before's, which it reads itself: the two take turns. (None: there is one
    /// alone, or the other isn't named here.)
    hands_on: Option<(u64, Option<u64>)>,
    /// What else in it is to be made anew, and where.
    holds: Option<(Kind, u64)>,
}

/// One of `KNOWN`.
type Step = u8;

const KNOWN: [Known; 11] = [
    Known { name: "temporalaa/cs_main", hands_on: Some((0x100, Some(0x90))), holds: None },
    Known { name: "hbao/cs_main", hands_on: Some((0xc0, Some(0x80))), holds: None },
    Known { name: "depthsharedprep/cs_main", hands_on: Some((0x40, None)), holds: None },
    Known { name: "depthoffield/cs_dofamount_", hands_on: Some((0x470, Some(0x410))), holds: None },
    Known { name: "ssrcreaterays/", hands_on: Some((0x60, None)), holds: None },
    Known { name: "ssrraymarch/", hands_on: Some((0x180, Some(0x140))), holds: None },
    Known { name: "fogscatter/cs_scatter", hands_on: Some((0x1a0, Some(0x110))), holds: Some((Kind::Rows(3), 0)) },
    Known { name: "ambientshadowocclusioncull/", hands_on: None, holds: Some((Kind::Rows(4), 0)) },
    Known { name: between::FOG.0, hands_on: None, holds: Some((Kind::Fog, between::FOG.1 as u64)) },
    Known { name: between::PROBES.0, hands_on: None, holds: Some((Kind::Probes, between::PROBES.1 as u64)) },
    Known { name: "motionblursetup/", hands_on: None, holds: Some((Kind::Blur, 0)) },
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
        let wanted = |folder: &str| folder.starts_with(COPIES) || between::SKINS.starts_with(folder) || between::PARTICLES.starts_with(folder) || between::REPEATS.iter().any(|r| r.split('/').next() == Some(folder));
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
            } else if name.starts_with(between::PARTICLES) {
                What::Particles
            } else if between::repeats(name) && between::makes_smaller(name) {
                What::Smaller
            } else if between::repeats(name) {
                What::Again(KNOWN.iter().position(|k| name.starts_with(k.name)).map(|k| k as Step))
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
    /// The tables of the steps that matter; those of the particles' passes.
    tables: Vec<(Step, u64)>,
    passes: Vec<u64>,
    /// Records of moving things, by where on the card: where the processor's lies.
    things: HashMap<u64, u64>,
    /// Skinned meshes: where their corners are, where they were, how many.
    skins: Vec<(u64, u64, u32)>,
    /// What all of these held when the frame's commands were gone through, by where it lies. (The pictures are made after the frame's flip. The engine may have written
    /// something else there by then.)
    words: HashMap<u64, Vec<u32>>,
}

impl Seen {
    /// `n` dwords at `a` as they are now, for later.
    fn keep(&mut self, a: u64, n: usize) {
        if self.words.get(&a).is_none_or(|w| w.len() < n) {
            let mut w = vec![0u32; n];
            if read(a, &mut w) {
                self.words.insert(a, w);
            }
        }
    }

    fn read(&self, a: u64, out: &mut [u32]) -> bool {
        match self.words.get(&a) {
            Some(w) if w.len() >= out.len() => {
                out.copy_from_slice(&w[..out.len()]);
                true
            }
            _ => false,
        }
    }

    fn floats(&self, a: u64, n: usize) -> Option<Vec<f32>> {
        let w = self.words.get(&a)?.get(..n)?;
        Some(w.iter().map(|x| f32::from_bits(*x)).collect())
    }

    /// The records a buffer's descriptor at `at` names, `each` dwords one: where they lie, how many.
    fn named(&self, at: u64, each: usize) -> Option<(u64, usize)> {
        let mut w = [0u32; 4];
        let b = self.read(at, &mut w).then(|| between::buffer(&w)).flatten().filter(|b| b.1 as usize == 4 * each && b.2 > 0 && b.2 <= 1024)?;
        Some((b.0, b.2 as usize))
    }

    /// What stands in a table at `at`, kept: a buffer's descriptor with the records it names, or the numbers themselves.
    fn keep_kind(&mut self, kind: Kind, at: u64) {
        let (each, many) = kind.size();
        if !many {
            self.keep(at, each);
            return;
        }
        self.keep(at, 4);
        if let Some((a, n)) = self.named(at, each) {
            self.keep(a, each * n);
        }
    }

    /// (While the watch is on.) What of it isn't there any more as it was: said the first times.
    fn check(&self, view: u64) {
        static SAID: AtomicU32 = AtomicU32::new(0);
        for (&a, was) in &self.words {
            let mut now = vec![0u32; was.len()];
            let read = read(a, &mut now);
            let Some(k) = (0..was.len()).find(|&k| !read || was[k] != now[k]) else { continue };
            COUNTS[17].fetch_add(1, Relaxed);
            if SAID.fetch_add(1, Relaxed) < 24 {
                let off = was.iter().zip(&now).filter(|x| x.0 != x.1).count();
                let what = [
                    (self.tables.iter().any(|t| (t.1..t.1 + 0x600).contains(&a)), "in a step's table"),
                    (self.others.contains(&a), "a compute queue's view"),
                    (self.passes.contains(&a), "a pass's table"),
                    (self.things.values().any(|t| *t == a), "a thing's record"),
                    (was.len() == between::DWORDS, "a view's block"),
                ];
                let what = what.iter().find(|w| w.0).map_or("records", |w| w.1);
                crate::info!("render: between: view {view}: {what} at {a:#x}, {} dwords, written over before its pictures were made: {off} of them, the first {k} ({:#x}, now {:#x})", was.len(), was[k], now[k]);
            }
        }
    }
}

/// What a frame brought to the card of what moves. (Some things aren't brought every frame, far ones above all: with nothing from the frame right
/// before, the two places a record names are further apart than one frame's way.)
#[derive(Default)]
struct Moved {
    skins: std::collections::HashSet<u64>,
    /// (Both places of each record.)
    things: HashMap<u64, Vec<f32>>,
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
    written: agc::depths::Written,
    plan: Option<Plan>,
    index: i32,
    number: u64,
    /// The camera a frame before, by number; what moved then: where each skinned mesh's corners were put, where each thing's record said it is.
    last: Option<(u64, Rows)>,
    moved: Moved,
    /// Images for what is put aside, by what they are for; the corners of skinned meshes; the program for those.
    aside: Vec<(Step, Image)>,
    corners: Option<Buffer>,
    onward: Option<Pipeline>,
    /// Particles that belong to the camera: the program for them, and what it finds.
    cards: Option<(Pipeline, Buffer)>,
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
    let state = g.get_or_insert_default();
    let (s, written) = (&mut state.seen, &mut state.written);
    let target = |s: &Seen, base: u64, size: (u32, u32)| s.size.0 != 0 && between::of_the_picture(size, s.size) && (base == 0 || base != LAYER.load(Relaxed));
    match op {
        Op::Dispatch { .. } | Op::DispatchIndirect { .. } => {
            let groups = if let Op::Dispatch { groups, .. } = op { groups[0] } else { 0 };
            let r = regs.compute();
            match p.what(r.address) {
                What::Once | What::Particles => false,
                What::Copies => {
                    let (from, to) = (pointer(&r.user, 0), pointer(&r.user, 4));
                    let mut n = [0u32; 2];
                    let count = pointer(&r.user, 8);
                    let any = read(count, &mut n);
                    if any && n[0] as usize == between::THING && n[1] >= n[0] && to >= super::buffers::FROM {
                        s.things.insert(to, from);
                        s.keep(from, 24);
                    }
                    if queue == agc::tape::GRAPHICS && any && n[0] as usize == between::DWORDS {
                        (s.to, s.from) = (to, from);
                        s.keep(from, between::DWORDS);
                        s.keep_kind(Kind::Lights, from + between::LIGHTS_AT as u64);
                        if let Some(z) = floats(from + 0x2a0, 2).filter(|z| z.iter().all(|x| (1.0..=16384.0).contains(x))) {
                            s.size = (z[0] as u32, z[1] as u32);
                        }
                    }
                    // (A small one for a step that comes again: its counters as they were. Never into what the processor reads.)
                    to >= super::buffers::FROM && next().is_some_and(|a| matches!(p.what(a), What::Again(_) | What::Smaller))
                }
                What::Skins => {
                    // (Its user data points to its tables; one of them names what it writes.)
                    let mut u = [0u32; 8];
                    let mut t = [0u32; 0x180 / 4];
                    if read(pointer(&r.user, 0), &mut u) {
                        let found = (0..4).map(|k| pointer(&u, 2 * k)).filter(|&a| a & 3 == 0 && a >= rdna::translate::PT_BASE).find_map(|a| read(a, &mut t).then(|| between::skinned(&t, groups)).flatten());
                        match found {
                            Some(x) => s.skins.push(x),
                            None => drop(COUNTS[11].fetch_add(1, Relaxed)),
                        }
                    }
                    false
                }
                // (Until 2026-12-23 told by the queue: the water's were in the first compute queue in every frame read till then. The engine gives its work to
                // whichever is free: in 1-2 the characters' soft shadows are in that one, and were missing in every picture between.)
                What::Smaller => {
                    let l = written.images(&super::GameHost, &r);
                    s.size.0 != 0 && !l.is_empty() && l.iter().all(|t| between::of_the_picture((t.width, t.height), s.size))
                }
                What::Again(step) => {
                    let mut u = [0u32; 4];
                    if read(pointer(&r.user, 0), &mut u) {
                        let (view, table) = (pointer(&u, 0), pointer(&u, 2));
                        if view != s.to && view != 0 && !s.others.contains(&view) {
                            s.others.push(view);
                            s.keep(view, between::DWORDS);
                        }
                        if let Some(k) = step
                            && !s.tables.contains(&(k, table))
                        {
                            s.tables.push((k, table));
                            let known = &KNOWN[k as usize];
                            for at in known.hands_on.iter().flat_map(|h| [Some(h.0), h.1]).flatten() {
                                s.keep(table + at, 8);
                            }
                            if let Some((kind, at)) = known.holds {
                                s.keep_kind(kind, table + at);
                            }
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
            // (What goes to the display is of the picture, whatever its shape.)
            if color != 0 && s.size.0 != 0 && crate::hle::libs::videoout::is_display_buffer(color) {
                true
            } else if color != 0 {
                target(s, color, ((a >> 14 & 0x3FFF) + 1, (a & 0x3FFF) + 1))
            } else { target(s, 0, ((z & 0x3FFF) + 1, (z >> 16 & 0x3FFF) + 1)) }
        }
        Op::Private { op: agc::tape::CLEAR_COLOR | agc::tape::CLEAR_DEPTH, .. } => target(s, w[0] as u64 | (w[1] as u64) << 32, (w[2], w[3])),
        _ => false,
    }
}

/// `agc::build::Host::watches`: the programs that draw particles.
pub fn watches(program: u64) -> bool {
    programs().is_some_and(|p| p.what(program) == What::Particles)
}

/// `agc::build::Host::watched`: such a draw's pass.
pub fn watched(regs: &Regs) {
    let v = agc::draws::Stage::both(regs).0;
    let mut u = [0u32; 2];
    if !read(pointer(&v.user, 0), &mut u) {
        return;
    }
    let t = pointer(&u, 0);
    let mut g = STATE.lock();
    let s = &mut g.get_or_insert_default().seen;
    if !s.passes.contains(&t) {
        s.passes.push(t);
        s.keep_kind(Kind::Rows(4), t);
        s.keep(t + between::PARTICLE_RECORDS.0, 4);
    }
}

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

/// Where the engine has the end of a frame written, two places in turn (its backend, eboot+0x2f65f58, +0x8e8 and +0x8f0); 0: not known yet.
static ENDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether this label tells the engine that a frame is over: it uses the frame's memory again from then on (0x904090 at the beginning of its render job), so
/// it hears it only once the pictures after that frame are drawn. `DS_RENDER_HOLDEND=0`: at once, to compare.
pub fn ends_frame(addr: u64) -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    addr != 0 && ENDS.iter().any(|e| e.load(Relaxed) == addr) && !*OFF.get_or_init(|| std::env::var("DS_RENDER_HOLDEND").is_ok_and(|v| v.trim() == "0"))
}

/// The engine's frame that was just flipped is number `number` in the window, from display buffer `index`.
pub fn flipped(index: i32, number: u64) {
    // (The backend's own two pointers, made once; looked up while they aren't there.)
    if ENDS[1].load(Relaxed) == 0 {
        let mut w = [0u32; 2];
        let at = |w: [u32; 2]| w[0] as u64 | (w[1] as u64) << 32;
        if read(crate::own::base() + 0x2f65f58, &mut w) && at(w) != 0 {
            let backend = at(w);
            for (k, e) in ENDS.iter().enumerate() {
                if read(backend + 0x8e8 + 8 * k as u64, &mut w) {
                    e.store(at(w), Relaxed);
                }
            }
            crate::info!("render: between: the engine's frames end at {:#x} and {:#x}", ENDS[0].load(Relaxed), ENDS[1].load(Relaxed));
        }
    }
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
    let room = s.room.frame();
    let n = match MODE.load(Relaxed) {
        AUTO => room,
        n => n as usize,
    };
    SHARE.store(if MODE.load(Relaxed) == AUTO { 1 + n as u32 } else { 1 }, Relaxed);
    COUNTS[10].fetch_add(1, Relaxed);
    let give_up = |k: usize| {
        COUNTS[k].fetch_add(1, Relaxed);
        0
    };
    if n == 0 || s.number == 0 {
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
    let cut = before.is_none_or(|l| {
        let d = between::apart(&l, &a);
        d.0 > FAR.0 || d.1 > FAR.1
    });
    // (How much more the next one sees to every side.)
    let wider = next.as_ref().map_or(1.0, |c| (c.fov_y / 2.0).tan() / (p.cam.fov_y / 2.0).tan());
    if far > FAR.0 || turned > FAR.1 || !(0.8..1.25).contains(&wider) {
        COUNTS[5].fetch_add(1, Relaxed);
        return Some(Vec::new());
    }
    COUNTS[if next.is_some() { 1 } else { 2 }].fetch_add(1, Relaxed);
    let t = Instant::now();
    let (known, view) = (next.is_some(), p.view);
    if super::watching::on() {
        p.seen.check(view);
    }
    let l = s.make(&p, &a, &b, wider, cut).unwrap_or_else(|e| {
        static SAID: AtomicU32 = AtomicU32::new(0);
        if SAID.fetch_add(1, Relaxed) < 8 {
            crate::warn!("render: between: no pictures: {e}");
        }
        COUNTS[6].fetch_add(1, Relaxed);
        Vec::new()
    });
    COUNTS[7].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
    let mut m = MADE.lock();
    for (k, x) in l.iter().enumerate() {
        let how = format!(
            "between, {} of {} after view {view}, the next camera {}, the engine at view {}, waited for {:.1} ms, made in {:.1}, {far:.3} m and {turned:.2} degrees on, {} blocks of the view, {} tables",
            k + 1, l.len(), if known { "known" } else { "not known" }, crate::jitter::mark().saturating_sub(1), waited.as_secs_f64() * 1e3, t.elapsed().as_secs_f64() * 1e3, x.views.len(), p.seen.tables.len()
        );
        m.push_back((x.ticket & !TICKET, how));
        if m.len() > 128 {
            m.pop_front();
        }
    }
    drop(m);
    Some(l)
}

/// How the last pictures were made, by their numbers (`watching`: what a fault in one goes with).
static MADE: Mutex<std::collections::VecDeque<(u64, String)>> = Mutex::new(std::collections::VecDeque::new());

/// How picture `number` was made; None: not one between two frames, or long ago.
pub fn told(number: u64) -> Option<String> {
    MADE.lock().iter().rev().find(|m| m.0 == number).map(|m| m.1.clone())
}

/// `DS_RENDER_BETWEEN_WITHOUT=<what>+<what>` (diagnosis; `betweenwithout` on the control channel): left as the frame has it in the pictures between, to find
/// which of them a fault comes from: `lights`, `fog`, `probes`, `rows`, `blur`, `others`, `things`, `skins`, `cards`, `carried`.
fn without(what: &str) -> bool {
    let l = LEFT_OUT.lock();
    let all = l.as_deref().map_or_else(|| std::env::var("DS_RENDER_BETWEEN_WITHOUT").unwrap_or_default(), str::to_string);
    all.split('+').any(|w| w.trim() == what)
}
static LEFT_OUT: Mutex<Option<String>> = Mutex::new(None);

pub fn leave_out(l: &str) {
    *LEFT_OUT.lock() = Some(l.to_string());
}

// --- Making them -------------------------------------------------------------------------------------------------------------

/// A skinned mesh: where its corners are and were, where those are kept meanwhile (the card's addresses), how many numbers; whether it goes on (it was
/// skinned in the frame before too).
struct Skin {
    guest: u64,
    now: u64,
    before: u64,
    aside: u64,
    count: u32,
    goes_on: bool,
}

/// A thing that moved: its record on the card, where it is and was (three rows each); whether it goes on.
struct Thing {
    at: agc::space::Place,
    offset: u64,
    old: Vec<f32>,
    goes_on: bool,
}

impl Thing {
    /// The record's two places for a picture a part `f` of the way to the next frame: there, and where this frame has it.
    fn on(&self, f: f32) -> Vec<f32> {
        let place = |v: &[f32]| -> Rows { std::array::from_fn(|r| std::array::from_fn(|c| v[4 * r + c])) };
        let now = &self.old[..12];
        let there = self.goes_on.then(|| between::onward(&place(now), &place(&self.old[12..]), f)).flatten();
        let mut v = there.map_or_else(|| now.to_vec(), |m| m.as_flattened().to_vec());
        v.extend_from_slice(now);
        v
    }
}

/// A stretch of the game's memory the card has its own copy of, with what is in it now.
struct Stretch {
    guest: u64,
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

/// The stretch at `a` that holds `old`.
fn stretch(a: u64, old: Vec<f32>) -> Option<Stretch> {
    let (at, offset) = card(a, 4 * old.len() as u64)?;
    Some(Stretch { guest: a, at, offset, old })
}

/// What stands in a table and is made anew for a picture.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    View,
    Lights,
    Fog,
    Probes,
    /// So many rows from the world through the view.
    Rows(u8),
    /// How long the blur of what moved is for how far it went since the picture before: as long as in the engine's own frames.
    Blur,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::View => "view",
            Kind::Lights => "lights",
            Kind::Fog => "fog",
            Kind::Probes => "probes",
            Kind::Rows(_) => "rows",
            Kind::Blur => "blur",
        }
    }

    /// The numbers of one record, and whether a buffer's descriptor names many of them (else they stand in the table itself).
    fn size(self) -> (usize, bool) {
        match self {
            Kind::View => (between::DWORDS, false),
            Kind::Lights => (between::LIGHT, true),
            Kind::Fog => (between::FOG_RECORD, true),
            Kind::Probes => (between::PROBE, true),
            Kind::Rows(n) => (4 * n as usize, false),
            Kind::Blur => (2, false),
        }
    }

    /// Whether these numbers stand in the terms of the camera `from`, so that they are made anew.
    fn ours(self, b: &[f32], from: &Rows) -> bool {
        match self {
            Kind::Lights => between::light(b, from).is_some(),
            Kind::Fog => between::fog(b, from),
            Kind::Probes => between::probe(b, from),
            _ => true,
        }
    }
}

/// Where a picture between looks from, a part `f` of the way from this frame's camera (`from`) to the next one's, and how much further to every side
/// than this frame's (the angle of view may be on its way too).
struct There {
    from: Rows,
    to: Rows,
    f: f32,
    wider: f32,
}

/// `old` for a picture between.
fn renewed(kind: Kind, old: &[f32], &There { ref from, ref to, f, wider }: &There) -> Vec<f32> {
    let mut v = old.to_vec();
    match kind {
        Kind::View => {
            // (One of another camera's stays.)
            if let Some(c) = between::camera(&v) {
                let (far, turned) = between::apart(&c.back, from);
                if far < 0.01 && turned < 0.05 {
                    between::zoom(&mut v, wider);
                    between::turn(&mut v, to, &c.back);
                    between::zoom_before(&mut v, wider);
                    v[between::TIME_BEFORE] = v[between::TIME];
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
        Kind::Rows(_) => {
            between::from_the_world_anew(&mut v, from, to);
            between::zoom_rows(&mut v, wider);
        }
        Kind::Blur => v.iter_mut().for_each(|x| *x /= f),
    }
    v
}

/// An image the next frame reads this one's results in, and where they are meanwhile: the image that has the frame before's, or one of ours
/// (`State::aside`).
struct Carried {
    tex: Arc<Tex>,
    past: Result<Arc<Tex>, usize>,
}

impl State {
    /// From the frame's camera `a` to the next one's `b`, which sees `wider` as far to every side. `cut`: the frame before looked from somewhere else, and what
    /// moved since then didn't get there on its way.
    fn make(&mut self, p: &Plan, a: &Rows, b: &Rows, wider: f32, cut: bool) -> Result<Vec<Picture>, String> {
        let gpu = super::gpu().ok_or("no device")?;
        let to = card(p.seen.to, 4 * between::DWORDS as u64).ok_or("the view's block isn't on the card")?;
        // The view's blocks, by the pieces they are for; what is renewed where it lies.
        let marks: Vec<(u64, Vec<f32>)> = p.seen.marks.iter().filter_map(|&m| Some((m, p.seen.floats(m, between::DWORDS)?))).collect();
        let main = marks.iter().find(|m| between::camera(&m.1).is_some_and(|c| { let d = between::apart(&c.back, a); d.0 < 0.01 && d.1 < 0.05 })).ok_or("no block of the frame's camera")?;
        // (The block's own numbers: what its lights and the rest were worked out from.)
        let from = between::camera(&main.1).unwrap().back;
        let mut there: Vec<(Kind, Stretch)> = Vec::new();
        for &o in p.seen.others.iter().filter(|_| !without("others")) {
            // (Some steps have something else in that place.)
            if let Some(s) = p.seen.floats(o, between::DWORDS).filter(|v| between::camera(v).is_some()).and_then(|v| stretch(o, v)) {
                there.push((Kind::View, s));
            }
        }
        let mut table = |kind: Kind, at: u64| {
            let (each, many) = kind.size();
            let (a, n) = if many { p.seen.named(at, each).unwrap_or_default() } else { (at, 1) };
            let Some(old) = p.seen.floats(a, each * n).filter(|_| n > 0 && !without(kind.name())) else { return };
            if matches!(kind, Kind::Rows(_)) && !between::from_the_world(&old, &from) {
                COUNTS[15].fetch_add(1, Relaxed);
                return;
            }
            // (A descriptor names more records than there are: behind the last lies something else. Those alone that stand in the camera's terms, as they follow one another.)
            let ours = |k: usize| kind.ours(&old[each * k..each * (k + 1)], &from);
            let mut k = 0;
            while k < n {
                let to = (k..n).find(|&j| !ours(j)).unwrap_or(n);
                if to > k {
                    if let Some(s) = stretch(a + 4 * (each * k) as u64, old[each * k..each * to].to_vec()).filter(|s| !there.iter().any(|t| t.1.guest == s.guest)) {
                        there.push((kind, s));
                    }
                }
                k = to + 1;
            }
        };
        table(Kind::Lights, main.0 + between::LIGHTS_AT as u64);
        for &(k, t) in &p.seen.tables {
            if let Some((kind, at)) = KNOWN[k as usize].holds {
                table(kind, t + at);
            }
        }
        p.seen.passes.iter().for_each(|&t| table(Kind::Rows(4), t));
        // Things that moved, by their records; skinned meshes.
        let mut things: Vec<Thing> = Vec::new();
        let mut moved = Moved { skins: p.seen.skins.iter().map(|s| s.0).collect(), ..Moved::default() };
        for (&to, &from) in &p.seen.things {
            let (Some((at, offset)), Some(old)) = (card(to, 96), p.seen.floats(from, 24)) else { continue };
            moved.things.insert(to, old.clone());
            if old[..12] != old[12..] {
                let place = |v: &[f32]| -> Rows { std::array::from_fn(|r| std::array::from_fn(|c| v[4 * r + c])) };
                let goes_on = !cut && self.moved.things.get(&to).is_some_and(|l| l[..12] == old[12..] && !between::jumped(&place(&old), &place(l), &place(&l[12..])));
                things.push(Thing { at, offset, old, goes_on });
            }
        }
        if without("things") {
            things.clear();
        }
        let skins = self.skins(gpu, if without("skins") { &[] } else { &p.seen.skins }, cut)?;
        let records = if without("cards") { None } else { self.records(gpu, &p.seen)? };
        // (Half the view's width and height a metre ahead.)
        let view = between::camera(&main.1).map_or([0.0; 2], |c| [0, 1].map(|k| 1.0 / c.projection[k][k].abs().max(1e-3)));
        self.moved = moved;
        COUNTS[12].fetch_add(things.iter().filter(|t| t.goes_on).count() as u64, Relaxed);
        COUNTS[13].fetch_add(skins.iter().filter(|s| s.goes_on).map(|s| s.count as u64 / 3).sum::<u64>(), Relaxed);
        COUNTS[14].fetch_add(skins.iter().filter(|s| !s.goes_on).count() as u64, Relaxed);
        let carried = if without("carried") { Vec::new() } else { self.carried(p)? };
        let bytes = 4 * (marks.iter().map(|m| m.1.len()).sum::<usize>() + there.iter().map(|t| t.1.old.len()).sum::<usize>() + 24 * things.len()) as u64;
        let mut out = Vec::new();
        for k in 1..=p.n {
            let f = k as f32 / (p.n + 1) as f32;
            let now = There { from, to: between::between(&from, b, f), f, wider: 1.0 + (wider - 1.0) * f };
            let Some((shown, number)) = super::present::more(p.index) else {
                COUNTS[16].fetch_add((p.n + 1 - k) as u64, Relaxed);
                break;
            };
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
                let o = put(&renewed(*kind, &s.old, &now));
                c.copy_buffer(&new, o, s.at.import.buffer(), s.offset, 4 * s.old.len() as u64);
            }
            for t in &things {
                let o = put(&t.on(f));
                c.copy_buffer(&new, o, t.at.import.buffer(), t.offset, 96);
            }
            self.onward(&mut c, &skins, f, if k == 1 { 1 } else { 0 });
            if let Some(r) = records {
                if k == 1 {
                    self.cards(&mut c, r, &from, view, 0);
                }
                self.cards(&mut c, r, &now.to, [now.wider; 2], 1);
            }
            c.buffers(Access::Work, Access::All);
            c.buffers(Access::CopyTo, Access::All);
            c.barriers();
            c.label_end();
            let views = marks
                .iter()
                .map(|(m, old)| Ok((*m, block(gpu, &new, put(&renewed(Kind::View, old, &now)), &to)?)))
                .collect::<Result<Vec<(u64, Submission)>, String>>()?;
            schedule(number, p.of, f);
            out.push(Picture { first: c.finish(), views, shown: Some(shown), last: None, ticket: TICKET | number, own: super::upscale::between(k, p.n, p.view + 1) });
        }
        // After the last one everything is as the frame left it.
        if let Some(l) = out.last_mut() {
            let left = p.seen.floats(p.seen.from, between::DWORDS).ok_or("the view's last block is gone")?;
            let old = gpu.staging_buffer(4 * (left.len() + there.iter().map(|t| t.1.old.len()).sum::<usize>() + 24 * things.len()) as u64)?;
            let mut c = gpu.commands()?;
            c.label("after the pictures in between");
            c.buffers(Access::All, Access::CopyTo);
            c.buffers(Access::All, Access::Work);
            self.aside(&mut c, &carried, true);
            c.barriers();
            let mut at = 0u64;
            let back = there.iter().map(|(_, s)| (&s.old[..], s.at.import.buffer(), s.offset)).chain([(&left[..], to.0.import.buffer(), to.1)]).chain(things.iter().map(|t| (&t.old[..], t.at.import.buffer(), t.offset)));
            for (v, buffer, offset) in back {
                // SAFETY: as above.
                unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, old.ptr().add(at as usize), 4 * v.len()) };
                c.copy_buffer(&old, at, buffer, offset, 4 * v.len() as u64);
                at += 4 * v.len() as u64;
            }
            self.onward(&mut c, &skins, 0.0, 2);
            if let Some(r) = records {
                self.cards(&mut c, r, &from, [1.0; 2], 2);
            }
            c.buffers(Access::Work, Access::All);
            c.buffers(Access::CopyTo, Access::All);
            c.barriers();
            c.label_end();
            l.last = Some(c.finish());
        }
        Ok(out)
    }

    /// The skinned meshes as the program takes them, with room for their corners aside.
    fn skins(&mut self, gpu: &'static gpulayer::Gpu, l: &[(u64, u64, u32)], cut: bool) -> Result<Vec<Skin>, String> {
        let mut out: Vec<Skin> = Vec::new();
        let mut at = 0u64;
        for &(now, before, n) in l {
            let bytes = 12 * n as u64;
            let (Some(a), Some(b)) = (card(now, bytes), card(before, bytes)) else { continue };
            // (One skinned twice in a frame is there once.)
            if out.iter().any(|s| s.guest == now) {
                continue;
            }
            let goes_on = !cut && self.moved.skins.contains(&before);
            out.push(Skin { guest: now, now: a.0.device(now), before: b.0.device(before), aside: at, count: 3 * n, goes_on });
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

    /// Where the particles' records lie on the card, and how many: named by the tables of their passes, all the same.
    fn records(&mut self, gpu: &'static gpulayer::Gpu, seen: &Seen) -> Result<Option<(u64, u32)>, String> {
        let (at, each) = between::PARTICLE_RECORDS;
        let mut w = [0u32; 4];
        let named = seen.passes.iter().find_map(|&t| seen.read(t + at, &mut w).then(|| between::buffer(&w)).flatten().filter(|b| b.1 == each && b.2 > 0 && b.2 <= 1 << 20));
        let Some((a, _, n)) = named else { return Ok(None) };
        let Some((there, _)) = card(a, each as u64 * n as u64) else { return Ok(None) };
        if self.cards.is_none() {
            let words: Vec<u32> = between::CARDS.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            self.cards = Some((gpu.compute(&gpu.module(&words)?, 0)?, gpu.buffer(between::CARDS_FOUND.next_multiple_of(256))?));
        }
        Ok(Some((there.device(a), n)))
    }

    /// Those that belong to the camera (`between::CARDS`): looked for in the frame (`what` 0), put before a picture's camera (1), back (2).
    fn cards(&self, c: &mut Commands, (records, n): (u64, u32), eye: &Rows, view: [f32; 2], what: u32) {
        let Some((p, found)) = &self.cards else { return };
        if what == 0 {
            c.fill_buffer(found, 0, 4, 0);
            c.buffers(Access::CopyTo, Access::Work);
        } else {
            c.buffers(Access::Work, Access::Work);
        }
        c.barriers();
        let mut k = vec![records as u32, (records >> 32) as u32, found.address as u32, (found.address >> 32) as u32];
        k.extend(eye.as_flattened().iter().chain(&view).map(|x| x.to_bits()));
        k.extend([n, what]);
        c.compute(p, &k, if what == 0 { n.div_ceil(64) } else { 1 }, 1, 1);
    }

    /// Their corners a part `f` of their last step further; `what`: 1 for the first picture, 0 for another, 2 back to how they were. (Behind a
    /// barrier; the caller asks for the one after.)
    fn onward(&self, c: &mut Commands, l: &[Skin], f: f32, what: u32) {
        let Some(p) = &self.onward else { return };
        for s in l {
            let a = |x: u64| [x as u32, (x >> 32) as u32];
            let [n, b, k] = [a(s.now), a(s.before), a(s.aside)];
            let f = if s.goes_on { f } else { 0.0 };
            c.compute(p, &[n[0], n[1], b[0], b[1], k[0], k[1], s.count, f.to_bits(), what], s.count.div_ceil(256), 1, 1);
        }
    }

    /// The images the next frame reads of what comes again, each with the one that keeps it meanwhile.
    fn carried(&mut self, p: &Plan) -> Result<Vec<Carried>, String> {
        let (gpu, images) = (super::gpu().ok_or("no device")?, super::images().ok_or("no images")?);
        let mut out: Vec<Carried> = Vec::new();
        let named = |at: u64| {
            let mut w = [0u32; 8];
            p.seen.read(at, &mut w).then(|| images.named(&w)).flatten()
        };
        for &(step, table) in &p.seen.tables {
            let Some((at, before)) = KNOWN[step as usize].hands_on else { continue };
            let Some(tex) = named(table + at).filter(|t| !out.iter().any(|o| Arc::ptr_eq(&o.tex, t))) else { continue };
            let d = &tex.image.desc;
            if let Some(b) = before.and_then(|b| named(table + b)).filter(|b| !Arc::ptr_eq(b, &tex) && b.image.desc == *d) {
                out.push(Carried { tex, past: Ok(b) });
                continue;
            }
            let k = match self.aside.iter().position(|a| a.0 == step) {
                Some(k) if self.aside[k].1.desc == *d => k,
                k => {
                    let i = gpu.image(d)?;
                    let k = k.unwrap_or(self.aside.len());
                    if k < self.aside.len() { self.aside[k].1 = i } else { self.aside.push((step, i)) }
                    k
                }
            };
            out.push(Carried { tex, past: Err(k) });
        }
        Ok(out)
    }

    /// They go there, or `back`. (Behind the barrier the caller asks for; the copies' own end stands with its next one.)
    fn aside(&self, c: &mut Commands, l: &[Carried], back: bool) {
        let ours = |p: &Result<Arc<Tex>, usize>| match p {
            Ok(_) => None,
            Err(k) => Some(&self.aside[*k].1),
        };
        for t in l {
            c.image(&t.tex.image, Access::Work, if back { Access::CopyTo } else { Access::CopyFrom });
            match &t.past {
                Ok(b) => c.image(&b.image, Access::Work, if back { Access::CopyFrom } else { Access::CopyTo }),
                Err(k) => c.image(&self.aside[*k].1, if back { Access::CopyTo } else { Access::Nothing }, if back { Access::CopyFrom } else { Access::CopyTo }),
            }
        }
        c.barriers();
        for t in l {
            let (tex, other) = (&t.tex.image, t.past.as_ref().map_or_else(|_| ours(&t.past).unwrap(), |b| &b.image));
            let d = &tex.desc;
            let r = Region { mip: 0, layer: 0, layers: d.layers.max(1), offset: [0; 3], size: [d.width, d.height, d.depth.max(1)] };
            if back { c.copy_image(other, &r, tex, &r) } else { c.copy_image(tex, &r, other, &r) }
        }
        for t in l {
            c.image(&t.tex.image, if back { Access::CopyTo } else { Access::CopyFrom }, Access::Work);
            if let Ok(b) = &t.past {
                c.image(&b.image, if back { Access::CopyFrom } else { Access::CopyTo }, Access::Work);
            }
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
    /// When the last picture was handed over, and the times from each of the last ones to the next.
    last: Option<Instant>,
    gaps: VecDeque<Duration>,
}

impl Times {
    fn handed_over(&mut self, now: Instant) {
        if let Some(l) = self.last.replace(now) {
            self.gaps.push_back(now - l);
            if self.gaps.len() > 512 {
                self.gaps.pop_front();
            }
        }
    }
    /// In words: how far apart the last pictures were handed over: the middle one of the times, how many of them were a quarter off it, the longest.
    fn said(&self) -> String {
        let mut l: Vec<f64> = self.gaps.iter().map(|g| g.as_secs_f64() * 1e3).collect();
        if l.len() < 32 {
            return String::new();
        }
        l.sort_by(f64::total_cmp);
        let middle = l[l.len() / 2];
        let off = l.iter().filter(|g| (*g - middle).abs() > 0.25 * middle).count();
        format!("; the last {} pictures came {middle:.2} ms apart, {:.0} % of them a quarter off that, the longest {:.1}", l.len(), 100.0 * off as f64 / l.len() as f64, l[l.len() - 1])
    }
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
    let now = Instant::now();
    let mut g = TIMES.lock();
    let t = g.get_or_insert_default();
    t.handed_over(now);
    if MODE.load(Relaxed) == 0 {
        return;
    }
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
        t.handed_over(now);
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
    let (each, gaps) = TIMES.lock().as_ref().map_or((0.0, String::new()), |t| (t.each.as_secs_f64() * 1e3, t.said()));
    let (number, own, work) = STATE.lock().as_ref().map_or((0, 0.0, (0.0, 0.0)), |s| (s.room.number, s.room.own, s.room.work));
    let over = if c(17) > 0 { format!(", {} of the places their steps read written over by the engine before they were made", c(17)) } else { String::new() };
    format!(
        "    render: between: of {} frames {} pictures asked for, those with the next camera known {}, without {}; none for: no camera {}, no block of the view {}, a cut {}, trouble {}, no image of the window's to spare {}; {:.0} us to make a frame's, {:.0} things and {:.0} skinned corners moved on in each ({} skinning steps not understood, {:.1} meshes a frame stay, not skinned in the one before, {:.1} tables with another camera); shown {} at their moment, {} with the frame after them; {each:.2} ms from one frame to the next; by itself the engine takes {own:.1}, the card {:.1} for a frame and {:.1} for a picture between; room for {number}{gaps}{over}\n",
        c(10), c(0), c(1), c(2), c(3), c(4), c(5), c(6), c(16), c(7) as f64 / made, c(12) as f64 / made, c(13) as f64 / made, c(11), c(14) as f64 / made, c(15) as f64 / made, c(8), c(9), work.0, work.1
    )
}

#[cfg(test)]
mod tests {
    use super::{opened, own_time, room, wider};

    #[test]
    fn pictures_between_dont_make_room_for_more() {
        // Beside other ports: the engine takes 34 ms by itself, the card 16.4 for a frame and 16.3 for a picture between.
        let (mut own, mut n) = (0.0, 0);
        for _ in 0..200 {
            let busy = 16.4 + n as f64 * 16.3;
            own = own_time(own, busy, 34f64.max(busy * 1.15));
            n = room(n, own, (16.4, 16.3), 165.0);
        }
        assert!(n == 1 && (own - 34.0).abs() < 1.0, "{n} {own}");
        // An engine that gets slower by itself is seen to.
        (0..60).for_each(|_| own = own_time(own, 30.0, 60.0));
        assert!((own - 60.0).abs() < 1.0);
    }

    #[test]
    fn a_view_with_wider_edges() {
        // 70 degrees across, 43 up and down; two more to every side.
        let (x, y) = (35f32.to_radians(), 21.5f32.to_radians());
        let mut p = [1.0 / x.tan(), 0.0, 0.0, 0.0, 0.0, 1.0 / y.tan(), 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.1, 0.0];
        opened(&mut p, 2f32.to_radians());
        assert!(((1.0 / p[0]).atan().to_degrees() - 37.0).abs() < 1e-3 && ((1.0 / p[5]).atan().to_degrees() - 23.5).abs() < 1e-3);
        assert_eq!((p[11], p[14]), (1.0, 0.1));
        // A camera that stands: a third of a degree; one put somewhere else: nothing lies between.
        assert!((wider(0.0, 0.0).to_degrees() - 0.3).abs() < 1e-4 && wider(5.0, 0.0) == 0.0 && wider(0.05, 3.0).to_degrees() > 4.0);
    }

    #[test]
    fn only_what_there_is_room_for() {
        let none = f64::MAX;
        // The courtyard on a 4090 (2026-12-23): 11 ms of the engine, 6.7 of the card, some 4 more for a picture.
        assert_eq!(room(0, 11.0, (6.7, 4.0), none), 1);
        // The same beside another port: 66 of the engine's and as many between for 82.
        assert_eq!(room(0, 12.2, (9.0, 6.1), none), 1);
        // The card is what holds the engine up: none.
        assert_eq!(room(1, 11.0, (13.0, 8.0), none), 0);
        // A quick card: never more than three.
        assert_eq!(room(0, 16.0, (1.0, 1.0), none), 3);
        // Under a limit: 60 is the engine's own; 120, 144 and 165 are two for each of its frames, which come 60 to 82 times a second; an
        // engine that fills the limit by itself has none.
        assert_eq!([60.0, 120.0, 144.0, 165.0].map(|l| room(0, 11.0, (4.0, 3.0), l)), [0, 1, 1, 1]);
        assert_eq!(room(0, 8.0, (4.0, 3.0), 120.0), 0);
        assert_eq!(room(0, 16.7, (4.0, 3.0), 165.0), 2);
        // What is there stays where it wouldn't come.
        assert_eq!([0, 1].map(|now| room(now, 15.0, (9.0, 8.2), none)), [0, 1]);
    }
}
