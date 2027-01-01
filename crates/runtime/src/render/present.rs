//! The full-native renderer's pictures: into the window, and into files for tests.
//!
//! **The window.** When the builder comes to a flip it asks whether there is room (`room`: an image of the window's to draw on)
//! and has the finished frame drawn into it (`draw`), behind everything of that frame and in the same queue: scaled to the window,
//! sharpened, the performance figures and the port's text box over it. The display's thread then only hands it over when its time
//! has come (`show`, `hle::libs::videoout`): nothing of the card's is waited for there, and no queue of the card's ever waits for the
//! window. The window's images are taken ahead, so a frame finds one ready unless the display is slower than the game: then the
//! flip waits, and with it the game's next frames.
//!
//! **Generated pictures** (`super::generate`) are drawn with the finished one that follows them, each into an image of its own, and are handed over first: the first at the
//! finished one's time, the others and then that one at their shares of the time to the next picture.
//!
//! What the window needs it gets at the next flip: images of its new size, HDR10's or an ordinary display's terms as the game's
//! own picture has them, the screen for itself (exclusive fullscreen), and new ones where the driver takes no frames any more
//! (players' issue 1 with 0.1: it said the device was lost for 24 s while the card worked on, until the window let go of the screen).
//!
//! **Files.** `shot` reads the display buffer's image back; `window_shot` what reached the window; `burst` that of so many frames in a
//! row, for finding what is wrong for one frame only.

use gpulayer::{Access, Refusal, Region, Showing};
use parking_lot::Mutex;
use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::time::{Duration, Instant};

/// Shots written, refused.
static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

// --- The window -------------------------------------------------------------------------------------------------------------

struct Window {
    swap: gpulayer::Swapchain,
    screen: screen::Screen,
    /// Images of the window's taken for the next picture: one, and one for each that is generated before it.
    hand: Vec<usize>,
    /// It has to be made again: the driver says so.
    changed: bool,
    lost: bool,
    /// The figures and the text box as last drawn.
    small: [Option<screen::Small>; 2],
    /// The display buffers' images, a place in the table and a view for each. (Let go of in this order.)
    seen: Vec<(gpulayer::Slots, gpulayer::View, Arc<agc::images::Tex>)>,
    trouble: Trouble,
    said: (u32, u32, u32, u32),
}

/// The player's Sharpening (a float's bits, 0 off): how strongly the picture is sharpened on its way into the window.
pub static SHARPEN: AtomicU32 = AtomicU32::new(0);
fn sharpen() -> f32 {
    let v = f32::from_bits(SHARPEN.load(Relaxed));
    if v.is_finite() && v > 0.0 { v.min(4.0) } else { 0.0 }
}

static WINDOW: Mutex<Option<Window>> = Mutex::new(None);

/// How large the window's pictures are, across in the upper half. 0: none yet.
static INTO: AtomicU64 = AtomicU64::new(0);

/// How large the window's pictures are.
pub fn window() -> Option<(u32, u32)> {
    let v = INTO.load(Relaxed);
    (v != 0).then_some(((v >> 32) as u32, v as u32))
}
/// The window can't be drawn to: said once, the game goes on without.
static NONE: AtomicBool = AtomicBool::new(false);
/// Its surface takes HDR10 pictures.
static OFFERS_HDR: AtomicBool = AtomicBool::new(false);

/// A picture drawn and not handed over yet.
#[derive(Clone, Copy)]
struct Drawn {
    number: u64,
    /// The window's version, its image.
    version: u64,
    image: usize,
    /// So many generated ones come right before it, with the numbers before its own.
    generated: u64,
    /// The engine's frame it is (`latency`; 0: a picture between two, or generated).
    frame: u64,
}

/// Those, the oldest first.
static DRAWN: Mutex<VecDeque<Drawn>> = Mutex::new(VecDeque::new());
/// Pictures of every kind so far; the engine's frames among them.
static NUMBER: AtomicU64 = AtomicU64::new(0);
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// The engine's frames drawn so far.
pub fn frames() -> u64 {
    FRAMES.load(Relaxed)
}

/// Frames handed over, those the window took none of; flips that waited for room; how long handing one over took in all and at
/// most, in microseconds.
static SHOWN: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Frames the driver refused, one after another.
#[derive(Default)]
struct Trouble {
    row: u32,
    since: Option<Instant>,
    tries: u32,
    next: Option<Instant>,
    /// The screen for itself was given up for this session.
    shared: bool,
}

/// So many in a row before the window's images are made again, tries with the screen for itself before it goes on without, and how
/// long the driver may take nothing before the game ends with a message.
const ROW: u32 = 3;
const TRIES: u32 = 3;
const FOR_GOOD: Duration = Duration::from_secs(120);

/// More frames than the display shows are wanted (Frame Rate Limit's Uncapped).
static BEYOND: AtomicBool = AtomicBool::new(false);
pub fn beyond(on: bool) {
    BEYOND.store(on, Relaxed);
}
/// Whether there is no limit at all, not even the display's.
pub fn unlimited() -> bool {
    BEYOND.load(Relaxed) || HURRY.load(Relaxed)
}
/// Whether more pictures may come than the display has refreshes: V-Sync doesn't keep each for one (or there is no limit, and the newest is shown at each).
pub fn free() -> bool {
    BEYOND.load(Relaxed) || V_SYNC.load(Relaxed) != 0
}
/// The player's V-Sync: 0 on, 1 fast (the newest at each refresh), 2 off (at once, torn).
pub static V_SYNC: AtomicU32 = AtomicU32::new(0);
/// A place loads, step by step with every frame: no frame waits for the window, those it has no image for aren't shown. The way the window's pictures are shown stays, though: until 2026-12-26 it went
/// over to the newest at each refresh and back for every load, a new swapchain each time, and the game stood still for a fifth to a quarter of a second as the new place came into view.
static HURRY: AtomicBool = AtomicBool::new(false);
/// How many pictures a second the window gets at the most meanwhile: the player's limit, 0 the display's rate, `u32::MAX` none.
static HURRIED: AtomicU32 = AtomicU32::new(u32::MAX);
pub fn hurry(on: bool, limit: u32) {
    HURRIED.store(limit, Relaxed);
    HURRY.store(on, Relaxed);
}

/// Whether the engine's next frame is to be seen while a place loads. The frames come as fast as they can then, for the loading goes on with each, but the player's limit still says how many are shown (the owner,
/// 2026-12-29): the others aren't drawn into the window. On a line of exact steps, so that as many come as the limit allows whatever the frames' own pace is.
fn seen_while_loading(now: Instant) -> bool {
    static DUE: Mutex<Option<Instant>> = Mutex::new(None);
    if !HURRY.load(Relaxed) {
        return true;
    }
    let rate = match HURRIED.load(Relaxed) {
        u32::MAX => None,
        0 => super::between::display(),
        n => Some(n as f64),
    };
    let Some(rate) = rate else { return true };
    next_of(&mut DUE.lock(), now, Duration::from_secs_f64(super::generate::share() as f64 / rate))
}
/// Whether something that may come every `step` at the most comes `now`; `due`: when it may next.
fn next_of(due: &mut Option<Instant>, now: Instant, step: Duration) -> bool {
    let d = due.unwrap_or(now);
    if now < d {
        return false;
    }
    // (One that came late has the next come sooner, but no more is made up for: frames that come unevenly would lose their turn otherwise, 42 of 59 seen where 60 may be.)
    *due = Some((d + step).max(now));
    true
}

/// How the frames are to be shown now; `hdr`: the game draws for an HDR10 display.
fn how(hdr: bool, shared: bool) -> Showing {
    // (`DS_PRESENT_MODE=mailbox|immediate`: without waiting for the display's refresh, for measurements.)
    static MODE: std::sync::OnceLock<Option<gpulayer::Present>> = std::sync::OnceLock::new();
    let asked = *MODE.get_or_init(|| match std::env::var("DS_PRESENT_MODE").unwrap_or_default().trim() {
        "mailbox" => Some(gpulayer::Present::Newest),
        "immediate" => Some(gpulayer::Present::Immediate),
        _ => None,
    });
    // (With no limit the newest at each refresh, whole, where the player hasn't turned V-Sync off.)
    let tried = gpulayer::WINDOW_TRY.load(Relaxed);
    let set = match V_SYNC.load(Relaxed) {
        2 => gpulayer::Present::Immediate,
        1 => gpulayer::Present::Newest,
        _ if BEYOND.load(Relaxed) => gpulayer::Present::Newest,
        _ => gpulayer::Present::Wait,
    };
    let mode = asked.unwrap_or(if tried & 256 != 0 { gpulayer::Present::Immediate } else { set });
    Showing { mode, hdr, alone: crate::host::window::exclusive_wanted().filter(|_| !shared), more: super::generate::images(super::between::images()) + if tried & 512 != 0 { 2 } else { 0 } }
}

/// The window's surface takes HDR10 pictures (false before its first images).
pub fn hdr10_offered() -> bool {
    OFFERS_HDR.load(Relaxed)
}

impl Window {
    fn new() -> Result<Option<Window>, String> {
        let Some(w) = crate::host::window::get() else { return Ok(None) };
        let gpu = super::gpu().ok_or("no device")?;
        let swap = gpu.swapchain(gpu.surface(w.hinstance, w.hwnd)?)?;
        // (The table's last sampler: the engine's few dozen are numbered from its beginning.)
        let screen = screen::Screen::new(gpu, gpu.samplers_size() - 1)?;
        crate::perfhud::set_device(gpu.caps.vendor, gpu.caps.uuid);
        crate::latency::window(swap.latency());
        Ok(Some(Window { swap, screen, hand: Vec::new(), changed: true, lost: false, small: [None, None], seen: Vec::new(), trouble: Trouble::default(), said: (0, 0, 0, 0) }))
    }

    /// Images for the window as it is now, where it isn't what they were made for.
    fn fit(&mut self, hdr: bool) -> Result<(), String> {
        use crate::host::window;
        let how = how(hdr && (OFFERS_HDR.load(Relaxed) || !self.swap.there()), self.trouble.shared);
        let resized = window::RESIZED.swap(false, SeqCst);
        if !resized && !self.changed && !self.lost && how == self.swap.how {
            return Ok(());
        }
        self.hand.clear();
        if self.lost {
            self.swap.again()?;
            self.lost = false;
        }
        self.changed = true;
        self.changed = !self.swap.resize((window::CLIENT_W.load(Relaxed), window::CLIENT_H.load(Relaxed)), how)?;
        OFFERS_HDR.store(self.swap.offers_hdr, Relaxed);
        // (Said once each: a test's pictures are missing from then on.)
        static AWAY: AtomicBool = AtomicBool::new(false);
        if AWAY.swap(self.changed, Relaxed) != self.changed {
            crate::info!("render: the window {}", if self.changed { "is minimized: its frames go nowhere until it is back" } else { "takes frames" });
        }
        Ok(())
    }

    /// Whether the next frame has an image to go to. (None at all, as in a minimized window: it goes nowhere, nothing waits.)
    fn room(&mut self, hdr: bool) -> bool {
        for _ in 0..2 {
            if let Err(e) = self.fit(hdr) {
                self.refused("new images", Refusal::Other(e));
                return true;
            }
            if self.changed {
                return true;
            }
            match self.fill() {
                Ok(()) => return !self.hand.is_empty(),
                Err(e) => self.refused("an image", e),
            }
            if !self.changed && !self.lost {
                return true;
            }
        }
        true
    }

    /// Takes images for the next picture and those generated before it, as far as the window has them now.
    fn fill(&mut self) -> Result<(), Refusal> {
        while self.hand.len() <= super::generate::wanted() as usize {
            match self.swap.take()? {
                Some(i) => self.hand.push(i),
                None => break,
            }
        }
        Ok(())
    }

    fn refused(&mut self, what: &str, e: Refusal) {
        let e = match e {
            Refusal::Changed => {
                self.changed = true;
                return;
            }
            Refusal::Lost => {
                (self.lost, self.changed) = (true, true);
                "the window's surface is lost".to_string()
            }
            Refusal::Other(e) => e,
        };
        SHOWN[1].fetch_add(1, Relaxed);
        let (t, now) = (&mut self.trouble, Instant::now());
        t.row += 1;
        let since = *t.since.get_or_insert(now);
        if t.row <= 3 || t.row % 300 == 0 {
            crate::error!("render: the window: {what}: {e} ({} in a row)", t.row);
        }
        if now - since >= FOR_GOOD {
            crate::fatal_exit(crate::EXIT_DEVICE_LOST, &format!("the graphics driver has taken none of the game's frames for {} s ({e})", FOR_GOOD.as_secs()));
        }
        if t.row < ROW || t.next.is_some_and(|n| now < n) {
            return;
        }
        if self.swap.alone && t.tries >= TRIES {
            t.shared = true;
            crate::warn!("render: the window: no frames after {} tries with the screen for itself: shown without borders for this session", t.tries);
        } else {
            crate::warn!("render: the window: no frames ({e}, {} in a row): made again (try {})", t.row, t.tries + 1);
        }
        t.tries += 1;
        t.next = Some(now + Duration::from_secs(1 << t.tries.min(5)).min(Duration::from_secs(30)));
        self.changed = true;
    }

    fn well(&mut self) {
        if self.trouble.row > 0 {
            crate::info!("render: the window: frames shown again after {} refused ({} tries)", self.trouble.row, self.trouble.tries);
            self.trouble = Trouble { shared: self.trouble.shared, ..Trouble::default() };
        }
    }

    /// Which of `seen` is a display buffer's image.
    fn place(&mut self, tex: &Arc<agc::images::Tex>) -> Result<usize, String> {
        if let Some(k) = self.seen.iter().position(|s| Arc::ptr_eq(&s.2, tex)) {
            return Ok(k);
        }
        let gpu = super::gpu().ok_or("no device")?;
        // (As it is stored: the values are the display's own.)
        let format = match tex.image.desc.format {
            gpulayer::Format::RGBA8_SRGB => gpulayer::Format::RGBA8,
            gpulayer::Format(91) => gpulayer::Format::BGRA8,
            f => f,
        };
        let view = gpu.view(&tex.image, &gpulayer::ViewDesc { kind: gpulayer::ViewKind::D2, format, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: gpulayer::IDENTITY, usage: gpulayer::usage::SAMPLED })?;
        let slots = gpu.slots(1)?;
        gpu.put(&[(slots.first, &view, false)]);
        if self.seen.len() >= 4 {
            self.seen.remove(0);
        }
        crate::info!("render: the window: a display buffer at {:#x}, {}x{} in format {}", tex.t.base, tex.size(0).0, tex.size(0).1, format.0);
        self.seen.push((slots, view, tex.clone()));
        Ok(self.seen.len() - 1)
    }

    /// The commands that draw the display buffer at `addr` (`hdr10`: it holds such a picture) into an image of the window's, and what is generated before it into others;
    /// which images, in the order they are to be shown. `between`: a picture between two of the engine's.
    fn record(&mut self, addr: u64, hdr10: bool, between: bool) -> Result<(agc::build::Shown, Vec<Drawn>), String> {
        let gpu = super::gpu().ok_or("no device")?;
        let tex = super::images().and_then(|im| im.at(addr)).ok_or("the engine made no texture at the display buffer")?;
        let seen = self.place(&tex)?;
        let (size, window) = (tex.size(0), (self.swap.width, self.swap.height));
        let at = screen::place(size, window);
        let hdr = self.swap.hdr.map(|linear| if linear { screen::Hdr::Linear } else { screen::Hdr::Curve });
        if self.said != (size.0, size.1, window.0, window.1) {
            self.said = (size.0, size.1, window.0, window.1);
            INTO.store((window.0 as u64) << 32 | window.1 as u64, Relaxed);
            crate::info!("render: the window: a picture of {}x{} into {}x{} at {}x{}+{}+{}", size.0, size.1, window.0, window.1, at.width, at.height, at.x, at.y);
        }
        let mut c = gpu.commands()?;
        let tries = gpulayer::WINDOW_TRY.load(Relaxed);
        let mut clock: Vec<u32> = Vec::new();
        let mut note = |c: &mut gpulayer::Commands| {
            if tries & 64 != 0 && let Some(q) = gpu.query(gpulayer::Query::Time) {
                c.note_time(q);
                clock.push(q);
            }
        };
        note(&mut c);
        // (With generated ones before it, it comes as large as it is shown.)
        let slot = self.seen[seen].0.first;
        let finished = super::generate::Finished { tex: &tex, slot, format: self.seen[seen].1.desc.format, hdr: hdr10, between, size: (at.width, at.height) };
        let mut from = super::generate::before(&mut c, &mut self.screen, &finished, self.hand.len().saturating_sub(1));
        let size = if from.is_empty() { size } else { (at.width, at.height) };
        if from.is_empty() {
            from.push(slot);
        }
        let generated = from.len() as u64 - 1;
        c.label("the window");
        // (What lies over it: drawn anew and sent only when it changes.)
        let mut over: [Option<(i32, i32)>; 2] = [None; 2];
        for (k, b) in [figures(at), text_box(at)].into_iter().enumerate() {
            let Some(b) = b else { continue };
            if self.small[k].as_ref().is_none_or(|s| s.key != b.key || s.size != b.size) {
                self.small[k] = Some(self.screen.small(&mut c, &b.px, b.size, b.key)?);
            }
            over[k] = Some(b.at);
        }
        let (mut meets, mut drawn) = (gpulayer::Meets::default(), Vec::new());
        for (k, from) in from.into_iter().enumerate() {
            let own = k as u64 == generated;
            let (number, i) = (NUMBER.fetch_add(1, Relaxed) + 1, self.hand[k]);
            let (image, view, signal) = self.swap.image(i);
            c.image(image, Access::Nothing, Access::Color);
            c.barriers();
            note(&mut c);
            if tries & 16 != 0 {
                self.screen.blank(&mut c, view, window);
            } else {
                self.screen.draw(&mut c, from, if tries & 32 != 0 { window } else { size }, view, window, at, sharpen(), crate::hle::libs::videoout::gamma(), hdr)?;
            }
            for (s, at) in self.small.iter().zip(over) {
                if let (Some(s), Some(at)) = (s, at) {
                    self.screen.over(&mut c, s, view, at, hdr)?;
                }
            }
            c.end();
            note(&mut c);
            let (want, watched) = (wanted(), super::watching::on());
            if !own && (want.is_some() || watched) {
                super::between::tell(number, format!("generated, {} of {generated} before picture {}", k + 1, number + generated - k as u64));
            }
            if (want.is_some() || watched) && self.swap.readable {
                c.image(image, Access::Color, Access::CopyFrom);
                c.barriers();
                if let Some(w) = want {
                    let bytes = window.0 as u64 * window.1 as u64 * crate::render::pixelform::texel_bytes(image.raw().1).max(1) as u64;
                    let back = gpu.readback_buffer(bytes)?;
                    c.copy_from_image(image, &Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [window.0, window.1, 1] }, &back, 0, false);
                    crate::info!("render: the window's frame {number} goes into {}", w.path.file_name().unwrap_or_default().to_string_lossy());
                    BACK.lock().push_back(Back { number, buffer: back, format: image.raw().1, size: window, to: w });
                }
                if watched {
                    super::watching::take(&mut c, image, self.swap.hdr == Some(true), number, between || !own);
                }
                c.image(image, Access::CopyFrom, Access::Present);
            } else {
                if let Some(w) = want {
                    crate::warn!("render: the window's images can't be read: no {}", w.path.display());
                }
                c.image(image, Access::Color, Access::Present);
            }
            meets.signals.push(signal);
            meets.waits.extend(self.swap.gives(i));
            drawn.push(Drawn { number, version: self.swap.version, image: i, generated: if own { generated } else { 0 }, frame: 0 });
        }
        c.barriers();
        note(&mut c);
        // (The next frame may draw into the display buffer as soon as this has read it.)
        c.buffers(Access::Work, Access::Work);
        c.barriers();
        note(&mut c);
        if !clock.is_empty() {
            static LAST: Mutex<Vec<Vec<u32>>> = Mutex::new(Vec::new());
            let mut l = LAST.lock();
            l.push(clock);
            if l.len() >= 200 {
                let mut sums = [0f64; 8];
                let mut n = 0;
                for q in l.drain(..100) {
                    let t: Vec<u64> = q.iter().filter_map(|&q| gpu.answer(gpulayer::Query::Time, q)).collect();
                    if t.len() == q.len() {
                        n += 1;
                        t.windows(2).zip(&mut sums).for_each(|(w, s)| *s += (w[1].saturating_sub(w[0])) as f64 * gpu.caps.timestamps_ns / 1e3);
                    }
                }
                crate::info!("render: the window: tried {tries}: us of {n} frames' steps: {:?}", sums.iter().map(|s| (s / n.max(1) as f64 * 10.0).round() / 10.0).collect::<Vec<_>>());
            }
        }
        c.label_end();
        self.hand.drain(..drawn.len());
        Ok((agc::build::Shown { work: c.finish(), meets }, drawn))
    }
}

/// A small picture to lie over the frame.
struct Box_ {
    px: Arc<Vec<u8>>,
    size: (u32, u32),
    at: (i32, i32),
    key: u64,
}

/// The performance figures (`perfhud`), in the lower right corner of the picture at `r`, clear of the game's own.
fn figures(r: gpulayer::Rect) -> Option<Box_> {
    static LAST: Mutex<Option<(u64, Arc<Vec<u8>>)>> = Mutex::new(None);
    let p = crate::perfhud::picture(r.height, false)?;
    let margin = (r.height / 90).max(6);
    if p.w == 0 || p.h == 0 || p.w + 2 * margin > r.width || p.h + 2 * margin > r.height {
        return None;
    }
    let mut g = LAST.lock();
    if g.as_ref().is_none_or(|l| l.0 != p.generation) {
        *g = Some((p.generation, Arc::new(p.px.clone())));
    }
    let px = g.as_ref()?.1.clone();
    Some(Box_ { px, size: (p.w, p.h), at: (r.x + (r.width - margin - p.w) as i32, r.y + (r.height - margin - p.h) as i32), key: p.generation })
}

/// The box of the system's text entry or its list of saves, across the middle at 38% of the height as the console's keyboard sits;
/// drawn anew when what it says changes.
fn text_box(r: gpulayer::Rect) -> Option<Box_> {
    use std::hash::{Hash, Hasher};
    static DRAWN: Mutex<Option<(u64, Arc<Vec<u8>>)>> = Mutex::new(None);
    let (generation, content) = crate::hle::libs::ime_dialog::overlay().or_else(crate::hle::libs::savedata::overlay)?;
    let (w, h) = crate::textbox::size_for(r.height, &content);
    if w == 0 || h == 0 || w > r.width || h > r.height {
        return None;
    }
    let mut s = std::collections::hash_map::DefaultHasher::new();
    (generation, r.height, w, h).hash(&mut s);
    let key = s.finish();
    let mut g = DRAWN.lock();
    if g.as_ref().is_none_or(|d| d.0 != key) {
        let (px, pw, ph) = crate::textbox::render(&content, r.height);
        if (pw, ph) != (w, h) {
            return None;
        }
        *g = Some((key, Arc::new(px)));
    }
    let px = g.as_ref()?.1.clone();
    Some(Box_ { px, size: (w, h), at: (r.x + ((r.width - w) / 2) as i32, r.y + (r.height * 38 / 100).saturating_sub(h / 2) as i32), key })
}

/// Whether the display buffer `index` holds an HDR10 picture.
fn is_hdr(index: i32) -> bool {
    crate::hle::libs::videoout::display_buffer(index).is_some_and(|(_, a)| crate::hle::libs::videoout::is_hdr_format(a.pixel_format))
}

/// Whether the display takes the flip of buffer `index` now (`agc::build::Host::room`).
pub fn room(index: i32) -> bool {
    let mut why = no_room(index);
    let mut g = LACKED.lock();
    let now = Instant::now();
    // (The window keeps its images, or whoever hands one over to it is held there: this frame isn't shown, and the game isn't held.)
    if why == 0 {
        ROW_WITHOUT.store(0, Relaxed);
    } else if why >= 2 && (ROW_WITHOUT.load(Relaxed) > 0 || HURRY.load(Relaxed) || g.0.is_some_and(|(_, t)| now - t > PATIENCE)) {
        WITHOUT.fetch_add(1, Relaxed);
        ROW_WITHOUT.fetch_add(1, Relaxed);
        why = 0;
    }
    match (g.0, why) {
        (None, 0) => {}
        (None, k) => g.0 = Some((k, now)),
        (Some((k, t)), 0) => {
            g.1[k] = (g.1[k].0 + 1, g.1[k].1 + (now - t));
            g.0 = None;
        }
        _ => {}
    }
    why == 0
}

/// So long a frame waits for an image of the window's, unless the one before went without. Where the window is seen they come back at every refresh. One that is covered gets them when the system gets
/// round to it: until 2026-12-25 the game waited for that, 86 frames a second with every tenth twice as long in world 2-3 where it makes 110, and just as well with five images as with three.
const PATIENCE: Duration = Duration::from_millis(4);
/// Frames that went without, all and the last ones in a row.
static WITHOUT: AtomicU64 = AtomicU64::new(0);
static ROW_WITHOUT: AtomicU64 = AtomicU64::new(0);

/// How often and how long a flip waited for room, by what there was none of: a place in the display's queue, the window itself (a frame is handed over), an image of its.
static LACKED: Mutex<(Option<(usize, Instant)>, [(u32, Duration); 4])> = Mutex::new((None, [(0, Duration::ZERO); 4]));

/// `LACKED` in words, begun anew.
pub fn lacked() -> String {
    let l = std::mem::take(&mut LACKED.lock().1);
    let of = |k: usize| format!("{} times {:.1} ms", l[k].0, l[k].1.as_secs_f64() * 1e3 / l[k].0.max(1) as f64);
    format!("flips waited for a place in the display's queue {}, for the window {}, for an image of its {}; {} frames so far went without one", of(1), of(2), of(3), WITHOUT.load(Relaxed))
}

/// What there is no room for the flip of buffer `index` for (`LACKED`); 0: there is.
fn no_room(index: i32) -> usize {
    // (Frames the display's thread hasn't shown yet: as on the console no more than its queue holds.)
    if crate::hle::libs::videoout::queued() >= 3 {
        return 1;
    }
    if NONE.load(Relaxed) {
        return 0;
    }
    // (The display's thread hands a frame over: it wakes the builder after.)
    let Some(mut g) = WINDOW.try_lock() else { return 2 };
    if g.is_none() {
        match Window::new() {
            Ok(Some(w)) => *g = Some(w),
            Ok(None) => return 0,
            Err(e) => {
                crate::error!("render: the window can't be drawn to: {e}");
                NONE.store(true, Relaxed);
                return 0;
            }
        }
    }
    let room = g.as_mut().unwrap().room(is_hdr(index));
    if !room {
        SHOWN[2].fetch_add(1, Relaxed);
        return 3;
    }
    0
}

/// The work that draws display buffer `index` into the window, and the frame's number; None: it is shown nowhere.
pub fn draw(index: i32) -> Option<(agc::build::Shown, u64)> {
    FRAMES.fetch_add(1, Relaxed);
    drawn(index, false)
}

fn drawn(index: i32, between: bool) -> Option<(agc::build::Shown, u64)> {
    // (A test, `rendernull`: nothing is drawn, so the window stands still. It had shown the last pictures by turns for as long, which looks like a camera that jerks in one place.)
    if agc::build::NULL.load(Relaxed) || !between && !seen_while_loading(Instant::now()) {
        return None;
    }
    let mut g = WINDOW.try_lock_for(Duration::from_millis(1))?;
    let w = g.as_mut()?;
    // (What it is refused is looked into when the next frame asks for room.)
    let _ = w.fill();
    if w.hand.is_empty() {
        return None;
    }
    let (b, a) = crate::hle::libs::videoout::display_buffer(index)?;
    match w.record(b.addr, crate::hle::libs::videoout::is_hdr_format(a.pixel_format), between) {
        Ok((s, l)) => {
            let number = l.last()?.number;
            DRAWN.lock().extend(l);
            Some((s, number))
        }
        Err(e) => {
            // (The images are as good for the next one.)
            static SAID: AtomicU32 = AtomicU32::new(0);
            if SAID.fetch_add(1, Relaxed) < 8 {
                crate::warn!("render: the window: a frame can't be drawn: {e}");
            }
            None
        }
    }
}

/// The picture drawn last is the engine's frame `frame`.
pub fn of(frame: u64) {
    if let Some(d) = DRAWN.lock().back_mut() {
        d.frame = frame;
        if super::eyes::on()
            && let Some(c) = crate::latency::eye(frame)
        {
            super::eyes::drawn(d.number, std::array::from_fn(|r| [c.right[r], c.up[r], c.fwd[r], c.pos[r]]), 0.0, crate::turn::had(c.pos));
        }
    }
}

/// The same for a picture in between, if the window has an image to spare now.
pub fn more(index: i32) -> Option<(agc::build::Shown, u64)> {
    drawn(index, true)
}

/// Whether the window shows HDR pictures now.
pub fn hdr() -> bool {
    WINDOW.lock().as_ref().is_some_and(|w| w.swap.hdr.is_some())
}

/// Pictures whose moment is still to come, behind generated ones: their numbers, and when.
static LATER: Mutex<VecDeque<(u64, Instant)>> = Mutex::new(VecDeque::new());
static NEXT: parking_lot::Condvar = parking_lot::Condvar::new();

/// The picture `number` goes to the display (its flip's time has come, its work is done), on the display's thread, a picture in between on one of its own. With generated ones
/// before it the first of those goes now, the others and then it itself follow at their shares of the time to the next picture.
pub fn show(number: u64) {
    if number == 0 {
        return;
    }
    let generated = DRAWN.lock().iter().find(|d| d.number == number).map_or(0, |d| d.generated);
    // (What is still to come before it goes with it.)
    LATER.lock().clear();
    give(number - generated);
    if generated == 0 {
        return;
    }
    static THREAD: std::sync::Once = std::sync::Once::new();
    THREAD.call_once(|| {
        let _ = std::thread::Builder::new().name("generated-show".into()).spawn(at_their_moments);
    });
    let (now, part) = (Instant::now(), super::between::each_shown() / (generated as u32 + 1));
    LATER.lock().extend((1..=generated).map(|k| (number - generated + k, now + part * k as u32)));
    NEXT.notify_all();
}

/// Pictures up to `number` go to the window, handed over by a thread of its own: that may be held there until the window takes another, and the display's thread, which tells the engine that its flips are
/// done, has to go on.
fn give(number: u64) {
    static UP_TO: AtomicU64 = AtomicU64::new(0);
    static THREAD: std::sync::OnceLock<Option<std::thread::Thread>> = std::sync::OnceLock::new();
    let run = || {
        crate::log::set_thread_name("window-show");
        crate::thread::sampler_priority();
        let mut done = 0;
        loop {
            let n = UP_TO.load(Acquire);
            if n > done {
                hand_over(n);
                done = n;
            } else {
                std::thread::park();
            }
        }
    };
    UP_TO.fetch_max(number, AcqRel);
    match THREAD.get_or_init(|| std::thread::Builder::new().name("window-show".into()).spawn(run).ok().map(|h| h.thread().clone())) {
        Some(t) => t.unpark(),
        None => hand_over(number),
    }
}

fn at_their_moments() {
    crate::log::set_thread_name("generated-show");
    let mut g = LATER.lock();
    loop {
        let Some(&(number, when)) = g.front() else {
            NEXT.wait(&mut g);
            continue;
        };
        let now = Instant::now();
        if when > now + Duration::from_micros(100) {
            // (The next picture may come before: looked at again after.)
            drop(g);
            crate::thread::short_sleep((when - now).min(Duration::from_millis(2)));
            g = LATER.lock();
            continue;
        }
        g.pop_front();
        drop(g);
        hand_over(number);
        g = LATER.lock();
    }
}

/// When the last picture was handed over, and the times from each of the last ones to the next.
static GAPS: Mutex<(Option<Instant>, VecDeque<Duration>)> = Mutex::new((None, VecDeque::new()));

/// The same in milliseconds, all since `shown` was asked last.
static SINCE: Mutex<Vec<f32>> = Mutex::new(Vec::new());

/// How many pictures a second went to the window since this was asked last, those between the engine's frames among them, and how evenly.
pub fn shown() -> String {
    let mut l = std::mem::take(&mut *SINCE.lock());
    if l.is_empty() {
        return "no picture shown".into();
    }
    let mean = l.iter().sum::<f32>() / l.len() as f32;
    l.sort_by(f32::total_cmp);
    let at = |p: usize| l[(l.len() - 1) * p / 100];
    format!("{:.1} pictures a second shown (ms apart: p5 {:.2} p50 {:.2} p95 {:.2} p99 {:.2}), the longest {:.1}", 1000.0 / mean.max(0.001), at(5), at(50), at(95), at(99), l[l.len() - 1])
}

/// How far apart the last pictures were handed over, in words: the middle one of the times, how many of them were a quarter off it, the longest.
fn paces() -> String {
    let mut l: Vec<f64> = GAPS.lock().1.iter().map(|g| g.as_secs_f64() * 1e3).collect();
    if l.len() < 32 {
        return String::new();
    }
    l.sort_by(f64::total_cmp);
    let middle = l[l.len() / 2];
    let off = l.iter().filter(|g| (*g - middle).abs() > 0.25 * middle).count();
    format!("; the last {} pictures came {middle:.2} ms apart, {:.0} % of them a quarter off that, the longest {:.1}", l.len(), 100.0 * off as f64 / l.len() as f64, l[l.len() - 1])
}

/// Every picture up to `number` that wasn't yet.
fn hand_over(number: u64) {
    if let Some(mut g) = Some(WINDOW.lock()).filter(|g| g.is_some()) {
        let w = g.as_mut().unwrap();
        loop {
            let next = {
                let mut d = DRAWN.lock();
                if d.front().is_some_and(|f| f.number <= number) { d.pop_front() } else { None }
            };
            let Some(d) = next else { break };
            // (Drawn for a window that has changed since: that image is gone.)
            if w.swap.version != d.version {
                continue;
            }
            let t = Instant::now();
            {
                let mut g = GAPS.lock();
                if let Some(l) = g.0.replace(t) {
                    let mut since = SINCE.lock();
                    if since.len() < 1 << 16 {
                        since.push((t - l).as_secs_f32() * 1e3);
                    }
                    drop(since);
                    g.1.push_back(t - l);
                    if g.1.len() > 512 {
                        g.1.pop_front();
                    }
                }
            }
            let id = crate::latency::number(d.frame);
            crate::latency::presenting(id, true);
            super::eyes::shown(d.number);
            // (A test that looks when each is on the screen numbers them all.)
            let seen = super::seen::on();
            let began = Instant::now();
            super::outside::hold();
            let r = w.swap.present(d.image, if seen { d.number } else { id });
            if r.is_ok() {
                super::outside::handed(began, Instant::now(), !free());
            }
            crate::latency::presenting(id, false);
            if seen && r.is_ok() {
                super::seen::presented(w.swap.latency(), d.number, d.frame != 0);
            }
            match r {
                Ok(()) => {
                    w.well();
                    // (With pictures between the engine's frames the figures say both rates.)
                    crate::perfhud::note_shown(crate::hle::kernel::time::process_time_us());
                }
                Err(e) => w.refused("a frame", e),
            }
            let us = t.elapsed().as_micros() as u64;
            SHOWN[0].fetch_add(1, Relaxed);
            SHOWN[3].fetch_add(us, Relaxed);
            SHOWN[4].fetch_max(us, Relaxed);
        }
    }
    files(number);
    super::look();
}

/// A box of the port's own in the middle of a black window, outside the game's frames (`ahead::before_the_game`). False: not shown now.
pub fn notice(c: &crate::textbox::Content) -> bool {
    let mut g = WINDOW.lock();
    if g.is_none() {
        match Window::new() {
            Ok(Some(w)) => *g = Some(w),
            _ => return false,
        }
    }
    let w = g.as_mut().unwrap();
    if !w.room(false) {
        return false;
    }
    let Some(i) = w.hand.pop() else { return false };
    let mut drawn = || -> Result<(), String> {
        let gpu = super::gpu().ok_or("no device")?;
        let window = (w.swap.width, w.swap.height);
        let (px, bw, bh) = crate::textbox::render(c, window.1);
        let mut cmd = gpu.commands()?;
        let small = w.screen.small(&mut cmd, &px, (bw, bh), 0)?;
        let (image, view, signal) = w.swap.image(i);
        cmd.image(image, Access::Nothing, Access::Color);
        cmd.barriers();
        w.screen.blank(&mut cmd, view, window);
        w.screen.over(&mut cmd, &small, view, ((window.0.saturating_sub(bw) / 2) as i32, (window.1.saturating_sub(bh) / 2) as i32), None)?;
        cmd.end();
        // (A picture of it, where one is asked for: `burst`.)
        let want = if w.swap.readable { wanted() } else { None };
        let mut back = None;
        if let Some(to) = want {
            cmd.image(image, Access::Color, Access::CopyFrom);
            cmd.barriers();
            let bytes = window.0 as u64 * window.1 as u64 * crate::render::pixelform::texel_bytes(image.raw().1).max(1) as u64;
            let buffer = gpu.readback_buffer(bytes)?;
            cmd.copy_from_image(image, &Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [window.0, window.1, 1] }, &buffer, 0, false);
            back = Some(Back { number: 0, buffer, format: image.raw().1, size: window, to });
            cmd.image(image, Access::CopyFrom, Access::Present);
        } else {
            cmd.image(image, Access::Color, Access::Present);
        }
        cmd.barriers();
        let first = w.swap.gives(i);
        let n = gpu.submit(vec![cmd.finish()], first.as_slice(), Some(signal))?;
        gpu.wait(n);
        gpu.collect();
        if let Some(b) = back {
            BACK.lock().push_front(b);
            files(0);
        }
        Ok(())
    };
    match drawn() {
        Ok(()) => match w.swap.present(i, 0) {
            Ok(()) => return true,
            Err(e) => w.refused("a notice", e),
        },
        Err(e) => crate::warn!("render: the window: a notice can't be drawn: {e}"),
    }
    false
}

// --- What reached the window, into files -------------------------------------------------------------------------------------

/// A picture of the window wanted as a file.
struct Wanted {
    path: PathBuf,
    /// This wide in the file (0: as it is).
    width: u32,
}

/// Pictures wanted of the next frames: their names' stem, how many are left, the next one's number, their width.
static WANTED: Mutex<Option<(String, u32, u32, u32)>> = Mutex::new(None);

/// One on its way back.
struct Back {
    number: u64,
    buffer: gpulayer::Buffer,
    format: ash::vk::Format,
    size: (u32, u32),
    to: Wanted,
}
static BACK: Mutex<VecDeque<Back>> = Mutex::new(VecDeque::new());
/// Pictures being written, and their bytes.
static WRITING: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The next `count` frames as they reach the window, as `<name>_<nnn>.png` in the run's folder, `width` pixels wide (0: as they are).
pub fn burst(name: String, count: u32, width: u32) {
    *WANTED.lock() = Some((name, count, 0, width));
}

fn wanted() -> Option<Wanted> {
    let mut g = WANTED.lock();
    let (name, left, at, width) = g.as_mut()?;
    // (More than the PC's memory should hold on their way: this frame isn't taken, its number is missing.)
    let full = WRITING[1].load(Relaxed) > 1536 << 20;
    let path = crate::run_dir()?.join(format!("{name}_{at:03}.png"));
    let w = Wanted { path, width: *width };
    (*left, *at) = (*left - 1, *at + 1);
    if *left == 0 {
        *g = None;
    }
    (!full).then_some(w)
}

/// The pictures of the frames up to `number`, whose work is done, on their way into their files.
fn files(number: u64) {
    super::watching::shown(number);
    loop {
        let b = {
            let mut g = BACK.lock();
            if g.front().is_some_and(|b| b.number <= number) { g.pop_front() } else { None }
        };
        let Some(b) = b else { return };
        // (Which of them are the engine's and which were drawn between two of those: a line each.)
        if let (Some(dir), Some(name)) = (b.to.path.parent(), b.to.path.file_name()) {
            use std::io::Write;
            let made = super::between::told(b.number).unwrap_or_else(|| "the engine's".into());
            let _ = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("bursts.txt")).and_then(|mut f| writeln!(f, "{}: picture {}, {made}", name.to_string_lossy(), b.number));
        }
        let bytes = b.buffer.size;
        WRITING[0].fetch_add(1, Relaxed);
        WRITING[1].fetch_add(bytes, Relaxed);
        let write = move || {
            let (w, h) = b.size;
            // SAFETY: mapped, the card done with it.
            let raw = unsafe { std::slice::from_raw_parts(b.buffer.ptr(), bytes as usize) }.to_vec();
            drop(b.buffer);
            let r = crate::render::pixelform::to_rgba8(b.format, &raw).ok_or_else(|| format!("no RGBA8 conversion for {:?}", b.format)).and_then(|rgba| {
                let (rgba, w, h) = if b.to.width > 0 && b.to.width < w { narrower(&rgba, w, h, b.to.width) } else { (rgba, w, h) };
                std::fs::write(&b.to.path, crate::host::png::encode(w, h, &rgba)).map_err(|e| e.to_string())
            });
            let n = match r {
                Ok(()) => 0,
                Err(e) => {
                    crate::warn!("render: {} unavailable: {e}", b.to.path.display());
                    1
                }
            };
            COUNTS[n].fetch_add(1, Relaxed);
            WRITING[0].fetch_sub(1, Relaxed);
            WRITING[1].fetch_sub(bytes, Relaxed);
        };
        if std::thread::Builder::new().name("shot-write".into()).spawn(write).is_err() {
            WRITING[0].fetch_sub(1, Relaxed);
            WRITING[1].fetch_sub(bytes, Relaxed);
        }
    }
}

/// An RGBA8 picture `to` pixels wide: the mean of what each covers.
pub fn narrower(px: &[u8], w: u32, h: u32, to: u32) -> (Vec<u8>, u32, u32) {
    let th = ((h as u64 * to as u64 + w as u64 / 2) / w as u64).max(1) as u32;
    let mut out = Vec::with_capacity(to as usize * th as usize * 4);
    for y in 0..th as u64 {
        let (y0, y1) = ((y * h as u64 / th as u64) as usize, (((y + 1) * h as u64).div_ceil(th as u64) as usize).min(h as usize));
        for x in 0..to as u64 {
            let (x0, x1) = ((x * w as u64 / to as u64) as usize, (((x + 1) * w as u64).div_ceil(to as u64) as usize).min(w as usize));
            let mut s = [0u32; 4];
            for r in y0..y1 {
                for p in px[4 * (r * w as usize + x0)..4 * (r * w as usize + x1)].chunks_exact(4) {
                    (0..4).for_each(|c| s[c] += p[c] as u32);
                }
            }
            let n = ((y1 - y0) * (x1 - x0)) as u32;
            out.extend(s.map(|v| ((v + n / 2) / n) as u8));
        }
    }
    (out, to, th)
}

/// Waits (at most 20 s) until the pictures under way are written.
pub fn wait_files() {
    super::watching::finish();
    let t = Instant::now();
    while WRITING[0].load(Relaxed) > 0 && t.elapsed() < Duration::from_secs(20) {
        std::thread::sleep(Duration::from_millis(20));
    }
}

// --- The display buffer, into files ------------------------------------------------------------------------------------------

/// Reads level 0 of the image at the display buffer `addr` after the work submitted before, and
/// writes it as a PNG to `path` (cropped to `crop`, halved) on a thread of its own. With
/// `DS_RENDER_SHOOT=<hex>+<hex>` (diagnosis) the images at those addresses too, beside it.
pub fn shot(addr: u64, path: PathBuf, crop: Option<(u32, u32, u32, u32)>, half: bool, flip: u64) {
    if let Ok(v) = std::env::var("DS_RENDER_SHOOT") {
        for a in v.split(['+', ' ']).filter_map(|a| u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()) {
            let name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            one(a, path.with_file_name(format!("{name}-{a:x}.png")), None, false, flip);
        }
    }
    one(addr, path, crop, half, flip);
}

fn one(addr: u64, path: PathBuf, crop: Option<(u32, u32, u32, u32)>, half: bool, flip: u64) {
    match read(addr) {
        Ok((raw, format, w, h)) => {
            let write = move || {
                let r = crate::render::pixelform::to_rgba8(format, &raw).ok_or_else(|| format!("no RGBA8 conversion for {format:?}")).and_then(|rgba| {
                    let (rgba, w, h) = match crop {
                        Some(c) => crate::hle::libs::videoout::crop_rgba(&rgba, w, h, c),
                        None => (rgba, w, h),
                    };
                    let (rgba, w, h) = if half { crate::hle::libs::videoout::half_rgba(&rgba, w, h) } else { (rgba, w, h) };
                    std::fs::write(&path, crate::host::png::encode(w, h, &rgba)).map_err(|e| e.to_string())
                });
                match r {
                    Ok(()) => {
                        COUNTS[0].fetch_add(1, Relaxed);
                        crate::info!("screenshot of flip {flip} (buffer {addr:#x}, the new renderer's image): {}", path.display());
                    }
                    Err(e) => {
                        COUNTS[1].fetch_add(1, Relaxed);
                        crate::warn!("screenshot of flip {flip} (buffer {addr:#x}) unavailable: {e}");
                    }
                }
            };
            if let Err(e) = std::thread::Builder::new().name("shot-write".into()).spawn(write) {
                crate::warn!("screenshot of flip {flip}: no writer thread ({e})");
            }
        }
        Err(e) => {
            COUNTS[1].fetch_add(1, Relaxed);
            crate::warn!("screenshot of flip {flip} (buffer {addr:#x}) unavailable: {e}");
        }
    }
}

/// `slices` (control.rs), for the log: of every array of 64 slices and more that is in memory whole, how many of them hold anything, the last that does, how many of the 256 squares of each do in all, and how
/// many slices changed since it was asked last.
pub fn slices() -> Result<(), String> {
    static BEFORE: Mutex<BTreeMap<u32, Vec<u64>>> = Mutex::new(BTreeMap::new());
    const AT_ONCE: u32 = 16;
    let (gpu, im) = super::gpu().zip(super::images()).ok_or("no device")?;
    for tex in im.all() {
        let (w, h) = tex.size(0);
        let bpp = crate::render::pixelform::texel_bytes(tex.image.raw().1) as u64;
        if tex.layers < 64 || tex.slices_there().is_some() || tex.kind == agc::images::Kind::Depth || bpp == 0 || w % 16 != 0 || h % 16 != 0 || w != h {
            continue;
        }
        let (row, one) = (w as usize * bpp as usize, w as u64 * h as u64 * bpp);
        let back = gpu.readback_buffer(one * AT_ONCE as u64)?;
        let (mut sums, mut used, mut last, mut squares) = (Vec::new(), 0, None, 0);
        for from in (0..tex.layers).step_by(AT_ONCE as usize) {
            let n = AT_ONCE.min(tex.layers - from);
            let mut c = gpu.commands()?;
            c.image(&tex.image, Access::Work, Access::CopyFrom);
            c.barriers();
            c.copy_from_image(&tex.image, &Region { mip: 0, layer: from, layers: n, offset: [0, 0, 0], size: [w, h, 1] }, &back, 0, false);
            c.image(&tex.image, Access::CopyFrom, Access::Work);
            let done = gpu.submit(vec![c.finish()], &[], None)?;
            if !gpu.wait(done) {
                return Err("the card stopped answering".into());
            }
            for s in 0..n {
                // SAFETY: the readback buffer, mapped, the card done with it.
                let b = unsafe { std::slice::from_raw_parts(back.ptr().add((s as u64 * one) as usize), one as usize) };
                let sum = b.chunks_exact(8).fold(0u64, |a, x| (a ^ u64::from_le_bytes(x.try_into().unwrap())).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23));
                let (side, wide) = (h as usize / 16, row / 16);
                let full = (0..256).filter(|q| (0..side).any(|y| b[(q / 16 * side + y) * row + q % 16 * wide..][..wide].iter().any(|&v| v != 0))).count();
                if full != 0 {
                    (used, last, squares) = (used + 1, Some(from + s), squares + full);
                }
                sums.push(sum);
            }
        }
        let before = BEFORE.lock().insert(tex.first, sums.clone());
        let changed = before.map(|b| b.iter().zip(&sums).filter(|(a, b)| a != b).count());
        crate::info!("render: slices: the {w}x{h} of {} in format {} at {:#x}: {used} hold something, the last {last:?}, {squares} of their squares; changed since: {changed:?}", tex.layers, tex.t.format, tex.t.base);
    }
    Ok(())
}

/// Level 0, slice 0 of the image at `addr`, read back: its bytes, format, size.
fn read(addr: u64) -> Result<(Vec<u8>, ash::vk::Format, u32, u32), String> {
    let gpu = super::gpu().ok_or("no device")?;
    // (Every image the engine made at the buffer, said at the first shot: targets share memory.)
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        if let Some(im) = super::images() {
            let l: Vec<String> = im.all_at(addr).iter().map(|t| format!("number {} {}x{} format {} {:?}{}", t.first, t.t.width, t.t.height, t.t.format, t.kind, if t.target { " target" } else { "" })).collect();
            crate::info!("render: shots: the images at the display buffer {addr:#x}, the newest first: {}", l.join("; "));
        }
    });
    let tex = super::images().and_then(|im| im.at(addr)).ok_or("the engine made no texture at the buffer")?;
    let (w, h) = tex.size(0);
    let format = tex.image.raw().1;
    let bpp = crate::render::pixelform::texel_bytes(format).max(1) as u64;
    let bytes = w as u64 * h as u64 * bpp;
    let back = gpu.readback_buffer(bytes)?;
    let mut c = gpu.commands()?;
    c.image(&tex.image, Access::Work, Access::CopyFrom);
    c.barriers();
    c.copy_from_image(&tex.image, &Region { mip: 0, layer: 0, layers: 1, offset: [0, 0, 0], size: [w, h, 1] }, &back, 0, false);
    c.image(&tex.image, Access::CopyFrom, Access::Work);
    let n = gpu.submit(vec![c.finish()], &[], None)?;
    if !gpu.wait(n) {
        return Err("the card stopped answering".into());
    }
    let mut raw = vec![0u8; bytes as usize];
    // SAFETY: the readback buffer, mapped, the card done with it.
    unsafe { std::ptr::copy_nonoverlapping(back.ptr(), raw.as_mut_ptr(), raw.len()) };
    Ok((raw, format, w, h))
}

pub fn status() -> String {
    let n = |k: usize| SHOWN[k].load(Relaxed);
    format!(
        "    render: the window: {} frames handed over ({:.0} us each, {} at most){}, {} refused, {} looks for room while there was none; shots: {} written, {} unavailable\n",
        n(0),
        n(3) as f64 / n(0).max(1) as f64,
        n(4),
        paces(),
        n(1),
        n(2),
        COUNTS[0].load(Relaxed),
        COUNTS[1].load(Relaxed)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How many of the frames that come every `each` for two seconds are seen at a limit of 60, and the most of them within any one second.
    fn seen(each: f64) -> (usize, usize) {
        let (from, mut due) = (Instant::now(), None);
        let l: Vec<f64> = (0..(2.0 / each) as usize).map(|k| k as f64 * each).filter(|t| next_of(&mut due, from + Duration::from_secs_f64(*t), Duration::from_secs_f64(1.0 / 60.0))).collect();
        (l.len(), l.iter().map(|a| l.iter().filter(|b| (*a..*a + 1.0).contains(*b)).count()).max().unwrap_or(0))
    }

    #[test]
    fn a_loading_screen_shows_as_many_as_the_limit_and_no_more() {
        for each in [0.0011, 0.0043, 0.0077, 0.0109, 0.0151] {
            let (all, most) = seen(each);
            assert!((118..=121).contains(&all) && most <= 61, "{each}: {all}, {most} in a second");
        }
        // (Slower than the limit: every one of them.)
        assert_eq!(seen(0.02).0, 100);
    }
}
