//! What the card has of its own buffers where it has little memory (4 to 8 GB, `on`): only what it comes to. Standing in the courtyard it reads 430 of the 2,250 MiB the engine keeps on the card there, a
//! full turn of the camera or a run changes that by a few MiB (2026-12-26, `needs`): the meshes of the whole place are there and an eighth of them is drawn, 242 MiB of the light probes' files are read
//! while a place begins and never again, of 700 figures' skins a fifth is in sight.
//!
//! The rest lies in the PC's memory (`agc::space::Space::piece`, `far`). **Nothing is ever missing**: its game address stays, and the card reads it over the bus as soon as it needs it, only slower. That it
//! does the programs tell by themselves (`rdna::translate::Spec::heat`): at once where a buffer lies far, by turns, each once in 64 frames, where it lies on the card. What they come to goes back to the card
//! all in one go and beside the frame's work, as soon as it is known; what they haven't come to for some seconds leaves it, the longest unused first, and only as far as the card needs the room, **after** that. (Until
//! 2026-12-28 room was made first, and it came 64 MiB at a time with a sixth of a second between: a cut to another part of the Nexus needs 155 MiB that no picture before had, and was drawn at ten frames a
//! second for three seconds.)
//!
//! Only for buffers no pixel program reads (`OF`): those can't tell without the card giving up its early depth test for them.
//!
//! `DS_RENDER_FAR=0`: none of this, `1`: whatever the card has. `far` (control command) says how it stands.

use super::buffers::{ALL, All, FAR, Goes, STAYS, WRITTEN};
use parking_lot::Mutex;
use rdna::translate::native::{HEAT, HEAT_FROM, HEAT_WINDOWS};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Whose buffers (where the call that made them returns to): the meshes' streams; the light probes' files; a skinned mesh's vertices as they are on screen.
const OF: [u64; 6] = [0xaa118f, 0xb9127a, 0xb912fd, 0xb91376, 0xb911f3, SKINS];
/// The light probes' files among them: read all over in the one frame that puts their tree in (`probes`), and never again. So they don't come to the card for having been read.
const PROBES: [u64; 4] = [0xb9127a, 0xb912fd, 0xb91376, 0xb911f3];
const SKINS: u64 = 0x9d897c;

/// How often it is looked at what programs came to. (A copy of half a MiB on the card, and a look through it here.)
const LOOK: Duration = Duration::from_millis(60);
/// What nobody came to for so long may leave the card, and for so long where the textures have less than what is in sight needs (`pool::NEEDED`) or something is asked for that doesn't fit otherwise. (Each window is asked for once in
/// 64 frames.) **The first is long**: the engine keeps
/// textures nobody sees any more for as long as there is room, so a card is always nearly full, and what a look back needs again costs a frame or two of 30 to 80 ms each time it has to come. A texture that isn't
/// there any more is only blurred for a moment. (Four seconds for both until 2026-12-28, which did as long as the textures were held short by a fault, `pixels::leaves`. Without that one 11,000 buffers left and
/// 10,000 came in 100 s of 1-1 on a card of 8 GB, with 52 late pictures instead of 12.)
const IDLE: [Duration; 3] = [Duration::from_secs(60), Duration::from_secs(15), Duration::from_secs(4)];
const IDLE_FRAMES: u64 = 100;
/// So much goes at a time to the card and away from it: what never changes, beside the frame's work; what the card writes, between two pieces of it (5 ms for 100 MiB, and every frame without them there costs many times that).
const AT_ONCE: u64 = 512 << 20;
const AWAY_AT_ONCE: u64 = 64 << 20;
const AT_ONCE_WRITTEN: u64 = 128 << 20;
const AWAY_AT_ONCE_WRITTEN: u64 = 12 << 20;
/// The PC keeps at least so much of its own memory free, in MiB.
const LEAST_MIB: u64 = 1536;

struct State {
    /// When each window was last come to, in frames.
    last: Vec<u64>,
    /// The look under way, and when the last one began.
    look: Option<(gpulayer::Buffer, u64)>,
    looked: Instant,
    /// What far windows came up in the last look.
    hot: Vec<u64>,
    /// What the card writes that is to come to it and couldn't yet: a picture in between writes there at the card's own address (`Space::held`), for some milliseconds of nearly every frame.
    wait: Vec<u64>,
    /// Copies under way beside the frame's work: the submission, where they go, whether that is far.
    under_way: Option<(u64, Vec<Goes>, bool)>,
    /// For the report: looks; stretches and bytes that came to the card and that left it; the most that was read over the bus in a look.
    counts: [u64; 6],
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// Frames so far, for `last`.
static FRAME: AtomicU64 = AtomicU64::new(0);

/// Whether this card needs it, told to whoever makes programs: they have another form then, and so has the mark of the store they go into (`agc::made::mark`). **Before the first program is made or looked for,
/// and by everybody who does**: the game, the preparation, what the launcher asks. (Only the game did until 2026-12-28. On a card with less than 10 GB everything prepared was of the other form: the game threw it
/// away at its start and compiled all of it again while somebody played.)
pub fn tell(gpu: &gpulayer::Gpu) -> bool {
    let on = match std::env::var("DS_RENDER_FAR").ok().and_then(|v| v.trim().parse::<u32>().ok()) {
        Some(n) => n != 0,
        None => super::little(gpu),
    };
    HEAT.store(on, Relaxed);
    on
}

/// As the game's renderer starts.
pub fn start(gpu: &gpulayer::Gpu) {
    if tell(gpu) {
        *STATE.lock() = Some(State { last: vec![0; HEAT_WINDOWS as usize], look: None, looked: Instant::now(), hot: Vec::new(), wait: Vec::new(), under_way: None, counts: [0; 6] });
        crate::info!("render: far: buffers the card doesn't come to lie in the PC's memory");
    }
}

pub fn on() -> bool {
    HEAT.load(Relaxed)
}

/// A frame is done: other windows' turn.
pub fn frame() {
    if on() {
        FRAME.fetch_add(1, Relaxed);
        if let Some(s) = super::space() {
            s.next_heat_turn();
        }
    }
}

/// What we have of the card's memory and what we may have, asked for now and then: it is a call into the driver, and a place's thousands of buffers ask.
fn share() -> Option<(u64, u64)> {
    static KEPT: Mutex<Option<(Instant, Option<(u64, u64)>)>> = Mutex::new(None);
    let mut g = KEPT.lock();
    match *g {
        Some((t, m)) if t.elapsed() < Duration::from_millis(50) => m,
        _ => {
            let m = super::gpu().and_then(|g| g.memory_share().map(|(used, may)| (used.saturating_sub(g.memory_resting()), may)));
            *g = Some((Instant::now(), m));
            m
        }
    }
}

/// How much of the card's memory is left for more until so many hundredths of what we may have are taken, in bytes (below 0: so much too much is there).
fn left(hundredths: u64) -> i64 {
    share().map_or(i64::MAX / 2, |(used, may)| (may / 100 * hundredths) as i64 - used as i64)
}
/// What nobody comes to leaves the card where more than this is taken: before textures lose detail, which fill it up to 92 (`pool`).
const FULL: u64 = 85;
/// What is asked for comes as long as no more than this is.
const MOST: u64 = 95;

/// The PC has memory to spare.
pub(super) fn pc_has_room() -> bool {
    super::memory_left() > LEAST_MIB
}

/// Whether a buffer of `size` bytes made there begins in the PC's memory: most of a place's never leave it.
pub fn begins_far(maker: u64, size: u64) -> bool {
    // (What fits anyway stays: a third of the card's memory free is more than a place brings.)
    if !on() || maker == SKINS || !OF.contains(&maker) || !pc_has_room() || !share().is_some_and(|(used, may)| used > may / 100 * 55) {
        return false;
    }
    // (The probes of a part that comes in while somebody plays are read a moment later. Over the bus that takes 24 ms for 137 MiB, there 4.)
    crate::loading::busy() || !PROBES.contains(&maker) || left(FULL + 5) < size as i64
}

/// Called again and again with the buffers' books in hand (`buffers::tend`).
pub(super) fn tend(g: &mut All, space: &agc::space::Space) {
    let mut s = STATE.lock();
    let (Some(s), Some(gpu)) = (s.as_mut(), super::gpu()) else { return };
    let now = FRAME.load(Relaxed);
    // (What went over beside the frame's work is shown there once it is done.)
    if let Some((_, l, far)) = s.under_way.take_if(|w| gpu.finished() >= w.0) {
        // (Given up meanwhile, lent to the processor, or something new beside it: it stays.)
        let (l, gone): (Vec<_>, Vec<_>) = l.into_iter().partition(|x| g.copying.remove(&x.at) && !g.is_lent(x.at));
        g.copying.clear();
        g.not_moved(&gone);
        moved(g, s, space, &l, far, false);
    }
    // What programs came to.
    if let Some((back, _)) = s.look.take_if(|l| gpu.finished() >= l.1) {
        // SAFETY: mapped, as long, the card done with it.
        let words = unsafe { std::slice::from_raw_parts(back.ptr() as *const u32, HEAT_WINDOWS as usize) };
        s.hot.clear();
        let mut came: Vec<usize> = words.iter().enumerate().filter(|x| *x.1 != 0).map(|x| x.0).collect();
        space.handed(&mut |k| came.push(k));
        came.sort_unstable();
        let mut far = 0;
        for k in came {
            s.last[k] = now;
            let a = HEAT_FROM + ((k as u64) << 16);
            if let Some((&at, l)) = g.lies.range(..=a).next_back().filter(|x| a < x.0 + x.1.size) {
                if l.far && s.hot.last() != Some(&at) {
                    s.hot.push(at);
                    far += l.size;
                }
            }
        }
        s.hot.dedup();
        s.counts[0] += 1;
        s.counts[5] = s.counts[5].max(far);
        decide(g, s, space, now);
    }
    if s.look.is_none() && s.looked.elapsed() >= LOOK {
        s.looked = Instant::now();
        match space.look_at_heat() {
            Ok(l) => s.look = Some(l),
            Err(e) => crate::warn!("render: far: what programs came to can't be read: {e}"),
        }
    }
}

/// Whether something waits for a moment nobody writes there: it is tried `again` soon (`buffers::tend`).
static WAITS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(super) fn waits() -> bool {
    WAITS.load(Relaxed)
}
pub(super) fn again(g: &mut All, space: &agc::space::Space) {
    if let Some(s) = STATE.lock().as_mut() {
        let l = std::mem::take(&mut s.wait);
        written_comes(g, s, space, l);
    }
}

/// These of what the card writes come to it in one step with the table, all work before it done; those something writes to just now wait.
fn written_comes(g: &mut All, s: &mut State, space: &agc::space::Space, l: Vec<u64>) {
    let l = l.into_iter().filter(|a| !g.is_lent(*a) && g.lies.get(a).is_some_and(|x| x.far));
    let (wait, now): (Vec<u64>, Vec<u64>) = l.partition(|&a| space.held(a));
    WAITS.store(!wait.is_empty(), Relaxed);
    s.wait = wait;
    if !now.is_empty() && let Some(to) = g.places(space, &now, false) {
        moved(g, s, space, &to, false, true);
    }
}

/// What goes to the card now, and what leaves it for that.
fn decide(g: &mut All, s: &mut State, space: &agc::space::Space, now: u64) {
    if s.under_way.is_some() {
        return;
    }
    let hot = std::mem::take(&mut s.hot);
    let mut come: Vec<(u64, u64, usize)> = hot.iter().filter(|&&a| !g.is_lent(a)).filter_map(|a| g.lies.get(a).filter(|l| l.far && !PROBES.contains(&l.maker)).map(|l| (*a, l.size, l.kind))).collect();
    // (The smaller ones first: they are read as often, and cost less.)
    come.sort_unstable_by_key(|x| x.1);
    let want: u64 = come.iter().map(|x| x.1).sum();
    let room = g.room(STAYS).min(1 << 30) as i64;
    // What is asked for, all of it that fits.
    let free = left(MOST) + room;
    if !come.is_empty() && free > 0 {
        let (mut sum, mut stays, mut written, mut of_those) = (0u64, Vec::new(), Vec::new(), 0u64);
        for (at, size, kind) in come {
            if sum + size > (free as u64).min(AT_ONCE) && sum > 0 {
                break;
            }
            if kind != WRITTEN {
                stays.push(at);
            } else if of_those + size <= AT_ONCE_WRITTEN || written.is_empty() {
                written.push(at);
                of_those += size;
            } else {
                continue;
            }
            sum += size;
        }
        if !written.is_empty() {
            written_comes(g, s, space, written);
        }
        if !stays.is_empty() {
            begin(g, s, space, &stays, false);
            return;
        }
    }
    // What the card needs back: what is asked for and doesn't fit, or what is there too much. (What left already but still rests in its pieces counts as gone.)
    let short = want as i64 - left(FULL) - room;
    if short <= 0 || !pc_has_room() {
        return;
    }
    let idle = IDLE[if want as i64 > left(MOST) + room { 2 } else if super::pool::given() < super::pool::NEEDED { 1 } else { 0 }];
    let idle = IDLE_FRAMES.max((idle.as_secs_f64() * rate()) as u64);
    let mut l: Vec<(u64, u64, u64, usize)> = g
        .lies
        .iter()
        .filter(|(at, l)| !l.far && OF.contains(&l.maker) && !g.is_lent(**at))
        .filter_map(|(&at, l)| {
            let k = ((at - HEAT_FROM) >> 16) as usize;
            let last = s.last.get(k..k + (l.size >> 16) as usize)?.iter().copied().max()?;
            (now.saturating_sub(last) > idle).then_some((last, at, l.size, l.kind))
        })
        .collect();
    l.sort_unstable();
    let (mut sum, mut stays, mut written) = (0, Vec::new(), Vec::new());
    for (_, at, size, kind) in l {
        if sum >= (short as u64).min(AWAY_AT_ONCE) {
            break;
        }
        if kind == WRITTEN {
            if written.iter().map(|x: &(u64, u64)| x.1).sum::<u64>() + size <= AWAY_AT_ONCE_WRITTEN {
                written.push((at, size));
                sum += size;
            }
        } else {
            stays.push(at);
            sum += size;
        }
    }
    let written: Vec<u64> = written.into_iter().map(|x| x.0).collect();
    if !written.is_empty() {
        if let Some(to) = g.places(space, &written, true) {
            moved(g, s, space, &to, true, true);
        }
    }
    if !stays.is_empty() {
        begin(g, s, space, &stays, true);
    }
}

/// What never changes goes over beside the frame's work.
fn begin(g: &mut All, s: &mut State, space: &agc::space::Space, l: &[u64], far: bool) {
    let Some(to) = g.places(space, l, far) else { return };
    match space.copied(&g.way(&to)) {
        Ok(n) => {
            g.copying = to.iter().map(|x| x.at).collect();
            s.under_way = Some((n, to, far));
        }
        Err(e) => {
            crate::warn!("render: far: {} buffers could not be copied: {e}", to.len());
            g.not_moved(&to);
        }
    }
}

fn moved(g: &mut All, s: &mut State, space: &agc::space::Space, l: &[Goes], far: bool, contents: bool) {
    if l.is_empty() {
        return;
    }
    let bytes: u64 = l.iter().map(|x| x.size).sum();
    let to: Vec<(u64, u64)> = l.iter().map(Goes::to).collect();
    match g.shift(space, &to, far, contents) {
        Ok(true) => {
            let k = if far { 3 } else { 1 };
            s.counts[k] += l.len() as u64;
            s.counts[k + 1] += bytes;
        }
        Ok(false) => g.not_moved(l),
        Err(e) => {
            crate::warn!("render: far: {} buffers could not move: {e}", l.len());
            g.not_moved(l);
        }
    }
}

/// Frames a second lately, roughly.
fn rate() -> f64 {
    static AT: Mutex<Option<(Instant, u64, f64)>> = Mutex::new(None);
    let (now, n) = (Instant::now(), FRAME.load(Relaxed));
    let mut g = AT.lock();
    let x = g.get_or_insert((now, n, 60.0));
    let t = now.duration_since(x.0).as_secs_f64();
    if t >= 1.0 {
        *x = (now, n, ((n - x.1) as f64 / t).clamp(10.0, 1000.0));
    }
    x.2
}

pub fn status() -> String {
    let g = ALL.lock();
    let s = STATE.lock();
    let Some(s) = s.as_ref() else { return String::new() };
    let mib = |n: u64| n as f64 / 1048576.0;
    let of = |far: bool| g.lies.values().filter(|l| OF.contains(&l.maker) && l.far == far).fold((0u64, 0u64), |a, l| (a.0 + 1, a.1 + l.size));
    let ((n, there), (m, away)) = (of(false), of(true));
    let c = s.counts;
    format!(
        "    render: far: of the buffers that may leave the card {n} are there ({:.0} MiB), {m} in the PC's memory ({:.0} MiB, its pieces {:.0} free); {} looks; {} came to the card ({:.0} MiB), {} left it ({:.0} MiB); at most {:.0} MiB of them read over the bus at a time; {:.0} MiB left for more\n",
        mib(there),
        mib(away),
        mib(g.room(FAR)),
        c[0],
        c[1],
        mib(c[2]),
        c[3],
        mib(c[4]),
        mib(c[5]),
        left(MOST) as f64 / 1048576.0
    )
}
