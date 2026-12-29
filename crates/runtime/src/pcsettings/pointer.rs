//! The menu pointer: while a menu of the title is open (its UI manager's menu stack, `uistate`)
//! and the keyboard and mouse are the device in use, the window frees the cursor and shows the
//! port's pointer. What is under it is chosen at once, a left click does what the button that
//! confirms does there, a right click goes back, the wheel moves the selection. With the button
//! held down a slider's knob follows the pointer, and an arrow beside a value goes on as a
//! direction held down does. All of that happens in the game's own menus, on its own thread
//! (`direct`).
//!
//! Here is the rest, by a thread of the port's own: whether there is a menu with something to
//! point at, which rows are focused (the key bindings and Quit Game go by them), and the way
//! from a column of categories into the page beside it and back, which the lists don't know of
//! each other. The items: the focused node and its siblings (the children of its parent: a
//! list's rows, a grid's slots, the SETTINGS tabs), each covering its subtree's placed
//! rectangles on the title's canvas (`dispmode::canvas`, 1920x1080 units at 16:9,
//! `uistate::bounds`); the pointer is mapped from the window to the canvas as the presenter
//! fits the frame. Every list keeps a selected item (flag 0x1); the focused one is the selected
//! item of the list on the input focus's path (0x40).

use super::direct::{self, Button};
use crate::input;
use crate::uistate;
use parking_lot::Mutex;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Pointer mode now (the window frees the cursor and draws the pointer).
pub static ACTIVE: AtomicBool = AtomicBool::new(false);
/// The pointer in client pixels, and a count of moves.
pub static CLIENT_X: AtomicI32 = AtomicI32::new(-1);
pub static CLIENT_Y: AtomicI32 = AtomicI32::new(-1);
pub static MOVES: AtomicU32 = AtomicU32::new(0);

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    /// Where on the canvas (None: outside the picture).
    Left(Option<(f32, f32)>),
    Right,
    Wheel(i32),
}

static EVENTS: Mutex<Vec<(Instant, Event)>> = Mutex::new(Vec::new());
/// The left button is down over the menus (the window's, or a test's).
pub static HELD: AtomicBool = AtomicBool::new(false);

/// A pointer event from the window (or the control channel).
pub fn event(e: Event) {
    // (A click is for what lay under the pointer then, however long until the menu hears of it.)
    let e = if let Event::Left(_) = e { Event::Left(canvas_pos()) } else { e };
    let mut g = EVENTS.lock();
    if g.len() < 32 {
        g.push((Instant::now(), e));
    }
}
/// Those since the last time. (What a menu that takes no input had no ear for goes with that menu.)
pub fn take_events() -> Vec<Event> {
    std::mem::take(&mut *EVENTS.lock()).into_iter().filter(|e| e.0.elapsed() < Duration::from_millis(700)).map(|e| e.1).collect()
}

/// The pointer at canvas coordinates for tests (`pointer <x> <y>`): as if moved there.
static TEST_AT: Mutex<Option<(f32, f32)>> = Mutex::new(None);

pub fn test_move(x: f32, y: f32) {
    *TEST_AT.lock() = Some((x, y));
    MOVES.fetch_add(1, Relaxed);
    input::note_device(input::DEVICE_KBM);
}

/// Tests: the pointer at `(u, v)` of the picture as shown (`dispmode::canvas` units), placed in the
/// window's client area as a real mouse there would be (through Menu & HUD Size's mapping).
pub fn test_screen(u: f32, v: f32) -> Result<(), String> {
    let cw = crate::host::window::CLIENT_W.load(Relaxed);
    let ch = crate::host::window::CLIENT_H.load(Relaxed);
    let (ow, oh) = crate::dispmode::output_size();
    let (rx, ry, rw, rh) = crate::host::window::fit(ow, oh, cw, ch);
    if rw == 0 || rh == 0 {
        return Err("no picture in the window".into());
    }
    let (width, high) = crate::dispmode::canvas();
    let x = rx as f32 + u / width * rw as f32;
    let y = ry as f32 + v / high * rh as f32;
    *TEST_AT.lock() = None;
    CLIENT_X.store(x.round() as i32, Relaxed);
    CLIENT_Y.store(y.round() as i32, Relaxed);
    MOVES.fetch_add(1, Relaxed);
    input::note_device(input::DEVICE_KBM);
    crate::info!("pointer: test at client ({:.0}, {:.0}) of {cw}x{ch} (picture {u:.0},{v:.0}; canvas {:?})", x, y, canvas_pos());
    Ok(())
}

/// Where something lies on the canvas: from the left, from the top, to the right, down to. (A part's: how wide, how high in the last two.)
pub type Rect = (f32, f32, f32, f32);

/// The title's lists by the node their items lie in: the list's object and its first word (its class), noted as its selection changes and as it gets the input (`direct`; the first change comes as its screen opens).
static LISTS: Mutex<std::collections::BTreeMap<u64, (u64, u64)>> = Mutex::new(std::collections::BTreeMap::new());
/// `list`, of that class, has a row with this node.
pub fn note_list(list: u64, class: u64, row: Option<u64>) {
    if let Some(row) = row {
        // SAFETY: a node of a list the game works on now, on its thread.
        LISTS.lock().insert(unsafe { crate::own::rd(row + 0x2C8) }, (list, class));
    }
}

/// A list's entries, three words each with the item's node first: where they begin and end (+0x158, +0x160).
fn entries(begin: u64, end: u64) -> Option<u64> {
    (begin >= 0x10000 && end > begin && (end - begin) % 0x18 == 0 && end - begin <= 0x18 * 4096).then(|| (end - begin) / 0x18)
}

/// The items a list has in use, where the list is known. (A list that a data provider fills keeps the rows of another category as well, where they were and not marked as hidden. The inventory's Key Items lay
/// under its Weapons that way: the pointer took one of those for the item under it, and the step toward it went to the tabs. A tester's report of 2026-12-28.)
fn in_use(t: &uistate::Tree, group: u64) -> Option<Vec<u64>> {
    let (list, class) = *LISTS.lock().get(&group)?;
    let word = |b: &[u8], at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
    let mut head = [0u8; 0x168];
    if !crate::mem::copied(list, &mut head) || word(&head, 0) != class {
        return None;
    }
    let (begin, end) = (word(&head, 0x158), word(&head, 0x160));
    let mut all = vec![0u8; entries(begin, end)? as usize * 0x18];
    if !crate::mem::copied(begin, &mut all) {
        return None;
    }
    let items: Vec<u64> = all.chunks_exact(0x18).map(|e| word(e, 0)).collect();
    items.iter().any(|&n| t.holds(n) && uistate::parent(n) == group).then_some(items)
}

/// The items of a list that are there to be pointed at: in use and shown.
fn items(t: &uistate::Tree, group: u64) -> Vec<u64> {
    let used = in_use(t, group);
    let there = |n: &u64| uistate::flags(*n) & uistate::NOT_SHOWN == 0 && used.as_ref().is_none_or(|u| u.contains(n));
    t.children.get(&group).map(|k| k.iter().copied().filter(there).collect()).unwrap_or_default()
}

/// The pointer on the canvas (None: outside the frame, or unknown).
pub fn canvas_pos() -> Option<(f32, f32)> {
    if let Some(p) = *TEST_AT.lock() {
        return Some(p);
    }
    let (x, y) = (CLIENT_X.load(Relaxed), CLIENT_Y.load(Relaxed));
    if x < 0 || y < 0 {
        return None;
    }
    let cw = crate::host::window::CLIENT_W.load(Relaxed);
    let ch = crate::host::window::CLIENT_H.load(Relaxed);
    // The frame as the presenter fits it.
    let (ow, oh) = crate::dispmode::output_size();
    let (rx, ry, rw, rh) = crate::host::window::fit(ow, oh, cw, ch);
    if rw == 0 || rh == 0 {
        return None;
    }
    let (width, high) = crate::dispmode::canvas();
    let u = (x as f32 - rx as f32) / rw as f32 * width;
    let v = (y as f32 - ry as f32) / rh as f32 * high;
    // Menu & HUD Size: the interface is drawn scaled around the screen's centre.
    let s = super::ui_size();
    let (u, v) = if s < 1.0 { ((u - width / 2.0) / s + width / 2.0, (v - high / 2.0) / s + high / 2.0) } else { (u, v) };
    ((0.0..width).contains(&u) && (0.0..high).contains(&v)).then_some((u, v))
}

/// The focused items: the selected item (0x1) of each list on the input focus's path (its
/// container marked 0x40: the path runs from the screen down to the lists the player moves in,
/// e.g. the start menu's tab bar (L1/R1) and the SETTINGS tab list (Up/Down); it moves to a
/// page's list as the page is entered and back as it is left).
fn focused(t: &uistate::Tree) -> Vec<u64> {
    // (Of forty thousand nodes a few hundred are items of a list that has a selected one, and the selection only goes from one of them to another: those are looked at each time, all of them ten times a second.)
    static NEAR: Mutex<Option<(usize, Instant, Vec<u64>)>> = Mutex::new(None);
    let mut g = NEAR.lock();
    let key = t as *const uistate::Tree as usize;
    if g.as_ref().is_none_or(|n| n.0 != key || n.1.elapsed() >= Duration::from_millis(100)) {
        let mut lists = std::collections::HashSet::new();
        let mut items = Vec::new();
        for &n in t.nodes.iter().filter(|&&n| uistate::flags(n) & uistate::SELECTED != 0) {
            let p = uistate::parent(n);
            match t.children.get(&p).filter(|_| p != 0) {
                Some(l) if lists.insert(p) => items.extend(l),
                Some(_) => {}
                None => items.push(n),
            }
        }
        items.sort_unstable();
        items.dedup();
        *g = Some((key, Instant::now(), items));
    }
    let near = &g.as_ref().unwrap().2;
    near.iter()
        .copied()
        .filter(|&n| uistate::flags(n) & uistate::SELECTED != 0)
        .filter(|&n| {
            // The path runs through the list (its parent), or, in the lists a data provider fills
            // (equipment, inventory), through a node inside the selected row (its child; on the
            // equipment screen's Items row two levels down), or ends at the item itself (the main
            // menu: its rows sit in a layout container off the path).
            let p = uistate::parent(n);
            uistate::flags(n) & uistate::FOCUS_PATH != 0 || (p != 0 && t.holds(p) && uistate::flags(p) & uistate::FOCUS_PATH != 0) || path_below(t, n, 3)
        })
        .filter(|&n| uistate::absolute(t, n).is_some())
        .collect()
}

/// Whether a node within `depth` levels below `n` is on the input focus's path.
fn path_below(t: &uistate::Tree, n: u64, depth: u32) -> bool {
    depth > 0 && t.children.get(&n).is_some_and(|k| k.iter().any(|&c| uistate::flags(c) & uistate::FOCUS_PATH != 0 || path_below(t, c, depth - 1)))
}

/// Whether two items lie at one place: they share more than half of the smaller one. (Neighbours share a frame's width at most.)
pub fn one_place(a: Rect, b: Rect) -> bool {
    let area = |r: Rect| (r.2 - r.0).max(0.0) * (r.3 - r.1).max(0.0);
    let both = (a.0.max(b.0), a.1.max(b.1), a.2.min(b.2), a.3.min(b.3));
    area(both) > 0.5 * area(a).min(area(b))
}

/// (x0, y0, w, h) of an item's shown descendants whose centre lies in its right part.
pub fn value_parts(t: &uistate::Tree, living: &HashSet<u64>, item: u64) -> Vec<Rect> {
    let Some(ib) = uistate::covers(t, living, item) else { return Vec::new() };
    // (The title's own pages have the left arrow 63 % of a row's width from its left, the PC tab's 39 %: their rows reach under the panel beside them. With more than that left out a click on a value of theirs
    // was Cross, which does nothing.)
    let split = ib.0 + (ib.2 - ib.0) * 0.35;
    let mut parts: Vec<Rect> = Vec::new();
    let below = |n: u64| t.children.get(&n).into_iter().flatten().copied().filter(|k| living.contains(k));
    let mut stack: Vec<(u64, u32)> = below(item).map(|k| (k, 0)).collect();
    while let Some((n, depth)) = stack.pop() {
        if uistate::flags(n) & uistate::NOT_SHOWN != 0 {
            continue;
        }
        if let Some((ax, ay)) = uistate::place(n) {
            let (_, _, w, h) = uistate::local(n);
            if w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0 && w < 2000.0 && h < 1080.0 && ax + w / 2.0 > split {
                parts.push((ax, ay, w, h));
            }
        }
        if depth < 8 {
            stack.extend(below(n).map(|c| (c, depth + 1)));
        }
    }
    // (Nested nodes of one rectangle count once: an arrow and its glyph.)
    parts.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.total_cmp(&b.2)).then(a.3.total_cmp(&b.3)));
    parts.dedup_by(|a, b| (a.0 - b.0).abs() < 1.0 && (a.1 - b.1).abs() < 1.0 && (a.2 - b.2).abs() < 1.0 && (a.3 - b.3).abs() < 1.0);
    parts
}
fn small(r: &Rect) -> bool {
    r.2 > 4.0 && r.2 <= 64.0 && r.3 > 4.0 && r.3 <= 64.0
}
fn cx(r: &Rect) -> f32 {
    r.0 + r.2 / 2.0
}
fn cy(r: &Rect) -> f32 {
    r.1 + r.3 / 2.0
}

/// A choice's two arrows at `p` (the only two small parts of one size, side by side at one height: an inventory row's icons are not a pair) with the value between them: Left or Right, the side
/// taken from their midpoint.
pub fn arrow_at(parts: &[Rect], (x, y): (f32, f32)) -> Option<&'static str> {
    for a in parts.iter().filter(|r| small(r)) {
        let same: Vec<&Rect> = parts.iter().filter(|b| small(b) && (b.2 - a.2).abs() < 1.0 && (b.3 - a.3).abs() < 1.0 && (cy(b) - cy(a)).abs() < 6.0).collect();
        if same.len() == 2 {
            let (l, r) = if cx(same[0]) < cx(same[1]) { (same[0], same[1]) } else { (same[1], same[0]) };
            // (A value between them: the choice's text or a count, as the deposit dialog's.)
            let between = parts.iter().any(|v| !same.contains(&v) && cx(v) > cx(l) + l.2 / 2.0 && cx(v) < cx(r) - r.2 / 2.0 && (cy(v) - cy(l)).abs() < 24.0);
            if cx(r) - cx(l) >= 40.0 && between && x >= l.0 - 24.0 && x < r.0 + r.2 + 24.0 && (y - cy(l)).abs() < 48.0 {
                return Some(if x < (cx(l) + cx(r)) / 2.0 { "left" } else { "right" });
            }
        }
    }
    None
}

/// A row that is a number in its middle and nothing else (how many to store, to buy, to leave behind): whether `at` is on the arrow to its left. Both arrows lie in the row's middle here, one over the other, and are
/// only drawn beside the number. None: the row isn't like that, or it is the number itself.
pub fn beside(parts: &[Rect], row: Rect, (x, y): (f32, f32)) -> Option<bool> {
    // (`own_rect`'s corners.)
    let (mx, my) = ((row.0 + row.2) / 2.0, (row.1 + row.3) / 2.0);
    let small: Vec<&Rect> = parts.iter().filter(|r| small(r)).collect();
    let one = !small.is_empty() && small.iter().all(|r| (cx(r) - mx).abs() < 4.0 && (cy(r) - my).abs() < 16.0);
    (one && y >= row.1 && y < row.3 && (x - mx).abs() >= 20.0 && (x - mx).abs() < 100.0).then_some(x < mx)
}

/// A row whose number stands at its right end with the arrows in the same text (the level-up's), so that nothing of them is known but the narrow field the text ends in: whether `at` is on the arrow to its left. The
/// one to its right comes behind the field's end. None: the row isn't like that, or `at` is on its name.
pub fn written(parts: &[Rect], row: Rect, (x, y): (f32, f32)) -> Option<bool> {
    let field = parts.iter().filter(|r| r.3 <= 8.0 && r.2 >= 40.0 && r.2 <= 160.0).max_by(|a, b| (a.0 + a.2).total_cmp(&(b.0 + b.2)))?;
    let end = field.0 + field.2;
    // (Two digits are 30 wide.)
    (row.2 - end >= 16.0 && row.2 - end < 80.0 && y >= row.1 && y < row.3 && x >= field.0 - 12.0 && x < row.2 + 12.0).then_some(x < end - 30.0)
}

/// A slider, a thin wide bar with a small knob on it (at `at`, where that is given): its bar, and where its knob's centre is.
pub fn slider(parts: &[Rect], at: Option<(f32, f32)>) -> Option<(Rect, f32)> {
    parts.iter().filter(|r| r.2 >= 150.0 && r.3 >= 2.0 && r.3 <= 24.0).find_map(|bar| {
        if at.is_some_and(|(x, y)| x < bar.0 - 24.0 || x >= bar.0 + bar.2 + 24.0 || (y - cy(bar)).abs() > 40.0) {
            return None;
        }
        let knob = parts.iter().find(|k| small(k) && k.2 <= 48.0 && cx(k) >= bar.0 - 8.0 && cx(k) <= bar.0 + bar.2 + 8.0 && (cy(k) - cy(bar)).abs() < 24.0)?;
        Some((*bar, cx(knob)))
    })
}

/// At each vblank: the pointer's thread is called. (Until 2026-12-28 all of it was done right here, by the thread that shows the frames, up to 240 times a second and over all of the interface's nodes: some
/// milliseconds each time on an older processor, so in every menu frames came late and that thread was busy all the time.)
pub fn tick() {
    static CALLED: std::sync::LazyLock<crate::thread::Waker> = std::sync::LazyLock::new(crate::thread::Waker::new);
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let run = || {
            crate::log::set_thread_name("menu-pointer");
            loop {
                crate::thread::sleep_or_wake(Duration::from_millis(50), &CALLED);
                let t = Instant::now();
                look();
                // (A hundred and twenty times a second are as quick as any hand.)
                if let Some(rest) = Duration::from_millis(8).checked_sub(t.elapsed()) {
                    crate::thread::short_sleep(rest);
                }
            }
        };
        if let Err(e) = crate::thread::spawn_host("menu-pointer", 1 << 20, Box::new(run)) {
            crate::warn!("pointer: no thread for it: {e}");
        }
    });
    CALLED.wake();
}

fn look() {
    // (Not while the system text box is open over a menu: the character's name. The box takes
    // the keys; the pointer has nothing to point at there.)
    let menu = uistate::menu_depth().unwrap_or(0) > 0 && !crate::hle::libs::ime_dialog::active() && !crate::hle::libs::savedata::list_active();
    // Only where there is something to point at: a menu with a list the index finds (not a
    // cutscene's skip prompt, a loading screen or a title card; `POINTABLE`, kept a moment over a
    // screen's change so the pointer does not blink between menus).
    let pointable = POINTABLE.lock().is_some_and(|t| t.elapsed() < POINTABLE_HOLD);
    let want = menu && pointable && input::last_device() == input::DEVICE_KBM;
    if ACTIVE.swap(want, Relaxed) != want {
        crate::info!("pointer: {}", if want { "on (a menu with items is open, keyboard and mouse in use)" } else { "off" });
        crate::host::window::pointer_mode_changed();
        EVENTS.lock().clear();
        if !want {
            *TEST_AT.lock() = None;
            HELD.store(false, Relaxed);
            direct::forget();
        }
    }
    // The focus is followed while any menu is open (the pad's moves too: the pointer then
    // starts from the item the player left), forgotten when the menus close.
    if !menu {
        *STATE.lock() = None;
        return;
    }
    // Another menu screen: its rows may be nodes made for it (lists a data provider fills).
    uistate::renew(uistate::menu_top().unwrap_or(0));
    let Some(tree) = uistate::tree() else { return };
    // The nodes are read with their pools held mapped (`uistate::guarded`; skipped once
    // when the title's mappings change meanwhile).
    uistate::guarded(&tree, || tick_nodes(&tree, want));
}

/// When the last screen with items to point at was seen (`tick`'s condition for the pointer).
static POINTABLE: Mutex<Option<Instant>> = Mutex::new(None);
const POINTABLE_HOLD: Duration = Duration::from_millis(400);
/// A menu with something to choose is open, whatever it is steered by. (A cutscene's skip prompt and a place's name are menus to the title too.)
pub fn menu_open() -> bool {
    POINTABLE.lock().is_some_and(|t| t.elapsed() < POINTABLE_HOLD)
}
/// Items at least this wide and this tall (canvas units) are panels, not the pointer's targets
/// (the storage screen's are 505x700 and 625x700; a wide list's rows are ~1200x132).
pub const PANEL_SIDE: f32 = 400.0;

/// Since when the screen has had items without a break, and how long before the pointer shows.
static POINTABLE_SINCE: Mutex<Option<Instant>> = Mutex::new(None);
const POINTABLE_SETTLE: Duration = Duration::from_millis(60);

/// A node's scene root (its topmost ancestor in the index) and whether the node and every
/// ancestor are shown (no `uistate::NOT_SHOWN` flag).
fn root_shown(t: &uistate::Tree, n: u64) -> (u64, bool) {
    let (mut a, mut shown) = (n, true);
    for _ in 0..64 {
        shown &= uistate::flags(a) & uistate::NOT_SHOWN == 0;
        let p = uistate::parent(a);
        if p == 0 || !t.holds(p) {
            break;
        }
        a = p;
    }
    (a, shown)
}

/// The screen's other lists (a container with a selected item: every list keeps one, in the
/// scenes of the focused items, shown) and the item of theirs under the pointer: (list, item).
fn other_item_at(t: &uistate::Tree, found: &[u64], (x, y): (f32, f32), click: bool) -> Option<(u64, u64, bool)> {
    let roots: Vec<u64> = found.iter().map(|&f| root_shown(t, f).0).collect();
    let groups: Vec<u64> = found.iter().map(|&n| uistate::parent(n)).collect();
    let mut lists: Vec<u64> = Vec::new();
    for &n in &t.nodes {
        if uistate::flags(n) & uistate::SELECTED == 0 {
            continue;
        }
        let p = uistate::parent(n);
        if p == 0 || !t.holds(p) || groups.contains(&p) || lists.contains(&p) {
            continue;
        }
        // (Any scene: a SETTINGS category's page is a scene of its own beside the list's. Shown:
        // no hidden or clipped node on the item's path.)
        let (_, shown) = root_shown(t, n);
        if shown {
            lists.push(p);
        }
    }
    let mut best: Option<(f32, u64, u64)> = None;
    for &list in &lists {
        for k in items(t, list) {
            if let Some(r) = uistate::bounds(t, k) {
                let area = (r.2 - r.0) * (r.3 - r.1);
                if x >= r.0 && x < r.2 && y >= r.1 && y < r.3 && area > 16.0 && best.is_none_or(|b| area < b.0) {
                    best = Some((area, list, k));
                }
            }
        }
    }
    static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if click && LOGGED.fetch_add(1, Relaxed) < 20 {
        // (Diagnosis: the selected items under the point, whatever their scene: root, shown.)
        let under: Vec<String> = t
            .nodes
            .iter()
            .copied()
            .filter(|&n| uistate::flags(n) & uistate::SELECTED != 0)
            .filter(|&n| uistate::bounds(t, n).is_some_and(|r| x >= r.0 && x < r.2 && y >= r.1 && y < r.3))
            .take(6)
            .map(|n| {
                let (root, shown) = root_shown(t, n);
                format!("{n:#x} (root {root:#x}, shown {shown}, flags {:#x})", uistate::flags(n))
            })
            .collect();
        crate::info!("pointer: a click off the focused lists at ({x:.0}, {y:.0}): {} other lists in the scene, item {:?}; the focused items' roots {:x?}; selected items there: {}", lists.len(), best.map(|b| b.2), roots, under.join(", "));
    }
    best.map(|(_, list, item)| (list, item, roots.contains(&root_shown(t, item).0)))
}

/// A narrow column of items at the left (the SETTINGS categories): where its right edge is.
fn column(t: &uistate::Tree, list: u64) -> Option<f32> {
    let xs: Vec<f32> = items(t, list).into_iter().filter_map(|k| uistate::absolute(t, k).map(|p| p.0)).collect();
    let right = uistate::bounds(t, list)?.2;
    (xs.len() >= 2 && xs.iter().all(|x| (x - xs[0]).abs() < 4.0) && right < 768.0).then_some(right)
}
/// Whether one of a list's shown items lies there.
fn shown_item_at(t: &uistate::Tree, list: u64, (x, y): (f32, f32)) -> bool {
    items(t, list).into_iter().filter(|&k| root_shown(t, k).1).filter_map(|k| uistate::bounds(t, k)).any(|r| x >= r.0 && x < r.2 && y >= r.1 && y < r.3)
}


/// What the pointer's thread keeps while a menu is open.
#[derive(Default)]
struct State {
    /// The focused items last seen.
    focused: Vec<u64>,
    logged: u32,
    /// The column of categories the page in focus was entered from, and the menu that was on top then.
    back: Option<(u64, u64)>,
    /// The pointer's moves looked at, and when it last looked beside the lists in focus.
    moves: u32,
    beside: Option<Instant>,
}
static STATE: Mutex<Option<State>> = Mutex::new(None);

/// `look`'s part that reads the UI nodes (under `uistate::guarded`).
fn tick_nodes(tree: &std::sync::Arc<uistate::Tree>, want: bool) {
    let mut g = STATE.lock();
    let s = g.get_or_insert_with(|| State { moves: MOVES.load(Relaxed), ..State::default() });
    let found = focused(tree);
    {
        // Shown once a screen has had items for a moment, kept while it has them: a cutscene's
        // first frames can carry the closing menu's items for a frame or two (the pointer
        // blinked on for 0.2 s as the opening cutscene began, -141417).
        let now = Instant::now();
        let mut since = POINTABLE_SINCE.lock();
        if found.is_empty() {
            *since = None;
        } else if ACTIVE.load(Relaxed) || now.duration_since(*since.get_or_insert(now)) >= POINTABLE_SETTLE {
            *POINTABLE.lock() = Some(now);
        }
    }
    let top = uistate::menu_top().unwrap_or(0);
    if found != s.focused {
        // (From a column of categories into the page of one: a click on another category goes back there.)
        let left = s.focused.iter().map(|&n| uistate::parent(n)).filter(|g| !found.iter().any(|&n| uistate::parent(n) == *g)).find(|&g| column(tree, g).is_some());
        if let Some(g) = left {
            s.back = Some((g, top));
        } else if s.back.is_some_and(|b| found.iter().any(|&n| uistate::parent(n) == b.0)) {
            s.back = None;
        }
        for &n in found.iter().filter(|n| !s.focused.contains(n)) {
            if s.logged < 60 {
                s.logged += 1;
                crate::info!("pointer: focus on node {n:#x} at {:?}{}", uistate::bounds(tree, n), if want { "" } else { " (followed, the pointer off)" });
            }
        }
        s.focused = found.clone();
    }
    super::bindings::tick(tree, &found);
    crate::quit::tick(&found);
    let moves = MOVES.load(Relaxed);
    if !want {
        s.moves = moves;
        return;
    }
    if let Some(at) = direct::missed() {
        direct::settle(match way(tree, s, &found, top, at, true) {
            Some(b) => {
                direct::ask(b);
                // (A screen without a list: the button alone.)
                !found.is_empty()
            }
            None => false,
        });
    }
    // Over a row of the page beside the column in focus, which shows what the chosen category holds: into it. (Only where that page's rows have values, as those of the settings do: elsewhere the button
    // that goes in may do something else.)
    if moves != s.moves && s.beside.is_none_or(|t| t.elapsed() > Duration::from_millis(60)) {
        s.moves = moves;
        s.beside = Some(Instant::now());
        if let Some(at) = canvas_pos().filter(|_| !found.is_empty() && !direct::on_a_row())
            && let Some(b @ Button::Confirm) = way(tree, s, &found, top, at, false)
        {
            direct::enter(b);
            s.beside = Some(Instant::now() + Duration::from_millis(400));
        }
    }
}

/// The button that takes the focus to where the pointer is, off the rows of the lists that have it. `click`: it was clicked there.
fn way(tree: &uistate::Tree, s: &State, found: &[u64], top: u64, at: (f32, f32), click: bool) -> Option<Button> {
    if found.is_empty() {
        return Some(Button::Confirm);
    }
    // The column on the left this page was entered from.
    if s.back.filter(|b| b.1 == top).is_some_and(|b| shown_item_at(tree, b.0, at)) {
        return Some(Button::Back);
    }
    // A page on the right of the lists in focus: only from a narrow column of items at the left
    // (the SETTINGS categories, whose Cross opens the page) into a page of another scene:
    // from a grid Cross acts on the item (the storage screen's Deposit), and
    // beside a wide list a passive detail panel keeps selected rows too (a
    // shop's or the equipment's: Cross there would buy or equip; a review).
    // (The character creation has all its pages in one scene, and Cross on its columns does nothing else than open them: until 2026-12-29 a click on a page that was still grey was lost.)
    let creation = click && uistate::menu_name().is_some_and(|n| n.starts_with("cc_"));
    let (list, _, same_scene) = other_item_at(tree, found, at, click)?;
    let right = found.iter().filter_map(|&f| column(tree, uistate::parent(f))).fold(f32::NAN, f32::max);
    ((!same_scene || creation) && at.0 >= right && (click || items(tree, list).iter().any(|&n| direct::has_value(tree, n)))).then_some(Button::Confirm)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_behind_another_is_at_its_place_and_a_neighbour_is_not() {
        // (The inventory's list as the tester had it: Weapons' first row, Key Items' first row left behind it, Weapons' second row.)
        let (row, left, next) = ((107.0, 298.0, 1311.0, 430.0), (107.0, 298.0, 1201.0, 430.0), (107.0, 412.0, 1201.0, 544.0));
        assert!(one_place(row, left) && one_place(left, row));
        assert!(!one_place(row, next) && !one_place(left, next));
    }

    /// A choice's arrows, and a slider's line with its knob: where a click on them is one.
    #[test]
    fn arrows_and_sliders_are_where_they_are_drawn() {
        let parts = vec![(1000.0, 500.0, 20.0, 20.0), (1080.0, 500.0, 40.0, 20.0), (1200.0, 500.0, 20.0, 20.0)];
        assert_eq!((arrow_at(&parts, (1005.0, 510.0)), arrow_at(&parts, (1210.0, 510.0)), arrow_at(&parts, (700.0, 510.0))), (Some("left"), Some("right"), None));
        // How many items to store: a line and both arrows in the row's middle, one over the other. The number itself confirms.
        let (row, how_many) = ((747.5, 551.9, 1172.3, 589.9), [(854.0, 588.0, 212.0, 2.0), (950.0, 556.0, 20.0, 20.0)]);
        assert_eq!([919.0, 960.0, 1000.0, 1160.0].map(|x| beside(&how_many, row, (x, 566.0))), [Some(true), None, Some(false), None]);
        assert_eq!((arrow_at(&how_many, (919.0, 566.0)), beside(&parts, row, (919.0, 566.0))), (None, None));
        // The level-up's Vitality, 12 and what it is to be: that number's arrows are at 513 and 586, its name to the left does nothing.
        let (row, vitality) = ((96.0, 472.0, 604.0, 516.0), [(333.0, 474.0, 271.0, 32.0), (373.0, 501.0, 80.0, 5.0), (463.0, 482.0, 11.0, 20.0), (484.0, 501.0, 80.0, 5.0)]);
        assert_eq!([140.0, 440.0, 513.0, 552.0, 586.0, 640.0].map(|x| written(&vitality, row, (x, 498.0))), [None, None, Some(true), Some(false), Some(false), None]);
        assert_eq!((arrow_at(&vitality, (586.0, 498.0)), beside(&vitality, row, (586.0, 498.0)), written(&how_many, (747.5, 551.9, 1172.3, 589.9), (919.0, 566.0))), (None, None, None));
        let bar: Rect = (1000.0, 500.0, 300.0, 8.0);
        let parts = vec![bar, (1018.0, 492.0, 24.0, 24.0)];
        assert_eq!((slider(&parts, Some((1200.0, 504.0))), slider(&parts, Some((700.0, 504.0)))), (Some((bar, 1030.0)), None));
    }

    /// Clicks are for where the pointer was.
    #[test]
    fn a_click_keeps_its_place() {
        test_move(100.0, 200.0);
        event(Event::Left(None));
        test_move(300.0, 400.0);
        event(Event::Wheel(-1));
        assert_eq!(take_events(), [Event::Left(Some((100.0, 200.0))), Event::Wheel(-1)]);
        assert!(take_events().is_empty());
        *TEST_AT.lock() = None;
    }
}
