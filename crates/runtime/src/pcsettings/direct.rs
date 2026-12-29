//! What is under the mouse is chosen in the game's own menu, and a click counts there, in the same frame: on the game's own thread, where its menus are handed the input.
//!
//! Once a frame the UI manager hands the input down to the menu on top (0xdea160): the outermost list gets it, hands it to its selected row, that one to the list on its page, and so on (`UIBehaviorMenuList`'s
//! 0xe30c80, `UIBehaviorInputGrid`'s 0xf653a0). The input is a block of numbers, three for each button: pressed in this frame, let go in it, held (`Button`). Right before a list looks at it, ours looks whether
//! the pointer is on one of its rows, has the list go there by its own function (0xe2a8d0, which its rows' own moves go through as well: highlight, scrolling, help text), and for a click puts the button into
//! the input for this one time. So the row lights up and does what it does in the frame that is being made, however long the last one took.
//!
//! (Until 2026-12-29 the pointer pressed the buttons of a pretended controller instead: a direction toward the row, which a hook turned into the jump, then Cross, each held for 60 ms and 110 ms apart. A click right
//! after a move came up to a fifth of a second late. And whether a row has a value to be dragged was guessed by what it looks like, a thin wide line with something small on it. The character creator's rows look
//! like that and have none: seventeen of the owner's eighteen clicks on its Class went to a slider that isn't there.)
//!
//! **A row that is grey can't be chosen**, and the list's function answers for one with its first row. (That was the selection that jumped to the top of PC Settings when the pointer was on such a row.) So it is asked
//! the way the function does it itself, and the selection stays where it is.
//!
//! Rows that hold a value are told by what works on their input: a slider (0xe5ba20) or a choice (0xfcee70). A slider is set to where the pointer is by the message its own steps send.

use super::pointer::{self, Rect};
use crate::own::{base, rd, wr};
use crate::uistate;
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

crate::own::own! {
    menu_input(also): 0xdea160, fn(f32, u64, u64), menu_input;
    list_goes(also): 0xe2a8d0, fn(f64, u64, u32, u32, u32, u32) -> u32, list_goes;
    list_input(also): 0xe30c80, fn(u64, u64) -> i32, list_input;
    grid_input(also): 0xf653a0, fn(u64, u64) -> i32, grid_input;
    tabs_input(also): 0xe13630, fn(u64, u64) -> u32, tabs_input;
    button_input(also): 0xe3b430, fn(u64, u64) -> i32, button_input;
}

/// The game's functions this calls, all of them where the game calls them itself.
const SELECT_CELL: u64 = 0xf648b0;
const CELLS_OF: u64 = 0xf640c0;
const CELL: u64 = 0xf63db0;
const NODE_OF: u64 = 0xe09a80;
const TAB_NODE: u64 = 0x8dcbc0;
const GO_TO_TAB: u64 = 0xe12bc0;
const RESOLVE: u64 = 0x8d8e40;
const ROWS: u64 = 0xf30540;
const KIND_OF_ROWS: u64 = 0xf30760;
const ROW_STATE: u64 = 0xf30770;
const ALL_ROWS_STATE: u64 = 0xf307d0;
const CONTEXT: u64 = 0x8ddd10;
const SOUND: u64 = 0xdfc0f0;
const SEND: u64 = 0xe0ca40;
/// What works on a row's input: a slider, a choice, one that hands it on to other nodes.
const SLIDER: u64 = 0xe5ba20;
const CHOICE: u64 = 0xfcee70;
const HANDS_ON: u64 = 0xe1b6d0;
/// A list, a grid.
const LIST: u64 = 0xe30c80;
const GRID: u64 = 0xf653a0;
/// What does something once its button is pressed.
const BUTTON: u64 = 0xe3b430;
/// The start menu's own look at the input, in front of its bar of tabs: it goes through them by the shoulder buttons, and opens the page of the tab the bar is at.
const START_MENU: u64 = 0x14ae4f0;
/// Messages to a row's value, by the places in the game's module that stand for them: what a whole number is, with its least and most; what a number is; set the one, the other.
const ASK_WHOLE: u64 = 0x329dfe8;
const ASK_NUMBER: u64 = 0x329dfe9;
const SET_WHOLE: u64 = 0x2791b56;
const SET_NUMBER: u64 = 0x27b6b0c;

/// The game's function at `at`.
macro_rules! game {
    ($at:expr, fn($($t:ty),*) $(-> $r:ty)?) => {
        std::mem::transmute::<u64, extern "sysv64" fn($($t),*) $(-> $r)?>(base() + $at)
    };
}

/// A button in the menus' input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Button {
    Up,
    Right,
    Down,
    Left,
    Back,
    Confirm,
    /// A page back and on, where a list has pages: the shoulder buttons, or those below them.
    Page(bool),
    Page2(bool),
}
impl Button {
    /// The numbers that are 1 as it is pressed, and as it is let go: each that the controller's own button sets there (read in the game, 2026-12-29). Three for the button itself, pressed, let go and held; the
    /// menus' own confirm and back (some look at those alone: a page of the settings goes back by it, and the start menu closed behind it where only the button was pressed); directions with the stick counted in.
    fn at(self) -> (&'static [u64], &'static [u64]) {
        match self {
            Button::Up => (&[0x38, 0x154, 0x15c, 0x238, 0x23c], &[0x158]),
            Button::Right => (&[0x04, 0x44, 0x160, 0x168, 0x250, 0x254], &[0x164]),
            Button::Down => (&[0x3c, 0x16c, 0x174, 0x240, 0x244], &[0x170]),
            Button::Left => (&[0x00, 0x40, 0x178, 0x180, 0x248, 0x24c], &[0x17c]),
            Button::Back => (&[0x50, 0xf4, 0xfc, 0x184, 0x18c], &[0xf8, 0x188]),
            Button::Confirm => (&[0x08, 0x4c, 0x100, 0x108, 0x190, 0x198], &[0x104, 0x194]),
            Button::Page(false) => (&[0x10c, 0x114, 0x258, 0x25c], &[0x110]),
            Button::Page(true) => (&[0x118, 0x120, 0x260, 0x264], &[0x11c]),
            Button::Page2(false) => (&[0x13c, 0x144], &[0x140]),
            Button::Page2(true) => (&[0x148, 0x150], &[0x14c]),
        }
    }
}

/// A click that waits for the list it was made on.
#[derive(Clone, Copy, Debug)]
struct Click {
    at: (f32, f32),
    since: Instant,
    /// The menu on top then: a click made on another one isn't this one's.
    scene: u64,
    /// The pointer's thread has the focus on its way to where it was made.
    through: bool,
    /// Lists were asked and it was on none of their rows.
    missed: bool,
}
/// So long a click waits: while the menu comes in it takes no input.
const WAITS: Duration = Duration::from_millis(700);

/// The value the held button changes.
struct Hold {
    list: u64,
    item: u64,
    what: Held,
}
enum Held {
    /// An arrow: which button, and when it goes on; where the sign at a slider's end is, if it is one of those.
    Arrow(Button, Instant, Option<Rect>),
    /// A slider: what works on its input, where its line is, what it was set to last and when that was heard.
    Slider { part: u64, bar: Rect, last: Option<u32>, heard: Option<Instant> },
}
/// An arrow held goes on after this, and then so often. (As the game does with a direction held down.)
const HOLDS: (Duration, Duration) = (Duration::from_millis(400), Duration::from_millis(90));

#[derive(Default)]
struct Hand {
    /// The pointer's moves that were looked at.
    moves: u32,
    click: Option<Click>,
    /// Buttons to be pressed, one a frame; the one pressed in the last, which is let go in this one.
    line: VecDeque<Button>,
    down: Option<(Button, u64)>,
    hold: Option<Hold>,
    /// The lists of the last frame. A click opened what came since: there the row under a resting pointer is chosen too.
    lists: Vec<u64>,
    clicked: Option<Instant>,
}
/// So long after a click what comes was opened by it.
const OPENED: Duration = Duration::from_millis(1500);
static HAND: Mutex<Option<Hand>> = Mutex::new(None);

/// This frame's look at the menus.
struct Pass {
    input: u64,
    at: Option<(f32, f32)>,
    moved: bool,
    scene: u64,
    /// Numbers of the input that were changed for this frame: where, and what they were.
    put: Vec<(u64, f32)>,
    lists: Vec<u64>,
    /// A click was given to a list's row, which hasn't answered yet; the pointer is on a row of one of the lists.
    given: bool,
    on: bool,
}
static PASS: Mutex<Option<Pass>> = Mutex::new(None);

impl Pass {
    /// `button` is pressed in this frame, or let go.
    fn put(&mut self, button: Button, down: bool) {
        let (pressed, let_go) = button.at();
        for a in if down { pressed } else { let_go } {
            // SAFETY: the menus' input of this frame, which the game copies there anew in each (0x4cc bytes) and hands to the menus now.
            unsafe {
                self.put.push((self.input + a, rd(self.input + a)));
                wr(self.input + a, 1.0f32);
            }
        }
        if down && button == Button::Confirm {
            crate::input::note_cross();
        }
    }
}

/// Buttons the pointer's thread wants pressed: back to the column a page was opened from, into a page.
pub fn ask(button: Button) {
    let mut g = HAND.lock();
    let h = g.get_or_insert_default();
    if h.line.len() < 8 {
        h.line.push_back(button);
    }
}

/// Into the page the pointer has gone to, where the row under it is chosen even if it lies still by then.
pub fn enter(button: Button) {
    ask(button);
    if let Some(h) = HAND.lock().as_mut() {
        h.clicked = Some(Instant::now());
    }
}

/// A click none of the lists had a row for: where. (Asked by the pointer's thread; told once.)
pub fn missed() -> Option<(f32, f32)> {
    let mut g = HAND.lock();
    let c = g.as_mut()?.click.as_mut().filter(|c| c.missed && !c.through)?;
    c.missed = false;
    Some(c.at)
}
/// What becomes of it: the focus goes where it was made, and it counts there; or nothing.
pub fn settle(through: bool) {
    if let Some(h) = HAND.lock().as_mut() {
        match h.click.as_mut().filter(|_| through) {
            Some(c) => (c.through, c.since) = (true, Instant::now()),
            None => h.click = None,
        }
    }
}
/// Whether the pointer was on one of the lists' rows in the last frame.
pub fn on_a_row() -> bool {
    ON.load(Relaxed) != 0
}
static ON: AtomicU32 = AtomicU32::new(0);

/// The pointer is gone.
pub fn forget() {
    *HAND.lock() = None;
    ON.store(0, Relaxed);
}

fn begin(input: u64) {
    let mut g = HAND.lock();
    let h = g.get_or_insert_with(|| Hand { moves: pointer::MOVES.load(Relaxed), ..Hand::default() });
    let scene = uistate::menu_top().unwrap_or(0);
    let now = Instant::now();
    for e in pointer::take_events() {
        match e {
            pointer::Event::Left(at) => {
                if let Some(at) = at.or_else(pointer::canvas_pos) {
                    h.click = Some(Click { at, since: now, scene, through: false, missed: false });
                }
            }
            pointer::Event::Right => h.line.push_back(Button::Back),
            pointer::Event::Wheel(n) => (0..n.unsigned_abs().min(4)).for_each(|_| h.line.push_back(if n > 0 { Button::Up } else { Button::Down })),
        }
    }
    if h.click.is_some_and(|c| now.duration_since(c.since) > WAITS || !c.through && c.scene != scene) {
        h.click = None;
    }
    let moves = pointer::MOVES.load(Relaxed);
    let mut p = Pass { input, at: pointer::canvas_pos(), moved: moves != h.moves, scene, put: Vec::new(), lists: Vec::new(), given: false, on: false };
    // (One button a frame, and let go in the next, as a hand would at its quickest. What another menu got the press of isn't let go in this one.)
    if let Some((b, of)) = h.down.take() {
        if of == scene {
            p.put(b, false);
        }
    } else if let Some(b) = h.line.pop_front() {
        p.put(b, true);
        h.down = Some((b, scene));
    }
    h.moves = moves;
    drop(g);
    *PASS.lock() = Some(p);
}

fn end() {
    let Some(p) = PASS.lock().take() else { return };
    for (at, was) in p.put.iter().rev() {
        // SAFETY: as in `Pass::put`.
        unsafe { wr(*at, *was) };
    }
    ON.store(p.on as u32, Relaxed);
    let mut g = HAND.lock();
    let Some(h) = g.as_mut() else { return };
    // (No list at all: the menu takes no input now. What was moved over meanwhile is looked at once it does.)
    if p.lists.is_empty() {
        h.moves = h.moves.wrapping_sub(p.moved as u32);
        return;
    }
    if let Some(c) = h.click.as_mut().filter(|c| !c.through) {
        c.missed = true;
    }
    if p.lists != h.lists {
        (h.lists, h.clicked) = (p.lists, None);
    }
}

/// In place of the UI manager's step that hands the input to the menus.
extern "sysv64" fn menu_input(dt: f32, manager: u64, input: u64) {
    let Some(f) = own::menu_input() else { return };
    if !pointer::ACTIVE.load(Relaxed) || input == 0 {
        return f(dt, manager, input);
    }
    begin(input);
    f(dt, manager, input);
    end();
}

/// Around the function by which a list goes to a row: so it is known which lists there are (`pointer::note_list`), those too that never had the input.
extern "sysv64" fn list_goes(way: f64, list: u64, row: u32, a: u32, b: u32, c: u32) -> u32 {
    if let Some(l) = List::of(list) {
        // SAFETY: the list the game works on.
        pointer::note_list(list, unsafe { rd(list) }, l.rows.iter().find(|n| **n != 0).copied());
    }
    own::list_goes().map_or(0, |f| f(way, list, row, a, b, c))
}

/// In place of a list's own look at the input. `p`: the input, the frame's seconds, whether somebody has taken it already (1: this part of the menu is off, 2: taken).
extern "sysv64" fn list_input(list: u64, p: u64) -> i32 {
    let Some(f) = own::list_input() else { return 0 };
    // SAFETY: what the menus hand down.
    let taken: u32 = unsafe { rd(p + 0xc) };
    let given = look(p, taken == 2, |pass, hand| List::of(list).is_some_and(|l| if taken == 0 { l.under(pass, hand) } else { l.bar(pass, hand) }));
    answered(given, f(list, p))
}

/// And of a grid's.
extern "sysv64" fn grid_input(grid: u64, p: u64) -> i32 {
    let Some(f) = own::grid_input() else { return 0 };
    let given = look(p, false, |pass, hand| Grid::of(grid).is_some_and(|g| g.under(pass, hand)));
    answered(given, f(grid, p))
}

/// And of a bar of tabs with a page each, the start menu's: a click on a tab goes there. (Not the pointer alone, as with the lists that are tabs.)
extern "sysv64" fn tabs_input(tabs: u64, p: u64) -> u32 {
    let Some(f) = own::tabs_input() else { return 0 };
    look(p, false, |pass, hand| {
        tab_under(tabs, pass, hand);
        false
    });
    f(tabs, p)
}

fn tab_under(tabs: u64, p: &mut Pass, h: &mut Hand) {
    let click = h.click.filter(|c| c.through || c.scene == p.scene);
    let (Some(tree), Some((x, y))) = (uistate::tree(), click.map(|c| c.at).or(p.at)) else { return };
    // SAFETY: the bar the game works on right now, on this thread: its tabs, a pointer each (from +0x1e8 to +0x1f0: what the tab is first, its page's node at +0x30), and as it goes to one itself.
    unsafe {
        let (from, to) = (rd::<u64>(tabs + 0x1e8), rd::<u64>(tabs + 0x1f0));
        if from == 0 || to <= from || to - from > 8 * 64 {
            return;
        }
        let (world, own): (u64, u64) = (rd(rd::<u64>(tabs + 0x18) + 0x10), game!(NODE_OF, fn(u64) -> u64)(tabs + 0xe0));
        let there = (0..(to - from) / 8).find(|i| {
            let tab: u64 = rd(from + 8 * i);
            let (head, page) = if tab == 0 { (0, 0) } else { (rd::<u64>(tab), rd::<u64>(tab + 0x30)) };
            // (One whose page is hidden isn't there now.)
            if head == 0 || page == 0 || uistate::flags_up_to(page, own) & 2 != 0 {
                return false;
            }
            let node = game!(TAB_NODE, fn(u64, u32, u64, u32, u32, u32) -> u64)(head, 0x1479_eeb5, world, 1, 0x7bf3_b2fb, 0x7d37_6697);
            node != 0 && uistate::with_living(|living| uistate::covers(&tree, living, node)).is_some_and(|r| x >= r.0 && x < r.2 && y >= r.1 && y < r.3)
        });
        let Some(i) = there else { return };
        p.on = true;
        if click.is_none() {
            return;
        }
        (h.click, h.clicked) = (None, Some(Instant::now()));
        let was: i32 = rd(tabs + 0x210);
        if was != i as i32 {
            say(|| format!("a click on tab {i} of the bar {tabs:#x} (it was at {was})"));
            game!(GO_TO_TAB, fn(u64, u32))(tabs, i as u32);
            game!(SOUND, fn(u64, *const [u64; 7]))(rd::<u64>(tabs + 0x110) + 0xd0, &context(tabs));
            COUNTS[4].fetch_add(1, Relaxed);
        }
    }
}

/// And of a button that is alone on its page (Save and Exit Game): what hands it the input knows of no list.
extern "sysv64" fn button_input(button: u64, p: u64) -> i32 {
    let Some(f) = own::button_input() else { return 0 };
    look(p, false, |pass, hand| {
        if pass.lists.is_empty() {
            button_under(button, pass, hand);
        }
        false
    });
    f(button, p)
}

fn button_under(button: u64, p: &mut Pass, h: &mut Hand) {
    // SAFETY: the button the game works on right now, on this thread.
    let node = unsafe { game!(NODE_OF, fn(u64) -> u64)(button + 0xe0) };
    // (One that stands for a whole list, as the inventory's: that is asked next.)
    if node == 0 || parts_of(node, 5, false).iter().any(|x| matches!(x.0, LIST | GRID | HANDS_ON)) {
        return;
    }
    p.lists.push(button);
    let click = h.click.filter(|c| c.through || c.scene == p.scene);
    let (Some(tree), Some((x, y))) = (uistate::tree(), click.map(|c| c.at).or(p.at)) else { return };
    if !uistate::with_living(|living| uistate::covers(&tree, living, node)).is_some_and(|r| x >= r.0 && x < r.2 && y >= r.1 && y < r.3) {
        return;
    }
    p.on = true;
    if click.is_none() {
        return;
    }
    (h.click, h.clicked) = (None, Some(Instant::now()));
    say(|| format!("a click on the button {node:#x}: Confirm with the next frame"));
    // (Something else of its own looks at the input before it does, and has for this frame.)
    h.line.push_back(Button::Confirm);
}

/// `taken`: also where somebody has taken the input already.
fn look(p: u64, taken: bool, f: impl FnOnce(&mut Pass, &mut Hand) -> bool) -> bool {
    // SAFETY: what the menus hand down.
    let (input, free) = unsafe { (rd::<u64>(p), rd::<u32>(p + 0xc) == 0) };
    // (A list inside a list's own work: never seen, and not looked at twice.)
    let Some(mut g) = PASS.try_lock() else { return false };
    let Some(pass) = g.as_mut().filter(|x| x.input == input && (free || taken)) else { return false };
    let mut h = HAND.lock();
    h.as_mut().is_some_and(|h| f(pass, h))
}
/// A row that did something with the click isn't told that the button was let go: what it opened would be.
fn answered(given: bool, r: i32) -> i32 {
    if given && r == 1 {
        if let Some(h) = HAND.lock().as_mut() {
            h.down = None;
        }
    }
    r
}

/// What the game's evaluators are asked with (seven words), for a part of a menu.
///
/// # Safety
/// `part` is one of the menu's parts, on the thread that works on it.
unsafe fn context(part: u64) -> [u64; 7] {
    let mut c = [0u64; 7];
    // SAFETY: the caller's.
    unsafe { game!(CONTEXT, fn(*mut [u64; 7], u64) -> u64)(&mut c, part) };
    c
}
/// What an evaluator says (a whole number, a yes, or a number's bits by `f32`).
///
/// # Safety
/// As `context`; `of` is an evaluator or 0.
unsafe fn says(of: u64, c: &[u64; 7]) -> Option<u32> {
    // SAFETY: the caller's.
    unsafe { (of != 0).then(|| std::mem::transmute::<u64, extern "sysv64" fn(u64, *const [u64; 7]) -> u32>(rd(rd::<u64>(of) + 0x60))(of, c)) }
}
/// # Safety
/// As `says`.
unsafe fn says_number(of: u64, c: &[u64; 7]) -> Option<f32> {
    // SAFETY: the caller's.
    unsafe { (of != 0).then(|| std::mem::transmute::<u64, extern "sysv64" fn(u64, *const [u64; 7]) -> f32>(rd(rd::<u64>(of) + 0x60))(of, c)) }
}
/// The object behind a handle of the game's at `handle` (its last answer behind it, and the state of things that was for).
///
/// # Safety
/// As `context`.
unsafe fn behind(part: u64, handle: u64) -> u64 {
    // SAFETY: the caller's; as every one of the list's functions does it.
    unsafe {
        let world: u64 = rd(rd::<u64>(part + 0x18) + 0x10);
        let (had, of, now) = (rd::<u64>(handle + 0x10), rd::<u32>(handle + 0x18), rd::<u32>(world + 0x18));
        if had != 0 && of == now {
            return had;
        }
        let o = game!(RESOLVE, fn(u64, u32, u32, u64, u32, u32) -> u64)(world, 0, 0, handle, u32::MAX, u32::MAX);
        wr(handle + 0x10, o);
        wr(handle + 0x18, now);
        o
    }
}

/// A list of the game's menus, as it is now.
struct List {
    at: u64,
    /// What its kind of list is like, its own node, the rows' nodes, who fills it (0: nobody, its rows are its own), the selected row's number.
    like: u64,
    node: u64,
    rows: Vec<u64>,
    filled: u64,
    selected: i32,
}

/// Two rows are this far apart at most to have nothing between them (the settings' are six).
const GAP: f32 = 8.0;
/// Lists longer than this aren't lists.
const MOST: u64 = 4096;

impl List {
    fn of(at: u64) -> Option<List> {
        // SAFETY: the list the game works on right now, on this thread.
        unsafe {
            let (from, to) = (rd::<u64>(at + 0x158), rd::<u64>(at + 0x160));
            if from == 0 || to <= from || (to - from) % 0x18 != 0 || (to - from) / 0x18 > MOST {
                return None;
            }
            let rows: Vec<u64> = (0..(to - from) / 0x18).map(|k| rd(from + 0x18 * k)).collect();
            let node = game!(NODE_OF, fn(u64) -> u64)(at + 0xe0);
            let l = List { at, like: rd(at + 0x110), node, rows, filled: behind(at, at + 0x290), selected: rd(at + 0x2b0) };
            (l.like != 0).then_some(l)
        }
    }

    /// A row of tabs: moved with the shoulder buttons, or from side to side while what it lies in hands the input on to the pages as well (the kinds of items in the inventory and in a shop). The pointer goes over
    /// them to somewhere else as often as not: a click chooses one, nothing else is asked of it. (Confirm would be the page's: it bought the first of the wares.)
    fn tabs(&self) -> bool {
        // SAFETY: as `of`.
        match unsafe { rd::<u32>(self.like + 0xfc) } {
            2 | 4 => true,
            0 => parts_of(self.node, 5, false).iter().any(|x| x.0 == HANDS_ON),
            _ => false,
        }
    }

    /// The rows at a place, their nodes and rectangles, of those there and shown: first those whose own rectangle it is in, and of them the one whose middle is nearest. (Their glow, and what hangs below them,
    /// reach into their neighbours'.) What lies in the narrow gap between two is the nearer one's.
    fn rows_at(&self, t: &uistate::Tree, (x, y): (f32, f32)) -> Vec<(usize, u64, Rect)> {
        let mut l: Vec<(usize, u64, Rect)> = uistate::with_living(|living| {
            let there = self.rows.iter().enumerate().filter(|(_, n)| living.contains(n)).filter(|&(_, &n)| !uistate::hidden(n));
            there
                .filter_map(|(k, &n)| Some((k, n, uistate::covers(t, living, n)?)))
                .filter(|(_, _, r)| x >= r.0 - GAP && x < r.2 + GAP && y >= r.1 - GAP && y < r.3 + GAP)
                // (Not whole panels: `panel_at`.)
                .filter(|(_, _, r)| !(r.2 - r.0 >= pointer::PANEL_SIDE && r.3 - r.1 >= pointer::PANEL_SIDE))
                .collect()
        });
        let near = |o: &(usize, u64, Rect)| {
            let r = uistate::own_rect(o.1).unwrap_or(o.2);
            (!(x >= r.0 && x < r.2 && y >= r.1 && y < r.3), off(r, (x, y)))
        };
        l.sort_by(|a, b| { let (a, b) = (near(a), near(b)); a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)) });
        l
    }

    /// The row at a place where the list's rows are whole panels, each with a list of its own (the storage's Inventory and Storage Box, which only a button of that screen goes between).
    fn panel_at(&self, t: &uistate::Tree, (x, y): (f32, f32)) -> Option<usize> {
        let large = |r: &Rect| r.2 - r.0 >= pointer::PANEL_SIDE && r.3 - r.1 >= pointer::PANEL_SIDE;
        let there: Vec<(usize, Rect)> = uistate::with_living(|living| {
            let shown = self.rows.iter().enumerate().filter(|(_, n)| living.contains(n)).filter(|&(_, &n)| !uistate::hidden(n));
            shown.filter_map(|(k, &n)| Some((k, uistate::own_rect(n).filter(large).or_else(|| uistate::covers(t, living, n).filter(large))?))).collect()
        });
        // (Side by side: pages that lie over each other are shown one at a time.)
        if there.len() < 2 || !there.windows(2).all(|w| w[1].1.0 > w[0].1.0 + 100.0 || w[1].1.1 > w[0].1.1 + 100.0) {
            return None;
        }
        there.iter().filter(|(_, r)| x >= r.0 && x < r.2 && y >= r.1 && y < r.3).min_by(|a, b| off(a.1, (x, y)).total_cmp(&off(b.1, (x, y)))).map(|x| x.0)
    }

    /// The number the list knows a row by. (One that somebody fills has the rows of what is in sight, each for a stretch of its things.)
    fn number(&self, k: usize) -> Option<i32> {
        // SAFETY: as `of`: the stretches of who fills it (from +0x1d8 to +0x1e0, 0x38 bytes each: the nodes' list at +8, the first one's number at +0x30).
        unsafe {
            if self.filled == 0 || game!(KIND_OF_ROWS, fn(u64) -> u32)(self.filled) & 1 == 0 {
                return Some(k as i32);
            }
            let (from, to) = (rd::<u64>(self.filled + 0x1d8), rd::<u64>(self.filled + 0x1e0));
            let mut s = from;
            while s < to && to - from < 0x38 * MOST {
                let (a, b) = (rd::<u64>(s + 8), rd::<u64>(s + 0x10));
                if b >= a && (b - a) / 8 <= MOST
                    && let Some(i) = (0..(b - a) / 8).find(|i| rd::<u64>(a + 8 * i) == self.rows[k])
                {
                    return Some(rd::<i32>(s + 0x30) + i as i32);
                }
                s += 0x38;
            }
            None
        }
    }

    /// Whether the list goes to row `k`, number `n`, by itself: not to those that are hidden, nor, as most lists have it, to grey ones. (As its function works out where it may go, 0xe2abe0 to 0xe2ae5a.)
    fn may(&self, k: usize, n: i32) -> bool {
        // SAFETY: as `of`.
        unsafe {
            let c = context(self.at);
            let not_grey = says(rd(self.like + 0xb0), &c).is_some_and(|v| v & 0xff != 0);
            let kind = if self.filled != 0 { game!(KIND_OF_ROWS, fn(u64) -> u32)(self.filled) } else { 0 };
            if kind & 1 != 0 {
                let all = game!(ROWS, fn(u64, u32) -> u32)(self.filled, 0) as i32;
                let s = if kind & 2 != 0 { game!(ALL_ROWS_STATE, fn(u64) -> u64)(self.filled) } else { game!(ROW_STATE, fn(u64, u32) -> u64)(self.filled, n as u32) } as u32;
                return n < all && s & 3 == 1 && !(not_grey && s & 4 != 0);
            }
            let flags = uistate::flags_up_to(self.rows[k], self.node);
            flags & 2 == 0 && !(not_grey && flags & 0x10 != 0)
        }
    }

    /// The list goes to row number `n`, with the sound of a move.
    fn choose(&self, n: i32) {
        // SAFETY: as `of`: as its own look at the input does where something else than a direction says which row (0xe31590).
        unsafe {
            if own::list_goes().map_or(0, |f| f(0.0, self.at, n as u32, 0, 1, 0)) & 0xff != 0 {
                game!(SOUND, fn(u64, *const [u64; 7]))(self.like + 0x148, &context(self.at));
            }
        }
        let now: i32 = unsafe { rd(self.at + 0x2b0) };
        COUNTS[if now == n { 0 } else { 1 }].fetch_add(1, Relaxed);
    }

    /// The start menu's bar of tabs, which never gets the input itself while a page is open: a click on a tab goes there.
    fn bar(&self, p: &mut Pass, h: &mut Hand) -> bool {
        let click = h.click.filter(|c| c.scene == p.scene);
        let (Some(tree), Some(at)) = (uistate::tree(), click.map(|c| c.at).or(p.at)) else { return false };
        let Some(&(k, _, _)) = self.rows_at(&tree, at).first() else { return false };
        if !above(self.node).any(|n| parts_of(n, 5, false).iter().any(|x| x.0 == START_MENU)) {
            return false;
        }
        p.on = true;
        if click.is_some() {
            (h.click, h.clicked) = (None, Some(Instant::now()));
            if let Some(n) = self.number(k).filter(|n| *n != self.selected && self.may(k, *n)) {
                self.choose(n);
                say(|| format!("a click on tab {n} of the start menu (it was at {})", self.selected));
            }
        }
        false
    }

    /// What the pointer does in this list; whether a click went to one of its rows.
    fn under(&self, p: &mut Pass, h: &mut Hand) -> bool {
        // SAFETY: as `of`.
        pointer::note_list(self.at, unsafe { rd(self.at) }, self.rows.iter().find(|n| **n != 0).copied());
        let fresh = !h.lists.contains(&self.at);
        p.lists.push(self.at);
        let Some(tree) = uistate::tree() else { return false };
        if self.goes_on(p, h) {
            return false;
        }
        let click = h.click.filter(|c| c.through || c.scene == p.scene);
        let Some(at) = click.map(|c| c.at).or(p.at) else { return false };
        let there = self.rows_at(&tree, at);
        // (To the panel the pointer is over: the list in it gets the input next, in this frame, and the click with it.)
        if there.is_empty() && let Some((k, n)) = self.panel_at(&tree, at).and_then(|k| Some((k, self.number(k)?))) {
            p.on = true;
            if n != self.selected && (p.moved || click.is_some()) && self.may(k, n) {
                self.choose(n);
                say(|| format!("over to panel {n} of the list {:#x} (it was at {}), {at:.0?}", self.at, self.selected));
            }
            return false;
        }
        let Some(&(k, node, r)) = there.first() else { return click.is_some() && self.turns(p, h, &tree, at) };
        p.on = true;
        // (A resting pointer chooses nothing: who goes on with the keys isn't held up by it. But where a click opened this list, the row the pointer has come to lie on is meant.)
        if click.is_none() && !p.moved && !(fresh && h.clicked.is_some_and(|t| t.elapsed() < OPENED)) {
            return false;
        }
        let tabs = self.tabs();
        let Some(n) = self.number(k) else { return false };
        // (Of two at one place the one that can be chosen: Exit Game's page has a second button behind its own, and a click there was lost.)
        let may = |k: usize, n: i32| n == self.selected || self.may(k, n);
        let other = || there[1..].iter().filter(|o| pointer::one_place(o.2, r)).find_map(|o| self.number(o.0).filter(|n| may(o.0, *n)).map(|n| (o.1, n)));
        let (node, n) = if may(k, n) { (node, n) } else { other().unwrap_or((node, n)) };
        if n != self.selected && (click.is_some() || !tabs) {
            if !may(k, n) && !there.iter().any(|o| o.1 == node && self.may(o.0, n)) {
                // (A click on a grey row is done with.)
                if click.is_some() {
                    h.click = None;
                }
                return false;
            }
            self.choose(n);
            say(|| format!("{} row {n} of the list {:#x} (it was at {}), {at:.0?}", if click.is_some() { "a click on" } else { "on" }, self.at, self.selected));
        }
        if click.is_none() {
            return false;
        }
        // (A row that is a list itself, a strip of pictures: the click is for that one, which gets the input next.)
        let of = if tabs { Vec::new() } else { self.takes(node) };
        if of.iter().any(|(f, o)| matches!(*f, LIST | GRID) && within(&tree, *o, at)) {
            return false;
        }
        (h.click, h.clicked) = (None, Some(Instant::now()));
        if tabs {
            return false;
        }
        // (What lies around the list has had its look at this frame's input: it gets the button in the next.)
        if of.is_empty() {
            let confirms = self.confirms();
            say(|| format!("a click on row {node:#x}, which takes nothing itself{}", if confirms { ": Confirm with the next frame" } else { ", nor does what it lies in" }));
            if confirms {
                h.line.push_back(Button::Confirm);
            }
            return false;
        }
        self.press(p, h, &tree, node, &of, at)
    }

    /// A click beside a list that has pages, on what shows them (the character creator's faces: a mark for the page there is, a button's sign to each side): a page back or on.
    fn turns(&self, p: &mut Pass, h: &mut Hand, tree: &uistate::Tree, (x, y): (f32, f32)) -> bool {
        // SAFETY: as `of`: which buttons turn its pages, if they don't go from row to row already.
        let (rows, pages) = unsafe { (rd::<u32>(self.like + 0xfc), rd::<u32>(self.like + 0x100)) };
        let button = match pages {
            1 if !matches!(rows, 2 | 3) => Button::Page,
            2 if rows != 4 => Button::Page2,
            _ => return false,
        };
        let beside = uistate::with_living(|living| {
            let of = tree.children.get(&uistate::parent(self.node))?;
            of.iter().filter(|n| **n != self.node && living.contains(n) && !uistate::hidden(**n)).filter_map(|n| uistate::covers(tree, living, *n)).find(|r| x >= r.0 && x < r.2 && y >= r.1 && y < r.3)
        });
        let Some(r) = beside else { return false };
        let button = button(x >= (r.0 + r.2) / 2.0);
        say(|| format!("a click on the pages of the list {:#x}: {button:?}", self.at));
        p.put(button, true);
        (h.down, h.click, h.clicked, p.given) = (Some((button, p.scene)), None, Some(Instant::now()), true);
        true
    }

    /// What takes the input of the selected row, whose node is `node`: the row itself, or a part of it the list hands it to (its handle at +0x2b8: the character creator's sliders).
    fn takes(&self, node: u64) -> Vec<(u64, u64)> {
        let l = parts(node);
        if !l.is_empty() {
            return l;
        }
        // SAFETY: as `of`: as its own look at the input finds it.
        let part = unsafe { behind(self.at, self.at + 0x2b8) };
        if part != 0 && above(part).any(|n| n == node) { parts(part) } else { l }
    }

    /// Whether Confirm does something with a row that takes nothing itself: by a button of what the list lies in (the inventory's: it opens the menu of the item its list is at), or as nobody knows better in a
    /// list that goes up and down. One that goes from side to side and has no such button is a row of tabs as well (the inventory's kinds of items), and Confirm would be the next list's.
    fn confirms(&self) -> bool {
        // SAFETY: as `of`.
        unsafe { rd::<u32>(self.like + 0xfc) != 0 || above(self.node).chain([self.node]).any(|n| parts_of(n, 5, false).iter().any(|x| x.0 == BUTTON)) }
    }

    /// A click on the selected row, whose node is `node` and whose input goes to `of`: on what it has a value by, or the button that confirms.
    fn press(&self, p: &mut Pass, h: &mut Hand, tree: &uistate::Tree, node: u64, of: &[(u64, u64)], at: (f32, f32)) -> bool {
        let kind = |at: u64| of.iter().find(|x| x.0 == at).map(|x| x.1);
        let drawn = |node: u64| uistate::with_living(|living| pointer::value_parts(tree, living, node));
        let side = kind(CHOICE).and_then(|_| arrow_of(tree, node, at));
        let bar = kind(SLIDER).and_then(|part| line_of(part).or_else(|| Some(pointer::slider(&drawn(node), Some(at))?.0))).filter(|b| at.0 >= b.0 - 48.0 && at.0 < b.0 + b.2 + 48.0 && (at.1 - b.1 - b.3 / 2.0).abs() <= 40.0);
        let mut button = Button::Confirm;
        if let Some(side) = side {
            button = side;
            h.hold = Some(Hold { list: self.at, item: node, what: Held::Arrow(button, Instant::now() + HOLDS.0, None) });
        } else if let Some((button, sign)) = bar.and_then(|bar| Some((if at.0 < bar.0 + bar.2 / 2.0 { Button::Left } else { Button::Right }, sign_at(tree, node, bar, at)?))) {
            // (The minus and the plus at its ends: one step each.)
            say(|| format!("a click on the sign at the end of row {node:#x}'s slider: {button:?}"));
            h.hold = Some(Hold { list: self.at, item: node, what: Held::Arrow(button, Instant::now() + HOLDS.0, Some(sign)) });
            p.put(button, true);
            (h.down, p.given) = (Some((button, p.scene)), true);
            return true;
        } else if let Some((part, bar)) = kind(SLIDER).zip(bar) {
            h.hold = Some(Hold { list: self.at, item: node, what: Held::Slider { part, bar, last: None, heard: None } });
            self.goes_on(p, h);
            say(|| format!("a click on the slider of row {node:#x}, its line {bar:.0?}"));
            return false;
        }
        say(|| format!("a click on row {node:#x}: {button:?}"));
        p.put(button, true);
        h.down = Some((button, p.scene));
        p.given = true;
        true
    }

    /// The value the held button changes goes on, if it is this list's; whether it is.
    fn goes_on(&self, p: &mut Pass, h: &mut Hand) -> bool {
        let held = pointer::HELD.load(Relaxed);
        let Some(hold) = h.hold.as_mut().filter(|x| x.list == self.at) else { return false };
        // (Only as long as its row is the selected one.)
        if !self.rows.iter().position(|n| *n == hold.item).and_then(|k| self.number(k)).is_some_and(|n| n == unsafe { rd::<i32>(self.at + 0x2b0) }) {
            h.hold = None;
            return false;
        }
        let now = Instant::now();
        match &mut hold.what {
            Held::Arrow(b, next, sign) => {
                let arrow = |at| uistate::tree().is_some_and(|t| arrow_of(&t, hold.item, at) == Some(*b));
                let on = held && p.at.is_some_and(|at| sign.map_or_else(|| arrow(at), |r| at.0 >= r.0 - 8.0 && at.0 < r.2 + 8.0 && at.1 >= r.1 - 8.0 && at.1 < r.3 + 8.0));
                if on && now >= *next && h.down.is_none() && h.line.is_empty() {
                    *next = now + HOLDS.1;
                    p.put(*b, true);
                    h.down = Some((*b, p.scene));
                }
            }
            Held::Slider { part, bar, last, heard } => {
                if let Some((x, _)) = p.at {
                    // SAFETY: what works on that row's input, which is there as long as the row.
                    unsafe { slide(*part, ((x - bar.0) / bar.2.max(1.0)).clamp(0.0, 1.0), last, heard) };
                }
            }
        }
        if !held {
            h.hold = None;
        }
        true
    }
}

/// Whether a place is in the part of the menu that a list or a grid lies in (`part`: what looks at its input).
fn within(t: &uistate::Tree, part: u64, (x, y): (f32, f32)) -> bool {
    // SAFETY: a part of the menu the game hands its input to in this frame, on its thread.
    let node = unsafe { game!(NODE_OF, fn(u64) -> u64)(part + 0xe0) };
    node != 0 && uistate::with_living(|living| uistate::covers(t, living, uistate::parent(node))).is_some_and(|r| x >= r.0 && x < r.2 && y >= r.1 && y < r.3)
}

/// The arrow of a choice's row at a place: Left or Right.
fn arrow_of(t: &uistate::Tree, row: u64, at: (f32, f32)) -> Option<Button> {
    let parts = uistate::with_living(|living| pointer::value_parts(t, living, row));
    let side = |left: bool| if left { Button::Left } else { Button::Right };
    pointer::arrow_at(&parts, at).map(|s| side(s == "left")).or_else(|| {
        let row = uistate::own_rect(row)?;
        Some(side(pointer::beside(&parts, row, at).or_else(|| pointer::written(&parts, row, at))?))
    })
}

/// Where a slider's line is, as x, y, width and height, by the slider's own node where that is the line (the character creator's: its rows have a line of their own right above it).
fn line_of(part: u64) -> Option<Rect> {
    // SAFETY: as `within`.
    let node = unsafe { game!(NODE_OF, fn(u64) -> u64)(part + 0xe0) };
    let r = (node != 0).then(|| uistate::own_rect(node))??;
    let r = (r.0, r.1, r.2 - r.0, r.3 - r.1);
    (r.2 >= 100.0 && r.3 <= 32.0).then_some(r)
}

/// The small sign beside a slider's line at a place (its minus, its plus), if there is one.
fn sign_at(t: &uistate::Tree, row: u64, bar: Rect, (x, y): (f32, f32)) -> Option<Rect> {
    uistate::with_living(|living| {
        let mut stack = vec![(row, 0u32)];
        while let Some((n, deep)) = stack.pop() {
            if let Some(r) = uistate::own_rect(n).filter(|r| r.2 - r.0 <= 48.0 && r.3 - r.1 <= 48.0 && r.2 - r.0 > 8.0 && r.3 - r.1 > 8.0)
                && x >= r.0 - 4.0 && x < r.2 + 4.0 && y >= r.1 - 6.0 && y < r.3 + 6.0
                && (r.2 <= bar.0 + 4.0 || r.0 >= bar.0 + bar.2 - 4.0)
            {
                return Some(r);
            }
            if deep < 8 {
                stack.extend(t.children.get(&n).into_iter().flatten().filter(|&&k| living.contains(&k) && !uistate::hidden(k)).map(|k| (*k, deep + 1)));
            }
        }
        None
    })
}

/// Whether a row has a value: a slider or a choice works on its input, or on that of a part of it. (Asked by the pointer's thread, which looks no handle up.)
pub fn has_value(t: &uistate::Tree, row: u64) -> bool {
    uistate::with_living(|living| {
        let mut stack = vec![(row, 0u32)];
        while let Some((n, deep)) = stack.pop() {
            if !living.contains(&n) || uistate::hidden(n) {
                continue;
            }
            if parts_of(n, 5, false).iter().any(|p| matches!(p.0, SLIDER | CHOICE)) {
                return true;
            }
            if deep < 6 {
                stack.extend(t.children.get(&n).into_iter().flatten().map(|k| (*k, deep + 1)));
            }
        }
        false
    })
}

/// The nodes a node lies in, from the nearest on.
fn above(n: u64) -> impl Iterator<Item = u64> {
    std::iter::successors(Some(uistate::parent(n)).filter(|p| *p != 0), |n| Some(uistate::parent(*n)).filter(|p| *p != 0)).take(64)
}

/// How far a place is from a rectangle's middle, squared.
fn off(r: Rect, (x, y): (f32, f32)) -> f32 {
    ((r.0 + r.2) / 2.0 - x).powi(2) + ((r.1 + r.3) / 2.0 - y).powi(2)
}

/// What works on the input of a node, and of those it is handed on to: which of the game's functions, its object.
fn parts(node: u64) -> Vec<(u64, u64)> {
    parts_of(node, 0, true)
}
/// `asks`: handles are looked up where they are old, which only the game's own thread may.
fn parts_of(node: u64, deep: u32, asks: bool) -> Vec<(u64, u64)> {
    let mut l = Vec::new();
    // SAFETY: a row's node and what hangs on it, as the game goes through it (0xe0a920): entries of eight words, the object, the function, how far on in the object.
    unsafe {
        let list: u64 = rd(node + 0x140);
        if list == 0 || deep > 5 {
            return l;
        }
        let (mut e, to) = (rd::<u64>(list), rd::<u64>(list + 8));
        while e < to && l.len() < 32 {
            let (o, f, on) = (rd::<u64>(e), rd::<u64>(e + 8), rd::<u64>(e + 16));
            let o = o.wrapping_add(on);
            let f = if f & 1 != 0 { rd::<u64>(rd::<u64>(o).wrapping_add(f).wrapping_sub(1)) } else { f }.wrapping_sub(base());
            l.push((f, o));
            if f == HANDS_ON && deep < 5 {
                // (Handles of four words, the node it was at last.)
                let (mut n, to) = (rd::<u64>(o + 0x118), rd::<u64>(o + 0x120));
                while n < to && l.len() < 32 {
                    let node = if asks { behind(o, n) } else { rd(n + 0x10) };
                    if node != 0 {
                        l.extend(parts_of(node, deep + 1, asks));
                    }
                    n += 0x20;
                }
            }
            e += 0x40;
        }
    }
    l
}

/// A slider is set to `part` of its way, in its own steps, with its sound. `last`: what it was set to last, `heard`: when that was heard.
///
/// # Safety
/// `s` is what works on the slider's input, on the thread that does.
unsafe fn slide(s: u64, part: f32, last: &mut Option<u32>, heard: &mut Option<Instant>) {
    // SAFETY: the caller's; as its own look at the input does it (0xe5ba20): it asks for the value with its least and most, and sends what it is to be.
    unsafe {
        let like: u64 = rd(s + 0x110);
        let c = context(s);
        let node = game!(NODE_OF, fn(u64) -> u64)(s + 0xe0);
        let Some(which) = says(rd(like + 0xa0), &c) else { return };
        // (What is asked goes by an answer's place, the asker, what of it, no language, where; and what comes back is the value, the least and the most, whether there is any.)
        let ask = |message: u64| {
            let mut answer = [0u32; 8];
            answer[6] = 0x100;
            #[repr(C)]
            struct Ask(*mut [u32; 8], u64, u32, u32, u64);
            let (a, none) = (Ask(&mut answer, node + 0xe0, which, u32::MAX, c[0]), 0u64);
            game!(SEND, fn(u64, u64, *const Ask, *const u64) -> u32)(node, base() + message, &a, &none);
            answer
        };
        #[repr(C)]
        struct Set(u64, u32, u32, u32);
        let send = |message: u64, v: u32| {
            let none = 0u64;
            game!(SEND, fn(u64, u64, *const Set, *const u64) -> u32)(node, base() + message, &Set(0, which, u32::MAX, v), &none);
        };
        let there = |a: &[u32; 8]| a[6] & 0xff == 1;
        let whole = ask(ASK_WHOLE);
        let is_whole = there(&whole) && whole[6] >> 8 & 0xff == 0;
        let (was, to) = if is_whole {
            let (low, high) = (whole[3] as i32, whole[4] as i32);
            let to = low + stepped((high - low) as f32, rd::<f32>(like + 0xc0), part) as i32;
            (whole[2], to.clamp(low.min(high), high.max(low)) as u32)
        } else {
            let n = ask(ASK_NUMBER);
            if !there(&n) {
                COUNTS[5].fetch_add(1, Relaxed);
                return;
            }
            let (low, high) = (f32::from_bits(n[3]), f32::from_bits(n[4]));
            let step = says_number(rd(like + 0xc8), &c).unwrap_or(0.0);
            (n[2], (low + stepped(high - low, step, part)).clamp(low.min(high), high.max(low)).to_bits())
        };
        // (One that is only counted once it is let go keeps its own number meanwhile.)
        let waits = !is_whole && rd::<u8>(like + 0xd8) != 0;
        let was = if waits && rd::<u8>(s + 0x14c) != 0 { rd(s + 0x150) } else { was };
        if to == was || *last == Some(to) {
            return;
        }
        if is_whole {
            send(SET_WHOLE, to);
        } else if waits {
            if rd::<u8>(s + 0x14c) == 0 {
                wr(s + 0x154, was);
            }
            wr(s + 0x14c, 1u8);
            wr(s + 0x150, to);
        } else {
            send(SET_NUMBER, to);
        }
        *last = Some(to);
        COUNTS[3].fetch_add(1, Relaxed);
        if heard.is_none_or(|t| t.elapsed() > Duration::from_millis(60)) {
            *heard = Some(Instant::now());
            game!(SOUND, fn(u64, *const [u64; 7]))(like + 0xb0, &c);
        }
    }
}
/// `part` of `all`, in whole steps from its beginning.
fn stepped(all: f32, step: f32, part: f32) -> f32 {
    if part >= 1.0 {
        return all;
    }
    let way = all * part;
    if step.is_finite() && step > 0.0 { ((way / step).round() * step).min(all.max(0.0)) } else { way }
}

/// A grid (the equipment screen's): columns of cells, the one it is at.
struct Grid {
    at: u64,
    like: u64,
    columns: u32,
    now: (u32, u32),
}
impl Grid {
    fn of(at: u64) -> Option<Grid> {
        // SAFETY: the grid the game works on right now, on this thread.
        unsafe {
            let like: u64 = rd(at + 0x110);
            if like == 0 {
                return None;
            }
            let (from, to) = (rd::<u64>(like + 0xa0), rd::<u64>(like + 0xa8));
            (to > from && (to - from) % 40 == 0 && to - from <= 40 * 64).then(|| Grid { at, like, columns: ((to - from) / 40) as u32, now: (rd(at + 0x118), rd(at + 0x11c)) })
        }
    }
    /// Its cells: column, row, node.
    fn cells(&self) -> Vec<(u32, u32, u64)> {
        // SAFETY: as `of`.
        let (many, cell) = unsafe { (game!(CELLS_OF, fn(u64, u32) -> u64), game!(CELL, fn(u64, u32, u32) -> u64)) };
        (0..self.columns).flat_map(|c| (0..Some(many(self.at, c) as u32).filter(|n| *n <= 512).unwrap_or(0)).map(move |r| (c, r))).map(|(c, r)| (c, r, cell(self.at, c, r))).filter(|x| x.2 != 0).collect()
    }

    fn under(&self, p: &mut Pass, h: &mut Hand) -> bool {
        let fresh = !h.lists.contains(&self.at);
        p.lists.push(self.at);
        let Some(tree) = uistate::tree() else { return false };
        let click = h.click.filter(|c| c.through || c.scene == p.scene);
        let Some(at) = click.map(|c| c.at).or(p.at) else { return false };
        let cells = self.cells();
        let on = uistate::with_living(|living| {
            cells
                .iter()
                // (Neither hidden nor grey: the grid's own moves go past those, and its function doesn't look.)
                .filter(|c| living.contains(&c.2) && uistate::flags_up_to(c.2, 0) & (uistate::NOT_SHOWN | 0x10) == 0)
                .filter_map(|&c| Some((c, uistate::covers(&tree, living, c.2)?)))
                .filter(|(_, r)| at.0 >= r.0 && at.0 < r.2 && at.1 >= r.1 && at.1 < r.3)
                .min_by(|a, b| off(a.1, at).total_cmp(&off(b.1, at)))
                .map(|x| x.0)
        });
        let Some((c, r, node)) = on else { return false };
        p.on = true;
        if click.is_none() && !p.moved && !(fresh && h.clicked.is_some_and(|t| t.elapsed() < OPENED)) {
            return false;
        }
        if self.now != (c, r) {
            // SAFETY: as `of`: as its own moves do it (0xf655f0).
            unsafe {
                game!(SELECT_CELL, fn(u64, u32, u32))(self.at, c, r);
                game!(SOUND, fn(u64, *const [u64; 7]))(self.like + 0xf8, &context(self.at));
            }
            COUNTS[2].fetch_add(1, Relaxed);
        }
        if click.is_none() {
            return false;
        }
        (h.click, h.clicked) = (None, Some(Instant::now()));
        say(|| format!("a click on cell {node:#x} of the grid {:#x}, column {c}, row {r}", self.at));
        p.put(Button::Confirm, true);
        h.down = Some((Button::Confirm, p.scene));
        p.given = true;
        true
    }
}

/// Rows chosen, rows the list went past, cells chosen, sliders set.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// The first hundred things the pointer did, in the log.
fn say(f: impl FnOnce() -> String) {
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.fetch_add(1, Relaxed) < 100 || crate::log::enabled(crate::log::Level::Debug) {
        crate::info!("pointer: {}", f());
    }
}
pub fn status() -> String {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    if c(0) + c(1) + c(2) + c(3) == 0 {
        return String::new();
    }
    let more = |n: u64, what: &str| if n > 0 { format!(", {n} {what}") } else { String::new() };
    format!("    the pointer in the menus: {} rows chosen{}, {} cells, {} tabs, sliders set {} times{}\n", c(0), more(c(1), "TIMES THE LIST WENT ELSEWHERE"), c(2), c(4), c(3), more(c(5), "TIMES A SLIDER SAID NOTHING"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slider_keeps_to_its_steps() {
        assert_eq!(stepped(100.0, 5.0, 0.52), 50.0);
        assert_eq!(stepped(100.0, 5.0, 0.53), 55.0);
        assert_eq!((stepped(100.0, 5.0, 0.0), stepped(100.0, 5.0, 1.0)), (0.0, 100.0));
        // (Steps that don't go up into the whole: its end can be reached.)
        assert_eq!((stepped(10.0, 3.0, 0.98), stepped(10.0, 3.0, 1.0)), (9.0, 10.0));
        // Without steps it goes anywhere.
        assert_eq!(stepped(2.0, 0.0, 0.25), 0.5);
    }

    #[test]
    fn a_button_is_put_in_for_a_frame() {
        let mut input = [0f32; 0x4cc / 4];
        input[0x190 / 4 + 2] = 0.25;
        let mut p = Pass { input: input.as_mut_ptr() as u64, at: None, moved: false, scene: 0, put: Vec::new(), lists: Vec::new(), given: false, on: false };
        p.put(Button::Left, true);
        p.put(Button::Confirm, true);
        assert_eq!([0x178, 0x17c, 0x180, 0x248, 0x24c, 0x190, 0x194, 0x198].map(|a| input[a / 4]), [1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0]);
        *PASS.lock() = Some(p);
        end();
        assert!(input.iter().enumerate().all(|(k, v)| *v == if k == 0x190 / 4 + 2 { 0.25 } else { 0.0 }));
    }
}
