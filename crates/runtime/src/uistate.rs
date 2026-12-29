//! The title's UI manager, read from guest memory (PPSA01341 01.007.000; nothing is called or
//! written). From the disassembly of `UIManager::PrintSceneState` (eboot+0xde5040..0xde5990)
//! and the console commands that queue work on the manager (eboot+0xdeba60):
//! - the manager at [eboot+0x329B050];
//! - its active menu stack (top first when read from the end): a vector at +0x1260 / +0x1268
//!   of 0x18-byte entries, guarded by a spin lock at +0x1220 (a reader count at +0x1228);
//! - its active HUD scenes: a vector at +0x1288 / +0x1290;
//! - scenes in transition: menu stack +0x910 / +0x918, HUD +0x11F0 / +0x11F8.
//!
//! The menu stack tells the port whether a menu is open (the menu pointer, `pcsettings`).
//! The offsets are checked against the code bytes they were read from first; another
//! executable reports nothing.

const MANAGER: u64 = 0x329B050;
/// eboot+0xde55bd: `mov r14,[rbx+1260h]; mov r15,[rbx+1268h]` (the active menu stack).
const STACK_CODE_AT: u64 = 0xde55bd;
const STACK_CODE: [u8; 14] = [0x4c, 0x8b, 0xb3, 0x60, 0x12, 0x00, 0x00, 0x4c, 0x8b, 0xbb, 0x68, 0x12, 0x00, 0x00];
/// eboot+0xde5696: `mov rax,[rbx+1290h]; cmp rax,[rbx+1288h]` (the HUD scenes).
const HUD_CODE_AT: u64 = 0xde5696;
const HUD_CODE: [u8; 14] = [0x48, 0x8b, 0x83, 0x90, 0x12, 0x00, 0x00, 0x48, 0x3b, 0x83, 0x88, 0x12, 0x00, 0x00];
const ENTRY: u64 = 0x18;

fn base() -> Option<u64> {
    crate::loader::main_module().map(|m| m.base)
}

fn rd64(a: u64) -> Option<u64> {
    if a < 0x1000 || !crate::mem::readable(a, 8) {
        return None;
    }
    Some(unsafe { std::ptr::read_volatile(a as *const u64) })
}

/// The layout holds for this executable (its code bytes as read).
fn checked() -> Option<u64> {
    static OK: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        let b = base()?;
        let same = |at: u64, code: &[u8]| crate::mem::readable(b + at, code.len() as u64) && unsafe { std::slice::from_raw_parts((b + at) as *const u8, code.len()) } == code;
        if same(STACK_CODE_AT, &STACK_CODE) && same(HUD_CODE_AT, &HUD_CODE) {
            Some(b)
        } else {
            crate::warn!("uistate: the UI manager's layout does not match this executable");
            None
        }
    })
}

/// The UI manager (None before the title made it).
fn manager() -> Option<u64> {
    let b = checked()?;
    rd64(b + MANAGER).filter(|&m| m >= 0x1000)
}

fn vec_len(m: u64, at: u64) -> Option<u64> {
    let (begin, end) = (rd64(m + at)?, rd64(m + at + 8)?);
    (end >= begin && (end - begin) % ENTRY == 0 && end - begin < 0x10000).then(|| (end - begin) / ENTRY)
}

/// Scenes on the active menu stack (None: no UI manager yet, or another executable).
pub fn menu_depth() -> Option<u64> {
    vec_len(manager()?, 0x1260)
}

/// Whether a menu is open, or on its way in or out.
pub fn menus() -> bool {
    menu_depth().is_some_and(|n| n > 0) || manager().and_then(|m| Some(rd64(m + 0x918)? != rd64(m + 0x910)?)).unwrap_or(false)
}

/// Active HUD scenes.
pub fn hud_count() -> Option<u64> {
    let m = manager()?;
    let (begin, end) = (rd64(m + 0x1288)?, rd64(m + 0x1290)?);
    (end >= begin && end - begin < 0x10000).then(|| end - begin)
}

/// Diagnosis (`uistack`): the manager, the stack's entries (raw words) and the HUD vector.
pub fn report() -> String {
    let Some(m) = manager() else { return "uistack: no UI manager (not made yet, or another executable)".into() };
    let mut s = format!("uistack: manager {m:#x}, menu stack {:?} scene(s), {:?} on top, HUD bytes {:?}", menu_depth(), menu_name(), hud_count());
    if let (Some(begin), Some(n)) = (rd64(m + 0x1260), menu_depth()) {
        for i in 0..n.min(8) {
            let e = begin + i * ENTRY;
            let w: Vec<String> = (0..3).map(|k| rd64(e + k * 8).map(|v| format!("{v:#x}")).unwrap_or("?".into())).collect();
            s += &format!("; [{i}] {}", w.join(" "));
        }
    }
    s
}

/// The UIElement component's vtable (eboot+0x25d83a8; its loader, eboot+0xe09210, reads X +0xa4,
/// Y +0xa8, Width +0xb0, Height +0xb4).
const ELEMENT_VTABLE: u64 = 0x25d83a8;

/// Diagnosis (`uielems <tag>`): every UIElement component in guest memory (found by its vtable)
/// with its first 0x100 bytes, one line each, in `<run dir>/uielems-<tag>.txt`.
pub fn dump_elements(dir: &std::path::Path, tag: &str) -> Result<String, String> {
    dump_by_vtable(dir, &format!("uielems-{tag}"), ELEMENT_VTABLE, 0x40)
}

/// The runtime UI node's vtable (eboot+0x25d8430: its definition, a UIElement, at +0x110).
const NODE_VTABLE: u64 = 0x25d8430;

/// Diagnosis (`uinodes <tag>`): every runtime UI node with its first 0x300 bytes.
pub fn dump_nodes(dir: &std::path::Path, tag: &str) -> Result<String, String> {
    dump_by_vtable(dir, &format!("uinodes-{tag}"), NODE_VTABLE, 0xD0)
}

fn dump_by_vtable(dir: &std::path::Path, name: &str, vtable: u64, words_n: u64) -> Result<String, String> {
    let b = checked().ok_or("no UI manager layout for this executable")?;
    let vt = b + vtable;
    let t0 = std::time::Instant::now();
    let mut out = String::new();
    let mut n = 0;
    sweep(vt, words_n * 4, |a, _| {
        let words: Vec<u32> = (0..words_n).map(|i| unsafe { std::ptr::read_volatile((a + i * 4) as *const u32) }).collect();
        out += &format!("{a:#x}");
        for w in &words {
            out += &format!(" {w:08x}");
        }
        out += "\n";
        n += 1;
    });
    let path = dir.join(format!("{name}.txt"));
    std::fs::write(&path, out).map_err(|e| e.to_string())?;
    Ok(format!("{name}: {n} objects in {} ms -> {}", t0.elapsed().as_millis(), path.display()))
}

// ---------------------------------------------------------------------------
// The runtime UI node tree (the menu pointer, `pcsettings::pointer`). From the disassembly of
// the node's size and position update (eboot+0xe0b8f0) and dumps of every node in a boot
// (2026-11-06): a node's definition (a UIElement: X +0xa4, Y +0xa8, W +0xb0, H +0xb4) at +0x110,
// its parent at +0x2c8, flags at +0x2dc (0x41 set on the focused item), its position relative
// to the parent at +0x2fc/+0x300 and its size at +0x304/+0x308, in units of a 1920x1080 canvas
// (FLT_MAX: not placed; a scene's root is drawn at the origin then). Flag 0x1 marks the selected
// item of each list (68 at once in a SETTINGS page), 0x40 the input focus's path (the containers
// from the screen down to the list the player moves in: entering a page moves it from the tab
// list to the page's list, leaving moves it back). The node pools
// do not change while the game runs (36458 nodes in every state of a boot), so one scan finds
// them all.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub struct Tree {
    pub nodes: Vec<u64>,
    pub children: HashMap<u64, Vec<u64>>,
    /// The guest ranges the nodes and their ancestors lie in (their objects merged, within the
    /// mapping each was found in; sorted): checked mapped before nodes are read (`guarded`).
    pub spans: Vec<(u64, u64)>,
}

impl Tree {
    /// Whether a node object at `a` lies in the checked ranges: only such nodes are read (a
    /// parent pointer read out of a node may lead anywhere, unmapped memory too).
    pub fn holds(&self, a: u64) -> bool {
        let i = self.spans.partition_point(|&(s, _)| s <= a);
        i > 0 && a.saturating_add(NODE_BYTES) <= self.spans[i - 1].1
    }
}

/// A node object's bytes the port reads (its fields up to the size at +0x308).
const NODE_BYTES: u64 = 0x310;

static TREE: Mutex<Option<Arc<Tree>>> = Mutex::new(None);

/// Every node there is, noted as the game makes it and until it destroys it (`titlefix`: the two functions' beginnings, rdi the node); how often that changed. (Until 2026-12-28 they were looked for in all of the
/// game's memory whenever another screen of a menu opened, by a thread beside the game: 0.3 to 0.6 s of reading gigabytes here, up to 1.8 s on a processor with eight threads, and the menu stuttered that long.)
static LIVE: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
static CHANGES: AtomicU64 = AtomicU64::new(0);

pub extern "sysv64" fn made_hook(regs: *const u64, _arg: u32) {
    // SAFETY: the registers as they were (`patch::Patcher::hook`): rdi is the eighth.
    let n = unsafe { *regs.add(7) };
    LIVE.lock().get_or_insert_default().insert(n);
    CHANGES.fetch_add(1, Ordering::Relaxed);
}
pub extern "sysv64" fn gone_hook(regs: *const u64, _arg: u32) {
    // SAFETY: as above.
    let n = unsafe { *regs.add(7) };
    if LIVE.lock().get_or_insert_default().remove(&n) {
        CHANGES.fetch_add(1, Ordering::Relaxed);
    }
}

/// Runs `f` with the nodes there are now. None of them is destroyed meanwhile (the game's functions for that wait), so on the game's own thread each may be read, whatever `Tree` it was found in.
pub fn with_living<R>(f: impl FnOnce(&std::collections::HashSet<u64>) -> R) -> R {
    f(LIVE.lock().get_or_insert_default())
}

/// The node tree as it was put together last (None: the title has none yet). `renew` keeps it current.
pub fn tree() -> Option<Arc<Tree>> {
    TREE.lock().clone()
}

/// For comparisons (`uiscan 0`): the menus' nodes aren't looked at any more.
pub static SCANS: AtomicBool = AtomicBool::new(true);

/// Puts the tree together again where nodes came or went, on another screen (`top`), and now and then (a node may get another parent). Asked before each look at it, by the one thread that looks.
pub fn renew(top: u64) {
    static LAST: Mutex<Option<(std::time::Instant, u64, u64)>> = Mutex::new(None);
    if !SCANS.load(Ordering::Relaxed) || checked().is_none() {
        return;
    }
    let changes = CHANGES.load(Ordering::Relaxed);
    let mut last = LAST.lock();
    if let Some((at, c, t)) = *last
        && TREE.lock().is_some()
    {
        let least = if (c, t) != (changes, top) { 60 } else { 500 };
        if at.elapsed() < std::time::Duration::from_millis(least) {
            return;
        }
    }
    let t0 = std::time::Instant::now();
    let mut nodes: Vec<u64> = LIVE.lock().iter().flatten().copied().collect();
    nodes.sort_unstable();
    let t = put_together(nodes);
    static TOLD: AtomicU64 = AtomicU64::new(0);
    if TOLD.fetch_add(1, Ordering::Relaxed) < 12 {
        crate::info!("uistate: {} UI nodes ({} with children) put together in {:.1} ms", t.nodes.len(), t.children.len(), t0.elapsed().as_secs_f64() * 1e3);
    }
    *TREE.lock() = (!t.nodes.is_empty()).then(|| Arc::new(t));
    *last = Some((std::time::Instant::now(), changes, top));
}

/// The top of the active menu stack (its entry's first word: the scene), None without a menu.
pub fn menu_top() -> Option<u64> {
    let m = manager()?;
    let (begin, end) = (rd64(m + 0x1260)?, rd64(m + 0x1268)?);
    if end <= begin || (end - begin) % ENTRY != 0 || end - begin >= 0x10000 {
        return None;
    }
    rd64(end - ENTRY)
}

/// What the scene on top is called, as far as it has it in it: sixteen letters behind a number (`cc_MenuAppearance`, less its last two).
pub fn menu_name() -> Option<String> {
    let top = menu_top()?;
    let words = [rd64(top)?, rd64(top + 8)?, rd64(top + 16)?];
    let name: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).skip(4).take(16).take_while(|c| *c != 0).collect();
    (!name.is_empty() && name.iter().all(|c| c.is_ascii_graphic())).then(|| String::from_utf8_lossy(&name).into_owned())
}

/// Calls `f(a, mapping)` for each 8-byte aligned guest address `a` of the readable mappings whose
/// first word is `word` and whose `len` bytes lie in its mapping (`mapping`: that mapping's
/// [start, end) when the sweep began). Memory is read in pieces of 1 MiB, each checked in the
/// mapping table and read under the guest-reader lock with no mapping change in between: the
/// title unmaps memory while the sweep runs (two of the user's sessions ended on a read of a page
/// unmapped 0.2-0.6 s before, 2026-11-13). A piece no longer mapped is passed over. `f` runs
/// under the lock: it must not take the mapping table's (`mem::readable`, `mem::MEM`).
fn sweep(word: u64, len: u64, mut f: impl FnMut(u64, (u64, u64))) {
    use std::sync::atomic::Ordering::SeqCst;
    const PIECE: u64 = 1 << 20;
    let maps: Vec<(u64, u64)> = crate::mem::MEM.lock().vmas.values().filter(|m| m.searched()).map(|m| (m.start, m.end())).collect();
    for (lo, hi) in maps {
        let mut c = (lo + 7) & !7;
        let mut tries = 0;
        while c + len <= hi {
            let end = (c + PIECE).min(hi);
            // The piece and the bytes its last candidates reach.
            let reach = (end + len).min(hi);
            let g0 = crate::mem::MAP_GEN.load(SeqCst);
            if !crate::mem::host_readable(c, reach - c) {
                c = end;
                tries = 0;
                continue;
            }
            let readers = crate::mem::GUEST_READERS.read();
            if !crate::mem::table_view_held(g0) {
                drop(readers);
                tries += 1;
                if tries > 64 {
                    c = end;
                    tries = 0;
                }
                continue;
            }
            let mut a = c;
            while a < end && a + len <= hi {
                if unsafe { std::ptr::read_volatile(a as *const u64) } == word {
                    f(a, (lo, hi));
                }
                a += 8;
            }
            drop(readers);
            c = end;
            tries = 0;
        }
    }
}

fn put_together(nodes: Vec<u64>) -> Tree {
    // The pools: node objects merged (a page's gap at most).
    let mut spans: Vec<(u64, u64)> = Vec::new();
    for &a in &nodes {
        match spans.last_mut() {
            Some(s) if a <= s.1 + 0x1000 => s.1 = s.1.max(a + NODE_BYTES),
            _ => spans.push((a, a + NODE_BYTES)),
        }
    }
    let mut t = Tree { nodes, children: HashMap::new(), spans };
    let children = guarded(&t, || {
        let mut children: HashMap<u64, Vec<u64>> = HashMap::new();
        // Ancestors outside the pools (another class's containers, scene roots): readable ones
        // get spans of their own, each copied once by the operating system to see that it is there
        // (the table's lock is not taken under the guest-reader lock).
        let mut extra: Vec<(u64, u64)> = Vec::new();
        let mut seen: std::collections::HashSet<u64> = std::collections::HashSet::new();
        for &n in &t.nodes {
            let p = parent(n);
            if p != 0 {
                children.entry(p).or_default().push(n);
            }
            let mut a = p;
            for _ in 0..64 {
                if a == 0 || !seen.insert(a) {
                    break;
                }
                if !t.holds(a) {
                    if a & 7 != 0 || !crate::mem::copied(a, &mut [0; NODE_BYTES as usize]) {
                        break;
                    }
                    extra.push((a, a + NODE_BYTES));
                }
                a = parent(a);
            }
        }
        (children, extra)
    });
    match children {
        Some((c, extra)) => {
            t.children = c;
            if !extra.is_empty() {
                t.spans.extend(extra);
                t.spans.sort_unstable();
                let mut merged: Vec<(u64, u64)> = Vec::with_capacity(t.spans.len());
                for (s, e) in t.spans.drain(..) {
                    match merged.last_mut() {
                        Some(m) if s <= m.1 => m.1 = m.1.max(e),
                        _ => merged.push((s, e)),
                    }
                }
                t.spans = merged;
            }
        }
        // The pools changed meanwhile: an empty index (put together again on the next use).
        None => {
            t.nodes.clear();
            t.spans.clear();
        }
    }
    t
}

/// Runs `f` with the node pools held mapped: each pool checked in the mapping table, then `f`
/// under the guest-reader lock when no mapping changed in between (`mem::table_view_held`;
/// the title unmaps memory at any time). None: a pool is no longer mapped (a new scan starts)
/// or the mappings kept changing; the caller tries again later. `f` must not take the mapping
/// table's lock (`mem::readable`, `mem::MEM`, `rescan`): decommits hold it while they wait here.
pub fn guarded<R>(t: &Tree, f: impl FnOnce() -> R) -> Option<R> {
    use std::sync::atomic::Ordering::SeqCst;
    for _ in 0..4 {
        let g0 = crate::mem::MAP_GEN.load(SeqCst);
        if let Some(&(s, e)) = t.spans.iter().find(|&&(s, e)| !crate::mem::host_readable(s, e - s)) {
            static GONE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if GONE.fetch_add(1, Ordering::Relaxed) < 8 {
                crate::info!("uistate: a node pool [{s:#x}, {e:#x}) is no longer mapped");
            }
            *TREE.lock() = None;
            return None;
        }
        let readers = crate::mem::GUEST_READERS.read_recursive();
        if crate::mem::table_view_held(g0) {
            let r = f();
            drop(readers);
            return Some(r);
        }
    }
    None
}

fn rdf(a: u64) -> f32 {
    unsafe { std::ptr::read_volatile(a as *const f32) }
}

/// A node's parent (0: none). Read only for nodes in the index's checked ranges (`Tree::holds`)
/// under `guarded`.
pub fn parent(n: u64) -> u64 {
    unsafe { std::ptr::read_volatile((n + 0x2C8) as *const u64) }
}

pub fn flags(n: u64) -> u32 {
    unsafe { std::ptr::read_volatile((n + 0x2DC) as *const u32) }
}

/// A list's selected item.
pub const SELECTED: u32 = 0x1;
/// On the input focus's path: the screen's containers down to the list the player moves in, and
/// that list's item when the focus arrived with the screen or the list.
pub const FOCUS_PATH: u32 = 0x40;
/// Not shown: 0x2 on items the title hides (the main menu's last row), 0x4 on a scrolling list's
/// rows outside its window (a SETTINGS page's rows below the box: placed, but clipped).
pub const NOT_SHOWN: u32 = 0x6;

/// A node's definition (its UIElement) and the definition's design width and height. Under
/// `guarded` (copied by the operating system: the table's lock is not taken there).
pub fn definition_size(n: u64) -> Option<(f32, f32)> {
    let d = unsafe { std::ptr::read_volatile((n + 0x110) as *const u64) };
    let mut b = [0u8; 8];
    crate::mem::copied(d.checked_add(0xB0)?, &mut b).then(|| (f32::from_le_bytes([b[0], b[1], b[2], b[3]]), f32::from_le_bytes([b[4], b[5], b[6], b[7]])))
}

/// A node's rectangle relative to its parent (x, y, w, h).
pub fn local(n: u64) -> (f32, f32, f32, f32) {
    (rdf(n + 0x2FC), rdf(n + 0x300), rdf(n + 0x304), rdf(n + 0x308))
}

/// Not shown, or outside its list's window.
pub fn hidden(n: u64) -> bool {
    flags(n) & NOT_SHOWN != 0
}

/// The flags of a node and of all it lies in, up to `end`, that one left out (0: up to the scene's root), as the game looks at them (0xe0a700). Of a living node, on the game's own thread.
pub fn flags_up_to(n: u64, end: u64) -> u32 {
    let (mut f, mut a) = (flags(n), n);
    for _ in 0..64 {
        a = parent(a);
        if a == 0 || a == end {
            break;
        }
        f |= flags(a);
    }
    f
}

/// `absolute` for a living node, on the game's own thread.
pub fn place(n: u64) -> Option<(f32, f32)> {
    let (mut x, mut y, mut a) = (0.0f32, 0.0f32, n);
    for _ in 0..64 {
        if a == 0 {
            return Some((x, y));
        }
        let ((lx, ly, _, _), p) = (local(a), parent(a));
        if !placed(lx) || !placed(ly) {
            // (A scene's root without a placement is at the origin.)
            return (p == 0 && a != n).then_some((x, y));
        }
        (x, y, a) = (x + lx, y + ly, p);
    }
    None
}

/// A living node's own rectangle, if it has a size; on the game's own thread.
pub fn own_rect(n: u64) -> Option<(f32, f32, f32, f32)> {
    let ((x, y), (_, _, w, h)) = (place(n)?, local(n));
    (placed(w) && placed(h) && w > 1.0 && h > 1.0).then_some((x, y, x + w, y + h))
}

/// `bounds` for a living node, on the game's own thread: what lies in it by `t`, of what is still there and shown. (The cells of a strip that are scrolled out of its window lie far to its side.)
pub fn covers(t: &Tree, living: &std::collections::HashSet<u64>, n: u64) -> Option<(f32, f32, f32, f32)> {
    let at = place(n)?;
    let mut all: Option<(f32, f32, f32, f32)> = None;
    let mut stack = vec![(n, at.0, at.1, 0u32)];
    while let Some((n, x, y, deep)) = stack.pop() {
        let (_, _, w, h) = local(n);
        if placed(w) && placed(h) && w > 1.0 && h > 1.0 {
            all = Some(all.map_or((x, y, x + w, y + h), |a| (a.0.min(x), a.1.min(y), a.2.max(x + w), a.3.max(y + h))));
        }
        if deep <= 12 {
            for &k in t.children.get(&n).into_iter().flatten().filter(|&&k| living.contains(&k) && !hidden(k)) {
                let (kx, ky, _, _) = local(k);
                if placed(kx) && placed(ky) {
                    stack.push((k, x + kx, y + ky, deep + 1));
                }
            }
        }
    }
    all
}

fn placed(v: f32) -> bool {
    v.is_finite() && v.abs() < 1.0e6
}

/// A node's position on the canvas (its and its ancestors' positions summed); None when one of
/// them is not placed, or lies outside the index's checked ranges (made since the scan).
pub fn absolute(t: &Tree, n: u64) -> Option<(f32, f32)> {
    let (mut x, mut y) = (0.0f32, 0.0f32);
    let mut a = n;
    for _ in 0..64 {
        if a == 0 {
            return Some((x, y));
        }
        if !t.holds(a) {
            return None;
        }
        let (lx, ly, _, _) = local(a);
        let p = parent(a);
        if !placed(lx) || !placed(ly) {
            // A scene's root without a placement is at the origin; elsewhere: not shown.
            if p == 0 && a != n {
                return Some((x, y));
            }
            return None;
        }
        x += lx;
        y += ly;
        a = p;
    }
    None
}

/// The canvas rectangle (x0, y0, x1, y1) covering a node and its placed descendants of some size.
pub fn bounds(t: &Tree, n: u64) -> Option<(f32, f32, f32, f32)> {
    let (ax, ay) = absolute(t, n)?;
    let mut acc: Option<(f32, f32, f32, f32)> = None;
    fn walk(t: &Tree, n: u64, ox: f32, oy: f32, depth: u32, acc: &mut Option<(f32, f32, f32, f32)>) {
        let (_, _, w, h) = local(n);
        if placed(w) && placed(h) && w > 1.0 && h > 1.0 {
            let r = (ox, oy, ox + w, oy + h);
            *acc = Some(match *acc {
                None => r,
                Some(a) => (a.0.min(r.0), a.1.min(r.1), a.2.max(r.2), a.3.max(r.3)),
            });
        }
        if depth > 12 {
            return;
        }
        for &k in t.children.get(&n).map(|v| v.as_slice()).unwrap_or(&[]) {
            let (kx, ky, _, _) = local(k);
            if placed(kx) && placed(ky) {
                walk(t, k, ox + kx, oy + ky, depth + 1, acc);
            }
        }
    }
    walk(t, n, ax, ay, 0, &mut acc);
    acc
}
