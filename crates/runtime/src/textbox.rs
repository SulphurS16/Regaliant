//! The text box the port draws in the game's window while the title's system text entry is open
//! (the character's name: `hle::libs::ime_dialog`). The console shows its own keyboard over the
//! game; here the keyboard types into a box drawn over the frame, in the game's window, so the
//! game keeps its window and its fullscreen (a separate Windows text box took the foreground and
//! threw exclusive fullscreen back to the desktop: the user, 2026-11-13). With a controller it
//! shows a keyboard of keys to move over (`Keys`). Drawn with GDI into a bitmap the presenter
//! puts on the frame (`gpu::vk::present`).

use dsconfig::words::t;
use std::time::{Duration, Instant, SystemTime};
use windows_sys::Win32::Foundation::{RECT, SIZE};
use windows_sys::Win32::Graphics::Gdi::*;

/// The language the port speaks in its boxes and messages, looked for once (`dsconfig::words::reader`: the game's own texts', where the player could choose theirs).
pub fn speak() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| dsconfig::words::speak(dsconfig::words::reader(crate::paths())));
}
/// The same while the game runs: the player may have chosen another in its options, which it saves then.
fn speak_as_chosen() {
    static LAST: parking_lot::Mutex<Option<(Instant, Option<SystemTime>)>> = parking_lot::Mutex::new(None);
    speak();
    let mut last = LAST.lock();
    if last.is_some_and(|l| l.0.elapsed() < Duration::from_secs(2)) {
        return;
    }
    let saved = files::read_text(&crate::paths().save_folder_record()).ok().flatten().and_then(|d| dsconfig::saves::options(std::path::Path::new(d.trim()))).map(|o| o.1);
    if last.is_some_and(|l| l.1 != saved) {
        dsconfig::words::speak(dsconfig::words::reader(crate::paths()));
    }
    *last = Some((Instant::now(), saved));
}

/// What a button or a key of the box does. (The keyboard's own Delete has another name in other languages than what is done here.)
fn said(does: &str) -> String {
    t(if does == "Delete" { "Erase" } else { does })
}

/// A line of what the buttons and keys do, in the player's language. (Its parts lie apart by more than two blanks: a button or a key, and what it does.)
fn hint(line: &str) -> String {
    let part = |p: &str| {
        let whole = t(p);
        match p.split_once(' ') {
            Some((button, does)) if whole == p => format!("{} {}", t(button), said(does.trim_start())),
            _ => whole,
        }
    };
    line.split("   ").map(str::trim).filter(|p| !p.is_empty()).map(part).collect::<Vec<_>>().join("    ")
}

/// What the box shows.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Content {
    pub title: String,
    pub text: String,
    /// Shown in the empty field (the title's placeholder).
    pub placeholder: String,
    pub max_len: u32,
    pub caret: bool,
    /// One or two lines.
    pub hint: String,
    /// The controller's keyboard, when it shows.
    pub keys: Option<Keys>,
    /// A list to choose from instead of the field (the save list: `hle::libs::savedata`).
    pub list: Option<List>,
}

/// A list the box shows instead of its field: the rows in view (a heading, a note at its right
/// such as a date, and a line under it), the selected one among them, whether more rows lie above
/// or below, and where the selection stands ("2 / 6").
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct List {
    pub rows: Vec<(String, String, String)>,
    pub selected: usize,
    pub above: bool,
    pub below: bool,
    pub position: String,
}

/// The controller's keyboard: rows of keys (label, width in columns of ten, shown as engaged
/// such as Shift) and the selected key (row, index in its row).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Keys {
    pub rows: Vec<Vec<(String, u8, bool)>>,
    pub selected: (usize, usize),
}

/// Design units (at 1080 lines): the keys' rows start below the field, a row's pitch and a
/// key's height, the hint's line height.
const KEYS_TOP: f32 = 146.0;
const ROW_PITCH: f32 = 58.0;
const KEY_H: f32 = 50.0;
const HINT_LINE: f32 = 27.0;

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

const fn rgb(r: u8, g: u8, b: u8) -> u32 {
    r as u32 | (g as u32) << 8 | (b as u32) << 16
}

/// The box's height in design units: the field and one hint line, or with `keys` rows of keys
/// and two hint lines.
fn design_height(keys: usize) -> f32 {
    if keys == 0 {
        206.0
    } else {
        KEYS_TOP + keys as f32 * ROW_PITCH + 12.0 + 2.0 * HINT_LINE + 14.0
    }
}

/// A list's rows start below the title; a row's pitch and height; the position line under them.
const LIST_TOP: f32 = 76.0;
const LIST_PITCH: f32 = 74.0;
const LIST_ROW_H: f32 = 66.0;
const LIST_POS: f32 = 30.0;

/// A question's text over its answers: so many lines of this height, and the answers' rows, which are one line each.
const ASK_LINES: f32 = 3.0;
const ASK_LINE: f32 = 32.0;
const ASK_PITCH: f32 = 54.0;
const ASK_ROW_H: f32 = 46.0;
/// Where a list's rows begin, how far apart they lie and how high they are; `ask`: the box asks something.
fn list_rows(ask: bool) -> (f32, f32, f32) {
    if ask { (LIST_TOP + ASK_LINES * ASK_LINE + 10.0, ASK_PITCH, ASK_ROW_H) } else { (LIST_TOP, LIST_PITCH, LIST_ROW_H) }
}

/// The box's height in design units with a list of `rows` rows in view: the title, the rows,
/// the position line and two hint lines.
fn list_height(rows: usize, ask: bool) -> f32 {
    let (top, pitch, _) = list_rows(ask);
    top + rows.max(1) as f32 * pitch + if ask { 12.0 } else { LIST_POS } + 2.0 * HINT_LINE + 14.0
}

/// The box's size at a frame `frame_h` pixels high (designed at 1080 lines) with `keys` rows of
/// the controller's keyboard (0: none).
pub fn size(frame_h: u32, keys: usize) -> (u32, u32) {
    let s = (frame_h as f32 / 1080.0).max(0.5);
    ((820.0 * s).round() as u32, (design_height(keys) * s).round() as u32)
}

/// The box's size for `c` (a list's, a keyboard's or the field's alone).
pub fn size_for(frame_h: u32, c: &Content) -> (u32, u32) {
    match &c.list {
        Some(l) => {
            let s = (frame_h as f32 / 1080.0).max(0.5);
            ((820.0 * s).round() as u32, (list_height(l.rows.len(), !c.text.is_empty()) * s).round() as u32)
        }
        None => size(frame_h, c.keys.as_ref().map_or(0, |k| k.rows.len())),
    }
}

/// The box as top-down BGRA pixels (alpha 255) for a frame `frame_h` pixels high.
pub fn render(c: &Content, frame_h: u32) -> (Vec<u8>, u32, u32) {
    speak_as_chosen();
    let s = (frame_h as f32 / 1080.0).max(0.5);
    let px = |v: f32| (v * s).round() as i32;
    let (w, h) = size_for(frame_h, c);
    let mut out = vec![0u8; (w * h * 4) as usize];
    unsafe {
        let dc = CreateCompatibleDC(std::ptr::null_mut());
        if dc.is_null() {
            return (out, w, h);
        }
        let mut bmi: BITMAPINFO = std::mem::zeroed();
        bmi.bmiHeader.biSize = std::mem::size_of::<BITMAPINFOHEADER>() as u32;
        bmi.bmiHeader.biWidth = w as i32;
        bmi.bmiHeader.biHeight = -(h as i32);
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32;
        bmi.bmiHeader.biCompression = BI_RGB;
        let mut bits: *mut core::ffi::c_void = std::ptr::null_mut();
        let bmp = CreateDIBSection(dc, &bmi, DIB_RGB_COLORS, &mut bits, std::ptr::null_mut(), 0);
        if bmp.is_null() || bits.is_null() {
            DeleteDC(dc);
            return (out, w, h);
        }
        let old_bmp = SelectObject(dc, bmp as _);
        let fill = |r: RECT, color: u32| {
            let b = CreateSolidBrush(color);
            FillRect(dc, &r, b);
            DeleteObject(b as _);
        };
        let frame = |r: RECT, color: u32, t: i32| {
            for i in 0..t.max(1) {
                let b = CreateSolidBrush(color);
                let rr = RECT { left: r.left + i, top: r.top + i, right: r.right - i, bottom: r.bottom - i };
                FrameRect(dc, &rr, b);
                DeleteObject(b as _);
            }
        };
        let (wi, hi) = (w as i32, h as i32);
        // The panel: near black, a bronze frame and a darker line inside it (the game's menus).
        fill(RECT { left: 0, top: 0, right: wi, bottom: hi }, rgb(11, 11, 13));
        frame(RECT { left: 0, top: 0, right: wi, bottom: hi }, rgb(150, 134, 104), px(2.0));
        frame(RECT { left: px(5.0), top: px(5.0), right: wi - px(5.0), bottom: hi - px(5.0) }, rgb(58, 53, 44), 1);
        let font = |height: f32, face: &str| {
            let name = wide(face);
            CreateFontW(-px(height), 0, 0, 0, 400, 0, 0, 0, DEFAULT_CHARSET as _, OUT_TT_PRECIS as _, CLIP_DEFAULT_PRECIS as _, ANTIALIASED_QUALITY as _, (VARIABLE_PITCH as u32 | FF_ROMAN as u32) as _, name.as_ptr())
        };
        let title_font = font(30.0, "Georgia");
        let text_font = font(32.0, "Georgia");
        let hint_font = font(21.0, "Segoe UI");
        let key_font = font(25.0, "Segoe UI");
        SetBkMode(dc, TRANSPARENT as _);
        let draw = |text: &str, f: HFONT, color: u32, mut r: RECT, flags: DRAW_TEXT_FORMAT| {
            // (Arabic is read from the right: what stands beside each other in a line is put in that order, but for numbers and other scripts' words.)
            let flags = flags | if dsconfig::words::from_the_right(text) { DT_RTLREADING } else { 0 };
            let mut t: Vec<u16> = dsconfig::words::marked(text).encode_utf16().collect();
            if t.is_empty() {
                return;
            }
            let old = SelectObject(dc, f as _);
            SetTextColor(dc, color);
            DrawTextW(dc, t.as_mut_ptr(), t.len() as i32, &mut r, flags);
            SelectObject(dc, old);
        };
        let single = DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX;
        draw(&t(&c.title), title_font, rgb(226, 216, 194), RECT { left: px(24.0), top: px(14.0), right: wi - px(24.0), bottom: px(60.0) }, single | DT_CENTER | DT_END_ELLIPSIS);
        if let Some(l) = &c.list {
            // The rows: the selected one bronze with dark ink, the others dark with a thin edge;
            // a heading and a line under it each.
            let line_font = font(21.0, "Segoe UI");
            let ask = !c.text.is_empty();
            let (first, pitch, high) = list_rows(ask);
            if ask {
                let ask_font = font(24.0, "Segoe UI");
                draw(&c.text, ask_font, rgb(226, 216, 194), RECT { left: px(40.0), top: px(LIST_TOP), right: wi - px(40.0), bottom: px(LIST_TOP + ASK_LINES * ASK_LINE) }, DT_CENTER | DT_WORDBREAK | DT_NOPREFIX);
                DeleteObject(ask_font as _);
            }
            for (i, (head, note, line)) in l.rows.iter().enumerate() {
                let top = px(first + i as f32 * pitch);
                let rect = RECT { left: px(40.0), top, right: wi - px(40.0), bottom: top + px(high) };
                let selected = i == l.selected;
                let (back, edge, ink, sub) = if selected {
                    (rgb(150, 134, 104), rgb(236, 226, 200), rgb(12, 11, 10), rgb(40, 36, 30))
                } else {
                    (rgb(24, 23, 26), rgb(66, 61, 52), rgb(226, 216, 194), rgb(150, 144, 132))
                };
                fill(rect, back);
                frame(rect, edge, if selected { px(2.0) } else { 1 });
                let inner = |t: f32, b: f32| RECT { left: rect.left + px(16.0), top: top + px(t), right: rect.right - px(16.0), bottom: top + px(b) };
                if ask {
                    draw(head, key_font, ink, rect, single | DT_CENTER | DT_END_ELLIPSIS);
                    continue;
                }
                // (The note at the right of the heading, the heading cut short before it.)
                let mut head_r = inner(4.0, 36.0);
                if !note.is_empty() {
                    draw(note, line_font, sub, head_r, single | DT_RIGHT);
                    head_r.right -= px(190.0);
                }
                draw(head, key_font, ink, head_r, single | DT_LEFT | DT_END_ELLIPSIS);
                draw(line, line_font, sub, inner(36.0, 62.0), single | DT_LEFT | DT_END_ELLIPSIS);
            }
            // More rows above or below, and where the selection stands.
            let pos_top = px(first + l.rows.len().max(1) as f32 * pitch);
            let pos_r = RECT { left: px(40.0), top: pos_top, right: wi - px(40.0), bottom: pos_top + px(LIST_POS) };
            let marks = format!("{}{}", if l.above { "\u{25B2} " } else { "" }, if l.below { "\u{25BC}" } else { "" });
            draw(&marks, hint_font, rgb(168, 160, 146), pos_r, single | DT_LEFT);
            draw(&l.position, hint_font, rgb(168, 160, 146), pos_r, single | DT_RIGHT);
            let hint_top = pos_top + px(if ask { 12.0 } else { LIST_POS });
            for (i, line) in c.hint.lines().take(2).enumerate() {
                let top = hint_top + px(i as f32 * HINT_LINE);
                draw(&hint(line), hint_font, rgb(168, 160, 146), RECT { left: px(24.0), top, right: wi - px(24.0), bottom: top + px(HINT_LINE) }, single | DT_CENTER | DT_END_ELLIPSIS);
            }
            DeleteObject(line_font as _);
        } else {
            // The field.
            let field = RECT { left: px(40.0), top: px(70.0), right: wi - px(40.0), bottom: px(128.0) };
            fill(field, rgb(4, 4, 5));
            frame(field, rgb(96, 88, 72), 1);
            let count = format!("{} / {}", c.text.encode_utf16().count(), c.max_len);
            let count_r = RECT { left: field.right - px(110.0), top: field.top, right: field.right - px(14.0), bottom: field.bottom };
            // (Where the box only says something nothing is counted.)
            if c.max_len > 0 {
                draw(&count, hint_font, rgb(118, 112, 100), count_r, single | DT_RIGHT);
            }
            let text_r = RECT { left: field.left + px(16.0), top: field.top, right: count_r.left - px(8.0), bottom: field.bottom };
            if c.text.is_empty() {
                draw(&c.placeholder, text_font, rgb(110, 104, 94), text_r, single | DT_LEFT | DT_END_ELLIPSIS);
            } else {
                draw(&c.text, text_font, rgb(250, 248, 244), text_r, single | DT_LEFT | DT_END_ELLIPSIS);
            }
            if c.caret {
                // After the text (its width as drawn in the text font).
                let old = SelectObject(dc, text_font as _);
                let t: Vec<u16> = c.text.encode_utf16().collect();
                let mut sz = SIZE { cx: 0, cy: 0 };
                if !t.is_empty() {
                    GetTextExtentPoint32W(dc, t.as_ptr(), t.len() as i32, &mut sz);
                }
                SelectObject(dc, old);
                let x = (text_r.left + sz.cx + px(2.0)).min(text_r.right);
                fill(RECT { left: x, top: field.top + px(12.0), right: x + px(2.0).max(1), bottom: field.bottom - px(12.0) }, rgb(236, 226, 200));
            }
            if let Some(k) = &c.keys {
                // Ten columns across the field's width; a key spans its columns less a gap.
                let pitch = (field.right - field.left) as f32 / 10.0;
                for (r, row) in k.rows.iter().enumerate() {
                    let top = px(KEYS_TOP + r as f32 * ROW_PITCH);
                    let mut col = 0u32;
                    for (i, (label, width, on)) in row.iter().enumerate() {
                        let left = field.left + (col as f32 * pitch).round() as i32 + px(3.0);
                        let right = field.left + ((col + *width as u32) as f32 * pitch).round() as i32 - px(3.0);
                        col += *width as u32;
                        let rect = RECT { left, top, right, bottom: top + px(KEY_H) };
                        let selected = k.selected == (r, i);
                        let (back, edge, ink) = if selected {
                            (rgb(150, 134, 104), rgb(236, 226, 200), rgb(12, 11, 10))
                        } else if *on {
                            (rgb(48, 43, 35), rgb(150, 134, 104), rgb(236, 206, 140))
                        } else {
                            (rgb(24, 23, 26), rgb(66, 61, 52), rgb(226, 216, 194))
                        };
                        fill(rect, back);
                        frame(rect, edge, if selected { px(2.0) } else { 1 });
                        // (What a key types stays; what it does is said.)
                        let label = if label.chars().count() > 3 { said(label) } else { label.clone() };
                        draw(&label, key_font, ink, rect, single | DT_CENTER);
                    }
                }
                let hint_top = px(KEYS_TOP + k.rows.len() as f32 * ROW_PITCH + 12.0);
                for (i, line) in c.hint.lines().take(2).enumerate() {
                    let top = hint_top + px(i as f32 * HINT_LINE);
                    draw(&hint(line), hint_font, rgb(168, 160, 146), RECT { left: px(24.0), top, right: wi - px(24.0), bottom: top + px(HINT_LINE) }, single | DT_CENTER | DT_END_ELLIPSIS);
                }
            } else {
                draw(&hint(&c.hint), hint_font, rgb(168, 160, 146), RECT { left: px(24.0), top: px(140.0), right: wi - px(24.0), bottom: hi - px(12.0) }, single | DT_CENTER | DT_END_ELLIPSIS);
            }
        }
        GdiFlush();
        let src = std::slice::from_raw_parts(bits as *const u8, (w * h * 4) as usize);
        out.copy_from_slice(src);
        for p in out.chunks_exact_mut(4) {
            p[3] = 255;
        }
        SelectObject(dc, old_bmp);
        DeleteObject(title_font as _);
        DeleteObject(text_font as _);
        DeleteObject(hint_font as _);
        DeleteObject(key_font as _);
        DeleteObject(bmp as _);
        DeleteDC(dc);
    }
    (out, w, h)
}

/// HDR10 frames: the box's display values (sRGB) as PQ values of the same colours at
/// `nits` (BT.709 greys and near-greys: the primaries are not converted).
pub fn to_pq(bgra: &mut [u8], nits: f32) {
    let lut: Vec<u8> = (0..256)
        .map(|v| {
            let c = v as f32 / 255.0;
            let lin = if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
            let y = (lin * nits / 10000.0).clamp(0.0, 1.0);
            let (m1, m2, c1, c2, c3) = (0.1593017578125f32, 78.84375f32, 0.8359375f32, 18.8515625f32, 18.6875f32);
            let yp = y.powf(m1);
            let pq = ((c1 + c2 * yp) / (1.0 + c3 * yp)).powf(m2);
            (pq * 255.0).round() as u8
        })
        .collect();
    for p in bgra.chunks_exact_mut(4) {
        for c in &mut p[..3] {
            *c = lut[*c as usize];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The language now spoken is one for the whole program: the tests that set it or go by it take turns.
    static TURN: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

    #[test]
    fn hints_are_said_part_by_part() {
        let _t = TURN.lock();
        // (English here: every part comes out as it went in, one blank after the button.)
        assert_eq!(hint("Enter  Confirm      Esc  Cancel"), "Enter Confirm    Esc Cancel");
        assert_eq!(hint("(X) Delete    (Y) Space"), "(X) Erase    (Y) Space");
        assert_eq!(hint("Up/Down or wheel Choose    Enter or left click Load"), "Up/Down or wheel Choose    Enter or left click Load");
        assert_eq!(hint("This takes a few minutes the first time and again after a driver update."), "This takes a few minutes the first time and again after a driver update.");
    }

    /// The boxes there are: text entry by keyboard and by controller, the save list, the first start.
    fn boxes() -> [(&'static str, Content); 5] {
        let c = |title: &str, hint: &str| Content { title: title.into(), text: String::new(), placeholder: String::new(), max_len: 16, caret: true, hint: hint.into(), keys: None, list: None };
        let key = |l: &str, w: u8| (l.to_string(), w, false);
        let keys = |shift: &str| Some(Keys { rows: vec!["1234567890".chars().map(|c| key(&c.to_string(), 1)).collect(), vec![key(shift, 2), key("abc", 2), key("Space", 2), key("Delete", 2), key("Done", 2)]], selected: (1, 0) });
        let row = |n: u32| ("Boletaria".to_string(), format!("2026-12-2{n} 18:0{n}"), "Level 12".to_string());
        let list = Some(List { rows: vec![row(1), row(2)], selected: 0, above: false, below: true, position: "1 / 6".into() });
        let ways = "Up/Down or wheel Choose    Enter or left click Load    Esc or right click Back";
        [
            ("entry", c("Enter Text", "Enter  Confirm      Esc  Cancel")),
            ("keys-ps", Content { keys: keys("Shift"), ..c("Enter Text", "Cross Type    Square Delete    Triangle Space    L1 Shift\nOptions Done    Circle Cancel") }),
            ("keys", Content { keys: keys("Caps"), ..c("Enter Text", "(A) Type    (X) Delete    (Y) Space    (LB) Shift\n(Menu) Done    (B) Cancel") }),
            ("list", Content { list, ..c("Load Game", &format!("Up/Down Choose    Cross Load    Circle Back\n{ways}")) }),
            ("first", Content { text: "12%".into(), max_len: 0, caret: false, ..c("Preparing the game for this PC", "This takes a few minutes the first time and again after a driver update.") }),
        ]
    }

    /// Nothing in them is cut short in any language: measured in their fonts, at 1080 lines. (One after the other: the language spoken is the whole program's.)
    #[test]
    fn every_language_fits() {
        let _t = TURN.lock();
        let measure = |t: &str, height: i32, face: &str| unsafe {
            let dc = CreateCompatibleDC(std::ptr::null_mut());
            let f = CreateFontW(-height, 0, 0, 0, 400, 0, 0, 0, DEFAULT_CHARSET as _, OUT_TT_PRECIS as _, CLIP_DEFAULT_PRECIS as _, ANTIALIASED_QUALITY as _, (VARIABLE_PITCH as u32 | FF_ROMAN as u32) as _, wide(face).as_ptr());
            let old = SelectObject(dc, f as _);
            let w: Vec<u16> = t.encode_utf16().collect();
            let mut size = SIZE { cx: 0, cy: 0 };
            GetTextExtentPoint32W(dc, w.as_ptr(), w.len() as i32, &mut size);
            SelectObject(dc, old);
            DeleteObject(f as _);
            DeleteDC(dc);
            size.cx
        };
        let mut bad = Vec::new();
        for l in dsconfig::words::languages() {
            dsconfig::words::speak(l);
            for (name, c) in boxes() {
                let mut fits = |t: String, height: i32, face: &str, room: i32| {
                    let w = measure(&t, height, face);
                    if w > room {
                        bad.push(format!("{l} {name}: {w} of {room}: {t}"));
                    }
                };
                fits(t(&c.title), 30, "Georgia", 772);
                c.hint.lines().for_each(|h| fits(hint(h), 21, "Segoe UI", 772));
                for (label, w, _) in c.keys.iter().flat_map(|k| k.rows.iter().flatten()).filter(|k| k.0.chars().count() > 3) {
                    fits(said(label), 25, "Segoe UI", *w as i32 * 74 - 10);
                }
            }
        }
        dsconfig::words::speak("en");
        assert!(bad.is_empty(), "{} don't fit:\n{}", bad.len(), bad.join("\n"));
    }

    /// Pictures of them: `DS_OUT=<folder> DS_LANGUAGE=<language> cargo test -p dsport -- --ignored pictures_of_the_boxes`.
    #[test]
    #[ignore]
    fn pictures_of_the_boxes() {
        let to = std::path::PathBuf::from(std::env::var("DS_OUT").expect("DS_OUT"));
        for (name, c) in boxes() {
            let (px, w, h) = render(&c, 1080);
            let mut f = Vec::from(*b"BM");
            for v in [54 + px.len() as u32, 0, 54, 40, w, (-(h as i32)) as u32, 1 | 32 << 16, 0, px.len() as u32, 0, 0, 0, 0] {
                f.extend(v.to_le_bytes());
            }
            f.extend(px);
            std::fs::write(to.join(format!("box-{}-{name}.bmp", dsconfig::words::spoken())), f).unwrap();
        }
    }
}
