//! controls.txt: what each key, mouse button and controller button does. The game reads and writes it (the runtime's `input`); the launcher changes it here, in the same form and by the same
//! rules, while the game isn't running. The runtime's tests hold the two together (`pcsettings::bindings`). The actions' names and those of the inputs are here for both.

/// The actions (the layout's targets) in the order of the lists, with their names.
pub const ACTIONS: &[(&str, &str)] = &[
    ("ls_up", "Move Forward"),
    ("ls_down", "Move Back"),
    ("ls_left", "Move Left"),
    ("ls_right", "Move Right"),
    ("walk", "Walk"),
    ("circle", "Roll, Dash"),
    ("r1", "Attack"),
    ("r2", "Strong Attack"),
    ("l1", "Guard"),
    ("l2", "Parry"),
    ("triangle", "Two-Handed"),
    ("square", "Use Item"),
    ("cross", "Interact"),
    ("r3", "Lock On"),
    // (The touch pad's left half, then its right: the game's Left and Right TouchPad Mode set
    // what each opens, the Tool Belt for both by default; a key reaches the right half only here.
    // The controller's list keeps one row: its 16 targets sit on 16 buttons, and a PlayStation
    // controller's finger picks the half itself.)
    ("touchpad", "Tool Belt"),
    ("touchpad_r", "Touch Pad Right"),
    ("options", "Menu"),
    ("up", "Next Spell"),
    ("down", "Next Item"),
    ("right", "Right Weapon"),
    ("left", "Left Weapon"),
    ("rs_up", "Camera Up"),
    ("rs_down", "Camera Down"),
    ("rs_left", "Camera Left"),
    ("rs_right", "Camera Right"),
];

/// The controller's actions (pad button targets) in the order of its list, with their names.
pub const PAD_ACTIONS: &[(&str, &str)] = &[
    ("cross", "Interact"),
    ("circle", "Roll, Dash"),
    ("square", "Use Item"),
    ("triangle", "Two-Handed"),
    ("r1", "Attack"),
    ("r2", "Strong Attack"),
    ("l1", "Guard"),
    ("l2", "Parry"),
    ("r3", "Lock On"),
    ("l3", "Left Stick Press"),
    ("touchpad", "Tool Belt"),
    ("options", "Menu"),
    ("up", "Next Spell"),
    ("down", "Next Item"),
    ("right", "Right Weapon"),
    ("left", "Left Weapon"),
];

/// The pad's buttons by an Xbox controller's names (the file's), with the target each has unless the file says otherwise.
pub const PAD_BUTTONS: [(&str, &str); 16] = [
    ("PadA", "cross"),
    ("PadB", "circle"),
    ("PadX", "square"),
    ("PadY", "triangle"),
    ("PadLB", "l1"),
    ("PadRB", "r1"),
    ("PadLT", "l2"),
    ("PadRT", "r2"),
    ("PadLS", "l3"),
    ("PadRS", "r3"),
    ("PadView", "touchpad"),
    ("PadMenu", "options"),
    ("PadUp", "up"),
    ("PadDown", "down"),
    ("PadLeft", "left"),
    ("PadRight", "right"),
];
/// Their names on an Xbox and on a PlayStation controller.
pub const XBOX_LABELS: [&str; 16] = ["A", "B", "X", "Y", "LB", "RB", "LT", "RT", "LS", "RS", "View", "Menu", "D-pad Up", "D-pad Down", "D-pad Left", "D-pad Right"];
pub const PS_LABELS: [&str; 16] = ["Cross", "Circle", "Square", "Triangle", "L1", "R1", "L2", "R2", "L3", "R3", "Touch Pad", "Options", "D-pad Up", "D-pad Down", "D-pad Left", "D-pad Right"];

/// What a binding can be given.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Input {
    /// A key by virtual-key code.
    Key(u8),
    /// A mouse button: 0 left, 1 right, 2 middle, 3 and 4 the side buttons.
    Mouse(u8),
    WheelUp,
    WheelDown,
}
/// Modifier bits of a binding.
pub const SHIFT: u8 = 1;
pub const CTRL: u8 = 2;
pub const ALT: u8 = 4;

/// The keys' names in the file, F1 to F24, letters and digits apart, with their codes and what the player reads.
const KEYS: [(&str, u8, &str); 53] = [
    ("Space", 0x20, "Space"),
    ("Enter", 0x0D, "Enter"),
    ("Esc", 0x1B, "Esc"),
    ("Tab", 0x09, "Tab"),
    ("Backspace", 0x08, "Backspace"),
    ("Up", 0x26, "Up Arrow"),
    ("Down", 0x28, "Down Arrow"),
    ("Left", 0x25, "Left Arrow"),
    ("Right", 0x27, "Right Arrow"),
    ("Shift", 0x10, "Shift"),
    ("LShift", 0xA0, "Left Shift"),
    ("RShift", 0xA1, "Right Shift"),
    ("Ctrl", 0x11, "Ctrl"),
    ("LCtrl", 0xA2, "Left Ctrl"),
    ("RCtrl", 0xA3, "Right Ctrl"),
    ("Alt", 0x12, "Alt"),
    ("LAlt", 0xA4, "Left Alt"),
    ("RAlt", 0xA5, "Right Alt"),
    ("CapsLock", 0x14, "Caps Lock"),
    ("Insert", 0x2D, "Insert"),
    ("Delete", 0x2E, "Delete"),
    ("Home", 0x24, "Home"),
    ("End", 0x23, "End"),
    ("PageUp", 0x21, "Page Up"),
    ("PageDown", 0x22, "Page Down"),
    ("Numpad0", 0x60, "Num 0"),
    ("Numpad1", 0x61, "Num 1"),
    ("Numpad2", 0x62, "Num 2"),
    ("Numpad3", 0x63, "Num 3"),
    ("Numpad4", 0x64, "Num 4"),
    ("Numpad5", 0x65, "Num 5"),
    ("Numpad6", 0x66, "Num 6"),
    ("Numpad7", 0x67, "Num 7"),
    ("Numpad8", 0x68, "Num 8"),
    ("Numpad9", 0x69, "Num 9"),
    ("NumpadMultiply", 0x6A, "Num *"),
    ("NumpadAdd", 0x6B, "Num +"),
    ("NumpadSubtract", 0x6D, "Num -"),
    ("NumpadDecimal", 0x6E, "Num ."),
    ("NumpadDivide", 0x6F, "Num /"),
    // (What stands on these differs from keyboard to keyboard, `sign`. Here is what a US one has.)
    ("Minus", 0xBD, "-"),
    ("Equals", 0xBB, "="),
    ("LBracket", 0xDB, "["),
    ("RBracket", 0xDD, "]"),
    ("Semicolon", 0xBA, ";"),
    ("Quote", 0xDE, "'"),
    ("Comma", 0xBC, ","),
    ("Period", 0xBE, "."),
    ("Slash", 0xBF, "/"),
    ("Backslash", 0xDC, "\\"),
    ("Grave", 0xC0, "`"),
    ("Oem8", 0xDF, "!"),
    ("Oem102", 0xE2, "<"),
];

/// Which key the player's keyboard has where a US one has a letter (both by their codes, A is 0x41), and what stands on one whose sign differs from keyboard to keyboard. Set once, before anybody asks for the keys
/// at first (`know_keyboard`). Unset it is a US keyboard. (This and what goes with it after another port of the owner's.)
static PLACE: std::sync::OnceLock<fn(u8) -> Option<u8>> = std::sync::OnceLock::new();
static SIGN: std::sync::OnceLock<fn(u8) -> Option<char>> = std::sync::OnceLock::new();

/// The system is asked what the player's keyboard has. (Elsewhere than on Windows nobody is asked yet.)
pub fn know_keyboard() {
    #[cfg(windows)]
    {
        fn there(letter: u8) -> Option<u8> {
            /// The scan codes of a US keyboard's letters, A to Z.
            const LETTERS: [u8; 26] = [0x1E, 0x30, 0x2E, 0x20, 0x12, 0x21, 0x22, 0x23, 0x17, 0x24, 0x25, 0x26, 0x32, 0x31, 0x18, 0x19, 0x10, 0x13, 0x1F, 0x14, 0x16, 0x2F, 0x11, 0x2D, 0x15, 0x2C];
            at_place(*LETTERS.get(letter.wrapping_sub(b'A') as usize)?)
        }
        fn sign(key: u8) -> Option<char> {
            // SAFETY: a plain question. (2: from a key's code to its sign. The highest bit of the answer: it only puts an accent on the next letter.)
            char::from_u32(unsafe { MapVirtualKeyW(key as u32, 2) } & 0xFFFF).filter(|c| !c.is_control() && !c.is_whitespace())
        }
        let _ = (PLACE.set(there), SIGN.set(sign));
    }
}
#[cfg(windows)]
#[link(name = "user32")]
unsafe extern "system" {
    fn MapVirtualKeyW(code: u32, how: u32) -> u32;
}
/// The key that sits at this scan code on the player's keyboard.
#[cfg(windows)]
pub fn at_place(scan: u8) -> Option<u8> {
    // SAFETY: a plain question. (3: from a scan code to a key's code.)
    Some(unsafe { MapVirtualKeyW(scan as u32, 3) } as u8).filter(|k| *k != 0)
}
#[cfg(not(windows))]
pub fn at_place(scan: u8) -> Option<u8> {
    [(0x0C, 0xBD), (0x0D, 0xBB), (0x1A, 0xDB), (0x1B, 0xDD), (0x27, 0xBA), (0x28, 0xDE), (0x29, 0xC0), (0x2B, 0xDC), (0x33, 0xBC), (0x34, 0xBE), (0x35, 0xBF), (0x56, 0xE2)].iter().find(|p| p.0 == scan).map(|p| p.1)
}
/// What is written on a key whose sign differs from keyboard to keyboard; None: it isn't one of those.
pub fn sign(key: u8) -> Option<String> {
    let us = KEYS.iter().find(|k| k.1 == key && k.2.len() == 1)?.2;
    Some(SIGN.get().and_then(|f| f(key)).map_or(us.to_string(), |c| c.to_uppercase().to_string()))
}

/// The file as the game first writes it, on the player's own keyboard: the keys stay where they are, whatever is written on them. (W, A, S and D are Z, Q, S and D on a French one.)
pub fn default_text() -> &'static str {
    static OURS: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    OURS.get_or_init(|| by_place(DEFAULT, |k| PLACE.get().and_then(|f| f(k))))
}
/// The file with each letter replaced by what `there` has in its place.
fn by_place(text: &str, there: impl Fn(u8) -> Option<u8>) -> String {
    let line = |l: &str| {
        let Some((key, rest)) = l.split_once('=').filter(|_| !l.starts_with('#')) else { return l.to_string() };
        let Some((Input::Key(k @ b'A'..=b'Z'), mods)) = input(key) else { return l.to_string() };
        // (One the file has no name for stays a letter.)
        let to = there(k).filter(|&t| keys().any(|x| x == t)).unwrap_or(k);
        format!("{} ={rest}", name(Input::Key(to), mods))
    };
    text.lines().map(|l| line(l) + "\n").collect()
}
const TARGETS: [&str; 26] = [
    "cross", "circle", "square", "triangle", "up", "down", "left", "right", "l1", "r1", "l2", "r2", "l3", "r3", "options", "touchpad", "touchpad_r", "ls_up", "ls_down", "ls_left", "ls_right", "rs_up", "rs_down",
    "rs_left", "rs_right", "walk",
];
/// What a controller's button can have (the rest are the sticks').
const PAD_TARGETS: usize = 17;

/// A key name's virtual-key code.
pub fn key_code(name: &str) -> Option<u8> {
    let n = name.trim();
    if let [c] = n.as_bytes() && c.is_ascii_alphanumeric() {
        return Some(c.to_ascii_uppercase());
    }
    if let Some(f) = n.strip_prefix(['f', 'F']).and_then(|d| d.parse::<u8>().ok()) {
        return (1..=24).contains(&f).then_some(0x6F + f);
    }
    let n = match n.to_ascii_lowercase().as_str() { "return" => "Enter", "escape" => "Esc", "control" => "Ctrl", _ => n };
    KEYS.iter().find(|k| k.0.eq_ignore_ascii_case(n)).map(|k| k.1)
}

/// An input by its name in the file (`Shift+Mouse1`, `G`), with its modifiers.
pub fn input(name: &str) -> Option<(Input, u8)> {
    let (mut mods, mut rest) = (0, name.trim());
    while let Some((m, len)) = [("shift+", SHIFT), ("ctrl+", CTRL), ("alt+", ALT)].iter().find(|(n, _)| rest.get(..n.len()).is_some_and(|r| r.eq_ignore_ascii_case(n))).map(|(n, m)| (*m, n.len())) {
        mods |= m;
        rest = rest[len..].trim_start();
    }
    let i = match rest.to_ascii_lowercase().as_str() {
        "mouse1" => Input::Mouse(0),
        "mouse2" => Input::Mouse(1),
        "mouse3" => Input::Mouse(2),
        "mouse4" => Input::Mouse(3),
        "mouse5" => Input::Mouse(4),
        "wheelup" => Input::WheelUp,
        "wheeldown" => Input::WheelDown,
        _ => Input::Key(key_code(rest)?),
    };
    Some((i, mods))
}
/// Its name in the file.
pub fn name(i: Input, mods: u8) -> String {
    let mut s: String = [(SHIFT, "Shift+"), (CTRL, "Ctrl+"), (ALT, "Alt+")].iter().filter(|m| mods & m.0 != 0).map(|m| m.1).collect();
    s += &match i {
        Input::Key(k @ (b'A'..=b'Z' | b'0'..=b'9')) => (k as char).to_string(),
        Input::Key(k @ 0x70..=0x87) => format!("F{}", k - 0x6F),
        Input::Key(k) => KEYS.iter().find(|n| n.1 == k).map_or_else(|| format!("{k:#04x}"), |n| n.0.to_string()),
        Input::Mouse(m) => format!("Mouse{}", m + 1),
        Input::WheelUp => "WheelUp".into(),
        Input::WheelDown => "WheelDown".into(),
    };
    s
}
/// What the player reads of it, in a language; "-" where there is none.
pub fn label(i: Option<(Input, u8)>, language: &str) -> String {
    let t = |s: &str| crate::words::say(language, s);
    let Some((i, mods)) = i else { return "-".into() };
    let mut s: String = [(CTRL, "Ctrl"), (ALT, "Alt"), (SHIFT, "Shift")].iter().filter(|m| mods & m.0 != 0).map(|m| t(m.1) + "+").collect();
    s += &match i {
        Input::Key(k @ (b'A'..=b'Z' | b'0'..=b'9')) => (k as char).to_string(),
        Input::Key(k @ 0x70..=0x87) => format!("F{}", k - 0x6F),
        Input::Key(k) => sign(k).or(KEYS.iter().find(|n| n.1 == k).map(|n| t(n.2))).unwrap_or_else(|| format!("{k:#04x}")),
        Input::Mouse(0) => t("Left Mouse"),
        Input::Mouse(1) => t("Right Mouse"),
        Input::Mouse(2) => t("Middle Mouse"),
        Input::Mouse(m) => t(&format!("Mouse {}", m + 1)),
        Input::WheelUp => t("Wheel Up"),
        Input::WheelDown => t("Wheel Down"),
    };
    s
}
/// Every key the file takes, in the order the game's list goes through them.
pub fn keys() -> impl Iterator<Item = u8> {
    (b'A'..=b'Z').chain(b'0'..=b'9').chain(0x70..=0x7B).chain(KEYS.iter().map(|k| k.1))
}

/// The file as the game first writes it: Dark Souls III's PC defaults on the PS5 pad's buttons. (On the player's own keyboard: `default_text`.)
pub const DEFAULT: &str = "\
# The keys and buttons of Regaliant. The launcher and the game's menu write this file.
# Delete it to get the default ones back.
#
# Each line is an input and what it does, with = in between.
#
# Inputs are A to Z, 0 to 9, F2 to F12, Space, Enter, Esc, Tab, Backspace, Up, Down, Left,
# Right, Shift, LShift, RShift, Ctrl, LCtrl, RCtrl, Alt, LAlt, RAlt, CapsLock, Insert,
# Delete, Home, End, PageUp, PageDown, Numpad0 to Numpad9, NumpadAdd, NumpadSubtract,
# NumpadMultiply, NumpadDivide, NumpadDecimal, Minus, Equals, LBracket, RBracket, Semicolon,
# Quote, Comma, Period, Slash, Backslash, Grave, Mouse1 (left), Mouse2 (right), Mouse3
# (middle), Mouse4, Mouse5, WheelUp and WheelDown.
# With Shift+, Ctrl+ or Alt+ in front an input counts while that key is held.
#
# What they do has the names of the PS5 controller. cross, circle, square, triangle, l1, r1,
# l2, r2, l3, r3, options, touchpad (its left half), touchpad_r (its right half), up, down,
# left and right are its buttons. ls_up, ls_down, ls_left and ls_right are the left stick,
# rs_up, rs_down, rs_left and rs_right the right one. walk is walking instead of running.
#
# A controller's own buttons are PadA, PadB, PadX, PadY, PadLB, PadRB, PadLT, PadRT, PadLS,
# PadRS, PadView, PadMenu, PadUp, PadDown, PadLeft and PadRight. PadA = cross is the default.
#
# F1 lets go of the mouse or takes it back.

# The mouse turns the camera with 1 and doesn't with 0.
mouse_look = 1
# It turns it directly with 1 and like the right stick with 0.
mouse_look_raw = 1
# How fast it turns the camera, and up and down where that is to differ.
mouse_sensitivity = 1.0
# mouse_sensitivity_y = 1.0
# With 1 moving the mouse forward looks down.
mouse_invert_y = 0

W = ls_up
S = ls_down
A = ls_left
D = ls_right
LAlt = walk
Space = circle          # dash while held, roll, back in menus
Mouse1 = r1             # attack (right hand)
Shift+Mouse1 = r2       # strong attack
Mouse2 = l1             # guard (left hand)
LCtrl = l2              # parry / left-hand strong attack
F = triangle            # two-hand
R = square              # use item
E = cross               # interact, confirm in menus
Q = r3                  # lock on / reset camera
Mouse3 = r3
G = touchpad            # tool belt
Esc = options           # menu
Up = up                 # switch spell
Down = down             # switch item
Right = right           # switch right-hand weapon
Left = left             # switch left-hand weapon
WheelUp = up
WheelDown = down
Shift+WheelUp = right
Shift+WheelDown = left
Shift+Left = l1         # previous page in menus
Shift+Right = r1        # next page in menus
Enter = cross
Backspace = circle
I = rs_up               # camera without a mouse
K = rs_down
J = rs_left
L = rs_right
";

#[derive(Clone, Debug, PartialEq)]
struct Bind {
    input: Input,
    mods: u8,
    target: &'static str,
    /// Its comment in the file (`# ...`), kept when the file is written again.
    comment: Option<String>,
}

/// The file's bindings.
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    binds: Vec<Bind>,
    pad: [&'static str; 16],
    /// The file has the pad's lines (they are written again; else only once something is changed there).
    pad_lines: bool,
}

const SETTINGS: [&str; 5] = ["mouse_look", "mouse_invert_y", "mouse_look_raw", "mouse_sensitivity", "mouse_sensitivity_y"];
fn target(name: &str) -> Option<&'static str> {
    let n = name.trim();
    TARGETS.iter().find(|t| t.eq_ignore_ascii_case(n)).copied().or_else(|| n.eq_ignore_ascii_case("touchpad_l").then_some("touchpad"))
}
fn pad_button(name: &str) -> Option<usize> {
    PAD_BUTTONS.iter().position(|b| b.0.eq_ignore_ascii_case(name.trim()))
}

impl Layout {
    /// What a file says. None: a line in it is none the game knows, which then plays with its defaults.
    pub fn read(text: &str) -> Option<Layout> {
        let mut l = Layout { binds: Vec::new(), pad: PAD_BUTTONS.map(|b| b.1), pad_lines: false };
        for full in text.lines() {
            let line = full.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let (a, b) = line.split_once('=')?;
            let (a, b) = (a.trim(), b.trim());
            if SETTINGS.iter().any(|s| s.eq_ignore_ascii_case(a)) {
                if a.to_ascii_lowercase().starts_with("mouse_sensitivity") && !b.parse::<f32>().is_ok_and(|v| v.is_finite() && v > 0.0) {
                    return None;
                }
            } else if let Some(p) = pad_button(a) {
                l.pad[p] = target(b).filter(|t| TARGETS[..PAD_TARGETS].contains(t))?;
                l.pad_lines = true;
            } else {
                let (input, mods) = input(a)?;
                l.binds.push(Bind { input, mods, target: target(b)?, comment: full.find('#').map(|c| full[c..].trim_end().to_string()) });
            }
        }
        Some(l)
    }

    /// The file's text with these bindings: the lines of `text` before its first binding kept (the settings and the explanation), then the bindings in their order, each with its comment.
    pub fn write(&self, text: &str) -> String {
        let binding = |line: &&str| {
            let body = line.split('#').next().unwrap_or("").trim();
            body.split_once('=').is_some_and(|(a, _)| !SETTINGS.iter().any(|s| s.eq_ignore_ascii_case(a.trim())) && (input(a).is_some() || pad_button(a).is_some()))
        };
        let mut out: String = text.lines().take_while(|l| !binding(l)).flat_map(|l| [l, "\n"]).collect();
        for b in &self.binds {
            let line = format!("{} = {}", name(b.input, b.mods), b.target);
            match &b.comment {
                Some(c) => out += &format!("{line:<24}{c}\n"),
                None => out += &format!("{line}\n"),
            }
        }
        if self.pad_lines || self.pad != PAD_BUTTONS.map(|b| b.1) {
            out += "\n# The controller's buttons (the menu's Controller Bindings).\n";
            for (b, t) in PAD_BUTTONS.iter().zip(self.pad) {
                out += &format!("{} = {t}\n", b.0);
            }
        }
        out
    }

    /// An action's first binding: the one the lists show and change.
    pub fn of(&self, target: &str) -> Option<(Input, u8)> {
        self.binds.iter().find(|b| b.target == target).map(|b| (b.input, b.mods))
    }
    /// The controller's button that does it.
    pub fn pad_of(&self, target: &str) -> Option<usize> {
        self.pad.iter().position(|t| *t == target)
    }

    /// Gives an action another input for its first one. The action that had it before gets the old one in exchange, so that no input does two things. None: it has none any more.
    pub fn set(&mut self, action: &str, to: Option<(Input, u8)>) {
        let Some(action) = target(action) else { return };
        let mine = |l: &Layout| l.binds.iter().position(|b| b.target == action);
        let Some((input, mods)) = to else {
            if let Some(m) = mine(self) {
                self.binds.remove(m);
            }
            return;
        };
        if let Some(other) = self.binds.iter().position(|b| b.input == input && b.mods == mods && b.target != action) {
            match mine(self) {
                Some(m) => (self.binds[other].input, self.binds[other].mods) = (self.binds[m].input, self.binds[m].mods),
                None => drop(self.binds.remove(other)),
            }
        }
        match mine(self) {
            Some(m) => (self.binds[m].input, self.binds[m].mods) = (input, mods),
            None => self.binds.push(Bind { input, mods, target: action, comment: None }),
        }
    }
    /// Puts an action on a button of the controller; what the button did goes to the one the action was on, so that every action keeps a button.
    pub fn set_pad(&mut self, action: &str, button: usize) {
        let Some(action) = target(action).filter(|t| TARGETS[..PAD_TARGETS].contains(t)) else { return };
        let before = self.pad[button];
        if before == action {
            return;
        }
        if let Some(mine) = self.pad.iter().position(|t| *t == action) {
            self.pad[mine] = before;
        }
        (self.pad[button], self.pad_lines) = (action, true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = "# About it\nmouse_look = 1\n\nW = ls_up\nMouse1 = r1             # attack (right hand)\nShift+Mouse1 = r2       # strong\nMouse2 = l1\n";

    #[test]
    fn the_file_is_read_and_written_as_it_was() {
        let l = Layout::read(TEXT).unwrap();
        assert_eq!(l.write(TEXT), TEXT);
        assert_eq!((l.of("r1"), l.of("r2"), l.of("walk")), (Some((Input::Mouse(0), 0)), Some((Input::Mouse(0), SHIFT)), None));
        assert!(Layout::read("Hyper+W = ls_up").is_none() && Layout::read("W = jump").is_none() && Layout::read("mouse_sensitivity = -1").is_none() && Layout::read("PadA = ls_up").is_none());
        for t in ACTIONS.iter().chain(PAD_ACTIONS) {
            assert!(target(t.0).is_some(), "{}", t.0);
        }
        for k in keys() {
            assert_eq!(input(&name(Input::Key(k), CTRL)), Some((Input::Key(k), CTRL)));
        }
    }

    #[test]
    fn inputs_change_places() {
        let mut l = Layout::read(TEXT).unwrap();
        l.set("r1", Some((Input::Mouse(1), 0)));
        let t = l.write(TEXT);
        assert!(t.contains("Mouse2 = r1             # attack (right hand)\n") && t.contains("Mouse1 = l1\n") && t.starts_with("# About it\nmouse_look = 1\n\nW = ls_up\n"), "{t}");
        l.set("walk", Some((Input::Key(b'W'), 0)));
        assert_eq!((l.of("ls_up"), l.of("walk")), (None, Some((Input::Key(b'W'), 0))));
        l.set("walk", None);
        assert_eq!(l.of("walk"), None);
        // The controller's.
        assert!(!l.write(TEXT).contains("Pad"));
        l.set_pad("cross", 1);
        assert_eq!((l.pad_of("cross"), l.pad_of("circle")), (Some(1), Some(0)));
        let t = l.write(TEXT);
        assert!(t.contains("\n# The controller's buttons (the menu's Controller Bindings).\nPadA = circle\nPadB = cross\nPadX = square\n"));
        assert_eq!(Layout::read(&t).unwrap().write(&t), t);
    }

    #[test]
    fn the_defaults_come_back_and_the_rest_stays() {
        let l = Layout::read(DEFAULT).unwrap();
        assert_eq!(l.write(DEFAULT), DEFAULT);
        assert!(ACTIONS.iter().filter(|a| a.0 != "touchpad_r").all(|a| l.of(a.0).is_some()) && PAD_ACTIONS.iter().all(|a| l.pad_of(a.0).is_some()));
        // (A file whose settings are the player's own keeps them.)
        let t = l.write("mouse_look = 1\nmouse_sensitivity = 2.5\nW = r1\nPadA = circle\n");
        assert!(t.starts_with("mouse_look = 1\nmouse_sensitivity = 2.5\nW = ls_up\n") && !t.contains("Pad"), "{t}");
    }

    #[test]
    fn keys_stay_where_they_are() {
        // A French keyboard: Z and Q where a US one has W and A, and the other way round; a comma where a US one has M.
        let french = |k: u8| Some(match k { b'W' => b'Z', b'Z' => b'W', b'A' => b'Q', b'Q' => b'A', b'M' => 0xBC, k => k });
        let l = Layout::read(&by_place(DEFAULT, french)).unwrap();
        let at = |t: &str| l.of(t).map(|b| name(b.0, b.1));
        assert_eq!(["ls_up", "ls_left", "ls_down", "ls_right", "r3", "cross", "walk"].map(|t| at(t).unwrap()), ["Z", "Q", "S", "D", "A", "E", "LAlt"]);
        assert_eq!(by_place(DEFAULT, |k| Some(k)), DEFAULT);
        assert_eq!(by_place("Shift+W = r1 # W = x\n", french), "Shift+Z = r1 # W = x\n");
        // What this PC's keyboard has is a whole file as well.
        know_keyboard();
        assert!(Layout::read(default_text()).is_some_and(|l| l.of("ls_up").is_some()));
    }

    #[test]
    fn names_are_whole() {
        assert_eq!(label(Some((Input::Key(0x21), CTRL | SHIFT)), "en"), "Ctrl+Shift+Page Up");
        assert_eq!((label(None, "de"), label(Some((Input::Mouse(3), 0)), "en")), ("-".into(), "Mouse 4".into()));
    }
}
