//! How the launcher's words are written: on Windows by the system itself, in its own font for dialogs and with the player's own settings for text, so that they look as in every other window there;
//! elsewhere with the font that comes along. (Taken over from the owner's other ports: docs/PROVENANCE.md.)

use letters::paper::{Colour, Paper, Side};
use letters::ttf::Face;
use letters::Letters;

/// The size of the words, and of those on the button that matters most.
pub const SIZE: f32 = 12.0;
pub const LARGE: f32 = 13.0;

pub trait Words {
    /// How wide a text is, in pixels, `k` of them for a length of 1.
    fn width(&self, t: &str, k: f32, bold: bool) -> f32;
    /// Writes a line whose middle is at the height `y`, from `x` on, inside `clip` (pixels).
    fn write(&self, on: &mut Paper, t: &str, x: f32, y: f32, k: f32, bold: bool, c: Colour, clip: [f32; 4]);
}

/// The font that comes along, and what stands in for the letters it lacks.
pub struct Own {
    plain: Face,
    bold: Face,
}
impl Own {
    pub fn new(language: &str) -> Own {
        let inter: &'static [u8] = include_bytes!("../font/InterVariable.ttf");
        let own = |w| Face::new(inter, 0, w).expect("the launcher's own font");
        let (mut plain, mut bold) = (own(400.0), own(650.0));
        let noto = |name: &str| ["/usr/share/fonts/truetype/noto", "/usr/share/fonts/noto", "/usr/share/fonts/google-noto"].map(|d| format!("{d}/{name}-Regular.ttf")).to_vec();
        let mut files: Vec<String> = match language {
            "ja" => vec!["/System/Library/Fonts/\u{30D2}\u{30E9}\u{30AE}\u{30CE}\u{89D2}\u{30B4}\u{30B7}\u{30C3}\u{30AF} W3.ttc".into(), "C:/Windows/Fonts/YuGothM.ttc".into()],
            "ko" => vec!["/System/Library/Fonts/AppleSDGothicNeo.ttc".into(), "C:/Windows/Fonts/malgun.ttf".into()],
            "zh" => vec!["/System/Library/Fonts/PingFang.ttc".into(), "/System/Library/Fonts/STHeiti Light.ttc".into(), "C:/Windows/Fonts/msjh.ttc".into()],
            "zh-mo" => vec!["/System/Library/Fonts/PingFang.ttc".into(), "/System/Library/Fonts/STHeiti Light.ttc".into(), "C:/Windows/Fonts/msyh.ttc".into()],
            "ar" => [noto("NotoSansArabic"), vec!["/System/Library/Fonts/GeezaPro.ttc".into(), "C:/Windows/Fonts/segoeui.ttf".into()]].concat(),
            "th" => [noto("NotoSansThai"), vec!["/System/Library/Fonts/ThonburiUI.ttc".into(), "C:/Windows/Fonts/LeelawUI.ttf".into()]].concat(),
            _ => Vec::new(),
        };
        if matches!(language, "ja" | "ko" | "zh" | "zh-mo") {
            files.extend(["/usr/share/fonts/opentype/noto", "/usr/share/fonts/noto-cjk", "/usr/share/fonts/google-noto-cjk"].map(|d| format!("{d}/NotoSansCJK-Regular.ttc")));
        }
        if let Some(f) = files.iter().find_map(|p| std::fs::read(p).ok()) {
            let f: &'static [u8] = Box::leak(f.into_boxed_slice());
            if let (Ok(a), Ok(b)) = (Face::new(f, 0, 400.0), Face::new(f, 0, 700.0)) {
                (plain, bold) = (plain.or(a), bold.or(b));
            }
        }
        Own { plain, bold }
    }
}
impl Words for Own {
    fn width(&self, t: &str, k: f32, bold: bool) -> f32 {
        let t = &dsconfig::words::drawn(t);
        if bold { self.bold.width(t, LARGE * k) } else { self.plain.width(t, SIZE * k) }
    }
    fn write(&self, on: &mut Paper, t: &str, x: f32, y: f32, k: f32, bold: bool, c: Colour, clip: [f32; 4]) {
        let (f, size) = if bold { (&self.bold, LARGE * k) } else { (&self.plain, SIZE * k) };
        // (Capitals are 0.73 of the size high: their middle is the line's. A line half out of a list isn't written.)
        if y - size * 0.5 >= clip[1] - 1.0 && y + size * 0.5 <= clip[3] + 1.0 {
            on.text(f, &dsconfig::words::drawn(t), x, (y + size * 0.364).round(), size, Side::Left, c, 0.0);
        }
    }
}

#[cfg(windows)]
pub mod system {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use windows_sys::Win32::Foundation::SIZE as Extent;
    use windows_sys::Win32::Graphics::Gdi::*;
    use windows_sys::Win32::UI::HiDpi::SystemParametersInfoForDpi;
    use windows_sys::Win32::UI::WindowsAndMessaging::{NONCLIENTMETRICSW, SPI_GETNONCLIENTMETRICS};

    /// The picture a line is written on before it goes back to the window's.
    const WIDE: i32 = 2048;
    const HIGH: i32 = 128;

    /// Windows' own words.
    pub struct Gdi {
        dc: HDC,
        bits: *mut u8,
        fonts: RefCell<HashMap<(i32, bool), HFONT>>,
    }
    impl Gdi {
        pub fn new() -> Option<Gdi> {
            // SAFETY: a drawing place in memory and a picture for it, kept until the program ends.
            unsafe {
                let dc = CreateCompatibleDC(std::ptr::null_mut());
                let mut about: BITMAPINFO = std::mem::zeroed();
                about.bmiHeader = BITMAPINFOHEADER { biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32, biWidth: WIDE, biHeight: -HIGH, biPlanes: 1, biBitCount: 32, ..std::mem::zeroed() };
                let mut bits = std::ptr::null_mut();
                let b = CreateDIBSection(dc, &about, DIB_RGB_COLORS, &mut bits, std::ptr::null_mut(), 0);
                if dc.is_null() || b.is_null() || bits.is_null() {
                    return None;
                }
                SelectObject(dc, b as _);
                SetBkMode(dc, TRANSPARENT as _);
                Some(Gdi { dc, bits: bits as *mut u8, fonts: RefCell::default() })
            }
        }
        /// The font of the system's dialogs, as large as the desktop has it there; the bold one a tenth larger.
        fn font(&self, k: f32, bold: bool) -> HFONT {
            let dpi = (k * 96.0).round() as i32;
            *self.fonts.borrow_mut().entry((dpi, bold)).or_insert_with(|| {
                // SAFETY: a record of the size it says it has.
                unsafe {
                    let mut m: NONCLIENTMETRICSW = std::mem::zeroed();
                    m.cbSize = std::mem::size_of::<NONCLIENTMETRICSW>() as u32;
                    SystemParametersInfoForDpi(SPI_GETNONCLIENTMETRICS, m.cbSize, &mut m as *mut _ as *mut _, 0, dpi as u32);
                    let mut f = m.lfMessageFont;
                    if bold {
                        f.lfHeight = f.lfHeight * 110 / 100;
                        f.lfWeight = 600;
                    }
                    CreateFontIndirectW(&f)
                }
            })
        }
        fn extent(&self, w: &[u16]) -> Extent {
            let mut e = Extent { cx: 0, cy: 0 };
            // SAFETY: the text's letters and their number.
            unsafe { GetTextExtentPoint32W(self.dc, w.as_ptr(), w.len() as i32, &mut e) };
            e
        }
    }
    impl Words for Gdi {
        fn width(&self, t: &str, k: f32, bold: bool) -> f32 {
            let w: Vec<u16> = dsconfig::words::marked(t).encode_utf16().collect();
            // SAFETY: a font made above.
            unsafe { SelectObject(self.dc, self.font(k, bold) as _) };
            self.extent(&w).cx as f32
        }
        fn write(&self, on: &mut Paper, t: &str, x: f32, y: f32, k: f32, bold: bool, c: Colour, clip: [f32; 4]) {
            let w: Vec<u16> = dsconfig::words::marked(t).encode_utf16().collect();
            // SAFETY: as above.
            unsafe {
                SelectObject(self.dc, self.font(k, bold) as _);
                // (Arabic is read from the right; a folder's name or "60 FPS" between it isn't.)
                SetTextAlign(self.dc, if dsconfig::words::from_the_right(t) { TA_RTLREADING } else { 0 });
            }
            let e = self.extent(&w);
            let (left, top) = (x.round() as i32, (y - e.cy as f32 / 2.0).round() as i32);
            // (With a margin: letters may reach beyond their own width.)
            let (from, high) = (left - 4, e.cy.min(HIGH));
            let wide = (e.cx + 8).min(WIDE);
            let px = |v: f32| v.round() as i32;
            let area = [from.max(px(clip[0])).max(0), top.max(px(clip[1])).max(0), (from + wide).min(px(clip[2])).min(on.width as i32), (top + high).min(px(clip[3])).min(on.height as i32)];
            if area[2] <= area[0] || area[3] <= area[1] {
                return;
            }
            let each = |on: &mut Paper, f: &dyn Fn(&mut [u8], &mut [u8])| {
                for v in area[1]..area[3] {
                    let at = (v as usize * on.width as usize + area[0] as usize) * 4;
                    let n = (area[2] - area[0]) as usize * 4;
                    // SAFETY: a part of a row of the picture made above: `area` is inside of what the line covers.
                    let row = unsafe { std::slice::from_raw_parts_mut(self.bits.add(((v - top) * WIDE + area[0] - from) as usize * 4), n) };
                    f(&mut on.pixels[at..at + n], row);
                }
            };
            // (Its blue comes first.)
            each(on, &|p, q| p.chunks_exact(4).zip(q.chunks_exact_mut(4)).for_each(|(p, q)| q.copy_from_slice(&[p[2], p[1], p[0], 255])));
            // SAFETY: the text's letters; everything drawn is done before the bits are read.
            unsafe {
                let b = c.map(|v| (v * 255.0).round() as u32);
                SetTextColor(self.dc, b[0] | b[1] << 8 | b[2] << 16);
                TextOutW(self.dc, 4, 0, w.as_ptr(), w.len() as i32);
                GdiFlush();
            }
            each(on, &|p, q| p.chunks_exact_mut(4).zip(q.chunks_exact(4)).for_each(|(p, q)| p.copy_from_slice(&[q[2], q[1], q[0], 255])));
        }
    }
}

/// The system's own words where it has some for us, else ours.
pub fn best(language: &str) -> Box<dyn Words> {
    #[cfg(windows)]
    if std::env::var_os("DS_LAUNCHER_OWN_FONT").is_none()
        && let Some(g) = system::Gdi::new()
    {
        return Box::new(g);
    }
    Box::new(Own::new(language))
}
