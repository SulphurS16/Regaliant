//! Letters drawn as coverage, 0 to 1 a pixel, from a font's outlines, the same on every system; and the picture they and everything else of a window are drawn on.
//!
//! (Taken over from another port of the owner's, without its reader for that game's fonts: docs/PROVENANCE.md. The launcher writes with it where the system has no letters
//! of its own to offer.)

pub mod paper;
pub mod ttf;

/// A font to write with.
pub trait Letters {
    /// How far on the next letter stands, for a size of 1.
    fn step(&self, c: char, next: Option<char>) -> f32;
    /// A letter standing at 0, 0 (moved right by `shift` pixels): where its picture begins, its width, and the coverage row by row.
    fn letter(&self, c: char, size: f32, shift: f32) -> Option<Letter>;
    fn width(&self, text: &str, size: f32) -> f32 {
        let mut l = text.chars().peekable();
        let mut w = 0.0;
        while let Some(c) = l.next() {
            w += self.step(c, l.peek().copied());
        }
        w * size
    }
}

/// The coverage of an outline (edges from point to point, to the right and down in pixels), each row of pixels looked at along so many lines.
pub fn cover(e: &[[f32; 4]], lines: usize) -> Letter {
    let bound = |i: usize, f: fn(f32, f32) -> f32, v: f32| e.iter().fold(v, |v, e| f(f(v, e[i]), e[i + 2]));
    let (x0, y0) = (bound(0, f32::min, f32::MAX).floor(), bound(1, f32::min, f32::MAX).floor());
    let (x1, y1) = (bound(0, f32::max, f32::MIN).ceil(), bound(1, f32::max, f32::MIN).ceil());
    if x1 <= x0 || y1 <= y0 {
        return Letter { x: 0, y: 0, width: 0, cover: Vec::new() };
    }
    let (w, h) = ((x1 - x0) as usize, (y1 - y0) as usize);
    let mut cover = vec![0f32; w * h];
    let mut crossings: Vec<(f32, i32)> = Vec::new();
    for l in 0..h * lines {
        let y = y0 + (l as f32 + 0.5) / lines as f32;
        crossings.clear();
        for &[ax, ay, bx, by] in e {
            let way = if ay <= y && by > y { 1 } else if by <= y && ay > y { -1 } else { continue };
            crossings.push((ax + (y - ay) / (by - ay) * (bx - ax) - x0, way));
        }
        crossings.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Inside is where more edges have gone one way than the other.
        let (mut wound, mut since) = (0, 0.0);
        for &(x, way) in &crossings {
            if wound == 0 {
                since = x;
            }
            wound += way;
            if wound == 0 {
                span(&mut cover[l / lines * w..][..w], since, x, 1.0 / lines as f32);
            }
        }
    }
    Letter { x: x0 as i32, y: y0 as i32, width: w, cover }
}

pub struct Letter {
    pub x: i32,
    pub y: i32,
    pub width: usize,
    pub cover: Vec<f32>,
}

/// Covers a row from `a` to `b`, `much` where a pixel is covered whole.
fn span(row: &mut [f32], a: f32, b: f32, much: f32) {
    let (a, b) = (a.clamp(0.0, row.len() as f32), b.clamp(0.0, row.len() as f32));
    let (i, j) = (a as usize, b as usize);
    if i == j {
        if let Some(p) = row.get_mut(i) {
            *p += (b - a) * much;
        }
        return;
    }
    row[i] += (i as f32 + 1.0 - a) * much;
    row[i + 1..j].iter_mut().for_each(|p| *p += much);
    if let Some(p) = row.get_mut(j) {
        *p += (b - j as f32) * much;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_square_covers_what_it_covers() {
        // Eight by eight with a hole of four by four, and half a pixel to the right.
        let square = |x: f32| {
            let mut e = vec![[0.0, 0.0, 8.0, 0.0], [8.0, 0.0, 8.0, -8.0], [8.0, -8.0, 0.0, -8.0], [0.0, -8.0, 0.0, 0.0]];
            e.extend([[2.0, -2.0, 2.0, -6.0], [2.0, -6.0, 6.0, -6.0], [6.0, -6.0, 6.0, -2.0], [6.0, -2.0, 2.0, -2.0]]);
            e.iter().map(|[a, b, c, d]| [a + x, *b, c + x, *d]).collect::<Vec<[f32; 4]>>()
        };
        let a = cover(&square(0.0), 5);
        assert_eq!((a.x, a.y, a.width, a.cover.len()), (0, -8, 8, 64));
        for (i, c) in a.cover.iter().enumerate() {
            let inside = (2..6).contains(&(i % 8)) && (2..6).contains(&(i / 8));
            assert!((c - if inside { 0.0 } else { 1.0 }).abs() < 1e-3, "pixel {i}: {c}");
        }
        let a = cover(&square(0.5), 5);
        assert!(a.width == 9 && (a.cover[0] - 0.5).abs() < 1e-3 && (a.cover[8] - 0.5).abs() < 1e-3);
    }
}
